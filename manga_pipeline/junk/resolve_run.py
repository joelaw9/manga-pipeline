"""`junk resolve` (SPEC "Junk decisions", The resolver): Claude's geometry resolver runner.

Runs `claude -p` over unattempted worklist items (`resolver_store.worklist`), reusing `review_run`'s Claude command,
child config, transcript logging, token scrubbing, and process-group kill.

Environment sets `MANGA_JUNK_RESOLVE_ID` and `MANGA_JUNK_RESOLVE_DIR` (never `MANGA_JUNK_REVIEW_ID`).
Allowed tools are strictly:
- `Read(<resolve_dir>/**)` and `Read(<candidates>/decided/**)`
- `Bash(<prefix> cut *)`, `Bash(<prefix> blank *)`, `Bash(<prefix> inspect *)`, `Bash(<prefix> resolve-record *)`
(No `junk decide`, no `junk show`, no `junk list`.)

A resolver failure records `resolver_attempt` (on clean session exit for unrecorded items) and NEVER sends a chapter
to `needs_human`. Idle runs write `meta["junk-resolve.last_success"]` so `incidents.queue_stalls` never false-alarms.
"""

import logging
import os
import shutil
import sys
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import yaml

from manga_pipeline import config, db, errors, workflow
from manga_pipeline.junk import locate, question_store, resolver_store, review_run

log = logging.getLogger(__name__)

PROMPT = Path(__file__).with_name("resolve_prompt.md")
SCRATCH = "junk-resolve"
OWNER = "junk-resolve"
RESOLVE_TIMEOUT_S = 3 * 3600  # under systemd TimeoutStartSec=4h; covers large-series pre-store checks (OP26)
RESOLVE_BATCH = 5  # max worklist items per resolver session (each item takes multi-turn inspect/cut/blank calls)
BASH_TIMEOUT_MS = "1800000"  # 30 min foreground Bash limit; prevents 120s auto-backgrounding


def child_env(
    token: str | None,
    resolve_id: str,
    resolve_dir: Path,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return Claude's minimal environment with `MANGA_JUNK_RESOLVE_ID` and `MANGA_JUNK_RESOLVE_DIR`."""
    if token is None:
        msg = "junk.claude_token is not set: Claude cannot log in"
        raise review_run.ReviewError(msg)
    environ = os.environ if environ is None else environ
    names = review_run.OS_VARIABLES + (review_run.WINDOWS_VARIABLES if os.name == "nt" else ())
    env = {n: environ[n] for n in names if n in environ}
    env["PYTHONPATH"] = str(config.ROOT)
    env["CLAUDE_CODE_OAUTH_TOKEN"] = token
    env[resolver_store.RESOLVE_ID_VARIABLE] = resolve_id
    env[resolver_store.RESOLVE_DIR_VARIABLE] = str(resolve_dir)
    env["BASH_DEFAULT_TIMEOUT_MS"] = BASH_TIMEOUT_MS
    env["BASH_MAX_TIMEOUT_MS"] = BASH_TIMEOUT_MS
    env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = "1"
    return env


def command(cfg: config.Config, prefix: str, resolve_dir: Path) -> list[str]:
    """Return `junk resolve`'s `claude -p` command line (no `decide`, no `show`, no `list`)."""
    candidates_dir = config.abs_path(cfg["paths"]["candidates"])
    decided_dir = candidates_dir / "decided"
    allowed = [
        f"Read({review_run.rule_path(resolve_dir)}/**)",
        f"Read({review_run.rule_path(decided_dir)}/**)",
        f"Bash({prefix} cut *)",
        f"Bash({prefix} blank *)",
        f"Bash({prefix} inspect *)",
        f"Bash({prefix} resolve-record *)",
    ]
    return review_run.claude_command(cfg, allowed, [resolve_dir, candidates_dir])


def _meta(
    conn: db.Connection,
    values: Iterable[tuple[str, str]],
    *,
    first_start: str | None = None,
    clear_first_start: bool = False,
) -> None:
    with db.transaction(conn):
        db.executemany(
            conn,
            "INSERT INTO meta (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            [(f"{OWNER}.{k}", v) for k, v in values],
        )
        if first_start is not None:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('junk-resolve.first_start', %s) ON CONFLICT (key) DO NOTHING",
                (first_start,),
            )
        if clear_first_start:
            conn.execute("DELETE FROM meta WHERE key = 'junk-resolve.first_start'")


def _select_batch(conn: db.Connection, cfg: config.Config) -> list[resolver_store.WorklistItem]:
    """Select unattempted non-`template` worklist items a series at a time (manual-only `template` items skipped)."""
    batch = min(int(cfg["junk"]["review_batch"]), RESOLVE_BATCH)
    by_series: dict[str, list[resolver_store.WorklistItem]] = {}
    for item in resolver_store.worklist(conn, include_attempted=False):
        if item.key_kind == "template":
            continue
        by_series.setdefault(item.series_key, []).append(item)
    out: list[resolver_store.WorklistItem] = []
    for rows in by_series.values():
        room = batch - len(out)
        if room <= 0:
            break
        if len(rows) <= room:
            out.extend(rows)
        else:
            out.extend(rows[:room])
            break
    return out


def _decided_image_dir(cfg: config.Config, name: str | None) -> Path | None:
    if not name:
        return None
    kept = question_store.kept_images(cfg, name)
    if kept == "none":
        return None
    dec_dir = Path(kept).resolve()
    allowed_root = (config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED).resolve()
    return dec_dir if dec_dir.is_relative_to(allowed_root) else None


def _format_hint(hint: question_store.InfoHint, sample_chapter_id: int | None, sample_file_id: int) -> str | None:
    parts: list[str] = []
    if hint.unit_kind is not None:
        parts.append(f"unit={hint.unit_kind}")
    elif hint.kind is not None:
        parts.append(hint.kind)
    if hint.zone is not None:
        parts.append(f"zone={hint.zone}")
    elif hint.where is not None:
        parts.append(hint.where)
    if hint.page is not None:
        parts.append(f"page={hint.page}")
    if hint.rows is not None:
        label = "page_rows" if hint.is_decided else "rows"
        parts.append(f"{label}={hint.rows[0]}:{hint.rows[1]}")
    if hint.canvas_height is not None:
        parts.append(f"canvas_height={hint.canvas_height}")
    if not parts:
        return None
    cross_chapter = hint.origin_chapter is not None and hint.origin_chapter != sample_chapter_id
    cross_file = (
        hint.is_decided
        and hint.origin_chapter is None
        and hint.origin_file is not None
        and hint.origin_file != sample_file_id
    )
    if cross_chapter or cross_file:
        parts.append("(origin chapter; approximate)")
    return " ".join(parts)


def _read_target_hint(dec_dir: Path, sample_chapter_id: int | None, sample_file_id: int) -> str | None:
    """Return a concise target hint read from `dec_dir/info.json`, or None when missing/unparseable."""
    try:
        hint = question_store.read_info(dec_dir, hint=True)
    except OSError as e:
        if errors.is_share_error(e):
            raise
        return None
    except ValueError:
        return None
    return _format_hint(hint, sample_chapter_id, sample_file_id)


def place_lines(found: locate.Found) -> list[str]:
    """Return an item's manifest lines on where its mark lies."""
    if found.reason is not None:
        return [f"  place: not found ({found.reason})"]
    out: list[str] = []
    for p in found.places:
        rows = f" strip_rows={p.rows[0]}:{p.rows[1]}" if found.is_strip else ""
        out.append(f"  place: page={p.page} box={','.join(map(str, p.box))}{rows} picture={p.picture}")
    if found.total > len(found.places):
        out.append(f"  places: the first {len(found.places)} of {found.total}")
    return out


def build_manifest(
    cfg: config.Config, items: Sequence[resolver_store.WorklistItem], places: Sequence[locate.Found]
) -> str:
    """Return the manifest Claude reads: each worklist item with the places its mark was found."""
    lines = ["## Worklist items to resolve", ""]
    with workflow.share_errors():
        for idx, (it, found) in enumerate(zip(items, places, strict=True), 1):
            dec_s = str(it.decision_id) if it.decision_id is not None else "none"
            ch_s = str(it.sample_chapter_id) if it.sample_chapter_id is not None else "none"
            files_s = ",".join(map(str, it.file_ids[:10]))
            lines.append(
                f"item {idx}\tseries={it.series_key} ({it.series_name})\tfile={it.sample_file_id}\tchapter={ch_s}"
                f"\tkey_kind={it.key_kind}\tnature={it.nature}\tdeterminer={it.determiner}"
                f"\tdecision_id={dec_s}\tunits={it.unit_count}\tfiles={files_s}"
            )
            if it.note:
                lines.append(f"  note: {it.note}")
            if (dec_dir := _decided_image_dir(cfg, it.decision_images)) is not None:
                lines.append(f"  decided_unit: {dec_dir / 'unit.png'}")
                lines.append(f"  decided_context: {dec_dir / 'context.png'}")
                if (target := _read_target_hint(dec_dir, it.sample_chapter_id, it.sample_file_id)) is not None:
                    lines.append(f"  target: {target}")
            lines += place_lines(found)
    return "\n".join(lines)


def _record_missing_attempts(conn: db.Connection, scope_items: Sequence[resolver_store.ScopeItem]) -> None:
    """Record `failed` for any assigned item left without a `resolver_attempt` row at `METHOD_VERSION`."""
    if not scope_items:
        return
    existing = {
        (str(r[0]), str(r[1]), str(r[2]))
        for r in conn.execute(
            """SELECT series_key, key_kind, key_value FROM resolver_attempt
               WHERE series_key = ANY(%s) AND method_version = %s""",
            (list({it.series_key for it in scope_items}), resolver_store.METHOD_VERSION),
        ).fetchall()
    }
    missing = [it for it in scope_items if (it.series_key, it.key_kind, it.key_value) not in existing]
    if not missing:
        return
    with db.transaction(conn):
        for it in missing:
            resolver_store.record_attempt(conn, it.series_key, it.key_kind, it.key_value, "failed")


class _SessionCtx(NamedTuple):
    items: Sequence[resolver_store.WorklistItem]
    folder: Path
    resolve_id: str
    resolve_dir: Path
    scope_items: Sequence[resolver_store.ScopeItem]


def _run_session(cfg: config.Config, conn: db.Connection, session: _SessionCtx) -> tuple[str, bool, bool]:
    items, folder, resolve_id, resolve_dir, scope_items = session
    folder.mkdir(parents=True, exist_ok=True)
    resolve_dir.mkdir(parents=True, exist_ok=True)
    # Keep redacted child YAML in parent `folder` so Read(<resolve_dir>/**) sees only sheets, pictures & scope.json.
    child = folder / f"{resolve_id}.yaml"
    child.write_bytes(yaml.safe_dump(review_run.child_config(cfg), sort_keys=False).encode("utf-8"))
    resolver_store.write_scope(resolve_dir, resolve_id, [it.series_key for it in items], scope_items)
    prefix = review_run.join_command([sys.executable, "-m", "manga_pipeline.cli", "--config", str(child), "junk"])
    try:
        cmd = command(cfg, prefix, resolve_dir)
        env = child_env(cfg["junk"]["claude_token"], resolve_id, resolve_dir)
    except review_run.ReviewError as e:
        return f"error: {e}", False, False
    try:
        t0 = time.perf_counter()
        places = locate.locate(cfg, conn, items, folder, resolve_dir)
        log.info(
            "junk resolve %s: located %d of %d item(s) in %.0f s",
            resolve_id,
            sum(bool(f.places) for f in places),
            len(items),
            time.perf_counter() - t0,
        )
        manifest = build_manifest(cfg, items, places)
    except workflow.Unreachable as e:
        log.warning("junk resolve: unreachable (%s), session ended", e)
        return f"unreachable: {e.service}", False, True
    call = review_run.Call(
        cmd, env, PROMPT, prefix, resolve_id, manifest, folder, resolve_dir, timeout_s=RESOLVE_TIMEOUT_S
    )
    outcome = review_run.launch(call)
    return outcome.status, outcome.ran, False


def run(cfg: config.Config, conn: db.Connection) -> None:
    """Run 1 resolver session over unattempted worklist items; raises `ReviewError` when Claude fails."""
    start = db.now(conn)
    _meta(conn, [("last_start", start)], first_start=start)
    folder = config.abs_path(cfg["paths"]["scratch"]) / SCRATCH
    shutil.rmtree(folder, ignore_errors=True)
    items = _select_batch(conn, cfg)
    if not items:
        log.info("junk resolve: nothing on worklist")
        end = db.now(conn)
        _meta(
            conn,
            [("last_end", end), ("last_result", "ok: nothing to resolve"), ("last_success", end)],
            clear_first_start=True,
        )
        return
    resolve_id = uuid.uuid4().hex
    resolve_dir = folder / resolve_id
    scope_items = [
        resolver_store.ScopeItem(idx, it.series_key, it.key_kind, it.key_value, it.decision_id)
        for idx, it in enumerate(items, 1)
    ]
    result, unreachable, terminated, ok = "error: not run", False, False, False
    try:
        result, _ran, unreachable = _run_session(
            cfg, conn, _SessionCtx(items, folder, resolve_id, resolve_dir, scope_items)
        )
    except SystemExit:
        terminated = True
        raise
    except Exception as e:
        result = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        if not terminated:
            ok = result.startswith("ok")
            if ok:
                _record_missing_attempts(conn, scope_items)
            end = db.now(conn)
            _meta(
                conn,
                [("last_end", end), ("last_result", result)] + ([("last_success", end)] if ok else []),
                clear_first_start=ok,
            )
        log.info("junk resolve %s: %s; %d item(s)", resolve_id, "terminated" if terminated else result, len(items))
    if not unreachable and not ok:
        raise review_run.ReviewError(result)
