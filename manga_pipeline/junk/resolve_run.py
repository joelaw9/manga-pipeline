"""`junk resolve` (SPEC "Junk decisions", The resolver; P10(b)): Claude's geometry resolver runner.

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
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import yaml

from manga_pipeline import config, db, errors, workflow
from manga_pipeline.junk import question_store, resolver_store, review_run
from manga_pipeline.replies import Json

log = logging.getLogger(__name__)

PROMPT = Path(__file__).with_name("resolve_prompt.md")
SCRATCH = "junk-resolve"
OWNER = "junk-resolve"
RESOLVE_TIMEOUT_S = 3 * 3600  # under systemd TimeoutStartSec=4h; covers large-series pre-store checks (OP26)
RESOLVE_BATCH = 5  # max worklist items per resolver session (each item takes multi-turn inspect/cut/blank calls)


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
    """Select unattempted worklist items a series at a time, capped by `min(junk.review_batch, RESOLVE_BATCH)`."""
    batch = min(int(cfg["junk"]["review_batch"]), RESOLVE_BATCH)
    by_series: dict[str, list[resolver_store.WorklistItem]] = {}
    for item in resolver_store.worklist(conn, include_attempted=False):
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


_ROW_PAIR_LEN = 2


def _is_int(value: Json) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _format_hint_parts(data: dict[str, Json], sample_chapter_id: int | None) -> list[str]:
    pos = data.get("position")
    src = pos if isinstance(pos, dict) else data
    parts: list[str] = []
    if isinstance(unit_kind := data.get("unit_kind"), str):
        parts.append(f"unit={unit_kind}")
    elif isinstance(kind := data.get("kind"), str):
        parts.append(kind)
    if isinstance(zone := data.get("zone"), str):
        parts.append(f"zone={zone}")
    elif isinstance(pos, dict) and isinstance(where := pos.get("where"), str):
        parts.append(where)
    if _is_int(page := src.get("page")):
        parts.append(f"page={page}")
    rows = src.get("rows")
    if isinstance(rows, list) and len(rows) == _ROW_PAIR_LEN and all(_is_int(v) for v in rows):
        parts.append(f"rows={rows[0]}:{rows[1]}")
    if _is_int(height := src.get("height")):
        parts.append(f"canvas_height={height}")
    if parts and isinstance(pos, dict) and _is_int(orig_ch := pos.get("chapter")) and orig_ch != sample_chapter_id:
        parts.append("(origin chapter; approximate)")
    return parts


def _read_target_hint(dec_dir: Path, sample_chapter_id: int | None) -> str | None:
    """Return a concise target hint read from `dec_dir/info.json`, or None when missing/unparseable."""
    try:
        data = question_store.read_info(dec_dir, allow_legacy=True)
    except OSError as e:
        if errors.is_share_error(e):
            raise
        return None
    except ValueError:
        return None
    parts = _format_hint_parts(data, sample_chapter_id)
    return " ".join(parts) if parts else None


def _build_manifest(cfg: config.Config, items: Sequence[resolver_store.WorklistItem]) -> str:
    lines = ["## Worklist items to resolve", ""]
    with workflow.share_errors():
        for idx, it in enumerate(items, 1):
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
                if (target := _read_target_hint(dec_dir, it.sample_chapter_id)) is not None:
                    lines.append(f"  target: {target}")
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


def _run_session(cfg: config.Config, session: _SessionCtx) -> tuple[str, bool, bool]:
    items, folder, resolve_id, resolve_dir, scope_items = session
    folder.mkdir(parents=True, exist_ok=True)
    resolve_dir.mkdir(parents=True, exist_ok=True)
    # Keep redacted child YAML in parent `folder` so Read(<resolve_dir>/**) sees sheets & scope.json only.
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
        manifest = _build_manifest(cfg, items)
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
        result, _ran, unreachable = _run_session(cfg, _SessionCtx(items, folder, resolve_id, resolve_dir, scope_items))
    except SystemExit:
        terminated = True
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
