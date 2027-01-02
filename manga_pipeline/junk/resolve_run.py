"""`junk resolve` (SPEC "Junk decisions", The resolver): Claude's geometry resolver runner.

Runs `claude -p` in back-to-back sessions over unattempted worklist items (`resolver_store.worklist`), reusing
`review_run`'s Claude command, child config, transcript logging, token scrubbing, and process-group kill. Stops before
starting another session when the worklist is empty, when a `--scheduled` run sees an automation pause, when
`junk.resolve_budget_minutes` have elapsed since the run started, or immediately after a session with stale-skipped
covered items, `unreachable`, or an error.

Environment sets `MANGA_JUNK_RESOLVE_ID`, `MANGA_JUNK_RESOLVE_DIR`, and `MANGA_JUNK_CHILD_CONFIG` (never
`MANGA_JUNK_REVIEW_ID`).
Allowed tools are strictly:
- `Read(<resolve_dir>/**)` and `Read(<candidates>/decided/**)`
- `Bash(<prefix> seams *)`, `Bash(<prefix> cut *)`, `Bash(<prefix> blank *)`,
  `Bash(<prefix> inspect *)`, `Bash(<prefix> resolve-record *)`
(No `junk decide`, no `junk show`, no `junk list`.)

A resolver failure records `resolver_attempt` (on clean session exit for unrecorded items) and NEVER sends a chapter
to `needs_human`. Items whose `locate.locate` result reports `covered_by` (active templates cover them, or the built-in
stamp rules paint them) are recorded `resolved` (with `reach`
safeguarded for unapplied files in the cluster) without invoking Claude when none remain. Idle runs write
`meta["junk-resolve.last_success"]` so `incidents.queue_stalls` never false-alarms.
"""

import logging
import math
import shutil
import time
import uuid
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from manga_pipeline import config, db, errors, pause, workflow
from manga_pipeline.junk import badges, locate, outcome, question_store, reach, resolver_store, review_run

log = logging.getLogger(__name__)

PROMPT = Path(__file__).with_name("resolve_prompt.md")
SCRATCH = "junk-resolve"
OWNER = resolver_store.OWNER
_clock = time.monotonic  # drain budget clock (a test patches it)
BASH_TIMEOUT_MS = "1800000"  # 30 min foreground Bash limit; prevents 120s auto-backgrounding


def child_env(
    token: str | None,
    resolve_id: str,
    resolve_dir: Path,
    child_config_path: Path,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return Claude's minimal environment with resolve ids and `MANGA_JUNK_CHILD_CONFIG`."""
    return review_run.base_env(
        token,
        {
            resolver_store.RESOLVE_ID_VARIABLE: resolve_id,
            resolver_store.RESOLVE_DIR_VARIABLE: str(resolve_dir),
            review_run.CHILD_CONFIG_VARIABLE: str(child_config_path),
            "BASH_DEFAULT_TIMEOUT_MS": BASH_TIMEOUT_MS,
            "BASH_MAX_TIMEOUT_MS": BASH_TIMEOUT_MS,
            "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
        },
        environ,
    )


def command(cfg: config.Config, prefix: str, resolve_dir: Path) -> list[str]:
    """Return `junk resolve`'s `claude -p` command line (no `decide`, no `show`, no `list`)."""
    candidates_dir = config.abs_path(cfg["paths"]["candidates"])
    decided_dir = candidates_dir / "decided"
    allowed = [
        f"Read({review_run.rule_path(resolve_dir)}/**)",
        f"Read({review_run.rule_path(decided_dir)}/**)",
        f"Bash({prefix} seams *)",
        f"Bash({prefix} cut *)",
        f"Bash({prefix} blank *)",
        f"Bash({prefix} inspect *)",
        f"Bash({prefix} resolve-record *)",
    ]
    model = cfg["junk"]["resolve_model"].strip() or cfg["junk"]["claude_model"].strip()
    return review_run.claude_command(cfg, allowed, [resolve_dir, candidates_dir], model=model)


def _select_batch(
    conn: db.Connection, cfg: config.Config, series_keys: Collection[str] | None
) -> list[resolver_store.WorklistItem]:
    """Select unattempted non-`template` worklist items a series at a time (manual-only `template` items skipped).

    series_keys: only these series' items; None: every series'.
    """
    batch = int(cfg["junk"]["resolve_batch"])
    by_series: dict[str, list[resolver_store.WorklistItem]] = {}
    for item in resolver_store.worklist(conn, include_attempted=False):
        if item.key_kind == "template" or (series_keys is not None and item.series_key not in series_keys):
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


def _exceeds(p: locate.Place, limits: tuple[int, int, int]) -> bool:
    """Return whether the place's box, padded as `blank --infill` pads it, passes `limits`."""
    if p.page_size is None:
        return False
    x0, y0, x1, y1 = p.box
    w = min(p.page_size[0], x1 + badges.SOLID_PAD) - max(0, x0 - badges.SOLID_PAD)
    h = min(p.page_size[1], y1 + badges.SOLID_PAD) - max(0, y0 - badges.SOLID_PAD)
    return w > limits[0] or h > limits[1] or w * h > limits[2]


def _infill_parts(p: locate.Place, limits: tuple[int, int, int], *, wide: bool) -> list[str]:
    """Return a place's size and infill limits; wide: also those of a paint its previewed page alone may get."""
    x0, y0, x1, y1 = p.box
    size_note = " (exceeds single-box --infill)" if _exceeds(p, limits) else ""
    out = [
        f"box_size={x1 - x0}x{y1 - y0}{size_note}",
        f"max_infill_box={limits[0]}x{limits[1]} (padded_area<={limits[2]})",
    ]
    exact = None if p.page_size is None or not wide else outcome.infill_limits(*p.page_size, exact=True)
    if exact is not None:
        too_big = " (box exceeds it)" if _exceeds(p, exact) else ""
        out.append(f"wide_infill_box={exact[0]}x{exact[1]} (padded_area<={exact[2]}){too_big}")
    return out


def place_lines(found: locate.Found, *, one_file: bool = False) -> list[str]:
    """Return an item's manifest lines on where its mark lies; one_file: no other file holds the mark."""
    if found.reason is not None:
        return [f"  place: not found ({found.reason})"]
    out: list[str] = []
    for p in found.places:
        parts = [f"page={p.page}", f"box={','.join(map(str, p.box))}"]
        if found.is_strip:
            parts.append(f"strip_rows={p.rows[0]}:{p.rows[1]}")
        if p.page_size is not None:
            parts.append(f"page_size={p.page_size[0]}x{p.page_size[1]}")
        if p.ring_frac is not None:
            note = (
                "plain"
                if p.ring_frac >= badges.RING_MIN
                else f"non-plain OCR ring; plain blank refuses <{round(100 * badges.RING_MIN)}%"
            )
            parts.append(f"ring={math.floor(100 * p.ring_frac)}% ({note})")
        if p.infill_limits is not None:
            parts += _infill_parts(p, p.infill_limits, wide=one_file and found.undoable)
        if p.unit_rows is not None:
            key = "strip_unit_rows" if found.is_strip else "unit_rows"
            parts.append(f"{key}={p.unit_rows[0]}:{p.unit_rows[1]}")
        parts.append(f"picture={p.picture}")
        out.append(f"  place: {' '.join(parts)}")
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
            lines += place_lines(found, one_file=len(it.file_ids) == 1)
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


class _SessionResult(NamedTuple):
    status: str
    unreachable: bool
    scope_items: tuple[resolver_store.ScopeItem, ...]
    had_stale: bool = False


def _record_covered(
    conn: db.Connection,
    resolve_id: str,
    covered: Sequence[tuple[resolver_store.WorklistItem, locate.Found]],
) -> tuple[int, int]:
    """Record `resolved` (and `reach` safeguard) for covered items whose covering decisions remain active."""
    all_cov_ids = sorted({dec_id for _, f in covered for dec_id in f.covered_by})
    all_file_ids = sorted({fid for it, _ in covered for fid in it.file_ids})
    recorded = 0
    reach_added = 0
    skipped_stale = 0
    with db.transaction(conn):
        active_ids = {
            int(r[0])
            for r in conn.execute(
                """SELECT id FROM decision
                   WHERE id = ANY(%s) AND superseded_by IS NULL AND retired_by IS NULL""",
                (all_cov_ids,),
            ).fetchall()
        }
        applied_pairs: set[tuple[int, int]] = {
            (int(r[0]), int(r[1]))
            for r in conn.execute(
                """SELECT pf.id, ju.decision_id
                   FROM published_file pf
                   JOIN judged_unit ju ON ju.dossier_id = pf.junk_dossier
                   WHERE pf.id = ANY(%s) AND pf.state = 'confirmed'
                     AND ju.decision_id = ANY(%s)
                     AND ju.resolution IN ('removed', 'blanked', 'infilled')""",
                (all_file_ids, all_cov_ids),
            ).fetchall()
        }
        for it, found in covered:
            inactive = [dec_id for dec_id in found.covered_by if dec_id not in active_ids]
            if inactive:
                skipped_stale += 1
                log.warning(
                    "junk resolve %s: skipping covered item %s/%s (%s): covering decision(s) %s no longer active",
                    resolve_id,
                    it.series_key,
                    it.sample_file_id,
                    it.key_kind,
                    inactive,
                )
                continue
            resolver_store.record_attempt(conn, it.series_key, it.key_kind, it.key_value, "resolved")
            added_here = 0
            for dec_id in found.covered_by:
                targets = [
                    fid
                    for fid in it.file_ids
                    if (fid, dec_id) not in applied_pairs or (fid == it.sample_file_id and not found.from_original)
                ]
                if targets:
                    added_here += reach.record_for_files(conn, targets, dec_id)
            reach_added += added_here
            recorded += 1
            log.info(
                "junk resolve %s: auto-resolved %s file=%s units=%d files=%s covered_by=%s"
                " from_original=%s reach_added=%d",
                resolve_id,
                it.series_key,
                it.sample_file_id,
                it.unit_count,
                list(it.file_ids),
                list(found.covered_by),
                found.from_original,
                added_here,
            )
    log.info(
        "junk resolve %s: recorded %d covered item(s) (%d stale skipped, %d reach row(s) added)",
        resolve_id,
        recorded,
        skipped_stale,
        reach_added,
    )
    return recorded, skipped_stale


def _run_session(
    cfg: config.Config,
    conn: db.Connection,
    session: _SessionCtx,
    hb: workflow.Heartbeat,
) -> _SessionResult:
    items, folder, resolve_id, resolve_dir = session
    resolve_dir.mkdir(parents=True, exist_ok=True)
    # Keep redacted child YAML in parent `folder` so Read(<resolve_dir>/**) sees only sheets, pictures & scope.json.
    prefix, child_cfg = review_run.prepare_child_cli(cfg, folder, resolve_id)
    try:
        cmd = command(cfg, prefix, resolve_dir)
        env = child_env(cfg["junk"]["claude_token"], resolve_id, resolve_dir, child_cfg)
    except review_run.ReviewError as e:
        return _SessionResult(f"error: {e}", unreachable=False, scope_items=())
    try:
        t0 = time.perf_counter()
        hb.beat()
        places = locate.locate(cfg, conn, items, folder, resolve_dir)
        hb.beat()
    except workflow.Unreachable as e:
        log.warning("junk resolve: unreachable (%s), session ended", e)
        return _SessionResult(f"unreachable: {e.service}", unreachable=True, scope_items=())
    covered = [(it, f) for it, f in zip(items, places, strict=True) if f.covered_by]
    remaining = [(it, f) for it, f in zip(items, places, strict=True) if not f.covered_by]
    log.info(
        "junk resolve %s: located %d of %d item(s) (%d covered) in %.0f s",
        resolve_id,
        sum(bool(f.places) for f in places),
        len(items),
        len(covered),
        time.perf_counter() - t0,
    )
    recorded, skipped_stale = _record_covered(conn, resolve_id, covered) if covered else (0, 0)
    had_stale = skipped_stale > 0
    if not remaining:
        status = f"ok: {recorded} already covered" + (f" ({skipped_stale} stale skipped)" if skipped_stale else "")
        return _SessionResult(status, unreachable=False, scope_items=(), had_stale=had_stale)
    scope_items = tuple(
        resolver_store.ScopeItem(
            idx,
            it.series_key,
            it.key_kind,
            it.key_value,
            it.decision_id,
            it.file_ids[0] if len(it.file_ids) == 1 else None,
        )
        for idx, (it, _) in enumerate(remaining, 1)
    )
    resolver_store.write_scope(resolve_dir, resolve_id, [it.series_key for it, _ in remaining], scope_items)
    try:
        manifest = build_manifest(cfg, [it for it, _ in remaining], [f for _, f in remaining])
    except workflow.Unreachable as e:
        log.warning("junk resolve: unreachable (%s), session ended", e)
        return _SessionResult(f"unreachable: {e.service}", unreachable=True, scope_items=(), had_stale=had_stale)
    call = review_run.Call(
        cmd,
        env,
        PROMPT,
        prefix,
        resolve_id,
        manifest,
        folder,
        resolve_dir,
        timeout_s=cfg["junk"]["resolve_timeout_minutes"] * 60,
        on_progress=hb.beat,
        check_alive=review_run.check_conn_alive(conn),
    )
    outcome = review_run.launch(call)
    return _SessionResult(outcome.status, unreachable=False, scope_items=scope_items, had_stale=had_stale)


def _run_one_batch(
    cfg: config.Config,
    conn: db.Connection,
    folder: Path,
    items: Sequence[resolver_store.WorklistItem],
    hb: workflow.Heartbeat,
) -> tuple[bool, bool]:
    """Run 1 session over `items`, updating meta and cleaning scratch; return `(keep_going, ok)`."""
    resolve_id = uuid.uuid4().hex
    resolve_dir = folder / resolve_id
    scope_items: tuple[resolver_store.ScopeItem, ...] = ()
    result, unreachable, had_stale, terminated, exc_raised, ok = "error: not run", False, False, False, False, False
    try:
        result, unreachable, scope_items, had_stale = _run_session(
            cfg, conn, _SessionCtx(items, folder, resolve_id, resolve_dir), hb
        )
    except SystemExit:
        terminated = True
        raise
    except Exception as e:
        exc_raised = True
        result = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        if not terminated:
            if result.startswith("ok"):
                _record_missing_attempts(conn, scope_items)
            if exc_raised:
                try:
                    review_run.record_session_end(conn, OWNER, result, write_end=False)
                except db.Error as err:
                    log.warning("junk resolve %s: could not record session end after error: %s", resolve_id, err)
            else:
                ok = review_run.record_session_end(conn, OWNER, result, write_end=False)
        log.info("junk resolve %s: %s; %d item(s)", resolve_id, "terminated" if terminated else result, len(items))
    if not unreachable and not ok:
        raise review_run.ReviewError(result)
    return not unreachable and not had_stale, ok


def _record_run_end(
    conn: db.Connection,
    hb: workflow.Heartbeat,
    *,
    last_ok: bool,
    run_error: str | None,
) -> None:
    """Stamp `last_end`, `last_heartbeat`, and final outcome keys once when `run()` exits."""
    with db.transaction(conn):
        end = db.now(conn)
        pairs = [(f"{OWNER}.last_end", end)]
        if run_error is not None:
            pairs.append((f"{OWNER}.last_result", run_error))
        elif last_ok:
            pairs.append((f"{OWNER}.last_success", end))
        db.meta_set_many(conn, pairs)
        if run_error is None and last_ok:
            db.meta_delete(conn, f"{OWNER}.first_start")
        hb.in_tx(end)


def _finish_run(
    conn: db.Connection,
    hb: workflow.Heartbeat,
    *,
    last_ok: bool,
    run_error: str | None,
    propagating: bool,
) -> None:
    """Record run end, suppressing secondary `db.Error` only when an exception is propagating."""
    if not propagating:
        _record_run_end(conn, hb, last_ok=last_ok, run_error=run_error)
        return
    try:
        _record_run_end(conn, hb, last_ok=last_ok, run_error=run_error)
    except db.Error as err:
        log.warning("junk resolve: could not record run end after error: %s", err)


def _stop_after_batch(
    conn: db.Connection,
    *,
    scheduled: bool,
    sessions: int,
    run_start: float,
    budget_min: int,
) -> bool:
    """Log and return True if the drain should stop before starting another session."""
    if scheduled and (since := pause.paused(conn)) is not None:
        log.info("junk resolve: automation paused since %s: stopping after %d session(s)", since, sessions)
        return True
    if _clock() - run_start >= budget_min * 60:
        log.info("junk resolve: run budget of %d min spent: stopping after %d session(s)", budget_min, sessions)
        return True
    return False


def _start_run(conn: db.Connection) -> workflow.Heartbeat:
    """Stamp `last_start`, `first_start` (if absent), and `last_heartbeat` once at run start."""
    start = db.now(conn)
    hb = workflow.Heartbeat(conn, OWNER)
    with db.transaction(conn):
        db.meta_set(conn, f"{OWNER}.last_start", start)
        db.meta_set_if_absent(conn, f"{OWNER}.first_start", start)
        hb.in_tx(start)
    return hb


def _drain(
    cfg: config.Config,
    conn: db.Connection,
    folder: Path,
    hb: workflow.Heartbeat,
    options: tuple[bool, Collection[str] | None, float, int],
) -> tuple[bool, bool]:
    """Drain sessions until empty, paused, budgeted, or stopped; return `(ended, last_ok)`."""
    scheduled, series_keys, run_start, budget_min = options
    sessions = 0
    last_ok = False
    while True:
        if sessions > 0 and _stop_after_batch(
            conn, scheduled=scheduled, sessions=sessions, run_start=run_start, budget_min=budget_min
        ):
            return False, last_ok
        items = _select_batch(conn, cfg, series_keys)
        if not items:
            if sessions == 0:
                log.info("junk resolve: nothing on worklist")
                review_run.record_session_end(conn, OWNER, "ok: nothing to resolve")
                return True, True
            log.info("junk resolve: worklist drained after %d session(s)", sessions)
            return False, last_ok
        keep_going, last_ok = _run_one_batch(cfg, conn, folder, items, hb)
        sessions += 1
        if not keep_going:
            log.info("junk resolve: stopping drain after %d session(s)", sessions)
            return False, last_ok


def run(
    cfg: config.Config,
    conn: db.Connection,
    *,
    scheduled: bool = False,
    series_keys: Collection[str] | None = None,
) -> None:
    """Drain unattempted worklist items (of `series_keys`, if given) in back-to-back sessions.

    Raises `ReviewError` when Claude fails.
    """
    if scheduled and (since := pause.paused(conn)) is not None:
        log.info("junk resolve: automation paused since %s: stopping before starting", since)
        return
    budget_min = cfg["junk"]["resolve_budget_minutes"]
    run_start = _clock()
    folder = config.abs_path(cfg["paths"]["scratch"]) / SCRATCH
    shutil.rmtree(folder, ignore_errors=True)
    hb = _start_run(conn)
    last_ok = False
    terminated = False
    ended = False
    propagating = False
    run_error: str | None = None
    try:
        ended, last_ok = _drain(cfg, conn, folder, hb, (scheduled, series_keys, run_start, budget_min))
    except SystemExit:
        terminated = True
        raise
    except Exception as e:
        propagating = True
        last_ok = False
        if not isinstance(e, review_run.ReviewError):
            run_error = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        if not terminated and not ended:
            _finish_run(conn, hb, last_ok=last_ok, run_error=run_error, propagating=propagating)
