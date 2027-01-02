"""`junk check` (SPEC "Junk decisions", decision commands): what `retry` or the next wait pass would make of chapters.

For each chapter at `junk` that is `needs_human`, `ready`, or waiting on `junk_decision`: checks its series state,
override layout, current `scan` row, wait-over rule (`stages/junk.junk_decision_over`), and runs
`runner.run_chapter(..., write_nothing=True)` from the stored evidence, with the text a template covers
part of read again, against today's decisions. Read only: writes nothing and queues nothing.
"""

import os
import shutil
from collections.abc import Sequence
from pathlib import Path

from manga_pipeline import config, db, edit, errors, library_copy, page_store, volumes, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import decision_store, runner, scan_store, segment
from manga_pipeline.stages import junk as junk_stage

FOLDER = "junk-check"
NOT_PREDICTED = (
    "not predicted: the junk stage's checks before the decide (renamed, put aside, open copy, library copy, notice"
    " title), proposal-time sub-splitting, picture matches of units read again, local ML gating (junk.ml_model), and"
    " the library copy check after it"
)

CHAPTER = sql.SQL("""SELECT c.*, s.rules_key, s.status AS series_status, v.layout,
        ({scope} AND {admitted}) AS taken
    FROM chapter c JOIN series s ON s.id = c.series_id LEFT JOIN series_conversion v ON v.series_id = s.id
    WHERE c.id = %(chapter)s""").format(scope=workflow.SCOPE, admitted=workflow.ADMITTED)


def run(cfg: config.Config, conn: db.Connection, chapter_ids: Sequence[int]) -> list[str]:
    """Return `junk check` lines for each chapter, then what is not predicted (`conn` is read-only)."""
    decision_store.index(conn)
    emb_ver = junk_stage.want_clip_sha(cfg) or None
    work = config.abs_path(cfg["paths"]["scratch"]) / FOLDER / str(os.getpid())
    out: list[str] = []
    try:
        for chapter_id in chapter_ids:
            out.extend(_chapter(cfg, conn, chapter_id, work / str(chapter_id), emb_ver=emb_ver))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return [*out, NOT_PREDICTED]


def _refused(row: db.Row | None) -> str | None:
    if row is None:
        return "no such chapter"
    if row["stage"] != "junk":
        return f"at {row['stage']}, not junk"
    if row["status"] in ("done", "claimed"):
        return f"{row['status']} at junk: nothing to predict"
    if row["status"] == "waiting" and row["waiting_on"] != "junk_decision":
        return f"waiting on {row['waiting_on']}: not predicted"
    return None


def _not_taken(row: db.Row) -> str | None:
    if row["series_status"] != "ok":
        return f"not taken: its series is {row['series_status']}"
    if not row["taken"]:
        return "not taken: its series is out of scope or not admitted"
    return None


def _override(cfg: config.Config, row: db.Row) -> str | None:
    try:
        wanted = junk_stage.wanted_override_layout(cfg, row["rules_key"])
    except volumes.VolumeError as e:
        return f"needs_human: {e}"
    if wanted and wanted != row["layout"]:
        stored = row["layout"] or "none stored"
        return f"rescans: the override file's layout {wanted} is not the series' ({stored})"
    return None


def _op_line(op: edit.EditOp) -> str:
    if op["op"] == "remove_page":
        return f"  applies: remove page {op['page']}"
    if op["op"] == "remove_rows":
        return f"  applies: remove page {op['page']} rows {op['rows'][0]}:{op['rows'][1]}"
    if op["op"] == "blank":
        return f"  applies: blank page {op['page']} box {op['box']}"
    if op["op"] == "infill":
        return f"  applies: infill page {op['page']} box {op['box']}"
    if op["op"] == "merge":
        return f"  applies: merge page {op['page']} sliver {op['sliver']}"
    return f"  applies: divide ({op['cause']['reason']}) pages={op['pages']}"


def _outcome_lines(res: runner.RunResult) -> list[str]:
    if res.status == "needs_human":
        return [f"needs_human: {res.reason or 'junk stage failed'}"]
    if res.status == "done":
        out = ["clears: the decide ends Done"]
        if res.edit is not None:
            out.extend(_op_line(op) for op in res.edit["ops"])
        return out
    out = [f"waits on {len(res.questions)} question(s)"]
    for q in res.questions:
        state = " [unsure]" if q.unsure else ""
        why = "; ".join(q.reasons) or "-"
        place = (
            f"page {q.page} box {list(q.box)}" if q.box is not None else f"page {q.page} rows {q.rows[0]}:{q.rows[1]}"
        )
        out.append(f"  holds: {q.unit_kind} ({place}){state}: {why}")
    return out


def _chapter(cfg: config.Config, conn: db.Connection, chapter_id: int, work: Path, *, emb_ver: str | None) -> list[str]:
    with conn.transaction():
        row = conn.execute(CHAPTER, {**workflow.scope_params(cfg), "chapter": chapter_id}).fetchone()
    why = _refused(row)
    if row is None or why is not None:
        return [f"chapter {chapter_id}: {why}"]
    head = f"chapter {chapter_id} (series {row['series_id']}, {row['identity']}) {row['status']}"
    early = _not_taken(row) or _override(cfg, row)
    if early is not None:
        return [f"{head}: {early}"]
    try:
        with conn.transaction():
            current = scan_store.is_current(
                conn,
                chapter_id,
                segment_version=segment.SEGMENT_VERSION,
                ocr_version=scan_store.OCR_VERSION,
                embedding_version=emb_ver,
            )
            scan_row = scan_store.load_scan(conn, chapter_id) if current else None
            if scan_row is None or not junk_stage.scan_aspects_current(conn, int(row["series_id"]), scan_row):
                why = "no current scan" if scan_row is None else "series page_aspect changed"
                return [f"{head}: rescans: {why}, the decide is not predicted"]
            if row["status"] == "waiting":
                over = junk_stage.wait_over_with_scan(conn, cfg, row, emb_ver=emb_ver)
                if isinstance(over, workflow.NeedsHuman):
                    return [f"{head}: needs_human: {over.reason}"]
                if not over:
                    return [f"{head}: stays waiting: no question or waiting unit it waits on is decided"]
            known = page_store.load(conn, chapter_id)
            series_row = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (row["series_id"],))
            files = library_copy.confirmed_files(conn, row["series_id"])
        with workflow.share_errors():
            copy = library_copy.copy_limit(cfg, row, files)
        res = junk_stage.predict_scan(cfg, conn, junk_stage.PredictTarget(row, series_row, scan_row, known, work, copy))
    except errors.Unreachable:
        raise
    except db.Error:
        raise
    except Exception as e:
        msg = f"chapter {chapter_id}: its stored scan or decisions cannot be decided: {e!r}"
        raise errors.CommandError(msg) from e
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return [f"{head}: {line}" if i == 0 else line for i, line in enumerate(_outcome_lines(res))]
