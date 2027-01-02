"""Part process (SPEC "Parts"): junk, then convert, picking by priority after every chapter.

A series' ready junk stage chapters are all scanned before any is decided, and all run before any of it converts
(workflow.claim), with 2 exceptions: a download does not wait for its series' adopted files' conversions to be scanned
or decided (its own chapter's adopted file still to be converted it waits for: library_copy.judge), while those
conversions wait for every ready junk-stage chapter of the series (SPEC "State"), and are picked after every other
chapter; and a targeted `--chapter` run checks both gates only among the named chapters. First it removes what a killed
run of it left: chapter scratch folders on this machine, and staged files no chapter names (SPEC "Conversion"). junk
review cleans up the junk candidates (SPEC "Junk decisions").
"""

import dataclasses
import logging
import re
import shutil
import time
from collections.abc import Collection
from pathlib import Path

from manga_pipeline import chapter_checks, config, db, errors, library_copy, rework, rewrite_covers, workflow
from manga_pipeline.stages import convert, junk

log = logging.getLogger(__name__)


def _junk(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    """Run non-junk checks around the junk stage (SPEC "Chapter stages", "Library copies")."""
    if not rework.is_rework(chapter) and (early := chapter_checks.before_junk(ctx, chapter)):
        return early
    files = library_copy.confirmed_files(ctx.conn, chapter["series_id"])
    result = junk.run(ctx, chapter, library_copy.copy_limit(ctx.cfg, chapter, files))
    if isinstance(result, junk.Finished):
        if rework.is_rework(chapter):
            return result.done
        return chapter_checks.after_junk(
            ctx, chapter, result.edit, chapter_checks.JunkHooks(result.done, result.closed, result.claim_dir)
        )
    return result


def _convert(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    """Run the chapter's convert: rework edits, cover rewrites, or full convert (SPEC "Retroactive updates")."""
    if rework.is_rework(chapter):
        return rework.convert_run(ctx, chapter)
    return (rewrite_covers.convert_run if chapter["kind"] == "rewrite" else convert.run)(ctx, chapter)


STAGES = {"junk": _junk, "convert": _convert}
STAGED_KEEP_S = 24 * 3600  # a staged file no chapter names is deleted once this old
WAIT_CHECK_S = 300  # a drain's wait passes are this far apart: a decision frees its chapters within about 5 minutes
_clock = time.monotonic  # the wait passes' and the run budget's clock (a test patches it)
_BIGINT_MAX = (1 << 63) - 1


def _check_ids(kind: str, raw: Collection[int]) -> tuple[int, ...]:
    ids = tuple(sorted(set(raw)))
    bad = [val for val in ids if val < 1 or val > _BIGINT_MAX]
    if bad:
        msg = f"invalid {kind} id: {', '.join(map(str, bad))}"
        raise workflow.Refused(msg)
    return ids


def _check_series_eligible(cfg: config.Config, row: db.Row, *, series_id: int) -> None:
    if not workflow.row_in_scope(cfg, row):
        msg = f"series {series_id} ({row['name']}) is out of scope"
        raise workflow.Refused(msg)
    if row["origin"] == "new" and row["admitted_at"] is None:
        msg = f"series {series_id} ({row['name']}) is not admitted"
        raise workflow.Refused(msg)
    if row["status"] != "ok":
        msg = f"series {series_id} ({row['name']}) is {row['status']}"
        raise workflow.Refused(msg)


def _validate_targets(
    cfg: config.Config,
    conn: db.Connection,
    *,
    series_ids: Collection[int] | None,
    chapter_ids: Collection[int] | None,
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    if series_ids is not None and chapter_ids is not None:
        msg = "cannot combine series_ids and chapter_ids"
        raise ValueError(msg)
    if series_ids is not None:
        ids = _check_ids("series", series_ids)
        rows = conn.execute(
            """SELECT id, name, alt_name, comicinfo_series, localized_name, original_name,
                kavita_library_id, status, origin, admitted_at
            FROM series WHERE id = ANY(%s::bigint[])""",
            (list(ids),),
        ).fetchall()
        by_id = {int(row["id"]): row for row in rows}
        missing = [sid for sid in ids if sid not in by_id]
        if missing:
            msg = f"no series {', '.join(map(str, missing))}"
            raise workflow.Refused(msg)
        for sid in ids:
            _check_series_eligible(cfg, by_id[sid], series_id=sid)
        return ids, None
    if chapter_ids is not None:
        ids = _check_ids("chapter", chapter_ids)
        rows = conn.execute(
            """SELECT c.id, c.series_id, s.name, s.alt_name, s.comicinfo_series, s.localized_name,
                s.original_name, s.kavita_library_id, s.status, s.origin, s.admitted_at
            FROM chapter c JOIN series s ON s.id = c.series_id
            WHERE c.id = ANY(%s::bigint[])""",
            (list(ids),),
        ).fetchall()
        by_id = {int(row["id"]): row for row in rows}
        missing = [cid for cid in ids if cid not in by_id]
        if missing:
            msg = f"no chapter {', '.join(map(str, missing))}"
            raise workflow.Refused(msg)
        for cid in ids:
            row = by_id[cid]
            _check_series_eligible(cfg, row, series_id=int(row["series_id"]))
        return None, ids
    return None, None


def _status_reason(row: db.Row) -> str | None:
    status = str(row["status"])
    if status == "claimed":
        return f"claimed by {row['claimed_by']}"
    if status == "waiting":
        return f"waiting on {row['waiting_on']}"
    if status == "needs_human":
        return f"needs_human: {row['last_error']}"
    return None


def blocker_reason(
    ctx: workflow.Context,
    row: db.Row,
    *,
    now: str,
    claimed_series: dict[int, str],
    claimed_rules: dict[str, str],
) -> str:
    """Return a plain-fact reason why a targeted chapter at a process stage was not finished."""
    if (reason := _status_reason(row)) is not None:
        return reason
    stage = str(row["stage"])
    cid = int(row["id"])
    sid = int(row["series_id"])
    rules_key = row["rules_key"]
    checks: tuple[tuple[bool, str], ...] = (
        (cid in ctx.failed, "failed in this run"),
        (cid in ctx.deferred, "deferred in this run"),
        (stage in ctx.unreachable, f"stage {stage} skipped ({ctx.unreachable.get(stage)} unreachable)"),
        (row["retry_after"] is not None and str(row["retry_after"]) > now, f"retry pause until {row['retry_after']}"),
        (sid in claimed_series, f"series claimed by {claimed_series.get(sid)}"),
        (
            rules_key is not None and str(rules_key) in claimed_rules,
            f"rules_key claimed by {claimed_rules.get(str(rules_key))}",
        ),
        (
            workflow.unusable_here(str(row["download_path"] or row["library_path"] or ""))
            or workflow.unusable_here(str(row["series_folder"] or "")),
            "unusable path on Windows",
        ),
    )
    for matched, message in checks:
        if matched:
            return message
    return f"{row['status']} at {stage}"


def _log_unfinished_targets(ctx: workflow.Context) -> None:
    """Log targeted chapters' end states and blockers for any still open at process stages."""
    if not ctx.targeted:
        return
    if ctx.target_series is not None:
        where = db.sql.SQL(
            "c.series_id = ANY(%(ids)s::bigint[]) AND c.stage = ANY(%(stages)s::text[]) AND c.status <> 'done'"
        )
        ids = list(ctx.target_series)
    elif ctx.target_chapters is not None:
        where = db.sql.SQL("c.id = ANY(%(ids)s::bigint[])")
        ids = list(ctx.target_chapters)
    else:
        return
    rows = ctx.conn.execute(
        db.sql.SQL("""SELECT c.id, c.series_id, c.stage, c.status, c.claimed_by, c.waiting_on, c.retry_after,
            c.last_error, c.download_path, f.library_path, s.folder AS series_folder, s.rules_key
        FROM chapter c
        JOIN series s ON s.id = c.series_id
        LEFT JOIN published_file f ON f.id = c.published_file_id
        WHERE {where}
        ORDER BY c.id""").format(where=where),
        {"ids": ids, "stages": list(STAGES)},
    ).fetchall()
    if not rows:
        return
    claimed_rows = ctx.conn.execute(
        """SELECT o.series_id, os.rules_key, o.claimed_by
        FROM chapter o JOIN series os ON os.id = o.series_id
        WHERE o.status = 'claimed' AND o.stage = ANY(%s::text[])""",
        (list(workflow.PART_STAGES["process"]),),
    ).fetchall()
    claimed_series = {int(r["series_id"]): str(r["claimed_by"]) for r in claimed_rows}
    claimed_rules = {str(r["rules_key"]): str(r["claimed_by"]) for r in claimed_rows if r["rules_key"] is not None}
    now = db.now(ctx.conn)
    for row in rows:
        if row["stage"] not in STAGES or row["status"] == "done":
            log.info(
                "process: target chapter %d (series %d): %s at %s",
                row["id"],
                row["series_id"],
                row["status"],
                row["stage"],
            )
            continue
        reason = blocker_reason(ctx, row, now=now, claimed_series=claimed_series, claimed_rules=claimed_rules)
        log.info("process: target chapter %d (series %d) unfinished: %s", row["id"], row["series_id"], reason)


def run(
    cfg: config.Config,
    conn: db.Connection,
    *,
    scheduled: bool = False,
    series_ids: Collection[int] | None = None,
    chapter_ids: Collection[int] | None = None,
) -> None:
    """conn: the command's connection, holding its run lock (cli.main)."""
    target_series, target_chapters = _validate_targets(cfg, conn, series_ids=series_ids, chapter_ids=chapter_ids)
    ctx = dataclasses.replace(
        workflow.context(cfg, conn, "process", scheduled=scheduled),
        target_series=target_series,
        target_chapters=target_chapters,
    )
    workflow.run_part(ctx, work)


def work(ctx: workflow.Context) -> None:
    """Do the part's work: remove a killed run's leftovers, then drain with wait passes (SPEC "Parts").

    A wait pass runs before the first claim and again before a claim once WAIT_CHECK_S have passed since the last one
    ended. Once `convert.run_budget_minutes` have passed since the run began, no chapter is claimed and the drain ends.
    """
    if ctx.target_series is not None:
        log.info("process: targeting series %s", ", ".join(map(str, ctx.target_series)))
    elif ctx.target_chapters is not None:
        log.info("process: targeting chapters %s", ", ".join(map(str, ctx.target_chapters)))
    budget_min = ctx.cfg["convert"]["run_budget_minutes"]
    budget_s = budget_min * 60
    start = _clock()
    with workflow.share_errors():
        clean_scratch(ctx.cfg)
        clean_staging(ctx)
    last: float | None = None

    def between() -> bool:
        nonlocal last
        if _clock() - start >= budget_s:
            log.info("process: run budget of %d min spent: stopping before the next claim", budget_min)
            return False
        if last is None or _clock() - last >= WAIT_CHECK_S:
            wait_pass(ctx)
            last = _clock()
        return True

    try:
        clip_sha = junk.want_clip_sha(ctx.cfg)
    except errors.Unreachable as e:
        log.warning("process: skipping junk: %s", e)
        ctx.unreachable["junk"] = e.service
        clip_sha = ""
    workflow.drain(ctx, STAGES, between=between, clip_sha=clip_sha)
    _log_unfinished_targets(ctx)


def wait_pass(ctx: workflow.Context) -> None:
    """End the junk decision and open copy waits that are over; a pass the share cannot serve is skipped."""
    start = _clock()
    ctx.beat()
    try:
        decided = 0 if "junk" in ctx.unreachable else workflow.end_waits(ctx, "junk_decision", junk.junk_decision_over)
        copies = workflow.end_waits(ctx, "open_copy", chapter_checks.open_copy_over)
    except errors.Unreachable as e:
        log.warning("process: wait pass skipped: %s", e)
        return
    log_fn = log.info if decided or copies else log.debug
    log_fn(
        "process: wait pass: %d junk_decision and %d open_copy made ready in %.1f s",
        decided,
        copies,
        _clock() - start,
    )


def clean_scratch(cfg: config.Config) -> None:
    """Remove the chapter folders (<id>-<count>) in this machine's scratch folder and nothing else there.

    Junk review keeps its own folder in it.
    """
    root = config.abs_path(cfg["paths"]["scratch"])
    if not root.is_dir():
        return
    for entry in root.iterdir():
        if entry.is_dir() and re.fullmatch(workflow.CLAIM_NAME, entry.name):
            shutil.rmtree(entry)


def _keep_staging_entry(cfg: config.Config, entry: Path, named: set[str]) -> bool:
    if config.to_stored(cfg, entry) in named:
        return True
    if entry.name.endswith(".cbz.cd.bak"):
        cbz_entry = entry.with_name(entry.name.removesuffix(".cd.bak"))
        return config.to_stored(cfg, cbz_entry) in named and errors.exists(cbz_entry)
    return False


def clean_staging(ctx: workflow.Context) -> None:
    """Delete a staged .cbz no chapter names, or leftover .part/.cd.bak files, once a day old.

    A run whose claim was freed may have left one; the owner file and anything else in the staging folder are kept. A
    file another machine's process start deleted first is skipped.
    """
    root = config.abs_path(ctx.cfg["paths"]["staging"])
    named = {row[0] for row in ctx.conn.execute("SELECT staged_path FROM chapter WHERE staged_path IS NOT NULL")}
    # a queued rewrite's staged file belongs to its published file's row, whatever became of its chapter
    named |= {
        row[0] for row in ctx.conn.execute("SELECT pending_staged FROM published_file WHERE pending_path IS NOT NULL")
    }
    cutoff = time.time() - STAGED_KEEP_S
    suffixes = (".cbz", ".cbz.part", ".cbz.cd.bak", ".cbz.cd.bak.part")
    for entry in root.iterdir():
        if not entry.name.endswith(suffixes) or _keep_staging_entry(ctx.cfg, entry, named):
            continue
        try:
            if entry.stat().st_mtime >= cutoff:
                continue
            entry.unlink()
        except FileNotFoundError as e:
            if errors.dropped_share(e):
                raise
            continue
        log.info("process: deleted %s: staged by a run whose claim was freed", entry)
