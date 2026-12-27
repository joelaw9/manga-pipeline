"""Part process (SPEC "Parts"): junk, then convert, picking by priority after every chapter.

A series' ready junk stage chapters are all scanned before any is decided, and all run before any of it converts
(workflow.claim), with 1 exception: a download does not wait for its series' adopted files' conversions to be scanned
or decided (its own chapter's adopted file still to be converted it waits for: library_copy.judge), while those
conversions wait for every ready junk-stage chapter of the series (SPEC "State"), and are picked after every other
chapter. First it removes what a killed run of it left: chapter scratch folders on this
machine, and staged files no chapter names (SPEC "Conversion"). junk review cleans up the junk candidates (SPEC "Junk
decisions").
"""

import logging
import re
import shutil
import time
from pathlib import Path

from manga_pipeline import chapter_checks, config, db, errors, rework, rewrite_covers, workflow
from manga_pipeline.stages import convert, junk

log = logging.getLogger(__name__)


def _junk(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    """Run non-junk checks around the junk stage (SPEC "Chapter stages", "Library copies")."""
    if not rework.is_rework(chapter) and (early := chapter_checks.before_junk(ctx, chapter)):
        return early
    result = junk.run(ctx, chapter)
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
RUN_BUDGET_S = 3 * 3600  # a run stops claiming after this long: it ends before the machines' 4-hour kill
_clock = time.monotonic  # the wait passes' and the run budget's clock (a test patches it)


def run(cfg: config.Config, conn: db.Connection, *, scheduled: bool = False) -> None:
    """conn: the command's connection, holding its run lock (cli.main)."""
    workflow.run_part(workflow.context(cfg, conn, "process", scheduled=scheduled), work)


def work(ctx: workflow.Context) -> None:
    """Do the part's work: remove a killed run's leftovers, then drain with wait passes (SPEC "Parts").

    A wait pass runs before the first claim and again before a claim once WAIT_CHECK_S have passed since the last one
    ended. Once RUN_BUDGET_S have passed since the run began, no chapter is claimed and the drain ends.
    """
    start = _clock()
    with workflow.share_errors():
        clean_scratch(ctx.cfg)
        clean_staging(ctx)
    last: float | None = None

    def between() -> bool:
        nonlocal last
        if _clock() - start >= RUN_BUDGET_S:
            log.info("process: run budget of %d h spent: stopping before the next claim", RUN_BUDGET_S // 3600)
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


def wait_pass(ctx: workflow.Context) -> None:
    """End the junk decision and open copy waits that are over; a pass the share cannot serve is skipped."""
    start = _clock()
    try:
        decided = 0 if "junk" in ctx.unreachable else workflow.end_waits(ctx, "junk_decision", junk.junk_decision_over)
        copies = workflow.end_waits(ctx, "open_copy", chapter_checks.open_copy_over)
    except errors.Unreachable as e:
        log.warning("process: wait pass skipped: %s", e)
        return
    log.info(
        "process: wait pass: %d junk_decision and %d open_copy made ready in %.1f s",
        decided,
        copies,
        _clock() - start,
    )


def clean_scratch(cfg: config.Config) -> None:
    """Remove the chapter folders (<id>-<count>) in this machine's scratch folder and nothing else there.

    Junk review keeps its own folder in it. Not with lock.enabled false: another run may be using them.
    """
    if not cfg["lock"]["enabled"]:
        return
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
