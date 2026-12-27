"""Part intake (SPEC "Parts"): discovers new downloads, queues adopted files' conversions, then works the chapters.

It takes the chapters through discover and validate, picked by priority as process and export pick them: every
download before any conversion (SPEC "State").
"""

import logging

from manga_pipeline import config, conversions, db, discovery, incidents, redownload, workflow
from manga_pipeline.metadata import check, step
from manga_pipeline.stages import discover, validate

log = logging.getLogger(__name__)
STAGES = {"discover": discover.run, "validate": validate.run}


def run(cfg: config.Config, conn: db.Connection, *, scheduled: bool = False) -> None:
    """conn: the command's connection, holding its run lock (cli.main)."""
    workflow.run_part(workflow.context(cfg, conn, "intake", scheduled=scheduled), work)


def work(ctx: workflow.Context) -> None:
    """Run 1 intake pass: sync library, discover downloads, check/admit new series, queue conversions, then drain.

    The waits for a re-download, a baseline and a metadata check are ended on the way; the link folders no open
    chapter uses are removed before the queue; the chapters go through discover and validate by priority. Kavita
    refusing the API key anywhere in the run queues the key incident at its end (SPEC "Needs human").
    """
    terminated = False
    try:
        # Before discovery, so a re-download that ended is judged by validate, not listed as a new download.
        try:
            workflow.end_waits(ctx, "suwayomi_download", redownload.wait_over, transient=step.CHECK_FAILURES)
        except step.CHECK_FAILURES as e:
            if isinstance(e, workflow.Unreachable) and e.service == workflow.SHARE:
                raise
            log.warning("%s: suwayomi_download wait check skipped: %s", ctx.part, e)
        with workflow.share_errors():
            synced = step.sync_and_sweep(ctx)
            pending_new = discovery.scan(ctx)
            if synced:
                admitted = step.checks_and_admit(ctx, ctx.sources)
                if admitted and pending_new:
                    discovery.record_admitted(ctx, pending_new, admitted)
            workflow.end_waits(ctx, "baseline", validate.baseline_over)
        workflow.end_waits(ctx, "metadata_check", check.completed)
        conversions.clean_links(ctx.cfg, ctx.conn)
        conversions.queue(ctx.cfg, ctx.conn)
        workflow.drain(ctx, STAGES)
    except SystemExit:
        terminated = True
        raise
    finally:
        if not terminated:
            incidents.check_key_refused(ctx.conn, ctx.kavita)
