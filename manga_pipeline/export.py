"""Part export (SPEC "Parts", "Publishing").

Empties expired retention files and unnamed dossiers, adds ComicInfo.xml, publishes series
by series (each Kavita series only while its files lie in its recorded folder), then does what needs Kavita: ends
kavita_scan waits, confirms, publishes the new series that are ready, writes series fields when no scan is awaited, and
requests at most 1 library scan. Last, it sends the queued reports to Discord (SPEC "Needs human").
"""

import contextlib
import dataclasses
import logging
import shutil
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path, PurePosixPath

from manga_pipeline import (
    config,
    conversions,
    db,
    errors,
    incidents,
    joins,
    kavita_link,
    notify,
    preflight,
    rename,
    retention,
    rework,
    rewrite,
    workflow,
)
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.db import sql
from manga_pipeline.junk import dossier_store, reach
from manga_pipeline.metadata import kavita_write
from manga_pipeline.stages import comicinfo, confirm, publish

log = logging.getLogger(__name__)

REQUESTED_AT = "export.kavita_scan_requested_at"  # meta: when the last library scan request succeeded
RETENTION_PURGED_AT = "export.retention_purged_at"  # meta: when retention.purge last ran (retention_days > 0)
PURGE_INTERVAL = timedelta(hours=24)


def run(cfg: config.Config, conn: db.Connection, *, scheduled: bool = False) -> None:
    """conn: the command's connection, holding its run lock (cli.main)."""
    workflow.run_part(workflow.context(cfg, conn, "export", scheduled=scheduled), work)


def work(ctx: workflow.Context) -> None:
    """Do 1 export run's work in the order the module docstring gives, then send the queued reports.

    The reports go even when the work ended early (SPEC "Needs human"); the run's result then records the send too.
    """
    terminated = False
    failed = True
    try:
        _work(ctx)
    except SystemExit:
        terminated = True
        raise
    except workflow.Unreachable:
        failed = False
        raise
    else:
        failed = False
    finally:
        if not terminated:
            try:
                incidents.check_key_refused(ctx.conn, ctx.kavita)
                notify.send(ctx.conn, ctx.discord, digest_over=ctx.cfg["notify"]["digest_over"])
            except db.Error as e:
                if not failed:
                    raise
                log.warning("%s: cleanup skipped after error: %s", ctx.part, e)


def _purge_retention(ctx: workflow.Context) -> None:
    """Purge expired retention files every run at retention_days 0, else at most once per PURGE_INTERVAL."""
    if ctx.cfg["export"]["retention_days"] == 0:
        with workflow.share_errors():
            retention.purge(ctx.cfg, protected=retention.protected_paths(ctx.cfg, ctx.conn))
        return
    now = db.now(ctx.conn)
    last = db.meta_get(ctx.conn, RETENTION_PURGED_AT)
    if last is not None and last > workflow.after(now, -PURGE_INTERVAL):
        return
    with workflow.share_errors():
        retention.purge(ctx.cfg, protected=retention.protected_paths(ctx.cfg, ctx.conn))
    with db.transaction(ctx.conn):
        db.meta_set(ctx.conn, RETENTION_PURGED_AT, now)


def _work(ctx: workflow.Context) -> None:
    """Do the run's work; the retroactive rewrites run in it too (SPEC "Retroactive updates")."""
    workflow.free_dead_claims(ctx.conn)
    _purge_retention(ctx)
    clean_dossiers(ctx)
    ctx.beat()
    # The comparison (SPEC "Retroactive updates"): rewrite chapters for comicinfo and publish below
    with workflow.share_errors():
        rewrite.compare(ctx)
    ctx.beat()
    with workflow.share_errors():
        drain_reach(ctx)
    joins.queue(ctx)  # SPEC "Split chapters": under the same cap
    ctx.beat()
    workflow.drain(ctx, {"comicinfo": _comicinfo})
    if not workflow.paused(ctx):
        for series_id in workflow.series_with_ready(ctx, ("publish",)):
            if workflow.paused(ctx):
                break
            # A new series Kavita does not hold yet is published by new_series (SPEC "Publishing": it lands whole)
            if not _in_kavita(ctx, series_id) or folder_moved(ctx, series_id):
                continue
            workflow.drain(ctx, {"publish": _publish}, series_id)
    # Every queued rewrite, this run's and what a crash or a reset left: 1 try a run
    finished = rewrite.finish_all(ctx)
    ctx.beat()
    checked_scans = False
    if not workflow.paused(ctx):
        # Kavita unreachable here ends the run: what is left all needs Kavita. An error reply charges its chapter and
        # ends the check for the run (SPEC "Chapter stages").
        workflow.end_waits(ctx, "kavita_scan", confirm.wait_over, stop_on=(http.HttpError,))
        # Confirm before the new series and the request: every chapter a run published before is then indexed or
        # waiting on kavita_scan, so the awaited test sees it.
        workflow.drain(ctx, {"confirm": confirm.run})
        checked_scans = True
    else:
        log.info("%s: automation paused: skipping kavita_scan waits and confirm", ctx.owner)
    with workflow.share_errors():
        new_series(ctx)
    checked_restores = False
    if not workflow.paused(ctx):
        rewrite.restore_all(ctx, skip=finished)
        checked_restores = True
        # Kavita holds series writes while its scan runs: written by a run when no scan is awaited
        if scan_awaited(ctx) is None:
            threshold = ctx.cfg["incidents"]["kavita_write_fail_threshold"]

            def _kavita_write_failing() -> None:
                log.error(
                    "%s: %d Kavita series field writes failed; queuing incident",
                    ctx.part,
                    threshold,
                )
                incidents.queue_kavita_write_failing(ctx.conn)

            with workflow.share_errors():
                failed = kavita_write.run(
                    ctx,
                    on_threshold=_kavita_write_failing,
                    threshold=threshold,
                )
            if failed is not None and failed < threshold:
                incidents.clear_kavita_write_failing(ctx.conn)
    else:
        log.info("%s: automation paused: skipping restore_all and kavita_write", ctx.owner)
    request_scan(ctx, check_scans=checked_scans, check_restores=checked_restores)


def clean_dossiers(ctx: workflow.Context) -> None:
    """Delete unnamed dossiers and remove their returned infill-audit image folders after commit."""
    if not dossier_store.unnamed_ids(ctx.conn):
        return
    with db.transaction(ctx.conn):
        removed = dossier_store.delete_unnamed(ctx.conn)
    if not removed:
        return
    cand_root = config.abs_path(ctx.cfg["paths"]["candidates"]).resolve()
    with workflow.share_errors():
        for rel in removed:
            target = (cand_root / rel).resolve()
            if not target.is_relative_to(cand_root) or target == cand_root:
                log.warning("export: refusing to remove infill-audit path outside candidates root: %r", rel)
                continue
            with contextlib.suppress(FileNotFoundError):
                shutil.rmtree(target)


# A stage a new series' chapter is still on its way through (SPEC "Publishing": it lands whole)
BEFORE_PUBLISH = workflow.STAGES[: workflow.STAGES.index("publish")]


def new_series(ctx: workflow.Context) -> None:
    """Publish each new series Kavita does not hold that is ready, in a run where no scan is awaited.

    Ready: none of its chapters ready or claimed before publish, and its batch open (nothing published, or not yet
    followed by a scan request). Every one ready lands under the run's 1 library scan.
    """
    if scan_awaited(ctx) is not None:
        return
    for series_id in workflow.series_with_ready(ctx, ("publish",)):
        series = db.one_row(
            ctx.conn,
            """SELECT s.*, EXISTS (SELECT 1 FROM chapter c WHERE c.series_id = s.id
                    AND c.status IN ('ready', 'claimed') AND c.stage = ANY(%s::text[])) AS on_its_way,
                EXISTS (SELECT 1 FROM published_file p WHERE p.series_id = s.id) AS published
            FROM series s WHERE s.id = %s""",
            (list(BEFORE_PUBLISH), series_id),
        )
        if series["kavita_series_id"] is not None or series["on_its_way"]:
            continue
        if series["published"] and not series["scan_due"]:
            continue  # its batch's scan is requested: the rest waits for its Kavita id
        if not series["published"] and workflow.paused(ctx):
            continue  # when paused, only finish a new series that already started landing
        if _folder_ready(ctx, series):
            # A new series that started landing must finish landing whole (SPEC "Publishing").
            workflow.drain(dataclasses.replace(ctx, scheduled=False), {"publish": publish.run}, series_id)


def _folder_ready(ctx: workflow.Context, series: db.Row) -> bool:
    """Create the series' folder, or check the one there holds only its own files.

    A share not mounted (preflight.share_present: paths.library can be the mount point itself) is the share's problem:
    Unreachable("share").

    Its own: those it published and those a crash left placed but unrecorded (a chapter at publish whose staged file
    is gone and whose file has its staged size, or whose staged file still shares the target's inode); anything else,
    or a folder that cannot be made or read, makes the series needs_human.
    """
    folder = config.to_local(ctx.cfg, series["folder"])
    try:
        if not errors.exists(folder):
            if not preflight.share_present(ctx.cfg):  # never a series' problem, and never a folder on the local disk
                raise workflow.Unreachable(workflow.SHARE, "share not mounted")
            folder.mkdir(parents=True)
            return True
        names = [p.name for p in folder.iterdir()]
        own = _own_files(ctx, series, folder)
    except OSError as e:
        if errors.is_share_error(e):
            raise  # the share: the run's problem (share_errors)
        return _hold(ctx, series, f"folder {series['folder']} cannot be made or read: {e}")
    foreign = sorted(n for n in names if n.lower().endswith(".cbz") and n not in own)
    if not foreign:
        return True
    listed = ", ".join(foreign[:3])
    return _hold(ctx, series, f"folder {series['folder']} holds files the pipeline did not publish: {listed}")


def _own_files(ctx: workflow.Context, series: db.Row, folder: Path) -> set[str]:
    """Names of the files the series published, and of those a crash left placed in but unrecorded."""
    own = {
        PurePosixPath(r[0]).name
        for r in ctx.conn.execute("SELECT library_path FROM published_file WHERE series_id = %s", (series["id"],))
    }
    for chapter in ctx.conn.execute(
        """SELECT staged_path, staged_size, library_path FROM chapter
        WHERE series_id = %s AND stage = 'publish' AND library_path IS NOT NULL""",
        (series["id"],),
    ):
        target = folder / PurePosixPath(chapter["library_path"]).name
        staged = config.to_local(ctx.cfg, chapter["staged_path"])
        staged_exists = errors.exists(staged)
        if errors.exists(target) and (
            (not staged_exists and target.stat().st_size == chapter["staged_size"])
            or (staged_exists and target.samefile(staged))
        ):
            own.add(target.name)
    return own


def _hold(ctx: workflow.Context, series: db.Row, reason: str) -> bool:
    with db.transaction(ctx.conn):
        workflow.needs_human(ctx.conn, "series", series["id"], reason)
    log.warning("%s: series %s (%s): %s", ctx.part, series["id"], series["name"], reason)
    return False


class _DrainState:
    def __init__(self, cap: int, conn: db.Connection) -> None:
        self.cap = cap
        self.rebuild_full = (
            db.one_row(conn, sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(conversions.OPEN))[0] >= cap
        )
        self.rework_full = rewrite.in_flight_count(conn) >= cap
        self.chapters_cache: dict[int, dict[str, list[db.Row]]] = {}
        self.rebuilt = 0
        self.reworked = 0


def _try_rebuild_reach(
    ctx: workflow.Context,
    file_id: int,
    state: _DrainState,
    clear: Callable[[db.Connection, int], object],
) -> bool:
    if state.rebuild_full:
        return True
    status, why = conversions.rebuild_for_reach(
        ctx.cfg, ctx.conn, file_id, conversions.ReachRebuildOpts(state.cap, clear, state.chapters_cache)
    )
    if status == "queued":
        state.rebuilt += 1
        return True
    if status == "cap":
        state.rebuild_full = True
        return True
    if status == "skip":
        log.info("%s: reach file %s skipped for rebuild (%s)", ctx.part, file_id, why)
        return True
    log.info("%s: reach file %s unrebuildable (%s); falling back to rework", ctx.part, file_id, why)
    return False


def _drain_one_reach(ctx: workflow.Context, row: db.Row, state: _DrainState) -> None:
    conn, cfg, file_id = ctx.conn, ctx.cfg, int(row["id"])

    def _clear(c: db.Connection, fid: int) -> None:
        reach.clear_files(c, [fid])

    if rework.has_on_disk_original(cfg, row) and _try_rebuild_reach(ctx, file_id, state, _clear):
        return
    if state.rework_full:
        return
    if rework.queue(cfg, conn, [file_id], rework.QueueOptions(cap=state.cap, after_insert=_clear, quiet=True)):
        state.reworked += 1
    elif rewrite.in_flight_count(conn) >= state.cap:
        state.rework_full = True


def drain_reach(ctx: workflow.Context) -> None:
    """Drain open `reach` entries into rebuilds (with on-disk original) or reworks under dual existing caps."""
    cap = ctx.cfg["export"]["rewrites_open"]
    if cap <= 0:
        return
    state = _DrainState(cap, ctx.conn)
    if state.rebuild_full and state.rework_full:
        return
    rows = ctx.conn.execute(
        sql.SQL("""SELECT p.id, p.origin, p.original, p.source_name, p.joined_parts
        FROM (
            SELECT published_file_id, min(listed_at) AS first_listed
            FROM reach
            GROUP BY published_file_id
        ) r
        JOIN published_file p ON p.id = r.published_file_id
        JOIN series s ON s.id = p.series_id
        WHERE p.state = 'confirmed' AND s.status = 'ok' AND {scope} AND NOT {busy} AND p.origin <> 'library'
        ORDER BY r.first_listed, p.id""").format(
            scope=workflow.SCOPE,
            busy=rewrite.BUSY.format(p=sql.Identifier("p")),
        ),
        workflow.scope_params(ctx.cfg),
    ).fetchall()
    for row in rows:
        ctx.beat()
        if state.rebuild_full and state.rework_full:
            break
        _drain_one_reach(ctx, row, state)
    if state.rebuilt or state.reworked:
        log.info("%s: drained reach: %d rebuild(s), %d rework(s) queued", ctx.part, state.rebuilt, state.reworked)


def _comicinfo(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    if chapter["join_parts"] is not None:
        return joins.comicinfo_run(ctx, chapter)
    if rework.is_rework(chapter):
        return rework.comicinfo_run(ctx, chapter)
    return (rewrite.comicinfo_run if chapter["kind"] == "rewrite" else comicinfo.run)(ctx, chapter)


def _publish(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    # a rework, rewrite, or better copy queues on its file's row (SPEC "Retroactive updates")
    if rework.is_rework(chapter):
        return rework.publish_run(ctx, chapter)
    return (rewrite.publish_run if chapter["published_file_id"] is not None else publish.run)(ctx, chapter)


def _in_kavita(ctx: workflow.Context, series_id: int) -> bool:
    row = db.one_row(ctx.conn, "SELECT kavita_series_id FROM series WHERE id = %s", (series_id,))
    return row["kavita_series_id"] is not None


def folder_moved(ctx: workflow.Context, series_id: int) -> bool:
    """Return whether a Kavita series' files lie elsewhere than its recorded folder (or in no single folder).

    Then the series is needs_human, naming both, and nothing is published into it. When Kavita's folder is the series'
    `series rename` target (override-file share read wrapped in `workflow.share_errors`), ready chapters at publish are
    rewound to comicinfo so `retry --series` then `series rename` can finish it. An `http.HttpError` from Kavita's
    series or folder lookup logs a warning and skips publishing that series for the run while leaving it `ok`. A new
    series (no Kavita id) is not checked, nor one Kavita no longer holds (confirm reports that, with its fix).
    """
    series = db.one_row(ctx.conn, "SELECT * FROM series WHERE id = %s", (series_id,))
    kid = series["kavita_series_id"]
    if kid is None:
        return False
    is_target = False
    try:
        if (kavita := ctx.kavita.series(kid)) is None:
            return False
        found = kavita_link.library_folder(ctx.cfg, ctx.kavita.series_folder(kid))
    except http.HttpError as e:
        log.warning(
            "%s: series %s (%s): folder check failed (%s); skipping publish this run",
            ctx.part,
            series_id,
            series["name"],
            e,
        )
        return True
    except (kavita_client.FolderError, config.PathError, ValueError) as e:  # ValueError: a path under no map prefix
        reason = f"its folder is {series['folder']}, but {e}"
    else:
        if found == series["folder"]:
            return False
        reason = f"its folder is {series['folder']}, but Kavita holds its files in {found}"
        with workflow.share_errors():
            is_target = rename.target_folder(ctx.cfg, ctx.conn, series, kavita) == found
    hint = "retry --series, then series rename" if is_target else "series link, then retry --series"
    reason += f": nothing is published into it ({hint})"
    stale: list[str] = []
    with db.transaction(ctx.conn):
        if is_target:
            stale = workflow.rewind_publish(ctx.conn, series_id)
        workflow.needs_human(ctx.conn, "series", series_id, reason)
    if stale:
        with workflow.share_errors():
            for path in stale:
                config.to_local(ctx.cfg, path).unlink(missing_ok=True)
    log.warning("%s: series %s (%s): %s", ctx.part, series_id, series["name"], reason)
    return True


def _is_awaited(ctx: workflow.Context, previous: str | None, waiting: int) -> bool:
    """Return whether a library scan requested at `previous` is still awaited by `waiting` chapters."""
    if previous is None or waiting <= 0:
        return False
    cutoff = workflow.after(db.now(ctx.conn), -timedelta(minutes=ctx.cfg["kavita"]["rescan_after_minutes"]))
    return previous > cutoff


def scan_awaited(ctx: workflow.Context) -> str | None:
    """Return the time of the last library scan request while it is still awaited, else None.

    Awaited: less than kavita.rescan_after_minutes ago, with chapters still waiting on kavita_scan.
    """
    previous = db.meta_get(ctx.conn, REQUESTED_AT)
    return previous if _is_awaited(ctx, previous, _waiting(ctx)) else None


def _chapter_waiting(ctx: workflow.Context) -> int:
    """Chapters waiting on kavita_scan."""
    return db.one_row(
        ctx.conn,
        sql.SQL("""SELECT COUNT(*) FROM chapter c JOIN series s ON s.id = c.series_id
        WHERE c.status = 'waiting' AND c.waiting_on = 'kavita_scan' AND s.status = 'ok' AND {scope}""").format(
            scope=workflow.SCOPE
        ),
        workflow.scope_params(ctx.cfg),
    )[0]


def _waiting(ctx: workflow.Context) -> int:
    """Chapters waiting on kavita_scan, and rewritten files waiting for Kavita to re-read them."""
    return rewrite.waiting(ctx) + _chapter_waiting(ctx)


def request_scan(ctx: workflow.Context, *, check_scans: bool = True, check_restores: bool = True) -> None:
    """Request at most 1 library scan per run, never while one is awaited.

    Awaited: requested less than kavita.rescan_after_minutes ago with chapters still waiting on kavita_scan. Requested
    when a publish made a scan due or checked waits remain (`check_scans` / `check_restores` are false when a paused
    scheduled run skipped those checks, so unchecked waits never trigger a scan, touch files, or spend attempts).
    A repeat request charges 1 attempt to each checked wait already open at the previous one. A failed request writes
    nothing and is decided again by the next run.
    """
    minutes = ctx.cfg["kavita"]["rescan_after_minutes"]
    previous = db.meta_get(ctx.conn, REQUESTED_AT)
    rewrite_waiting = rewrite.waiting(ctx)
    chapter_waiting = _chapter_waiting(ctx)
    waiting = rewrite_waiting + chapter_waiting
    if _is_awaited(ctx, previous, waiting):
        log.debug("%s: library scan requested at %s still awaited (%d chapter(s) wait)", ctx.part, previous, waiting)
        return
    due = db.one_row(
        ctx.conn,
        sql.SQL("SELECT EXISTS (SELECT 1 FROM series s WHERE s.scan_due = 1 AND {scope})").format(scope=workflow.SCOPE),
        workflow.scope_params(ctx.cfg),
    )[0]
    needed_waiting = (rewrite_waiting if check_restores else 0) + (chapter_waiting if check_scans else 0)
    if not (due or needed_waiting):
        return
    if previous is not None and check_restores:
        touched = rewrite.touch_waiting(ctx, previous)
        if touched:
            log.info("%s: %d rewritten file(s) not re-read touched", ctx.part, touched)
    try:
        ctx.kavita.scan_library(ctx.cfg["kavita"]["library_id"])
    except http.HttpError as e:
        log.exception("%s: library scan request failed", ctx.part)
        service, reason = "kavita", f"library scan request failed: {e}"
        raise workflow.Unreachable(service, reason) from e
    requested = db.now(ctx.conn)  # 1 stamp: a charged chapter must not count as waiting since after the request
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            sql.SQL("UPDATE series s SET scan_due = 0 WHERE s.scan_due = 1 AND {scope}").format(scope=workflow.SCOPE),
            workflow.scope_params(ctx.cfg),
        )
        db.meta_set(ctx.conn, REQUESTED_AT, requested)
        charged = 0
        if previous is not None:
            if check_scans:
                reason = f"not indexed {minutes} minutes after the library scan request"
                charged += workflow.charge_waits(ctx, "kavita_scan", reason, previous, requested)
            if check_restores:
                charged += rewrite.charge_waits(ctx, previous, requested)
    log.info("%s: library scan requested", ctx.part)
    if charged:
        log.warning("%s: %d chapter(s) still not indexed charged 1 attempt", ctx.part, charged)
