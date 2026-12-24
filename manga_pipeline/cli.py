"""Command-line entry point, `python -m manga_pipeline.cli` (SPEC "CLI", "Run lock", "Logging", "Preflight").

COMMANDS is the command table: each command's locks, log file, preflight checks and handler. Every command runs in
the same order: config, its connection and locks (a command with locks), logging, its checks, the schema steps (a
command with locks), its handler. A run the timers or tasks start (--scheduled, an automated command only) first
holds lock.AUTOMATION and reads the automation's pause: paused, it ends there (SPEC "Parts").
"""

import argparse
import contextlib
import io
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from manga_pipeline import (
    archive,
    config,
    conversions,
    db,
    doctor,
    errors,
    export,
    file_remove,
    hand_edits,
    handled,
    identify,
    incidents,
    intake,
    library_copy,
    lock,
    logs,
    page_crop,
    page_removal,
    pause,
    preflight,
    process,
    rename,
    report,
    restore,
    retention,
    rework,
    rewrite,
    rewrite_sweep,
    smoke,
    source_review,
    source_sample,
    state,
    status,
    strip_cut,
    volumes,
    workflow,
)
from manga_pipeline.clients import kavita, suwayomi
from manga_pipeline.db import sql
from manga_pipeline.junk import (
    backup,
    blank,
    check,
    cut,
    decision_store,
    dossier_store,
    inspect_pages,
    offer,
    question_store,
    reach,
    redecide,
    resolve_run,
    resolver_store,
    review,
    review_run,
    show,
    sweep,
    where,
)
from manga_pipeline.metadata import human, naming

# Not __name__: under python -m it is "__main__", outside the package logger that logs.setup configures.
log = logging.getLogger("manga_pipeline.cli")
DESCRIPTION = "Suwayomi to Kavita manga pipeline: junk removal, metadata, bad-download repair, AVIF conversion"
# Every command that takes a lock but state version runs these.
LOCKED_CHECKS = (
    preflight.PYTHON_VERSION,
    preflight.FREE_SPACE,
    preflight.FOLDER_LAYOUT,
    preflight.SHARE_FOLDERS_PRESENT,
)
PART_CHECKS = (
    *LOCKED_CHECKS,
    preflight.SHARE_SPACE,
    preflight.WORKFLOW_SETTINGS,
    preflight.SHARE_OWNERSHIP,
    preflight.FLEET_VERSION,
)
# process runs OCR and the image tools and scorer; it reaches no service.
PROCESS_CHECKS = (
    *PART_CHECKS,
    preflight.OCR_DEVICE,
    preflight.ML_MODEL,
    preflight.JUNK_WORD_LISTS,
    preflight.IMAGE_TOOLS,
    preflight.SCORER,
    preflight.SCRATCH_SPACE,
    preflight.LONG_PATHS,
    preflight.NAMING_OVERRIDES,
)
# intake and export reach Suwayomi and Kavita; every part reads the naming overrides.
INTAKE_CHECKS = (*PART_CHECKS, preflight.SERVICE_SETTINGS, preflight.NAMING_OVERRIDES)
EXPORT_CHECKS = (*PART_CHECKS, preflight.SERVICE_SETTINGS, preflight.NAMING_OVERRIDES, preflight.DISCORD_SETTINGS)
RESET_CHECKS = (*LOCKED_CHECKS, preflight.SHARE_OWNERSHIP)
# state adopt writes the owner file, so it cannot require one; it needs the folder the file goes in.
ADOPT_CHECKS = (*LOCKED_CHECKS, preflight.STAGING_FOLDER)
# junk review reads the candidates on the share and starts Claude.
REVIEW_CHECKS = (
    *LOCKED_CHECKS,
    preflight.WORKFLOW_SETTINGS,
    preflight.SHARE_OWNERSHIP,
    preflight.FLEET_VERSION,
    preflight.CLAUDE_SETTINGS,
    preflight.ML_MODEL_SOFT,
)
# junk resolve runs Claude's geometry resolver under its own lock, timer, and scratch folder.
RESOLVE_CHECKS = (
    *LOCKED_CHECKS,
    preflight.WORKFLOW_SETTINGS,
    preflight.SHARE_OWNERSHIP,
    preflight.FLEET_VERSION,
    preflight.CLAUDE_SETTINGS,
    preflight.SCRATCH_SPACE,
    preflight.OCR_DEVICE,
)
# junk cut reads downloads and retention originals on the share, extracts them into the scratch folder, and scans a
# named chapter that holds no current scan again (OCR); it writes decisions, so it checks the fleet's version.
CUT_CHECKS = (*LOCKED_CHECKS, preflight.FLEET_VERSION, preflight.SCRATCH_SPACE, preflight.OCR_DEVICE)
# junk blank reads a download or its kept copy on the share and writes a sheet and a decision's kept images.
BLANK_CHECKS = (*LOCKED_CHECKS, preflight.FLEET_VERSION, preflight.SCRATCH_SPACE)
REMOVE_CHECKS = (*LOCKED_CHECKS, preflight.WORKFLOW_SETTINGS, preflight.SHARE_OWNERSHIP)
# junk inspect reads downloads and retention originals on the share and writes sheets (no OCR).
INSPECT_CHECKS = (*LOCKED_CHECKS, preflight.SCRATCH_SPACE)
# junk sweep reads the published files on the share and extracts them into the scratch folder.
SHARE_READ_CHECKS = (preflight.WORKFLOW_SETTINGS, preflight.SHARE_FOLDERS_PRESENT, preflight.SCRATCH_SPACE)
# junk check also selects candidates (the word lists) and reads the series' override files.
CHECK_CHECKS = (*SHARE_READ_CHECKS, preflight.JUNK_WORD_LISTS, preflight.NAMING_OVERRIDES)
# state version digests the program, the shared settings, the packages and the tools of this machine.
VERSION_CHECKS = (preflight.PYTHON_VERSION, preflight.FREE_SPACE, preflight.IMAGE_TOOLS, preflight.SCORER)
# watch takes no lock and touches no folder: it needs only the database and a webhook, so it still runs when every
# part stops at its preflight.
WATCH_CHECKS = (preflight.PYTHON_VERSION, preflight.DISCORD_SETTINGS, preflight.DISCORD_WEBHOOK)
# smoke takes no lock and touches no folder: it needs only what the clients and scope read.
SMOKE_CHECKS = (preflight.WORKFLOW_SETTINGS, preflight.SERVICE_SETTINGS)
DOCTOR_CHECKS = (*SMOKE_CHECKS, preflight.SHARE_FOLDERS_PRESENT, preflight.NAMING_OVERRIDES)
# series link reads both services and writes 1 series' link: what the clients and scope read.
LINK_CHECKS = SMOKE_CHECKS
# series edit reads the series' open downloads on the share and its override file to name its chapters.
EDIT_CHECKS = (preflight.WORKFLOW_SETTINGS, preflight.SHARE_FOLDERS_PRESENT, preflight.NAMING_OVERRIDES)
# series names reads Kavita, the override files and every file of a series due a rename; series rename writes them.
NAMES_CHECKS = (*EDIT_CHECKS, preflight.SERVICE_SETTINGS)
RENAME_CHECKS = tuple(dict.fromkeys((*RESET_CHECKS, *NAMES_CHECKS)))
# source survey, measure, search and candidates read the clients and scope; survey and measure read library
# files.
SOURCE_READ_CHECKS = SMOKE_CHECKS
SOURCE_MEASURE_CHECKS = (*SMOKE_CHECKS, preflight.SHARE_FOLDERS_PRESENT)
# rewrite rebuild reads originals in retention and queues work that keeps the replaced files there.
REBUILD_CHECKS = (preflight.WORKFLOW_SETTINGS, preflight.SHARE_FOLDERS_PRESENT, preflight.SHARE_SPACE)
# rewrite restore reads previous versions in retention and Kavita's progress, and queues work that keeps the files.
RESTORE_CHECKS = (*REBUILD_CHECKS, preflight.SERVICE_SETTINGS)
# rewrite remove-pages writes the copy into staging (as file remove writes on the share), reads Kavita, and its
# --dry-run writes PNGs into the scratch folder.
REMOVE_PAGES_CHECKS = (*REMOVE_CHECKS, preflight.SHARE_SPACE, preflight.SERVICE_SETTINGS, preflight.SCRATCH_SPACE)
# rewrite sweep runs junk sweep's scan (naming overrides, scratch) and queues re-encoded cuts/crops (tools, scorer).
SWEEP_CHECKS = (*REMOVE_PAGES_CHECKS, preflight.NAMING_OVERRIDES, preflight.IMAGE_TOOLS, preflight.SCORER)
# source sample reads library files and runs the junk stage's scan and OCR in the scratch folder.
SAMPLE_CHECKS = (
    *LOCKED_CHECKS,
    preflight.WORKFLOW_SETTINGS,
    preflight.FLEET_VERSION,
    preflight.SERVICE_SETTINGS,
    preflight.OCR_DEVICE,
    preflight.JUNK_WORD_LISTS,
    preflight.SCRATCH_SPACE,
)


@dataclass(frozen=True)
class Command:
    """1 row of the command table: a command's locks, idle mode, log file, preflight checks and handler."""

    locks: tuple[str, ...]  # run locks taken for the run (a part's name stands for workflow.owner of it); empty = none
    idle: str | None  # how the run holds lock.IDLE: lock.SHARED, lock.EXCLUSIVE or None
    log: str | None  # log file name (<log>.log); None = console only
    checks: tuple[preflight.Check, ...]
    # handler(cfg, args, conn): conn is the command's connection holding its locks, None for a command without any
    handler: Callable[[config.Config, argparse.Namespace, db.Connection | None], None]
    builds: bool = False  # creates the database when the server has none, and builds one holding no schema record
    automated: bool = False  # the timers and tasks start it (--scheduled), so the automation's pause stops it
    extra_checks: Callable[[argparse.Namespace], tuple[preflight.Check, ...]] | None = None

    @property
    def locked(self) -> bool:
        """Return whether the command takes any run lock: its own locks or lock.IDLE."""
        return bool(self.locks or self.idle)


def retry(cfg: config.Config, args: argparse.Namespace) -> None:
    """Make a needs_human chapter, or a series and its needs_human chapters, ready again (`retry`)."""
    with _database(cfg, "retry") as conn:
        if args.series is None:
            workflow.retry_chapter(cfg, conn, args.chapter)
            log.info("chapter %s is ready again", args.chapter)
        else:
            workflow.retry_series(cfg, conn, args.series)
            log.info("series %s and its needs_human chapters are ready again", args.series)


def _database(cfg: config.Config, what: str) -> closing[db.Connection]:
    """Return a connection to the built database, for a command that never builds one (SPEC "State")."""
    if not db.built(cfg):
        raise _no_database(cfg, what)
    return closing(db.connect(cfg))


def _no_database(cfg: config.Config, what: str) -> workflow.Refused:
    """Return the refusal of a command that finds no database built (exit 2)."""
    return workflow.Refused(f"no database {cfg['database']['name']} built yet: nothing to {what}")


def _read_only(cfg: config.Config, what: str) -> closing[db.Connection]:
    """Return a read-only connection to the built database; Refused (exit 2) when none is built."""
    if not db.built(cfg):
        raise _no_database(cfg, what)
    return closing(db.read_only(cfg))


PAUSE_POLL = 10  # seconds between state pause's looks at the scheduled runs still running
PAUSE_REPORT = 6  # looks between 2 of its progress lines (1 a minute)


def _unbuilt_refused(cfg: config.Config, what: str) -> db.Connection:
    """Open the built database and apply no schema step (any program version may); Refused when none is built."""
    try:
        return db.open_database(cfg, builds=False)
    except db.NoDatabaseError:
        raise _no_database(cfg, what) from None


def state_pause(cfg: config.Config, args: argparse.Namespace) -> None:
    """Pause the automation, then return once no scheduled run is left (`state pause`, SPEC "Run lock").

    With `--stop-runs`, ends sessions holding a part's run lock and records each as stopped first.
    """
    pause.check_locks(cfg)
    with closing(_unbuilt_refused(cfg, "pause")) as conn:
        print(f"automation paused since {pause.set_pause(conn)}")
        signalled: set[str] = set()
        if args.stop_runs:
            stopped = pause.stop_runs(conn)
            if stopped:
                signalled.update(stopped)
                print(f"stopped {len(stopped)} run(s): {', '.join(stopped)}")
        looks = 0
        while running := pause.waiting(conn):
            if args.stop_runs:
                stopped = pause.stop_runs(conn)
                newly_stopped = [o for o in stopped if o not in signalled]
                if newly_stopped:
                    signalled.update(newly_stopped)
                    print(f"stopped {len(newly_stopped)} run(s): {', '.join(newly_stopped)}")
                    continue
            if looks % PAUSE_REPORT == 0:
                print(f"waiting for {running} scheduled run(s) to end")
            looks += 1
            time.sleep(PAUSE_POLL)
    print("no scheduled run is running")


def state_resume(cfg: config.Config, _args: argparse.Namespace) -> None:
    """End the automation's pause (`state resume`); Refused when it is not paused."""
    with closing(_unbuilt_refused(cfg, "resume")) as conn:
        pause.resume(conn)
    print("automation resumed")


def state_retire_owner(cfg: config.Config, args: argparse.Namespace) -> None:
    """Remove a retired machine/part owner's run records from `meta` (`state retire-owner`)."""
    with _database(cfg, "retire an owner") as conn:
        deleted = state.retire_owner(conn, args.owner)
    print(f"retired {args.owner}: {deleted} key(s) removed")


def state_doctor(cfg: config.Config, _args: argparse.Namespace) -> None:
    """Run read-only drift and health checks (`state doctor`)."""
    if not db.built(cfg):
        raise _no_database(cfg, "check")
    _lines(doctor.run(cfg))


def watch(cfg: config.Config, _args: argparse.Namespace) -> None:
    """Queue the incidents found and send what is queued (`watch`, SPEC "Needs human")."""
    with _database(cfg, "watch") as conn:
        incidents.watch(cfg, conn)


def chapter_use(cfg: config.Config, args: argparse.Namespace) -> None:
    """Have a needs_human chapter re-downloaded at validate from the given Suwayomi chapter (`chapter use`)."""
    with _database(cfg, "use") as conn:
        workflow.use_chapter(conn, args.chapter, args.suwayomi_chapter)
    log.info("chapter %s will be re-downloaded from Suwayomi chapter %s", args.chapter, args.suwayomi_chapter)


def remove_files(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Take published files out of the library (`file remove`); print each removed, each not, and the series' holds.

    errors.CommandError (exit 1) when a file is listed.
    """
    locked = locked_connection(conn)
    series = file_remove.series_of(locked, args.file_ids)
    removed = listed = 0
    for ok, line in file_remove.run(cfg, locked, args.file_ids):
        print(line, flush=True)
        removed, listed = removed + ok, listed + (not ok)
    print(f"files removed {removed}, listed {listed}")
    holds = file_remove.held(locked, series)
    if holds:
        print("needs_human chapters of these series (retry or chapter drop):")
        for line in holds:
            print(f"  {line}")
    if listed:
        msg = f"{listed} file(s) not removed"
        raise errors.CommandError(msg)


def chapter_take(cfg: config.Config, args: argparse.Namespace) -> None:
    """Have a chapter held as not the same chapter replace its published file at its next junk (`chapter take`)."""
    with _database(cfg, "take") as conn:
        file = library_copy.take(cfg, conn, args.chapter)
    log.info("chapter %s will replace %s (file %s)", args.chapter, file["library_path"], file["id"])


def _drop_chapter_files(
    cfg: config.Config,
    conn: db.Connection,
    row: db.Row,
    pre_download: str | None,
    pre_digest: str | None,
) -> None:
    """Check renamed, remove staged/download files, and record a dropped chapter inside drop_chapter's transaction."""
    renamed = handled.renamed(cfg, conn, row)
    if renamed:  # a drop records its digest, and junk would then put the renamed copy aside
        msg = f"chapter {row['id']}: {renamed}: retry {row['id']} closes it and keeps that copy"
        raise workflow.Refused(msg)
    if row["staged_path"]:  # a rewrite or better copy held past convert: its staged file goes too
        config.to_local(cfg, row["staged_path"]).unlink(missing_ok=True)
    if row["kind"] == "rewrite":  # no download, nothing handled: the published file stays as it is
        return
    digest = row["content_digest"]
    if row["download_path"]:
        download = config.to_local(cfg, row["download_path"])
        if not download.is_dir():  # a directory: a conversion's link error, which intake removes once done
            if digest is None and errors.exists(download):  # held at discover, before its digest was settled
                digest = pre_digest if row["download_path"] == pre_download else archive.digest_or_none(download)
            retention.put(cfg, download)
    handled.record(conn, row["series_id"], row["identity"], "dropped", digest)


def chapter_drop(cfg: config.Config, args: argparse.Namespace) -> None:
    """Give a needs_human chapter up: its download goes the retention way, then the chapter is done.

    Pre-checks outside the write lock (and hashes an undigested discover download there so the lock is not held over a
    full CBZ read), then re-checks every droppable rule inside drop_chapter's transaction before moving files.
    """
    with _database(cfg, "drop") as conn:
        pre = workflow.droppable(conn, args.chapter)
        pre_digest = pre["content_digest"]
        pre_download = pre["download_path"]
        if pre["kind"] != "rewrite" and pre_digest is None and pre_download:
            path = config.to_local(cfg, pre_download)
            if not path.is_dir() and errors.exists(path):
                pre_digest = archive.digest_or_none(path)
        workflow.drop_chapter(
            conn, args.chapter, lambda c, row: _drop_chapter_files(cfg, c, row, pre_download, pre_digest)
        )
    log.info("chapter %s dropped", args.chapter)


def series_link(cfg: config.Config, args: argparse.Namespace) -> None:
    """Link a Suwayomi manga or a hand-placed download folder to a Kavita series (`series link`)."""
    with _database(cfg, "link") as conn:
        kavita_client = kavita.from_config(cfg)
        suwayomi_client = suwayomi.from_config(cfg)
        if args.folder is not None:
            subject = identify.folder_link_subject(cfg, suwayomi_client, args.folder)
        else:
            subject = identify.manga_link_subject(suwayomi_client, args.manga_id)
        identify.link(cfg, conn, kavita_client, args.kavita_series_id, subject)


def series_set_id(cfg: config.Config, args: argparse.Namespace) -> None:
    """Set a series' id for a metadata source by hand, or none (`series set-id`); it wins over the rest."""
    with _database(cfg, "set an id in") as conn:
        found = human.set_id(conn, args.series_id, args.source, args.id)
    log.info("series %s: %s id set to %s by hand", args.series_id, args.source, found)


def series_refetch_covers(cfg: config.Config, args: argparse.Namespace) -> None:
    """Make a series' check due now, so the next intake refreshes its volume covers (`series refetch-covers`)."""
    with _database(cfg, "refetch covers in") as conn:
        human.refetch_covers(conn, args.series_id)
        incidents.clear_sent(conn, args.series_id, incidents.FAILED_COVER)
    log.info("series %s: its check is due now: the next intake refreshes its volume covers", args.series_id)


def series_new(cfg: config.Config, args: argparse.Namespace) -> None:
    """Have a held series admitted as a new series, under --name when given (`series new`)."""
    with _database(cfg, "admit a series in") as conn:
        human.new_series(conn, args.series_id, args.name)
    log.info("series %s: to be admitted as a new series%s", args.series_id, f" as {args.name!r}" if args.name else "")


def series_edit(cfg: config.Config, args: argparse.Namespace) -> None:
    """Apply a hand-edit file of chapter titles and volumes and print the lines it reports (`series edit`)."""
    data = hand_edits.load(args.file)
    with _database(cfg, "edit") as conn:
        lines = hand_edits.apply(workflow.context(cfg, conn, "export"), data, args.series_id)
    for line in lines:
        print(line)


def series_names(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print what `series rename` would do to each series due a rename, and what stops it (read only, no lock).

    The database is read in 1 snapshot, ended before Kavita and the files are read.
    """
    with _read_only(cfg, "list") as conn:
        with conn.transaction():
            run = rename.read_db(cfg, conn, args.series_ids or None)
        planned = rename.check(workflow.context(cfg, conn, "export"), run)
    _lines(p.line() for p in planned if p.problem or p.due.any())


def series_rename(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Rename the series (SPEC "Retroactive updates", Series names), then wait for Kavita.

    errors.CommandError listing what was not done.
    """
    conn = locked_connection(conn)
    if cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: a rewritten file's original would not be kept"
        raise workflow.Refused(msg)
    ctx = workflow.context(cfg, conn, "export")
    workflow.free_dead_claims(conn, cfg)
    planned = rename.check(ctx, rename.read_db(cfg, conn, None if args.all else args.series_ids))
    outcome = rename.Outcome()
    try:
        rename.apply(ctx, planned, outcome)
    except BaseException:
        # Kavita must read what was done (a series stopped part way too: its files may be rewritten); the rerun
        # finishes the rest
        with contextlib.suppress(*rename.KAVITA_ERRORS):
            ctx.kavita.scan_library(cfg["kavita"]["library_id"])
        raise
    _lines(f"{p.line()}: done" for p in outcome.renamed)
    _lines(rename.only_lines(cfg, outcome.renamed))
    behind = rename.wait_for_kavita(ctx, outcome.moved, args.wait) if outcome.renamed or outcome.moved else []
    for p in behind:
        outcome.leave(f"series {p.series['id']}: Kavita has not followed its folder to {p.target}")
    rename.finish_names(ctx, outcome, behind)
    if outcome.left:
        msg = f"{len(outcome.left)} series not done (listed above)"
        raise errors.CommandError(msg)


def naming_diff(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print what the comparison would rewrite, and the differences 7e never applies (SPEC "Retroactive updates").

    Read-only.
    """
    with _read_only(cfg, "diff") as conn:
        ctx = workflow.context(cfg, conn, "export")
        where = sql.SQL("s.id = %(series)s") if args.series_id else sql.SQL("s.kavita_series_id IS NOT NULL")
        series_rows = conn.execute(
            sql.SQL("SELECT s.* FROM series s WHERE {where} AND {scope} ORDER BY s.id").format(
                where=where, scope=workflow.SCOPE
            ),
            {**workflow.scope_params(cfg), "series": args.series_id},
        ).fetchall()
        for series in series_rows:
            try:
                with conn.transaction():
                    queued, wants, unknown, apart, edits = rewrite.diff(ctx, series)
            except volumes.VolumeError as e:
                print(f"series {series['id']} ({series['name']}): {e}")
                continue
            if unknown:
                print(f"series {series['id']}: covers unknown (some files' covers not read yet: export reads them)")
            for path, old, new, target, cover, title in queued:
                renamed = f" -> {target}" if target != path else ""
                change = (f"volume {old or '-'} -> {new or '-'}" if old != new else f"volume {old or '-'}") + renamed
                titled = f", title {title!r}" if title is not None else ""
                print(f"series {series['id']}: {path}: {change}{titled}{f', {cover}' if cover else ''}")
            for volume in wants:
                print(f"series {series['id']}: volume {volume} cover wanted (intake fetches it)")
            for path, stored, now in apart:
                print(f"series {series['id']}: {path}: volume {stored}, the sources say {now or 'none'} (not applied)")
            for token, title, volume in edits:
                print(f"series {series['id']}: edit {token}: {hand_edits.describe(naming.Edit(title, volume))}")


def rewrite_drop(cfg: config.Config, args: argparse.Namespace) -> None:
    """Give up a stuck rewrite before its rename and delete its staged file (`rewrite drop`)."""
    with _database(cfg, "drop a rewrite in") as conn:
        row = rewrite.drop(conn, args.file_id, cfg["workflow"]["attempt_limit"])
        incidents.clear_sent(conn, args.file_id, incidents.STUCK_REWRITE)
    if row["pending_staged"]:
        config.to_local(cfg, row["pending_staged"]).unlink(missing_ok=True)
    log.info("published file %s: rewrite dropped", args.file_id)


def rewrite_rebuild(cfg: config.Config, args: argparse.Namespace) -> None:
    """Give each named pipeline file a rebuild from its original, or each dropped adopted file another conversion.

    `rewrite rebuild` prints what was queued and each file not. --offer PAGE records a `junk offer` of each rebuild
    chapter's page as it is queued. errors.CommandError (exit 1) when a file is listed; a negative or repeated PAGE is
    refused (exit 2) before anything is read.
    """
    offers: list[int] = args.offer or []
    if any(p < 0 for p in offers) or len(set(offers)) != len(offers):
        msg = f"--offer pages must be distinct and count from 0: {offers}"
        raise workflow.Refused(msg)
    with _database(cfg, "rebuild files in") as conn:
        queued, listed = conversions.rebuild(cfg, conn, args.file_ids, offers)
    print(f"rebuilds queued {len(queued)}, listed {len(listed)}")
    for line in [*queued, *listed]:
        print(line)
    if listed:
        msg = f"{len(listed)} file(s) not queued"
        raise errors.CommandError(msg)


def rewrite_restore(cfg: config.Config, args: argparse.Namespace) -> None:
    """Queue each named file's previous version back (`rewrite restore`); print what was queued and each file not.

    errors.CommandError (exit 1) when a file is listed.
    """
    with _database(cfg, "restore files in") as conn:
        queued, listed = restore.run(workflow.context(cfg, conn, "export"), args.file_ids)
    print(f"restores queued {queued}, listed {len(listed)}")
    for line in listed:
        print(line)
    if listed:
        msg = f"{len(listed)} file(s) not queued"
        raise errors.CommandError(msg)


def rewrite_remove_pages(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Queue the removal of named pages from a published file (`rewrite remove-pages`); print what was queued.

    --dry-run writes the pages and their neighbours as PNG and queues nothing; with --decide it also prints each named
    page's decision judgement without writing. --decide records series-scoped page junk decisions for later downloads
    in the queuing transaction. errors.CommandError (exit 1) when it is not queued.
    """
    locked = locked_connection(conn)
    if args.dry_run:
        _lines(page_removal.preview(cfg, locked, args.file_id, args.pages, decide=args.decide))
        return
    _lines(page_removal.run(workflow.context(cfg, locked, "export"), args.file_id, args.pages, decide=args.decide))


def _decide_checks(args: argparse.Namespace) -> list[preflight.Check]:
    """Return preflight checks required by `--decide` on `rewrite` commands (1 owner)."""
    if not args.decide:
        return []
    return [preflight.FLEET_VERSION] if args.dry_run else [preflight.FLEET_VERSION, preflight.OCR_DEVICE]


def _remove_pages_extra_checks(args: argparse.Namespace) -> tuple[preflight.Check, ...]:
    """Return flag-conditional preflight checks for `rewrite remove-pages`."""
    return tuple(_decide_checks(args))


def _reencode_extra_checks(args: argparse.Namespace) -> tuple[preflight.Check, ...]:
    """Return flag-conditional preflight checks shared by `rewrite crop-page` and `rewrite cut-strip`."""
    checks: list[preflight.Check] = [] if args.dry_run else [preflight.IMAGE_TOOLS, preflight.SCORER]
    checks.extend(_decide_checks(args))
    return tuple(checks)


def rewrite_cut_strip(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Queue cutting row ranges out of a published strip file (`rewrite cut-strip`); print what was queued.

    --dry-run writes 1 ruled PNG per merged range and queues nothing; with --decide it also prints per-block verdicts
    without writing. --decide records series-scoped block junk decisions for later downloads in the queuing
    transaction. errors.CommandError (exit 1) when it is not queued; workflow.Refused (exit 2) for bad ranges or
    export.retention_days 0.
    """
    locked = locked_connection(conn)
    if args.dry_run:
        _lines(strip_cut.preview(cfg, locked, args.file_id, args.ranges, decide=args.decide))
        return
    _lines(strip_cut.run(workflow.context(cfg, locked, "export"), args.file_id, args.ranges, decide=args.decide))


def rewrite_crop_page(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Queue cropping credit bands off named pages of a published page file (`rewrite crop-page`).

    --dry-run writes 1 ruled PNG per named page with cut lines and cut points and queues nothing; with --decide it also
    prints per-band verdicts without writing. --decide records series-scoped band junk decisions for later downloads in
    the queuing transaction. errors.CommandError (exit 1) when it is not queued; workflow.Refused (exit 2) for bad
    specs or export.retention_days 0.
    """
    locked = locked_connection(conn)
    if args.dry_run:
        _lines(page_crop.preview(cfg, locked, args.file_id, args.specs, decide=args.decide))
        return
    _lines(page_crop.run(workflow.context(cfg, locked, "export"), args.file_id, args.specs, decide=args.decide))


def rewrite_sweep_cmd(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Sweep a series' published files and queue junk removals, crops or cuts (`rewrite sweep`)."""
    locked = locked_connection(conn)
    _lines(rewrite_sweep.run(workflow.context(cfg, locked, "export"), args.series_id, args.file or None))


def rewrite_retry(cfg: config.Config, args: argparse.Namespace) -> None:
    """Have the next export try a failed rewrite again from its next step (`rewrite retry`)."""
    with _database(cfg, "retry a rewrite in") as conn:
        rewrite.retry(conn, args.file_id)
        incidents.clear_sent(conn, args.file_id, incidents.STUCK_REWRITE)
    log.info("published file %s: rewrite tried again by the next export", args.file_id)


def _lines(lines: Iterable[str]) -> None:
    for line in lines:
        print(line)


def source_survey(cfg: config.Config, _args: argparse.Namespace) -> None:
    """Print every series in scope with its combined measures and the triggers it crosses (`source survey`)."""
    with _read_only(cfg, "survey") as conn:
        _lines(source_review.survey(workflow.context(cfg, conn, "source")))


def source_measure(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print a series' published files' measures and its linked manga (`source measure`)."""
    with _read_only(cfg, "measure") as conn:
        _lines(source_review.measure(workflow.context(cfg, conn, "source"), args.series_id))


def source_search(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print what each source's search finds for a series (`source search`)."""
    with _read_only(cfg, "search") as conn:
        _lines(source_review.search(workflow.context(cfg, conn, "source"), args.series_id, args.source))


def source_candidates(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print the Suwayomi manga that may be a series, best first (`source candidates`)."""
    with _read_only(cfg, "candidates") as conn:
        _lines(source_review.candidates(workflow.context(cfg, conn, "source"), args.series_id, args.source))


def source_sample_command(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Print the better-copy rule's outcome on a manga's copies of a series' files (`source sample`)."""
    ctx = workflow.context(cfg, locked_connection(conn), "source")
    _lines(source_sample.sample(ctx, args.series_id, args.manga_id, args.chapters))


def source_switch(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Link a manga to a series and add it to Suwayomi's library (`source switch`)."""
    ctx = workflow.context(cfg, locked_connection(conn), "source")
    _lines(source_review.switch(ctx, args.series_id, args.manga_id))


def source_new(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Make a manga a new series of its own, named by the person (`source new`)."""
    ctx = workflow.context(cfg, locked_connection(conn), "source")
    _lines(source_review.new_series(ctx, args.manga_id, args.name))


def source_replace(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Queue a linked manga's copies of a series' published files (`source replace`)."""
    ctx = workflow.context(cfg, locked_connection(conn), "source")
    _lines(source_review.replace(ctx, args.series_id, args.manga_id, None if args.all else args.file, take=args.take))


def source_retire(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Take a manga out of Suwayomi's library and unlink it from a series (`source retire`)."""
    ctx = workflow.context(cfg, locked_connection(conn), "source")
    _lines(source_review.retire(ctx, args.series_id, args.manga_id))


def source_migrate(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Retire old manga, switch a series to a manga and queue its missing chapters (`source migrate`)."""
    ctx = workflow.context(cfg, locked_connection(conn), "source")
    _lines(source_review.migrate(ctx, args.series_id, args.manga_id, args.retire))


def _junk_db(cfg: config.Config) -> closing[db.Connection]:
    return _database(cfg, "list, show, decide or re-decide")


def junk_check(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print what retry or the next wait pass would make of chapters at junk (`junk check`, read only).

    errors.CommandError (exit 1) for a stored scan the decide cannot read.
    """
    with _read_only(cfg, "check") as conn:
        _lines(check.run(cfg, conn, args.chapters))


def junk_sweep(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print a series' published files whose units today's junk decisions remove (`junk sweep`, read only)."""
    with _read_only(cfg, "sweep") as conn:
        _lines(sweep.run(cfg, conn, args.series_id, args.file or None))


def junk_reach(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print published files waiting on `reach` (`junk reach`, read only)."""
    with _read_only(cfg, "read reach in") as conn:
        entries = reach.list_open(conn, series_id=args.series)
    if not entries:
        print("reach is empty")
        return
    for e in entries:
        orig = "original" if e.has_original else "no original"
        decs = ",".join(map(str, e.decision_ids))
        print(
            f"{e.published_file_id}\t{e.series_id}\t{e.series_key}\t{orig}"
            f"\tdecisions:{decs}\t{e.earliest_listed_at}\t{e.library_path}"
        )


def _audit_extra_checks(args: argparse.Namespace) -> tuple[preflight.Check, ...]:
    return (preflight.SHARE_FOLDERS_PRESENT,) if args.answer is not None else ()


def junk_audit(cfg: config.Config, args: argparse.Namespace) -> None:
    """List open `infill_audit` rows, or record an answer (`junk audit --answer DOSSIER UNIT ok|bad`)."""
    if args.answer is None:
        cand_root = config.abs_path(cfg["paths"]["candidates"])
        with _read_only(cfg, "read infill audits in") as conn:
            items = dossier_store.open_infill_audits(conn)
        if not items:
            print("no open infill audits")
            return
        for pf_id, row in items:
            folder = cand_root / row.images
            print(
                f"{row.dossier_id}\t{row.unit_no}\tfile {pf_id}\tdecision {row.decision_id}"
                f"\t{folder / 'before.png'}\t{folder / 'after.png'}"
            )
        return
    dossier_s, unit_s, answer = args.answer
    if not dossier_s.isdecimal() or not unit_s.isdecimal():
        msg = f"junk audit --answer takes DOSSIER UNIT ok|bad, got {args.answer!r}"
        raise workflow.Refused(msg)
    if answer not in dossier_store.AUDIT_ANSWERS:
        msg = f"junk audit answer must be ok or bad, got {answer!r}"
        raise workflow.Refused(msg)
    with _junk_db(cfg) as conn:
        outcome = reach.answer_infill_audit(cfg, conn, int(dossier_s), int(unit_s), answer)
    print(f"dossier {outcome.audit.dossier_id} unit {outcome.audit.unit_no}: {outcome.audit.answer}")
    if outcome.act_id is not None:
        print(
            f"junk act {outcome.act_id}: infill disabled on decision {outcome.new_decision_id}"
            f" ({outcome.reached_files} file(s) reached); undo it with junk undo {outcome.act_id}"
        )


def junk_inspect(cfg: config.Config, args: argparse.Namespace) -> None:
    """Draw a chapter's or published file's edge pages, or 1 page among its neighbours (`junk inspect`, read only)."""
    if not db.built(cfg):
        raise _no_database(cfg, "inspect")
    review_id = os.environ.get(review.REVIEW_ID_VARIABLE) or None
    if args.file:
        _lines(inspect_pages.inspect_file(cfg, args.chapter, args.page, review_id))
        return
    _lines(inspect_pages.inspect_chapter(cfg, args.chapter, args.page, review_id))


def _offer_extra_checks(args: argparse.Namespace) -> tuple[preflight.Check, ...]:
    """Require share folders when `junk offer --file` reads a published file CBZ."""
    return (preflight.SHARE_FOLDERS_PRESENT,) if args.file else ()


def junk_offer(cfg: config.Config, args: argparse.Namespace) -> None:
    """Offer a page or row range of a chapter (or published file with --file) as a question, or withdraw it."""
    region = offer.parse_range(args.range) if args.range is not None else None
    with (_read_only if args.dry_run else _database)(cfg, "offer") as conn:
        if args.file:
            _lines(
                rework.offer_file(
                    cfg,
                    conn,
                    rework.FileOfferTarget(args.chapter, args.page, region),
                    opts=rework.FileOfferOptions(
                        review_limit=cfg["junk"]["review_limit"],
                        dry_run=args.dry_run,
                        withdraw=args.withdraw,
                    ),
                )
            )
            return
        if args.withdraw:
            _lines(offer.withdraw(conn, args.chapter, args.page, region=region, dry_run=args.dry_run))
        else:
            limit = cfg["junk"]["review_limit"]
            target = region if region is not None else offer.WHOLE_PAGE
            _lines(offer.offer(conn, args.chapter, args.page, limit, offer.OfferOptions(target, dry_run=args.dry_run)))


def junk_list(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print the open junk candidates to decide, 1 line each with its image paths (`junk list`).

    `--all` prints every open candidate; `--unsure` prints only open unsure candidates with the chapters each holds.
    A candidate's line names its rest-of-card bundles (`bundle N`, each listed bundle of more than 1 member). Inside a
    review, then 1 line per group of near candidates and 1 per bundle: its ids and its sheets.
    """
    review_id = os.environ.get(review.REVIEW_ID_VARIABLE)
    mode: Literal["default", "all", "unsure"] = "all" if args.all else "unsure" if args.unsure else "default"
    with _junk_db(cfg) as conn:
        rows = review.listing(conn, cfg, review_id, everything=args.all, unsure=args.unsure)
        _lines(review.format_listing(cfg, conn, rows, review_id, mode=mode))


def junk_show(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print open junk candidates as junk/show.py words them (`junk show`), all or none."""
    review_id = os.environ.get(review.REVIEW_ID_VARIABLE)
    with _junk_db(cfg) as conn:
        rows = [review.get_open(conn, i, review_id) for i in args.ids]
        for row in rows:
            print("\n".join(show.lines(cfg, conn, row)))


def _junk_decide_batch(cfg: config.Config, args: argparse.Namespace, review_id: str | None, decider: str) -> None:
    if args.tokens:
        msg = "--batch takes ID:NATURE[:SUBJECT[:ORIGIN]] items, not positional arguments"
        raise workflow.Refused(msg)
    if args.keep_rest:
        msg = "--keep-rest goes with positional IDs junk, not --batch"
        raise workflow.Refused(msg)
    if args.subject is not None or args.origin is not None:
        msg = "--subject and --origin go with positional IDs, not --batch (use ID:NATURE:SUBJECT:ORIGIN)"
        raise workflow.Refused(msg)
    items = [review.parse_batch_item(t) for t in args.batch]
    with _junk_db(cfg) as conn:
        written = review.decide_batch(conn, items, review_id, db.now(conn))
    log.info("junk question(s) %s decided in batch by %s (decisions %s)", items, decider, written)


def _parse_decide_tokens(tokens: Sequence[str]) -> tuple[list[int], str]:
    min_decide_tokens = 2  # at least 1 question ID and 1 verdict
    if len(tokens) < min_decide_tokens:
        msg = "junk decide takes ID [ID ...] content|junk|contains-junk|unsure, or --batch ID:NATURE ..."
        raise workflow.Refused(msg)
    *id_tokens, raw_verdict = tokens
    if not all(t.isdecimal() for t in id_tokens):
        bad = next(t for t in id_tokens if not t.isdecimal())
        msg = f"question id must be a whole number, got {bad!r} (use --batch for ID:NATURE items)"
        raise workflow.Refused(msg)
    return [int(t) for t in id_tokens], review.normalize_verdict(raw_verdict)


def junk_decide(cfg: config.Config, args: argparse.Namespace) -> None:
    """Record a verdict on junk questions, by claude under a review run, else by a human (`junk decide`)."""
    review_id = os.environ.get(review.REVIEW_ID_VARIABLE)
    decider = "claude" if review_id else "human"
    if args.batch:
        _junk_decide_batch(cfg, args, review_id, decider)
        return
    ids, verdict = _parse_decide_tokens(args.tokens)
    if args.keep_rest and verdict != "junk":
        msg = f"--keep-rest goes with junk, not {verdict}"
        raise workflow.Refused(msg)
    labels = review.DecideLabels(subject=args.subject, origin=args.origin)
    with _junk_db(cfg) as conn:
        if args.keep_rest:
            kept, written = review.decide_junk_keeping_rest(conn, ids, review_id, db.now(conn), labels=labels)
        elif args.subject is not None or args.origin is not None:
            items = [review.BatchItem(i, verdict, args.subject, args.origin) for i in ids]
            written = review.decide_batch(conn, items, review_id, db.now(conn))
            kept = []
        else:
            written = review.decide(conn, ids, verdict, review_id, db.now(conn))
            kept = []
    log.info("junk question(s) %s decided %s by %s (decisions %s)", ids, verdict, decider, written)
    if kept:
        log.info("junk question(s) %s kept as content by %s", [r.id for r in kept], decider)


def _decision_line(row: decision_store.DecisionRow, acts: dict[int, list[str]]) -> str:
    """Return a decision as `junk rows` and `junk row` print it, its state and the acts that changed it."""
    if row.superseded_by is not None:
        state = f"superseded by {row.superseded_by}"
    elif row.retired_by is not None:
        state = f"retired by act {row.retired_by}"
    else:
        state = "active"
    fields = [
        str(row.id),
        row.series_key,
        row.nature,
        row.determiner,
        row.subject or "-",
        row.origin or "-",
        row.decided_at,
        row.command or "-",
        state,
        "acts: " + (", ".join(acts.get(row.id, [])) or "-"),
        "images" if row.images else "no images",
        row.found_by or "-",
        ", ".join(row.tags) or "no tags",
    ]
    return "\t".join(fields)


def junk_rows(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print the decisions of a series, or every decision, active and not (`junk rows`)."""
    with _junk_db(cfg) as conn:
        if args.series is not None and decision_store.unknown_series(conn, [args.series]):
            msg = f"no series has the key {args.series!r}"
            raise workflow.Refused(msg)
        rows, acts = decision_store.history(conn, args.series)
        for row in rows:
            print(_decision_line(row, acts))


def junk_row(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print decisions with their kept images, or (--where) the sighted units each decides now (`junk row`)."""
    if args.series and not args.where:
        msg = "--series goes with --where"
        raise workflow.Refused(msg)
    with _junk_db(cfg) as conn:
        rows: list[decision_store.DecisionRow] = []
        for i in args.ids:
            row = decision_store.get(conn, i)
            if row is None:
                msg = f"no junk decision {i}"
                raise workflow.Refused(msg)
            rows.append(row)
        missing = decision_store.unknown_series(conn, args.series)
        if missing:
            msg = f"no series has the key(s) {missing}"
            raise workflow.Refused(msg)
        acts = decision_store.acts_of(conn, args.ids)
        for row in rows:
            print(_decision_line(row, acts))
            if args.where:
                units = where.decided_by(conn, row, args.series)
                print("\n".join(f"  {u.series_key}\t{u.identity}\t{u.key_kind}" for u in units) or "  no sighted unit")
            else:
                print(f"  {question_store.kept_images(cfg, row.images)}")


def _parse_redecide_tokens(tokens: Sequence[str], *, retire: bool) -> tuple[list[int], str | None]:
    if retire:
        if not all(t.isdecimal() for t in tokens):
            msg = "--retire takes only decision ids and no new nature"
            raise workflow.Refused(msg)
        return [int(t) for t in tokens], None
    min_tokens = 2  # at least 1 decision id and 1 nature
    if len(tokens) < min_tokens:
        msg = "junk redecide requires a new nature (content, junk, or contains-junk) or --retire"
        raise workflow.Refused(msg)
    *id_tokens, raw_verdict = tokens
    if not all(t.isdecimal() for t in id_tokens):
        bad = next(t for t in id_tokens if not t.isdecimal())
        msg = f"decision id must be a whole number, got {bad!r}"
        raise workflow.Refused(msg)
    return [int(t) for t in id_tokens], redecide.normalize_nature(raw_verdict)


def junk_redecide(cfg: config.Config, args: argparse.Namespace) -> None:
    """Re-decide or retire decisions in 1 act (`junk redecide`)."""
    ids, verdict = _parse_redecide_tokens(args.tokens, retire=args.retire)
    with _junk_db(cfg) as conn:
        at = db.now(conn)
        if args.retire:
            act = redecide.retire(conn, ids, at)
        else:
            if verdict is None:
                msg = "junk redecide requires a new nature (content, junk, or contains-junk) or --retire"
                raise workflow.Refused(msg)
            act = redecide.redecide(conn, ids, verdict, at)
    print(f"junk act {act}: undo it with junk undo {act}")
    what = "retired" if args.retire else f"re-decided {verdict}"
    log.info("junk act %s: decision(s) %s %s", act, ids, what)


def junk_no_train(cfg: config.Config, args: argparse.Namespace) -> None:
    """Set or clear the no-train mark on decisions in 1 act (`junk no-train`)."""
    with _junk_db(cfg) as conn:
        act = redecide.no_train(conn, args.ids, db.now(conn), clear=args.clear)
    print(f"junk act {act}: undo it with junk undo {act}")
    log.info("junk act %s: decision(s) %s no-train %s", act, args.ids, "cleared" if args.clear else "set")


def junk_mixed_preview(cfg: config.Config, args: argparse.Namespace) -> None:
    """Write the ruled preview PNGs of a cut of a published file and print them (`junk mixed-preview`, read only).

    The rewrite commands' previews without their service checks: it runs on a config with no Kavita key.
    """
    preview = strip_cut.preview if args.how == "cut-strip" else page_crop.preview
    with _read_only(cfg, "preview") as conn:
        _lines(preview(cfg, conn, args.file_id, args.specs))


def junk_undo(cfg: config.Config, args: argparse.Namespace) -> None:
    """Reverse a junk act exactly, in a new act (`junk undo`)."""
    with _junk_db(cfg) as conn:
        act = redecide.undo(conn, args.act, db.now(conn))
    print(f"junk act {act} undid act {args.act}")
    log.info("junk act %s undid act %s", act, args.act)


def junk_backup(cfg: config.Config, args: argparse.Namespace) -> None:
    """Write the junk knowledge into a new folder in DIR (`junk backup`)."""
    folder = backup.backup(cfg, Path(args.dir))
    print(f"junk knowledge backed up to {folder}")
    log.info("junk knowledge backed up to %s", folder)


def junk_restore(args: argparse.Namespace, conn: db.Connection) -> None:
    """Write a junk backup back into an empty junk store, ids kept (`junk restore`)."""
    counts = backup.restore(conn, Path(args.dir))
    print(", ".join(f"{table} {n}" for table, n in counts.items()))
    log.info("junk knowledge restored from %s: %s", args.dir, counts)


def junk_cut(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Draw seam sheets (`--seams`), or propose/record a remembered cut (`junk cut`)."""
    if args.seams:
        if (
            args.where
            or args.range
            or args.box
            or args.resolves is not None
            or args.record is not None
            or args.apply_if_clean
        ):
            msg = "--seams draws sheets only: no position, range, --box, --resolves, --record, or --apply-if-clean"
            raise workflow.Refused(msg)
        _lines(cut.seams_sheet(cfg, args.seams, is_file=args.file))
        return
    if not args.where or not args.range:
        msg = "junk cut takes --seams ... or [--file] ID[:PAGE] START:END"
        raise workflow.Refused(msg)
    if args.record is not None and args.apply_if_clean:
        msg = "--record and --apply-if-clean go apart"
        raise workflow.Refused(msg)
    request = cut.parse(args.where, args.range, args.box, args.resolves, is_file=args.file)
    if args.apply_if_clean:
        act, lines = cut.apply_if_clean(cfg, locked_connection(conn), request)
        _lines(lines)
        if act is not None:
            log.info("junk act %s: %s", act, cut.command_text(request))
        return
    if args.record is None:
        _lines(cut.propose(cfg, request))
        return
    act, lines = cut.record(cfg, locked_connection(conn), request, args.record)
    _lines(lines)
    log.info("junk act %s: %s", act, cut.command_text(request))


def junk_blank(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Propose a paint template from a named box or shape, or record one (`junk blank`)."""
    if args.record is not None and args.apply_if_clean:
        msg = "--record and --apply-if-clean go apart"
        raise workflow.Refused(msg)
    opts = blank.BlankOptions(infill=args.infill, resolves=args.resolves, is_file=args.file)
    request = blank.parse(args.where, args.box, args.shape, args.fill, opts)
    if args.apply_if_clean:
        act, lines = blank.apply_if_clean(cfg, locked_connection(conn), request)
        _lines(lines)
        if act is not None:
            log.info("junk act %s: %s", act, blank.command_text(request))
        return
    if args.record is None:
        _lines(blank.propose(cfg, request))
        return
    act, lines = blank.record(cfg, locked_connection(conn), request, args.record)
    _lines(lines)
    log.info("junk act %s: %s", act, blank.command_text(request))


def junk_resolve(cfg: config.Config, args: argparse.Namespace, conn: db.Connection | None) -> None:
    """Run Claude's geometry resolver, or clear attempts for a series/key with `--retry`."""
    locked = locked_connection(conn)
    if args.retry is not None:
        if args.scheduled:
            msg = "--retry is for a person, not --scheduled"
            raise workflow.Refused(msg)
        max_retry_args = 2
        if not (1 <= len(args.retry) <= max_retry_args) or not args.retry[0].isdecimal():
            msg = "junk resolve --retry takes SERIES_ID [KEY]"
            raise workflow.Refused(msg)
        series_id = int(args.retry[0])
        key_val = args.retry[1] if len(args.retry) == max_retry_args else None
        series = locked.execute("SELECT id, rules_key FROM series WHERE id = %s", (series_id,)).fetchone()
        if series is None or not series["rules_key"]:
            msg = f"series {series_id} not found or has no rules_key"
            raise workflow.Refused(msg)
        cleared = resolver_store.clear_attempt(locked, str(series["rules_key"]), key_value=key_val)
        print(f"cleared {cleared} resolver attempt(s) for series {series_id} ({series['rules_key']})")
        return
    resolve_run.run(cfg, locked)


def junk_resolve_record(cfg: config.Config, args: argparse.Namespace) -> None:
    """Record a resolver session's outcome for 1 assigned worklist item (`junk resolve-record`)."""
    active = resolver_store.active_resolve()
    if active is None:
        msg = "junk resolve-record runs only inside junk resolve"
        raise workflow.Refused(msg)
    resolve_id, resolve_dir = active
    scope = resolver_store.read_scope(resolve_dir)
    if scope.resolve_id != resolve_id:
        msg = f"resolver scope id mismatch ({scope.resolve_id!r} != {resolve_id!r})"
        raise workflow.Refused(msg)
    item = next((it for it in scope.items if it.id == args.item), None)
    if item is None:
        msg = f"item {args.item} is not assigned to resolver session {resolve_id}"
        raise workflow.Refused(msg)
    if args.result not in resolver_store.ATTEMPT_RESULTS:
        msg = f"result must be one of {resolver_store.ATTEMPT_RESULTS}, got {args.result!r}"
        raise workflow.Refused(msg)
    with _junk_db(cfg) as conn:
        resolver_store.record_attempt(conn, item.series_key, item.key_kind, item.key_value, args.result)
    print(f"item {item.id}: recorded {args.result}")


def junk_worklist(cfg: config.Config, args: argparse.Namespace) -> None:
    """Print `kept` judged units waiting on the resolver (`junk worklist`, read only)."""
    with _read_only(cfg, "read worklist in") as conn:
        skey: str | None = None
        if args.series is not None:
            row = conn.execute("SELECT id, rules_key FROM series WHERE id = %s", (args.series,)).fetchone()
            if row is None or not row["rules_key"]:
                msg = f"series {args.series} not found or has no rules_key"
                raise workflow.Refused(msg)
            skey = str(row["rules_key"])
        items = resolver_store.worklist(conn, series_key=skey, include_attempted=args.all)
    if not items:
        print("worklist is empty")
        return
    for it in items:
        dec = str(it.decision_id) if it.decision_id is not None else "-"
        att = (
            f"{it.last_attempt.result}@v{it.last_attempt.method_version}({it.last_attempt.tried_at})"
            if it.last_attempt is not None
            else "-"
        )
        print(
            f"{it.series_id}\t{it.series_key}\tfile:{it.sample_file_id}"
            f"\tunit:{it.sample_dossier_id}:{it.sample_unit_no}\t{it.key_kind}\t{it.nature}"
            f"\t{it.determiner}\tdec:{dec}\tunits:{it.unit_count}\tattempt:{att}\t{it.note or '-'}"
        )


def locked_connection(conn: db.Connection | None) -> db.Connection:
    """Return a locked command's connection; RuntimeError when it has none (its row in COMMANDS takes no lock)."""
    if conn is None:
        msg = "a command that takes locks runs without its connection"
        raise RuntimeError(msg)
    return conn


def _unlocked(
    handler: Callable[[config.Config, argparse.Namespace], None],
) -> Callable[[config.Config, argparse.Namespace, db.Connection | None], None]:
    """Return the command-table handler of a command without locks: its handler opens what it needs itself."""
    return lambda cfg, args, _conn: handler(cfg, args)


S, X = lock.SHARED, lock.EXCLUSIVE
COMMANDS = {
    "intake": Command(
        ("intake",),
        S,
        "intake",
        INTAKE_CHECKS,
        lambda cfg, _args, conn: intake.run(cfg, locked_connection(conn)),
        automated=True,
    ),
    "process": Command(
        ("process",),
        S,
        "process",
        PROCESS_CHECKS,
        lambda cfg, _args, conn: process.run(cfg, locked_connection(conn)),
        automated=True,
    ),
    "export": Command(
        ("export",),
        S,
        "export",
        EXPORT_CHECKS,
        lambda cfg, _args, conn: export.run(cfg, locked_connection(conn)),
        automated=True,
    ),
    "status": Command((), None, None, (), _unlocked(lambda cfg, _args: _lines(status.run(cfg)))),
    "report": Command(
        (),
        None,
        None,
        (),
        _unlocked(
            lambda cfg, args: _lines(
                report.run(
                    cfg,
                    before=None if args.before is None else Path(args.before),
                    after=None if args.after is None else Path(args.after),
                )
            )
        ),
    ),
    "retry": Command((), None, None, (), _unlocked(retry)),
    "chapter use": Command((), None, None, (), _unlocked(chapter_use)),
    "chapter take": Command((), None, None, (preflight.SHARE_FOLDERS_PRESENT,), _unlocked(chapter_take)),
    "chapter drop": Command((), None, None, (preflight.SHARE_FOLDERS_PRESENT,), _unlocked(chapter_drop)),
    "file remove": Command((), S, None, REMOVE_CHECKS, remove_files),
    "smoke": Command(
        (), None, None, SMOKE_CHECKS, _unlocked(lambda cfg, args: _lines(smoke.run(cfg, all_checks=args.all)))
    ),
    "watch": Command((), None, None, WATCH_CHECKS, _unlocked(watch), automated=True),
    "series link": Command((), None, None, LINK_CHECKS, _unlocked(series_link)),
    "series set-id": Command((), None, None, (), _unlocked(series_set_id)),
    "series new": Command((), None, None, (), _unlocked(series_new)),
    "series refetch-covers": Command((), None, None, (), _unlocked(series_refetch_covers)),
    "series edit": Command((), None, None, EDIT_CHECKS, _unlocked(series_edit)),
    "series names": Command((), None, None, NAMES_CHECKS, _unlocked(series_names)),
    "series rename": Command((), X, "rename", RENAME_CHECKS, series_rename),
    "naming diff": Command((), None, None, (), _unlocked(naming_diff)),
    "rewrite drop": Command((), None, None, (), _unlocked(rewrite_drop)),
    "rewrite retry": Command((), None, None, (), _unlocked(rewrite_retry)),
    "rewrite rebuild": Command((), None, None, REBUILD_CHECKS, _unlocked(rewrite_rebuild)),
    "rewrite restore": Command((), None, None, RESTORE_CHECKS, _unlocked(rewrite_restore)),
    "rewrite remove-pages": Command(
        (),
        S,
        None,
        REMOVE_PAGES_CHECKS,
        rewrite_remove_pages,
        extra_checks=_remove_pages_extra_checks,
    ),
    "rewrite cut-strip": Command(
        (),
        S,
        None,
        REMOVE_PAGES_CHECKS,
        rewrite_cut_strip,
        extra_checks=_reencode_extra_checks,
    ),
    "rewrite crop-page": Command(
        (),
        S,
        None,
        REMOVE_PAGES_CHECKS,
        rewrite_crop_page,
        extra_checks=_reencode_extra_checks,
    ),
    "rewrite sweep": Command((), S, None, SWEEP_CHECKS, rewrite_sweep_cmd),
    "junk list": Command((), None, None, (), _unlocked(junk_list)),
    "junk show": Command((), None, None, (), _unlocked(junk_show)),
    "junk decide": Command((), None, None, (), _unlocked(junk_decide)),
    "junk rows": Command((), None, None, (), _unlocked(junk_rows)),
    "junk row": Command((), None, None, (), _unlocked(junk_row)),
    "junk redecide": Command((), None, None, (), _unlocked(junk_redecide)),
    "junk no-train": Command((), None, None, (), _unlocked(junk_no_train)),
    "junk mixed-preview": Command(
        (), None, None, (preflight.SHARE_FOLDERS_PRESENT, preflight.SCRATCH_SPACE), _unlocked(junk_mixed_preview)
    ),
    "junk undo": Command((), None, None, (), _unlocked(junk_undo)),
    "junk backup": Command((), None, None, (), _unlocked(junk_backup)),
    "junk cut": Command((), S, None, CUT_CHECKS, junk_cut),
    "junk blank": Command((), S, None, BLANK_CHECKS, junk_blank),
    "junk inspect": Command((), None, None, INSPECT_CHECKS, _unlocked(junk_inspect)),
    "junk offer": Command((), None, None, (), _unlocked(junk_offer), extra_checks=_offer_extra_checks),
    "junk check": Command((), None, None, CHECK_CHECKS, _unlocked(junk_check)),
    "junk sweep": Command((), None, None, SHARE_READ_CHECKS, _unlocked(junk_sweep)),
    "junk reach": Command((), None, None, (), _unlocked(junk_reach)),
    "junk audit": Command((), None, None, (), _unlocked(junk_audit), extra_checks=_audit_extra_checks),
    "junk restore": Command(
        (), X, None, (), lambda _cfg, args, conn: junk_restore(args, locked_connection(conn)), builds=True
    ),
    "junk review": Command(
        ("junk-review",),
        S,
        "junk-review",
        REVIEW_CHECKS,
        lambda cfg, _args, conn: review_run.run(cfg, locked_connection(conn)),
        automated=True,
    ),
    "junk resolve": Command(
        ("junk-resolve",),
        S,
        "junk-resolve",
        RESOLVE_CHECKS,
        junk_resolve,
        automated=True,
    ),
    "junk resolve-record": Command((), None, None, (), _unlocked(junk_resolve_record)),
    "junk worklist": Command((), None, None, (), _unlocked(junk_worklist)),
    "source survey": Command((), None, None, SOURCE_MEASURE_CHECKS, _unlocked(source_survey)),
    "source measure": Command((), None, None, SOURCE_MEASURE_CHECKS, _unlocked(source_measure)),
    "source search": Command((), None, None, SOURCE_READ_CHECKS, _unlocked(source_search)),
    "source candidates": Command((), None, None, SOURCE_READ_CHECKS, _unlocked(source_candidates)),
    "source sample": Command(("source",), S, "source", SAMPLE_CHECKS, source_sample_command),
    "source switch": Command(("intake", "source"), S, "source", INTAKE_CHECKS, source_switch),
    "source new": Command(("intake", "source"), S, "source", INTAKE_CHECKS, source_new),
    "source replace": Command(("intake", "source"), S, "source", INTAKE_CHECKS, source_replace),
    "source retire": Command(("intake", "source"), S, "source", INTAKE_CHECKS, source_retire),
    "source migrate": Command(("intake", "source"), S, "source", INTAKE_CHECKS, source_migrate),
    "state reset": Command(
        (), X, None, RESET_CHECKS, lambda cfg, _args, conn: state.reset(cfg, locked_connection(conn))
    ),
    "state adopt": Command(
        (), X, None, ADOPT_CHECKS, lambda cfg, _args, conn: state.adopt(cfg, locked_connection(conn)), builds=True
    ),
    "state version": Command(
        (), X, None, VERSION_CHECKS, lambda cfg, _args, conn: state.version(cfg, locked_connection(conn))
    ),
    "state pause": Command((), None, None, (), _unlocked(state_pause)),
    "state resume": Command((), None, None, (), _unlocked(state_resume)),
    "state retire-owner": Command((), None, None, (preflight.PYTHON_VERSION,), _unlocked(state_retire_owner)),
    "state doctor": Command((), None, None, DOCTOR_CHECKS, _unlocked(state_doctor)),
}


def parser() -> argparse.ArgumentParser:
    """Build the argument parser: the global --config and --set, and every command."""
    p = argparse.ArgumentParser(prog="manga_pipeline", description=DESCRIPTION)
    p.add_argument("--config", help="config file (default: config.yaml in the project root)")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="set a config key for this run only, e.g. logging.level=DEBUG; beats the environment variable"
        f" {config.ENV_PREFIX}_LOGGING_LEVEL, which beats the config file",
    )
    p.add_argument(
        "--scheduled",
        action="store_true",
        help="a run the timers or scheduled tasks start: does nothing while the automation is paused (state pause)",
    )
    commands = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("intake", help="discover, validate and identify new downloads")
    commands.add_parser("process", help="junk removal and conversion")
    commands.add_parser("export", help="ComicInfo.xml, publish into the library, confirm")
    commands.add_parser("status", help="what is waiting, on what, and what needs a human")
    report_cmd = commands.add_parser("report", help="savings, conversion flags, worklist, and library format stats")
    report_cmd.add_argument("--before", help="before snapshot JSON (from scripts/library_snapshot.py)")
    report_cmd.add_argument("--after", help="after snapshot JSON (from scripts/library_snapshot.py)")
    smoke_cmd = commands.add_parser("smoke", help="check Suwayomi and Kavita with reads only")
    smoke_cmd.add_argument(
        "--all", action="store_true", help="also check metadata sources and claude --version (if installed)"
    )
    commands.add_parser("watch", help="report stalled parts and downloads not taken, and send the queued reports")
    _retry_command(commands.add_parser("retry", help="make a needs_human chapter or series ready again"))
    _series_commands(commands.add_parser("series", help="series identification"))
    _naming_commands(commands.add_parser("naming", help="chapter naming"))
    _rewrite_commands(commands.add_parser("rewrite", help="retroactive rewrites of published files"))
    _junk_commands(commands.add_parser("junk", help="junk decisions"))
    _chapter_commands(commands.add_parser("chapter", help="settle a needs_human chapter"))
    _file_commands(commands.add_parser("file", help="published files"))
    _source_commands(commands.add_parser("source", help="review a series' source, step by step"))
    _state_commands(commands.add_parser("state", help="workflow state and share ownership"))
    return p


def _retry_command(retry: argparse.ArgumentParser) -> None:
    """Fill the retry command's parser."""
    target = retry.add_mutually_exclusive_group(required=True)
    target.add_argument("chapter", nargs="?", type=int, help="chapter id")
    target.add_argument("--series", type=int, metavar="ID", help="a series and its chapters")


def _series_commands(command: argparse.ArgumentParser) -> None:
    """Add the series command's actions to its parser."""
    series = command.add_subparsers(dest="series_command", required=True, metavar="ACTION")
    set_id = series.add_parser("set-id", help="set a series' id for a metadata source by hand (wins over the rest)")
    set_id.add_argument("series_id", type=int, help="series id (as status shows it)")
    set_id.add_argument("source", help="anilist, mangaupdates, mangadex, mangabaka or myanimelist")
    given = set_id.add_mutually_exclusive_group(required=True)
    given.add_argument("id", nargs="?", help="the source's id (a MangaUpdates id may be its base-36 text)")
    given.add_argument("--none", action="store_true", help="the source has no entry for the series")
    set_id.set_defaults(command="series set-id")
    edit = series.add_parser("edit", help="correct chapter titles and volumes by hand (a JSON edit file)")
    edit.add_argument("file", help='JSON: {"series": NAME, "chapters": {"10": {"title": ..., "volume": ...}}}')
    edit.add_argument("--series-id", type=int, help="the series id (as status shows it) when 2 series share NAME")
    edit.set_defaults(command="series edit")
    refetch = series.add_parser("refetch-covers", help="refresh a series' MangaDex volume covers at its next check")
    refetch.add_argument("series_id", type=int, help="series id (as status shows it)")
    refetch.set_defaults(command="series refetch-covers")
    new = series.add_parser("new", help="admit a held series as a new series (a near hit or a name clash)")
    new.add_argument("series_id", type=int, help="series id (as status shows it)")
    new.add_argument("--name", help="the name to admit it under (default: its own, SPEC 'Series identification')")
    new.set_defaults(command="series new")
    link = series.add_parser(
        "link",
        help="link a Suwayomi manga or a hand-placed download folder to a Kavita series (or refresh that link's "
        "names and folder)",
    )
    linked = link.add_mutually_exclusive_group(required=True)
    linked.add_argument("manga_id", nargs="?", type=int, help="Suwayomi manga id")
    linked.add_argument(
        "--folder", metavar="SOURCE_FOLDER/TITLE_FOLDER", help="a hand-placed folder under the downloads' mangas folder"
    )
    link.add_argument("kavita_series_id", type=int, help="Kavita series id")
    link.set_defaults(command="series link")
    names_ = series.add_parser("names", help="what series rename would do, and what stops it (read only)")
    names_.add_argument("series_ids", metavar="SERIES_ID", type=int, nargs="*", help="default: every series")
    names_.set_defaults(command="series names")
    rename_ = series.add_parser("rename", help="give series their names: Kavita, files, folder (stops every part)")
    which = rename_.add_mutually_exclusive_group(required=True)
    which.add_argument("series_ids", metavar="SERIES_ID", type=int, nargs="*", default=[])
    which.add_argument("--all", action="store_true", help="every series due a rename")
    rename_.add_argument(
        "--wait", type=float, default=60, metavar="MINUTES", help="how long to wait for Kavita's scan (default 60)"
    )
    rename_.set_defaults(command="series rename")


def _naming_commands(command: argparse.ArgumentParser) -> None:
    """Add the naming command's actions to its parser."""
    naming = command.add_subparsers(dest="naming_command", required=True, metavar="ACTION")
    diff = naming.add_parser("diff", help="list what retroactive updates would rewrite, and what they never apply")
    diff.add_argument("series_id", nargs="?", type=int, help="series id (default: every series in scope)")
    diff.set_defaults(command="naming diff")


def _rewrite_commands(command: argparse.ArgumentParser) -> None:
    """Add the rewrite command's actions to its parser."""
    rewrites = command.add_subparsers(dest="rewrite_command", required=True, metavar="ACTION")
    drop_rewrite = rewrites.add_parser("drop", help="give up a stuck rewrite before its rename (as status names it)")
    drop_rewrite.add_argument("file_id", type=int, help="published file id")
    drop_rewrite.set_defaults(command="rewrite drop")
    retry_rewrite = rewrites.add_parser("retry", help="try a failed rewrite again from its next step")
    retry_rewrite.add_argument("file_id", type=int, help="published file id")
    retry_rewrite.set_defaults(command="rewrite retry")
    rebuild = rewrites.add_parser(
        "rebuild", help="rebuild pipeline files from their originals, or dropped adopted files"
    )
    rebuild.add_argument("file_ids", type=int, nargs="+", metavar="FILE_ID", help="published file ids")
    rebuild.add_argument(
        "--offer",
        type=int,
        action="append",
        metavar="PAGE",
        help="offer this page of each source file (from 0, archive order) as a junk candidate (junk offer)",
    )
    rebuild.set_defaults(command="rewrite rebuild")
    restore_ = rewrites.add_parser("restore", help="put files' previous versions back from retention")
    restore_.add_argument("file_ids", type=int, nargs="+", metavar="FILE_ID", help="published file ids")
    restore_.set_defaults(command="rewrite restore")
    remove_pages = rewrites.add_parser("remove-pages", help="take named pages out of a published file")
    remove_pages.add_argument("file_id", type=int, metavar="FILE_ID", help="published file id")
    remove_pages.add_argument(
        "pages", type=int, nargs="+", metavar="PAGE", help="pages to remove (from 0, the library file's archive order)"
    )
    remove_pages.add_argument(
        "--dry-run", action="store_true", help="write the pages and their neighbours as PNG; queue nothing"
    )
    remove_pages.add_argument(
        "--decide",
        action="store_true",
        help="also record series-scoped page junk decisions for later downloads (with --dry-run: judgements only)",
    )
    remove_pages.set_defaults(command="rewrite remove-pages")
    cut_strip = rewrites.add_parser("cut-strip", help="cut row ranges out of a published strip file")
    cut_strip.add_argument("file_id", type=int, metavar="FILE_ID", help="published file id")
    cut_strip.add_argument(
        "ranges",
        nargs="+",
        metavar="RANGE",
        help="strip rows to cut: head:N, tail:N or A:B (0-indexed, end exclusive)",
    )
    cut_strip.add_argument(
        "--dry-run", action="store_true", help="write 1 ruled PNG per merged range with cut lines; queue nothing"
    )
    cut_strip.add_argument(
        "--decide",
        action="store_true",
        help="also record series-scoped block junk decisions for later downloads (with --dry-run: judgements only)",
    )
    cut_strip.set_defaults(command="rewrite cut-strip")
    crop_page = rewrites.add_parser("crop-page", help="crop credit bands off named pages of a published page file")
    crop_page.add_argument("file_id", type=int, metavar="FILE_ID", help="published file id")
    crop_page.add_argument(
        "specs",
        nargs="+",
        metavar="SPEC",
        help="band to crop: PAGE:top|bottom:ROW (PAGE from 0 in archive order, ROW > 0)",
    )
    crop_page.add_argument(
        "--dry-run",
        action="store_true",
        help="write 1 ruled PNG per named page with cut lines and cut points; queue nothing",
    )
    crop_page.add_argument(
        "--decide",
        action="store_true",
        help="also record series-scoped band junk decisions for later downloads (with --dry-run: judgements only)",
    )
    crop_page.set_defaults(command="rewrite crop-page")
    sweep_ = rewrites.add_parser("sweep", help="sweep a series' published files and queue junk removals, crops or cuts")
    sweep_.add_argument("series_id", type=int, metavar="SERIES_ID", help="series id (as status shows it)")
    sweep_.add_argument(
        "--file",
        action="extend",
        nargs="+",
        type=int,
        default=[],
        metavar="ID",
        help="only these confirmed published file ids of the series",
    )
    sweep_.set_defaults(command="rewrite sweep")


def _junk_no_train_command(no_train: argparse.ArgumentParser) -> None:
    """Add `junk no-train`'s arguments to its parser."""
    no_train.add_argument("ids", type=int, nargs="+", metavar="ROW", help="decision ids, marked together or not")
    no_train.add_argument("--clear", action="store_true", help="clear the mark instead")
    no_train.set_defaults(command="junk no-train")


def _junk_mixed_commands(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    """Add `junk mixed-preview` (kept until Phase 7)."""
    preview = add_parser(
        "mixed-preview", help="preview a cut of a published file as ruled PNGs (read only, no service key)"
    )
    preview.add_argument("file_id", type=int, metavar="FILE", help="published file id")
    preview.add_argument("how", choices=("cut-strip", "crop-page"), help="the rewrite command the cut is for")
    preview.add_argument(
        "specs", nargs="+", metavar="SPEC", help="cut-strip: head:N, tail:N or A:B; crop-page: PAGE:top|bottom:ROW"
    )
    preview.set_defaults(command="junk mixed-preview")


def _junk_resolve_commands(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    """Add `junk resolve`, `junk resolve-record`, and `junk worklist` subparsers."""
    resolve_ = add_parser("resolve", help="let Claude resolve kept worklist geometry (claude -p)")
    resolve_.add_argument(
        "--retry",
        nargs="+",
        metavar="ARG",
        help="SERIES_ID [KEY]: clear resolver_attempt rows at the current METHOD_VERSION",
    )
    resolve_.set_defaults(command="junk resolve")
    res_rec = add_parser("resolve-record", help="record a resolver outcome (inside junk resolve only)")
    res_rec.add_argument("item", type=int, metavar="ITEM_ID", help="1-based item id from the resolver manifest")
    res_rec.add_argument("result", choices=resolver_store.ATTEMPT_RESULTS, help="attempt outcome")
    res_rec.set_defaults(command="junk resolve-record")
    worklist_ = add_parser("worklist", help="kept judged units waiting on the resolver (read only)")
    worklist_.add_argument("--series", type=int, metavar="SERIES_ID", help="only this series id")
    worklist_.add_argument("--all", action="store_true", help="include items already attempted at METHOD_VERSION")
    worklist_.set_defaults(command="junk worklist")


def _junk_commands(command: argparse.ArgumentParser) -> None:
    """Add the junk command's actions to its parser."""
    junk = command.add_subparsers(dest="junk_command", required=True, metavar="ACTION")
    _junk_list_command(junk.add_parser("list", help="the open junk questions to decide"))
    show = junk.add_parser("show", help="questions' images, OCR text and reasons")
    show.add_argument("ids", type=int, nargs="+", metavar="ID", help="question ids")
    show.set_defaults(command="junk show")
    decide = junk.add_parser("decide", help="record verdicts on questions")
    decide.add_argument(
        "tokens",
        nargs="*",
        metavar="ID... NATURE",
        help="question ids followed by content, junk, contains-junk or unsure",
    )
    decide.add_argument(
        "--batch",
        action="extend",
        nargs="+",
        metavar="ID:NATURE[:SUBJECT[:ORIGIN]]",
        help="mixed verdicts recorded atomically in 1 transaction",
    )
    decide.add_argument("--subject", choices=decision_store.SUBJECTS, help="optional subject label (not with unsure)")
    decide.add_argument("--origin", choices=decision_store.ORIGINS, help="optional origin label (not with unsure)")
    decide.add_argument(
        "--keep-rest",
        action="store_true",
        help="with junk, inside a review: keep the rest of the series it listed as content",
    )
    decide.set_defaults(command="junk decide")
    rows = junk.add_parser("rows", help="the decisions of a series, or every decision, with history")
    rows.add_argument("series", nargs="?", help="a series key (its rules key); none: every decision")
    rows.set_defaults(command="junk rows")
    row = junk.add_parser("row", help="decisions with their kept images, or (--where) what each decides now")
    row.add_argument("ids", type=int, nargs="+", metavar="ROW", help="decision ids")
    row.add_argument("--where", action="store_true", help="the sighted chapter units each decides now")
    row.add_argument("--series", nargs="+", default=[], help="with --where: only these series")
    row.set_defaults(command="junk row")
    redecide_ = junk.add_parser("redecide", help="re-decide or retire decisions in 1 act, which junk undo reverses")
    redecide_.add_argument(
        "tokens",
        nargs="+",
        metavar="ROW... [NATURE]",
        help="decision ids, followed by content, junk or contains-junk (omit nature with --retire)",
    )
    redecide_.add_argument("--retire", action="store_true", help="retire the decisions, write nothing")
    redecide_.set_defaults(command="junk redecide")
    _junk_no_train_command(
        junk.add_parser(
            "no-train", help="mark decisions so their images never train the ML model, in 1 act junk undo reverses"
        )
    )
    _junk_mixed_commands(junk.add_parser)
    undo = junk.add_parser("undo", help="reverse a junk act exactly")
    undo.add_argument("act", type=int, help="the act's id, as junk redecide printed it")
    undo.set_defaults(command="junk undo")
    backup_ = junk.add_parser("backup", help="write the junk knowledge (decisions, acts, sightings, watermarks) to DIR")
    backup_.add_argument("dir", help="the folder to write a new junk-<time> folder in")
    backup_.set_defaults(command="junk backup")
    restore = junk.add_parser("restore", help="restore a junk backup into an empty junk store, ids kept")
    restore.add_argument("dir", help="the junk-<time> folder junk backup wrote")
    restore.set_defaults(command="junk restore")
    _junk_cut_commands(junk.add_parser)
    inspect_ = junk.add_parser(
        "inspect",
        help="draw a chapter's or published file's edge pages, or 1 page among its neighbours (read only)",
    )
    inspect_.add_argument("chapter", type=int, metavar="ID", help="chapter id, or published file id with --file")
    inspect_.add_argument("page", nargs="?", type=int, metavar="PAGE", help="0-indexed page in archive order")
    inspect_.add_argument("--file", action="store_true", help="target ID is a confirmed published file id")
    inspect_.set_defaults(command="junk inspect")
    _junk_offer_command(junk.add_parser)
    _junk_read_commands(junk.add_parser)
    junk.add_parser("review", help="let Claude decide the open candidates (claude -p)").set_defaults(
        command="junk review"
    )
    _junk_resolve_commands(junk.add_parser)


def _junk_offer_command(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    """Add `junk offer` (both `pages` and `strip` layouts, whole page or native `START:END`, or `--file`)."""
    offer_ = add_parser(
        "offer", help="offer a page or row range of a chapter (or published file with --file) as a question"
    )
    offer_.add_argument("chapter", type=int, metavar="ID", help="chapter id, or published file id with --file")
    offer_.add_argument("page", type=int, metavar="PAGE", help="0-indexed page in archive order")
    offer_.add_argument("range", nargs="?", metavar="START:END", help="optional native pixel row range [START, END)")
    offer_.add_argument("--file", action="store_true", help="target ID is a published file id")
    offer_.add_argument("--withdraw", action="store_true", help="withdraw the offer instead")
    offer_.add_argument("--dry-run", action="store_true", help="check and print, write nothing")
    offer_.set_defaults(command="junk offer")


def _junk_read_commands(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    """Add the read-only junk reports `junk check` and `junk sweep`."""
    check_ = add_parser("check", help="what retry or the next wait pass would make of chapters at junk (read only)")
    check_.add_argument("chapters", nargs="+", type=int, metavar="CHAPTER", help="chapter id")
    check_.set_defaults(command="junk check")
    sweep_ = add_parser(
        "sweep", help="published files of a series whose units today's junk decisions remove (read only)"
    )
    sweep_.add_argument("series_id", type=int, metavar="SERIES_ID", help="series id (as status shows it)")
    sweep_.add_argument(
        "--file",
        action="extend",
        nargs="+",
        type=int,
        default=[],
        metavar="ID",
        help="only these confirmed published file ids of the series",
    )
    sweep_.set_defaults(command="junk sweep")
    reach_ = add_parser("reach", help="published files waiting on reach for rebuild or rework (read only)")
    reach_.add_argument("--series", type=int, metavar="SERIES_ID", help="only this series id")
    reach_.set_defaults(command="junk reach")
    audit_ = add_parser("audit", help="open infill audits on current dossiers, or answer one")
    audit_.add_argument(
        "--answer",
        nargs=3,
        metavar=("DOSSIER", "UNIT", "ANSWER"),
        help="answer DOSSIER UNIT as ok or bad (bad disables infill via an undoable act)",
    )
    audit_.set_defaults(command="junk audit")


def _junk_list_command(list_: argparse.ArgumentParser) -> None:
    """Add the `junk list` arguments to its subparser."""
    mode = list_.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="every open candidate, stuck and unsure ones included")
    mode.add_argument("--unsure", action="store_true", help="only open unsure candidates, with the chapters held")
    list_.set_defaults(command="junk list")


def _junk_cut_commands(add_parser: Callable[..., argparse.ArgumentParser]) -> None:
    """Add the junk decision commands that propose and record by digest: `junk cut` and `junk blank`."""
    _junk_cut_command(add_parser("cut", help="seam sheets, and remembered cut proposals and their record"))
    _junk_blank_command(
        add_parser("blank", help="name a mark's box or shape: a paint template the junk scan finds and blanks")
    )


def _junk_blank_command(blank_: argparse.ArgumentParser) -> None:
    """Add the `junk blank` arguments to its subparser."""
    blank_.add_argument("where", metavar="CHAPTER[:PAGE]", help="chapter id, and its page from 0 in archive order")
    blank_.add_argument(
        "box", nargs="?", metavar="X0,Y0,X1,Y1", help="the mark's box: page pixels, or strip rows with no PAGE"
    )
    blank_.add_argument(
        "--shape",
        nargs="+",
        metavar="X,Y",
        help="instead of a box, a polygon around the mark (3 points or more, pixels or rows as a box's): a shape mark",
    )
    blank_.add_argument("--fill", metavar="R,G,B", help="the blank's colour (default: the ring around each match)")
    blank_.add_argument("--infill", action="store_true", help="allow infill on art ground (gated by infill_safety)")
    blank_.add_argument("--resolves", type=int, metavar="ID", help="active same-series decision this paint resolves")
    blank_.add_argument("--file", action="store_true", help="target ID is a confirmed published file id")
    blank_.add_argument("--record", metavar="DIGEST", help="record the proposal its digest names")
    blank_.add_argument("--apply-if-clean", action="store_true", help="check and record immediately when clean")
    blank_.set_defaults(command="junk blank")


def _junk_cut_command(cut_: argparse.ArgumentParser) -> None:
    """Add the `junk cut` arguments to its subparser."""
    cut_.add_argument("where", nargs="?", metavar="ID[:PAGE]", help="chapter/file id, and optional archive page index")
    cut_.add_argument("range", nargs="?", metavar="START:END", help="rows to cut (native with :PAGE, canvas otherwise)")
    cut_.add_argument(
        "--seams",
        nargs="+",
        metavar="ARG",
        help="QUESTION_ID, ID, or ID PAGE|START:END|head|tail: seam sheets",
    )
    cut_.add_argument("--box", metavar="X0,Y0,X1,Y1", help="explicit anchor box inside the cut rows")
    cut_.add_argument("--resolves", type=int, metavar="ID", help="active same-series decision this cut resolves")
    cut_.add_argument("--file", action="store_true", help="target ID is a confirmed published file id")
    cut_.add_argument("--record", metavar="DIGEST", help="record the proposal its digest names")
    cut_.add_argument("--apply-if-clean", action="store_true", help="check and record immediately when clean")
    cut_.set_defaults(command="junk cut")


def _file_commands(command: argparse.ArgumentParser) -> None:
    """Add the file command's actions to its parser."""
    files = command.add_subparsers(dest="file_command", required=True, metavar="ACTION")
    remove = files.add_parser("remove", help="take published files out of the library (kept in retention)")
    remove.add_argument("file_ids", type=int, nargs="+", metavar="FILE_ID", help="published file ids")
    remove.add_argument("--yes", action="store_true", required=True, help="confirm")
    remove.set_defaults(command="file remove")


def _chapter_commands(command: argparse.ArgumentParser) -> None:
    """Add the chapter command's actions to its parser."""
    chapter = command.add_subparsers(dest="chapter_command", required=True, metavar="ACTION")
    use = chapter.add_parser("use", help="re-download a needs_human chapter at validate from this Suwayomi chapter")
    use.add_argument("chapter", type=int, help="chapter id")
    use.add_argument("suwayomi_chapter", type=int, help="Suwayomi chapter id of the replacement")
    use.set_defaults(command="chapter use")
    take = chapter.add_parser(
        "take", help="a needs_human chapter held as not the same chapter replaces its published file"
    )
    take.add_argument("chapter", type=int, help="chapter id")
    take.set_defaults(command="chapter take")
    drop = chapter.add_parser("drop", help="give a needs_human chapter up: its download goes, it is never published")
    drop.add_argument("chapter", type=int, help="chapter id")
    drop.set_defaults(command="chapter drop")


def _source_commands(command: argparse.ArgumentParser) -> None:
    """Add the source command's actions to its parser."""
    source = command.add_subparsers(dest="source_command", required=True, metavar="ACTION")
    source.add_parser("survey", help="every series in scope by the triggers it crosses (reaches no service)")
    measure = source.add_parser("measure", help="a series' published files' measures and its linked manga")
    search = source.add_parser("search", help="search the ranked sources (or the named ones) for a series")
    search.add_argument("--source", action="append", default=[], metavar="NAME", help='a source, e.g. "Src (EN)"')
    sample = source.add_parser("sample", help="judge a manga's copies of a series' latest files (stores nothing)")
    sample.add_argument("--chapters", type=int, default=source_review.SAMPLE_CHAPTERS, help="files to sample")
    switch = source.add_parser("switch", help="link a manga to a series and add it to Suwayomi's library")
    new = source.add_parser("new", help="make a manga a new series of its own, named NAME (a 2nd edition)")
    new.add_argument("manga_id", type=int, help="Suwayomi manga id")
    new.add_argument("--name", required=True, help='the series name, e.g. "Title (Manhwa)"')
    new.add_argument("--yes", action="store_true", required=True, help="confirm")
    replace = source.add_parser("replace", help="queue a linked manga's copies of published files")
    files = replace.add_mutually_exclusive_group(required=True)
    files.add_argument("--file", type=int, action="append", metavar="ID", help="a published file (source measure)")
    files.add_argument("--all", action="store_true", help="every confirmed published file")
    replace.add_argument(
        "--take", action="store_true", help="take each queued copy even where the better-copy rule finds a duplicate"
    )
    retire = source.add_parser("retire", help="take a manga out of Suwayomi's library and unlink it")
    candidates = source.add_parser("candidates", help="the Suwayomi manga that may be a series, best first")
    candidates.add_argument("--source", action="append", default=[], metavar="NAME", help='a source, e.g. "Src (EN)"')
    migrate = source.add_parser("migrate", help="retire, switch to a manga and queue the chapters the series lacks")
    migrate.add_argument(
        "--retire", type=int, action="append", default=[], metavar="MANGA_ID", help="a linked manga to retire first"
    )
    for sub in (measure, search, sample, switch, replace, retire, candidates, migrate):
        sub.add_argument("series_id", type=int, help="series id (as status shows it)")
    for sub in (sample, switch, replace, retire, migrate):
        sub.add_argument("manga_id", type=int, help="Suwayomi manga id")
    for sub in (switch, replace, retire, migrate):
        sub.add_argument("--yes", action="store_true", required=True, help="confirm")
    for name, sub in source.choices.items():
        sub.set_defaults(command=f"source {name}")


def _state_commands(command: argparse.ArgumentParser) -> None:
    """Add the state command's actions to its parser."""
    state = command.add_subparsers(dest="state_command", required=True, metavar="ACTION")
    reset = state.add_parser("reset", help="clear the workflow state and the staging and scratch folders")
    adopt_ = state.add_parser("adopt", help="make this database the owner of the share")
    version = state.add_parser("version", help="make this machine's program, settings, packages and tools the fleet's")
    for sub, name in ((reset, "state reset"), (adopt_, "state adopt"), (version, "state version")):
        sub.add_argument("--yes", action="store_true", required=True, help="confirm")
        sub.set_defaults(command=name)
    pause_cmd = state.add_parser("pause", help="pause the timers' and tasks' runs; returns once none is running")
    pause_cmd.add_argument(
        "--stop-runs",
        action="store_true",
        help="end the database sessions of runs holding a part's run lock and record each as stopped",
    )
    pause_cmd.set_defaults(command="state pause")
    state.add_parser("resume", help="end the pause").set_defaults(command="state resume")
    retire = state.add_parser("retire-owner", help="remove a retired host/part owner's run records from meta")
    retire.add_argument("owner", help="owner name (e.g. process@old-host)")
    retire.add_argument("--yes", action="store_true", required=True, help="confirm")
    retire.set_defaults(command="state retire-owner")
    state.add_parser("doctor", help="read-only drift and health check across DB, share, and services").set_defaults(
        command="state doctor"
    )


def _handle_sigterm(_signum: int, _frame: object) -> None:
    raise SystemExit(143)


@contextlib.contextmanager
def _sigterm_guard() -> Generator[None]:
    """Install the SIGTERM handler on the main thread and restore the previous handler on exit."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    prior = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prior)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line's command; return its exit code.

    Exit code: 0 done, 1 an unexpected error (logged with its traceback), a failed smoke/doctor check or a failed junk
    review, 2 usage or config error or a refused command, 3 another run holds a lock the command takes, 4 a hard
    preflight check failed, the database server cannot be used, a command with locks finds no database, or the database
    is not one this version can use, 143 terminated by SIGTERM.
    """
    for stream in (sys.stdout, sys.stderr):  # stored text (CJK OCR) prints on any console, redirected or not
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    p = parser()
    args = p.parse_args(argv)
    command = COMMANDS[args.command]
    if args.scheduled and not command.automated:
        p.error(f"--scheduled is only for the commands the timers and tasks start, not {args.command}")
    try:
        cfg = config.load(args.config, sets=args.set)
    except config.ConfigError as e:
        p.error(str(e))
    conns: list[db.Connection] = []
    with _sigterm_guard():
        try:
            try:
                # the command's 1 connection, opened before its locks (SPEC "Run lock")
                conn = db.open_database(cfg, builds=command.builds) if command.locked else None
                conns.extend([conn] if conn is not None else [])
                pause_conn = None
                if args.scheduled:  # the connection holding lock.AUTOMATION: watch, unlocked, gets one of its own
                    pause_conn = conn if conn is not None else db.open_database(cfg, builds=False)
                    conns.append(pause_conn)
            except (db.CannotConnectError, db.NoDatabaseError) as e:
                # Not logged: the log file is opened only under the run's locks.
                print(f"error: {e}", file=sys.stderr)
                return 4
            except config.ConfigError as e:
                p.error(str(e))
            if pause_conn is None:
                return _under_locks(p, cfg, command, args, conn)
            return _scheduled(p, cfg, command, args, (conn, pause_conn))
        finally:
            for opened in dict.fromkeys(conns):
                opened.close()


def _scheduled(
    p: argparse.ArgumentParser,
    cfg: config.Config,
    command: Command,
    args: argparse.Namespace,
    conns: tuple[db.Connection | None, db.Connection],
) -> int:
    """Run a scheduled command: hold lock.AUTOMATION, then read the pause; paused, end at once (exit 0).

    Holding it before the read is what lets state pause wait for every run that read no pause (SPEC "Run lock"). conns
    is (the command's connection, None for one without locks; the connection holding the lock).
    """
    conn, pause_conn = conns
    with lock.held(pause_conn, cfg, (), automation=True):
        since = pause.paused(pause_conn)
        if since is not None:
            print(f"automation paused since {since}: nothing run")
            if args.command == "watch":
                incidents.watch_paused(cfg, pause_conn)
            return 0
        return _under_locks(p, cfg, command, args, conn)


def _under_locks(
    p: argparse.ArgumentParser,
    cfg: config.Config,
    command: Command,
    args: argparse.Namespace,
    conn: db.Connection | None,
) -> int:
    """Run the command under its locks (SPEC "Run lock"), its log set up there; return its exit code.

    3 when another run holds a lock it takes.
    """
    names = tuple(workflow.owner(name) for name in command.locks)
    try:
        with lock.held(locked_connection(conn), cfg, names, command.idle) if command.locked else nullcontext():
            try:
                logs.setup(cfg, command.log)
            except config.ConfigError as e:
                p.error(str(e))
            return _run(p, cfg, command, args, conn)
    except lock.LockHeld as e:
        # Not logged: a refused run must not open the log file while the holder writes it.
        print(f"error: {e}", file=sys.stderr)
        return 3


def _run(
    p: argparse.ArgumentParser,
    cfg: config.Config,
    command: Command,
    args: argparse.Namespace,
    conn: db.Connection | None,
) -> int:
    """Run the command's preflight checks, schema steps and handler; return its exit code (main's docstring)."""
    try:
        preflight.run(cfg, (*command.checks, *(command.extra_checks(args) if command.extra_checks else ())))
        if conn is not None:
            db.apply_steps(conn)
        command.handler(cfg, args, conn)
    except preflight.PreflightError as e:
        print(f"error: {e}", file=sys.stderr)
        return 4
    except workflow.Refused as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (db.SchemaError, db.CannotConnectError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 4
    except config.ConfigError as e:  # a database setting, checked where the database is opened
        p.error(str(e))
    except errors.CommandError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception:
        # The only place an unexpected error is logged; inside the lock, which guards the log file.
        log.exception("%s: failed", args.command)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
