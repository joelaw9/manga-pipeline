"""One-time idempotent backfill of published_file.junk and cover_state for bulk-converted files.

Populates published_file.junk from each series' .optimizer.json (reading CBZ headers only for strip chapters with
non-zero removed junk rows) and published_file.cover_state from .optimizer.json covers.volumes (falling back to CBZ
member_state when no record exists). Opens the database without applying schema steps and holds lock.EXCLUSIVE for
writes.

Run: python -m scripts.backfill_bulk_fields [--config PATH] [--set KEY=VALUE]... [--workers N] [--dry-run]
"""

import argparse
import dataclasses
import logging
import sys
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path, PurePosixPath

from PIL import Image

from manga_pipeline import archive, baseline, config, db, errors, rewrite_covers, workflow
from manga_pipeline.convert import record_reader
from scripts import _common

log = logging.getLogger(__name__)
DEFAULT_WORKERS = 8


@dataclasses.dataclass
class Summary:
    """Counts recorded by one backfill run."""

    series_processed: int = 0
    series_no_record: int = 0
    junk_updated: int = 0
    junk_pages: int = 0
    junk_strip_zero: int = 0
    junk_strip_nonzero: int = 0
    cover_updated: int = 0
    skipped_missing_files: int = 0


def _load_record(folder: Path) -> record_reader.Record | None:
    """Load folder/.optimizer.json, returning None when missing or broken; share errors re-raise."""
    try:
        return record_reader.load(folder)
    except OSError as e:
        if errors.is_share_error(e):
            raise
        if not isinstance(e, FileNotFoundError):
            log.warning("bulk record unreadable in %s: %s", folder, e)
        return None
    except record_reader.RecordError as e:
        log.warning("bulk record unreadable in %s: %s", folder, e)
        return None


def _strip_removed_rows(chapter: record_reader.RecordChapter) -> int:
    """Return non-join strip removed row count from a record chapter's edits, or 0 if none."""
    edits = chapter.get("edits")
    if not isinstance(edits, dict):
        return 0
    removed = (edits.get("reshape") or {}).get("removed") or []
    return sum(r["end"] - r["start"] for r in removed if r["why"] != "join")


def _compute_series_junk(
    folder: Path,
    rows: list[db.Row],
    record: record_reader.Record,
    pool: ThreadPoolExecutor | None,
    summary: Summary,
) -> list[tuple[float, int]]:
    """Compute (junk, file_id) updates for one series' bulk rows from its record."""
    layout: str = rows[0]["layout"]
    by_output = {c["output"]: c for c in record["chapters"]}
    updates: list[tuple[float, int]] = []
    strip_work: list[tuple[int, record_reader.RecordChapter]] = []
    for r in rows:
        chapter = by_output.get(PurePosixPath(r["library_path"]).name)
        if chapter is None or not isinstance(chapter.get("edits"), dict):
            continue
        if layout == "pages":
            val = baseline.chapter_junk(folder, chapter, layout)
            if val is not None:
                updates.append((val, r["id"]))
                summary.junk_pages += 1
        elif _strip_removed_rows(chapter) == 0:
            updates.append((0.0, r["id"]))
            summary.junk_strip_zero += 1
        else:
            strip_work.append((r["id"], chapter))
    if strip_work:

        def _measure(item: tuple[int, record_reader.RecordChapter]) -> float | None:
            return baseline.chapter_junk(folder, item[1], layout)

        results = list(pool.map(_measure, strip_work)) if pool is not None else [_measure(i) for i in strip_work]
        for (file_id, _), val in zip(strip_work, results, strict=True):
            if val is None:
                summary.skipped_missing_files += 1
            else:
                updates.append((val, file_id))
                summary.junk_strip_nonzero += 1
    return updates


def _backfill_junk(cfg: config.Config, conn: db.Connection, *, workers: int, dry_run: bool, summary: Summary) -> None:
    """Pass 1 (N1): populate published_file.junk for origin='bulk' AND junk IS NULL."""
    rows = conn.execute(
        """SELECT f.id, f.series_id, f.library_path, s.folder, sc.layout
        FROM published_file f
        JOIN series s ON s.id = f.series_id
        JOIN series_conversion sc ON sc.series_id = f.series_id
        WHERE f.origin = 'bulk' AND f.junk IS NULL AND s.folder IS NOT NULL
        ORDER BY f.series_id, f.id"""
    ).fetchall()
    by_series: dict[int, list[db.Row]] = defaultdict(list)
    for r in rows:
        by_series[r["series_id"]].append(r)
    if workers > 1:
        Image.init()  # initialize Pillow plugins (including AVIF) before worker threads call Image.open
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for series_rows in by_series.values():
            folder = config.to_local(cfg, series_rows[0]["folder"])
            with workflow.share_errors():
                record = _load_record(folder)
            if record is None:
                summary.series_no_record += 1
                continue
            summary.series_processed += 1
            with workflow.share_errors():
                updates = _compute_series_junk(folder, series_rows, record, pool, summary)
            summary.junk_updated += len(updates)
            if updates and not dry_run:
                with db.transaction(conn):
                    db.executemany(conn, "UPDATE published_file SET junk = %s WHERE id = %s AND junk IS NULL", updates)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def _cover_from_cbz(path: Path, volume: str | None) -> str | None:
    """Read cover_state from a CBZ's member list; return None when missing/unreadable (share errors re-raise)."""
    try:
        with zipfile.ZipFile(path) as z:
            return rewrite_covers.member_state(z.namelist(), volume)
    except (*archive.UNREADABLE, OSError) as e:
        if isinstance(e, OSError) and errors.is_share_error(e):
            raise
        log.warning("cover state not read from %s: %s", path, e)
        return None


def _backfill_covers(cfg: config.Config, conn: db.Connection, *, dry_run: bool, summary: Summary) -> None:
    """Pass 2 (N2): populate published_file.cover_state for origin='bulk' AND cover_state IS NULL."""
    rows = conn.execute(
        """SELECT f.id, f.series_id, f.library_path, f.comicinfo_volume, s.folder
        FROM published_file f
        JOIN series s ON s.id = f.series_id
        WHERE f.origin = 'bulk' AND f.cover_state IS NULL
        ORDER BY f.series_id, f.id"""
    ).fetchall()
    by_series: dict[int, list[db.Row]] = defaultdict(list)
    for r in rows:
        by_series[r["series_id"]].append(r)
    for series_rows in by_series.values():
        folder_stored = series_rows[0]["folder"]
        with workflow.share_errors():
            record = _load_record(config.to_local(cfg, folder_stored)) if folder_stored is not None else None
        updates: list[tuple[str, int]] = []
        if record is not None:
            covers = baseline.record_covers(record)
            for r in series_rows:
                state = covers.get(PurePosixPath(r["library_path"]).name, rewrite_covers.NONE)
                updates.append((state, r["id"]))
        else:
            with workflow.share_errors():
                for r in series_rows:
                    state = _cover_from_cbz(config.to_local(cfg, r["library_path"]), r["comicinfo_volume"])
                    if state is None:
                        summary.skipped_missing_files += 1
                    else:
                        updates.append((state, r["id"]))
        summary.cover_updated += len(updates)
        if updates and not dry_run:
            with db.transaction(conn):
                db.executemany(
                    conn, "UPDATE published_file SET cover_state = %s WHERE id = %s AND cover_state IS NULL", updates
                )


def run(cfg: config.Config, conn: db.Connection, *, workers: int = DEFAULT_WORKERS, dry_run: bool = False) -> Summary:
    """Run both bulk backfill passes (N1 junk, N2 cover_state) and return the summary counts."""
    summary = Summary()
    _backfill_junk(cfg, conn, workers=workers, dry_run=dry_run, summary=summary)
    _backfill_covers(cfg, conn, dry_run=dry_run, summary=summary)
    return summary


def format_summary(s: Summary, *, dry_run: bool) -> list[str]:
    """Return human-readable summary lines for stdout."""
    tag = " (dry-run)" if dry_run else ""
    return [
        f"backfill_bulk_fields{tag}:",
        f"  series_processed: {s.series_processed}",
        f"  series_no_record: {s.series_no_record}",
        (
            f"  junk_updated: {s.junk_updated} (pages={s.junk_pages}, strip_zero={s.junk_strip_zero},"
            f" strip_nonzero={s.junk_strip_nonzero})"
        ),
        f"  cover_updated: {s.cover_updated}",
        f"  skipped_missing_files: {s.skipped_missing_files}",
    ]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill published_file.junk and cover_state for bulk files.")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    parser.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE", help="override config")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="worker threads for strip CBZ reads")
    parser.add_argument("--dry-run", action="store_true", help="compute counts without writing to the database")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: open DB without schema migration, hold lock.EXCLUSIVE for writes, print summary."""
    args = _parse_args(argv)
    if args.workers < 1:
        sys.stderr.write("error: --workers must be at least 1\n")
        return 2
    cfg = config.init(args.config, args.sets)

    def _work(conn: db.Connection) -> int:
        summary = run(cfg, conn, workers=args.workers, dry_run=args.dry_run)
        sys.stdout.write("".join(f"{line}\n" for line in format_summary(summary, dry_run=args.dry_run)))
        return 0

    try:
        if args.dry_run:
            with closing(db.open_database(cfg, builds=False)) as conn:
                return _work(conn)
        return _common.run_exclusive(cfg, _work)
    except (db.CannotConnectError, db.NoDatabaseError) as e:
        sys.stderr.write(f"error: {e}\n")
        return 4
    except workflow.Unreachable as e:
        sys.stderr.write(f"error: {e}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
