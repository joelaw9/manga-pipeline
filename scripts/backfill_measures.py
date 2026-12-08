"""One-off backfill of published files' validation measures (plan measure-backfill; SPEC "Validation", downloads.md).

Validate measures every published file of a series lacking page_phashes or strip_length the first time it validates
one of the series' chapters, 1 file at a time. This script measures them ahead of it, in spawned workers, through
validate's own measure_file and store_measures, so the stored values are the ones validate would store.

Series of ok, in-scope series in intake's order: those with ready chapters at discover or validate (claim's order, a
series with a claimed chapter there after the others), then those with other open chapters there, then the rest by id.
Each series' rows still lacking measures are read just before its files are submitted. No lock (the user's approval,
2026-12-06): the update only fills empty columns, so it runs beside every part. A share error or Ctrl-C stops the run:
the series' queued jobs are cancelled, its finished files are stored, and earlier series stay stored. --reverse takes
the series from the end, so a 2nd machine can run beside a 1st: they meet in the middle and share a few series at
most (each run's order is its own snapshot; the fill-only update stores each file once). Each run's progress counts
its own list, so its time left reads about double while both run.

Run: python -m scripts.backfill_measures [--workers N] [--reverse] [--dry-run] [--config PATH]
Exit: 0 done, 1 the share is unreachable or Ctrl-C, 2 bad arguments, 4 a preflight check failed or no database.
"""

import argparse
import io
import json
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from contextlib import closing
from dataclasses import dataclass

from manga_pipeline import calibration_spread, config, db, logs, preflight, workflow
from manga_pipeline.convert import image
from manga_pipeline.db import sql
from manga_pipeline.stages import validate

DEFAULT_WORKERS = 8
PROGRESS_EVERY = 500
MAX_WORKERS = 61  # Windows' ProcessPoolExecutor limit
# not the image tools' check: it tests tool files this script never runs, by paths relative to its own checkout
CHECKS = (
    preflight.SHARE_FOLDERS_PRESENT,
    preflight.LONG_PATHS,
    preflight.Check("Pillow AVIF", preflight.HARD, preflight.pillow_avif),
)
OPEN_STAGES = ("discover", "validate")
UNMEASURED = sql.SQL("(f.page_phashes IS NULL OR f.strip_length IS NULL)")
# rank 0: a ready chapter at discover or validate in an admitted series, ordered by the chapter claim would take first;
# rank 1: another open chapter there; rank 2: the rest
SERIES = sql.SQL("""SELECT s.id, (SELECT count(*) FROM published_file f WHERE f.series_id = s.id AND {unmeasured}),
        CASE WHEN r.first_id IS NOT NULL AND {admitted} THEN 0
            WHEN EXISTS (SELECT 1 FROM chapter o WHERE o.series_id = s.id AND o.status <> 'done'
                AND o.stage = ANY(%(stages)s::text[])) THEN 1
            ELSE 2 END AS rank
    FROM series s
    LEFT JOIN LATERAL (
        SELECT {adopted} AS adopted, c.discovered_at AS first_at, c.id AS first_id
        FROM chapter c
        WHERE c.series_id = s.id AND c.status = 'ready' AND c.stage = ANY(%(stages)s::text[]) AND {not_paused}
        ORDER BY {adopted}, c.discovered_at, c.id
        LIMIT 1) r ON TRUE
    WHERE s.status = 'ok' AND {scope}
        AND EXISTS (SELECT 1 FROM published_file f WHERE f.series_id = s.id AND {unmeasured})
    ORDER BY rank,
        EXISTS (SELECT 1 FROM chapter k WHERE k.series_id = s.id AND k.status = 'claimed'
            AND k.stage = ANY(%(stages)s::text[])),
        r.adopted, s.origin = 'new' AND s.kavita_series_id IS NULL, r.first_at, r.first_id, s.id""").format(
    unmeasured=UNMEASURED,
    admitted=workflow.ADMITTED,
    adopted=workflow.REPLACES_ADOPTED.format(c=sql.Identifier("c")),
    not_paused=workflow.NOT_PAUSED.format(c=sql.Identifier("c")),
    scope=workflow.SCOPE,
)
ROWS = sql.SQL("""SELECT f.id, f.library_path, f.pending_path FROM published_file f
    WHERE f.series_id = %s AND {unmeasured} ORDER BY f.id""").format(unmeasured=UNMEASURED)

type Measured = tuple[int, tuple[list[str], int] | str]


@dataclass(frozen=True)
class Series:
    """A series to measure: its id, its files lacking measures when listed, and its rank (0 = intake waits on it)."""

    id: int
    files: int
    rank: int


@dataclass
class Tally:
    """The run's counts, and where its lines go."""

    out: Callable[[str], None]
    total: int
    stored: int = 0
    skipped: int = 0
    shown: int = 0


def _measure(cfg: config.Config, file_id: int, library_path: str | None, pending_path: str | None) -> Measured:
    """In a worker: 1 file's measures or skip reason; a share error leaves as Unreachable, which pickles whole."""
    with workflow.share_errors():
        return file_id, validate.measure_file(cfg, file_id, library_path, pending_path)


def listed(cfg: config.Config, conn: db.Connection) -> list[Series]:
    """Return the series with files lacking measures, in the order they are measured."""
    params = {"stages": list(OPEN_STAGES), "now": db.now(conn), **workflow.scope_params(cfg)}
    return [Series(r[0], r[1], r[2]) for r in conn.execute(SERIES, params)]


def _measure_series(cfg: config.Config, conn: db.Connection, pool: Executor, series_id: int, tally: Tally) -> None:
    """Measure and store 1 series' files lacking measures; on an error, store the finished ones, then raise."""
    rows = conn.execute(ROWS, (series_id,)).fetchall()
    jobs = [pool.submit(_measure, cfg, r[0], r[1], r[2]) for r in rows]
    try:
        results = calibration_spread.results(
            jobs
        )  # on an error: the queued jobs cancelled, the running ones waited for
    except BaseException:
        _store(conn, [j.result() for j in jobs if j.done() and not j.cancelled() and j.exception() is None], tally)
        raise
    _store(conn, results, tally)


def _store(conn: db.Connection, results: Sequence[Measured], tally: Tally) -> None:
    batch: list[tuple[str, int, int]] = []
    for file_id, result in results:
        if isinstance(result, str):
            tally.skipped += 1
            tally.out(f"skipped: {result}")
            continue
        tally.stored += 1
        batch.append((json.dumps(result[0]), result[1], file_id))
        if len(batch) >= validate.MEASURE_BATCH:
            validate.store_measures(conn, batch)
            batch.clear()
    if batch:
        validate.store_measures(conn, batch)


@dataclass(frozen=True)
class Options:
    """A run's spawned workers; dry_run only counts; reverse takes the series from the end of the order."""

    workers: int
    dry_run: bool = False
    reverse: bool = False


def run(cfg: config.Config, conn: db.Connection, out: Callable[[str], None], options: Options) -> None:
    """Measure every listed series' files lacking measures and store them; out receives each line to print."""
    series = listed(cfg, conn)
    if options.reverse:  # a 2nd machine works towards a 1st one from the other end
        series.reverse()
    tally = Tally(out, total=sum(s.files for s in series))
    waiting = [s for s in series if s.rank == 0]
    out(
        f"{tally.total} files lacking measures in {len(series)} series; "
        f"{sum(s.files for s in waiting)} of them in the {len(waiting)} series intake waits on"
    )
    if options.dry_run:
        return
    start = time.monotonic()
    with image.pool(options.workers) as pool:
        for s in series:
            _measure_series(cfg, conn, pool, s.id, tally)
            done = tally.stored + tally.skipped
            if done - tally.shown >= PROGRESS_EVERY:
                tally.shown = done
                rate = done / max(time.monotonic() - start, 1e-9)
                left = max(tally.total - done, 0) / rate if rate else 0
                out(
                    f"progress: {done} of {tally.total} ({tally.skipped} skipped), {rate:.1f} files/s, "
                    f"~{left / 60:.0f} min left"
                )
    out(f"done: {tally.stored} stored, {tally.skipped} skipped, in {(time.monotonic() - start) / 60:.1f} min")


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Return the script's arguments."""
    parser = argparse.ArgumentParser(description="Measure published files lacking validation measures, in parallel.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="spawned measuring workers")
    parser.add_argument("--dry-run", action="store_true", help="print the counts; measure nothing")
    parser.add_argument("--reverse", action="store_true", help="take the series from the end of the order")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the backfill on the configured database; print progress and a summary."""
    for stream in (sys.stdout, sys.stderr):  # file names print on any console, redirected or not
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    args = parse(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        sys.stderr.write(f"error: --workers must be 1 to {MAX_WORKERS}\n")
        return 2
    cfg = config.init(args.config)
    logs.setup(cfg, None)

    def out(line: str) -> None:
        sys.stdout.write(f"{line}\n")
        sys.stdout.flush()

    try:
        preflight.run(cfg, CHECKS)
        with closing(db.open_database(cfg, builds=False)) as conn:
            run(cfg, conn, out, Options(args.workers, dry_run=args.dry_run, reverse=args.reverse))
    except (preflight.PreflightError, db.CannotConnectError, db.NoDatabaseError) as e:
        sys.stderr.write(f"error: {e}\n")
        return 4
    except workflow.Unreachable as e:
        sys.stderr.write(f"error: {e}\n")
        return 1
    except KeyboardInterrupt:
        sys.stderr.write("error: interrupted; the finished files are stored\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
