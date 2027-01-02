"""Calibrate series in bulk from a spread of their files, ahead of their conversions (SPEC "Calibration").

The series the convert stage would spread at its first conversion (in scope, ok, admitted, layout pages or strip,
calibration_spread.due: no group fixed, no samples, at least 3 files), each spread by calibration_spread and written in
1 transaction. --series takes the listed series whatever their groups and file count; --dry-run writes nothing.

The share failing, a machine error (an OSError with an errno), a second encode tool failure or a scorer error leaves the
series as it was and the run goes on. Series with an open conversion chapter go first. The preflight checks of the share
folders, the image tools, scratch space and long paths run first. Under lock.IDLE exclusive: no part runs meanwhile.

Usage, from the project root:
python -m scripts.calibrate_spread [--series ID ...] [--dry-run] [--config PATH]
Exit 0; 1 when the scorer cannot be loaded; 3 when a part runs; 4 when a preflight check fails.
"""

import argparse
import io
import os
import shutil
import sys
from collections.abc import Iterator, Sequence
from contextlib import closing
from pathlib import Path

from manga_pipeline import calibration_spread, config, conversions, db, lock, preflight, settings, workflow
from manga_pipeline.convert import calibrate, image, plan, tools, vship
from manga_pipeline.db import sql
from manga_pipeline.stages import convert

FOLDER = "calibrate-spread"  # below paths.scratch: 1 folder per run (its pid)
CHECKS = (
    preflight.SHARE_FOLDERS_PRESENT,
    preflight.IMAGE_TOOLS,
    preflight.MachineCheck("scorer settings", preflight.HARD, preflight.scorer_settings),
    preflight.SCRATCH_SPACE,
    preflight.LONG_PATHS,
)
NOT_TAKEN = "not taken (not in scope, ok, admitted, of layout pages or strip)"

SERIES = sql.SQL("""SELECT s.id, s.name, c.layout, c.page_aspect FROM series s
    JOIN series_conversion c ON c.series_id = s.id
    WHERE c.layout IN ('pages', 'strip') AND s.status = 'ok' AND {scope} AND {admitted}
        AND (%(series)s::bigint[] IS NULL OR s.id = ANY(%(series)s::bigint[]))
    ORDER BY NOT EXISTS (SELECT 1 FROM chapter WHERE chapter.series_id = s.id AND {open}), s.id""").format(
    scope=workflow.SCOPE, admitted=workflow.ADMITTED, open=conversions.OPEN
)


def _unguarded(_conn: db.Connection) -> None:
    """Check nothing: the script holds lock.IDLE exclusive, so no part claims a chapter meanwhile."""


def _line(series: db.Row, result: calibration_spread.Result, before: dict[str, calibrate.Group]) -> str:
    """Return the series' output line: each group's q and why, the files picked and left out, the rows replaced."""
    head = f"series {series['id']} ({series['name']}, {series['layout']})"
    left = "".join(f"; left out {b.name}: {b.why}" for b in result.left_out)
    if not result.picked:
        return f"{head}: fewer than {calibration_spread.PICKED} usable files; nothing written{left}"
    groups = "; ".join(f"{g} q{q} ({why})" for g, (q, why) in result.groups.items())
    old = "; ".join(
        f"was {g} q{r['q']} fixed {r['fixed']} ({r['why']}), {len(r['samples'])} samples"
        for g, r in before.items()
        if r["origin"] != "record"
    )
    return f"{head}: {groups}; files {', '.join(result.picked)}{left}" + (f"; {old}" if old else "")


def _scratch(cfg: config.Config) -> Path:
    """Return this run's scratch folder, the folders of earlier runs removed (no other run holds the lock)."""
    base = config.abs_path(cfg["paths"]["scratch"]) / FOLDER
    shutil.rmtree(base, ignore_errors=True)
    mine = base / str(os.getpid())
    mine.mkdir(parents=True)
    return mine


def _layout(series: db.Row) -> plan.SeriesLayout:
    """Return the series' stored layout, its page aspect None when unset."""
    aspect = plan.read_page_aspect(series["id"], series["page_aspect"]) if series["page_aspect"] else None
    return plan.SeriesLayout(series["layout"], aspect)


def run(
    cfg: config.Config, conn: db.Connection, encoder: image.Encoder, series: Sequence[int] | None, *, dry_run: bool
) -> Iterator[str]:
    """Spread every series the run takes, yielding 1 line each as it is done, then the summary.

    series: the listed series, taken whatever their groups and file count; None: every series calibration_spread.due.
    """
    params = {**workflow.scope_params(cfg), "series": None if series is None else list(series)}
    rows = conn.execute(SERIES, params).fetchall()
    found = {r["id"] for r in rows}
    for series_id in series or []:
        if series_id not in found:
            yield f"series {series_id}: {NOT_TAKEN}"
    work = _scratch(cfg)
    counts = {"taken": 0, "spread": 0, "failed": 0, "fewer": 0}
    for row in rows:
        series_files = calibration_spread.files(cfg, conn, row["id"])
        before = calibrate.rows(conn, row["id"])
        if series is None and not calibration_spread.due(before, len(series_files)):
            continue
        counts["taken"] += 1
        series_work = work / f"s{row['id']}"
        try:
            result = calibration_spread.calibrate_series(
                series_files, _layout(row), encoder, series_work, lambda: preflight.share_present(cfg)
            )
        except (workflow.Unreachable, OSError, tools.ToolError, vship.VshipError) as e:  # nothing written
            counts["failed"] += 1
            yield f"series {row['id']} ({row['name']}, {row['layout']}): failed, nothing written: {e}"
            continue
        finally:
            shutil.rmtree(series_work, ignore_errors=True)
        if result.picked and not dry_run:
            calibration_spread.write(conn, row["id"], result, _unguarded)
        counts["spread" if result.picked else "fewer"] += 1
        yield _line(row, result, before)
    shutil.rmtree(work, ignore_errors=True)
    done = "spread (dry run: nothing written)" if dry_run else "spread and written"
    yield (
        f"series: {counts['taken']}; {done}: {counts['spread']}; failed (run again): {counts['failed']}; "
        f"fewer than {calibration_spread.PICKED} usable files: {counts['fewer']}"
    )


def parse(argv: list[str] | None) -> argparse.Namespace:
    """Return the script's arguments."""
    parser = argparse.ArgumentParser(description="Calibrate series in bulk from a spread of their files.")
    parser.add_argument("--series", type=int, nargs="+", help="only these series, whatever their groups and file count")
    parser.add_argument("--dry-run", action="store_true", help="compute and print; write nothing")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Spread the series on the configured database; print 1 line per series and a summary."""
    for stream in (sys.stdout, sys.stderr):  # series and file names print on any console, redirected or not
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    args = parse(argv)
    cfg = settings.load(config.load_machine(args.config))
    try:
        preflight.run(cfg, CHECKS)
    except preflight.PreflightError as e:
        sys.stderr.write(f"error: {e}\n")
        return 4
    with closing(db.open_database(cfg, builds=False)) as conn:
        try:
            with lock.held(conn, (), lock.EXCLUSIVE), convert.encoder(cfg) as encoder:
                for line in run(cfg, conn, encoder, args.series, dry_run=args.dry_run):
                    sys.stdout.write(f"{line}\n")
                    sys.stdout.flush()
        except lock.LockHeld as e:
            sys.stderr.write(f"error: {e}\n")
            return 3
        except vship.VshipError as e:
            sys.stderr.write(f"error: the scorer cannot be loaded: {e}\n")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
