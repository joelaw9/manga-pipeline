"""Re-evaluate the stored computed strip layouts by the book-page rule (plan layout-book-pages; SPEC "State").

Each series stored as `strip` with origin `computed` (or each listed one: refused unless its layout is computed; one
already flipped to `pages` has its files listed again, so a stopped run is rerun with the same list) is measured again
by the book test alone (strip.book_sample; its geometry is not decided again): skipped when its
override file names a layout or is malformed (listed); `claimed` when its stored genres claim strip
(strip.claims_strip); else sampled as adoption samples a series (adoption.sample_pages over its confirmed files in
adoption.sample_key order: each its original, else its library file when origin `library` or `bulk`; a pipeline file
with no original, an original no longer in retention, a file with no number and a path this machine cannot open are
left out and listed). A series whose
sample is a book's flips, in 1 transaction: layout `pages`, workflow.layout_changed, `junk` NULL on its pipeline files
(strip rows mean nothing under `pages`), its `computed` calibration groups deleted (the convert stage spreads or
samples again; `record` groups kept). Per flip it prints the files `rewrite rebuild` takes (REBUILDABLE; one whose
original is not on the share marked) and its pipeline files with no original; it queues nothing. Run under
`state pause`, after `state version --yes`, before the resume: lock.IDLE exclusive for the whole run. --dry-run takes
no lock and writes nothing. Each line is printed as it is known. A share error stops the run (Unreachable); flips
made so far stay.

Usage, from the project root:
python -m scripts.reclassify_layouts [--series ID...] [--dry-run] [--config PATH]
Exit 0; 1 the share is unreachable (the flips printed are made); 2 a listed series' layout is not computed; 3 when a
part runs.
"""

import argparse
import io
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from contextlib import closing

from manga_pipeline import adoption, config, conversions, db, errors, names, strip, volumes, workflow
from manga_pipeline.db import sql
from manga_pipeline.metadata import merge
from scripts import _common

SCRATCH = "reclassify-"  # <paths.scratch>/reclassify-<series id>-<pid>/: a series' sample, removed once measured
COMPUTED = "SELECT series_id, layout FROM series_conversion WHERE origin = 'computed' ORDER BY series_id"
REBUILD_IDS = sql.SQL("""SELECT f.id, f.original FROM published_file f JOIN series s ON s.id = f.series_id
    WHERE f.series_id = %(series)s AND {rebuildable} ORDER BY f.id""").format(rebuildable=conversions.REBUILDABLE)


def _verdict(cfg: config.Config, conn: db.Connection, series_id: int) -> tuple[str, list[str]]:
    """Return (verdict, lines): "book", "not book", "claimed", "skipped" or "held", and the lines naming why."""
    series = db.one_row(conn, "SELECT rules_key FROM series WHERE id = %s", (series_id,))
    if series["rules_key"]:
        try:
            with workflow.share_errors():
                wanted = volumes.override_layout(config.abs_path(cfg["paths"]["naming_overrides"]), series["rules_key"])
        except ValueError as e:  # volumes.OverrideError, or a layout that is neither strip nor pages
            return "skipped", [f"  override file of {series['rules_key']}: {e}"]
        if wanted:
            return "skipped", [f"  its override file names layout {wanted}"]
    if strip.claims_strip(merge.stored_genres(conn, series_id)):
        return "claimed", []
    paths, lines = _sample_paths(cfg, conn, series_id)
    root = config.abs_path(cfg["paths"]["scratch"]) / f"{SCRATCH}{series_id}-{os.getpid()}"
    try:
        sample = adoption.sample_pages(cfg, paths, root)
        if isinstance(sample, adoption.Problem):
            return "held", [*lines, f"  {sample.kind}: {sample.text}"]
        lines += [f"  left out {why}" for why in sample.left_out]
        book = strip.book_sample(sample.picked)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return ("book" if book else "not book"), lines


def _sample_paths(cfg: config.Config, conn: db.Connection, series_id: int) -> tuple[list[str], list[str]]:
    """Return (the stored paths to sample in adoption.sample_key order, the lines naming each file left out).

    An original no longer in retention is left out (the share's errors raise Unreachable).
    """
    rows = conn.execute(
        """SELECT id, origin, original, library_path, identity FROM published_file
        WHERE series_id = %s AND state = 'confirmed' ORDER BY id""",
        (series_id,),
    ).fetchall()
    keyed: list[tuple[tuple[int, float], str]] = []
    lines: list[str] = []
    for r in rows:
        path = r["original"] or (r["library_path"] if r["origin"] in {"library", "bulk"} else None)
        _, season, _, number, _ = names.read_identity(r["identity"])
        if path is None:
            lines.append(f"  left out file {r['id']}: a pipeline file with no original")
        elif number is None:
            lines.append(f"  left out file {r['id']}: no number")
        elif workflow.unusable_here(path):
            lines.append(f"  left out file {r['id']}: this machine cannot open {path}")
        elif r["original"] and not _exists(cfg, path):
            lines.append(f"  left out file {r['id']}: its original {path} is no longer in retention")
        else:
            keyed.append((adoption.sample_key(None if season is None else int(float(season)), number), path))
    return [path for _, path in sorted(keyed)], lines


def _exists(cfg: config.Config, stored: str) -> bool:
    with workflow.share_errors():
        return errors.exists(config.to_local(cfg, stored))


def _flip(conn: db.Connection, series_id: int) -> list[str]:
    """Store the series as pages in 1 transaction; return the lines naming its rebuilds and calibration groups."""
    with db.transaction(conn):
        flipped = conn.execute(
            """UPDATE series_conversion SET layout = 'pages'
            WHERE series_id = %s AND layout = 'strip' AND origin = 'computed' RETURNING 1""",
            (series_id,),
        ).fetchone()
        if flipped is None:
            return ["  no longer a computed strip: left as it is"]
        workflow.layout_changed(conn, series_id)
        conn.execute("UPDATE published_file SET junk = NULL WHERE series_id = %s AND origin = 'pipeline'", (series_id,))
        groups = [
            r[0]
            for r in conn.execute(
                "DELETE FROM series_calibration WHERE series_id = %s AND origin = 'computed' RETURNING grp",
                (series_id,),
            )
        ]
    return [f"  calibration groups deleted: {', '.join(sorted(groups)) or 'none'}"]


def _files(cfg: config.Config, conn: db.Connection, series_id: int) -> list[str]:
    """Return the lines naming the series' rebuildable files and its pipeline files with no original."""
    params: dict[str, object] = {**workflow.scope_params(cfg), "series": series_id}
    rebuilds = conn.execute(REBUILD_IDS, params).fetchall()
    gone = [r["id"] for r in rebuilds if not _exists(cfg, r["original"])]
    bare = [
        r[0]
        for r in conn.execute(
            """SELECT id FROM published_file
            WHERE series_id = %s AND origin = 'pipeline' AND state = 'confirmed' AND original IS NULL ORDER BY id""",
            (series_id,),
        )
    ]
    return [
        f"  rebuild: {' '.join(str(r['id']) for r in rebuilds) or 'none'}",
        *([f"  original not on the share: {' '.join(map(str, gone))}"] if gone else []),
        f"  no original (left stitched): {' '.join(map(str, bare)) or 'none'}",
    ]


def run(
    cfg: config.Config, conn: db.Connection, series: Sequence[int], emit: Callable[[str], None], *, dry_run: bool
) -> int:
    """Re-evaluate the computed strips (or the listed series), emitting each line as it is known; return the exit code.

    A listed series already stored as computed pages (flipped by an earlier run) has its files listed again.
    """
    stored = {r[0]: r[1] for r in conn.execute(COMPUTED)}
    todo = [s for s, layout in stored.items() if layout == "strip"]
    if series:
        refused = [s for s in series if s not in stored]
        for s in refused:
            emit(f"series {s}: not a computed layout")
        if refused:
            return 2
        todo = list(dict.fromkeys(series))
    flips = 0
    for series_id in todo:
        if stored[series_id] == "pages":
            for line in [f"series {series_id}: already pages", *_files(cfg, conn, series_id)]:
                emit(line)
            continue
        verdict, why = _verdict(cfg, conn, series_id)
        if verdict != "book":
            for line in [f"series {series_id}: {verdict}", *why]:
                emit(line)
            continue
        flips += 1
        done = ["  (dry run: not flipped)"] if dry_run else _flip(conn, series_id)
        for line in [f"series {series_id}: book: flips to pages", *why, *done, *_files(cfg, conn, series_id)]:
            emit(line)
    emit(f"{flips} of {len(todo)} series {'would flip' if dry_run else 'flipped'}")
    return 0


def _emit(line: str) -> None:
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    """Re-evaluate on the configured database; print a line per series as it is decided."""
    parser = argparse.ArgumentParser(description="Re-evaluate the stored computed strip layouts by the book rule.")
    parser.add_argument("--series", type=int, nargs="+", default=[], help="only these series (computed layouts)")
    parser.add_argument("--dry-run", action="store_true", help="measure only; take no lock, write nothing")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # series paths print on any console, redirected or not
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    cfg = config.init(args.config)

    def work(conn: db.Connection) -> int:
        try:
            return run(cfg, conn, args.series, _emit, dry_run=args.dry_run)
        except workflow.Unreachable as e:  # the flips printed so far are made; rerun with the same arguments
            sys.stderr.write(f"error: {e}\n")
            return 1

    if args.dry_run:
        with closing(db.open_database(cfg, builds=False)) as conn:
            return work(conn)
    return _common.run_exclusive(cfg, work)


if __name__ == "__main__":
    sys.exit(main())
