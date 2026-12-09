"""Re-evaluate the stored computed strip layouts by the book-page rule (plan layout-book-pages; SPEC "State").

Each series stored as `strip` with origin `computed` (or each listed one, refused unless it is one) is measured again
by the book test alone (strip.book_layout over strip.page_shapes; its geometry is not decided again): skipped when its
override file names a layout or is malformed (listed); `claimed` when its stored genres claim strip
(strip.claims_strip); else sampled as adoption samples a series (adoption.sample_pages over its confirmed files in
adoption.sample_key order: each its original, else its library file when origin `library` or `bulk`; a pipeline file
with no original, a file with no number and a path this machine cannot open are left out and listed). A series whose
sample is a book's flips, in 1 transaction: layout `pages`, workflow.layout_changed, `junk` NULL on its pipeline files
(strip rows mean nothing under `pages`), its `computed` calibration groups deleted (the convert stage spreads or
samples again; `record` groups kept). Per flip it prints the files `rewrite rebuild` takes (REBUILDABLE; one whose
original is not on the share marked) and its pipeline files with no original; it queues nothing. Run under
`state pause`, after `state version --yes`, before the resume: lock.IDLE exclusive for the whole run. --dry-run takes
no lock and writes nothing. A share error stops the run (Unreachable); flips made so far stay.

Usage, from the project root:
python -m scripts.reclassify_layouts [--series ID...] [--dry-run] [--config PATH]
Exit 0; 2 a listed series is not a computed strip; 3 when a part runs.
"""

import argparse
import shutil
import sys
from collections.abc import Sequence
from contextlib import closing

from manga_pipeline import adoption, config, conversions, db, errors, names, strip, volumes, workflow
from manga_pipeline.db import sql
from manga_pipeline.metadata import merge
from scripts import _common

SCRATCH = "reclassify-"  # <paths.scratch>/reclassify-<series id>/: a series' sample, removed when it is measured
COMPUTED_STRIPS = "SELECT series_id FROM series_conversion WHERE layout = 'strip' AND origin = 'computed'"
REBUILD_IDS = sql.SQL("""SELECT f.id, f.original FROM published_file f JOIN series s ON s.id = f.series_id
    WHERE f.series_id = %(series)s AND {rebuildable} ORDER BY f.id""").format(rebuildable=conversions.REBUILDABLE)


def _verdict(cfg: config.Config, conn: db.Connection, series_id: int) -> tuple[str, list[str]]:
    """Return (verdict, lines): "book", "not book", "claimed", "skipped" or "held", and the lines naming why."""
    series = db.one_row(conn, "SELECT rules_key FROM series WHERE id = %s", (series_id,))
    if series["rules_key"]:
        try:
            wanted = volumes.override_layout(config.abs_path(cfg["paths"]["naming_overrides"]), series["rules_key"])
        except ValueError as e:  # volumes.OverrideError, or a layout that is neither strip nor pages
            return "skipped", [f"  override file of {series['rules_key']}: {e}"]
        if wanted:
            return "skipped", [f"  its override file names layout {wanted}"]
    if strip.claims_strip(merge.stored_genres(conn, series_id)):
        return "claimed", []
    paths, lines = _sample_paths(conn, series_id)
    root = config.abs_path(cfg["paths"]["scratch"]) / f"{SCRATCH}{series_id}"
    try:
        sample = adoption.sample_pages(cfg, paths, root)
        if isinstance(sample, adoption.Problem):
            return "held", [*lines, f"  {sample.kind}: {sample.text}"]
        lines += [f"  left out {why}" for why in sample.left_out]
        book = strip.book_layout([strip.page_shapes(c) for c in sample.picked])
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return ("book" if book else "not book"), lines


def _sample_paths(conn: db.Connection, series_id: int) -> tuple[list[str], list[str]]:
    """Return (the stored paths to sample in adoption.sample_key order, the lines naming each file left out)."""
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
        else:
            keyed.append((adoption.sample_key(None if season is None else int(float(season)), number), path))
    return [path for _, path in sorted(keyed)], lines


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
    with workflow.share_errors():
        gone = [r["id"] for r in rebuilds if not errors.exists(config.to_local(cfg, r["original"]))]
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


def run(cfg: config.Config, conn: db.Connection, series: Sequence[int], *, dry_run: bool) -> tuple[int, list[str]]:
    """Re-evaluate the computed strips (or the listed series); return (exit code, the lines to print)."""
    computed = [r[0] for r in conn.execute(COMPUTED_STRIPS + " ORDER BY series_id")]
    if series:
        refused = [s for s in series if s not in computed]
        if refused:
            return 2, [f"series {s}: not a computed strip" for s in refused]
        computed = list(dict.fromkeys(series))
    lines: list[str] = []
    flips = 0
    for series_id in computed:
        verdict, why = _verdict(cfg, conn, series_id)
        if verdict == "book":
            flips += 1
            done = ["  (dry run: not flipped)"] if dry_run else _flip(conn, series_id)
            lines += [f"series {series_id}: book: flips to pages", *why, *done, *_files(cfg, conn, series_id)]
        else:
            lines += [f"series {series_id}: {verdict}", *why]
    lines.append(f"{flips} of {len(computed)} series {'would flip' if dry_run else 'flipped'}")
    return 0, lines


def main(argv: list[str] | None = None) -> int:
    """Re-evaluate on the configured database; print a line per series."""
    parser = argparse.ArgumentParser(description="Re-evaluate the stored computed strip layouts by the book rule.")
    parser.add_argument("--series", type=int, nargs="+", default=[], help="only these series (computed strips)")
    parser.add_argument("--dry-run", action="store_true", help="measure only; take no lock, write nothing")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    args = parser.parse_args(argv)
    cfg = config.init(args.config)

    def work(conn: db.Connection) -> int:
        code, lines = run(cfg, conn, args.series, dry_run=args.dry_run)
        sys.stdout.write("".join(f"{line}\n" for line in lines))
        return code

    if args.dry_run:
        with closing(db.open_database(cfg, builds=False)) as conn:
            return work(conn)
    return _common.run_exclusive(cfg, work)


if __name__ == "__main__":
    sys.exit(main())
