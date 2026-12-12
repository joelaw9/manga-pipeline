"""Delete out-of-scope series rows (agent-workspace/plans/phase-10-25-flat-folders.md, D4 (a); run once, then removed).

Series 1 and 2 belong to Kavita library 6, which the pipeline does not sync, and their published_file rows hold the
library paths that series 249 and 264 move to when folders are flattened (published_file.library_path is UNIQUE).
Each listed series is deleted with every row that references it or its chapters and published files: the tables of
NON_CASCADING in that order, then the series row, whose ON DELETE CASCADE foreign keys remove the rest (a chapter's
page, chapter_edit, junk_scan and volume_cover rows; the series' metadata, naming and cover rows), and the
notifications naming the series (kinds series and title, a failed-cover incident), its chapters (kind chapter) or its
published files (a stuck-rewrite incident). A row of another series that references one of these rows makes the
delete fail: the transaction rolls back and nothing is deleted. Nothing on the share is touched.

Refused, with nothing deleted, unless every listed series exists, is out of scope (its kavita_library_id is set and is
not kavita.library_id) and has no open chapter (status other than done). Under lock.IDLE exclusive: no part runs
meanwhile; 1 transaction. --dry-run prints the counts and writes nothing.

Usage, from the project root:
python -m scripts.drop_library6_series SERIES_ID... [--dry-run] [--config PATH]
Exit 0; 2 when refused; 3 when a part runs.
"""

import argparse
import sys
from collections.abc import Sequence

from manga_pipeline import config, db, incidents
from manga_pipeline.db import sql
from scripts import _common

# The tables whose foreign keys to the series, its chapters or its published files do not cascade: deleted first, in
# this order (a chapter names its published file, so chapters go before published files).
NON_CASCADING = (
    "chapter",
    "published_file",
    "handled_chapter",
    "suwayomi_manga",
    "download_folder",
    "series_conversion",
    "series_calibration",
)


def problems(cfg: config.Config, conn: db.Connection, series_ids: Sequence[int]) -> list[str]:
    """Return why each listed series may not be deleted; empty when all may."""
    rows = {
        r["id"]: r
        for r in conn.execute(
            """SELECT s.id, s.kavita_library_id,
                EXISTS (SELECT 1 FROM chapter c WHERE c.series_id = s.id AND c.status <> 'done') AS open
            FROM series s WHERE s.id = ANY(%s)""",
            (list(series_ids),),
        )
    }
    found: list[str] = []
    for series_id in series_ids:
        row = rows.get(series_id)
        if row is None:
            found.append(f"series {series_id}: no such series")
        elif row["kavita_library_id"] is None or row["kavita_library_id"] == cfg["kavita"]["library_id"]:
            found.append(f"series {series_id}: in scope (Kavita library {row['kavita_library_id']})")
        elif row["open"]:
            found.append(f"series {series_id}: it has an open chapter")
    return found


def counts(conn: db.Connection, series_ids: Sequence[int]) -> list[str]:
    """Return the rows of NON_CASCADING the series hold, 1 line per table."""
    lines: list[str] = []
    for table in NON_CASCADING:
        query = sql.SQL("SELECT count(*) FROM {} WHERE series_id = ANY(%s)").format(sql.Identifier(table))
        lines.append(f"{table}: {db.one_row(conn, query, (list(series_ids),))[0]}")
    return lines


def delete(conn: db.Connection, series_ids: Sequence[int]) -> None:
    """Delete the series and every row that references them or their chapters, inside the caller's transaction."""
    ids = list(series_ids)
    conn.execute(
        """DELETE FROM notification WHERE (kind IN ('series', 'title') AND item_id = ANY(%(ids)s))
            OR (kind = 'chapter' AND item_id IN (SELECT id FROM chapter WHERE series_id = ANY(%(ids)s)))
            OR (kind = 'incident' AND starts_with(text, %(cover)s) AND item_id = ANY(%(ids)s))
            OR (kind = 'incident' AND starts_with(text, %(rewrite)s)
                AND item_id IN (SELECT id FROM published_file WHERE series_id = ANY(%(ids)s)))""",
        {"ids": ids, "cover": incidents.FAILED_COVER, "rewrite": incidents.STUCK_REWRITE},
    )
    for table in NON_CASCADING:
        conn.execute(sql.SQL("DELETE FROM {} WHERE series_id = ANY(%s)").format(sql.Identifier(table)), (ids,))
    conn.execute("DELETE FROM series WHERE id = ANY(%s)", (ids,))


def run(cfg: config.Config, conn: db.Connection, args: argparse.Namespace) -> int:
    """Check, count and unless args.dry_run delete, in 1 transaction; print the lines; return the exit code."""
    with db.transaction(conn):
        found = problems(cfg, conn, args.series_ids)
        if found:
            sys.stderr.write("".join(f"refused: {line}\n" for line in found))
            return 2
        lines = counts(conn, args.series_ids)
        if not args.dry_run:
            delete(conn, args.series_ids)
    done = "dry run: nothing deleted" if args.dry_run else "deleted"
    sys.stdout.write("".join(f"{line}\n" for line in [*lines, f"series {args.series_ids}: {done}"]))
    return 0


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Return the script's arguments."""
    parser = argparse.ArgumentParser(description="Delete out-of-scope series with their rows.")
    parser.add_argument("series_ids", metavar="SERIES_ID", type=int, nargs="+")
    parser.add_argument("--dry-run", action="store_true", help="count only; write nothing")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Delete the listed series on the configured database."""
    args = parse(argv)
    cfg = config.init(args.config)
    return _common.run_exclusive(cfg, lambda conn: run(cfg, conn, args))


if __name__ == "__main__":
    sys.exit(main())
