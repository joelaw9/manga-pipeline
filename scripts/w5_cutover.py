"""Close the tail-piece candidates chapters wait on unbundled (plan phase-10-5, step 2; SPEC "Junk decisions").

Before the rest of card (W5), every tail piece was its own candidate. A chapter of a strip series at the junk stage,
waiting or needs_human, whose recorded candidates include a piece candidate has its recorded candidates and bundles
cleared: its old candidates close, and `process` ends its junk_decision wait (an empty record is a wait that is over)
and decides it again, recording its bundle; a needs_human chapter decides again on its retry. Nothing else is written:
no chapter status, no decision. Run it after the deploy has applied schema step 0078 (after `state version --yes` or
the first locked command): it needs the `bundles` column. Under lock.IDLE exclusive: no part runs meanwhile; 1
transaction. --dry-run counts and writes nothing.

Usage, from the project root:
python -m scripts.w5_cutover [--dry-run] [--config PATH]
Exit 0; 3 when a part runs.
"""

import sys

from manga_pipeline import db
from scripts import _common

CHAPTERS = """SELECT c.id, c.status FROM chapter c
    JOIN junk_scan js ON js.chapter_id = c.id
    JOIN series_conversion sc ON sc.series_id = c.series_id
    WHERE c.stage = 'junk' AND c.status IN ('waiting', 'needs_human') AND sc.layout = 'strip'
        AND EXISTS (SELECT 1 FROM junk_candidate k WHERE k.kind = 'piece' AND js.candidates::jsonb @> to_jsonb(k.id))
    ORDER BY c.id"""


def run(conn: db.Connection, *, dry_run: bool) -> list[str]:
    """Clear the chapters' recorded candidates and bundles in 1 transaction (none with dry_run); return the lines."""
    if dry_run:
        rows = conn.execute(CHAPTERS).fetchall()
        ids = [r["id"] for r in rows]
    else:
        with db.transaction(conn):
            rows = conn.execute(CHAPTERS).fetchall()
            ids = [r["id"] for r in rows]
            _common.clear_junk_scan_candidates(conn, ids)
    by_status = {s: sum(r["status"] == s for r in rows) for s in ("waiting", "needs_human")}
    counts = ", ".join(f"{s} {n}" for s, n in by_status.items())
    return [f"chapters: {len(ids)} ({counts})" + (" (dry run: nothing cleared)" if dry_run else " cleared")]


def main(argv: list[str] | None = None) -> int:
    """Clear them on the configured database; print the count."""
    return _common.run_cutover("Clear the unbundled tail-piece candidates chapters wait on.", run, argv)


if __name__ == "__main__":
    sys.exit(main())
