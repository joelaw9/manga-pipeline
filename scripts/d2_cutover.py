"""Decide again the chapters waiting on junk candidates (plan phase-10-6, step 3; SPEC "Junk decisions", Candidates).

Before PR 3 a unit of a series' first 3 chapters was a candidate for that alone (the first-3 rule, removed by D2). A
chapter at the junk stage waiting on junk_decision has its recorded candidates and bundles cleared: `process` ends its
wait (an empty record is a wait that is over) and decides it again from its stored scan, so a candidate it waited on
only by the first-3 rule is no longer waited on; a candidate with another reason is offered again. A needs_human
chapter is left alone: its retry decides it again. So is a chapter of a needs_human series: `process` ends no wait of
one, and its candidates, no longer listed, would be removed by junk review's cleanup before it is decided again. The
junk refill is not changed: it records the first decide after a scan only. Nothing else is written: no chapter status,
no decision. Run it once, under `state pause`, after `state version --yes` (deploy step 3) and before the resume, so
that no machine still on the old program decides the chapters first. Under lock.IDLE exclusive: no part runs
meanwhile; 1 transaction. --dry-run counts and writes nothing.

Usage, from the project root:
python -m scripts.d2_cutover [--dry-run] [--config PATH]
Exit 0; 3 when a part runs.
"""

import sys

from manga_pipeline import db
from scripts import _common

CHAPTERS = """SELECT c.id FROM chapter c JOIN junk_scan js ON js.chapter_id = c.id JOIN series s ON s.id = c.series_id
    WHERE c.stage = 'junk' AND c.status = 'waiting' AND c.waiting_on = 'junk_decision' AND s.status = 'ok'
    AND js.candidates <> '[]'
    ORDER BY c.id"""


def run(conn: db.Connection, *, dry_run: bool) -> list[str]:
    """Clear the chapters' recorded candidates and bundles in 1 transaction (none with dry_run); return the lines."""
    if dry_run:
        ids = [r["id"] for r in conn.execute(CHAPTERS).fetchall()]
    else:
        with db.transaction(conn):
            ids = [r["id"] for r in conn.execute(CHAPTERS).fetchall()]
            _common.clear_junk_scan_candidates(conn, ids)
    return [
        f"chapters waiting on junk candidates: {len(ids)}" + (" (dry run: nothing cleared)" if dry_run else " cleared")
    ]


def main(argv: list[str] | None = None) -> int:
    """Clear them on the configured database; print the count."""
    return _common.run_cutover("Decide again the chapters waiting on junk candidates.", run, argv)


if __name__ == "__main__":
    sys.exit(main())
