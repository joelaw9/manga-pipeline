"""`junk settle` (SPEC "Junk decisions", decision commands): re-decide the chapters waiting on named candidates.

Once a unit's last cut is recorded, the chapters whose scans list its candidate are made ready again, so the junk stage
decides each with the cuts recorded now. It writes no decision: where a unit of the candidate is left, the stage offers
it again. No lock; 1 transaction.
"""

from collections.abc import Sequence

from manga_pipeline import db, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import candidates


def _checked(conn: db.Connection, candidate_ids: Sequence[int], review_id: str | None) -> None:
    """Refuse a candidate named twice, an unknown one, and within a review one it did not list."""
    if len(set(candidate_ids)) != len(candidate_ids):
        msg = f"a candidate is named twice: {list(candidate_ids)}"
        raise workflow.Refused(msg)
    rows = {
        r["id"]: r
        for r in conn.execute(
            "SELECT id, review_id, review_open FROM junk_candidate WHERE id = ANY(%s)", (list(candidate_ids),)
        )
    }
    for cid in candidate_ids:
        row = rows.get(cid)
        if row is None:
            msg = f"no junk candidate {cid}"
            raise workflow.Refused(msg)
        if review_id and (row["review_id"] != review_id or row["review_open"] != 1):
            msg = f"junk candidate {cid} was not listed by this review"
            raise workflow.Refused(msg)


def run(conn: db.Connection, candidate_ids: Sequence[int], review_id: str | None) -> list[str]:
    """Make the needs_human and junk_decision-waiting chapters listing each candidate ready again; return the lines."""
    lines: list[str] = []
    with db.transaction(conn):
        _checked(conn, candidate_ids, review_id)
        query = sql.SQL("SELECT c.id FROM {} ORDER BY c.id").format(candidates.WAITING_FOR)
        listing = {cid: [r["id"] for r in conn.execute(query, (cid,))] for cid in candidate_ids}
        ready = set(workflow.ready_junk(conn, [c for ids in listing.values() for c in ids]))
        for cid, ids in listing.items():
            mine = [c for c in ids if c in ready]
            if mine:
                lines.append(f"junk candidate {cid}: chapter(s) {' '.join(map(str, mine))} ready again")
            else:
                lines.append(f"junk candidate {cid}: no needs_human or waiting chapter lists it")
    return lines
