"""The reviewed tag of junk decisions (SPEC "Junk decisions", decisions): set and cleared in place.

A person's OK in the review tool is the decision's `reviewed` tag (`decision_store.TAGS`). It is written on the row
itself: no act, no new id, and an OK never blocks `junk undo` of an earlier act.
"""

from collections.abc import Iterable

from manga_pipeline import db
from manga_pipeline.junk import decision_store


def set_reviewed(conn: db.Connection, ids: Iterable[int], *, on: bool) -> list[int]:
    """Set (`on=True`) or clear (`on=False`) `reviewed` on active decisions in the caller's transaction."""
    db.require_transaction(conn, "set_reviewed")
    wanted = set(ids)
    if not wanted:
        return []
    rows = conn.execute(
        db.sql.SQL("SELECT id, tags FROM decision WHERE id = ANY(%s) AND {} ORDER BY id").format(decision_store.ACTIVE),
        (sorted(wanted),),
    ).fetchall()
    missing = sorted(wanted - {int(r["id"]) for r in rows})
    if missing:
        msg = f"decision(s) {missing} not active: their reviewed tag cannot change"
        raise ValueError(msg)
    changed: list[int] = []
    for r in rows:
        did = int(r["id"])
        tags = tuple(r["tags"])
        if (decision_store.REVIEWED in tags) != on:
            decision_store.set_tags(conn, did, decision_store.tagged(tags, decision_store.REVIEWED, on=on))
            changed.append(did)
    return changed
