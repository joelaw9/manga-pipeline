"""The reviewed tag of junk decisions (plan junk-tags; SPEC "Junk decisions", decisions): set and cleared in place.

A person's OK in the review tool is the decision's reviewed tag (store.TAGS). It is written on the row itself: no act,
no new id, so the store's version does not move (no version-cached reader reads the tag, store's header) and an OK
never blocks `junk undo` of an earlier act.
"""

from collections.abc import Iterable

from manga_pipeline import db
from manga_pipeline.junk import store


def set_reviewed(conn: db.Connection, ids: Iterable[int], *, on: bool) -> list[int]:
    """Set (on) or clear the reviewed tag on active decisions, in the caller's transaction; return those changed.

    Per row and idempotent: a row already so is left. ValueError for an id that is no active decision; nothing is
    changed then.
    """
    db.require_transaction(conn, "set_reviewed")
    wanted = set(ids)
    rows = conn.execute(
        db.sql.SQL("SELECT id, tags FROM junk_decision WHERE id = ANY(%s) AND {} ORDER BY id").format(store.ACTIVE),
        (sorted(wanted),),
    ).fetchall()
    missing = sorted(wanted - {r["id"] for r in rows})
    if missing:
        msg = f"decision(s) {missing} not active: their reviewed tag cannot change"
        raise ValueError(msg)
    changed = [
        (store.tagged(r["tags"], store.REVIEWED, on=on), r["id"]) for r in rows if (store.REVIEWED in r["tags"]) != on
    ]
    db.executemany(conn, "UPDATE junk_decision SET tags = %s WHERE id = %s", changed)
    return [i for _, i in changed]
