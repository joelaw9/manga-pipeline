"""`junk redecide`, `junk no-train`, `junk mixed`, `junk blanked`, `junk undo` (SPEC "Junk decisions").

Each change is an act.

An act writes decisions and retires others in 1 transaction, logged row by row (store.write, store.retire); `junk undo`
reverses an act exactly: what it wrote is retired, what it retired is active again. No lock; a person's command.
"""

import shlex
from collections.abc import Callable, Sequence
from typing import NamedTuple

from manga_pipeline import db
from manga_pipeline.db import sql
from manga_pipeline.errors import Refused
from manga_pipeline.junk import store, where

VERDICTS = ("junk", "keep")
NO_TRAIN_COMMAND = "junk no-train"  # an act's command starts so when it set or cleared no-train tags (junk show)
MIXED_COMMAND = "junk mixed"  # an act's command starts so when it set or ended mixed marks
BLANKED_COMMAND = "junk blanked"  # an act's command starts so when it set blanked tags


def _rows(conn: db.Connection, ids: Sequence[int]) -> list[db.Row]:
    """Return the decisions ids, each active; Refused for an unknown or inactive one."""
    rows: list[db.Row] = []
    for i in ids:
        row = store.get(conn, i)
        if row is None:
            msg = f"no junk decision {i}"
            raise Refused(msg)
        if not store.is_active(row):
            msg = f"junk decision {i} is not active (it is history): nothing to re-decide"
            raise Refused(msg)
        rows.append(row)
    return rows


class Blocked(Refused):
    """An act refused because written junk keys are still decided the other way; blockers: the deciding decisions."""

    def __init__(self, msg: str, blockers: tuple[int, ...]) -> None:
        """Store the message and the blockers."""
        super().__init__(msg)
        self.blockers = blockers


class Step(NamedTuple):
    """What an act does to 1 decision: the series it writes 1 of the new verdict in, and whether it retires it."""

    targets: list[str]
    retire: bool


def _checked(conn: db.Connection, ids: Sequence[int], verdict: str, *, copies: bool = False) -> list[db.Row]:
    """Return the decisions ids, active, of the other verdict; Refused otherwise.

    copies: a series decision of the verdict is allowed too (--series copies it into the series named).
    """
    if verdict not in VERDICTS:
        msg = f"verdict must be one of {VERDICTS}, got {verdict!r}"
        raise Refused(msg)
    _distinct(ids)
    rows = _rows(conn, ids)
    for row in rows:
        if row["kind"] in ("cut", "badge"):
            msg = (
                f"junk decision {row['id']} is a {row['kind']} decision: "
                "it changes only by junk undo of the act that wrote it"
            )
            raise Refused(msg)
        if row["verdict"] == verdict and not (copies and row["series_key"] != store.GLOBAL):
            msg = f"junk decision {row['id']} is {verdict} already"
            raise Refused(msg)
    return rows


def _written(row: db.Row, series_key: str, verdict: str, at: str) -> store.Decision:
    return {
        "series_key": series_key,
        "kind": row["kind"],
        "key": row["key"],
        "verdict": verdict,
        "decider": "human",
        "decided_at": at,
        "source": f"redecided decision {row['id']}",
        "images": row["images"],
        "bundle": row["bundle"],  # the bundle mark and no-train carry over to the decision written in its place
        # a review is of the verdict it saw; a badge covered the unit as it was decided
        "tags": [t for t in row["tags"] if t not in store.SAME_VERDICT_TAGS],
    }


def _copy(row: db.Row) -> store.Decision:
    """Return decision row exactly as it is: its decider, time, source, chain and marks stay."""
    return {
        "series_key": row["series_key"],
        "kind": row["kind"],
        "key": row["key"],
        "verdict": row["verdict"],
        "decider": row["decider"],
        "decided_at": row["decided_at"],
        "source": row["source"],
        "images": row["images"],
        "chain": row["chain"],
        "credit": row["credit"],
        "bundle": row["bundle"],
        "tags": row["tags"],
        "mixed_note": row["mixed_note"],
    }


def _distinct(ids: Sequence[int]) -> None:
    if len(set(ids)) != len(ids):
        msg = f"a decision is named twice: {list(ids)}"
        raise Refused(msg)


def _write_again(
    conn: db.Connection, command: str, ids: Sequence[int], at: str, new: Callable[[db.Row], store.Decision]
) -> int:
    """Retire active decisions ids and write new(row) in each one's place, in 1 act, all or none; return the act."""
    with db.transaction(conn):
        rows = _rows(conn, ids)  # still active now
        act = store.new_act(conn, command, at)
        store.retire(conn, [r["id"] for r in rows], act)
        for r in rows:
            row = new(r)  # its own refusals stand as they are
            try:
                store.write(conn, [row], act)
            except ValueError as e:  # an old row today's write checks refuse (store._check)
                msg = f"junk decision {r['id']} cannot be written again as it is: {e}"
                raise Refused(msg) from e
    return act


def no_train(conn: db.Connection, ids: Sequence[int], at: str, *, clear: bool = False) -> int:
    """Set (clear) the no-train tag on active decisions in 1 act, all or none; return the act's id.

    Each is written again as an exact copy with the tag and retired (`junk undo` reverses it). Refused for a repeated,
    unknown or inactive id, an `ml` or cut decision (neither trains), one whose tag is already so, and (clear) one
    carrying the mixed mark.
    """
    _distinct(ids)
    mark = not clear
    for row in _rows(conn, ids):
        if row["decider"] == store.ML or row["kind"] in ("cut", "badge"):
            what = "an ml" if row["decider"] == store.ML else f"a {row['kind']}"
            msg = f"junk decision {row['id']} is {what} decision: it never trains, so it takes no no-train tag"
            raise Refused(msg)
        if (store.NO_TRAIN in row["tags"]) == mark:
            msg = f"junk decision {row['id']} is {'marked' if mark else 'unmarked'} no-train already"
            raise Refused(msg)
        if clear and row["mixed_note"] is not None:
            msg = f"junk decision {row['id']} carries the mixed mark: end it first (junk mixed {row['id']} --done)"
            raise Refused(msg)
    command = " ".join([NO_TRAIN_COMMAND, *map(str, ids), *(["--clear"] if clear else [])])
    return _write_again(
        conn, command, ids, at, lambda r: {**_copy(r), "tags": store.tagged(r["tags"], store.NO_TRAIN, on=mark)}
    )


def mixed(conn: db.Connection, ids: Sequence[int], note: str, at: str) -> int:
    """Set the mixed mark with note on active decisions in 1 act, all or none (SPEC "Junk decisions"); return the act.

    Each is written again as a person's keep (`_written`: no chain, no reviewed tag) with the no-train tag, the note
    and source `mixed: <note>`, and retired (`junk undo` reverses it); a keep already takes it too. Refused for an
    empty note, a repeated, unknown or inactive id, a frame, logo or cut decision, a global one, one with no kept
    image, and one marked mixed already.
    """
    _distinct(ids)
    if not note.strip() or not note.isprintable():
        msg = "the mixed mark needs a note on 1 line (no tab or control character): what is junk, what is content"
        raise Refused(msg)
    for row in _rows(conn, ids):
        why = (
            f"is a {row['kind']} decision: no 1 cut takes its unit out"
            if row["kind"] in store.UNMIXED_KINDS
            else "is global: re-decide it in a series first"
            if row["series_key"] == store.GLOBAL
            else "has no kept image to show its unit"
            if row["images"] is None
            else "is marked mixed already"
            if row["mixed_note"] is not None
            else None
        )
        if why is not None:
            msg = f"junk decision {row['id']} {why}"
            raise Refused(msg)
    command = " ".join([MIXED_COMMAND, *map(str, ids), "--note", shlex.quote(note)])

    def marked(r: db.Row) -> store.Decision:
        base = _written(r, r["series_key"], "keep", at)  # a person's keep: its tags as _written leaves them
        tags = store.tagged(base.get("tags", []), store.NO_TRAIN, on=True)
        return {**base, "source": f"mixed: {note}", "tags": tags, "mixed_note": note}

    return _write_again(conn, command, ids, at, marked)


def mixed_done(conn: db.Connection, ids: Sequence[int], at: str) -> int:
    """End the mixed mark on active decisions in 1 act, all or none: each written again as it is but the note.

    The verdict and the no-train tag stay. Refused for a repeated, unknown or inactive id, and one with no open mark.
    """
    _distinct(ids)
    for row in _rows(conn, ids):
        if row["mixed_note"] is None:
            msg = f"junk decision {row['id']} is not marked mixed"
            raise Refused(msg)
    command = " ".join([MIXED_COMMAND, *map(str, ids), "--done"])
    return _write_again(conn, command, ids, at, lambda r: {**_copy(r), "mixed_note": None})


def _badge_key(conn: db.Connection, badge: int) -> str:
    """Return the series key of the active badge decision badge; Refused otherwise."""
    row = store.get(conn, badge)
    if row is None or row["kind"] != "badge" or not store.is_active(row):
        msg = f"junk decision {badge} is no active badge decision"
        raise Refused(msg)
    return row["series_key"]


def blanked(conn: db.Connection, ids: Sequence[int], badge: int, at: str) -> int:
    """Tag active keeps blanked, as covered by badge decision badge, in 1 act, all or none; return the act's id.

    Each is written again as an exact copy with the blanked tag and no mixed mark (an open one ends), and retired
    (`junk undo` reverses it); the act's command names the badge. Refused for a repeated, unknown or inactive id, a
    frame, logo, cut or badge decision, a global one, a junk one, one tagged blanked already, and a badge that is no
    active badge decision of each one's series. The badge is read again inside the act's transaction.
    """
    _distinct(ids)
    key = _badge_key(conn, badge)
    for row in _rows(conn, ids):
        why = (
            f"is a {row['kind']} decision: a badge covers no such unit"
            if row["kind"] in store.UNMIXED_KINDS
            else "is global: re-decide it in a series first"
            if row["series_key"] == store.GLOBAL
            else "is junk: its unit is removed, not blanked"
            if row["verdict"] != "keep"
            else "is tagged blanked already"
            if store.BLANKED in row["tags"]
            else f"is of another series than badge {badge}"
            if row["series_key"] != key
            else None
        )
        if why is not None:
            msg = f"junk decision {row['id']} {why}"
            raise Refused(msg)
    command = " ".join([BLANKED_COMMAND, *map(str, ids), "--badge", str(badge)])

    def tagged(r: db.Row) -> store.Decision:
        if _badge_key(conn, badge) != r["series_key"]:  # read inside the act's transaction
            msg = f"junk decision {badge} is no badge of the series of junk decision {r['id']}"
            raise Refused(msg)
        return {**_copy(r), "tags": store.tagged(r["tags"], store.BLANKED, on=True), "mixed_note": None}

    return _write_again(conn, command, ids, at, tagged)


def _discovered(conn: db.Connection, row: db.Row, verdict: str) -> Step:
    """Return a global decision's step with neither option: a junk's keeps where its sightings are, a keep retired."""
    if verdict == "junk":
        return Step([], retire=True)
    found = sorted({u.series_key for u in where.decided_by(conn, row)})
    if not found:
        msg = f"global junk decision {row['id']} decides no sighted unit: name --series or --retire it"
        raise Refused(msg)
    return Step(found, retire=True)


def redecide(conn: db.Connection, ids: Sequence[int], verdict: str, at: str) -> int:
    """Re-decide active decisions to verdict in 1 act, all or none (SPEC "Junk decisions"); return the act's id.

    A series decision is retired and 1 of verdict written in its place. A global junk gets keeps in every series whose
    sightings it decides and is retired; a global keep is retired.
    """
    rows = _checked(conn, ids, verdict)
    plan = {
        row["id"]: Step([row["series_key"]], retire=True)
        if row["series_key"] != store.GLOBAL
        else _discovered(conn, row, verdict)  # the sightings are read before the act's transaction
        for row in rows
    }
    return _apply(conn, " ".join(["junk redecide", *map(str, ids), verdict]), verdict, at, plan)


def redecide_in(conn: db.Connection, ids: Sequence[int], verdict: str, series: Sequence[str], at: str) -> int:
    """Re-decide decisions to verdict in the series named only (--series); the decisions named stay.

    A global decision, or a series decision (D12 (b): a series opting out of an agreement it is one of; of its own
    verdict too: a series taking it as a plain decision of its own, with no chain): each series named gets a decision
    of verdict on its kind and key. Refused for a series decision naming its own series, and for 2 decisions that would
    write 1 key in 1 series.
    """
    if len(set(series)) != len(series):
        msg = f"a series is named twice: {list(series)}"
        raise Refused(msg)
    rows = _checked(conn, ids, verdict, copies=True)
    for row in rows:
        if row["series_key"] == store.GLOBAL:
            continue
        if row["series_key"] in series:
            msg = f"junk decision {row['id']} is series {row['series_key']!r}'s own: re-decide it without --series"
            raise Refused(msg)
    missing = store.unknown_series(conn, series)
    if missing:
        msg = f"no series has the key(s) {missing}"
        raise Refused(msg)
    targets: dict[tuple[str, str], int] = {}
    for row in rows:
        other = targets.setdefault((row["kind"], row["key"]), row["id"])
        if other != row["id"]:
            msg = f"junk decisions {other} and {row['id']} are on 1 key: each series named would get 2 decisions on it"
            raise Refused(msg)
    plan = {row["id"]: Step(list(series), retire=False) for row in rows}
    command = " ".join(["junk redecide", *map(str, ids), verdict, *(f"--series {s}" for s in series)])
    return _apply(conn, command, verdict, at, plan)


def retire(conn: db.Connection, ids: Sequence[int], verdict: str, at: str) -> int:
    """Retire series or global decisions (--retire): nothing is written, and their units are decided again or reopen."""
    rows = _checked(conn, ids, verdict)
    plan = {row["id"]: Step([], retire=True) for row in rows}
    return _apply(conn, " ".join(["junk redecide", *map(str, ids), verdict, "--retire"]), verdict, at, plan)


def _apply(conn: db.Connection, command: str, verdict: str, at: str, plan: dict[int, Step]) -> int:
    """Carry out plan as 1 act: retire what it retires, write what it writes, then check the result; all or none."""
    with db.transaction(conn):
        rows = _rows(conn, list(plan))  # still active now
        act = store.new_act(conn, command, at)
        written: list[store.Decision] = []
        for row in rows:
            step = plan[row["id"]]
            for s in step.targets:
                own = store.active_on(conn, s, row["kind"], row["key"])
                if own is not None and own["id"] != row["id"]:
                    msg = f"series {s!r} has its own decision {own['id']} on that key: re-decide that one"
                    raise Refused(msg)
            if step.retire:
                store.retire(conn, [row["id"]], act)
            written += [_written(row, s, verdict, at) for s in step.targets]
        store.write(conn, written, act)
        _check_result(conn, written)
    return act


def _check_result(conn: db.Connection, written: Sequence[store.Decision]) -> None:
    """Refuse when a written junk key is decided the other way in its series (a keep ranks first: never refused).

    The refusal (Blocked) names the decision that decides each such key; re-deciding them in the same act may name
    more (another keep matching the key, or one matching a key it writes).
    """
    lookup = store.decisions_of(conn, {w["series_key"] for w in written if w["verdict"] == "junk"})
    blocking: dict[int, str] = {}
    keys = 0
    for w in written:
        if w["verdict"] != "junk":
            continue
        deciding = lookup(w["series_key"]).decide(w["kind"], store.parse_key(w["kind"], w["key"]))
        if deciding is not None and deciding["verdict"] != "junk":
            keys += 1
            blocking.setdefault(
                deciding["id"], f"in series {w['series_key']!r} decision {deciding['id']} ({deciding['verdict']})"
            )
    if blocking:
        ids = tuple(sorted(blocking))
        verb, them = ("decides", "it") if len(ids) == 1 else ("decide", "them")
        what = "that key" if keys == 1 else "those keys"
        msg = f"{'; '.join(blocking[i] for i in ids)} still {verb} {what}: re-decide {them} too"
        raise Blocked(msg, ids)


def _blanked_without_badge(conn: db.Connection, act: int, series_keys: set[str]) -> None:
    """Refuse an undo that leaves a series with an active blanked decision and no active badge (the tag names none)."""
    rows = conn.execute(
        sql.SQL(
            """SELECT d.series_key, string_agg(d.id::text, ', ' ORDER BY d.id) FROM junk_decision d
            WHERE d.series_key = ANY(%s) AND %s = ANY(d.tags) AND {} AND NOT EXISTS (
                SELECT 1 FROM junk_decision b WHERE b.series_key = d.series_key AND b.kind = 'badge'
                AND b.superseded_by IS NULL AND b.retired_by IS NULL)
            GROUP BY d.series_key ORDER BY d.series_key"""
        ).format(store.ACTIVE),
        (sorted(series_keys), store.BLANKED),
    ).fetchall()
    if rows:
        ids = "; ".join(str(r[1]) for r in rows)
        msg = f"undoing act {act} leaves decisions {ids} tagged blanked with no badge of their series: undo that first"
        raise Refused(msg)


def undo(conn: db.Connection, act: int, at: str) -> int:
    """Reverse an act in 1 new act: what it wrote is retired, what it retired is active again; return the new act."""
    with db.transaction(conn):
        row = conn.execute("SELECT * FROM junk_act WHERE id = %s", (act,)).fetchone()
        if row is None:
            msg = f"no junk act {act}"
            raise Refused(msg)
        if row["undoes"] is not None:
            msg = f"junk act {act} is an undo: re-decide again instead"
            raise Refused(msg)
        undone = conn.execute("SELECT id FROM junk_act WHERE undoes = %s", (act,)).fetchone()
        if undone is not None:
            msg = f"junk act {act} is undone already (by act {undone[0]})"
            raise Refused(msg)
        wrote, retired = store.act_rows(conn, act, "wrote"), store.act_rows(conn, act, "retired")
        for i in wrote:
            d = db.one_row(conn, "SELECT * FROM junk_decision WHERE id = %s", (i,))
            if not store.is_active(d):
                msg = f"decision {i} that act {act} wrote has changed since: undo that change first"
                raise Refused(msg)
        for i in retired:
            d = db.one_row(conn, "SELECT * FROM junk_decision WHERE id = %s", (i,))
            if d["retired_by"] != act:
                msg = f"decision {i} that act {act} retired has changed since: undo that change first"
                raise Refused(msg)
            taken = store.active_on(conn, d["series_key"], d["kind"], d["key"])
            if taken is not None and taken["id"] not in wrote:
                msg = f"decision {taken['id']} now holds the key of decision {i}: re-decide it first"
                raise Refused(msg)
        new = store.new_act(conn, f"junk undo {act}", at, undoes=act)
        store.retire(conn, wrote, new)
        store.restore(conn, retired, new)
        keys = conn.execute("SELECT DISTINCT series_key FROM junk_decision WHERE id = ANY(%s)", (wrote + retired,))
        _blanked_without_badge(conn, act, {k[0] for k in keys})
    return new
