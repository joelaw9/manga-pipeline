"""`junk redecide`, `junk no-train`, `junk undo` (SPEC "Junk decisions").

Each change is an act on the redesigned `decision`, `decision_key`, `act`, and `act_row` tables.
An act writes decisions and retires others in 1 transaction; `junk undo` reverses an act exactly: what it wrote is
retired, what it retired is active again. No lock; a person's command.
"""

from collections.abc import Callable, Sequence

from manga_pipeline import db, images
from manga_pipeline.errors import Refused
from manga_pipeline.junk import decision_store, marks, reach

NATURES = decision_store.NATURES
NO_TRAIN_COMMAND = "junk no-train"  # an act's command starts so when it set or cleared no-train tags (junk show)


def normalize_nature(raw: str) -> str:
    """Normalize `contains-junk` CLI alias to `'contains junk'`; validate against `NATURES`."""
    nature = "contains junk" if raw == "contains-junk" else raw
    if nature not in NATURES:
        msg = f"nature must be one of {(*NATURES, 'contains-junk')}, got {raw!r}"
        raise Refused(msg)
    return nature


def _rows(conn: db.Connection, ids: Sequence[int]) -> list[decision_store.DecisionRow]:
    """Return active `DecisionRow`s for `ids`; `Refused` for an unknown or inactive id."""
    rows: list[decision_store.DecisionRow] = []
    for i in ids:
        row = decision_store.get(conn, i)
        if row is None:
            msg = f"no junk decision {i}"
            raise Refused(msg)
        if not row.active:
            msg = f"junk decision {i} is not active (it is history): nothing to re-decide"
            raise Refused(msg)
        rows.append(row)
    return rows


class Blocked(Refused):
    """An act refused because written keys are still decided another way; `blockers`: the deciding decision ids."""

    def __init__(self, msg: str, blockers: tuple[int, ...]) -> None:
        """Store the message and blocker ids."""
        super().__init__(msg)
        self.blockers = blockers


def _distinct(ids: Sequence[int]) -> None:
    if len(set(ids)) != len(ids):
        msg = f"a decision is named twice: {list(ids)}"
        raise Refused(msg)


def _checked(conn: db.Connection, ids: Sequence[int], nature: str) -> list[decision_store.DecisionRow]:
    _distinct(ids)
    rows = _rows(conn, ids)
    for row in rows:
        if row.found_by == "search":
            msg = (
                f"junk decision {row.id} is a search template decision: "
                "it changes only by junk undo of the act that wrote it"
            )
            raise Refused(msg)
        if row.nature == nature:
            msg = f"junk decision {row.id} is {nature} already"
            raise Refused(msg)
    return rows


def _keys_for_nature(
    conn: db.Connection,
    row: decision_store.DecisionRow,
    nature: str,
) -> tuple[decision_store.KeySpec, ...]:
    """Return keys carried over to the rewritten decision, stripping wording keys on `contains junk` (D72)."""
    all_keys = decision_store.keys_of(conn, row.id)
    if nature == "contains junk":
        return tuple(k for k in all_keys if k.key_kind != "wording")
    return tuple(all_keys)


def _written(
    conn: db.Connection,
    row: decision_store.DecisionRow,
    nature: str,
    at: str,
) -> decision_store.DecisionWrite:
    tags = tuple(t for t in row.tags if t != decision_store.REVIEWED)
    return decision_store.DecisionWrite(
        series_key=row.series_key,
        nature=nature,
        determiner="human",
        decided_at=at,
        keys=_keys_for_nature(conn, row, nature),
        tags=tags,
        command=f"redecided decision {row.id}",
        found_by=row.found_by,
        resolves=row.resolves,
        images=row.images,
        geometry=row.geometry,
    )


def no_train(conn: db.Connection, ids: Sequence[int], at: str, *, clear: bool = False) -> int:
    """Set (or clear) the `no-train` tag on active decisions in 1 act, all or none; return the act id.

    Uses `decision_store.set_no_train` directly so converted legacy rows (`determiner='import'`) stay valid (D59).
    Refused for a repeated, unknown, or inactive id, an `ml` or `found_by='search'` decision, or one already so tagged.
    """
    _distinct(ids)
    mark = not clear
    for row in _rows(conn, ids):
        if row.determiner == decision_store.ML or row.found_by == "search":
            what = "an ml" if row.determiner == decision_store.ML else "a search template"
            msg = f"junk decision {row.id} is {what} decision: it never trains, so it takes no no-train tag"
            raise Refused(msg)
        if (decision_store.NO_TRAIN in row.tags) == mark:
            msg = f"junk decision {row.id} is {'marked' if mark else 'unmarked'} no-train already"
            raise Refused(msg)
    command = " ".join([NO_TRAIN_COMMAND, *map(str, ids), *(["--clear"] if clear else [])])
    with db.transaction(conn):
        rows = _rows(conn, ids)
        act = decision_store.new_act(conn, command, at)
        for row in rows:
            try:
                decision_store.set_no_train(conn, row.id, on=mark, act_id=act)
            except ValueError as e:
                msg = f"junk decision {row.id} cannot change no-train: {e}"
                raise Refused(msg) from e
    return act


def _own_key_hit(
    dec: decision_store.Decisions,
    found_by: str | None,
    k: decision_store.KeySpec,
) -> decision_store.DecisionMatch | None:
    if k.key_kind == "signature":
        return dec.own_sig(images.sig_from_str(k.key_value))
    if k.key_kind == "wording" and k.unit_height is not None:
        return dec.own_wording(k.key_value, k.unit_height)
    if k.key_kind == "template" and found_by == "spot":
        return dec.own_spot(marks.Template.from_key(k.key_value))
    return None


def _check_result(conn: db.Connection, written: Sequence[decision_store.DecisionWrite]) -> None:
    """Refuse (`Blocked`) when a written `junk`/`contains junk` decision's keys are still decided `content`."""
    if not any(w.nature != "content" for w in written):
        return
    for_series = decision_store.by_series(conn)
    lookups: dict[str, decision_store.Decisions] = {}
    blocking: dict[int, str] = {}
    keys_count = 0
    for w in written:
        if w.nature == "content":
            continue
        dec = lookups.get(w.series_key)
        if dec is None:
            dec = for_series(w.series_key)
            lookups[w.series_key] = dec
        for k in w.keys:
            hit = _own_key_hit(dec, w.found_by, k)
            if hit is not None and hit.row.nature == "content":
                keys_count += 1
                blocking.setdefault(
                    hit.row.id,
                    f"in series {w.series_key!r} decision {hit.row.id} ({hit.row.nature})",
                )
    if blocking:
        ids = tuple(sorted(blocking))
        verb, them = ("decides", "it") if len(ids) == 1 else ("decide", "them")
        what = "that key" if keys_count == 1 else "those keys"
        msg = f"{'; '.join(blocking[i] for i in ids)} still {verb} {what}: re-decide {them} too"
        raise Blocked(msg, ids)


def redecide(conn: db.Connection, ids: Sequence[int], nature: str, at: str) -> int:
    """Re-decide active non-search decisions to `nature` in 1 act, all or none; return the act id."""
    norm = normalize_nature(nature)
    command = " ".join(["junk redecide", *map(str, ids), norm.replace(" ", "-")])
    with db.transaction(conn):
        rows = _checked(conn, ids, norm)
        old_keys = {r.id: decision_store.keys_of(conn, r.id) for r in rows}
        act = decision_store.new_act(conn, command, at)
        written: list[decision_store.DecisionWrite] = []
        new_ids: list[int] = []
        extra_keys: dict[int, tuple[decision_store.KeySpec, ...]] = {}
        decision_store.retire(conn, [r.id for r in rows], act)
        for row in rows:
            w = _written(conn, row, norm, at)
            try:
                res = decision_store.upsert(conn, w, act_id=act)
            except ValueError as e:
                msg = f"junk decision {row.id} cannot be re-decided as {norm!r}: {e}"
                raise Refused(msg) from e
            written.append(w)
            if res.decision_id is not None:
                new_ids.append(res.decision_id)
                extra_keys[res.decision_id] = tuple(old_keys[row.id])
        _check_result(conn, written)
        reach.record_for_decision(conn, new_ids, extra_keys=extra_keys)
    return act


def retire(conn: db.Connection, ids: Sequence[int], at: str) -> int:
    """Retire active decisions without replacement in 1 act; return the act id."""
    _distinct(ids)
    with db.transaction(conn):
        rows = _rows(conn, ids)
        for row in rows:
            if row.found_by == "search":
                msg = (
                    f"junk decision {row.id} is a search template decision: "
                    "it changes only by junk undo of the act that wrote it"
                )
                raise Refused(msg)
        act = decision_store.new_act(conn, " ".join(["junk redecide", *map(str, ids), "--retire"]), at)
        retire_ids = [r.id for r in rows]
        decision_store.retire(conn, retire_ids, act)
        reach.record_for_decision(conn, retire_ids)
    return act


def _check_restored_keys(
    conn: db.Connection,
    decision_id: int,
    row: decision_store.DecisionRow,
    wrote_set: set[int],
) -> None:
    for k in decision_store.keys_of(conn, decision_id):
        if k.key_kind == "wording":
            continue
        taken = decision_store.active_on(conn, row.series_key, k.key_kind, k.key_value)
        if taken is not None and taken.id not in wrote_set:
            msg = f"decision {taken.id} now holds the key of decision {decision_id}: re-decide it first"
            raise Refused(msg)


def _validate_undo_rows(
    conn: db.Connection,
    act: int,
    wrote: Sequence[int],
    retired: Sequence[int],
    superseded: Sequence[int],
) -> None:
    wrote_set = set(wrote)
    for i in wrote:
        d = decision_store.get(conn, i)
        if d is None or not d.active:
            msg = f"decision {i} that act {act} wrote has changed since: undo that change first"
            raise Refused(msg)
    for i in retired:
        d = decision_store.get(conn, i)
        if d is None or d.retired_by != act:
            msg = f"decision {i} that act {act} retired has changed since: undo that change first"
            raise Refused(msg)
        _check_restored_keys(conn, i, d, wrote_set)
    for i in superseded:
        d = decision_store.get(conn, i)
        if d is None or d.retired_by is not None or d.superseded_by not in wrote_set:
            msg = f"decision {i} that act {act} superseded has changed since: undo that change first"
            raise Refused(msg)
        _check_restored_keys(conn, i, d, wrote_set)


def _agreement_applies_now(
    conn: db.Connection,
    row: decision_store.DecisionRow,
    dec: decision_store.Decisions,
) -> bool:
    """Return True if retiring `row` exposes an active cross-series agreement on any of its keys."""
    for k in decision_store.keys_of(conn, row.id):
        if k.key_kind == "signature":
            try:
                sig = images.sig_from_str(k.key_value)
            except ValueError:
                continue
            for uk in ("block", "leaf", "page_end"):
                hit = dec.decide_unit(uk, sig=sig)
                if hit is not None and hit.matched_by == "agreement":
                    return True
        elif k.key_kind == "wording" and k.unit_height is not None:
            hit = dec.decide_unit("block", wording=k.key_value, unit_height=k.unit_height)
            if hit is not None and hit.matched_by == "agreement":
                return True
    return False


def _undo_reach_targets(
    conn: db.Connection,
    wrote: Sequence[int],
    retired: Sequence[int],
    superseded_by_ids: set[int],
    restored: Sequence[int],
) -> list[int]:
    targets = list(restored)
    if not retired:
        for_series: Callable[[str], decision_store.Decisions] | None = None
        for wid in wrote:
            if wid in superseded_by_ids:
                continue
            wrow = decision_store.get(conn, wid)
            if wrow is None:
                continue
            if wrow.nature != "content":
                targets.append(wid)
                continue
            if for_series is None:
                for_series = decision_store.by_series(conn)
            if _agreement_applies_now(conn, wrow, for_series(wrow.series_key)):
                targets.append(wid)
    return targets


def undo(conn: db.Connection, act: int, at: str) -> int:
    """Reverse `act` in 1 new act: retire what it wrote, restore what it retired or superseded."""
    with db.transaction(conn):
        row = conn.execute("SELECT id, undoes, command FROM act WHERE id = %s", (act,)).fetchone()
        if row is None:
            msg = f"no junk act {act}"
            raise Refused(msg)
        if row[1] is not None:
            msg = f"junk act {act} is an undo: re-decide again instead"
            raise Refused(msg)
        undone = conn.execute("SELECT id FROM act WHERE undoes = %s", (act,)).fetchone()
        if undone is not None:
            msg = f"junk act {act} is undone already (by act {undone[0]})"
            raise Refused(msg)
        wrote = decision_store.act_rows(conn, act, "wrote")
        retired = decision_store.act_rows(conn, act, "retired")
        sup_rows = (
            conn.execute(
                "SELECT id, superseded_by FROM decision WHERE superseded_by = ANY(%s) ORDER BY id",
                (wrote,),
            ).fetchall()
            if wrote
            else []
        )
        superseded = [int(r[0]) for r in sup_rows]
        superseded_by_ids = {int(r[1]) for r in sup_rows if r[1] is not None}
        _validate_undo_rows(conn, act, wrote, retired, superseded)
        restored = sorted({*retired, *superseded})
        new_id = decision_store.new_act(conn, f"junk undo {act}", at, undoes=act)
        decision_store.retire(conn, wrote, new_id)
        decision_store.restore(conn, restored, new_id)
        if not str(row[2]).startswith(NO_TRAIN_COMMAND):
            act_reach_ids = wrote or retired
            still_pending = reach.delete_for_decisions(conn, act_reach_ids)
            targets = _undo_reach_targets(conn, wrote, retired, superseded_by_ids, restored)
            if targets:
                reach.record_for_decision(conn, targets, exclude_files=still_pending)
    return new_id
