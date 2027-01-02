"""`junk redecide`, `junk no-train`, `junk undo` (SPEC "Junk decisions").

Each change is an act on the `decision`, `decision_key`, `act`, and `act_row` tables.
An act writes decisions and retires others in 1 transaction; `junk undo` reverses an act exactly: what it wrote is
retired, what it retired is active again. No lock; a person's command.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

from manga_pipeline import config, db, images, restore, rework, rewrite
from manga_pipeline.errors import Refused
from manga_pipeline.junk import decision_store, marks, reach, resolver_store

NATURES = decision_store.NATURES
NO_TRAIN_COMMAND = "junk no-train"  # an act's command starts so when it set or cleared no-train tags (junk show)
_SEARCH_APPLIED_RESOLUTIONS = ("removed", "blanked", "infilled")


class UndoResult(NamedTuple):
    """Result of `redecide.undo`: the new undo act id and any un-restorable no-original files excluded from `reach`."""

    act_id: int
    unrestorable: tuple[int, ...] = ()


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
    """Return keys carried over to the rewritten decision, stripping wording keys on `contains junk`."""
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
        learned_on=row.learned_on,
    )


def no_train(conn: db.Connection, ids: Sequence[int], at: str, *, clear: bool = False) -> int:
    """Set (or clear) the `no-train` tag on active decisions in 1 act, all or none; return the act id.

    Uses `decision_store.set_no_train` directly so imported rows (`determiner='import'`) stay valid.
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
    dec: decision_store.OwnDecisions,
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
    series_keys = {w.series_key for w in written if w.nature != "content"}
    if not series_keys:
        return
    by_series = decision_store.own_decisions(conn, series_keys)
    blocking: dict[int, str] = {}
    keys_count = 0
    for w in written:
        if w.nature == "content":
            continue
        dec = by_series[w.series_key]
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


def _validate_undo_act(
    conn: db.Connection,
    act: int,
) -> tuple[db.Row, list[int], list[int], set[int], list[int]]:
    """Validate `act` can be undone and return `(act_row, wrote, retired, superseded_by_ids, restored)`."""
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
    return row, wrote, retired, superseded_by_ids, restored


def _already_restored_ids(
    cfg: config.Config,
    conn: db.Connection,
    search_rows: Sequence[decision_store.DecisionRow],
    applied_ids: set[int],
) -> list[int]:
    """Return confirmed no-original files matching `search_rows` via sighting whose dossier no longer uses it."""
    search_md5s = [
        decision_store.search_template_id(k.key_value)
        for d in search_rows
        for k in decision_store.keys_of(conn, d.id)
        if k.key_kind == "template"
    ]
    if not search_md5s:
        return []
    series_keys = sorted({d.series_key for d in search_rows})
    sighted = conn.execute(
        """SELECT DISTINCT p.id, p.origin, p.original, p.source_name, p.joined_parts
        FROM published_file p
        JOIN series s ON s.id = p.series_id
        JOIN sighting sg ON sg.series_key = s.rules_key AND sg.identity = p.identity
        WHERE p.state = 'confirmed'
          AND s.rules_key = ANY(%s)
          AND sg.key_kind = 'template'
          AND sg.key_value = ANY(%s)
        ORDER BY p.id""",
        (series_keys, search_md5s),
    ).fetchall()
    return [
        int(p["id"]) for p in sighted if int(p["id"]) not in applied_ids and not rework.has_on_disk_original(cfg, p)
    ]


def _check_search_undo_originals(
    cfg: config.Config,
    conn: db.Connection,
    act: int,
    wrote: Sequence[int],
    restored: Sequence[int],
) -> tuple[list[int], list[int], tuple[int, ...]]:
    """Pre-transaction share/DB check for search decisions written by `act` lacking usable on-disk originals.

    Skipped when `restored` is non-empty (e.g. undoing `set_infill` restores the template active).
    Returns `(queued_restore_ids, already_restored_ids, unrestorable_ids)` to exclude from `reach`.
    """
    if restored:
        return [], [], ()
    search_rows = [d for wid in wrote if (d := decision_store.get(conn, wid)) is not None and d.found_by == "search"]
    if not search_rows:
        return [], [], ()
    search_ids = [d.id for d in search_rows]
    rows = conn.execute(
        """SELECT DISTINCT p.id, p.origin, p.original, p.source_name, p.joined_parts, p.pending_path, p.pending_copy
        FROM published_file p
        JOIN judged_unit ju ON ju.dossier_id = p.junk_dossier
        WHERE p.state = 'confirmed'
          AND ju.decision_id = ANY(%s)
          AND ju.resolution = ANY(%s)
        ORDER BY p.id""",
        (search_ids, list(_SEARCH_APPLIED_RESOLUTIONS)),
    ).fetchall()
    queued_restore: list[int] = []
    must_restore: list[int] = []
    busy_files: list[int] = []
    unrestorable: list[int] = []
    for p in rows:
        if rework.has_on_disk_original(cfg, p):
            continue
        fid = int(p["id"])
        if p["pending_path"] is not None:
            (queued_restore if rewrite.is_restore(p) else busy_files).append(fid)
            continue
        status = restore.offline_restore_status(cfg, conn, fid)
        if status == "restorable":
            must_restore.append(fid)
        elif status == "busy":
            busy_files.append(fid)
        else:
            unrestorable.append(fid)
    if busy_files:
        ids_str = " ".join(str(i) for i in busy_files)
        msg = (
            f"act {act}: {len(busy_files)} no-original file(s) are busy (pending rewrite or awaiting Kavita):"
            f" wait and retry (file(s): {ids_str})"
        )
        raise Refused(msg)
    if must_restore:
        ids_str = " ".join(str(i) for i in must_restore)
        msg = (
            f"act {act}: {len(must_restore)} file(s) have no usable original on disk and can be restored;"
            f" run `rewrite restore {ids_str}` first"
        )
        raise Refused(msg)
    already_restored = _already_restored_ids(cfg, conn, search_rows, {int(p["id"]) for p in rows})
    return queued_restore, already_restored, tuple(unrestorable)


def undo(cfg: config.Config, conn: db.Connection, act: int, at: str) -> UndoResult:
    """Reverse `act` in 1 new act: retire what it wrote, restore what it retired or superseded."""
    _row0, wrote0, _ret0, _sup_by0, restored0 = _validate_undo_act(conn, act)
    queued_restore, already_restored, unrestorable = _check_search_undo_originals(cfg, conn, act, wrote0, restored0)
    with db.transaction(conn):
        row, wrote, retired, superseded_by_ids, restored = _validate_undo_act(conn, act)
        if queued_restore:
            still_restoring = {
                int(r[0])
                for r in conn.execute(
                    """SELECT id FROM published_file
                    WHERE id = ANY(%s)
                      AND pending_path IS NOT NULL
                      AND pending_copy IS NOT NULL
                      AND pending_copy->>'restore' = 'true'""",
                    (queued_restore,),
                ).fetchall()
            }
            if len(still_restoring) != len(queued_restore):
                msg = f"act {act}: a queued restore changed while preparing undo; run `junk undo {act}` again"
                raise Refused(msg)
        search_series = sorted(
            {
                d.series_key
                for wid in wrote
                if (d := decision_store.get(conn, wid)) is not None and d.found_by == "search"
            }
        )
        new_id = decision_store.new_act(conn, f"junk undo {act}", at, undoes=act)
        decision_store.retire(conn, wrote, new_id)
        decision_store.restore(conn, restored, new_id)
        if not str(row[2]).startswith(NO_TRAIN_COMMAND):
            act_reach_ids = wrote or retired
            still_pending = reach.delete_for_decisions(conn, act_reach_ids)
            targets = _undo_reach_targets(conn, wrote, retired, superseded_by_ids, restored)
            if targets:
                exclude = still_pending | set(queued_restore) | set(already_restored) | set(unrestorable)
                reach.record_for_decision(conn, targets, exclude_files=exclude)
            if not restored and search_series:
                for skey in search_series:
                    resolver_store.clear_resolved_for_series(conn, skey)
    return UndoResult(new_id, unrestorable)
