"""What a junk decision decides now, from the `sighting` table (SPEC "Junk decisions").

A sighting (`sighting`) records `(series_key, identity, key_kind, key_value)`. A decision decides a sighting when its
series' lookup (`decision_store.Decisions`) returns that decision (or a stand-in agreement carrying its id in
`agreeing`) for that key. `found_by='search'` template decisions have no sightings (`[]`).
"""

from collections.abc import Sequence
from typing import NamedTuple

from manga_pipeline import db, images
from manga_pipeline.junk import decision_store, keys, marks


class Unit(NamedTuple):
    """A sighted unit a decision decides: its series key, chapter identity, and key kind."""

    series_key: str
    identity: str
    key_kind: str


def _sig_matches(a_str: str, b_str: str) -> bool:
    try:
        a, b = images.sig_from_str(a_str), images.sig_from_str(b_str)
    except ValueError:
        return False
    return not images.unsignable(a) and not images.unsignable(b) and bool(images.matches(a, b))


def _tpl_matches(a_str: str, b_str: str) -> bool:
    if "|" in b_str:
        return False
    try:
        ta, tb = marks.Template.from_key(a_str), marks.Template.from_key(b_str)
    except (ValueError, OSError):
        return False
    return bool(marks.same_variant(ta, tb))


def _matches_sighting(
    dk: decision_store.KeySpec,
    s_kind: str,
    s_value: str,
) -> bool:
    if dk.key_kind != s_kind:
        return False
    if s_kind == "signature":
        return _sig_matches(dk.key_value, s_value)
    if s_kind == "wording":
        return bool(keys.wording_matches(dk.key_value, s_value))
    if s_kind == "template":
        return _tpl_matches(dk.key_value, s_value)
    return False


def _match_lookup(
    decisions: decision_store.Decisions,
    s_kind: str,
    s_value: str,
    dk: decision_store.KeySpec,
) -> decision_store.DecisionMatch | None:
    if s_kind == "signature":
        try:
            sig = images.sig_from_str(s_value)
        except ValueError:
            return None
        return decisions.decide_unit("block", sig=sig) or decisions.decide_unit("leaf", sig=sig)
    if s_kind == "wording":
        unit_height = dk.unit_height or 1
        return decisions.decide_unit("block", wording=s_value, unit_height=unit_height) or decisions.decide_unit(
            "leaf", wording=s_value, unit_height=unit_height
        )
    if s_kind == "template":
        try:
            tpl = marks.Template.from_key(s_value)
        except (ValueError, OSError):
            return None
        return decisions.decide_unit("spot", spot=tpl)
    return None


def decided_by(
    conn: db.Connection,
    row: decision_store.DecisionRow,
    series: Sequence[str] = (),
    *,
    idx: decision_store.Index | None = None,
) -> list[Unit]:
    """Return the sighted units `row` decides now, sorted (empty for `found_by='search'`)."""
    if row.found_by == "search":
        return []
    d_keys = decision_store.keys_of(conn, row.id)
    if not d_keys:
        return []
    key_kinds = sorted({k.key_kind for k in d_keys})
    if series:
        rows = conn.execute(
            "SELECT DISTINCT series_key, identity, key_kind, key_value FROM sighting "
            "WHERE key_kind = ANY(%s) AND series_key = ANY(%s)",
            (key_kinds, list(series)),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT DISTINCT series_key, identity, key_kind, key_value FROM sighting WHERE key_kind = ANY(%s)",
            (key_kinds,),
        ).fetchall()
    if not rows:
        return []
    lookups: dict[str, decision_store.Decisions] = {}
    if idx is None:
        idx = decision_store.index(conn)
    units: set[Unit] = set()
    for sk, ident, s_kind, s_value in rows:
        sk_s, ident_s, kind_s, val_s = str(sk), str(ident), str(s_kind), str(s_value)
        matched_dk = next((dk for dk in d_keys if _matches_sighting(dk, kind_s, val_s)), None)
        if matched_dk is None:
            continue
        dec = lookups.get(sk_s)
        if dec is None:
            dec = decision_store.Decisions.of_index(idx, sk_s)
            lookups[sk_s] = dec
        hit = _match_lookup(dec, kind_s, val_s, matched_dk)
        if hit is not None and (hit.row.id == row.id or row.id in hit.row.agreeing):
            units.add(Unit(sk_s, ident_s, kind_s))
    return sorted(units)
