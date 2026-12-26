"""The review tool's refresh over the redesigned tables (`decision`, `decision_key`, `act_row`, `sighting`, `question`).

Maps every sighted unit `(series_key, key_kind, md5(key_value))` to the active decision(s) deciding it via
`decision_store.Decisions.of_index`. A full pass decides every unit; a tick re-decides only units affected by new
sightings, changed decisions, or changed open `unsure` questions.
"""

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from manga_pipeline import db, images
from manga_pipeline.junk import decision_store, keys, marks

if TYPE_CHECKING:
    from numpy.typing import NDArray

type Unit = tuple[str, str, str]  # (series_key, key_kind, md5(key_value))
type Unsure = tuple[int, str, str, str]  # (id, series_key, key_kind, key_value)
type Chapter = tuple[str, str]  # (series_key, identity)

SIGHTINGS = "SELECT series_key, key_kind, md5(key_value) AS digest, identity FROM sighting"
KEYS_ALL = (
    "SELECT DISTINCT ON (series_key, key_kind, md5(key_value))"
    " series_key, key_kind, md5(key_value) AS digest, key_value FROM sighting"
)
KEYS_OF = (
    "SELECT DISTINCT ON (s.series_key, s.key_kind, md5(s.key_value))"
    " s.series_key, s.key_kind, md5(s.key_value) AS digest, s.key_value"
    " FROM sighting s JOIN unnest(%s::text[], %s::text[], %s::text[]) AS u (series_key, key_kind, digest)"
    " ON s.series_key = u.series_key AND s.key_kind = u.key_kind AND md5(s.key_value) = u.digest"
)
UNSURE = "SELECT id, series_key, key_kind, key_value FROM question WHERE unsure AND closed_at IS NULL"
ACTIVE_ROWS = """SELECT d.id, d.series_key, d.nature, d.determiner, d.subject, d.origin, d.tags, d.command,
        d.found_by, d.resolves, d.images, d.decided_at, d.retired_by, d.superseded_by,
        d.active, d.geometry
    FROM decision d WHERE d.active ORDER BY d.id"""
ACTIVE_KEYS = """SELECT decision_id, series_key, key_kind, key_value, unit_height
    FROM decision_key WHERE active ORDER BY decision_id, key_kind, key_value"""
CHANGED_IDS = (
    "SELECT id FROM decision WHERE id > %(decision)s OR superseded_by > %(decision)s"
    " OR id IN (SELECT decision FROM act_row WHERE act > %(act)s)"
)
MAX_IDS = """SELECT (SELECT max(id) FROM decision), (SELECT max(id) FROM act),
    (SELECT count(*) FROM judged_unit)"""
RESOLUTIONS = """SELECT ju.decision_id, ju.resolution, count(*)
    FROM published_file pf
    JOIN judged_unit ju ON ju.dossier_id = pf.junk_dossier
    WHERE pf.state = 'confirmed' AND ju.decision_id IS NOT NULL AND ju.resolution IS NOT NULL
    GROUP BY ju.decision_id, ju.resolution
    ORDER BY ju.decision_id, ju.resolution"""


class Answer(NamedTuple):
    """A decided unit's answer: the deciding decision id, or agreeing decision ids (`agreed=True`)."""

    ids: tuple[int, ...]
    agreed: bool


class Read(NamedTuple):
    """What 1 refresh reads in 1 snapshot."""

    database_id: str
    max_decision: int
    max_act: int
    judged_units: int
    active: list[decision_store.DecisionRow]
    keys_by_decision: dict[int, tuple[decision_store.KeySpec, ...]]
    unsure: list[Unsure]
    sightings: dict[Unit, frozenset[str]]
    keys: dict[Unit, str]
    changed_ids: frozenset[int]
    decision_index: decision_store.Index
    resolutions: dict[int, dict[str, int]]


@dataclass
class State:
    """The unit -> deciding decision map and the baseline for incremental ticks."""

    database_id: str
    max_decision: int
    max_act: int
    judged_units: int
    active_ids: frozenset[int]
    unsure: frozenset[Unsure]
    keys: dict[Unit, str]
    answers: dict[Unit, Answer | None]
    identities: dict[Unit, frozenset[str]]


def _row_from_db(r: db.Row) -> decision_store.DecisionRow:
    return decision_store.DecisionRow(
        id=int(r[0]),
        series_key=str(r[1]),
        nature=str(r[2]),
        determiner=str(r[3]),
        subject=None if r[4] is None else str(r[4]),
        origin=None if r[5] is None else str(r[5]),
        tags=tuple(r[6]),
        command=None if r[7] is None else str(r[7]),
        found_by=None if r[8] is None else str(r[8]),
        resolves=None if r[9] is None else int(r[9]),
        images=None if r[10] is None else str(r[10]),
        decided_at=str(r[11]),
        retired_by=None if r[12] is None else int(r[12]),
        superseded_by=None if r[13] is None else int(r[13]),
        active=bool(r[14]),
        geometry=None if r[15] is None else str(r[15]),
    )


def read(conn: db.Connection, state: State | None) -> Read:
    """Read 1 refresh's inputs in `conn`'s snapshot."""
    db_id = db.database_id(conn)
    m_row = db.one_row(conn, MAX_IDS)
    max_decision = 0 if m_row[0] is None else int(m_row[0])
    max_act = 0 if m_row[1] is None else int(m_row[1])
    judged_units = int(m_row[2])
    sightings: dict[Unit, set[str]] = defaultdict(set)
    for sk, kind, digest, identity in conn.execute(SIGHTINGS):
        sightings[str(sk), str(kind), str(digest)].add(str(identity))
    if state is None:
        raw_keys = {(str(sk), str(k), str(d)): str(v) for sk, k, d, v in conn.execute(KEYS_ALL)}
        changed: frozenset[int] = frozenset()
    else:
        new = [u for u in sightings if u not in state.keys]
        if new:
            cols = ([u[0] for u in new], [u[1] for u in new], [u[2] for u in new])
            raw_keys = {(str(sk), str(k), str(d)): str(v) for sk, k, d, v in conn.execute(KEYS_OF, cols)}
        else:
            raw_keys = {}
        changed = frozenset(
            int(r[0]) for r in conn.execute(CHANGED_IDS, {"decision": state.max_decision, "act": state.max_act})
        )
    active = [_row_from_db(r) for r in conn.execute(ACTIVE_ROWS)]
    keys_map: dict[int, list[decision_store.KeySpec]] = defaultdict(list)
    for did, _sk, kind, val, height in conn.execute(ACTIVE_KEYS):
        keys_map[int(did)].append(decision_store.KeySpec(str(kind), str(val), None if height is None else int(height)))
    unsure = [(int(i), str(sk), str(k), str(v)) for i, sk, k, v in conn.execute(UNSURE)]
    idx = decision_store.index(conn)
    resolutions: dict[int, dict[str, int]] = defaultdict(dict)
    for did, res, count in conn.execute(RESOLUTIONS):
        resolutions[int(did)][str(res)] = int(count)
    return Read(
        database_id=db_id,
        max_decision=max_decision,
        max_act=max_act,
        judged_units=judged_units,
        active=active,
        keys_by_decision={did: tuple(ks) for did, ks in keys_map.items()},
        unsure=unsure,
        sightings={u: frozenset(ids) for u, ids in sightings.items()},
        keys=raw_keys,
        changed_ids=changed,
        decision_index=idx,
        resolutions=dict(resolutions),
    )


def answer(match: decision_store.DecisionMatch | None) -> Answer | None:
    """Return a match's answer (None for None)."""
    if match is None:
        return None
    if match.row.agreeing:
        return Answer(match.row.agreeing, agreed=True)
    return Answer((match.row.id,), agreed=False)


def _decide_sig(decisions: decision_store.Decisions, key_value: str) -> Answer | None:
    try:
        sig = images.sig_from_str(key_value)
    except ValueError:
        return None
    return answer(decisions.decide_unit("block", sig=sig) or decisions.decide_unit("leaf", sig=sig))


def _decide_tpl(decisions: decision_store.Decisions, key_value: str) -> Answer | None:
    if "|" in key_value:
        return None
    try:
        tpl = marks.Template.from_key(key_value)
    except (ValueError, OSError):
        return None
    return answer(decisions.decide_unit("spot", spot=tpl))


def _decide_one(decisions: decision_store.Decisions, kind: str, key_value: str) -> Answer | None:
    if kind == "signature":
        return _decide_sig(decisions, key_value)
    if kind == "wording":
        return answer(decisions.decide_wording_any_height(key_value))
    if kind == "template":
        return _decide_tpl(decisions, key_value)
    return None


def _decide(read_: Read, units: Iterable[Unit], key_texts: dict[Unit, str]) -> dict[Unit, Answer | None]:
    lookups: dict[str, decision_store.Decisions] = {}
    out: dict[Unit, Answer | None] = {}
    for unit in units:
        sk, kind, _ = unit
        dec = lookups.get(sk)
        if dec is None:
            dec = decision_store.Decisions.of_index(read_.decision_index, sk)
            lookups[sk] = dec
        out[unit] = _decide_one(dec, kind, key_texts[unit])
    return out


def full(read_: Read) -> State:
    """Return the map of a full pass: every sighted unit decided."""
    key_texts = {u: read_.keys[u] for u in read_.sightings if u in read_.keys}
    return State(
        database_id=read_.database_id,
        max_decision=read_.max_decision,
        max_act=read_.max_act,
        judged_units=read_.judged_units,
        active_ids=frozenset(r.id for r in read_.active),
        unsure=frozenset(read_.unsure),
        keys=key_texts,
        answers=_decide(read_, key_texts, key_texts),
        identities=dict(read_.sightings),
    )


def stale(state: State, read_: Read) -> str | None:
    """Return why a tick cannot carry `state` forward to `read_`, or None."""
    if read_.database_id != state.database_id:
        return f"database id changed ({state.database_id} -> {read_.database_id})"
    if read_.max_decision < state.max_decision or read_.max_act < state.max_act:
        return (
            f"max ids went down (decision {state.max_decision} -> {read_.max_decision}, "
            f"act {state.max_act} -> {read_.max_act})"
        )
    now = frozenset(r.id for r in read_.active)
    if read_.max_decision == state.max_decision and read_.max_act == state.max_act and now != state.active_ids:
        return (
            f"active set differs without new decision/act ids: {len(now - state.active_ids)} unexpected,"
            f" {len(state.active_ids - now)} missing (a junk restore, or a change outside an act)"
        )
    return None


def tick(state: State, read_: Read) -> set[Unit]:
    """Carry `state` forward to `read_` and return the units re-decided."""
    dropped = [u for u in state.keys if u not in read_.sightings]
    for u in dropped:
        del state.keys[u], state.answers[u]
    new_keys = {u: read_.keys[u] for u in read_.sightings if u not in state.keys and u in read_.keys}
    state.keys.update(new_keys)
    unsure = frozenset(read_.unsure)
    changed_unsure_series = {sk for _, sk, _, _ in (unsure ^ state.unsure)}
    if read_.changed_ids:
        redo = set(state.keys)
    else:
        redo = set(new_keys) | {u for u in state.keys if u[0] in changed_unsure_series}
    state.answers.update(_decide(read_, redo, state.keys))
    state.database_id = read_.database_id
    state.max_decision = read_.max_decision
    state.max_act = read_.max_act
    state.judged_units = read_.judged_units
    state.active_ids = frozenset(r.id for r in read_.active)
    state.unsure = unsure
    state.identities = dict(read_.sightings)
    return redo


class Impact(NamedTuple):
    """1 active decision's impact: chapters it decides directly and through agreement."""

    direct: frozenset[Chapter]
    agreed: frozenset[Chapter]

    def chapters(self) -> frozenset[Chapter]:
        """Return every chapter the decision acts in."""
        return self.direct | self.agreed


def impact(state: State, active: Iterable[decision_store.DecisionRow]) -> dict[int, Impact]:
    """Return each active decision's impact from the map."""
    direct: dict[int, set[Chapter]] = defaultdict(set)
    agreed: dict[int, set[Chapter]] = defaultdict(set)
    for unit, found in state.answers.items():
        if found is None:
            continue
        chapters = [(unit[0], i) for i in state.identities.get(unit, ())]
        for i in found.ids:
            (agreed if found.agreed else direct)[i].update(chapters)
    out: dict[int, Impact] = {}
    for row in active:
        if row.id in direct or row.id in agreed:
            out[row.id] = Impact(frozenset(direct.get(row.id, ())), frozenset(agreed.get(row.id, ())))
    return out


SAMPLES = 5
TOP_SERIES = 15


class Stats(NamedTuple):
    """Per-decision impact statistics from the map."""

    direct: int
    agreed: int
    chapters: int
    series: int
    top: tuple[tuple[str, int], ...]
    samples: tuple[Chapter, ...]
    cluster: int
    cluster_chapters: int
    cluster_series: int
    resolutions: tuple[tuple[str, int], ...] = ()


def unit_of(row: decision_store.DecisionRow, primary_key: decision_store.KeySpec | None = None) -> Unit:
    """Return a decision's canonical `Unit` tuple `(series_key, key_kind, md5(key_value))`."""
    if primary_key is None:
        return row.series_key, "decision", md5(str(row.id))
    return row.series_key, primary_key.key_kind, md5(primary_key.key_value)


def _clusters(state: State) -> dict[int, int]:
    parent: dict[int, int] = {}

    def root(i: int) -> int:
        while parent.setdefault(i, i) != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for found in state.answers.values():
        if found is not None and found.agreed and found.ids:
            first = root(found.ids[0])
            for i in found.ids[1:]:
                other = root(i)
                if other != first:
                    parent[max(first, other)] = min(first, other)
                    first = min(first, other)
    return {i: root(i) for i in parent}


def stats(
    state: State,
    active: Iterable[decision_store.DecisionRow],
    keys_by_decision: dict[int, tuple[decision_store.KeySpec, ...]] | None = None,
    resolutions_by_decision: Mapping[int, Mapping[str, int]] | None = None,
) -> dict[int, Stats]:
    """Return `{decision_id: Stats}` for each active decision acting in at least 1 chapter."""
    rows = list(active)
    impacts = impact(state, rows)
    clusters = _clusters(state)
    by_cluster: dict[int, set[Chapter]] = defaultdict(set)
    for did, found in impacts.items():
        by_cluster[clusters.get(did, did)].update(found.chapters())
    out: dict[int, Stats] = {}
    _ = keys_by_decision
    for row in rows:
        found = impacts.get(row.id)
        if found is None:
            continue
        chapters = found.chapters()
        cluster = clusters.get(row.id, row.id)
        per_series = Counter(sk for sk, _ in chapters)
        res = resolutions_by_decision.get(row.id) if resolutions_by_decision else None
        out[row.id] = Stats(
            direct=len(found.direct),
            agreed=len(found.agreed),
            chapters=len(chapters),
            series=len(per_series),
            top=tuple(per_series.most_common(TOP_SERIES)),
            samples=tuple(sorted(found.direct | found.agreed)[:SAMPLES]),
            cluster=cluster,
            cluster_chapters=len(by_cluster[cluster]),
            cluster_series=len({sk for sk, _ in by_cluster[cluster]}),
            resolutions=tuple(sorted(res.items())) if res else (),
        )
    return out


def _parse_sig(raw: str) -> images.Signature | None:
    try:
        sig = images.sig_from_str(raw)
    except ValueError:
        return None
    return None if images.unsignable(sig) else sig


class TwinInputs(NamedTuple):
    """Database rows fetched inside a snapshot for CPU-side twin matching."""

    kept_rows: list[tuple[int, str, str, str]]
    need_keys: dict[int, list[decision_store.KeySpec]]


class _TwinSigTable:
    """Aspect-sorted signature buckets preserving `ORDER BY d.id DESC` first-match tie-breaking."""

    def __init__(self, entries: Sequence[tuple[images.Signature, str]]) -> None:
        self._imgs: list[str] = [img for _, img in entries]
        grouped: dict[int, tuple[list[int], list[tuple[int, ...]], list[float]]] = {}
        for pos, (sig, _img) in enumerate(entries):
            tiles, aspect = sig
            at, all_tiles, aspects = grouped.setdefault(len(tiles), ([], [], []))
            at.append(pos)
            all_tiles.append(tiles)
            aspects.append(aspect)
        self._by_tiles: dict[int, tuple[NDArray[np.intp], NDArray[np.uint64], NDArray[np.float64]]] = {}
        for n, (at, all_tiles, aspects) in grouped.items():
            by_aspect = np.array(aspects, dtype=np.float64)
            order = np.argsort(by_aspect, kind="stable")
            tile_rows = np.array(all_tiles, dtype=np.uint64).reshape(len(at), n)
            self._by_tiles[n] = (np.array(at, dtype=np.intp)[order], tile_rows[order], by_aspect[order])

    def newest(self, sig: images.Signature) -> str | None:
        bucket = self._by_tiles.get(len(sig[0]))
        if bucket is None:
            return None
        at, tiles, aspects = bucket
        t, a = images.ASPECT_TOLERANCE, sig[1]
        lo = int(np.searchsorted(aspects, a * (1 - t) / (1 + 1e-9), side="left"))
        hi = int(np.searchsorted(aspects, a / (1 - t) * (1 + 1e-9), side="right"))
        mask = images.matches_many(tiles[lo:hi], aspects[lo:hi], sig)
        if not bool(mask.any()):
            return None
        return self._imgs[int(at[lo:hi][mask].min())]


class _TwinIndex(NamedTuple):
    exact: dict[tuple[str, str], str]
    sigs: _TwinSigTable
    wording_idx: keys.WordingIndex
    word_imgs: dict[int, str]


def _is_indexable_wording(text: str) -> bool:
    return len(text) >= keys.WORDING_MIN_CHARS and text == keys.normalize_wording(text)


def _build_twin_index(kept_rows: Sequence[tuple[int, str, str, str]]) -> _TwinIndex:
    exact: dict[tuple[str, str], str] = {}
    sigs: list[tuple[images.Signature, str]] = []
    word_entries: list[keys.WordingEntry] = []
    word_imgs: dict[int, str] = {}
    for did, img_s, kind, val in kept_rows:
        exact.setdefault((kind, val), img_s)
        if kind == "signature" and (sig := _parse_sig(val)) is not None:
            sigs.append((sig, img_s))
        elif kind == "wording" and _is_indexable_wording(val):
            word_entries.append(keys.WordingEntry(did, val, 1))
            word_imgs[did] = img_s
    return _TwinIndex(exact, _TwinSigTable(sigs), keys.WordingIndex(word_entries), word_imgs)


def _match_twin(d_keys: Sequence[decision_store.KeySpec], idx: _TwinIndex) -> str | None:
    for dk in d_keys:
        if (img_s := idx.exact.get((dk.key_kind, dk.key_value))) is not None:
            return img_s
    for dk in d_keys:
        if dk.key_kind == "signature" and (sig := _parse_sig(dk.key_value)) is not None:
            hit = idx.sigs.newest(sig)
        elif dk.key_kind == "wording" and _is_indexable_wording(dk.key_value):
            hits = idx.wording_idx.lookup(dk.key_value, 1)
            hit = idx.word_imgs[max(m.decision_id for m in hits)] if hits else None
        else:
            hit = None
        if hit is not None:
            return hit
    return None


def read_twin_inputs(
    conn: db.Connection,
    active: Sequence[decision_store.DecisionRow],
) -> TwinInputs:
    """Fetch kept-image and imageless decision keys inside `conn`'s snapshot for `match_twins`."""
    need = [r for r in active if not r.images and r.found_by != "search"]
    if not need:
        return TwinInputs([], {})
    kept_rows = [
        (int(r[0]), str(r[1]), str(r[2]), str(r[3]))
        for r in conn.execute(
            """SELECT d.id, d.images, dk.key_kind, dk.key_value
            FROM decision d JOIN decision_key dk ON dk.decision_id = d.id
            WHERE d.images IS NOT NULL AND d.found_by IS DISTINCT FROM 'search'
            ORDER BY d.id DESC"""
        ).fetchall()
    ]
    if not kept_rows:
        return TwinInputs([], {})
    raw_keys: dict[int, list[decision_store.KeySpec]] = defaultdict(list)
    for did, kkind, kval, height in conn.execute(
        """SELECT decision_id, key_kind, key_value, unit_height
        FROM decision_key
        WHERE decision_id = ANY(%s)
        ORDER BY decision_id, key_kind, key_value""",
        ([r.id for r in need],),
    ):
        raw_keys[int(did)].append(
            decision_store.KeySpec(str(kkind), str(kval), None if height is None else int(height))
        )
    need_keys = {r.id: ks for r in need if (ks := raw_keys.get(r.id))}
    return TwinInputs(kept_rows, need_keys)


def match_twins(inputs: TwinInputs) -> dict[int, str]:
    """Match imageless active decisions in `inputs` to the newest matching kept-image folder."""
    if not inputs.kept_rows or not inputs.need_keys:
        return {}
    idx = _build_twin_index(inputs.kept_rows)
    out: dict[int, str] = {}
    for did, d_keys in inputs.need_keys.items():
        if (hit := _match_twin(d_keys, idx)) is not None:
            out[did] = hit
    return out


def twins(
    conn: db.Connection,
    active: Sequence[decision_store.DecisionRow],
) -> dict[int, str]:
    """Return `{decision_id: twin_images}` for active decisions lacking their own images."""
    return match_twins(read_twin_inputs(conn, active))


def md5(text: str) -> str:
    """Return the md5 hex of `text`."""
    return hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()


def unit_key(series_key: str, key_kind: object, digest: object, decision_id: int) -> Unit:
    """Return a decision's canonical unit key, falling back to its decision id when keyless."""
    if key_kind is not None and digest is not None:
        return (series_key, str(key_kind), str(digest))
    return (series_key, "decision", md5(str(decision_id)))


def unit_id(unit: Unit) -> str:
    """Return a unit's id as the page and `marks.json` name it."""
    return md5("\0".join(unit))


def differences(a: State, b: State) -> list[Unit]:
    """Return the units whose answer differs between 2 maps."""
    return sorted(u for u in a.answers.keys() | b.answers.keys() if a.answers.get(u) != b.answers.get(u))
