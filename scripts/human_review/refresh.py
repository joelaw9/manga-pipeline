"""The review tool's refresh (plan human-review, Plan B, Design "Refresh (D8), incremental").

Which decisions decide each sighted unit (junk_seen), through the store's own rule (store.Decisions.decide), kept as a
map of unit -> deciding ids. A full pass decides every unit; a tick re-decides only the units whose answer can have
changed since the map's baseline: units new to junk_seen, units a decision row written, superseded or named by an act
since matches, and units of a series whose open unsure candidates changed, matching one. Every input of decide is an
active row or an own-series unsure candidate that matches the unit, so every other unit keeps its answer.

read() reads 1 snapshot (the caller's transaction); full() and tick() are pure over what it read.
"""

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

from manga_pipeline import db, images
from manga_pipeline.db import sql
from manga_pipeline.junk import store

type Unit = tuple[str, str, str]  # series key, kind, md5 hex of the key text (junk_decision_unit's columns)
type Unsure = tuple[int, str, str, str]  # an open unsure candidate: id, series key, kind, key text
type Chapter = tuple[str, str]  # series key, chapter identity

SIGHTINGS = "SELECT series_key, kind, md5(key) AS digest, identity FROM junk_seen"
KEYS_ALL = "SELECT DISTINCT ON (series_key, kind, md5(key)) series_key, kind, md5(key) AS digest, key FROM junk_seen"
KEYS_OF = (
    "SELECT DISTINCT ON (s.series_key, s.kind, md5(s.key)) s.series_key, s.kind, md5(s.key) AS digest, s.key"
    " FROM junk_seen s JOIN unnest(%s::text[], %s::text[], %s::text[]) AS u (series_key, kind, digest)"
    " ON s.series_key = u.series_key AND s.kind = u.kind AND md5(s.key) = u.digest"
)
UNSURE = "SELECT id, series_key, kind, key FROM junk_candidate WHERE verdict = 'unsure' AND closed_at IS NULL"
ACTIVE = sql.SQL("SELECT * FROM junk_decision WHERE {}").format(store.ACTIVE)
CHANGED = (
    "SELECT * FROM junk_decision WHERE id > %(decision)s OR superseded_by > %(decision)s"
    " OR id IN (SELECT decision FROM junk_act_row WHERE act > %(act)s)"
)
# Each strip range a chapter's edit removed, as the unit of the decision it cites (any junk_decision row, history
# included: an act's new id keeps the unit's citations) and the chapter.
EDITS = """SELECT d.series_key AS unit_series, d.kind, md5(d.key) AS digest, s.rules_key, c.identity
    FROM chapter_edit ce
    JOIN chapter c ON c.id = ce.chapter_id
    JOIN series s ON s.id = c.series_id
    CROSS JOIN LATERAL jsonb_array_elements(coalesce(ce.edit::jsonb -> 'strip_removed', '[]'::jsonb)) AS e (item)
    JOIN junk_decision d ON d.id = (e.item ->> 'decision')::bigint
    WHERE jsonb_typeof(e.item -> 'decision') = 'number' AND s.rules_key IS NOT NULL"""


class Answer(NamedTuple):
    """A decided unit's answer: the deciding row's id, or the ids an agreement stands in for (agreed)."""

    ids: tuple[int, ...]
    agreed: bool


class Read(NamedTuple):
    """What 1 refresh reads in 1 snapshot."""

    version: store.Version
    active: list[db.Row]  # every active decision
    unsure: list[Unsure]  # the open unsure candidates
    sightings: dict[Unit, frozenset[str]]  # every sighted unit and the identities of its chapters
    keys: dict[Unit, str]  # the key text of each sighted unit the map did not hold
    changed: list[db.Row]  # decision rows written, superseded or named by an act past the map's baseline
    edits: dict[Unit, frozenset[Chapter]]  # the chapters whose edit cites a decision of the unit


@dataclass
class State:
    """The map: every sighted unit's parsed key and answer, and the baseline the next tick reads changes from."""

    database_id: str
    max_decision: int
    max_act: int
    active_ids: frozenset[int]
    unsure: frozenset[Unsure]
    keys: dict[Unit, store.ParsedKey]
    answers: dict[Unit, Answer | None]  # None: undecided
    identities: dict[Unit, frozenset[str]]
    edits: dict[Unit, frozenset[Chapter]]


def read(conn: db.Connection, state: State | None) -> Read:
    """Read 1 refresh's inputs in conn's snapshot: all of them for a full pass (state None), else past its baseline."""
    version = store.version(conn)
    sightings: dict[Unit, set[str]] = defaultdict(set)
    for sk, kind, digest, identity in conn.execute(SIGHTINGS):
        sightings[sk, kind, digest].add(identity)
    if state is None:
        keys = {(sk, kind, digest): key for sk, kind, digest, key in conn.execute(KEYS_ALL)}
        changed: list[db.Row] = []
    else:
        new = [u for u in sightings if u not in state.keys]
        columns = ([u[0] for u in new], [u[1] for u in new], [u[2] for u in new])
        keys = {(sk, kind, digest): key for sk, kind, digest, key in conn.execute(KEYS_OF, columns)}
        changed = conn.execute(CHANGED, {"decision": state.max_decision, "act": state.max_act}).fetchall()
    edits: dict[Unit, set[Chapter]] = defaultdict(set)
    for unit_series, kind, digest, rules_key, identity in conn.execute(EDITS):
        edits[unit_series, kind, digest].add((rules_key, identity))
    return Read(
        version=version,
        active=conn.execute(ACTIVE).fetchall(),
        unsure=[(i, sk, kind, key) for i, sk, kind, key in conn.execute(UNSURE)],
        sightings={u: frozenset(ids) for u, ids in sightings.items()},
        keys=keys,
        changed=changed,
        edits={u: frozenset(c) for u, c in edits.items()},
    )


def answer(row: db.Row | None) -> Answer | None:
    """Return a deciding row's answer (None for None)."""
    if row is None:
        return None
    agreed = store.agreeing(row)
    return Answer(agreed, agreed=True) if agreed else Answer((row["id"],), agreed=False)


def _decide(read_: Read, units: Iterable[Unit], keys: dict[Unit, store.ParsedKey]) -> dict[Unit, Answer | None]:
    """Decide units through the store's rule over the read's active rows and unsure candidates."""
    idx = store.index_of(read_.active, [db.row(series_key=sk, kind=k, key=key) for _, sk, k, key in read_.unsure])
    lookups: dict[str, store.Decisions] = {}
    out: dict[Unit, Answer | None] = {}
    for unit in units:
        sk, kind, _ = unit
        if sk not in lookups:
            lookups[sk] = store.Decisions.of_rows(idx, sk, [])
        out[unit] = answer(lookups[sk].decide(kind, keys[unit]))
    return out


def _baseline(read_: Read) -> tuple[str, int, int]:
    db_id, max_decision, max_act, _ = read_.version
    return db_id, max_decision or 0, max_act or 0


def full(read_: Read) -> State:
    """Return the map of a full pass: every sighted unit decided (read_ read with state None)."""
    keys = {u: store.parse_key(u[1], read_.keys[u]) for u in read_.sightings}
    db_id, max_decision, max_act = _baseline(read_)
    return State(
        database_id=db_id,
        max_decision=max_decision,
        max_act=max_act,
        active_ids=frozenset(r["id"] for r in read_.active),
        unsure=frozenset(read_.unsure),
        keys=keys,
        answers=_decide(read_, keys, keys),
        identities=dict(read_.sightings),
        edits=dict(read_.edits),
    )


ALL = "\0all"  # the 1 series key _Matching files every row under


class _Matching:
    """Decision rows of every series, global and `ml` rows included, that match a unit's parsed key (stored first).

    The store's own rule: a signature through the index's bins (store.Index.binned, every row's), a frame or logo
    through 1 table of the index (its rows filed under 1 series key, ALL); store.Index.agreeing_rows leaves global and
    `ml` rows out.
    """

    def __init__(self, rows: Iterable[db.Row]) -> None:
        """Index these rows (cuts left out, as the store's index leaves them)."""
        filed = [db.row(**{**dict(zip(r.keys(), r, strict=True)), "series_key": ALL}) for r in rows]
        self._index = store.index_of(filed)
        self._table = self._index.table(ALL)

    def rows(self, kinds: Iterable[str], key: store.ParsedKey) -> list[db.Row]:
        """Return the rows of these kinds that match key, in no set order."""
        if store.is_signature(key):  # a few binned rows each: a table probe costs every unit a fixed numpy toll
            tiles, aspect = key
            return [e.row for e in self._index.binned(kinds, len(tiles), aspect) if images.matches(e.sig, key)]
        return self._table.selected(self._table.of_kinds(tuple(kinds)) & self._table.match(key))


def _matched_by_rows(state: State, rows: list[db.Row]) -> set[Unit]:
    """Return the map's units some of these decision rows match, of any series, global and `ml` rows included."""
    if not rows:
        return set()
    found = _Matching(rows)
    return {u for u, key in state.keys.items() if found.rows(store.AGREE_KINDS[u[1]], key)}


def _matched_by_unsure(state: State, changed: Iterable[Unsure]) -> set[Unit]:
    """Return the map's units of a series that a changed unsure candidate of that series matches."""
    by_series: dict[str, list[tuple[str, store.ParsedKey]]] = defaultdict(list)
    for _, sk, kind, key in changed:
        by_series[sk].append((kind, store.parse_key(kind, key)))
    if not by_series:
        return set()
    return {
        u
        for u, key in state.keys.items()
        if u[0] in by_series
        and any(kind in store.AGREE_KINDS[u[1]] and store.matches(cand, key) for kind, cand in by_series[u[0]])
    }


def stale(state: State, read_: Read) -> str | None:
    """Return why a tick cannot carry the map forward to this read (a full pass is due), or None when it can.

    The active set must be the map's plus and minus the changed rows read; the database the same; no max id lower.
    """
    db_id, max_decision, max_act = _baseline(read_)
    if db_id != state.database_id:
        return f"database id changed ({state.database_id} -> {db_id})"
    if max_decision < state.max_decision or max_act < state.max_act:
        return f"max ids went down (decision {state.max_decision} -> {max_decision}, act {state.max_act} -> {max_act})"
    now = frozenset(r["id"] for r in read_.active)
    gone = {r["id"] for r in read_.changed if not store.is_active(r)}
    came = {r["id"] for r in read_.changed if store.is_active(r)}
    expected = (state.active_ids - gone) | came
    if expected != now:
        return (
            f"active set differs from the changes read: {len(now - expected)} unexpected,"
            f" {len(expected - now)} missing (a junk restore, or a change outside an act)"
        )
    return None


def tick(state: State, read_: Read) -> set[Unit]:
    """Carry the map forward to read_ (read past state's baseline; stale() returned None); return the units decided."""
    dropped = [u for u in state.keys if u not in read_.sightings]
    for u in dropped:
        del state.keys[u], state.answers[u]
    new_keys = {u: store.parse_key(u[1], read_.keys[u]) for u in read_.sightings if u not in state.keys}
    unsure = frozenset(read_.unsure)
    redo = _matched_by_rows(state, read_.changed) | _matched_by_unsure(state, unsure ^ state.unsure)
    state.keys.update(new_keys)
    redo |= new_keys.keys()
    state.answers.update(_decide(read_, redo, state.keys))
    db_id, state.max_decision, state.max_act = _baseline(read_)
    state.database_id = db_id
    state.active_ids = frozenset(r["id"] for r in read_.active)
    state.unsure = unsure
    state.identities = dict(read_.sightings)
    state.edits = dict(read_.edits)
    return redo


class Impact(NamedTuple):
    """1 active decision's impact: the chapters it decides directly, through agreement, and by edit citation."""

    direct: frozenset[Chapter]
    agreed: frozenset[Chapter]
    edited: frozenset[Chapter]

    def chapters(self) -> frozenset[Chapter]:
        """Return every chapter the decision acts in."""
        return self.direct | self.agreed | self.edited


def impact(state: State, active: Iterable[db.Row]) -> dict[int, Impact]:
    """Return each active decision's impact from the map (decisions with none left out)."""
    direct: dict[int, set[Chapter]] = defaultdict(set)
    agreed: dict[int, set[Chapter]] = defaultdict(set)
    for unit, found in state.answers.items():
        if found is None:
            continue
        chapters = [(unit[0], i) for i in state.identities[unit]]
        for i in found.ids:
            (agreed if found.agreed else direct)[i].update(chapters)
    out: dict[int, Impact] = {}
    for row in active:
        did = row["id"]
        edited = state.edits.get(unit_of(row), frozenset())
        if did in direct or did in agreed or edited:
            out[did] = Impact(frozenset(direct.get(did, ())), frozenset(agreed.get(did, ())), edited)
    return out


SAMPLES = 5  # sample sightings and edit citations kept per unit
TOP_SERIES = 15  # series listed per unit, most chapters first


class Stats(NamedTuple):
    """What the list and an item's details show of 1 active decision's unit, from the map."""

    direct: int  # chapters it decides itself
    agreed: int  # chapters it decides through other series' agreement
    edited: int  # chapters whose edit cites it
    chapters: int  # every chapter it acts in
    series: int  # the series of those chapters
    top: tuple[tuple[str, int], ...]  # (series key, chapters), most first
    samples: tuple[Chapter, ...]  # chapters it decides
    cites: tuple[Chapter, ...]  # chapters whose edit cites it
    cluster: int  # the smallest id of the decisions it agrees with (its own id when none)
    cluster_chapters: int  # every chapter its cluster's decisions act in
    cluster_series: int  # the series of those chapters


def unit_of(row: db.Row) -> Unit:
    """Return the unit a decision row decides: its series key, kind and key's md5."""
    return row["series_key"], row["kind"], md5(row["key"])


def _clusters(state: State) -> dict[int, int]:
    """Return each decision id that agrees with others -> the smallest id of its agreement cluster."""
    parent: dict[int, int] = {}

    def root(i: int) -> int:
        while parent.setdefault(i, i) != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for found in state.answers.values():
        if found is not None and found.agreed:
            first = root(found.ids[0])
            for i in found.ids[1:]:
                other = root(i)
                if other != first:
                    parent[max(first, other)] = min(first, other)
                    first = min(first, other)
    return {i: root(i) for i in parent}


def stats(state: State, active: Iterable[db.Row]) -> dict[Unit, Stats]:
    """Return the stats of each active decision's unit that acts in some chapter or agrees with another decision."""
    rows = list(active)
    impacts = impact(state, rows)
    clusters = _clusters(state)
    by_cluster: dict[int, set[Chapter]] = defaultdict(set)
    for did, found in impacts.items():
        by_cluster[clusters.get(did, did)].update(found.chapters())
    out: dict[Unit, Stats] = {}
    for row in rows:
        did: int = row["id"]
        found = impacts.get(did)
        if found is None:
            continue
        chapters = found.chapters()
        cluster = clusters.get(did, did)
        per_series = Counter(sk for sk, _ in chapters)
        out[unit_of(row)] = Stats(
            direct=len(found.direct),
            agreed=len(found.agreed),
            edited=len(found.edited),
            chapters=len(chapters),
            series=len(per_series),
            top=tuple(per_series.most_common(TOP_SERIES)),
            samples=tuple(sorted(found.direct | found.agreed)[:SAMPLES]),
            cites=tuple(sorted(found.edited)[:SAMPLES]),
            cluster=cluster,
            cluster_chapters=len(by_cluster[cluster]),
            cluster_series=len({sk for sk, _ in by_cluster[cluster]}),
        )
    return out


KEPT = "SELECT * FROM junk_decision WHERE images IS NOT NULL AND kind <> 'cut'"
KEPT_SINCE = KEPT + " AND id > %s"


def twins(kept: Iterable[db.Row], active: Iterable[db.Row]) -> dict[Unit, str]:
    """Return each active decision's unit with no kept images -> a twin's images folder.

    A twin is the newest decision (history included) with kept images whose key matches the unit's by the store's rule
    (_Matching) in the unit's kind. kept: KEPT's rows.
    """
    idx = _Matching(kept)
    out: dict[Unit, str] = {}
    for row in active:
        if row["images"] or row["kind"] == "cut":
            continue
        found = idx.rows([row["kind"]], store.parse_key(row["kind"], row["key"]))
        if found:
            out[unit_of(row)] = max(found, key=lambda r: r["id"])["images"]
    return out


def md5(text: str) -> str:
    """Return the md5 hex of a key text, as junk_decision_unit indexes it."""
    return hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()


def unit_id(unit: Unit) -> str:
    """Return a unit's id, as the page and the marks name it: md5 hex of its 3 parts joined by NUL."""
    return md5("\0".join(unit))


def differences(a: State, b: State) -> list[Unit]:
    """Return the units whose answer differs between 2 maps, or that 1 holds and the other does not."""
    return sorted(u for u in a.answers.keys() | b.answers.keys() if a.answers.get(u) != b.answers.get(u))
