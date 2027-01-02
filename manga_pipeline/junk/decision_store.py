"""The junk decision store (SPEC "Junk decisions", Decisions).

Stores series-scoped decisions in `decision`, their keys in `decision_key` (multiple distinct `signature` keys + 1
`wording` key may share 1 `decision_id`), and act logs in `act` / `act_row`.

Lookup precedence:
1. Local first: own series beats cross-series agreement (there are no global decisions).
2. Nature: `content` > `contains junk` > `junk`.
3. Determiner: non-`ml` before `ml`.
4. Newest `decided_at`, then largest `id`.

Cross-series agreement:
- Non-`ml` other-series active decisions only; never `contains junk`, never `spot`, never wording `content`.
- Unanimous across all matching other-series rows (any disagreeing nature blocks agreement).
- Suppressed by any own-series non-`ml` match or open unsure question on any key of the unit.
- `signature`:
  - `leaf` `junk`: >= 1 other series at `images.PHASH_THRESHOLD` (6).
  - `page_end` block `junk`: >= 1 other series at Hamming 0, or >= 2 other series at `images.PHASH_THRESHOLD` (6).
  - General `block` `junk` and `block`/`leaf`/`page_end` `content`: >= 2 other series at `images.PHASH_THRESHOLD` (6).
- `wording`: `junk` only, >= 2 other series, `within_height=True`, `len(wording) >= 16`.
"""

import dataclasses
import functools
import hashlib
import json
import logging
import math
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from manga_pipeline import db, images
from manga_pipeline.db import sql
from manga_pipeline.junk import badges, keys, marks

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

log = logging.getLogger(__name__)

NATURES = ("content", "junk", "contains junk")
DECIDERS = ("import", "claude", "human", "ml")
JUNK_SUBJECTS = (
    "credit",
    "recruitment",
    "donation",
    "social-promo",
    "site-promo",
    "aggregator-mark",
    "ad",
    "preview",
    "tl-note",
    "notice",
    "filler",
    "ripper-banner",
)
CONTENT_SUBJECTS = (
    "story",
    "title-card",
    "end-card",
    "cover",
    "official-credit",
    "author-note",
    "publisher-mark",
    "extra",
    "announcement",
)
SUBJECTS = (*JUNK_SUBJECTS, *CONTENT_SUBJECTS)
ORIGINS = ("scanlator", "aggregator", "uploader", "publisher", "platform")
TAGS = ("bad-segment", "bad-geometry", "bad-text", "hard", "no-train", "reviewed")
KEY_KINDS = ("signature", "wording", "template")
UNIT_KINDS = ("leaf", "block", "page_end", "spot")
FOUND_BY = ("search", "spot")
NO_TRAIN = "no-train"
REVIEWED = "reviewed"
FEEDBACK_TAGS: tuple[str, ...] = tuple(t for t in TAGS if t not in (NO_TRAIN, REVIEWED))
ML = "ml"
AGREEMENT = "agreement"
AGREE_SERIES = 2
LEAF_AGREE_JUNK_SERIES = 1
PAGE_END_SINGLE_SERIES_THRESHOLD = 0
WORDING_AGREE_MIN_LEN = 16
NEAR_THRESHOLD = images.NEAR_THRESHOLD
NEAR_OTHER_SERIES = images.NEAR_OTHER_SERIES
ASPECT_BIN_MARGIN = 1.05
ASPECT_BIN = ASPECT_BIN_MARGIN * -math.log(1 - max(images.ASPECT_TOLERANCE, images.NEAR_ASPECT_TOLERANCE))
BIN_SCAN_MAX = 64
ACTIVE = sql.SQL("superseded_by IS NULL AND retired_by IS NULL")

_NATURE_RANK: dict[str, int] = {"content": 0, "contains junk": 1, "junk": 2}
_DECIDER_RANK: dict[str, int] = {"human": 0, "claude": 0, "import": 0, "ml": 1}


class KeySpec(NamedTuple):
    """1 key row belonging to a decision (`decision_key`)."""

    key_kind: str
    key_value: str
    unit_height: int | None = None


class DecisionRow(NamedTuple):
    """1 active or historical row of `decision`, with optional stand-in agreement metadata."""

    id: int
    series_key: str
    nature: str
    determiner: str
    subject: str | None
    origin: str | None
    tags: tuple[str, ...]
    command: str | None
    found_by: str | None
    resolves: int | None
    images: str | None
    decided_at: str
    retired_by: int | None
    superseded_by: int | None
    active: bool
    geometry: str | None
    agreeing: tuple[int, ...] = ()
    learned_on: str | None = None  # the copy a search template was made on (`library_copy.copy_of`), None when unknown


class DecisionMatch(NamedTuple):
    """1 lookup hit pairing the winning `DecisionRow` with the key kind and match source."""

    row: DecisionRow
    key_kind: str
    matched_by: str  # "own" | "agreement"
    ratio: float | None = None


class DecisionWrite(NamedTuple):
    """1 decision to write via `upsert` (never `determiner='import'`)."""

    series_key: str
    nature: str
    determiner: str
    decided_at: str
    keys: tuple[KeySpec, ...]
    subject: str | None = None
    origin: str | None = None
    tags: tuple[str, ...] = ()
    command: str | None = None
    found_by: str | None = None
    resolves: int | None = None
    images: str | None = None
    geometry: str | None = None
    learned_on: str | None = None


class UpsertResult(NamedTuple):
    """Outcome of a single `upsert` call (its keys split into free, superseded and kept)."""

    decision_id: int | None
    superseded_ids: tuple[int, ...]
    kept_keys: tuple[KeySpec, ...]
    kept_decision_ids: tuple[int, ...]


class NearHit(NamedTuple):
    """1 `near` match against a non-ML `junk` or `contains junk` `signature` decision."""

    row: DecisionRow
    distance: int


class SearchTemplate(NamedTuple):
    """1 active `found_by='search'` template decision parsed for `badges.find`."""

    decision: DecisionRow
    template_id: str
    key_value: str
    badge: badges.Badge
    infill: bool
    kind: Literal["paint", "cut"] = "paint"
    pad_top: int = 0
    pad_bottom: int = 0


class _SearchGeometry(NamedTuple):
    kind: Literal["paint", "cut"] = "paint"
    fill: tuple[int, int, int] | None = None
    shape: bool = False
    infill: bool = False
    solid: bool = False
    exact: bool = False
    pad_top: int = 0
    pad_bottom: int = 0


class BinnedSig(NamedTuple):
    """1 active signature entry stored in `Index._sig_bins` (includes ML rows)."""

    row: DecisionRow
    sig: images.Signature
    series_key: str
    nature: str


class _SigTable:
    """Vectorized aspect-sorted signature table for fast lookup."""

    def __init__(self, entries: Sequence[tuple[DecisionRow, images.Signature]]) -> None:
        self.rows: list[DecisionRow] = [r for r, _ in entries]
        self._sigs: list[images.Signature] = [s for _, s in entries]
        sigs: dict[int, tuple[list[int], list[tuple[int, ...]], list[float]]] = {}
        for i, (_, sig) in enumerate(entries):
            tiles, aspect = sig
            at, all_tiles, aspects = sigs.setdefault(len(tiles), ([], [], []))
            at.append(i)
            all_tiles.append(tiles)
            aspects.append(aspect)
        self._by_tiles: dict[int, tuple[NDArray[np.intp], NDArray[np.uint64], NDArray[np.float64]]] = {}
        for n, (at, all_tiles, aspects) in sigs.items():
            by_aspect = np.array(aspects, dtype=np.float64)
            order = np.argsort(by_aspect, kind="stable")
            tile_rows = np.array(all_tiles, dtype=np.uint64).reshape(len(at), n)
            self._by_tiles[n] = (np.array(at, dtype=np.intp)[order], tile_rows[order], by_aspect[order])

    def matching(self, sig: images.Signature, *, threshold: int = images.PHASH_THRESHOLD) -> list[DecisionRow]:
        if threshold > images.PHASH_THRESHOLD:
            msg = f"threshold {threshold} exceeds images.PHASH_THRESHOLD ({images.PHASH_THRESHOLD})"
            raise ValueError(msg)
        n = len(sig[0])
        bucket = self._by_tiles.get(n)
        if bucket is None:
            return []
        at, tiles, aspects = bucket
        t, a = images.ASPECT_TOLERANCE, sig[1]
        lo = int(np.searchsorted(aspects, a * (1 - t) / (1 + 1e-9), side="left"))
        hi = int(np.searchsorted(aspects, a / (1 - t) * (1 + 1e-9), side="right"))
        hit = images.matches_many(tiles[lo:hi], aspects[lo:hi], sig)
        indices = np.sort(at[lo:hi][hit])
        matched_indices: list[int] = [int(i) for i in indices.tolist()]
        if threshold == images.PHASH_THRESHOLD:
            return [self.rows[i] for i in matched_indices]
        return [self.rows[i] for i in matched_indices if images.matches(self._sigs[i], sig, threshold=threshold)]


def _aspect_bin(aspect: float) -> int:
    return math.floor(math.log(aspect) / ASPECT_BIN)


def _key_md5(value: str) -> str:
    return hashlib.md5(value.encode("utf-8"), usedforsecurity=False).hexdigest()


def search_template_id(key_value: str) -> str:
    """Return the stable 32-hex md5 identifier of a `found_by='search'` template key."""
    return _key_md5(key_value)


def series_key(series: db.Row) -> str:
    """Return the series key of a series row: its rules key, which a later folder does not change."""
    if not series["rules_key"]:
        msg = f"series {series['id']} has no folder yet: it has no series key"
        raise ValueError(msg)
    return str(series["rules_key"])


def tagged(tags: Iterable[str], tag: str, *, on: bool) -> tuple[str, ...]:
    """Return `tags` with `tag` added or removed in canonical `TAGS` order."""
    wanted = (set(tags) | {tag}) if on else (set(tags) - {tag})
    return tuple(t for t in TAGS if t in wanted)


def _best_row(rows: Iterable[DecisionRow]) -> DecisionRow | None:
    items = list(rows)
    if not items:
        return None
    items.sort(key=lambda r: r.id, reverse=True)
    items.sort(key=lambda r: r.decided_at, reverse=True)
    items.sort(key=lambda r: (_NATURE_RANK[r.nature], _DECIDER_RANK[r.determiner]))
    return items[0]


def _require_nonneg_int(val: "Json", label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        msg = f"{label} must be a non-negative integer, got {val!r}"
        raise ValueError(msg)
    return val


def _parse_paint_fill(raw_fill: "Json") -> tuple[int, int, int] | None:
    if raw_fill is None:
        return None
    if not isinstance(raw_fill, list) or len(raw_fill) != images.RGB_CHANNELS:
        msg = f"invalid search template fill: {raw_fill!r}"
        raise ValueError(msg)
    channels: list[int] = []
    for v in raw_fill:
        if not isinstance(v, int) or isinstance(v, bool) or not (0 <= v <= images.CHANNEL_MAX):
            msg = f"invalid search template fill: {raw_fill!r}"
            raise ValueError(msg)
        channels.append(v)
    return (channels[0], channels[1], channels[2])


def _parse_search_geometry(geometry: str | None) -> _SearchGeometry:
    """Parse `decision.geometry` for a `found_by='search'` paint or cut template."""
    if geometry is None:
        return _SearchGeometry()
    raw: Json = json.loads(geometry)
    if not isinstance(raw, dict):
        msg = f"search template geometry must be a JSON object, got {type(raw).__name__}"
        raise ValueError(msg)
    kind = raw.get("kind", "paint")
    if kind == "cut":
        if raw.get("shape", False) or raw.get("solid", False) or raw.get("exact", False):
            msg = "cut geometry cannot set shape=True, solid=True or exact=True"
            raise ValueError(msg)
        pad_top = _require_nonneg_int(raw.get("pad_top", 0), "cut geometry pad_top")
        pad_bottom = _require_nonneg_int(raw.get("pad_bottom", 0), "cut geometry pad_bottom")
        return _SearchGeometry(kind="cut", pad_top=pad_top, pad_bottom=pad_bottom)
    if kind != "paint":
        msg = f"search template geometry kind must be 'paint' or 'cut', got {kind!r}"
        raise ValueError(msg)
    fill = _parse_paint_fill(raw.get("fill"))
    shape = raw.get("shape", False)
    infill = raw.get("infill", False)
    solid = raw.get("solid", False)
    if not isinstance(shape, bool) or not isinstance(infill, bool) or not isinstance(solid, bool):
        msg = (
            f"search template shape/infill/solid must be bools, got shape={shape!r}, infill={infill!r}, solid={solid!r}"
        )
        raise ValueError(msg)
    if solid and not shape:
        msg = "paint geometry cannot set solid=True without shape=True"
        raise ValueError(msg)
    exact = raw.get("exact", False)
    if not isinstance(exact, bool) or (exact and not solid):
        msg = f"paint geometry exact must be a bool, and true only with solid=True, got {exact!r}"
        raise ValueError(msg)
    return _SearchGeometry(kind="paint", fill=fill, shape=shape, infill=infill, solid=solid, exact=exact)


def parse_search_template(row: DecisionRow, key_value: str) -> SearchTemplate:
    """Reconstruct a `SearchTemplate` (`badges.Badge` + geometry kind/pads/infill) from a search decision and key."""
    geom = _parse_search_geometry(row.geometry)
    fill_text = badges.RING_FILL if geom.fill is None else ",".join(str(v) for v in geom.fill)
    suffix = f"|{badges.SHAPE}" if geom.shape else ""
    badge = badges.Badge.from_key(f"{key_value}|{fill_text}{suffix}")
    if geom.solid:
        badge = dataclasses.replace(badge, solid=True, exact=geom.exact)
    return SearchTemplate(
        row,
        search_template_id(key_value),
        key_value,
        badge,
        geom.infill,
        kind=geom.kind,
        pad_top=geom.pad_top,
        pad_bottom=geom.pad_bottom,
    )


def _row_from_db(raw: db.Row) -> DecisionRow:
    return DecisionRow(
        id=int(raw[0]),
        series_key=str(raw[1]),
        nature=str(raw[2]),
        determiner=str(raw[3]),
        subject=None if raw[4] is None else str(raw[4]),
        origin=None if raw[5] is None else str(raw[5]),
        tags=tuple(str(t) for t in raw[6]),
        command=None if raw[7] is None else str(raw[7]),
        found_by=None if raw[8] is None else str(raw[8]),
        resolves=None if raw[9] is None else int(raw[9]),
        images=None if raw[10] is None else str(raw[10]),
        decided_at=str(raw[11]),
        retired_by=None if raw[12] is None else int(raw[12]),
        superseded_by=None if raw[13] is None else int(raw[13]),
        active=bool(raw[14]),
        geometry=None if raw[15] is None else str(raw[15]),
        learned_on=None if raw[16] is None else str(raw[16]),
    )


_DECISION_COLS = (
    "id, series_key, nature, determiner, subject, origin, tags, command, found_by,"
    " resolves, images, decided_at, retired_by, superseded_by, active, geometry, learned_on"
)


def applies(row: DecisionRow, copy: str | None) -> bool:
    """Return whether a search template applies to a copy (`library_copy.copy_limit`; None: every template does)."""
    return copy is None or row.learned_on == copy


class _UnsureKey(NamedTuple):
    series_key: str
    key_kind: str
    key_value: str


class Index:
    """Every active decision and its parsed keys (search templates at first use), plus open unsure questions."""

    def __init__(
        self,
        decisions: Iterable[DecisionRow],
        key_rows: Iterable[tuple[int, str, str, int | None]],
        unsure_questions: Iterable[_UnsureKey] = (),
    ) -> None:
        """Build in-memory lookup structures over active decisions, keys, and open unsure questions."""
        self.by_id: dict[int, DecisionRow] = {d.id: d for d in decisions}
        self._own_sigs: dict[str, list[tuple[DecisionRow, images.Signature]]] = {}
        self._all_sigs: list[tuple[DecisionRow, images.Signature]] = []
        self._sig_bins: dict[tuple[int, int], list[BinnedSig]] = {}
        self._own_wordings: dict[str, list[keys.WordingEntry]] = {}
        self._wording_height: dict[int, int] = {}
        self._other_wording_entries: list[keys.WordingEntry] = []
        self._other_wording_len: dict[int, int] = {}
        self._own_spots: dict[str, list[tuple[DecisionRow, marks.Template]]] = {}
        self._search_keys: dict[str, list[tuple[DecisionRow, str]]] = {}
        self._own_search: dict[str, dict[str, SearchTemplate]] = {}
        self._own_sig_tables: dict[str, _SigTable] = {}
        self._own_wording_idx: dict[str, keys.WordingIndex] = {}
        self._other_wording_idx: keys.WordingIndex | None = None
        self._unsure_exact: set[tuple[str, str, str]] = set()
        self._unsure_sigs: dict[str, list[images.Signature]] = {}
        self._unsure_spots: dict[str, list[marks.Template]] = {}
        self._unsure_wordings: dict[str, list[str]] = {}

        for did, key_kind, key_value, unit_height in key_rows:
            row = self.by_id.get(did)
            if row is None:
                continue
            self._add_key(row, key_kind, key_value, unit_height)

        for u in unsure_questions:
            self._add_unsure(u)

    def _add_key(self, row: DecisionRow, key_kind: str, key_value: str, unit_height: int | None) -> None:
        if key_kind == "signature":
            sig = images.sig_from_str(key_value)
            if images.unsignable(sig):
                return
            self._own_sigs.setdefault(row.series_key, []).append((row, sig))
            self._all_sigs.append((row, sig))
            b = _aspect_bin(sig[1])
            self._sig_bins.setdefault((len(sig[0]), b), []).append(BinnedSig(row, sig, row.series_key, row.nature))
            return
        if key_kind == "wording":
            if unit_height is None:
                return
            entry = keys.WordingEntry(row.id, key_value, unit_height)
            self._wording_height[row.id] = unit_height
            self._own_wordings.setdefault(row.series_key, []).append(entry)
            # Keep 12-15-char non-ML wordings in the cross-series index so disagreeing content wordings break unanimity
            # against 16+-char queries (_agreed_wording requires len >= WORDING_AGREE_MIN_LEN on
            # junk supporters).
            if row.determiner != ML and row.nature != "contains junk":
                self._other_wording_entries.append(entry)
                self._other_wording_len[row.id] = len(key_value)
            return
        if key_kind == "template":
            if row.found_by == "spot":
                tpl = marks.Template.from_key(key_value)
                self._own_spots.setdefault(row.series_key, []).append((row, tpl))
            elif row.found_by == "search" and row.nature == "junk":
                self._search_keys.setdefault(row.series_key, []).append((row, key_value))

    def _add_unsure(self, u: _UnsureKey) -> None:
        self._unsure_exact.add((u.series_key, u.key_kind, u.key_value))
        if u.key_kind == "signature":
            sig = images.sig_from_str(u.key_value)
            if not images.unsignable(sig):
                self._unsure_sigs.setdefault(u.series_key, []).append(sig)
        elif u.key_kind == "template" and "|" not in u.key_value:
            self._unsure_spots.setdefault(u.series_key, []).append(marks.Template.from_key(u.key_value))
        elif u.key_kind == "wording":
            self._unsure_wordings.setdefault(u.series_key, []).append(u.key_value)

    def own_sig_table(self, series_key: str) -> _SigTable:
        """Return the cached signature table for `series_key`."""
        if series_key not in self._own_sig_tables:
            self._own_sig_tables[series_key] = _SigTable(self._own_sigs.get(series_key, []))
        return self._own_sig_tables[series_key]

    @functools.cached_property
    def all_sig_table(self) -> _SigTable:
        """Return the cached signature table across all series."""
        return _SigTable(self._all_sigs)

    def own_wording_index(self, series_key: str) -> keys.WordingIndex:
        """Return the cached wording index for `series_key`."""
        if series_key not in self._own_wording_idx:
            self._own_wording_idx[series_key] = keys.WordingIndex(self._own_wordings.get(series_key, []))
        return self._own_wording_idx[series_key]

    def other_wording_index(self) -> keys.WordingIndex:
        """Return the cached cross-series wording agreement index."""
        if self._other_wording_idx is None:
            self._other_wording_idx = keys.WordingIndex(self._other_wording_entries)
        return self._other_wording_idx

    def other_wording_len(self, decision_id: int) -> int:
        """Return character length of a cross-series wording entry."""
        return self._other_wording_len.get(decision_id, 0)

    def wording_height(self, decision_id: int) -> int | None:
        """Return width-normalized unit height stored on `decision_id`'s wording key, or None."""
        return self._wording_height.get(decision_id)

    def own_spots(self, series_key: str) -> list[tuple[DecisionRow, marks.Template]]:
        """Return active own-series `spot` template decisions."""
        return self._own_spots.get(series_key, [])

    def search_templates(self, series_key: str, copy: str | None = None) -> dict[str, SearchTemplate]:
        """Return active own-series `search` templates keyed by `template_id`, parsed at the first call for a series.

        copy: a replacement copy, which only the templates learned on it apply to; None: all of them.
        """
        if series_key not in self._own_search:
            parsed = [parse_search_template(row, key) for row, key in self._search_keys.get(series_key, [])]
            self._own_search[series_key] = {t.template_id: t for t in parsed}
        return {tid: t for tid, t in self._own_search[series_key].items() if applies(t.decision, copy)}

    def binned_sigs(self, tiles: int, aspect: float) -> list[BinnedSig]:
        """Return binned signature entries matching `tiles` in `aspect`'s bin and neighbours."""
        b = _aspect_bin(aspect)
        return [e for n in (b - 1, b, b + 1) for e in self._sig_bins.get((tiles, n), [])]

    def matching_sigs(self, sig: images.Signature, *, threshold: int = images.PHASH_THRESHOLD) -> list[DecisionRow]:
        """Return all active signature rows matching `sig` within `threshold`."""
        tiles, aspect = sig
        b = _aspect_bin(aspect)
        bins = [self._sig_bins.get((len(tiles), n), []) for n in (b - 1, b, b + 1)]
        if sum(map(len, bins)) <= BIN_SCAN_MAX:
            return [e.row for entries in bins for e in entries if images.matches(e.sig, sig, threshold=threshold)]
        return self.all_sig_table.matching(sig, threshold=threshold)

    def has_unsure_sig(self, series_key: str, sig: images.Signature) -> bool:
        """Return True if an open unsure question in `series_key` matches `sig`."""
        return any(images.matches(u, sig) for u in self._unsure_sigs.get(series_key, []))

    def has_unsure_wording(self, series_key: str, wording: str) -> bool:
        """Return True if an open unsure question in `series_key` matches `wording`."""
        if (series_key, "wording", wording) in self._unsure_exact:
            return True
        return any(keys.wording_matches(u, wording) for u in self._unsure_wordings.get(series_key, []))

    def has_unsure_spot(self, series_key: str, tpl: marks.Template) -> bool:
        """Return True if an open unsure question in `series_key` matches `tpl`."""
        return any(marks.same_variant(u, tpl) for u in self._unsure_spots.get(series_key, []))


def index_of(
    decisions: Iterable[DecisionRow],
    key_rows: Iterable[tuple[int, str, str, int | None]],
    unsure_questions: Iterable[_UnsureKey] = (),
) -> Index:
    """Build an `Index` purely from already-loaded decision, key, and unsure-question rows."""
    return Index(decisions, key_rows, unsure_questions)


type Version = tuple[str, int | None, int | None, str]

_VERSION_SQL = sql.SQL("""SELECT
    (SELECT value FROM meta WHERE key = 'database_id'),
    (SELECT max(id) FROM decision),
    (SELECT max(id) FROM act),
    (SELECT coalesce(string_agg(id::text, ',' ORDER BY id), '') FROM question
        WHERE unsure AND closed_at IS NULL)""")
_cached: list[tuple[Version, Index]] = []


def _version(conn: db.Connection) -> Version:
    db_id, dec_id, act_id, unsure = db.one_row(conn, _VERSION_SQL)
    return str(db_id), None if dec_id is None else int(dec_id), None if act_id is None else int(act_id), str(unsure)


def _read_index(conn: db.Connection, *, keep: bool) -> Index:
    now = _version(conn)
    held = list(_cached)  # another thread may replace or clear _cached at any time
    if held and held[0][0] == now:
        return held[0][1]
    # The stale index goes before the new one is built: 2 at once would double the memory.
    held.clear()
    _cached.clear()
    decisions = [
        _row_from_db(r)
        for r in conn.execute(sql.SQL("SELECT {} FROM decision WHERE {}").format(sql.SQL(_DECISION_COLS), ACTIVE))
    ]
    key_rows = [
        (int(r[0]), str(r[1]), str(r[2]), None if r[3] is None else int(r[3]))
        for r in conn.execute("SELECT decision_id, key_kind, key_value, unit_height FROM decision_key WHERE active")
    ]
    unsure = [
        _UnsureKey(str(r[0]), str(r[1]), str(r[2]))
        for r in conn.execute("SELECT series_key, key_kind, key_value FROM question WHERE unsure AND closed_at IS NULL")
    ]
    built = index_of(decisions, key_rows, unsure)
    if keep:
        _cached[:] = [(now, built)]
    return built


def index(conn: db.Connection) -> Index:
    """Return the version-cached `Index`, using `db.snapshot(conn)` outside an active transaction."""
    if db.in_transaction(conn):
        return _read_index(conn, keep=False)
    with db.snapshot(conn):
        return _read_index(conn, keep=True)


def by_series(conn: db.Connection) -> Callable[[str], "Decisions"]:
    """Return a factory building `Decisions` over 1 read of the store index."""
    idx = index(conn)
    return lambda key: Decisions.of_index(idx, key)


class OwnDecisions:
    """Narrow own-series lookup facade (no cross-series agreement or unsure questions)."""

    def __init__(self, dec: "Decisions") -> None:
        """Wrap `dec` to expose only own-series lookup methods."""
        self._dec = dec

    def own_sig(self, sig: images.Signature) -> DecisionMatch | None:
        """Return the winning own-series signature match (including `ml`), or None."""
        return self._dec.own_sig(sig)

    def own_wording(self, wording: str, unit_height: int) -> DecisionMatch | None:
        """Return the winning own-series wording match (including `ml`), or None."""
        return self._dec.own_wording(wording, unit_height)

    def own_spot(self, tpl: marks.Template) -> DecisionMatch | None:
        """Return the winning own-series `spot` template match."""
        return self._dec.own_spot(tpl)


def own_decisions(conn: db.Connection, series_keys: Collection[str]) -> dict[str, OwnDecisions]:
    """Return `{series_key: OwnDecisions}` loaded solely from active rows for `series_keys` inside a transaction."""
    db.require_transaction(conn, "own_decisions")
    keys_list = list(dict.fromkeys(series_keys))
    if not keys_list:
        return {}
    decisions = [
        _row_from_db(r)
        for r in conn.execute(
            sql.SQL("SELECT {} FROM decision WHERE series_key = ANY(%s) AND active").format(sql.SQL(_DECISION_COLS)),
            (keys_list,),
        )
    ]
    key_rows = [
        (int(r[0]), str(r[1]), str(r[2]), None if r[3] is None else int(r[3]))
        for r in conn.execute(
            "SELECT decision_id, key_kind, key_value, unit_height FROM decision_key"
            " WHERE series_key = ANY(%s) AND active",
            (keys_list,),
        )
    ]
    idx = index_of(decisions, key_rows)
    return {sk: OwnDecisions(Decisions.of_index(idx, sk)) for sk in keys_list}


def active_signature_decisions(conn: db.Connection, series_keys: Collection[str]) -> dict[str, OwnDecisions]:
    """Return `{series_key: OwnDecisions}` from active signature decisions for `series_keys` (no transaction needed)."""
    keys_list = list(dict.fromkeys(series_keys))
    if not keys_list:
        return {}
    decisions = [
        _row_from_db(r)
        for r in conn.execute(
            sql.SQL(
                "SELECT {} FROM decision WHERE series_key = ANY(%s) AND active"
                " AND (found_by IS NULL OR found_by <> 'search')"
            ).format(sql.SQL(_DECISION_COLS)),
            (keys_list,),
        )
    ]
    key_rows = [
        (int(r[0]), str(r[1]), str(r[2]), None if r[3] is None else int(r[3]))
        for r in conn.execute(
            "SELECT decision_id, key_kind, key_value, unit_height FROM decision_key"
            " WHERE series_key = ANY(%s) AND active AND key_kind = 'signature'",
            (keys_list,),
        )
    ]
    idx = index_of(decisions, key_rows)
    return {sk: OwnDecisions(Decisions.of_index(idx, sk)) for sk in keys_list}


def _stand_in(hits: Sequence[DecisionRow]) -> DecisionRow:
    newest = max(hits, key=lambda r: (r.decided_at, r.id))
    ids = tuple(sorted({r.id for r in hits}))
    return newest._replace(determiner=AGREEMENT, agreeing=ids)


def _qualify_sig_agreement(
    unit_kind: str,
    sig: images.Signature,
    others: Sequence[DecisionRow],
    idx: Index,
) -> list[DecisionRow]:
    """Apply the unanimity and series-count rules to non-ML other-series signature hits."""
    natures = {r.nature for r in others}
    if not others or len(natures) != 1:
        return []
    nature = next(iter(natures))
    if nature == "contains junk":
        return []
    distinct_series = {r.series_key for r in others}
    min_series = LEAF_AGREE_JUNK_SERIES if (nature == "junk" and unit_kind == "leaf") else AGREE_SERIES
    if len(distinct_series) >= min_series:
        return list(others)
    if nature == "junk" and unit_kind == "page_end":
        other_ids = {o.id for o in others}
        return [r for r in idx.matching_sigs(sig, threshold=PAGE_END_SINGLE_SERIES_THRESHOLD) if r.id in other_ids]
    return []


class Decisions:
    """Lookup facade over 1 series' own decisions, unanimous agreement, and `near` matches."""

    def __init__(self, conn: db.Connection, series_key: str, copy: str | None = None) -> None:
        """Build `Decisions` for `series_key` from the version-cached store index.

        copy: a replacement copy, which only the search templates learned on it apply to; None: all of them.
        """
        self.series_key = series_key
        self._copy = copy
        self._index = index(conn)

    @classmethod
    def of_index(cls, idx: Index, series_key: str, copy: str | None = None) -> "Decisions":
        """Build `Decisions` for `series_key` (and `copy`, as `__init__` takes it) over an already-loaded `Index`."""
        self = cls.__new__(cls)
        self.series_key = series_key
        self._copy = copy
        self._index = idx
        return self

    def search_templates(self) -> dict[str, SearchTemplate]:
        """Return the active `found_by='search'` templates that apply to this copy, keyed by `template_id`."""
        return self._index.search_templates(self.series_key, self._copy)

    def row_by_id(self, decision_id: int) -> DecisionRow | None:
        """Return an active `DecisionRow` from this index by id, or None."""
        return self._index.by_id.get(decision_id)

    def own_sig(self, sig: images.Signature) -> DecisionMatch | None:
        """Return the winning own-series signature match (including `ml`), or None."""
        if images.unsignable(sig):
            return None
        row = _best_row(self._index.own_sig_table(self.series_key).matching(sig))
        return DecisionMatch(row, "signature", "own") if row is not None else None

    def own_wording(self, wording: str, unit_height: int, *, ignore_height: bool = False) -> DecisionMatch | None:
        """Return the winning own-series wording match (including `ml`), or None."""
        hits = self._index.own_wording_index(self.series_key).lookup(wording, unit_height)
        within = hits if ignore_height else [m for m in hits if m.within_height]
        if not within:
            return None
        rows = [(self._index.by_id[m.decision_id], m.ratio) for m in within if m.decision_id in self._index.by_id]
        if not rows:
            return None
        best = _best_row(r for r, _ in rows)
        if best is None:
            return None
        ratio = max(rt for r, rt in rows if r.id == best.id)
        return DecisionMatch(best, "wording", "own", ratio=ratio)

    def own_spot(self, tpl: marks.Template) -> DecisionMatch | None:
        """Return the winning own-series `spot` template match (there is no cross-series spot agreement)."""
        hits = [row for row, stored in self._index.own_spots(self.series_key) if marks.same_variant(stored, tpl)]
        row = _best_row(hits)
        return DecisionMatch(row, "template", "own") if row is not None else None

    def _agreed_sig(self, unit_kind: str, sig: images.Signature) -> DecisionMatch | None:
        others = [r for r in self._index.matching_sigs(sig) if r.series_key != self.series_key and r.determiner != ML]
        qualified = _qualify_sig_agreement(unit_kind, sig, others, self._index)
        if not qualified:
            return None
        return DecisionMatch(_stand_in(qualified), "signature", "agreement")

    def _agreed_wording(self, wording: str, unit_height: int, *, ignore_height: bool = False) -> DecisionMatch | None:
        """Return the agreed wording match: `junk` only, >= 2 other non-ML series, in height, len >= 16, unanimous."""
        if len(wording) < WORDING_AGREE_MIN_LEN:
            return None
        raw_hits = self._index.other_wording_index().lookup(wording, unit_height)
        hits = raw_hits if ignore_height else [m for m in raw_hits if m.within_height]
        others = [
            (self._index.by_id[m.decision_id], m.ratio)
            for m in hits
            if m.decision_id in self._index.by_id and self._index.by_id[m.decision_id].series_key != self.series_key
        ]
        if not others:
            return None
        natures = {r.nature for r, _ in others}
        if natures != {"junk"}:
            return None
        supporters = [r for r, _ in others if self._index.other_wording_len(r.id) >= WORDING_AGREE_MIN_LEN]
        if len({r.series_key for r in supporters}) < AGREE_SERIES:
            return None
        supporter_ids = {r.id for r in supporters}
        ratio = max(rt for r, rt in others if r.id in supporter_ids)
        return DecisionMatch(_stand_in(supporters), "wording", "agreement", ratio=ratio)

    def _own_hits(
        self,
        *,
        sig: images.Signature | None,
        wording: str | None,
        unit_height: int | None,
        spot: marks.Template | None,
    ) -> list[DecisionMatch]:
        hits: list[DecisionMatch] = []
        if sig is not None and not images.unsignable(sig) and (m := self.own_sig(sig)) is not None:
            hits.append(m)
        if (
            wording is not None
            and unit_height is not None
            and (m := self.own_wording(wording, unit_height)) is not None
        ):
            hits.append(m)
        if spot is not None and (m := self.own_spot(spot)) is not None:
            hits.append(m)
        return hits

    def _agreed_hits(
        self,
        unit_kind: str,
        *,
        sig: images.Signature | None,
        wording: str | None,
        unit_height: int | None,
    ) -> list[DecisionMatch]:
        hits: list[DecisionMatch] = []
        if sig is not None and not images.unsignable(sig) and (m := self._agreed_sig(unit_kind, sig)) is not None:
            hits.append(m)
        if (
            wording is not None
            and unit_height is not None
            and (m := self._agreed_wording(wording, unit_height)) is not None
        ):
            hits.append(m)
        return hits

    def _has_any_unsure(
        self,
        *,
        sig: images.Signature | None,
        wording: str | None,
        spot: marks.Template | None,
    ) -> bool:
        if sig is not None and not images.unsignable(sig) and self._index.has_unsure_sig(self.series_key, sig):
            return True
        if wording is not None and self._index.has_unsure_wording(self.series_key, wording):
            return True
        return spot is not None and self._index.has_unsure_spot(self.series_key, spot)

    def decide_wording_any_height(self, wording: str) -> DecisionMatch | None:
        """Return own-series or qualified cross-series agreement matching pre-normalized `wording`, ignoring height."""
        own = self.own_wording(wording, 1, ignore_height=True)
        if own is not None:
            return own
        if self._has_any_unsure(sig=None, wording=wording, spot=None):
            return None
        return self._agreed_wording(wording, 1, ignore_height=True)

    def has_wording_any_height(self, wording: str) -> bool:
        """Return True when pre-normalized `wording` would match own-series or qualified agreement ignoring height."""
        return self.decide_wording_any_height(wording) is not None

    def known_junk_wording_height(self, wording: str) -> int | None:
        """Return stored unit height for a known non-ML `junk` wording match (own or unanimous agreement), or None."""
        m = self.decide_wording_any_height(wording)
        if m is None or m.row.nature != "junk" or m.row.determiner == ML:
            return None
        if m.matched_by == "own":
            return self._index.wording_height(m.row.id)
        heights = sorted(h for did in m.row.agreeing if (h := self._index.wording_height(did)) is not None)
        return heights[len(heights) // 2] if heights else None

    def decide_unit(
        self,
        unit_kind: str,
        *,
        sig: images.Signature | None = None,
        wording: str | None = None,
        unit_height: int | None = None,
        spot: marks.Template | None = None,
    ) -> DecisionMatch | None:
        """Decide 1 unit across its available keys using spec precedence (local > nature > non-ML > newest).

        `unit_kind` must be one of `UNIT_KINDS` (`'leaf'`, `'block'`, `'page_end'`, `'spot'`).
        """
        if unit_kind not in UNIT_KINDS:
            msg = f"invalid unit_kind {unit_kind!r}; expected one of {UNIT_KINDS}"
            raise ValueError(msg)
        own_hits = self._own_hits(sig=sig, wording=wording, unit_height=unit_height, spot=spot)
        if own_hits:
            best_own = _best_row(m.row for m in own_hits)
            if best_own is not None:
                return next(m for m in own_hits if m.row.id == best_own.id)

        if unit_kind == "spot" or self._has_any_unsure(sig=sig, wording=wording, spot=spot):
            return None
        agreed_hits = self._agreed_hits(unit_kind, sig=sig, wording=wording, unit_height=unit_height)
        if not agreed_hits:
            return None
        best_nature = min(_NATURE_RANK[m.row.nature] for m in agreed_hits)
        same_nature = [m for m in agreed_hits if _NATURE_RANK[m.row.nature] == best_nature]
        return max(same_nature, key=lambda m: (m.row.decided_at, m.row.id))

    def near(
        self,
        sig: images.Signature,
        *,
        max_own: int = NEAR_THRESHOLD,
        max_other: int = NEAR_OTHER_SERIES,
    ) -> NearHit | None:
        """Return nearest non-ML `junk`/`contains junk` `signature` decision, or None.

        Skipped when an own-series non-ML `junk`/`contains junk` signature decision matches at the live rule.
        """
        tiles, aspect = sig
        if images.unsignable(sig):
            return None
        best_rank: tuple[int, float, str, int] | None = None
        best_hit: NearHit | None = None
        for entry in self._index.binned_sigs(len(tiles), aspect):
            if entry.row.determiner == ML or entry.nature == "content":
                continue
            own = entry.series_key == self.series_key
            if own and images.matches(entry.sig, sig):
                return None
            t, a = entry.sig
            diff = abs(a - aspect) / max(a, aspect)
            if diff > images.NEAR_ASPECT_TOLERANCE:
                continue
            dist = max((x ^ y).bit_count() for x, y in zip(t, tiles, strict=True))
            cap = max_own if own else max_other
            rank = (dist, diff, entry.row.decided_at, entry.row.id)
            if dist <= cap and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_hit = NearHit(entry.row, dist)
        return best_hit


def _validate_write_labels(w: DecisionWrite) -> None:
    if w.subject is not None and w.subject not in SUBJECTS:
        msg = f"invalid decision subject: {w.subject!r}"
        raise ValueError(msg)
    if w.origin is not None and w.origin not in ORIGINS:
        msg = f"invalid decision origin: {w.origin!r}"
        raise ValueError(msg)
    if w.found_by is not None and w.found_by not in FOUND_BY:
        msg = f"invalid found_by: {w.found_by!r}"
        raise ValueError(msg)


def _validate_write(w: DecisionWrite) -> None:
    if not w.series_key:
        msg = "decision series_key must be non-empty (no global decisions, D36)"
        raise ValueError(msg)
    if w.nature not in NATURES:
        msg = f"invalid decision nature: {w.nature!r}"
        raise ValueError(msg)
    if w.determiner not in DECIDERS or w.determiner == "import":
        msg = f"invalid write determiner {w.determiner!r} (import decisions are dropped, D59)"
        raise ValueError(msg)
    if w.determiner == ML and w.nature != "junk":
        msg = f"an ml decision must have nature 'junk', got {w.nature!r}"
        raise ValueError(msg)
    _validate_write_labels(w)
    if list(w.tags) != [t for t in TAGS if t in w.tags]:
        msg = f"tags {w.tags!r} must be distinct entries of {TAGS} in order"
        raise ValueError(msg)
    if NO_TRAIN in w.tags and w.determiner == ML:
        msg = "an ml decision cannot carry the no-train tag"
        raise ValueError(msg)
    if w.found_by == "search" and (w.nature != "junk" or NO_TRAIN in w.tags):
        msg = "a search template decision must be junk without no-train"
        raise ValueError(msg)
    if not w.keys:
        msg = "a decision must carry at least 1 key"
        raise ValueError(msg)
    _validate_keys(w)


def _validate_wording_key(nature: str, k: KeySpec) -> None:
    if nature == "contains junk":
        msg = "a 'contains junk' decision cannot carry a wording key (D72)"
        raise ValueError(msg)
    if k.unit_height is None or isinstance(k.unit_height, bool) or k.unit_height <= 0:
        msg = f"wording key requires positive int unit_height, got {k.unit_height!r}"
        raise ValueError(msg)
    if k.key_value != keys.normalize_wording(k.key_value) or len(k.key_value) < keys.WORDING_MIN_CHARS:
        msg = f"wording key must be normalized and >= {keys.WORDING_MIN_CHARS} chars"
        raise ValueError(msg)


def _validate_unit_key(w: DecisionWrite, k: KeySpec, seen_units: set[tuple[str, str]]) -> None:
    digest = (k.key_kind, _key_md5(k.key_value))
    if digest in seen_units:
        msg = f"duplicate {k.key_kind} key in decision write"
        raise ValueError(msg)
    seen_units.add(digest)
    if k.unit_height is not None:
        msg = f"{k.key_kind} key cannot carry unit_height"
        raise ValueError(msg)
    if k.key_kind == "signature" and images.unsignable(images.sig_from_str(k.key_value)):
        msg = "cannot write decision on an unsignable signature"
        raise ValueError(msg)
    if k.key_kind == "template":
        _validate_template_key(w, k.key_value)


def _validate_template_key(w: DecisionWrite, key_value: str) -> None:
    if w.found_by not in FOUND_BY:
        msg = f"template key requires found_by in {FOUND_BY}, got {w.found_by!r}"
        raise ValueError(msg)
    try:
        if w.found_by == "spot":
            marks.Template.from_key(key_value)
        else:
            geom = _parse_search_geometry(w.geometry)
            fill_text = badges.RING_FILL if geom.fill is None else ",".join(str(v) for v in geom.fill)
            suffix = f"|{badges.SHAPE}" if geom.shape else ""
            badges.Badge.from_key(f"{key_value}|{fill_text}{suffix}")
    except (ValueError, OSError) as e:
        msg = f"invalid {w.found_by} template key: {e}"
        raise ValueError(msg) from e


def _validate_keys(w: DecisionWrite) -> None:
    wordings = 0
    kinds_present: set[str] = set()
    seen_units: set[tuple[str, str]] = set()
    for k in w.keys:
        if k.key_kind not in KEY_KINDS:
            msg = f"invalid key_kind: {k.key_kind!r}"
            raise ValueError(msg)
        if k.key_kind == "wording":
            wordings += 1
            _validate_wording_key(w.nature, k)
        else:
            kinds_present.add(k.key_kind)
            _validate_unit_key(w, k, seen_units)
    if wordings > 1:
        msg = f"a decision can carry at most 1 wording key, got {wordings}"
        raise ValueError(msg)
    if not kinds_present:
        msg = "a decision must carry at least 1 signature or template key"
        raise ValueError(msg)
    if kinds_present == {"signature", "template"}:
        msg = "a decision cannot mix signature and template keys"
        raise ValueError(msg)
    if "template" in kinds_present and w.found_by not in FOUND_BY:
        msg = f"template decision requires found_by in {FOUND_BY}, got {w.found_by!r}"
        raise ValueError(msg)
    if "template" not in kinds_present and w.found_by is not None:
        msg = f"non-template decision cannot set found_by={w.found_by!r}"
        raise ValueError(msg)


def _active_row_for_unit_key(conn: db.Connection, series_key: str, key_kind: str, key_value: str) -> DecisionRow | None:
    row = conn.execute(
        sql.SQL("""SELECT {} FROM decision d
            JOIN decision_key k ON k.decision_id = d.id AND k.series_key = d.series_key AND k.active = d.active
            WHERE d.series_key = %s AND d.active AND k.active AND k.key_kind IN ('signature', 'template')
              AND k.key_kind = %s AND md5(k.key_value) = md5(%s)
            ORDER BY d.id DESC LIMIT 1""").format(
            sql.SQL(", ".join(f"d.{c.strip()}" for c in _DECISION_COLS.split(",")))
        ),
        (series_key, key_kind, key_value),
    ).fetchone()
    return _row_from_db(row) if row is not None else None


def _can_supersede(old: DecisionRow, new_determiner: str, *, supersede: bool) -> bool:
    if supersede:
        return new_determiner != ML
    if old.determiner in (ML, "import"):
        return new_determiner != ML
    return False


def _insert_decision_row(conn: db.Connection, w: DecisionWrite, tags: tuple[str, ...], act_id: int | None) -> int:
    return int(
        db.one_row(
            conn,
            """INSERT INTO decision
                (series_key, nature, determiner, subject, origin, tags, command, found_by,
                 resolves, images, decided_at, written_by, geometry, learned_on)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id""",
            (
                w.series_key,
                w.nature,
                w.determiner,
                w.subject,
                w.origin,
                list(tags),
                w.command,
                w.found_by,
                w.resolves,
                w.images,
                w.decided_at,
                act_id,
                w.geometry,
                w.learned_on,
            ),
        )[0]
    )


def _insert_key_rows(conn: db.Connection, decision_id: int, series_key: str, key_specs: Sequence[KeySpec]) -> None:
    db.executemany(
        conn,
        """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value, unit_height)
        VALUES (%s, %s, TRUE, %s, %s, %s)""",
        [(decision_id, series_key, k.key_kind, k.key_value, k.unit_height) for k in key_specs],
    )


def _log_act_row(conn: db.Connection, act_id: int, decision_id: int, change: str) -> None:
    conn.execute(
        "INSERT INTO act_row (act, decision, change) VALUES (%s, %s, %s)",
        (act_id, decision_id, change),
    )


def new_act(conn: db.Connection, command: str, at: str, undoes: int | None = None) -> int:
    """Record a decision-changing act in the caller's transaction and return its id."""
    db.require_transaction(conn, "new_act")
    return int(
        db.one_row(
            conn,
            "INSERT INTO act (command, at, undoes) VALUES (%s, %s, %s) RETURNING id",
            (command, at, undoes),
        )[0]
    )


def _partition_unit_keys(
    conn: db.Connection, w: DecisionWrite, *, supersede: bool
) -> tuple[list[KeySpec], list[KeySpec], set[int], dict[int, DecisionRow]]:
    free_or_sup: list[KeySpec] = []
    kept_keys: list[KeySpec] = []
    kept_ids: set[int] = set()
    sup_rows: dict[int, DecisionRow] = {}
    for k in w.keys:
        if k.key_kind == "wording":
            continue
        old = _active_row_for_unit_key(conn, w.series_key, k.key_kind, k.key_value)
        if old is None:
            free_or_sup.append(k)
        elif _can_supersede(old, w.determiner, supersede=supersede):
            free_or_sup.append(k)
            sup_rows[old.id] = old
        else:
            kept_keys.append(k)
            kept_ids.add(old.id)
    return free_or_sup, kept_keys, kept_ids, sup_rows


def _inherited_tags(w: DecisionWrite, sup_rows: Iterable[DecisionRow]) -> tuple[str, ...]:
    tags = w.tags
    for old in sup_rows:
        if NO_TRAIN in old.tags and w.determiner != ML and w.found_by != "search":
            tags = tagged(tags, NO_TRAIN, on=True)
        if REVIEWED in old.tags and old.nature == w.nature:
            tags = tagged(tags, REVIEWED, on=True)
    return tags


def upsert(
    conn: db.Connection, w: DecisionWrite, *, act_id: int | None = None, supersede: bool = False
) -> UpsertResult:
    """Write `w` key by key in the caller's transaction.

    - Refuses `determiner == 'import'` and wording on `'contains junk'`.
    - When `supersede=True`, requires `act_id` and lets non-`ml` writes supersede any active owner (`claude`/`human`
      included). Otherwise, only `ml`/`import` owners are supersedeable and `claude`/`human` owners are kept.
    - Requires `act_id` whenever any existing row is superseded so every replacement is traceable to an act.
    - Never drops free unit keys when another key in `w.keys` hits a kept row.
    - Does NOT copy unreplaced keys from superseded rows.
    - Inherits union of `no-train` (never on `ml`) and same-nature `reviewed` from superseded rows.
    """
    db.require_transaction(conn, "upsert")
    if supersede and act_id is None:
        msg = "upsert(supersede=True) requires act_id"
        raise ValueError(msg)
    _validate_write(w)
    free_or_sup, kept_keys, kept_ids, sup_rows = _partition_unit_keys(conn, w, supersede=supersede)
    if not free_or_sup:
        return UpsertResult(None, (), tuple(kept_keys), tuple(sorted(kept_ids)))
    if sup_rows and act_id is None:
        msg = "upsert superseding existing decision(s) requires act_id"
        raise ValueError(msg)

    tags = _inherited_tags(w, sup_rows.values())
    wording_keys = [k for k in w.keys if k.key_kind == "wording"]
    # Insert the new row before marking superseded rows inactive so CHECK (superseded_by <> id) holds,
    # and cascade decision_key.active = FALSE before inserting the new row's keys.
    sup_ids = sorted(sup_rows)
    new_id = _insert_decision_row(conn, w, tags, act_id)
    if sup_ids:
        conn.execute(
            "UPDATE decision SET superseded_by = %s, active = FALSE WHERE id = ANY(%s)",
            (new_id, sup_ids),
        )
    write_keys = [*free_or_sup, *wording_keys]
    _insert_key_rows(conn, new_id, w.series_key, write_keys)
    if act_id is not None:
        _log_act_row(conn, act_id, new_id, "wrote")

    return UpsertResult(new_id, tuple(sup_ids), tuple(kept_keys), tuple(sorted(kept_ids)))


def get(conn: db.Connection, decision_id: int) -> DecisionRow | None:
    """Return 1 decision row by id (active or inactive), or None."""
    row = conn.execute(
        sql.SQL("SELECT {} FROM decision WHERE id = %s").format(sql.SQL(_DECISION_COLS)),
        (decision_id,),
    ).fetchone()
    return _row_from_db(row) if row is not None else None


def get_many(conn: db.Connection, decision_ids: Sequence[int]) -> dict[int, DecisionRow]:
    """Return `{id: row}` for all matching decision rows (active or inactive)."""
    ids = list(dict.fromkeys(decision_ids))
    if not ids:
        return {}
    rows = conn.execute(
        sql.SQL("SELECT {} FROM decision WHERE id = ANY(%s)").format(sql.SQL(_DECISION_COLS)),
        (ids,),
    ).fetchall()
    return {row.id: row for row in (_row_from_db(r) for r in rows)}


def keys_of(conn: db.Connection, decision_id: int) -> list[KeySpec]:
    """Return all `decision_key` rows belonging to `decision_id`."""
    rows = conn.execute(
        "SELECT key_kind, key_value, unit_height FROM decision_key WHERE decision_id = %s ORDER BY key_kind, key_value",
        (decision_id,),
    )
    return [KeySpec(str(r[0]), str(r[1]), None if r[2] is None else int(r[2])) for r in rows]


def keys_of_many(conn: db.Connection, decision_ids: Sequence[int]) -> dict[int, list[KeySpec]]:
    """Return `{decision_id: [KeySpec, ...]}` for all matching `decision_key` rows."""
    ids = list(dict.fromkeys(decision_ids))
    if not ids:
        return {}
    out: dict[int, list[KeySpec]] = {}
    rows = conn.execute(
        "SELECT decision_id, key_kind, key_value, unit_height FROM decision_key"
        " WHERE decision_id = ANY(%s) ORDER BY decision_id, key_kind, key_value",
        (ids,),
    )
    for r in rows:
        out.setdefault(int(r[0]), []).append(KeySpec(str(r[1]), str(r[2]), None if r[3] is None else int(r[3])))
    return out


def active_on(conn: db.Connection, series_key: str, key_kind: str, key_value: str) -> DecisionRow | None:
    """Return the active decision of `series_key` on a `signature` or `template` key, or None.

    Refuses `'wording'` because multiple active decisions may share a wording key.
    """
    if key_kind == "wording":
        msg = "active_on does not accept key_kind='wording' (multiple active decisions may share a wording)"
        raise ValueError(msg)
    if key_kind not in ("signature", "template"):
        msg = f"invalid key_kind for active_on: {key_kind!r}"
        raise ValueError(msg)
    return _active_row_for_unit_key(conn, series_key, key_kind, key_value)


def infill_enabled(row: DecisionRow) -> bool:
    """Return True iff `row` is a `found_by='search'` paint template decision with `geometry.infill=True`."""
    if row.found_by != "search":
        return False
    geom = _parse_search_geometry(row.geometry)
    return geom.kind == "paint" and geom.infill


def set_infill(conn: db.Connection, decision_id: int, *, on: bool, act_id: int) -> int:
    """Toggle `geometry.infill` on a search paint template decision through an act (retire + rewrite).

    Carries all `decision_key` rows and metadata (preserving `determiner='import'` on converted rows, matching
    `set_no_train`; the act records the change). Refuses inactive, `ml`, non-`search`, and `cut` decisions.
    """
    db.require_transaction(conn, "set_infill")
    old = get(conn, decision_id)
    if old is None or not old.active:
        msg = f"decision {decision_id} is not active"
        raise ValueError(msg)
    if old.determiner == ML:
        msg = f"ml decision {decision_id} cannot toggle infill"
        raise ValueError(msg)
    if old.found_by != "search":
        msg = f"decision {decision_id} is not a search template decision"
        raise ValueError(msg)
    geom = _parse_search_geometry(old.geometry)
    if geom.kind != "paint":
        msg = f"decision {decision_id} is a cut template decision, not paint"
        raise ValueError(msg)
    if geom.infill == on:
        return old.id
    geom_obj: dict[str, Json] = {
        "kind": "paint",
        "fill": None if geom.fill is None else list(geom.fill),
        "shape": geom.shape,
        "infill": on,
    }
    if geom.solid:
        geom_obj["solid"] = True
    if geom.exact:
        geom_obj["exact"] = True
    new_geometry = json.dumps(geom_obj, separators=(",", ":"))
    old_keys = keys_of(conn, old.id)
    conn.execute("UPDATE decision SET retired_by = %s, active = FALSE WHERE id = %s", (act_id, old.id))
    _log_act_row(conn, act_id, old.id, "retired")
    new_id = int(
        db.one_row(
            conn,
            """INSERT INTO decision
                (series_key, nature, determiner, subject, origin, tags, command, found_by,
                 resolves, images, decided_at, written_by, geometry, learned_on)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id""",
            (
                old.series_key,
                old.nature,
                old.determiner,
                old.subject,
                old.origin,
                list(old.tags),
                old.command,
                old.found_by,
                old.resolves,
                old.images,
                old.decided_at,
                act_id,
                new_geometry,
                old.learned_on,
            ),
        )[0]
    )
    _insert_key_rows(conn, new_id, old.series_key, old_keys)
    _log_act_row(conn, act_id, new_id, "wrote")
    return new_id


def set_no_train(conn: db.Connection, decision_id: int, *, on: bool, act_id: int) -> int:
    """Toggle `no-train` through an act (retire + rewrite carrying all `decision_key` rows).

    Preserves `determiner == 'import'` on converted rows; refuses `determiner == 'ml'` and `found_by == 'search'`.
    """
    db.require_transaction(conn, "set_no_train")
    old = get(conn, decision_id)
    if old is None or not old.active:
        msg = f"decision {decision_id} is not active"
        raise ValueError(msg)
    if old.determiner == ML:
        msg = f"ml decision {decision_id} cannot carry no-train"
        raise ValueError(msg)
    if old.found_by == "search":
        msg = f"search template decision {decision_id} cannot carry no-train"
        raise ValueError(msg)
    new_tags = tagged(old.tags, NO_TRAIN, on=on)
    if new_tags == old.tags:
        return old.id
    old_keys = keys_of(conn, old.id)
    conn.execute("UPDATE decision SET retired_by = %s, active = FALSE WHERE id = %s", (act_id, old.id))
    _log_act_row(conn, act_id, old.id, "retired")
    new_id = int(
        db.one_row(
            conn,
            """INSERT INTO decision
                (series_key, nature, determiner, subject, origin, tags, command, found_by,
                 resolves, images, decided_at, written_by, geometry, learned_on)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id""",
            (
                old.series_key,
                old.nature,
                old.determiner,
                old.subject,
                old.origin,
                list(new_tags),
                old.command,
                old.found_by,
                old.resolves,
                old.images,
                old.decided_at,
                act_id,
                old.geometry,
                old.learned_on,
            ),
        )[0]
    )
    _insert_key_rows(conn, new_id, old.series_key, old_keys)
    _log_act_row(conn, act_id, new_id, "wrote")
    return new_id


def set_tags(conn: db.Connection, decision_id: int, tags: Iterable[str]) -> None:
    """Update non-`no-train` tags in place; refuses any change to `'no-train'`.

    Clears this process's cached index; other long-lived processes observe the change on the next act or decision.
    """
    db.require_transaction(conn, "set_tags")
    old = get(conn, decision_id)
    if old is None or not old.active:
        msg = f"decision {decision_id} is not active"
        raise ValueError(msg)
    new_tuple = tuple(tags)
    if list(new_tuple) != [t for t in TAGS if t in new_tuple]:
        msg = f"tags {new_tuple!r} must be distinct entries of {TAGS} in order"
        raise ValueError(msg)
    if (NO_TRAIN in old.tags) != (NO_TRAIN in new_tuple):
        msg = "set_tags cannot change no-train; use set_no_train"
        raise ValueError(msg)
    conn.execute("UPDATE decision SET tags = %s WHERE id = %s", (list(new_tuple), decision_id))
    _cached.clear()


def set_subject_origin(
    conn: db.Connection,
    decision_id: int,
    subject: str | None,
    origin: str | None,
) -> None:
    """Update `subject` and `origin` in place on an active decision without an act, clearing `_cached`."""
    db.require_transaction(conn, "set_subject_origin")
    old = get(conn, decision_id)
    if old is None or not old.active:
        msg = f"decision {decision_id} is not active"
        raise ValueError(msg)
    if subject is not None and subject not in SUBJECTS:
        msg = f"invalid decision subject: {subject!r}"
        raise ValueError(msg)
    if origin is not None and origin not in ORIGINS:
        msg = f"invalid decision origin: {origin!r}"
        raise ValueError(msg)
    conn.execute("UPDATE decision SET subject = %s, origin = %s WHERE id = %s", (subject, origin, decision_id))
    _cached.clear()


def retire(conn: db.Connection, decision_ids: Sequence[int], act_id: int) -> None:
    """Mark decisions retired by `act_id` and record `act_row(change='retired')` in the caller's transaction."""
    db.require_transaction(conn, "retire")
    if not decision_ids:
        return
    conn.execute(
        "UPDATE decision SET retired_by = %s, active = FALSE WHERE id = ANY(%s)",
        (act_id, list(decision_ids)),
    )
    for did in decision_ids:
        _log_act_row(conn, act_id, int(did), "retired")


def restore(conn: db.Connection, decision_ids: Sequence[int], act_id: int) -> None:
    """Restore retired or superseded decisions to active under `act_id` and record `act_row(change='restored')`."""
    db.require_transaction(conn, "restore")
    if not decision_ids:
        return
    conn.execute(
        "UPDATE decision SET retired_by = NULL, superseded_by = NULL, active = TRUE WHERE id = ANY(%s)",
        (list(decision_ids),),
    )
    for did in decision_ids:
        _log_act_row(conn, act_id, int(did), "restored")


def act_rows(conn: db.Connection, act_id: int, change: str) -> list[int]:
    """Return decision ids logged under `act_id` with `change` (`wrote`/`retired`/`restored`), ordered by id."""
    return [
        int(r[0])
        for r in conn.execute(
            "SELECT decision FROM act_row WHERE act = %s AND change = %s ORDER BY decision",
            (act_id, change),
        )
    ]


def acts_of(conn: db.Connection, decision_ids: Sequence[int]) -> dict[int, list[str]]:
    """Return `{decision_id: ["<act> <change>", ...]}` ordered by act id for `decision_ids`."""
    if not decision_ids:
        return {}
    out: dict[int, list[str]] = {}
    for did, act_id, change in conn.execute(
        "SELECT decision, act, change FROM act_row WHERE decision = ANY(%s) ORDER BY decision, act, change",
        (list(decision_ids),),
    ):
        out.setdefault(int(did), []).append(f"{act_id} {change}")
    return out


def history(conn: db.Connection, series_keys: Sequence[str] = ()) -> tuple[list[DecisionRow], dict[int, list[str]]]:
    """Return `(rows, acts_by_decision)` for all decisions (active and inactive), optionally filtered by series."""
    if not series_keys:
        raw_rows = conn.execute(
            sql.SQL("SELECT {} FROM decision ORDER BY id").format(sql.SQL(_DECISION_COLS))
        ).fetchall()
    else:
        raw_rows = conn.execute(
            sql.SQL("SELECT {} FROM decision WHERE series_key = ANY(%s) ORDER BY id").format(sql.SQL(_DECISION_COLS)),
            (list(series_keys),),
        ).fetchall()
    rows = [_row_from_db(r) for r in raw_rows]
    return rows, acts_of(conn, [r.id for r in rows])


def unknown_series(conn: db.Connection, series_keys: Sequence[str]) -> list[str]:
    """Return series keys not present on any `series.rules_key`, sorted."""
    if not series_keys:
        return []
    known = {
        str(r[0])
        for r in conn.execute(
            "SELECT rules_key FROM series WHERE rules_key = ANY(%s)",
            (list(series_keys),),
        )
    }
    return sorted(set(series_keys) - known)


def ml_retired_matching(conn: db.Connection, series_key: str, sig: images.Signature) -> bool:
    """Return True if a retired `ml` decision of `series_key` matches `sig` (an undone ML act stays undone)."""
    if images.unsignable(sig):
        return False
    rows = conn.execute(
        """SELECT k.key_value FROM decision d
        JOIN decision_key k ON k.decision_id = d.id AND k.series_key = d.series_key AND k.active = d.active
        WHERE d.series_key = %s AND d.determiner = %s AND d.retired_by IS NOT NULL
          AND k.key_kind = 'signature'""",
        (series_key, ML),
    )
    return any(
        not images.unsignable(stored := images.sig_from_str(str(r[0]))) and images.matches(stored, sig) for r in rows
    )


def search_templates(conn: db.Connection, series_key: str, copy: str | None = None) -> dict[str, SearchTemplate]:
    """Return active `found_by='search'` templates for `series_key` keyed by `template_id`, in decision order.

    copy: a replacement copy, which only the templates learned on it apply to; None: all of them.

    Builds an `Index` of this series' template decisions alone; `index` reads every series' decisions.
    """
    rows = conn.execute(
        sql.SQL("""SELECT d.*, k.key_value
            FROM (SELECT {} FROM decision WHERE series_key = %s AND active) d
            JOIN decision_key k ON k.decision_id = d.id AND k.series_key = d.series_key
                AND k.key_kind = 'template' AND k.active
            ORDER BY d.id, k.key_value""").format(sql.SQL(_DECISION_COLS)),
        (series_key,),
    ).fetchall()
    key_rows = [(int(r["id"]), "template", str(r["key_value"]), None) for r in rows]
    return index_of(map(_row_from_db, rows), key_rows).search_templates(series_key, copy)


class EmbeddingBank(NamedTuple):
    """Active non-ML signature decision embeddings of 1 CLIP model (its file's sha256), cached per process."""

    matrix: NDArray[np.float32]  # shape (N, D), L2-normalized float32
    y: NDArray[np.int8]  # 1 junk, 0 content
    series: NDArray[np.object_]  # each row's series key
    codes: NDArray[np.int64]  # each row's series as an integer (code_of)
    code_of: dict[str, int]  # series key -> its code
    ids: NDArray[np.int64]  # each row's decision.id (for semantic trigger citations)


def series_codes(series: NDArray[np.object_]) -> tuple[NDArray[np.int64], dict[str, int]]:
    """Return each series key as an integer, equal for equal keys, and the key -> code map."""
    code_of: dict[str, int] = {}
    codes = np.array([code_of.setdefault(str(s), len(code_of)) for s in series.tolist()], dtype=np.int64)
    return codes, code_of


type EmbeddingVersion = tuple[str, str, int, str, int | None, int | None]

_EMB_VERSION_SQL = sql.SQL("""SELECT
    (SELECT value FROM meta WHERE key = 'database_id'),
    (SELECT count(*) FROM embedding WHERE model_sha = %s),
    (SELECT coalesce(max(images), '') FROM embedding WHERE model_sha = %s),
    (SELECT max(id) FROM decision WHERE determiner <> %s),
    (SELECT r.act FROM act_row r JOIN decision d ON d.id = r.decision
        WHERE d.determiner <> %s ORDER BY r.act DESC LIMIT 1)""")
_emb_cached: list[tuple[EmbeddingVersion, EmbeddingBank]] = []


def _emb_version(conn: db.Connection, model_sha: str) -> EmbeddingVersion:
    db_id, count, max_img, dec_id, act_id = db.one_row(conn, _EMB_VERSION_SQL, (model_sha, model_sha, ML, ML))
    return (
        str(db_id),
        model_sha,
        int(count),
        str(max_img),
        None if dec_id is None else int(dec_id),
        None if act_id is None else int(act_id),
    )


def _sig_matches(a: str, b: str) -> bool:
    try:
        sa, sb = images.sig_from_str(a), images.sig_from_str(b)
    except ValueError:
        return False
    return not images.unsignable(sa) and not images.unsignable(sb) and images.matches(sa, sb)


def _tpl_matches(a: str, b: str) -> bool:
    try:
        return bool(marks.same_variant(marks.Template.from_key(a), marks.Template.from_key(b)))
    except (ValueError, OSError):
        return False


def keys_match(key_kind: str, a: str, b: str) -> bool:
    """Return whether 2 keys of 1 kind are equal or near."""
    if a == b:
        return True
    if key_kind == "signature":
        return _sig_matches(a, b)
    if key_kind == "wording":
        return keys.wording_matches(a, b)
    if key_kind == "template":
        return _tpl_matches(a, b)
    return False


# SQL fragment matching active non-ML signature-keyed `content`/`junk` decisions eligible for embeddings.
# Table alias must be `d`; placeholder order is `(ML, NO_TRAIN)`.
EMBEDDABLE_DECISION_SQL = """d.active
  AND d.determiner <> %s
  AND d.nature IN ('content', 'junk')
  AND EXISTS (
      SELECT 1 FROM decision_key k
      WHERE k.decision_id = d.id AND k.series_key = d.series_key
        AND k.active AND k.key_kind = 'signature'
  )
  AND NOT EXISTS (
      SELECT 1 FROM decision m
      WHERE m.images = d.images AND m.active AND %s = ANY(m.tags)
  )"""


def _read_embeddings(conn: db.Connection, model_sha: str, *, keep: bool) -> EmbeddingBank:
    now = _emb_version(conn, model_sha)
    if _emb_cached and _emb_cached[0][0] == now:
        return _emb_cached[0][1]
    rows = conn.execute(
        sql.SQL(
            """SELECT d.id, e.embedding, d.nature, d.series_key
            FROM embedding e
            JOIN decision d ON d.images = e.images
            WHERE e.model_sha = %s
              AND {}
            ORDER BY d.id"""
        ).format(sql.SQL(EMBEDDABLE_DECISION_SQL)),
        (model_sha, ML, NO_TRAIN),
    ).fetchall()
    if rows:
        vecs = [np.frombuffer(bytes(r[1]), dtype=np.float16).astype(np.float32) for r in rows]
        matrix = np.vstack(vecs)
        y = np.array([1 if r[2] == "junk" else 0 for r in rows], dtype=np.int8)
        series = np.array([str(r[3]) for r in rows], dtype=object)
        ids = np.array([int(r[0]) for r in rows], dtype=np.int64)
    else:
        matrix = np.zeros((0, 0), dtype=np.float32)
        y = np.zeros(0, dtype=np.int8)
        series = np.zeros(0, dtype=object)
        ids = np.zeros(0, dtype=np.int64)
    built = EmbeddingBank(matrix, y, series, *series_codes(series), ids)
    if keep:
        _emb_cached[:] = [(now, built)]
    return built


def embeddings(conn: db.Connection, model_sha: str) -> EmbeddingBank:
    """Return active non-ML signature-keyed decision embeddings (`content`/`junk` only, never `contains junk`).

    The `EXISTS` clause excludes template-only decisions from the signature embedding bank.
    """
    if db.in_transaction(conn):
        return _read_embeddings(conn, model_sha, keep=False)
    with db.snapshot(conn):
        return _read_embeddings(conn, model_sha, keep=True)
