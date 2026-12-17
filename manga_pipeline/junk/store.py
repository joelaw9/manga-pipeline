"""The junk decision store (SPEC "Junk decisions", decisions): lookup, the near rule and the 1 upsert.

Lookup of the decisions that apply to a series, the near rule, and the 1 upsert every writer uses (import, the
baseline's record rows, `junk decide`).

A series key is the series' rules key (series.rules_key: the name of the first folder it had); GLOBAL ('') marks a
decision of every series. A key is a unit's signature text (images.sig_to_str), for a frame frames.key_text, for a logo
marks.Template.key_text.

An unsignable key (a signature whose every tile is within Hamming 6 of a uniform image's) would match any blank or flat
rows: a unit with one matches no decision, stored decisions on one are ignored, and no decision is written on one.

Other series agree on a unit when 2 or more of them (AGREE_SERIES) hold active decisions of the kinds that act on it
that match it, all of 1 verdict (SPEC "Junk decisions", decisions): Decisions.decide returns a stand-in row for it
(decider AGREEMENT, an agreeing row's chain less its edge versions, the agreeing ids in `agreeing`, this series in
`agreed_in`), never written.

Every lookup reads the store index (index): every active decision, each key parsed, cached for the process under the
store's version (database id, largest decision id, largest act id, the open candidates Claude was unsure of) and
read again when the version moves. Every writer moves it: a decision is inserted (a new id), or retired or restored by
an act (a new act id); write transactions never overlap (db.transaction). A script or schema step that changes
junk_decision rows without a new id or act runs while no part runs (lock.IDLE exclusive), or a running process keeps
its old index. The 1 exception: the reviewed tag is written in place, without a new id or act, while parts run; no
version-cached reader (index, embeddings) reads it, and a reader that comes to need it adds a term to its version.

A decision carries a set of tags (TAGS, SPEC "Junk decisions", decisions): facts about how it was made or may be used.
"""

import functools
import hashlib
import itertools
import logging
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import NamedTuple, NotRequired, TypedDict, TypeIs

import numpy as np
from numpy.typing import NDArray

from manga_pipeline import db, images
from manga_pipeline.db import sql
from manga_pipeline.junk import badges, chains, frames, marks

log = logging.getLogger(__name__)

GLOBAL = ""
KINDS = ("block", "probe", "piece", "page", "band", "frame", "logo", "cut", "badge")  # cut: junk.chains; badge: badges
UNMIXED_KINDS = (
    "frame",
    "logo",
    "cut",
    "badge",
)  # kinds that take no mixed mark: no 1 cut takes a watermark over many pages
# A unit's kind -> the kinds of the decisions that decide it (the bulk converter's junk.UNIT_KINDS).
DECIDING: dict[str, tuple[str, ...]] = {
    "block": ("block", "probe"),
    "probe": ("block", "probe"),
    "piece": ("piece",),
    "page": ("page",),
    "band": ("band",),
    "frame": ("frame",),
    "logo": ("logo",),
}
# A unit's kind -> the kinds of other series' decisions checked for cross-series agreement (and opt-out in own series).
AGREE_KINDS: dict[str, tuple[str, ...]] = {
    **DECIDING,
    "band": ("band", "block", "probe"),
    "piece": ("piece", "block", "probe"),
}
SIGNATURE_KINDS = ("block", "probe", "piece", "page", "band")  # keyed by an image signature
NEAR_KINDS = ("block", "band", "probe")  # the junk decisions the near rule compares against
# The index's aspect bins (log scale): at least as wide as the largest aspect ratio the live rule or the near rule
# accepts (aspects within tolerance t of the larger differ by a ratio of at most 1 / (1 - t)), with a margin, so 2
# aspects either rule compares lie in 1 bin or 2 adjacent ones: a query reads its own bin and both neighbours.
ASPECT_BIN_MARGIN = 1.05
ASPECT_BIN = ASPECT_BIN_MARGIN * -math.log(1 - max(images.ASPECT_TOLERANCE, images.NEAR_ASPECT_TOLERANCE))
# rows_matching tests a signature key's binned rows 1 by 1 up to this many, else uses the kind's table: on the live
# store (2026-12-16) a binned row costs ~0.4 us and a table lookup ~30-80 us, even at 10 rows.
BIN_SCAN_MAX = 64
DECIDERS = ("import", "claude", "human", "ml")
ML = "ml"  # local ML auto-junk decider (series-scoped only; never agrees, never enters kNN bank)
AGREEMENT = "agreement"  # the decider of a stand-in row: other series' agreement decides (Decisions.decide)
AGREE_SERIES = 2  # how many other series must agree by default (plan phase-10-6 D5)
PAGE_AGREE_JUNK_SERIES = 1  # page junk agrees from 1 other series (Exp 1: 57/57 = 100%)
BAND_SINGLE_SERIES_THRESHOLD = 0  # band junk agrees from 1 other series at Hamming 0 (Exp 1: 33/33 = 100%)
PIECE_AGREE_THRESHOLD = 2  # piece junk agrees from >=2 other series at Hamming <= 2 (Phase 0: 302/303 = 99.67%)
AGREED_JUNK_ONLY = ("frame", "logo", "piece")  # unit kinds agreement decides only to junk (no agreed keep)
# An active decision decides units; a superseded or retired one is history (SPEC "Junk decisions", decisions).
ACTIVE = sql.SQL("superseded_by IS NULL AND retired_by IS NULL")
# A decision's tags, in the order a row stores them: no-train (its image is out of ML training and the embedding bank;
# set by junk no-train, carried by every act and supersede), reviewed (a person checked its verdict; written in place,
# carried by an act's exact copy and by a supersede of the same verdict), blanked (a series keep whose unit's mark a
# badge of its series blanks; set by junk blanked, carried as reviewed is; no effect on training).
NO_TRAIN = "no-train"
REVIEWED = "reviewed"
BLANKED = "blanked"
TAGS = (NO_TRAIN, REVIEWED, BLANKED)
SAME_VERDICT_TAGS = (REVIEWED, BLANKED)  # tags a supersede carries only when it keeps the verdict


def tagged(tags: Iterable[str], tag: str, *, on: bool) -> list[str]:
    """Return tags with tag set (on) or removed, in TAGS order."""
    wanted = (set(tags) | {tag}) if on else (set(tags) - {tag})
    return [t for t in TAGS if t in wanted]


def trains(alias: str) -> sql.Composable:
    """Return the condition that the image of the junk_decision row aliased `alias` may train (SPEC "Junk decisions").

    An image an active decision with the no-train tag names is out of ML training and the embedding bank, whatever
    other decisions name it; the 1 owner of that rule.
    """
    return sql.SQL(
        "NOT EXISTS (SELECT 1 FROM junk_decision m WHERE m.images = {a}.images AND {t} = ANY(m.tags)"
        " AND m.superseded_by IS NULL AND m.retired_by IS NULL)"
    ).format(a=sql.Identifier(alias), t=sql.Literal(NO_TRAIN))


def badge_id(key: str) -> str:
    """Return a badge decision's id: the md5 of its key text, as a scan's badge search names it (junk_scan.badges)."""
    return hashlib.md5(key.encode(), usedforsecurity=False).hexdigest()


def is_active(row: db.Row) -> bool:
    """Return whether a decision row is active (ACTIVE, for a row read already)."""
    return row["superseded_by"] is None and row["retired_by"] is None


type ParsedKey = images.Signature | frames.Frame | marks.Template  # a key's text parsed for its kind (parse_key)
type DecideUnit = Callable[[str, str], db.Row | None]  # (kind, key text) -> the deciding junk_decision row, or None


class Decision(TypedDict):
    """A junk decision as upsert writes it: its series key, kind, key text, verdict, decider, time and source.

    A block or probe junk decision may carry its card's extent (chain), a cut decision carries its chain and may carry
    credit (junk.chains). The bundle mark (default unset): a keep so marked protects no gap (Decisions.judged_keep).
    """

    series_key: str
    kind: str
    key: str
    verdict: str
    decider: str
    decided_at: str
    source: str | None
    images: NotRequired[str | None]  # the candidate folder of a decision made from a candidate
    chain: NotRequired[str | None]  # canonical chain text (junk.chains), None for none
    credit: NotRequired[bool]  # a cut decision whose tail ranges are tail bands
    bundle: NotRequired[bool]  # the bundle mark: made on a member of a many-piece rest-of-card bundle (W5)
    tags: NotRequired[list[str]]  # its tags (TAGS), in TAGS order; default none
    mixed_note: NotRequired[str | None]  # the mixed mark's note: its unit's junk part is to be cut out (None: none)


def series_key(series: db.Row) -> str:
    """Return the series key of a series row: its rules key, which a later folder does not change."""
    if not series["rules_key"]:
        msg = f"series {series['id']} has no folder yet: it has no series key"
        raise ValueError(msg)
    return series["rules_key"]


def unsignable(kind: str, text: str) -> bool:
    """Whether the key text of a unit of `kind` is an unsignable signature."""
    return kind in SIGNATURE_KINDS and images.unsignable(images.sig_from_str(text))


def parse_key(kind: str, text: str) -> ParsedKey:
    """Return a decision key's text parsed for kind: a frame, a logo template, else a signature.

    A badge's key is no unit's (ValueError): it is looked up whole (Decisions.badges).
    """
    if kind == "badge":
        msg = "a badge decision's key matches no unit: it is looked up whole (Decisions.badges)"
        raise ValueError(msg)
    if kind == "frame":
        return frames.from_key(text)
    if kind == "logo":
        return marks.Template.from_key(text)
    return images.sig_from_str(text)


def matches(stored: ParsedKey, unit: ParsedKey) -> bool | np.bool_:
    """Whether a unit's parsed key matches a stored one (a logo's match is not symmetric: stored first).

    A key's kind is its parsed type (parse_key): a frame, a logo template or a signature; keys of 2 kinds never match.
    """
    if isinstance(stored, frames.Frame):
        return isinstance(unit, frames.Frame) and frames.matches(stored, unit)
    if isinstance(stored, marks.Template):
        return isinstance(unit, marks.Template) and marks.same_variant(stored, unit)
    return is_signature(unit) and images.matches(stored, unit)


def is_signature(key: ParsedKey) -> TypeIs[images.Signature]:
    """Return whether a parsed key is an image signature: not a frame's, not a logo template."""
    return not isinstance(key, (frames.Frame, marks.Template))


def agreeing(row: db.Row) -> tuple[int, ...]:
    """Return the ids of the decisions whose agreement a deciding row stands in for, sorted; () for a stored row."""
    return row["agreeing"] if row["decider"] == AGREEMENT else ()


def _tier(row: db.Row) -> int:
    """Return a row's tier in lookup order, from the row alone: its scope (a stand-in's is agreement) and verdict."""
    keep = row["verdict"] == "keep"
    if row["decider"] == AGREEMENT:
        return 3 if keep else 4
    if row["series_key"] == GLOBAL:
        return 2 if keep else 5
    return 0 if keep else 1


def _decider_rank(decider: str) -> int:
    """Rank deciders within 1 tier: pipeline human/claude (0), import (1), ml (2)."""
    if decider == ML:
        return 2
    return 1 if decider == "import" else 0


def in_lookup_order(rows: Iterable[db.Row]) -> list[db.Row]:
    """Return decision rows in lookup order.

    The series' keeps, its junk, global keeps, the agreed keeps of other series, their agreed junk, global junk (a
    stand-in row is agreed, any other row the series' unless global); within each, the pipeline's decisions (claude,
    human) before the imported ones, then ml, then newest first. Keeps go first because matching is not transitive: a
    unit within reach of a kept and a junk key stays kept, whichever is newer and whoever made it. Equal rows keep
    their given order.
    """
    newest = sorted(rows, key=lambda r: r["decided_at"], reverse=True)
    return sorted(newest, key=lambda r: (_tier(r), _decider_rank(r["decider"])))


type Keyed = tuple[db.Row, ParsedKey]  # a decision row and its key parsed (parse_key)
type Version = tuple[str, int | None, int | None, str]  # database id, max decision id, max act id, unsure candidate ids


class _Binned(NamedTuple):
    """A signature decision as the index bins it: its row, signature, series key and verdict (each read once)."""

    row: db.Row
    sig: images.Signature
    series_key: str
    verdict: str


def _aspect_bin(aspect: float) -> int:
    return math.floor(math.log(aspect) / ASPECT_BIN)


def _ordered(rows: list[Keyed]) -> list[Keyed]:
    """Return keyed rows in lookup order (in_lookup_order)."""
    parsed = {id(row): key for row, key in rows}
    return [(row, parsed[id(row)]) for row in in_lookup_order(row for row, _ in rows)]


class _Table:
    """1 list of keyed rows as arrays, for decide: which rows match a unit's key, in the list's order.

    Kind, `ml` and keep masks (each built on first use); the signature rows by tile count, sorted by aspect (the
    live rule's aspect window is 1 slice); the frame rows as 1 uint8 matrix with its block sums; the logo rows as they
    are.
    """

    def __init__(self, rows: Sequence[Keyed]) -> None:
        """Build the arrays of rows (each key a signature, frame or logo template)."""
        self.rows = rows
        self._kinds: dict[tuple[str, ...], NDArray[np.bool_]] = {}
        sigs: dict[int, tuple[list[int], list[tuple[int, ...]], list[float]]] = {}
        framed: list[tuple[int, frames.Frame]] = []
        self._logos: list[tuple[int, marks.Template]] = []
        for i, (_, key) in enumerate(rows):
            if isinstance(key, frames.Frame):
                framed.append((i, key))
            elif isinstance(key, marks.Template):
                self._logos.append((i, key))
            else:
                tiles, aspect = key
                at, all_tiles, aspects = sigs.setdefault(len(tiles), ([], [], []))
                at.append(i)
                all_tiles.append(tiles)
                aspects.append(aspect)
        self._sigs: dict[int, tuple[NDArray[np.intp], NDArray[np.uint64], NDArray[np.float64]]] = {}
        for n, (at, all_tiles, aspects) in sigs.items():
            by_aspect = np.array(aspects, dtype=np.float64)
            order = np.argsort(by_aspect, kind="stable")
            tile_rows = np.array(all_tiles, dtype=np.uint64).reshape(len(at), n)
            self._sigs[n] = (np.array(at, dtype=np.intp)[order], tile_rows[order], by_aspect[order])
        self._frames = None
        if framed:
            vecs = np.stack([f.vec for _, f in framed])
            aspects_f = np.array([f.aspect for _, f in framed], dtype=np.float64)
            self._frames = (np.array([i for i, _ in framed], dtype=np.intp), vecs, frames.block_sums(vecs), aspects_f)

    @functools.cached_property
    def ml(self) -> NDArray[np.bool_]:
        """Return which rows are `ml` decisions (built on first use: an agreement table never reads it)."""
        return np.array([r["decider"] == ML for r, _ in self.rows], dtype=np.bool_)

    @functools.cached_property
    def keep(self) -> NDArray[np.bool_]:
        """Return which rows are keeps (built on first use)."""
        return np.array([r["verdict"] == "keep" for r, _ in self.rows], dtype=np.bool_)

    def of_kinds(self, kinds: tuple[str, ...]) -> NDArray[np.bool_]:
        """Return which rows are of these kinds (built once per kinds)."""
        if kinds not in self._kinds:
            self._kinds[kinds] = np.array([r["kind"] in kinds for r, _ in self.rows], dtype=np.bool_)
        return self._kinds[kinds]

    def match(self, key: ParsedKey) -> NDArray[np.bool_]:
        """Return which rows match a unit's parsed key (matches(stored, key), row by row)."""
        out = np.zeros(len(self.rows), dtype=np.bool_)
        if isinstance(key, frames.Frame):
            if self._frames is not None:
                at, vecs, sums, aspects = self._frames
                out[at] = frames.matches_many(vecs, sums, aspects, key)
        elif isinstance(key, marks.Template):
            for i, stored in self._logos:
                out[i] = marks.same_variant(stored, key)
        elif len(key[0]) in self._sigs:
            at, tiles, aspects = self._sigs[len(key[0])]
            # a superset of the aspects within ASPECT_TOLERANCE of key's (b within t of max(a, b): a(1-t) <= b <=
            # a/(1-t)), widened against rounding; matches_many decides inside it
            t, a = images.ASPECT_TOLERANCE, key[1]
            lo = int(np.searchsorted(aspects, a * (1 - t) / (1 + 1e-9), side="left"))
            hi = int(np.searchsorted(aspects, a / (1 - t) * (1 + 1e-9), side="right"))
            out[at[lo:hi]] = images.matches_many(tiles[lo:hi], aspects[lo:hi], key)
        return out

    def first(self, mask: NDArray[np.bool_]) -> db.Row | None:
        """Return the first row mask selects, else None."""
        if not self.rows:
            return None
        i = int(mask.argmax())
        return self.rows[i][0] if mask[i] else None

    def selected(self, mask: NDArray[np.bool_]) -> list[db.Row]:
        """Return the rows mask selects, in order."""
        return [self.rows[i][0] for i in np.flatnonzero(mask).tolist()]


class Index:
    """Every active decision, each key parsed (index_of): what every Decisions is built from.

    Per series key (GLOBAL included): its rows but cuts, and its cut rows apart, oldest first; the signature rows
    (SIGNATURE_KINDS) binned by (kind, tile count, aspect bin) for the near rule; decide's tables (_Table), each built
    on its first use: per series key its rows in lookup order, the global keeps and junk, and per kind every row of
    it (rows_matching).
    """

    def __init__(self, rows: Iterable[db.Row], unsure: Iterable[db.Row] = ()) -> None:
        """File active decision rows and unsure candidates, each key parsed."""
        self._own: dict[str, list[Keyed]] = {}
        self._cuts: dict[str, list[db.Row]] = {}
        self._badges: dict[str, dict[str, tuple[db.Row, badges.Badge]]] = {}
        self._bins: dict[tuple[str, int, int], list[_Binned]] = {}
        self._ordered: dict[str, list[Keyed]] = {}
        self._by_kind: dict[str, list[Keyed]] = {}
        self._tables: dict[str, _Table] = {}
        self._kind_tables: dict[str, _Table] = {}
        self._globals: tuple[list[Keyed], list[Keyed], _Table, _Table] | None = None
        self._unsure: dict[str, list[tuple[str, ParsedKey]]] = {}
        for row in sorted(rows, key=lambda r: r["id"], reverse=True):  # newest id first: lookup order's tie order
            if row["kind"] == "badge":  # looked up by its exact key alone (badges)
                self._badges.setdefault(row["series_key"], {})[badge_id(row["key"])] = (
                    row,
                    badges.Badge.from_key(row["key"]),
                )
                continue
            key = parse_key(row["kind"], row["key"])
            if row["kind"] == "cut":
                self._cuts.setdefault(row["series_key"], []).append(row)
                continue
            if row["kind"] in SIGNATURE_KINDS and is_signature(key):
                if images.unsignable(key):
                    continue
                tiles, aspect = key
                entry = _Binned(row, key, row["series_key"], row["verdict"])
                self._bins.setdefault((row["kind"], len(tiles), _aspect_bin(aspect)), []).append(entry)
            self._own.setdefault(row["series_key"], []).append((row, key))
            self._by_kind.setdefault(row["kind"], []).append((row, key))
        for cut_rows in self._cuts.values():
            cut_rows.sort(key=lambda r: (r["decided_at"], r["id"]))
        for row in unsure:
            parsed = parse_key(row["kind"], row["key"])
            if row["kind"] in SIGNATURE_KINDS and is_signature(parsed) and images.unsignable(parsed):
                continue
            self._unsure.setdefault(row["series_key"], []).append((row["kind"], parsed))

    def unsure(self, key: str) -> list[tuple[str, ParsedKey]]:
        """Return (kind, parsed key) of unsure candidates in series key `key`."""
        return self._unsure.get(key, [])

    def ordered(self, key: str) -> list[Keyed]:
        """Return the rows but cuts of series key `key` alone, in lookup order (built once per key).

        Every series row ranks before every global row (in_lookup_order), so a series' lookup is its rows, then the
        global ones.
        """
        if key not in self._ordered:
            self._ordered[key] = _ordered(self._own.get(key, []))
        return self._ordered[key]

    def cuts(self, key: str) -> list[db.Row]:
        """Return the active cut decisions of series key `key`, oldest first (decided_at, then id)."""
        return self._cuts.get(key, [])

    def badges(self, key: str) -> dict[str, tuple[db.Row, badges.Badge]]:
        """Return the active badge decisions of series key `key` by their badge_id, each with its badge."""
        return self._badges.get(key, {})

    def binned(self, kinds: Iterable[str], tiles: int, aspect: float) -> list[_Binned]:
        """Return the signature rows of these kinds with `tiles` tiles in aspect's bin and its 2 neighbours."""
        b = _aspect_bin(aspect)
        return [e for kind in kinds for n in (b - 1, b, b + 1) for e in self._bins.get((kind, tiles, n), [])]

    def table(self, key: str) -> _Table:
        """Return the table of series key `key`'s rows in lookup order (ordered)."""
        if key not in self._tables:
            self._tables[key] = _Table(self.ordered(key))
        return self._tables[key]

    def globals(self) -> tuple[list[Keyed], list[Keyed], _Table, _Table]:
        """Return the global keeps and the global junk in lookup order, and their tables."""
        if self._globals is None:
            found = self.ordered(GLOBAL)
            keep = [x for x in found if x[0]["verdict"] == "keep"]
            junk = [x for x in found if x[0]["verdict"] != "keep"]
            self._globals = keep, junk, _Table(keep), _Table(junk)
        return self._globals

    def rows_matching(self, kinds: Iterable[str], key: ParsedKey) -> list[db.Row]:
        """Return the rows of these kinds of every series, global and `ml` ones too, that match a unit's parsed key.

        Kind by kind, each newest id first; no cut row (cuts are not looked up by key).
        """
        found: list[db.Row] = []
        for kind in kinds:
            found += self._kind_matching(kind, key)
        return found

    def _kind_matching(self, kind: str, key: ParsedKey) -> list[db.Row]:
        """Return the rows of 1 kind that match a unit's parsed key, newest id first.

        A signature key's binned rows, when at most BIN_SCAN_MAX, are tested 1 by 1, else the kind's table answers:
        the same rows, as the bins hold every signable row of a signature kind and span the live rule's aspect window.
        """
        if is_signature(key):
            tiles, aspect = key
            b = _aspect_bin(aspect)
            bins = [self._bins.get((kind, len(tiles), n), []) for n in (b - 1, b, b + 1)]
            if sum(map(len, bins)) <= BIN_SCAN_MAX:
                hits = [e.row for entries in bins for e in entries if images.matches(e.sig, key)]
                return sorted(hits, key=lambda r: r["id"], reverse=True)
        if kind not in self._kind_tables:
            self._kind_tables[kind] = _Table(self._by_kind.get(kind, []))
        tab = self._kind_tables[kind]
        return tab.selected(tab.match(key))

    def agreeing_rows(self, kinds: Iterable[str], key: ParsedKey) -> list[db.Row]:
        """Return the rows of these kinds of every series, but global and `ml` rows, that match a unit's parsed key."""
        return [r for r in self.rows_matching(kinds, key) if r["series_key"] != GLOBAL and r["decider"] != ML]


def index_of(rows: Iterable[db.Row], unsure: Iterable[db.Row] = ()) -> Index:
    """Return the index of active decision rows (and unsure candidates), a pure function of them.

    The name the plan's oracle replay builds 1 index per series with (plan phase-10-6, step 2).
    """
    return Index(rows, unsure)


VERSION = sql.SQL("""SELECT (SELECT value FROM meta WHERE key = 'database_id'), (SELECT max(id) FROM junk_decision),
    (SELECT max(id) FROM junk_act),
    (SELECT coalesce(string_agg(id::text, ',' ORDER BY id), '') FROM junk_candidate
        WHERE verdict = 'unsure' AND closed_at IS NULL)""")
_cached: list[tuple[Version, Index]] = []  # the process's store index under its version (index), at most 1: read
# outside any transaction, so it names committed rows only


def version(conn: db.Connection) -> Version:
    """Return the store's version: database id, largest decision id, largest act id, and sorted unsure candidate ids."""
    db_id, decision, act, unsure = db.one_row(conn, VERSION)
    return db_id, decision, act, unsure


def index(conn: db.Connection) -> Index:
    """Return the store index, read again only when the store's version moved since this process last read it.

    Outside a transaction the version and the rows are read in a repeatable-read transaction of its own, so the version
    names exactly the rows read, and the index is cached. Inside the caller's transaction both are read on it (the
    caller writes under the write lock or reads 1 snapshot, and sees its own writes), and nothing is cached: within 1
    act a retirement or a restoration after a read moves no id, so rows read mid-transaction are not the version's,
    and a rolled-back transaction's rows were never committed. There the cached index is used only when the version is
    the cached one: the transaction has then written no decision and no act, and sees those committed rows.
    """
    if db.in_transaction(conn):
        return _read(conn, keep=False)
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        return _read(conn, keep=True)


def _read(conn: db.Connection, *, keep: bool) -> Index:
    """Return the index of the rows conn sees: the cached one at its version, else built (and cached when keep)."""
    now = version(conn)
    if _cached and _cached[0][0] == now:
        return _cached[0][1]
    built = index_of(
        conn.execute(sql.SQL("SELECT * FROM junk_decision WHERE {}").format(ACTIVE)).fetchall(),
        conn.execute(
            "SELECT series_key, kind, key FROM junk_candidate WHERE verdict = 'unsure' AND closed_at IS NULL"
        ).fetchall(),
    )
    if keep:
        _cached[:] = [(now, built)]
    return built


type EmbeddingVersion = tuple[str, str, int, str, int | None, int | None]


class EmbeddingBank(NamedTuple):
    """Active non-ML decision embeddings of 1 CLIP model (its file's sha256), cached per process."""

    matrix: NDArray[np.float32]  # shape (N, D), L2-normalized float32
    y: NDArray[np.int8]  # 1 junk, 0 keep
    series: NDArray[np.object_]  # each row's series key
    codes: NDArray[np.int64]  # each row's series as an integer (code_of)
    code_of: dict[str, int]  # series key -> its code
    ids: NDArray[np.int64]  # each row's junk_decision.id (for semantic trigger citations)


_EMB_VERSION = sql.SQL("""SELECT (SELECT value FROM meta WHERE key = 'database_id'),
    (SELECT count(*) FROM junk_decision_embedding WHERE clip_sha256 = %s),
    (SELECT coalesce(max(images), '') FROM junk_decision_embedding WHERE clip_sha256 = %s),
    (SELECT max(id) FROM junk_decision WHERE decider <> %s),
    (SELECT r.act FROM junk_act_row r JOIN junk_decision d ON d.id = r.decision
        WHERE d.decider <> %s ORDER BY r.act DESC LIMIT 1)""")
_emb_cached: list[tuple[EmbeddingVersion, EmbeddingBank]] = []


def _emb_version(conn: db.Connection, clip_sha256: str) -> EmbeddingVersion:
    db_id, count, max_img, dec_id, act_id = db.one_row(conn, _EMB_VERSION, (clip_sha256, clip_sha256, ML, ML))
    return db_id, clip_sha256, int(count), str(max_img), dec_id, act_id


def _read_embeddings(conn: db.Connection, clip_sha256: str, *, keep: bool) -> EmbeddingBank:
    now = _emb_version(conn, clip_sha256)
    if _emb_cached and _emb_cached[0][0] == now:
        return _emb_cached[0][1]
    was_cached = bool(_emb_cached)
    rows = conn.execute(
        sql.SQL("""SELECT d.id, e.embedding, d.verdict, d.series_key
            FROM junk_decision_embedding e
            JOIN junk_decision d ON d.images = e.images
            WHERE e.clip_sha256 = %s AND d.superseded_by IS NULL AND d.retired_by IS NULL
              AND d.decider <> %s AND d.kind = ANY(%s) AND {}""").format(trains("d")),
        (clip_sha256, ML, list(SIGNATURE_KINDS)),
    ).fetchall()
    rows.sort(key=lambda r: int(r[0]))
    if rows:
        vecs = [np.frombuffer(bytes(r[1]), dtype=np.float16).astype(np.float32) for r in rows]
        matrix = np.vstack(vecs)
        y = np.array([1 if r[2] == "junk" else 0 for r in rows], dtype=np.int8)
        series = np.array([str(r[3]) for r in rows], dtype=object)
        ids = np.array([int(r[0]) for r in rows], dtype=np.int64)
    else:
        matrix = np.zeros((0, 0), dtype=np.float32)
        y, series = np.zeros(0, dtype=np.int8), np.zeros(0, dtype=object)
        ids = np.zeros(0, dtype=np.int64)
    built = EmbeddingBank(matrix, y, series, *series_codes(series), ids)
    if keep:
        _emb_cached[:] = [(now, built)]
    log.info(
        "junk embedding bank %s: %d row(s) (clip %s)",
        "reloaded" if was_cached else "loaded",
        len(rows),
        clip_sha256[:12],
    )
    return built


def series_codes(series: NDArray[np.object_]) -> tuple[NDArray[np.int64], dict[str, int]]:
    """Return each series key as an integer, equal for equal keys, and the key -> code map."""
    code_of: dict[str, int] = {}
    codes = np.array([code_of.setdefault(str(s), len(code_of)) for s in series.tolist()], dtype=np.int64)
    return codes, code_of


def embeddings(conn: db.Connection, clip_sha256: str) -> EmbeddingBank:
    """Return active non-ML decision embeddings of a CLIP model, cached under its own version tuple."""
    if db.in_transaction(conn):
        return _read_embeddings(conn, clip_sha256, keep=False)
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        return _read_embeddings(conn, clip_sha256, keep=True)


def by_series(conn: db.Connection) -> Callable[[str], "Decisions"]:
    """Return a lookup of series key -> its Decisions, all over 1 read of the store index (for loops over many)."""
    idx = index(conn)

    def get(key: str) -> Decisions:
        return Decisions.of_rows(idx, key, [])

    return get


def decisions_of(conn: db.Connection, keys: Iterable[str]) -> Callable[[str], "Decisions"]:
    """Return a lookup of series key -> its Decisions for these keys, each built now over 1 read of the store index."""
    idx = index(conn)
    cache = {k: Decisions.of_rows(idx, k, []) for k in set(keys)}

    def get(key: str) -> Decisions:
        return cache[key]

    return get


def _within_threshold(hits: list[db.Row], key: ParsedKey, threshold: int) -> list[db.Row]:
    if not is_signature(key):
        return []
    return [
        r
        for r in hits
        if is_signature(stored := parse_key(r["kind"], r["key"])) and images.matches(stored, key, threshold=threshold)
    ]


def _qualifying_agreed(kind: str, key: ParsedKey, hits: list[db.Row]) -> list[db.Row]:
    """Return the subset of other-series hits that satisfies `kind`'s unanimity, series-count, and distance rules."""
    verdicts = {r["verdict"] for r in hits}
    if len(verdicts) != 1:
        return []
    if next(iter(verdicts)) == "keep":
        pool = (
            [] if kind in AGREED_JUNK_ONLY else ([r for r in hits if r["kind"] == "band"] if kind == "band" else hits)
        )
        return pool if len({r["series_key"] for r in pool}) >= AGREE_SERIES else []
    need = PAGE_AGREE_JUNK_SERIES if kind == "page" else AGREE_SERIES
    pool = _within_threshold(hits, key, PIECE_AGREE_THRESHOLD) if kind == "piece" else hits
    if len({r["series_key"] for r in pool}) >= need:
        return pool
    return _within_threshold(hits, key, BAND_SINGLE_SERIES_THRESHOLD) if kind == "band" else []


def _near_cap(unit_kind: str, *, own: bool) -> int:
    """Return the near rule's largest tile distance for a unit of unit_kind and a decision.

    NEAR_PROBE for a probe unit; else NEAR_THRESHOLD for a decision of the unit's series or a global one (own), and
    NEAR_OTHER_SERIES for another series' decision.
    """
    if unit_kind == "probe":
        return images.NEAR_PROBE
    return images.NEAR_THRESHOLD if own else images.NEAR_OTHER_SERIES


class Decisions:
    """The decisions that apply to 1 series (its own, the global ones, other series' agreement), in lookup order."""

    def __init__(self, conn: db.Connection, key: str) -> None:
        """Return the Decisions of series key `key` over the store index."""
        self._set(index(conn), key, [])

    @classmethod
    def of_rows(cls, idx: Index, key: str, layered: list[Keyed], *, include_ml: bool = True) -> "Decisions":
        """Return the Decisions of series key `key` over index idx, with rows of the series layered on top.

        layered: rows not in the store (junk cut's proposed decision), each key parsed, each of series key `key`
        (ValueError otherwise); a layered cut row is in cuts(). Set `include_ml=False` to exclude active own-series
        `ml` rows from lookup (used when checking whether retiring an `ml` row exposes a shadowed keep).
        """
        self = cls.__new__(cls)
        self._set(idx, key, layered, include_ml=include_ml)
        return self

    def _set(self, idx: Index, key: str, layered: list[Keyed], *, include_ml: bool = True) -> None:
        stray = [row["id"] for row, _ in layered if row["series_key"] != key]
        if stray:
            msg = f"layered rows {stray} are not of series key {key!r}"
            raise ValueError(msg)
        self.series_key = key
        self._index = idx
        self._layered = [(row, k) for row, k in layered if row["kind"] != "cut"]
        self._cuts = idx.cuts(key)
        own = idx.ordered(key)
        self._own = own if include_ml else [(row, k) for row, k in own if row["decider"] != ML]
        # every series row ranks first, then the global keeps, agreement, the global junk (in_lookup_order)
        self._global_keep: list[Keyed] = []
        self._global_junk: list[Keyed] = []
        self._global_tables: tuple[_Table, _Table] | None = None
        if key != GLOBAL:
            self._global_keep, self._global_junk, keep_table, junk_table = idx.globals()
            self._global_tables = keep_table, junk_table
        self._shared = self._own is own  # the index's series table serves it; else its own, both built on first decide
        self._table: _Table | None = None
        if layered:
            added = [row for row, _ in layered if row["kind"] == "cut"]
            self._cuts = sorted([*self._cuts, *added], key=lambda r: (r["decided_at"], r["id"]))
            self._own = _ordered([*self._layered, *self._own])  # layered first: newest on a tie
            self._shared = False

    def _rows(self) -> Iterator[Keyed]:
        """Yield the stored rows but cuts in lookup order: the series', then the global ones."""
        return itertools.chain(self._own, self._global_keep, self._global_junk)

    def cuts(self) -> list[db.Row]:
        """Return the series' active cut decisions, oldest first (decided_at, then id): the cut pool (junk.anchored)."""
        return list(self._cuts)

    def badges(self) -> dict[str, tuple[db.Row, badges.Badge]]:
        """Return the series' active badge decisions by badge_id, each with its badge (series-scoped only)."""
        return self._index.badges(self.series_key)

    def decide(self, kind: str, key: ParsedKey) -> db.Row | None:
        """Return the deciding row for a unit of `kind` with parsed key `key`, or None (undecided).

        The first in lookup order that matches: the series' rows, the global keeps, other series' agreement (_agreed),
        the global junk.
        """
        if is_signature(key) and images.unsignable(key):
            return None
        return next((row for row in self._steps(kind, key) if row is not None), None)

    def _steps(self, kind: str, key: ParsedKey) -> Iterator[db.Row | None]:
        """Yield decide's answer at each step in order, each computed only when the earlier ones gave None."""
        kinds = DECIDING[kind]
        if self._table is None:
            self._table = self._index.table(self.series_key) if self._shared else _Table(self._own)
        own = self._table
        hit = own.match(key)
        yield own.first(hit & own.of_kinds(kinds))
        if self._global_tables is not None:
            keep = self._global_tables[0]
            yield keep.first(keep.match(key) & keep.of_kinds(kinds))
        yield self._agreed(kind, key, own, hit)
        # An own-series keep across AGREE_KINDS (e.g. from `junk redecide --series`) suppresses agreement AND beats
        # deterministic auto-junk rules by returning that keep row.
        agree_kinds = AGREE_KINDS[kind]
        if agree_kinds != kinds:
            yield own.first(hit & own.keep & own.of_kinds(agree_kinds))
        if self._global_tables is not None:
            junk = self._global_tables[1]
            yield junk.first(junk.match(key) & junk.of_kinds(kinds))

    def _agreed(self, kind: str, key: ParsedKey, own: _Table, own_hit: NDArray[np.bool_]) -> db.Row | None:
        """Return the stand-in row of other series' agreement on a unit, or None.

        Suppressed when this series holds an unsure candidate or its own non-`ml` decision matching across
        AGREE_KINDS[kind] (own_hit: which rows of own, the series' table, match the unit).
        """
        agree_kinds = AGREE_KINDS[kind]
        if any(
            cand_kind in agree_kinds and matches(cand_key, key)
            for cand_kind, cand_key in self._index.unsure(self.series_key)
        ):
            return None
        # Where AGREE_KINDS[kind] is DECIDING[kind], an own row that matches has decided before agreement is asked.
        if agree_kinds != DECIDING[kind] and (own_hit & own.of_kinds(agree_kinds) & ~own.ml).any():
            return None
        found = self._index.agreeing_rows(agree_kinds, key)
        hits = _qualifying_agreed(
            kind, key, [r for r in found if r["series_key"] not in (self.series_key, GLOBAL) and r["decider"] != ML]
        )
        if not hits:
            return None
        chained = [(r, None if r["chain"] is None else chains.without_edges(r["chain"])) for r in hits]
        newest, chain = max(
            [rc for rc in chained if rc[1] is not None] or chained, key=lambda rc: (rc[0]["decided_at"], rc[0]["id"])
        )
        columns = dict(zip(newest.keys(), newest, strict=True))
        ids = tuple(sorted(r["id"] for r in hits))
        stand_in = {"decider": AGREEMENT, "chain": chain, "agreeing": ids, "agreed_in": self.series_key}
        return db.row(**{**columns, **stand_in})

    def judged_keep(self, sig: images.Signature) -> bool:
        """Return whether a tail piece is judged kept (W5, the bulk converter's Library.judged_keep).

        Some active piece keep with no bundle mark matches it, the series' or global: every matching row counts, not
        only the one that decides it. An unsignable signature is judged by none, as decide decides it by none.
        """
        if images.unsignable(sig):
            return False
        return any(
            row["kind"] == "piece" and row["verdict"] == "keep" and not row["bundle"] and matches(stored, sig)
            for row, stored in self._rows()
        )

    def near(self, sig: images.Signature, unit_kind: str) -> tuple[db.Row, int, float] | None:
        """Return (row, distance, aspect difference) of the junk decision nearest to a strip unit's signature, or None.

        The junk decision of NEAR_KINDS, of any series or global, nearest to signature `sig` of a unit of `unit_kind`:
        same tile count, aspect difference within NEAR_ASPECT_TOLERANCE, every tile within the cap (_near_cap: 8 for
        the series' and global decisions, 6 for another series', 4 for a probe unit); smallest distance, then aspect
        difference, then the oldest. None when none is that near, when such a decision of the series or global matches
        `sig` at the live rule (it decides; near is for the undecided), or when `sig` is unsignable.
        """
        tiles, aspect = sig
        if images.unsignable(sig):
            return None
        found = self._index.binned(NEAR_KINDS, len(tiles), aspect) + [
            _Binned(row, k, row["series_key"], row["verdict"])
            for row, k in self._layered
            if row["kind"] in NEAR_KINDS and is_signature(k) and len(k[0]) == len(tiles)
        ]
        best: tuple[int, float, str, int] | None = None
        hit: tuple[db.Row, int, float] | None = None
        for e in found:
            if e.verdict != "junk" or e.row["decider"] == ML:
                continue
            own = e.series_key in (self.series_key, GLOBAL)
            if own and images.matches(e.sig, sig):
                return None
            t, a = e.sig
            diff = abs(a - aspect) / max(a, aspect)
            if diff > images.NEAR_ASPECT_TOLERANCE:
                continue
            d = max((x ^ y).bit_count() for x, y in zip(t, tiles, strict=True))
            rank = (d, diff, e.row["decided_at"], e.row["id"])
            if d <= _near_cap(unit_kind, own=own) and (best is None or rank < best):
                best, hit = rank, (e.row, d, diff)
        return hit


def _check(r: Decision) -> None:
    if r["kind"] not in KINDS or r["verdict"] not in ("junk", "keep") or r["decider"] not in DECIDERS:
        msg = f"not a junk decision: {r}"
        raise ValueError(msg)
    if r["decider"] == ML and (r["series_key"] == GLOBAL or r["verdict"] != "junk"):
        msg = f"an ml decision must be series-scoped junk: {r}"
        raise ValueError(msg)
    if r["kind"] == "badge" and (r["series_key"] == GLOBAL or r["verdict"] != "junk"):
        msg = f"a badge decision must be series-scoped junk: {r}"
        raise ValueError(msg)
    key = _checked_key(r)
    if (
        key is not None
        and r["kind"] in SIGNATURE_KINDS
        and is_signature(key)
        and not (math.isfinite(key[1]) and key[1] > 0)
    ):
        msg = f"a decision key whose aspect is no positive number (the store index bins it by aspect): {r}"
        raise ValueError(msg)
    if unsignable(r["kind"], r["key"]):
        msg = f"a decision on an unsignable key (it would match any blank or flat rows): {r}"
        raise ValueError(msg)
    if type(r.get("bundle", False)) is not bool:
        msg = f"bundle {r.get('bundle')!r}: not a bool: {r}"
        raise ValueError(msg)
    tags = r.get("tags", [])
    if tags != [t for t in TAGS if t in tags]:  # also refuses a repeated or unknown tag
        msg = f"tags {tags!r}: not distinct tags of {TAGS} in that order: {r}"
        raise ValueError(msg)
    if NO_TRAIN in tags and (r["decider"] == ML or r["kind"] in ("cut", "badge")):
        msg = f"an ml, cut or badge decision carries no no-train tag (none trains): {r}"
        raise ValueError(msg)
    if BLANKED in tags and (
        r["kind"] in UNMIXED_KINDS
        or r["series_key"] == GLOBAL
        or r["verdict"] != "keep"
        or r.get("mixed_note") is not None
    ):
        msg = f"a blanked decision is a series keep with no mixed mark, of a kind not in {UNMIXED_KINDS}: {r}"
        raise ValueError(msg)
    _check_mixed(r)
    _check_chain(r)


def _checked_key(r: Decision) -> ParsedKey | None:
    """Return a decision's key parsed (parse_key), None for a badge's (checked whole); ValueError for one that fails."""
    try:
        if r["kind"] != "badge":
            return parse_key(r["kind"], r["key"])
        badges.Badge.from_key(r["key"])
    except (ValueError, OSError) as e:  # OSError: a logo or badge key's PNG that does not open
        msg = f"a decision key that does not parse as a {r['kind']} key: {r}"
        raise ValueError(msg) from e
    return None


def _check_mixed(r: Decision) -> None:
    """Which decisions carry the mixed mark: a series no-train keep, of a kind that takes it; ValueError otherwise."""
    note = r.get("mixed_note")
    if note is None:
        return
    if not note.strip() or not note.isprintable():
        msg = f"mixed_note {note!r}: not a non-empty printable text: {r}"
        raise ValueError(msg)
    unmixed = r["kind"] in UNMIXED_KINDS or r["series_key"] == GLOBAL
    if unmixed or r["verdict"] != "keep" or NO_TRAIN not in r.get("tags", []):
        msg = f"a mixed decision is a series keep with the no-train tag, of a kind not in {UNMIXED_KINDS}: {r}"
        raise ValueError(msg)


def _check_chain(r: Decision) -> None:
    """Which decisions carry a chain and credit (junk.chains; the bulk converter's row shapes); ValueError otherwise.

    A cut decision: series-scoped, junk, with its chain, credit allowed. A series block or probe junk decision: a chain
    or none, no credit. Any other decision: neither (no global rows carry one: none are made).
    """
    chain, credit, scoped = r.get("chain"), r.get("credit", False), r["series_key"] != GLOBAL
    if type(credit) is not bool:
        msg = f"credit {credit!r}: not a bool: {r}"
        raise ValueError(msg)
    if r["kind"] == "cut":
        if r["verdict"] != "junk" or not scoped or chain is None:
            msg = f"a cut decision is series-scoped, junk, and carries a chain: {r}"
            raise ValueError(msg)
        chains.check_cut(r["key"], chain)
        return
    if credit:
        msg = f"credit on a {r['kind']} decision (credit: cut decisions only): {r}"
        raise ValueError(msg)
    if chain is None:
        return
    if r["kind"] not in chains.UNIT_KINDS or r["verdict"] != "junk" or not scoped:
        msg = f"a chain on a decision that is no series block or probe junk decision: {r}"
        raise ValueError(msg)
    chains.check_unit(chain)


def _insert(conn: db.Connection, r: Decision, act: int | None = None) -> int:
    """Insert decision r as active, written by act (None: not by an act); return its id."""
    return db.one_row(
        conn,
        """INSERT INTO junk_decision
            (series_key, kind, key, verdict, decider, decided_at, source, images, chain, credit, bundle, tags,
            mixed_note, written_by)
        VALUES (%(series_key)s, %(kind)s, %(key)s, %(verdict)s, %(decider)s, %(decided_at)s, %(source)s, %(images)s,
            %(chain)s, %(credit)s, %(bundle)s, %(tags)s, %(mixed_note)s, %(act)s) RETURNING id""",
        {
            "images": None,
            "chain": None,
            "credit": False,
            "bundle": False,
            "tags": [],
            "mixed_note": None,
            **r,
            "act": act,
        },
    )[0]


def _supersede(conn: db.Connection, old: db.Row, r: Decision) -> None:
    """Write r in place of the active row old, kept as history superseded by it, with old's tags that carry.

    no-train carries; reviewed and blanked carry when r holds old's verdict (a review is of the verdict it saw).
    """
    conn.execute("UPDATE junk_decision SET superseded_by = id WHERE id = %s", (old["id"],))  # inactive first
    carried = [t for t in old["tags"] if t == NO_TRAIN or (t in SAME_VERDICT_TAGS and r["verdict"] == old["verdict"])]
    tags = r.get("tags", [])
    for t in carried:
        tags = tagged(tags, t, on=True)
    new = _insert(conn, {**r, "tags": tags})  # _keeps: ml never supersedes, so no-train never lands on an ml row
    conn.execute("UPDATE junk_decision SET superseded_by = %s WHERE id = %s", (new, old["id"]))


def _newest(conn: db.Connection, series_key_: str, kind: str, key: str, where: sql.Composable) -> db.Row | None:
    """Return the newest row on series key series_key_, kind and key that meets `where`."""
    query = sql.SQL("""SELECT * FROM junk_decision WHERE series_key = %s AND kind = %s AND md5(key) = md5(%s)
        AND {} ORDER BY id DESC LIMIT 1""").format(where)
    return conn.execute(query, (series_key_, kind, key)).fetchone()


def _on_key(conn: db.Connection, r: Decision, where: sql.Composable) -> db.Row | None:
    return _newest(conn, r["series_key"], r["kind"], r["key"], where)


def _keeps(old: db.Row, r: Decision) -> bool:
    """Whether the row old on r's key stays as it is (SPEC "Junk decisions", import)."""
    if old["superseded_by"] is not None or old["retired_by"] is not None:
        return True  # history row or retired by an act (undo/redecide): never superseded by upsert
    if old["decider"] == ML:
        return r["decider"] == ML  # any human, claude, or import decision supersedes an active ml row
    if r["decider"] == ML:
        return True  # ml never supersedes any existing decision
    if r["decider"] != "import":
        return old["decider"] != "import"  # a pipeline decision supersedes only an import
    if old["decider"] != "import" or old["written_by"] is not None:
        return True  # the pipeline's own, or a key an act wrote
    same = all(old[c] == r[c] for c in ("verdict", "decider", "decided_at", "source")) and (
        old["chain"] == r.get("chain")
        and old["credit"] == r.get("credit", False)
        and old["bundle"] == r.get("bundle", False)
    )
    return same or r["decided_at"] < old["decided_at"]


def upsert(conn: db.Connection, rows: Iterable[Decision]) -> dict[str, int]:
    """Write decisions (series key, kind, key, verdict, decider, time, source, images) in the caller's transaction.

    By the new row's decider (SPEC "Junk decisions", import). An import: inserted on a key with no row; on a key whose
    newest row is the pipeline's or an act's (written or retired by 1), unchanged; over an active import it is at least
    as new as and not equal to, the old one superseded by it; else unchanged. A pipeline decision (claude, human):
    inserted on a key with no active row (one an undone act left inactive included); over an active import, the import
    superseded by it; over an active pipeline row, unchanged. ValueError for a row that is no junk decision, or on an
    unsignable key. Returns {"inserted", "updated", "unchanged"} counts (updated: an older row superseded).
    """
    db.require_transaction(conn, "upsert")
    counts = {"inserted": 0, "updated": 0, "unchanged": 0}
    for r in rows:
        _check(r)
        old = _on_key(conn, r, sql.SQL("TRUE") if r["decider"] == "import" else ACTIVE)
        if old is None:
            _insert(conn, r)
            counts["inserted"] += 1
        elif _keeps(old, r):
            counts["unchanged"] += 1
        else:
            _supersede(conn, old, r)
            counts["updated"] += 1
    return counts


def _log(conn: db.Connection, act: int, ids: Iterable[int], change: str) -> None:
    db.executemany(
        conn, "INSERT INTO junk_act_row (act, decision, change) VALUES (%s, %s, %s)", [(act, i, change) for i in ids]
    )


def new_act(conn: db.Connection, command: str, at: str, undoes: int | None = None) -> int:
    """Record an act of junk redecide or junk undo in the caller's transaction; return its id."""
    db.require_transaction(conn, "new_act")
    return db.one_row(
        conn, "INSERT INTO junk_act (command, at, undoes) VALUES (%s, %s, %s) RETURNING id", (command, at, undoes)
    )[0]


def _check_batch_result(id_list: Sequence[int], updated: set[int], state: str, action: str) -> None:
    missing = next((i for i in id_list if i not in updated), None)
    if missing is not None:
        msg = f"decision {missing} is not {state}: it cannot be {action}"
        raise ValueError(msg)
    if len(updated) != len(id_list):
        seen: set[int] = set()
        dup = next(i for i in id_list if i in seen or seen.add(i))
        msg = f"decision {dup} is not {state}: it cannot be {action}"
        raise ValueError(msg)


def retire(conn: db.Connection, ids: Iterable[int], act: int) -> None:
    """Retire active decisions by act, logged; ValueError for one that is not active."""
    db.require_transaction(conn, "retire")
    id_list = list(ids)
    if not id_list:
        return
    updated = {
        r[0]
        for r in conn.execute(
            sql.SQL("UPDATE junk_decision SET retired_by = %s WHERE id = ANY(%s) AND {} RETURNING id").format(ACTIVE),
            (act, id_list),
        )
    }
    _check_batch_result(id_list, updated, "active", "retired")
    _log(conn, act, id_list, "retired")


def write(conn: db.Connection, rows: Iterable[Decision], act: int) -> list[int]:
    """Insert decisions written by act, logged; return their ids. The caller has retired what they replace."""
    db.require_transaction(conn, "write")
    ids: list[int] = []
    for r in rows:
        _check(r)
        ids.append(_insert(conn, r, act))
    _log(conn, act, ids, "wrote")
    return ids


def restore(conn: db.Connection, ids: Iterable[int], act: int) -> None:
    """Make decisions an act retired active again, logged (the partial unique index refuses a key now taken)."""
    db.require_transaction(conn, "restore")
    id_list = list(ids)
    if not id_list:
        return
    updated = {
        r[0]
        for r in conn.execute(
            """UPDATE junk_decision SET retired_by = NULL
            WHERE id = ANY(%s) AND retired_by IS NOT NULL AND superseded_by IS NULL RETURNING id""",
            (id_list,),
        )
    }
    _check_batch_result(id_list, updated, "retired", "restored")
    _log(conn, act, id_list, "restored")


def unknown_series(conn: db.Connection, keys: Sequence[str]) -> list[str]:
    """Return the keys of keys that no series has as its rules key, sorted."""
    known = {r[0] for r in conn.execute("SELECT rules_key FROM series WHERE rules_key = ANY(%s)", (list(keys),))}
    return sorted(set(keys) - known)


def get(conn: db.Connection, decision_id: int) -> db.Row | None:
    """Return decision decision_id's row, any state, or None."""
    return conn.execute("SELECT * FROM junk_decision WHERE id = %s", (decision_id,)).fetchone()


def active_on(conn: db.Connection, series_key_: str, kind: str, key: str) -> db.Row | None:
    """Return the active decision of series key series_key_ on kind and key, or None."""
    return _newest(conn, series_key_, kind, key, ACTIVE)


def ml_retired_matching(conn: db.Connection, series_key_: str, kind: str, key: str) -> bool:
    """Whether a retired `ml` decision of the series and kind matches key: an undone ML act stays undone."""
    unit = parse_key(kind, key)
    rows = conn.execute(
        "SELECT key FROM junk_decision WHERE series_key = %s AND kind = %s AND decider = %s AND retired_by IS NOT NULL",
        (series_key_, kind, ML),
    )
    return any(matches(parse_key(kind, r[0]), unit) for r in rows)


def act_rows(conn: db.Connection, act: int, change: str) -> list[int]:
    """Return the decisions act changed by change (wrote, retired, restored), in id order."""
    rows = conn.execute(
        "SELECT decision FROM junk_act_row WHERE act = %s AND change = %s ORDER BY decision", (act, change)
    )
    return [r[0] for r in rows]


def history(conn: db.Connection, series_key_: str | None) -> tuple[list[db.Row], dict[int, list[str]]]:
    """Return decisions in id order, active and not: a series' and the global ones, or (None) every one.

    With each decision's act log: "<change> <act>" entries, oldest act first.
    """
    if series_key_ is None:
        rows = conn.execute("SELECT * FROM junk_decision ORDER BY id").fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM junk_decision WHERE series_key IN (%s, %s) ORDER BY id", (series_key_, GLOBAL)
        ).fetchall()
    return rows, acts_of(conn, [r["id"] for r in rows])


def acts_of(conn: db.Connection, ids: Sequence[int]) -> dict[int, list[str]]:
    """Return the act log of decisions ids: "<change> <act>" entries, oldest act first."""
    acts: dict[int, list[str]] = {}
    log = conn.execute(
        "SELECT decision, act, change FROM junk_act_row WHERE decision = ANY(%s) ORDER BY act, change", (list(ids),)
    )
    for decision, act, change in log:
        acts.setdefault(decision, []).append(f"{change} {act}")
    return acts


def covered_text(covering: db.Row, series_key: str) -> str:
    """Return why a candidate is closed by the decision covering it: that decision, or the agreeing ones."""
    agreed = agreeing(covering)
    if not agreed:
        return f"decision {covering['id']} ({covering['verdict']}) covers it (junk redecide {covering['id']})"
    other = "keep" if covering["verdict"] == "junk" else "junk"
    ids = ", ".join(map(str, agreed))
    return (
        f"decisions {ids} of other series agree it is {covering['verdict']} (junk redecide {agreed[0]} {other}"
        f" --series {series_key} opts this series out)"
    )
