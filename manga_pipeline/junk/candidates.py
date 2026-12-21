"""Junk candidates (SPEC "Junk decisions", candidates): their selection, rows, images, open state and cleanup.

Which undecided units are candidates, 1 candidate row per key, the candidates' images, which candidates are open, and
the cleanup of closed ones.

A candidate is open while a chapter at the junk stage that is not done waits on it (its id is in the chapter's
junk_scan.candidates) and no decision covers it. Its folder in paths.candidates (on the share) is named by its series
key, kind and key and by the chapter claim that wrote it, and its row stores that name, so no 2 rows share a folder.
junk review cleans up (SPEC "Junk decisions"): candidates closed for an hour go, with their folders. A strip chapter's
rest-of-card bundle (W5) is recorded beside its candidates (junk_scan.bundles: their ids and its member count).
"""

import contextlib
import hashlib
import json
import logging
import shutil
import time
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import ClassVar, NamedTuple, NotRequired, TypedDict

from PIL import Image

from manga_pipeline import config, db, errors, images, strip, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import logo_units, ml_scorer, ocr, page_units, store, strip_units
from manga_pipeline.replies import Json

log = logging.getLogger(__name__)

RECUR_CHAPTERS = 3  # D5.2 (c): a unit matching units of this many chapters of the series is a candidate
UNIT_WIDTH = 1000  # px: the unit image's largest width
CONTEXT_PX = 700  # px of strip above and below the unit in its context image
CLOSED_KEEP = timedelta(hours=1)  # a candidate closed this long is deleted with its folder
ORPHAN_KEEP_S = 24 * 3600  # a folder no row names is removed once this old (another machine may be recording it)
REST_REASON = "the rest of a block whose edge piece is junk"  # a rest block's reason
REST_PAGE_REASON = "the rest of a joined page whose other half is a candidate"  # a joined page's partner's reason

# An undecided unit of a chapter's scan: what its layout's decide and the logos' leave undecided.
type Unit = (
    strip_units.BlockUnit | strip_units.PieceUnit | page_units.PageUnit | page_units.BandUnit | logo_units.LogoUnit
)
# A junk_seen row: series key, kind, key, chapter identity, first seen, origin.
type SeenRow = tuple[str, str, str, str, str, str]
# Parsed junk_seen rows cached per (series_key, kind) across 1 chapter's decide.
type SeenCache = dict[tuple[str, str], list[tuple[store.ParsedKey, str]]]


class ProbeUnit(strip_units.Piece):
    """A strip edge block's probe offered in its block's place, at the block's edge."""

    where: str


class Candidate(TypedDict):
    """A candidate among a chapter's undecided units (select): its kind, key text, unit and reason.

    cited: the decisions its reason names (a near decision); folder: the folder its images were written to, once
    written; offered: a page a person offered (`junk offer`), or a band `junk cut --band` cut whose decision was undone:
    a new candidate opened for it is marked offered.
    """

    kind: str
    key: str
    unit: Unit | ProbeUnit
    reason: str
    cited: NotRequired[list[int]]
    folder: NotRequired[str]
    offered: NotRequired[bool]
    recurring: NotRequired[bool]
    own_semantic: NotRequired[bool]
    semantic_only: NotRequired[bool]


class Gone(errors.RecordRetryError):
    """A candidate the chapter meant to join was deleted meanwhile.

    The chapter stays ready with no attempt, and the next claim writes the images anew.
    """

    reason: ClassVar[str] = "its candidates changed"


def _unit_hash(series_key: str, kind: str, key: str) -> str:
    """Return the 16-hex prefix identifying a unit across candidate and decided folder names."""
    return hashlib.sha1(f"{series_key}|{kind}|{key}".encode(), usedforsecurity=False).hexdigest()[:16]


def folder_name(series_key: str, kind: str, key: str, chapter: db.Row) -> str:
    """Return the folder name of a new candidate: its unit (hashed) and the chapter claim that writes it.

    The claim's name is workflow.claim_name.
    """
    return f"{_unit_hash(series_key, kind, key)}-{workflow.claim_name(chapter)}"


def decided_folder_name(series_key: str, kind: str, key: str, tag: str) -> str:
    """Return the folder name of a directly stored decided image folder under `paths.candidates/decided/`."""
    return f"{_unit_hash(series_key, kind, key)}-{tag}"


class Position(TypedDict):
    """Where a candidate's opening occurrence sits in its chapter.

    A strip unit: its edge (where), rows [start, end) and the strip's height. A page unit: its page (download index),
    a band's edge and box. A logo: its page and box, and its tight box's rows in a strip.
    """

    where: NotRequired[str]
    rows: NotRequired[list[int]]
    height: NotRequired[int]
    page: NotRequired[int]
    box: NotRequired[list[int]]


class Removed(strip.RowRange):
    """A removed strip range a candidate's context shows: why, and the decision that removed it (none for a rule's)."""

    why: str
    decision: NotRequired[int]


class CandidateInfo(TypedDict):
    """A candidate folder's info.json: its series key, kind, reason, OCR text and how many chapters show it.

    Written since 10.8 (an older folder has none): the opening chapter's id, the occurrence's position there, the
    removed ranges its context shows and the decisions its reason cites.
    """

    series: str
    kind: str
    reason: str
    text: str
    chapters: int
    chapter: NotRequired[int]
    position: NotRequired[Position]
    removed: NotRequired[list[Removed]]
    cited: NotRequired[list[int]]


def folder(cfg: config.Config, name: str) -> Path:
    """Return the path of the candidate folder `name` under paths.candidates."""
    return config.abs_path(cfg["paths"]["candidates"]) / name


# ---------------------------------------------------------------- seen units and the rules


def seen_rows(
    series_key: str, identity: str, units: Iterable[tuple[str, str]], at: str, origin: str = "pipeline"
) -> list[SeenRow]:
    """junk_seen rows of units [(kind, key)] seen in a chapter."""
    return [(series_key, kind, key, identity, at, origin) for kind, key in units]


def write_seen(conn: db.Connection, rows: Iterable[SeenRow]) -> None:
    """Record seen units inside the caller's transaction; a unit seen again keeps its first time."""
    db.require_transaction(conn, "write_seen")
    db.executemany(
        conn,
        """INSERT INTO junk_seen (series_key, kind, key, identity, first_seen, origin)
        VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
        rows,
    )


def identities_showing(
    conn: db.Connection, series_key: str, kind: str, key: str, *, cache: SeenCache | None = None
) -> set[str]:
    """Return the chapter identities of the series that show a unit matching (kind, key)."""
    parsed = store.parse_key(kind, key)
    if cache is not None:
        ck = (series_key, kind)
        if ck not in cache:
            rows = conn.execute(
                "SELECT key, identity FROM junk_seen WHERE series_key = %s AND kind = %s", (series_key, kind)
            )
            cache[ck] = [(store.parse_key(kind, k), ident) for k, ident in rows]
        return {ident for stored, ident in cache[ck] if store.matches(stored, parsed)}
    rows = conn.execute("SELECT key, identity FROM junk_seen WHERE series_key = %s AND kind = %s", (series_key, kind))
    return {ident for k, ident in rows if store.matches(store.parse_key(kind, k), parsed)}


def chapters_showing(
    conn: db.Connection, series_key: str, kind: str, key: str, *, cache: SeenCache | None = None
) -> int:
    """How many chapter identities of the series show a unit matching (kind, key)."""
    return len(identities_showing(conn, series_key, kind, key, cache=cache))


def text_reason(text: str, height: int, words: ocr.WordLists) -> str | None:
    """Return the candidate reason for OCR keyword hits on `text` at `height` px, or None."""
    terms = ocr.text_hits(text, height, words)
    if not terms:
        return None
    return f'text {", ".join(repr(t) for t in terms)}: "{ocr.normalize(text)[:160]}"'


def strip_reasons(
    decisions: store.Decisions, unit: strip_units.Piece, kind: str, words: ocr.WordLists
) -> tuple[list[str], list[int]]:
    """Why a strip unit of kind (block, probe) is a candidate (near, OCR keywords), and the decisions cited; ([], []).

    decisions: the series' store.Decisions.
    """
    out: list[str] = []
    cited: list[int] = []
    hit = decisions.near(images.sig_from_str(unit["sig"]), kind)
    if hit is not None:
        row, d, diff = hit
        out.append(f"near decision {row['id']} ({row['series_key'] or 'global'}) distance {d}, aspect {diff:.1%}")
        cited.append(int(row["id"]))
    if (text := unit.get("text")) and (why := text_reason(text, unit["end"] - unit["start"], words)) is not None:
        out.append(why)
    return out, cited


def _key(unit: Unit) -> str:
    """Return an undecided unit's key: its "key", or a strip unit's signature."""
    if "key" in unit:
        return unit["key"]
    return unit["sig"]


def _recurrence(
    conn: db.Connection, series_key: str, kind: str, key: str, *, cache: SeenCache | None = None
) -> list[str]:
    """["seen in N chapters"] when N >= RECUR_CHAPTERS chapters of the series show a unit matching (kind, key)."""
    n = chapters_showing(conn, series_key, kind, key, cache=cache)
    return [f"seen in {n} chapters"] if n >= RECUR_CHAPTERS else []


def _flagged_probe(decisions: store.Decisions, block: strip_units.BlockUnit, words: ocr.WordLists) -> Candidate | None:
    """Return the candidate of a strip edge block's first signable probe that is near or has a keyword, or None.

    The probe is the first from the chapter edge; near and keyword are strip_reasons'.
    """
    probes = [p for p in block["probes"] if not store.unsignable("probe", p["sig"])]
    flagged = next(((p, r) for p in probes for r in [strip_reasons(decisions, p, "probe", words)] if r[0]), None)
    if flagged is None:
        return None
    probe, (why, cited) = flagged
    unit: ProbeUnit = {**probe, "where": block["where"]}
    return {"kind": "probe", "key": probe["sig"], "unit": unit, "reason": "; ".join(why), "cited": cited}


class _SelectCtx(NamedTuple):
    """Per-chapter lookup state shared across candidate selection helpers."""

    conn: db.Connection
    decisions: store.Decisions
    words: ocr.WordLists
    cache: SeenCache
    semantic: ml_scorer.SemanticLookup | None


def _apply_semantic(
    sctx: _SelectCtx,
    kind: str,
    clip: str | None,
    reasons: list[str],
    cited: list[int],
) -> tuple[bool, bool]:
    """Append semantic CLIP hit reasons/cited in-place; return `(own_semantic, semantic_only)`."""
    had_other = bool(reasons)
    if sctx.semantic is None or not clip:
        return False, False
    hit = sctx.semantic(clip, kind)
    if hit is None:
        return False, False
    reasons.extend(hit.reasons)
    for cid in hit.cited:
        if cid not in cited:
            cited.append(cid)
    return hit.own_series, not had_other


def _block_candidate(sctx: _SelectCtx, block: strip_units.BlockUnit) -> Candidate | None:
    """Return a strip edge block's candidate, or None.

    Its flagged probe, else the block when its key is signable and it is near, has a keyword, is the rest of a block
    whose edge piece is junk, recurs, lies beside removed junk, or triggers semantic CLIP similarity; else None.
    """
    probe = _flagged_probe(sctx.decisions, block, sctx.words)
    if probe is not None:
        return probe
    key = _key(block)
    if store.unsignable("block", key):
        return None
    reasons, cited = strip_reasons(sctx.decisions, block, "block", sctx.words)
    if block.get("rest"):
        reasons.append(REST_REASON)
    recur = _recurrence(sctx.conn, sctx.decisions.series_key, "block", key, cache=sctx.cache)
    reasons += recur
    if block.get("beside"):
        reasons.append("beside removed junk")
    clip = None if block.get("short") or block.get("rest") else block.get("clip")
    own_semantic, semantic_only = _apply_semantic(sctx, "block", clip, reasons, cited)
    if not reasons:
        return None
    cand: Candidate = {"kind": "block", "key": key, "unit": block, "reason": "; ".join(reasons), "cited": cited}
    if recur:
        cand["recurring"] = True
    if own_semantic:
        cand["own_semantic"] = True
    if semantic_only:
        cand["semantic_only"] = True
    return cand


def _other_candidate(
    sctx: _SelectCtx,
    u: strip_units.PieceUnit | page_units.PageUnit | page_units.BandUnit,
) -> Candidate | None:
    """Return the candidate for a piece, page, frame, or band undecided unit, or None."""
    kind, key = u["kind"], _key(u)
    recur = [] if kind == "piece" else _recurrence(sctx.conn, sctx.decisions.series_key, kind, key, cache=sctx.cache)
    reasons: list[str] = ["tail piece after a credit band"] if kind == "piece" else [*u.get("reasons", []), *recur]
    if (
        u["kind"] in ("page", "frame")
        and (ocr_h := u.get("ocr_height")) is not None
        and (txt := u.get("ocr_text"))
        and (why := text_reason(txt, ocr_h, sctx.words)) is not None
    ):
        reasons.append(why)
    cited: list[int] = []
    clip = u.get("clip") if u["kind"] == "page" and not u.get("offered", False) else None
    own_semantic, semantic_only = _apply_semantic(sctx, "page", clip, reasons, cited)
    if not reasons:
        return None
    found: Candidate = {"kind": kind, "key": key, "unit": u, "reason": "; ".join(reasons)}
    if cited:
        found["cited"] = cited
    if recur:
        found["recurring"] = True
    if u["kind"] in ("page", "band") and u.get("offered", False):
        found["offered"] = True
    if own_semantic:
        found["own_semantic"] = True
    if semantic_only:
        found["semantic_only"] = True
    return found


def select(
    conn: db.Connection,
    series_key: str,
    undecided: Iterable[Unit],
    words: ocr.WordLists,
    *,
    semantic: ml_scorer.SemanticLookup | None = None,
) -> list[Candidate]:
    """Return the candidates among a chapter's undecided units: [{"kind", "key", "reason", "unit"}].

    Strip edge blocks: the first probe from the chapter edge that is near or has a keyword is offered instead of its
    block; else the block when it is near, has a keyword, recurs, is the rest of a block whose edge piece is junk,
    lies beside removed junk (strip_units marks it; a short block is undecided only then), or triggers semantic CLIP.
    Tail pieces always. Pages, frames and bands: their per-chapter reasons, OCR keywords, recurrence, or (for unframed
    uncropped non-offered pages) semantic CLIP; a joined page whose partner is offered, as the rest of a joined page
    (both halves judged together). Logos always; a logo variant offers the first of its representatives'
    keys that an existing candidate matches, else its first. Never a unit with an unsignable key (no decision could be
    written on it), a block's probe included.
    """
    decisions = store.Decisions(conn, series_key)
    sctx = _SelectCtx(conn, decisions, words, {}, semantic)
    out: list[Candidate] = []
    offered: set[int] = set()  # the pages of the page and frame candidates a review judges (not a person's offer)
    undecided = list(undecided)
    for u in undecided:
        kind, key = u["kind"], _key(u)
        found: Candidate | None
        if u["kind"] == "block":
            found = _block_candidate(sctx, u)
        elif store.unsignable(kind, key):
            continue
        elif u["kind"] == "logo":
            key = next((k for k in u["keys"] if find(conn, decisions, kind, k) is not None), u["keys"][0])
            found = {"kind": kind, "key": key, "unit": u, "reason": "; ".join(u["reasons"])}
        else:
            found = _other_candidate(sctx, u)
        if found is not None:
            out.append(found)
            if (u["kind"] == "page" or u["kind"] == "frame") and not found.get("offered", False):
                offered.add(u["page"])
    out.extend(
        {"kind": u["kind"], "key": u["key"], "unit": u, "reason": REST_PAGE_REASON}
        for u in undecided
        if (u["kind"] == "page" or u["kind"] == "frame")
        and u.get("partner") in offered
        and u["page"] not in offered
        and not store.unsignable(u["kind"], u["key"])
    )
    return out


# ---------------------------------------------------------------- candidate rows


def find(conn: db.Connection, decisions: store.Decisions, kind: str, key: str) -> db.Row | None:
    """Return the candidate row of the series and kind whose key matches `key` and that no decision covers, or None.

    decisions: the series' store.Decisions. A covered candidate is closed: matching is not transitive, so a unit it
    matches may still be undecided, and that unit gets a candidate of its own.
    """
    parsed = store.parse_key(kind, key)
    for row in conn.execute(
        "SELECT * FROM junk_candidate WHERE series_key = %s AND kind = %s ORDER BY id", (decisions.series_key, kind)
    ):
        stored = store.parse_key(kind, row["key"])
        if kind in store.SIGNATURE_KINDS and store.is_signature(stored) and images.unsignable(stored):
            continue
        if store.matches(stored, parsed) and decisions.decide(kind, stored) is None:
            return row
    return None


def join(conn: db.Connection, series_key: str, picks: Iterable[Candidate], at: str) -> list[int]:
    """Join each pick to its matching candidate, or open one, inside the caller's transaction.

    A new candidate opens in the folder its images were written to (p["folder"]), marked offered when its pick is
    (`junk offer`: no review lists it); a candidate an offered pick joins is marked so too. Gone for a pick that found
    a candidate when its images were not written and now finds none. Returns each pick's id, in pick order (picks may
    share one).
    """
    db.require_transaction(conn, "join")
    ids: list[int] = []
    decisions = store.Decisions(conn, series_key)
    for p in picks:
        row = find(conn, decisions, p["kind"], p["key"])
        if row is None:
            if "folder" not in p:
                msg = f"junk candidate for {p['kind']} {p['key'][:40]} was cleaned up meanwhile"
                raise Gone(msg)
            new = db.one_row(
                conn,
                """INSERT INTO junk_candidate (series_key, kind, key, reason, folder, created_at, offered)
                VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (series_key, p["kind"], p["key"], p["reason"], p["folder"], at, p.get("offered", False)),
            )
            ids.append(new[0])
        else:
            if p.get("offered", False) and not row["offered"]:
                conn.execute("UPDATE junk_candidate SET offered = TRUE WHERE id = %s", (row["id"],))
            ids.append(row["id"])
    return ids


def stuck(row: db.Row, limit: int) -> bool:
    """Return whether a candidate row is stuck: no verdict after `limit` reviews or more."""
    return row["verdict"] is None and row["reviews"] >= limit


# A not-done junk-stage chapter {c} (needs_human ones included): the chapters that wait on their scans' candidates.
# Fill {c} with sql.Identifier(alias).
WAITING = sql.SQL("({c}.stage = 'junk' AND {c}.status <> 'done')")
# The scans of the WAITING chapters: a candidate one of them waits on is waited on.
WAITING_SCANS = sql.SQL("junk_scan js JOIN chapter c ON c.id = js.chapter_id WHERE {}").format(
    WAITING.format(c=sql.Identifier("c"))
)
WAITING_FOR = sql.SQL("{} AND js.candidates::jsonb @> to_jsonb(%s::bigint)").format(WAITING_SCANS)


class Bundle(TypedDict):
    """A chapter's rest-of-card bundle as junk_scan.bundles records it: its candidates' ids and its member count.

    size counts every member, decided ones and those sharing a candidate included.
    """

    ids: list[int]
    size: int


def read_bundles(text: str) -> list[Bundle]:
    """Return a chapter's recorded bundles (junk_scan.bundles, JSON text), checked: ValueError for another shape."""
    value: Json = json.loads(text)
    if not isinstance(value, Sequence) or isinstance(value, str):
        msg = f"junk_scan.bundles is no list: {text[:200]}"
        raise ValueError(msg)
    return [_bundle(b) for b in value]


def _bundle(b: Json) -> Bundle:
    """Return 1 recorded bundle: exactly ids (integers) and size (an integer, at least the ids' count)."""
    if isinstance(b, Mapping) and set(b) == {"ids", "size"}:
        ids, size = b["ids"], b["size"]
        if isinstance(ids, Sequence) and not isinstance(ids, str) and type(size) is int:
            ints = [i for i in ids if type(i) is int]
            if len(ints) == len(ids) and size >= len(ints):
                return {"ids": ints, "size": size}
    msg = f"junk_scan.bundles holds no bundle {{ids, size}}: {b!r}"
    raise ValueError(msg)


def bundles(conn: db.Connection) -> list[list[int]]:
    """Return the waiting chapters' bundles of more than 1 member: their candidate id sets, identical sets once.

    Waiting: a not-done junk-stage chapter (WAITING_SCANS), needs_human ones included. Sorted by their ids.
    """
    query = sql.SQL("SELECT js.bundles FROM {} AND js.bundles <> '[]'").format(WAITING_SCANS)
    found = {
        tuple(sorted(set(b["ids"]))) for (text,) in conn.execute(query) for b in read_bundles(text) if b["size"] > 1
    }
    return [list(ids) for ids in sorted(found)]


def covering(decisions: Callable[[str], store.Decisions], row: db.Row) -> db.Row | None:
    """Return the decision that covers a candidate row, or None (is_open's second half)."""
    return decisions(row["series_key"]).decide(row["kind"], store.parse_key(row["kind"], row["key"]))


def _undecided(decisions: Callable[[str], store.Decisions], row: db.Row) -> bool:
    return not store.unsignable(row["kind"], row["key"]) and covering(decisions, row) is None


def is_open(conn: db.Connection, row: db.Row, decisions: Callable[[str], store.Decisions] | None = None) -> bool:
    """Return whether a candidate row is open: a not-done junk-stage chapter waits on it, no decision covers it.

    decisions: a store.by_series lookup to share across calls.
    """
    waiting = conn.execute(sql.SQL("SELECT 1 FROM {} LIMIT 1").format(WAITING_FOR), (row["id"],)).fetchone()
    return waiting is not None and _undecided(decisions or store.by_series(conn), row)


def waited_on(conn: db.Connection) -> set[int]:
    """Return the candidate ids at least 1 not-done junk-stage chapter currently waits on."""
    query = sql.SQL("SELECT DISTINCT jsonb_array_elements(js.candidates::jsonb)::bigint FROM {}").format(WAITING_SCANS)
    return {r[0] for r in conn.execute(query)}


def open_rows(conn: db.Connection) -> list[db.Row]:
    """Return the open candidate rows, fewest reviews first, in a fixed number of queries whatever their count.

    Among those, the candidates a waiting chapter that does not replace an adopted file shows first (SPEC "State"),
    then the oldest.
    """
    waiting = conn.execute(
        sql.SQL("""WITH waited AS (
            SELECT e.val::bigint AS cid, bool_or(NOT s.adopted) AS non_adopted
            FROM (SELECT js.candidates, {adopted} AS adopted FROM {scans}) s
            CROSS JOIN LATERAL jsonb_array_elements_text(s.candidates::jsonb) AS e(val)
            GROUP BY e.val::bigint
        )
        SELECT k.* FROM junk_candidate k JOIN waited w ON w.cid = k.id
        ORDER BY k.reviews, NOT w.non_adopted, k.id""").format(
            adopted=workflow.REPLACES_ADOPTED.format(c=sql.Identifier("c")), scans=WAITING_SCANS
        )
    ).fetchall()
    decisions = store.decisions_of(conn, {r["series_key"] for r in waiting})
    return [r for r in waiting if _undecided(decisions, r)]


def cleanup(cfg: config.Config, conn: db.Connection) -> int:
    """Clean up the candidates for junk review (SPEC "Junk decisions").

    In 1 transaction: a candidate found not open is stamped closed (closed_at, when not stamped yet), one found open
    again loses its stamp, and one stamped CLOSED_KEEP ago or more is deleted; a candidate listed by a review not yet
    ended is left alone. Then the deleted rows' folders are removed, and a folder no row names once it is ORPHAN_KEEP_S
    old (a machine may have written it and not yet recorded its row). Returns how many candidates were deleted.
    """
    with db.transaction(conn):
        now = db.now(conn)
        cutoff = (datetime.fromisoformat(now) - CLOSED_KEEP).isoformat(timespec="seconds")
        decisions = store.by_series(conn)
        active = waited_on(conn)
        stamp: list[int] = []
        unstamp: list[int] = []
        gone: list[db.Row] = []
        for row in conn.execute("SELECT * FROM junk_candidate").fetchall():
            if row["review_open"]:
                continue
            if row["id"] in active and _undecided(decisions, row):
                if row["closed_at"] is not None:
                    unstamp.append(row["id"])
            elif row["closed_at"] is None:
                stamp.append(row["id"])
            elif row["closed_at"] <= cutoff:
                gone.append(row)
        conn.execute("UPDATE junk_candidate SET closed_at = %s WHERE id = ANY(%s)", (now, stamp))
        conn.execute("UPDATE junk_candidate SET closed_at = NULL WHERE id = ANY(%s)", (unstamp,))
        conn.execute("DELETE FROM junk_candidate WHERE id = ANY(%s)", ([row["id"] for row in gone],))
        named = {r[0] for r in conn.execute("SELECT folder FROM junk_candidate")}
        named |= {r[0] for r in conn.execute("SELECT folder FROM question")}
        named |= {r[0] for r in conn.execute("SELECT images FROM junk_decision WHERE images IS NOT NULL")}
        named |= {r[0] for r in conn.execute("SELECT images FROM decision WHERE images IS NOT NULL")}
    root = config.abs_path(cfg["paths"]["candidates"])
    keep_decided(cfg, conn)  # a decision's images move to decided/ before the gone rows' folders are removed
    for row in gone:
        shutil.rmtree(root / row["folder"], ignore_errors=True)
    _remove_orphans(root, named)
    return len(gone)


def _remove_orphans(root: Path, named: Container[str]) -> None:
    """Remove each folder in the candidates folder `root` that no row names (`named`) once it is ORPHAN_KEEP_S old.

    A machine may have written it and not yet recorded its row.
    """
    if root.is_dir():
        old = time.time() - ORPHAN_KEEP_S
        for entry in root.iterdir():
            if entry.name in (DECIDED, "infill-audit"):
                continue  # decisions' and infill-audit images: never swept
            if entry.is_dir() and entry.name not in named and entry.stat().st_mtime < old:
                shutil.rmtree(entry)


# ---------------------------------------------------------------- images


def fit(im: Image.Image, width: int = UNIT_WIDTH) -> Image.Image:
    """Return im scaled down to at most width wide (a candidate's stored images; the ML scorer's unit too)."""
    if im.width <= width:
        return im
    return im.resize((width, max(1, round(im.height * width / im.width))))


def _write_folder(dest: Path, unit_im: Image.Image, context_im: Image.Image, info: CandidateInfo) -> Path:
    """Write `unit.png`, `context.png`, and `info.json` into `dest`, removing partial output on any failure."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    try:
        images.save_png(fit(unit_im), dest / "unit.png")
        images.save_png(fit(context_im), dest / "context.png")
        (dest / "info.json").write_bytes(json.dumps(info, ensure_ascii=False, indent=1).encode("utf-8"))
    except BaseException:
        with contextlib.suppress(OSError):
            shutil.rmtree(dest, ignore_errors=True)
        raise
    return dest


def write_images(
    cfg: config.Config, name: str, unit_im: Image.Image, context_im: Image.Image, info: CandidateInfo
) -> Path:
    """Write a candidate's folder: unit.png, context.png, info.json (CandidateInfo).

    Replaces an older folder of the same name whole.
    """
    return _write_folder(folder(cfg, name), unit_im, context_im, info)


def decided_info(
    series_key: str,
    kind: str,
    reason: str,
    text: str,
    position: Position,
) -> CandidateInfo:
    """Return a serving-compatible `CandidateInfo` payload for a decision written directly to `decided/`."""
    return {
        "series": series_key,
        "kind": kind,
        "reason": reason,
        "text": text,
        "chapters": 1,
        "position": position,
        "removed": [],
        "cited": [],
    }


def write_decided_images(
    cfg: config.Config, name: str, unit_im: Image.Image, context_im: Image.Image, info: CandidateInfo
) -> Path:
    """Write a decision's folder directly under `paths.candidates/decided/<name>/`."""
    return _write_folder(config.abs_path(cfg["paths"]["candidates"]) / DECIDED / name, unit_im, context_im, info)


def read_info(dest: Path) -> CandidateInfo:
    """Return a candidate folder's info.json (write_images'). Unchecked."""
    return json.loads((dest / "info.json").read_bytes())


DECIDED = "decided"  # the folder in paths.candidates of the images decisions keep (never swept)


def kept_images(cfg: config.Config, name: str | None) -> str:
    """Return where a decision's kept images are: decided/<name>, else the candidate folder, else why there are none."""
    if name is None:
        return "no images kept"
    root = config.abs_path(cfg["paths"]["candidates"])
    for where_ in (root / DECIDED / name, root / name):
        if where_.is_dir():
            return f"{where_ / 'unit.png'}\t{where_ / 'context.png'}"
    return f"images missing: {name}"


def keep_decided(cfg: config.Config, conn: db.Connection) -> int:
    """Move every top-level folder a decision names and no candidate does into decided/ (its images); count them.

    A rename on the share; a folder whose copy is in decided/ already (a move cut short) is removed. Run by junk
    review's cleanup and by state reset, before either removes a folder.
    """
    root = config.abs_path(cfg["paths"]["candidates"])
    if not root.is_dir():
        return 0
    folders = [e.name for e in root.iterdir() if e.is_dir() and e.name != DECIDED]
    named = [  # a folder a candidate row still names stays: an act may reopen that candidate
        r[0]
        for r in conn.execute(
            """SELECT DISTINCT d.images FROM junk_decision d WHERE d.images = ANY(%s)
            AND NOT EXISTS (SELECT 1 FROM junk_candidate k WHERE k.folder = d.images)""",
            (folders,),
        )
    ]
    decided = root / DECIDED
    if named:
        decided.mkdir(exist_ok=True)
    for name in named:
        if (decided / name).exists():
            shutil.rmtree(root / name)
        else:
            (root / name).rename(decided / name)
    return len(named)
