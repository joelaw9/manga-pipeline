"""Propose phase: cheap reasons, lazy OCR/QR/CLIP evidence, masking, parent suppression, and sightings.

The rules (SPEC "Junk decisions", Questions & proposals):
- 7 cheap reasons: `near` (on `block` & `leaf`), `recurring` (`>= 3` distinct chapters),
  `after_credit_start`, `beside_taken` (`< 200` px norm height within `80` px norm gap), `member_of_proposed`
  (`contains junk` parents only), `shape_outlier` (`page_candidates` over `cv.end_zones`,
  excluding banded pages from `mid`, subtracting untrimmed decided `junk` `page_end` rows, and excluding
  `lone_junction` slivers from `"short"`), and `last_page_plain_colour` (`end_text_page`).
- 1-block margined-leaf lift (its sole block's reasons move onto the leaf) + skip parent ONLY when a recursive
  descendant is **proposed & undecided**.
- Lazy OCR/QR/CLIP evidence runs on every end-zone unit, every `page_end` block (including `zone == 'body'`), every
  short mid-chapter `block` (`body_block`, at most `BODY_TEXT_HEIGHT_MAX`: a site's ad line standing alone), every unit
  proposed by any cheap reason, and every undecided spot (OCR/QR on spot box, no CLIP) — skipping **only** a
  unit that, with every direct member block of a leaf, is already decided `content` by own-series non-`ml`.
- Recursive masking removes decided `junk` descendants and projected overlapping `junk` placements/spots before
  OCR/QR/CLIP; separate native and canvas-width page caches prevent mismatched-width corruption.
- Wording re-lookup iterates cleanly (up to `MAX_CONVERGE_ROUNDS`), re-extracting evidence for ancestors whose masked
  `junk` descendant set changed, recomputing cheap reasons from scratch, and extracting evidence for newly proposed
  units.
- Untrimmed page-edge-to-cut-gutter slice feeds `auto_rules.band_metrics` on `page_end` blocks so clean-gutter banners
  measure `seam_ink = 0.0`.
- Emits `scan_store.Sighting` rows for end-zone, `page_end`, decided, proposed, and suppressed-parent units plus all
  overlays (`template_id` 32-hex MD5 for placements, base64 PNG for spots), excluding uniform/unsignable and `reserve`.
"""

import re
from collections import Counter
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import (
    auto_rules,
    canvas,
    decision_store,
    junk_domains,
    keys,
    ml_scorer,
    ocr,
    propose_lookup,
    scan_store,
    segment,
)

PAGE_REVIEW_WIDTH_TOLERANCE = 0.05
PAGE_REVIEW_ASPECT_MARGIN = 0.03
SPREAD_WIDTH = (1.8, 2.2)
WIDE_SHORT = (1.3, 0.85)
CREDIT_MIN_PAGES = 2
END_PAGES = MappingProxyType(
    {
        "same_size": 0.05,
        "text_plain": 0.60,
        "text_mid": 0.11,
        "text_chroma": 0.005,
        "gray_chroma": 0.003,
        "spread_tolerance": 0.10,
    }
)


class SizeScope(NamedTuple):
    """Optional overrides for `page_candidates`: edge indexes, middle exclusions, dropped, and crop sizes."""

    edge: Sequence[int] | None = None
    mid_exclude: Container[int] | None = None
    dropped: Container[int] = ()
    cropped: Mapping[int, strip.Size] = MappingProxyType({})


def page_candidates(
    sizes: Sequence[strip.Size],
    aspects: Sequence[float] | None,
    banded: Container[int],
    joined: Container[int],
    scope: SizeScope | None = None,
) -> list[tuple[int, str]]:
    """Return edge pages whose size no middle page matches: `[(content_index, why)]`."""
    if not sizes:
        return []
    sc = scope or SizeScope()
    edge = strip.edge_indexes(len(sizes)) if sc.edge is None else sc.edge
    mid_exclude = banded if sc.mid_exclude is None else sc.mid_exclude
    kept_sizes = [sizes[i] for i in range(len(sizes)) if i not in sc.dropped] or list(sizes)
    shape = strip.chapter_shape(kept_sizes) or strip.series_shape(aspects)
    width = Counter(w for w, _ in kept_sizes).most_common(1)[0][0]
    wtol, margin = PAGE_REVIEW_WIDTH_TOLERANCE, PAGE_REVIEW_ASPECT_MARGIN
    spread_tolerance = END_PAGES["spread_tolerance"]
    edge_set = set(edge)
    mid = [
        i
        for i in range(len(sizes))
        if i not in edge_set
        and i not in mid_exclude
        and i not in joined
        and i not in sc.dropped
        and abs(sizes[i][0] / width - 1) <= wtol
    ]
    mid_a = [sizes[i][1] / sizes[i][0] for i in mid] or [shape]
    lo, hi = min(mid_a) * (1 - margin), max(mid_a) * (1 + margin)
    out: list[tuple[int, str]] = []
    for i in edge:
        if i in banded or i in joined or i in sc.dropped:
            continue
        w, h = sc.cropped.get(i, sizes[i])
        a, wr = h / w, w / width
        spread = SPREAD_WIDTH[0] <= wr <= SPREAD_WIDTH[1] or (wr > WIDE_SHORT[0] and a < WIDE_SHORT[1] * lo)
        if spread and min(mid_a) * (1 - spread_tolerance) <= 2 * a <= max(mid_a) * (1 + spread_tolerance):
            continue
        if abs(wr - 1) > wtol:
            out.append((i, "width"))
        elif not lo <= a <= hi:
            out.append((i, "tall" if a > hi else "short"))
    return out


def end_text_page(
    sizes: Sequence[strip.Size],
    texts: Mapping[int, propose_lookup.TextFeatures],
    cfg: Mapping[str, float] = END_PAGES,
) -> int | None:
    """Return the content index of the last page when it is a plain-colour credit page, else None."""
    n = len(sizes)
    if n < CREDIT_MIN_PAGES:
        return None
    last = n - 1
    (mw, mh), (w, h) = Counter(sizes).most_common(1)[0][0], sizes[last]
    f, others = texts[last], [texts[i] for i in range(max(0, n - strip.END_TAIL), last)]
    same = abs(w / mw - 1) <= cfg["same_size"] and abs((h / w) / (mh / mw) - 1) <= cfg["same_size"]
    if (
        same
        and f["plain"] >= cfg["text_plain"]
        and f["mid"] <= cfg["text_mid"]
        and f["chroma"] >= cfg["text_chroma"]
        and all(o["chroma"] < cfg["gray_chroma"] for o in others)
    ):
        return last
    return None


RECURRING_MIN = 3
BESIDE_HEIGHT_MAX = 200  # px at ocr.WIDTH (1000)
BESIDE_GAP_MAX = 80  # px at ocr.WIDTH (1000)
BODY_TEXT_HEIGHT_MAX = 200  # px at ocr.WIDTH (1000)
SEMANTIC_BLOCK_MAX_PX = ml_scorer.SEMANTIC_BLOCK_MAX_PX
MAX_CONVERGE_ROUNDS = 6

REASON_NEAR = "near"
REASON_RECURRING = "recurring"
REASON_AFTER_CREDIT = "after_credit_start"
REASON_BESIDE_TAKEN = "beside_taken"
REASON_MEMBER_OF_PROPOSED = "member_of_proposed"
REASON_SHAPE_OUTLIER = "shape_outlier"
REASON_LAST_PLAIN_COLOUR = "last_page_plain_colour"
REASON_SPOT = "spot"
REASON_KEYWORD = "keyword"
REASON_DOMAIN = "domain"
REASON_QR = "qr"
REASON_SEMANTIC = "semantic"
REASON_WORDING_SIZE = "wording_size_mismatch"
REASON_PAGE_END_TEXT = "page_end_text"
REASON_OFFERED = "offered"

STAMP_TLDS = r"(?:com|net|org|io|ink|top|me|xyz|gg|to|site|co)"
_DOTLESS_STAMP_TLDS = r"(?:com|net|org|io|ink|xyz|gg)"
_SPLIT_TLD_RE = re.compile(rf"(?i)([a-z0-9-])\s*\n\s*\.({STAMP_TLDS})\b")
_PROMO_PHRASE_RE = re.compile(
    rf"(?i)(?:(?<![a-z])(?:on\s*)?our\s*website(?![a-z])"
    rf"|(?<![a-z])visit\s*our\s*site(?![a-z])"
    rf"|thanks?\s+for\s+reading\s+this\s+chapter"
    rf"|dsc\.gg\.?/[a-z0-9-]+"
    rf"|paypal\.?me/[a-z0-9-]+"
    rf"|(?<![a-z])visit\s+[a-z0-9-]+(?:\.{STAMP_TLDS}|\.in|\s+{_DOTLESS_STAMP_TLDS})\s+to\s+read(?![a-z])"
    rf"|(?<![a-z])visit\s*[a-z0-9-]*(?:manga|scans|comic|toon)[a-z0-9-]*\s*to\s*read(?![a-z]))"
)


def join_split_tlds(text: str) -> str:
    """Join cross-line `.<tld>` continuations such as `ASURACOMIC` + newline + `.NET` into `ASURACOMIC.NET`."""
    return _SPLIT_TLD_RE.sub(r"\1.\2", text)


def has_promo_phrase(text: str) -> bool:
    """Return True when `text` matches a known scanlator/aggregator promo phrase."""
    return bool(_PROMO_PHRASE_RE.search(text))


_DEFAULT_FILL = (255, 255, 255)


class NeedsHumanError(Exception):
    """Raised when RapidOCR emits a NUL byte (chr 0) on a unit."""


class NonConvergenceError(Exception):
    """Raised when wording re-lookup fails to converge within `MAX_CONVERGE_ROUNDS`."""


class UnitEvidence(NamedTuple):
    """Lazy evidence extracted for 1 masked unit or spot (plus untrimmed `band_metrics` on `page_end` blocks)."""

    ocr_text: str
    wording: str | None
    unit_height: int
    text_hits: tuple[str, ...]
    domain_hit: bool
    qr_urls: tuple[str, ...]
    qr_junk: bool
    clip_b64: str | None
    semantic_hit: bool
    semantic_reasons: tuple[str, ...]
    band_metrics: auto_rules.BandMetrics | None
    masked_ids: frozenset[int] = frozenset()
    semantic_cited: tuple[int, ...] = ()
    semantic_own_series: bool = False
    masked_taken: tuple[tuple[int, int], ...] = ()


class Proposal(NamedTuple):
    """1 undecided proposed unit and every reason that triggered it."""

    unit_id: int
    reasons: tuple[str, ...]


class ProposeOptions(NamedTuple):
    """Inputs and injectable hooks for `propose.run`."""

    words: ocr.WordLists
    domains: Sequence[str] = junk_domains.PURE_JUNK_DOMAINS
    sightings: scan_store.SightingIndex | None = None
    current_identity: str | None = None
    known_repeating: Iterable[scan_store.Sighting] = ()
    taken_ranges: Sequence[tuple[int, int]] | None = None
    modal_width: int | None = None
    series_aspects: Sequence[float] | None = None
    lone_junction_pages: Container[int] = ()
    blank_rows: NDArray[np.bool_] | None = None
    ocr_fn: Callable[[Sequence[Image.Image]], Sequence[str]] | None = None
    qr_fn: Callable[[NDArray[np.uint8]], list[str]] = auto_rules.qr_urls
    embed_fn: Callable[[Image.Image], NDArray[np.float32]] | None = None
    semantic_fn: Callable[[NDArray[np.float32], str], ml_scorer.SemanticHit | None] | None = None
    evidence_cache: Mapping[int, UnitEvidence] | None = None
    unit_is_reserve: Callable[[segment.Unit], bool] | None = None
    precomputed_extras: propose_lookup.PageScanExtras | None = None
    prior_judgements: Mapping[int, propose_lookup.Judgement] | None = None
    prior_units: Sequence[segment.Unit] = ()
    prior_credit_start: int | None = None
    offered_ids: frozenset[int] = frozenset()
    masked_taken: Sequence[tuple[int, int]] = ()
    subsplit_clean_remainders: Container[tuple[int, int]] = ()
    split_off: Sequence[tuple[int, int]] = ()
    split_junk: Sequence[tuple[int, int]] = ()
    split_protected: Container[tuple[int, int]] = ()


class ProposeResult(NamedTuple):
    """Output of `propose.run`."""

    lookup: propose_lookup.LookupResult
    proposals: dict[int, Proposal]
    suppressed_parents: frozenset[int]
    evidence: dict[int, UnitEvidence]
    sightings: tuple[scan_store.Sighting, ...]
    skipped_ocr_ids: frozenset[int]
    split_off_ids: frozenset[int] = (
        frozenset()
    )  # units protected by `split_off` or `split_protected` (including lifted margined leaves)


def norm_height(rows_h: int, width: int) -> int:
    """Scale canvas row height `rows_h` to `ocr.WIDTH` (1000 px)."""
    if width <= 0:
        return max(1, rows_h)
    return max(1, round(rows_h * ocr.WIDTH / width))


def within_any(rows: tuple[int, int], spans: Iterable[tuple[int, int]]) -> bool:
    """Return True if `rows` lie inside 1 of `spans`."""
    return any(lo <= rows[0] and rows[1] <= hi for lo, hi in spans)


def is_split_protected(
    u: segment.Unit,
    margined_leaves: Mapping[int, int],
    by_id: Mapping[int, segment.Unit],
    split_off: Sequence[tuple[int, int]],
    split_protected: Container[tuple[int, int]],
) -> bool:
    """Return True if `u` (or, for a margined leaf, its sole block) lies in `split_off` or `split_protected`."""
    if within_any(u["rows"], split_off) or u["rows"] in split_protected:
        return True
    sole_id = margined_leaves.get(u["id"])
    if sole_id is None or (sole := by_id.get(sole_id)) is None:
        return False
    return within_any(sole["rows"], split_off) or sole["rows"] in split_protected


def body_block(u: segment.Unit, width: int, *, max_height: int | None = None) -> bool:
    """Return True for a mid-chapter `block` tall enough to hold text and at most `max_height` px at `ocr.WIDTH`."""
    if u["zone"] != "body" or u["kind"] != "block":
        return False
    height = norm_height(u["rows"][1] - u["rows"][0], width)
    return height >= ocr.MIN_OCR_PX and (max_height is None or height <= max_height)


def _norm_gap(gap_px: int, width: int) -> int:
    if width <= 0:
        return gap_px
    return round(gap_px * ocr.WIDTH / width)


def _is_own_non_ml_content(j: propose_lookup.Judgement | None) -> bool:
    return j is not None and j.nature == "content" and j.matched_by == "own" and j.determiner != "ml"


def _skip_evidence(
    u: segment.Unit,
    judgements: Mapping[int, propose_lookup.Judgement],
    by_id: Mapping[int, segment.Unit],
    members_of: Mapping[int, Sequence[int]],
) -> bool:
    """Skip OCR/QR/CLIP ONLY when the unit (and for a leaf, every member block) is own non-ML content."""
    if not _is_own_non_ml_content(judgements.get(u["id"])):
        return False
    if u["kind"] != "leaf":
        return True
    for mid in members_of.get(u["id"], ()):
        member = by_id.get(mid)
        if member is None or member["kind"] != "block":
            continue
        if not _is_own_non_ml_content(judgements.get(mid)):
            return False
    return True


def _add_reason(reasons: dict[int, list[str]], uid: int, reason: str) -> None:
    bucket = reasons.setdefault(uid, [])
    if reason not in bucket:
        bucket.append(reason)


def _lone_junction_pages(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    extra: Container[int],
) -> set[int]:
    """Derive pages adjacent to any `lone_junction` seam on a block, unioned with `opts.lone_junction_pages`."""
    out: set[int] = {lp["page"] for lp in cv.pages if lp["page"] in extra}
    if not cv.pages:
        return out
    for u in units:
        if u["kind"] != "block":
            continue
        for s in u["seams"]:
            if "lone_junction" not in s["kinds"]:
                continue
            jrow = s["row"]
            for lp in cv.pages:
                if lp["top"] == jrow or lp["top"] + lp["th"] == jrow:
                    out.add(lp["page"])
    return out


def _edge_trim_bounds(
    p_top: int,
    p_end: int,
    spans: Sequence[tuple[int, int]],
    blank_rows: NDArray[np.bool_] | None,
) -> tuple[int, int, int, int]:
    """Return `(top_edge, top_gap_end, bot_edge, bot_gap_start)` consuming only blank-bridged edge junk spans."""
    top_edge = p_top
    for a, b in spans:
        can_bridge = a <= top_edge or (blank_rows is not None and _only_blank_between(top_edge, a, blank_rows))
        if not can_bridge:
            break
        top_edge = max(top_edge, b)
    top_gap_end = top_edge
    if top_edge > p_top and blank_rows is not None:
        limit = min(p_end, len(blank_rows))
        while top_gap_end < limit and bool(blank_rows[top_gap_end]):
            top_gap_end += 1

    bot_edge = p_end
    for a, b in reversed(spans):
        can_bridge = b >= bot_edge or (blank_rows is not None and _only_blank_between(b, bot_edge, blank_rows))
        if not can_bridge:
            break
        bot_edge = min(bot_edge, a)
    bot_gap_start = bot_edge
    if bot_edge < p_end and blank_rows is not None:
        low = max(p_top, 0)
        while bot_gap_start > low and bot_gap_start - 1 < len(blank_rows) and bool(blank_rows[bot_gap_start - 1]):
            bot_gap_start -= 1
    return top_edge, top_gap_end, bot_edge, bot_gap_start


def _page_junk_spans(
    lp: canvas.CanvasPage,
    shape_units: Mapping[int, segment.Unit],
    judgements: Mapping[int, propose_lookup.Judgement],
    opts: ProposeOptions,
) -> tuple[tuple[int, int], ...]:
    p_top, p_end = lp["top"], lp["top"] + lp["th"]
    leaf_ids = {u["id"] for u in shape_units.values() if u["kind"] == "leaf" and u["page_index"] == lp["page"]}
    prior_j = opts.prior_judgements or {}
    raw: list[tuple[int, int]] = [
        (max(p_top, a), min(p_end, b)) for a, b in opts.masked_taken if b > p_top and a < p_end
    ]
    for u in shape_units.values():
        if u["kind"] != "block":
            continue
        j = judgements.get(u["id"]) or prior_j.get(u["id"])
        if j is None or j.nature != "junk":
            continue
        if j.from_parent is not None and j.from_parent in leaf_ids:
            continue
        if not any(sp["page"] == lp["page"] for sp in u["pages"]):
            continue
        u0, u1 = u["rows"]
        if u1 > p_top and u0 < p_end:
            raw.append((max(p_top, u0), min(p_end, u1)))
    return canvas.merge_spans(raw)


def _clamp_cropped_sizes(
    sizes: list[strip.Size],
    target_a: float,
    dropped: set[int],
    intervals: Mapping[int, tuple[int, int]],
) -> dict[int, strip.Size]:
    kept_for_w = [sizes[i] for i in range(len(sizes)) if i not in dropped] or list(sizes)
    modal_w = Counter(w for w, _ in kept_for_w).most_common(1)[0][0]
    cropped: dict[int, strip.Size] = {}
    for pos, (min_h, max_h) in intervals.items():
        w = sizes[pos][0]
        wr = w / modal_w
        eff_a = target_a / 2 if SPREAD_WIDTH[0] <= wr <= SPREAD_WIDTH[1] else target_a
        cropped[pos] = (w, max(min_h, min(max_h, round(w * eff_a))))
    return cropped


def page_end_scope(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    judgements: Mapping[int, propose_lookup.Judgement],
    opts: ProposeOptions,
) -> tuple[list[strip.Size], SizeScope]:
    """Return the canvas pages' sizes and the SizeScope of the page-end tests, less the rows already taken."""
    page_pos = {lp["page"]: i for i, lp in enumerate(cv.pages)}
    sizes = [(lp["w"], lp["h"]) for lp in cv.pages]
    banded_pos: set[int] = set()
    dropped: set[int] = set()
    intervals: dict[int, tuple[int, int]] = {}
    shape_units = {u["id"]: u for u in opts.prior_units}
    shape_units.update({u["id"]: u for u in units})
    for u in shape_units.values():
        if u["kind"] != "block" or u["page_end"] is None:
            continue
        for sp in u["pages"]:
            pos = page_pos.get(sp["page"])
            if pos is not None:
                banded_pos.add(pos)
    for pos, lp in enumerate(cv.pages):
        if lp["th"] <= 0:
            continue
        spans = _page_junk_spans(lp, shape_units, judgements, opts)
        if not spans:
            continue
        p_top, p_end = lp["top"], lp["top"] + lp["th"]
        top_edge, top_gap_end, bot_edge, bot_gap_start = _edge_trim_bounds(p_top, p_end, spans, opts.blank_rows)
        if top_edge <= p_top and bot_edge >= p_end:
            continue
        banded_pos.add(pos)
        if top_edge >= bot_edge or top_gap_end >= bot_gap_start:
            dropped.add(pos)
            continue
        scale = lp["h"] / lp["th"]
        min_h = max(1, lp["h"] - round((top_gap_end - p_top) * scale) - round((p_end - bot_gap_start) * scale))
        max_h = max(min_h, lp["h"] - round((top_edge - p_top) * scale) - round((p_end - bot_edge) * scale))
        intervals[pos] = (min_h, max_h)
    non_banded = [sizes[i] for i in range(len(sizes)) if i not in banded_pos and i not in dropped]
    aspects = opts.series_aspects if opts.series_aspects is not None else ([cv.page_shape] if cv.page_shape else None)
    target_a = strip.chapter_shape(non_banded) or strip.series_shape(aspects)
    cropped = _clamp_cropped_sizes(sizes, target_a, dropped, intervals)
    edge_pos = sorted({*cv.end_zones.first_pages, *cv.end_zones.last_pages})
    return sizes, SizeScope(edge=edge_pos, mid_exclude=banded_pos, dropped=dropped, cropped=cropped)


def _shape_outlier_reasons(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    judgements: Mapping[int, propose_lookup.Judgement],
    opts: ProposeOptions,
    reasons: dict[int, list[str]],
) -> None:
    """Call `page_candidates` with `cv.end_zones`, `mid_exclude` bands, and untrimmed junk subtraction."""
    if cv.layout != "pages" or not cv.pages:
        return
    leaves_by_page: dict[int, segment.Unit] = {
        u["page_index"]: u for u in units if u["kind"] == "leaf" and u["page_index"] is not None
    }
    sizes, scope = page_end_scope(cv, units, judgements, opts)
    aspects = opts.series_aspects if opts.series_aspects is not None else ([cv.page_shape] if cv.page_shape else None)
    lone_pages = _lone_junction_pages(cv, units, opts.lone_junction_pages)
    for pos, why in page_candidates(sizes, aspects, (), (), scope=scope):
        page_idx = cv.pages[pos]["page"]
        leaf = leaves_by_page.get(page_idx)
        if leaf is None or leaf["id"] in judgements:
            continue
        if why == "short" and page_idx in lone_pages:
            continue
        _add_reason(reasons, leaf["id"], REASON_SHAPE_OUTLIER)


def _last_page_plain_colour_reason(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    extras: propose_lookup.PageScanExtras,
    judgements: Mapping[int, propose_lookup.Judgement],
    reasons: dict[int, list[str]],
) -> None:
    if cv.layout != "pages" or not cv.pages:
        return
    tail_pages = {cv.pages[i]["page"] for i in range(max(0, len(cv.pages) - strip.END_TAIL), len(cv.pages))}
    if not tail_pages.issubset(extras.text_features):
        return
    pos_features = {
        i: extras.text_features[lp["page"]] for i, lp in enumerate(cv.pages) if lp["page"] in extras.text_features
    }
    sizes = [(lp["w"], lp["h"]) for lp in cv.pages]
    hit_pos = end_text_page(sizes, pos_features)
    if hit_pos is None:
        return
    page_idx = cv.pages[hit_pos]["page"]
    for u in units:
        if u["kind"] == "leaf" and u["page_index"] == page_idx and u["id"] not in judgements:
            _add_reason(reasons, u["id"], REASON_LAST_PLAIN_COLOUR)


def _only_blank_between(lo: int, hi: int, blank_rows: NDArray[np.bool_] | None) -> bool:
    if blank_rows is None or hi <= lo:
        return True
    s = max(0, lo)
    e = min(len(blank_rows), hi)
    return e <= s or bool(blank_rows[s:e].all())


def _within_gap(
    rows: tuple[int, int],
    anchor: tuple[int, int],
    width: int,
    blank_rows: NDArray[np.bool_] | None,
) -> bool:
    r0, r1 = rows
    a0, a1 = anchor
    if r1 <= a0:
        return _norm_gap(a0 - r1, width) <= BESIDE_GAP_MAX and _only_blank_between(r1, a0, blank_rows)
    if a1 <= r0:
        return _norm_gap(r0 - a1, width) <= BESIDE_GAP_MAX and _only_blank_between(a1, r0, blank_rows)
    return False


def default_taken_ranges(
    units: Sequence[segment.Unit],
    lookup: propose_lookup.LookupResult,
) -> tuple[tuple[int, int], ...]:
    """Return rows of non-repeating `ground == 'own'` decided `junk` units."""
    wm = lookup.repeating.watermark_unit_ids
    return tuple(
        u["rows"]
        for u in units
        if u["ground"] == "own"
        and u["id"] not in wm
        and u["parent"] not in wm
        and (j := lookup.judgements.get(u["id"])) is not None
        and j.nature == "junk"
        and j.from_parent not in wm
    )


def _beside_taken_reasons(
    units: Sequence[segment.Unit],
    lookup: propose_lookup.LookupResult,
    opts: ProposeOptions,
    width: int,
    reasons: dict[int, list[str]],
) -> None:
    """Mark small own units (`norm_h < 200`) within `80` px norm gap of non-repeating taken rows."""
    anchors = list(default_taken_ranges(units, lookup) if opts.taken_ranges is None else opts.taken_ranges)
    if not anchors:
        return
    judgements = lookup.judgements
    eligible = [
        u
        for u in units
        if u["ground"] == "own"
        and u["id"] not in judgements
        and norm_height(u["rows"][1] - u["rows"][0], width) < BESIDE_HEIGHT_MAX
    ]
    changed = True
    marked: set[int] = set()
    while changed:
        changed = False
        for u in eligible:
            if u["id"] in marked:
                continue
            if any(_within_gap(u["rows"], a, width, opts.blank_rows) for a in anchors):
                _add_reason(reasons, u["id"], REASON_BESIDE_TAKEN)
                marked.add(u["id"])
                anchors.append(u["rows"])
                changed = True


def _add_unit_cheap_reasons(
    u: segment.Unit,
    judgements: Mapping[int, propose_lookup.Judgement],
    credit_start: int | None,
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
) -> list[str]:
    found: list[str] = []
    sig = images.sig_from_str(u["signature"])
    is_clean_remainder = u["rows"] in opts.subsplit_clean_remainders
    near = decisions.near(sig)
    if near is not None and not (is_clean_remainder and near.row.nature == "contains junk"):
        found.append(REASON_NEAR)
    if (
        opts.sightings is not None
        and opts.sightings.count_sig(sig, current_identity=opts.current_identity) >= RECURRING_MIN
    ):
        found.append(REASON_RECURRING)
    if credit_start is not None and u["ground"] == "own" and u["zone"] == "last" and u["rows"][0] >= credit_start:
        found.append(REASON_AFTER_CREDIT)
    parent_id = u["parent"]
    if parent_id is not None and not is_clean_remainder:
        pj = judgements.get(parent_id)
        if pj is not None and pj.nature == "contains junk":
            found.append(REASON_MEMBER_OF_PROPOSED)
    if within_any(u["rows"], opts.split_junk) or u["rows"] in opts.split_protected:
        found.append(REASON_KEYWORD)
    return found


def _cheap_reasons(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    lookup: propose_lookup.LookupResult,
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
) -> dict[int, list[str]]:
    """Compute all 7 cheap proposal reasons plus undecided spots (pure over `lookup`)."""
    reasons: dict[int, list[str]] = {}
    judgements = lookup.judgements
    cur_cs = lookup.repeating.credit_start
    if opts.prior_credit_start is None:
        credit_start = cur_cs
    elif cur_cs is None:
        credit_start = opts.prior_credit_start
    else:
        credit_start = min(opts.prior_credit_start, cur_cs)

    for u in units:
        if u["id"] in judgements:
            continue
        for reason in _add_unit_cheap_reasons(u, judgements, credit_start, decisions, opts):
            _add_reason(reasons, u["id"], reason)

    for s in lookup.extras.spots:
        if s["id"] not in judgements:
            _add_reason(reasons, s["id"], REASON_SPOT)

    _beside_taken_reasons(units, lookup, opts, cv.width, reasons)
    _shape_outlier_reasons(cv, units, judgements, opts, reasons)
    _last_page_plain_colour_reason(cv, units, lookup.extras, judgements, reasons)
    for uid in opts.offered_ids:
        if uid not in judgements:
            _add_reason(reasons, uid, REASON_OFFERED)
    return reasons


def _recursive_descendants(uid: int, members_of: Mapping[int, Sequence[int]]) -> list[int]:
    out: list[int] = []
    stack = list(members_of.get(uid, ()))
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        out.append(cur)
        stack.extend(members_of.get(cur, ()))
    return out


def _border_fill(arr: NDArray[np.uint8]) -> tuple[int, int, int]:
    if arr.size == 0:
        return _DEFAULT_FILL
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    med = np.median(border, axis=0)
    return (round(float(med[0])), round(float(med[1])), round(float(med[2])))


def _extend_into_blank(
    arr: NDArray[np.uint8],
    y: int,
    direction: int,
    edge_delta: int = auto_rules.PLAIN_DELTA,
) -> int:
    """Extend a cut row index into adjacent uniform blank rows (clean gutter -> `seam_ink = 0.0`)."""
    h = arr.shape[0]
    cur = y if direction > 0 else y - 1
    probe = cur + direction
    if h == 0 or not (0 <= cur < h) or not (0 <= probe < h):
        return y
    bg_row = arr[cur].astype(np.float32)
    bg = np.median(bg_row, axis=0)
    cur_plain_ok = float((np.abs(bg_row - bg).max(axis=1) <= edge_delta).mean()) >= 1.0 - 0.02
    probe_gray = arr[probe].astype(np.float32)
    p_bg = np.median(probe_gray, axis=0)
    plain_ok = float((np.abs(probe_gray - p_bg).max(axis=1) <= edge_delta).mean()) >= 1.0 - 0.02
    if not cur_plain_ok or not plain_ok or float(np.abs(probe_gray - bg).max(axis=1).mean()) > edge_delta:
        return y
    end = probe
    count = 0
    max_ext = max(auto_rules.SEAM_ROWS * 2, 16)
    while 0 <= end < h and count < max_ext:
        row = arr[end].astype(np.float32)
        if float((np.abs(row - p_bg).max(axis=1) <= edge_delta).mean()) < 1.0 - 0.02:
            break
        end += direction
        count += 1
    if count == 0:
        return y
    take = min(auto_rules.SEAM_ROWS - 1, count)
    return (cur + 1 + take) if direction > 0 else max(0, cur - take)


def _untrimmed_band_metrics(
    cv: canvas.Canvas,
    u: segment.Unit,
    native_cache: dict[str, Image.Image],
) -> auto_rules.BandMetrics | None:
    """Compute `auto_rules.band_metrics` from native page edge through the cut seam (extending into clean gutters)."""
    if u["page_end"] is None or not u["pages"]:
        return None
    sp = u["pages"][0] if u["page_end"] == "top" else u["pages"][-1]
    lp = next((p for p in cv.pages if p["page"] == sp["page"]), None)
    if lp is None:
        return None
    im = native_cache.get(lp["path"])
    if im is None:
        im = strip.open_page(lp["path"])
        native_cache[lp["path"]] = im
    arr = np.asarray(im)
    if u["page_end"] == "top":
        y0 = 0
        y1 = _extend_into_blank(arr, sp["y1"], 1)
    else:
        y0 = _extend_into_blank(arr, sp["y0"], -1)
        y1 = lp["h"]
    y0 = max(0, min(y0, arr.shape[0]))
    y1 = max(y0, min(y1, arr.shape[0]))
    return auto_rules.band_metrics(arr[y0:y1])


class _EvidenceContext(NamedTuple):
    cv: canvas.Canvas
    by_id: Mapping[int, segment.Unit]
    lookup: propose_lookup.LookupResult
    opts: ProposeOptions
    render_cache: dict[str, Image.Image]
    native_cache: dict[str, Image.Image]


def _maskable_descendant_ids(ctx: _EvidenceContext, u: segment.Unit) -> list[int]:
    """Return strict descendant `junk` unit IDs not inherited from `u` or an ancestor of `u`."""
    desc_ids = set(_recursive_descendants(u["id"], ctx.lookup.members_of))
    judgements = ctx.lookup.judgements
    return [
        did
        for did in desc_ids
        if did in ctx.by_id
        and (dj := judgements.get(did)) is not None
        and dj.nature == "junk"
        and (dj.from_parent is None or dj.from_parent in desc_ids)
    ]


def _masked_junk_ids(ctx: _EvidenceContext, u: segment.Unit) -> frozenset[int]:
    """Return the exact set of decided `junk` descendant/overlapping-overlay IDs masked on unit `u`."""
    r0, r1 = u["rows"]
    judgements = ctx.lookup.judgements
    ids: set[int] = set(_maskable_descendant_ids(ctx, u))
    for overlay in (*ctx.lookup.extras.placements, *ctx.lookup.extras.spots):
        oj = judgements.get(overlay["id"])
        if oj is None or oj.nature != "junk":
            continue
        pr0, pr1 = overlay["rows"]
        if pr1 > r0 and pr0 < r1:
            ids.add(overlay["id"])
    return frozenset(ids)


def _mask_overlay_box(
    arr: NDArray[np.uint8],
    ctx: _EvidenceContext,
    overlay: propose_lookup.Placement | propose_lookup.Spot,
    unit_rows: tuple[int, int],
    fill: tuple[int, int, int],
) -> None:
    lp = next((p for p in ctx.cv.pages if p["page"] == overlay["page"]), None)
    if lp is None or lp["w"] <= 0 or lp["th"] <= 0:
        return
    bx0, by0, bx1, by1 = overlay["box"]
    cy0 = max(0, by0)
    cy1 = min(lp["h"], by1)
    if cy0 >= cy1:
        return
    pr0, pr1 = canvas.from_page_span(ctx.cv, overlay["page"], cy0, cy1)
    r0, r1 = unit_rows
    if pr1 <= r0 or pr0 >= r1:
        return
    h_px, w_px = arr.shape[:2]
    x0 = max(0, min(w_px, round(bx0 * w_px / lp["w"])))
    x1 = max(0, min(w_px, round(bx1 * w_px / lp["w"])))
    y0 = max(0, pr0 - r0)
    y1 = min(h_px, pr1 - r0)
    if x0 < x1 and y0 < y1:
        arr[y0:y1, x0:x1] = fill


def _masked_taken_for(ctx: _EvidenceContext, u: segment.Unit) -> tuple[tuple[int, int], ...]:
    """Return merged rows of `opts.masked_taken` overlapping `u`, skipping self-masking of removed junk units."""
    r0, r1 = u["rows"]
    merged = canvas.merge_spans([(max(r0, a), min(r1, b)) for a, b in ctx.opts.masked_taken if b > r0 and a < r1])
    if not merged:
        return ()
    # Because spans are filtered and clamped to [r0, r1), sibling spans outside u cannot appear in merged.
    j = ctx.lookup.judgements.get(u["id"]) or (ctx.opts.prior_judgements or {}).get(u["id"])
    if j is not None and j.nature == "junk" and merged == ((r0, r1),):
        return ()
    return merged


def _render_masked_full(
    ctx: _EvidenceContext,
    u: segment.Unit,
    mask_taken: tuple[tuple[int, int], ...],
) -> Image.Image:
    """Render masked image covering junk descendants, overlapping junk overlays, and prior removed rows."""
    r0, r1 = u["rows"]
    im = canvas.render_rows(ctx.cv, r0, r1, ctx.render_cache)
    arr = np.array(im, copy=True)
    h_px = arr.shape[0]
    fill = _border_fill(arr)
    judgements = ctx.lookup.judgements

    for did in _maskable_descendant_ids(ctx, u):
        child_u = ctx.by_id[did]
        y0 = max(0, child_u["rows"][0] - r0)
        y1 = min(h_px, child_u["rows"][1] - r0)
        if y0 < y1:
            arr[y0:y1, :] = fill

    for a, b in mask_taken:
        y0 = max(0, a - r0)
        y1 = min(h_px, b - r0)
        if y0 < y1:
            arr[y0:y1, :] = fill

    for overlay in (*ctx.lookup.extras.placements, *ctx.lookup.extras.spots):
        oj = judgements.get(overlay["id"])
        if oj is None or oj.nature != "junk":
            continue
        _mask_overlay_box(arr, ctx, overlay, (r0, r1), fill)

    return Image.fromarray(arr, "RGB")


class _PendingUnit(NamedTuple):
    unit: segment.Unit
    mask_ids: frozenset[int]
    mask_taken: tuple[tuple[int, int], ...]
    nh: int
    masked: Image.Image


class _PendingSpot(NamedTuple):
    spot: propose_lookup.Spot
    nh: int
    crop: Image.Image


def _prepare_unit(
    ctx: _EvidenceContext,
    u: segment.Unit,
    mask_ids: frozenset[int],
    mask_taken: tuple[tuple[int, int], ...],
) -> _PendingUnit:
    nh = norm_height(u["rows"][1] - u["rows"][0], ctx.cv.width)
    masked = _render_masked_full(ctx, u, mask_taken)
    return _PendingUnit(u, mask_ids, mask_taken, nh, masked)


def _prepare_spot(ctx: _EvidenceContext, spot: propose_lookup.Spot) -> _PendingSpot | UnitEvidence:
    lp = next((p for p in ctx.cv.pages if p["page"] == spot["page"]), None)
    if lp is None:
        return UnitEvidence(
            ocr_text="",
            wording=None,
            unit_height=1,
            text_hits=(),
            domain_hit=False,
            qr_urls=(),
            qr_junk=False,
            clip_b64=None,
            semantic_hit=False,
            semantic_reasons=(),
            band_metrics=None,
        )
    im = ctx.native_cache.get(lp["path"])
    if im is None:
        im = strip.open_page(lp["path"])
        ctx.native_cache[lp["path"]] = im
    bx0, by0, bx1, by1 = spot["box"]
    crop = im.crop((max(0, bx0), max(0, by0), min(im.width, bx1), min(im.height, by1)))
    nh = norm_height(max(1, crop.height), lp["w"])
    return _PendingSpot(spot, nh, crop)


def _finish_unit(ctx: _EvidenceContext, item: _PendingUnit, raw_text: str) -> UnitEvidence:
    opts = ctx.opts
    u = item.unit
    uid = u["id"]
    if "\x00" in raw_text:
        msg = f"RapidOCR returned NUL byte on unit {uid}"
        raise NeedsHumanError(msg)

    # A site's text also stands over art, which a wording match says nothing of: a split-off piece goes by its picture.
    wording = (
        None
        if is_split_protected(u, ctx.lookup.margined_leaves, ctx.by_id, ctx.opts.split_off, ctx.opts.split_protected)
        else keys.wording_key(raw_text)
    )
    hits = tuple(ocr.text_hits(raw_text, item.nh, opts.words)) if raw_text else ()
    suppressed = bool(raw_text) and ocr.is_suppressed(raw_text, opts.words)
    domain_hit = bool(raw_text) and not suppressed and auto_rules.matches_junk_domain(raw_text, opts.domains)

    qr_list = tuple(opts.qr_fn(np.asarray(item.masked)))
    qr_hit = bool(qr_list) and not suppressed and auto_rules.qr_is_junk(qr_list, opts.domains)

    clip_b64: str | None = None
    clip_eligible = u["kind"] == "leaf" or (u["kind"] == "block" and item.nh <= SEMANTIC_BLOCK_MAX_PX)
    if clip_eligible and opts.embed_fn is not None:
        emb = opts.embed_fn(item.masked)
        clip_b64 = ml_scorer.encode_embedding(emb.astype(np.float16).tobytes())

    b_metrics = _untrimmed_band_metrics(ctx.cv, u, ctx.native_cache)
    return UnitEvidence(
        ocr_text=raw_text,
        wording=wording,
        unit_height=item.nh,
        text_hits=hits,
        domain_hit=domain_hit,
        qr_urls=qr_list,
        qr_junk=qr_hit,
        clip_b64=clip_b64,
        semantic_hit=False,
        semantic_reasons=(),
        band_metrics=b_metrics,
        masked_ids=item.mask_ids,
        masked_taken=item.mask_taken,
    )


def _finish_spot(ctx: _EvidenceContext, item: _PendingSpot, raw_text: str) -> UnitEvidence:
    opts = ctx.opts
    spot = item.spot
    if "\x00" in raw_text:
        msg = f"RapidOCR returned NUL byte on spot {spot['id']}"
        raise NeedsHumanError(msg)
    wording = keys.wording_key(raw_text)
    hits = tuple(ocr.text_hits(raw_text, item.nh, opts.words)) if raw_text else ()
    suppressed = bool(raw_text) and ocr.is_suppressed(raw_text, opts.words)
    domain_hit = bool(raw_text) and not suppressed and auto_rules.matches_junk_domain(raw_text, opts.domains)
    qr_list = tuple(opts.qr_fn(np.asarray(item.crop)))
    qr_hit = bool(qr_list) and not suppressed and auto_rules.qr_is_junk(qr_list, opts.domains)
    return UnitEvidence(
        ocr_text=raw_text,
        wording=wording,
        unit_height=item.nh,
        text_hits=hits,
        domain_hit=domain_hit,
        qr_urls=qr_list,
        qr_junk=qr_hit,
        clip_b64=None,
        semantic_hit=False,
        semantic_reasons=(),
        band_metrics=None,
    )


def _has_promo_hit(u: segment.Unit, ev: UnitEvidence, words: ocr.WordLists) -> bool:
    return (
        bool(ev.ocr_text)
        and u["zone"] != "body"
        and not ocr.is_suppressed(ev.ocr_text, words)
        and has_promo_phrase(join_split_tlds(ev.ocr_text))
    )


def _unit_evidence_reasons(
    u: segment.Unit,
    ev: UnitEvidence,
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
) -> list[str]:
    found: list[str] = []
    if ev.domain_hit:
        found.append(REASON_DOMAIN)
    if ev.qr_junk:
        found.append(REASON_QR)
    if ev.text_hits or _has_promo_hit(u, ev, opts.words):
        found.append(REASON_PAGE_END_TEXT if u["page_end"] is not None else REASON_KEYWORD)
    if ev.semantic_hit:
        found.append(REASON_SEMANTIC)
    if ev.wording is not None:
        if (
            opts.sightings is not None
            and opts.sightings.count_wording(ev.wording, current_identity=opts.current_identity) >= RECURRING_MIN
        ):
            found.append(REASON_RECURRING)
        ukind = "page_end" if u["page_end"] is not None else u["kind"]
        if decisions.decide_unit(
            ukind, wording=ev.wording, unit_height=ev.unit_height
        ) is None and decisions.has_wording_any_height(ev.wording):
            found.append(REASON_WORDING_SIZE)
    return found


def _apply_semantic_lookup(
    undecided: Sequence[segment.Unit],
    evidence: dict[int, UnitEvidence],
    semantic_fn: Callable[[NDArray[np.float32], str], ml_scorer.SemanticHit | None] | None,
) -> None:
    """Evaluate `semantic_fn` post-convergence on undecided units carrying a cached CLIP embedding."""
    if semantic_fn is None:
        return
    for u in undecided:
        uid = u["id"]
        ev = evidence.get(uid)
        if ev is None or ev.clip_b64 is None:
            continue
        emb = ml_scorer.decode_embedding(ev.clip_b64)
        sh = semantic_fn(emb, u["kind"])
        if sh is not None:
            evidence[uid] = ev._replace(
                semantic_hit=True,
                semantic_reasons=tuple(sh.reasons),
                semantic_cited=tuple(sh.cited),
                semantic_own_series=sh.own_series,
            )
        elif ev.semantic_hit or ev.semantic_reasons or ev.semantic_cited or ev.semantic_own_series:
            evidence[uid] = ev._replace(
                semantic_hit=False,
                semantic_reasons=(),
                semantic_cited=(),
                semantic_own_series=False,
            )


def _apply_evidence_reasons(
    units: Sequence[segment.Unit],
    evidence: Mapping[int, UnitEvidence],
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
    reasons: dict[int, list[str]],
) -> None:
    """Attach OCR/QR/CLIP/wording-recurrence/size-mismatch reasons to undecided units."""
    for u in units:
        ev = evidence.get(u["id"])
        if ev is None:
            continue
        for reason in _unit_evidence_reasons(u, ev, decisions, opts):
            _add_reason(reasons, u["id"], reason)


def _filter_art_page_end(
    units: Sequence[segment.Unit],
    evidence: Mapping[int, UnitEvidence],
    judgements: Mapping[int, propose_lookup.Judgement],
    opts: ProposeOptions,
    reasons: dict[int, list[str]],
) -> None:
    """On `pages`, keep only `recurring` on art `page_end` blocks with `seam_ink > 0.25` and no text/domain/QR."""
    for u in units:
        uid = u["id"]
        if (
            u["page_end"] is None
            or uid in judgements
            or uid not in reasons
            or within_any(u["rows"], opts.split_junk)
            or u["rows"] in opts.split_protected
        ):
            continue
        ev = evidence.get(uid)
        if ev is None or ev.band_metrics is None:
            continue
        if (
            ev.band_metrics["seam_ink"] > auto_rules.BAND_KEEP_SEAM_MIN
            and not ev.text_hits
            and not _has_promo_hit(u, ev, opts.words)
            and not ev.domain_hit
            and not ev.qr_junk
        ):
            kept = [r for r in reasons[uid] if r in (REASON_RECURRING, REASON_OFFERED)]
            if kept:
                reasons[uid] = kept
            else:
                del reasons[uid]


def _lift_margined_leaf_reasons(
    margined_leaves: Mapping[int, int],
    judgements: Mapping[int, propose_lookup.Judgement],
    reasons: dict[int, list[str]],
    evidence: dict[int, UnitEvidence],
) -> None:
    """Lift an undecided sole block's reasons and semantic metadata onto its undecided margined leaf."""
    for leaf_id, block_id in margined_leaves.items():
        if leaf_id in judgements or block_id in judgements or block_id not in reasons:
            continue
        lifted = reasons.pop(block_id)
        for reason in lifted:
            _add_reason(reasons, leaf_id, reason)
        if (
            REASON_SEMANTIC in lifted
            and (blk_ev := evidence.get(block_id)) is not None
            and (leaf_ev := evidence.get(leaf_id)) is not None
        ):
            merged_reasons = tuple(dict.fromkeys((*leaf_ev.semantic_reasons, *blk_ev.semantic_reasons)))
            merged_cited = tuple(dict.fromkeys((*leaf_ev.semantic_cited, *blk_ev.semantic_cited)))
            evidence[leaf_id] = leaf_ev._replace(
                semantic_hit=leaf_ev.semantic_hit or blk_ev.semantic_hit,
                semantic_reasons=merged_reasons,
                semantic_cited=merged_cited,
                semantic_own_series=leaf_ev.semantic_own_series or blk_ev.semantic_own_series,
            )


def _suppress_parents(
    units: Sequence[segment.Unit],
    raw_reasons: Mapping[int, list[str]],
    judgements: Mapping[int, propose_lookup.Judgement],
    members_of: Mapping[int, Sequence[int]],
) -> tuple[dict[int, Proposal], frozenset[int]]:
    """Skip proposing a parent ONLY when at least 1 recursive descendant is proposed & undecided."""
    proposals: dict[int, Proposal] = {}
    suppressed: set[int] = set()
    for u in units:
        uid = u["id"]
        if uid in judgements or uid not in raw_reasons:
            continue
        descs = _recursive_descendants(uid, members_of)
        if any(d in raw_reasons and d not in judgements for d in descs):
            suppressed.add(uid)
            continue
        proposals[uid] = Proposal(uid, tuple(raw_reasons[uid]))
    return proposals, frozenset(suppressed)


def _emit_sighting(
    seen: set[tuple[str, str]],
    out: list[scan_store.Sighting],
    kind: str,
    value: str,
) -> None:
    pair = (kind, value)
    if pair not in seen:
        seen.add(pair)
        out.append(scan_store.Sighting(kind, value))


def _collect_sightings(
    units: Sequence[segment.Unit],
    lookup: propose_lookup.LookupResult,
    proposals: Mapping[int, Proposal],
    suppressed_parents: frozenset[int],
    evidence: Mapping[int, UnitEvidence],
) -> tuple[scan_store.Sighting, ...]:
    """Emit sightings for end-zone, `page_end`, decided, proposed, and suppressed-parent units plus all overlays."""
    seen: set[tuple[str, str]] = set()
    out: list[scan_store.Sighting] = []
    active_ids = set(lookup.judgements) | set(proposals) | suppressed_parents
    for u in units:
        uid = u["id"]
        include = uid in active_ids or u["zone"] != "body" or u["page_end"] is not None
        if not include:
            continue
        if not images.unsignable(images.sig_from_str(u["signature"])):
            _emit_sighting(seen, out, "signature", u["signature"])
        ev = evidence.get(uid)
        if ev is not None and ev.wording is not None:
            _emit_sighting(seen, out, "wording", ev.wording)
    for p in lookup.extras.placements:
        _emit_sighting(seen, out, "template", p["template_id"])
    for s in lookup.extras.spots:
        _emit_sighting(seen, out, "template", s["template"])
    return tuple(out)


def _run_ocr_batch(
    ocr_fn: Callable[[Sequence[Image.Image]], Sequence[str]] | None,
    ocr_images: Sequence[Image.Image],
) -> list[str]:
    if not ocr_images or ocr_fn is None:
        return [""] * len(ocr_images)
    raw_texts = list(ocr_fn(ocr_images))
    if len(raw_texts) != len(ocr_images):
        msg = f"ocr_fn returned {len(raw_texts)} text(s) for {len(ocr_images)} image(s)"
        raise ValueError(msg)
    return raw_texts


def _gather_pending_evidence(
    ctx: _EvidenceContext,
    units: Sequence[segment.Unit],
    reasons: Mapping[int, list[str]],
    evidence: dict[int, UnitEvidence],
    skipped_ocr: set[int],
) -> tuple[list[_PendingUnit], list[_PendingSpot]]:
    pending_units: list[_PendingUnit] = []
    pending_spots: list[_PendingSpot] = []
    for u in units:
        uid = u["id"]
        if not (
            u["zone"] != "body"
            or u["page_end"] is not None
            or uid in reasons
            or body_block(u, ctx.cv.width, max_height=BODY_TEXT_HEIGHT_MAX)
        ):
            continue
        if _skip_evidence(u, ctx.lookup.judgements, ctx.by_id, ctx.lookup.members_of):
            if uid not in evidence:
                skipped_ocr.add(uid)
            continue
        mask_ids = _masked_junk_ids(ctx, u)
        mask_taken = _masked_taken_for(ctx, u)
        cached = evidence.get(uid)
        if cached is not None and cached.masked_ids == mask_ids and cached.masked_taken == mask_taken:
            continue
        pending_units.append(_prepare_unit(ctx, u, mask_ids, mask_taken))
    for s in ctx.lookup.extras.spots:
        sid = s["id"]
        if sid in ctx.lookup.judgements or sid in evidence:
            continue
        prepared = _prepare_spot(ctx, s)
        if isinstance(prepared, UnitEvidence):
            evidence[sid] = prepared
        else:
            pending_spots.append(prepared)
    return pending_units, pending_spots


def _collect_needed_evidence(
    ctx: _EvidenceContext,
    units: Sequence[segment.Unit],
    reasons: Mapping[int, list[str]],
    evidence: dict[int, UnitEvidence],
    skipped_ocr: set[int],
) -> None:
    """Extract/re-extract evidence for needing units whose mask set changed, plus undecided spots (1 OCR batch)."""
    pending_units, pending_spots = _gather_pending_evidence(ctx, units, reasons, evidence, skipped_ocr)
    ocr_images = [*(item.masked for item in pending_units), *(item.crop for item in pending_spots)]
    raw_texts = _run_ocr_batch(ctx.opts.ocr_fn, ocr_images)
    unit_count = len(pending_units)
    for item, raw_text in zip(pending_units, raw_texts[:unit_count], strict=True):
        evidence[item.unit["id"]] = _finish_unit(ctx, item, raw_text)
    for item, raw_text in zip(pending_spots, raw_texts[unit_count:], strict=True):
        evidence[item.spot["id"]] = _finish_spot(ctx, item, raw_text)


def _merge_prior(
    judgements: dict[int, propose_lookup.Judgement],
    active_ids: Container[int],
    prior: Mapping[int, propose_lookup.Judgement] | None,
) -> dict[int, propose_lookup.Judgement]:
    if not prior:
        return judgements
    merged = dict(judgements)
    for uid, j in prior.items():
        if uid in active_ids and uid not in merged:
            merged[uid] = j
    return merged


def _initial_lookup(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
    active_ids: Container[int],
) -> propose_lookup.LookupResult:
    if opts.precomputed_extras is None:
        lookup_opts = propose_lookup.RunOptions(known_repeating=opts.known_repeating, modal_width=opts.modal_width)
        lookup = propose_lookup.run(cv, units, decisions, lookup_opts)
    else:
        extras = opts.precomputed_extras
        j_init = propose_lookup.lookup_units(units, extras, decisions)
        margined = propose_lookup.find_margined_leaves(units)
        parent_of, members_of = propose_lookup.build_hierarchy(units, extras)
        rep = propose_lookup.compute_repeating_and_credit_start(units, j_init, known_repeating=opts.known_repeating)
        lookup = propose_lookup.LookupResult(j_init, margined, parent_of, members_of, extras, rep)
    merged = _merge_prior(lookup.judgements, active_ids, opts.prior_judgements)
    if merged == lookup.judgements:
        return lookup
    rep = propose_lookup.compute_repeating_and_credit_start(units, merged, known_repeating=opts.known_repeating)
    return propose_lookup.LookupResult(
        merged, lookup.margined_leaves, lookup.parent_of, lookup.members_of, lookup.extras, rep
    )


def _apply_spot_evidence_reasons(
    spots: Sequence[propose_lookup.Spot],
    evidence: Mapping[int, UnitEvidence],
    judgements: Mapping[int, propose_lookup.Judgement],
    reasons: dict[int, list[str]],
) -> None:
    for s in spots:
        sid = s["id"]
        if sid in judgements:
            continue
        ev = evidence.get(sid)
        if ev is None:
            continue
        if ev.domain_hit:
            _add_reason(reasons, sid, REASON_DOMAIN)
        if ev.qr_junk:
            _add_reason(reasons, sid, REASON_QR)
        if ev.text_hits:
            _add_reason(reasons, sid, REASON_KEYWORD)


def _scrub_protected_wordings(
    units: Sequence[segment.Unit],
    margined_leaves: Mapping[int, int],
    by_id: Mapping[int, segment.Unit],
    opts: ProposeOptions,
    evidence: dict[int, UnitEvidence],
) -> None:
    for u in units:
        uid = u["id"]
        if not is_split_protected(u, margined_leaves, by_id, opts.split_off, opts.split_protected):
            continue
        ev = evidence.get(uid)
        if ev is not None and ev.wording is not None:
            evidence[uid] = ev._replace(wording=None)


def run(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
) -> ProposeResult:
    """Execute the full propose pass, converging masks and cheap reasons across wording re-lookup."""
    by_id = {u["id"]: u for u in units}
    base_active: set[int] = set(by_id)
    if opts.precomputed_extras is not None:
        base_active.update(p["id"] for p in opts.precomputed_extras.placements)
        base_active.update(s["id"] for s in opts.precomputed_extras.spots)
    lookup = _initial_lookup(cv, units, decisions, opts, base_active)
    active_ids = set(by_id) | {p["id"] for p in lookup.extras.placements} | {s["id"] for s in lookup.extras.spots}

    skipped_ocr: set[int] = set()
    evidence: dict[int, UnitEvidence] = dict(opts.evidence_cache) if opts.evidence_cache else {}
    render_cache: dict[str, Image.Image] = {}
    native_cache: dict[str, Image.Image] = {}
    reasons: dict[int, list[str]] = {}
    converged = False

    for _ in range(MAX_CONVERGE_ROUNDS):
        skipped_ocr = set()
        reasons = _cheap_reasons(cv, units, lookup, decisions, opts)
        ctx = _EvidenceContext(cv, by_id, lookup, opts, render_cache, native_cache)
        _collect_needed_evidence(ctx, units, reasons, evidence, skipped_ocr)
        _scrub_protected_wordings(units, lookup.margined_leaves, by_id, opts, evidence)
        wordings = {uid: (ev.wording, ev.unit_height) for uid, ev in evidence.items() if ev.wording is not None}
        new_judgements = _merge_prior(
            propose_lookup.lookup_units(units, lookup.extras, decisions, wordings=wordings),
            active_ids,
            opts.prior_judgements,
        )
        new_repeating = propose_lookup.compute_repeating_and_credit_start(
            units, new_judgements, known_repeating=opts.known_repeating
        )
        j_changed = new_judgements != lookup.judgements or new_repeating != lookup.repeating
        lookup = propose_lookup.LookupResult(
            new_judgements, lookup.margined_leaves, lookup.parent_of, lookup.members_of, lookup.extras, new_repeating
        )
        # Unchanged lookup guarantees identical _cheap_reasons and _masked_junk_ids, so another round is a no-op.
        if not j_changed:
            converged = True
            break

    if not converged:
        msg = f"propose failed to converge within {MAX_CONVERGE_ROUNDS} rounds"
        raise NonConvergenceError(msg)

    reasons = _cheap_reasons(cv, units, lookup, decisions, opts)
    undecided = [u for u in units if u["id"] not in lookup.judgements]
    _apply_semantic_lookup(undecided, evidence, opts.semantic_fn)
    _apply_evidence_reasons(undecided, evidence, decisions, opts, reasons)
    _apply_spot_evidence_reasons(lookup.extras.spots, evidence, lookup.judgements, reasons)
    _scrub_protected_wordings(units, lookup.margined_leaves, by_id, opts, evidence)
    if cv.layout == "pages":
        _filter_art_page_end(units, evidence, lookup.judgements, opts, reasons)
    _lift_margined_leaf_reasons(lookup.margined_leaves, lookup.judgements, reasons, evidence)
    proposals, suppressed = _suppress_parents(units, reasons, lookup.judgements, lookup.members_of)
    for s in lookup.extras.spots:
        sid = s["id"]
        if sid not in lookup.judgements and sid in reasons:
            proposals[sid] = Proposal(sid, tuple(reasons[sid]))

    kept_units = [u for u in units if opts.unit_is_reserve is None or not opts.unit_is_reserve(u)]
    sightings = _collect_sightings(kept_units, lookup, proposals, suppressed, evidence)
    split_off_ids = frozenset(
        u["id"]
        for u in units
        if is_split_protected(u, lookup.margined_leaves, by_id, opts.split_off, opts.split_protected)
    )
    return ProposeResult(lookup, proposals, suppressed, evidence, sightings, frozenset(skipped_ocr), split_off_ids)
