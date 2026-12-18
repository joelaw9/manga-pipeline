"""Junk units of a page-format chapter (SPEC "Junk decisions": units, decisions, the chapter edit).

Ported from the bulk converter's optimizer/page_junk.py (credit bands, ink box, end-page size and text rules),
junk.is_white, and the page-format steps of its planner (plan_scan.page_chapter / white_edges, plan_review.page_review /
page_items_review / uncovered_bands), reshaped to 1 chapter:

- `scan(...)` decodes once: per edge page its whole-page signature, frame, white flag and (last pages) text
  features; per tall page its credit bands; the edge rows of the pages slice repair may join; per content page its
  logo (logo_units.measure); or, for a stitched or re-sliced chapter (split_of), only how it is split.
- `decide(sc, decide_unit)` applies decisions with no decode and returns the page-layout edit and the units left
  undecided, each with the per-chapter reasons it is a candidate (size, text, band).

Not ported: the cross-series frame index (frame recurrence is counted like any unit's, SPEC "Junk decisions").
Constants are the bulk converter's, frozen: the stored decisions were made with them.
"""

import base64
import itertools
import logging
from collections import Counter
from collections.abc import Callable, Collection, Container, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Literal, NamedTuple, NotRequired, ReadOnly, TypedDict

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import db, images, strip
from manga_pipeline.convert import plan
from manga_pipeline.junk import auto_rules, badges, frames, logo_units, ml_scorer, ocr, store

log = logging.getLogger(__name__)


class BandSettings(strip.SliceRepair, strip.Restitch):
    """The band and page-review rules' settings, read only: strip's slice-repair and restitch ones, then their own."""

    band_min_px: ReadOnly[int]
    band_seam_min_px: ReadOnly[int]
    band_search: ReadOnly[float]
    band_cut_reach: ReadOnly[float]
    page_review_width_tolerance: ReadOnly[float]
    page_review_aspect_margin: ReadOnly[float]


BAND: BandSettings = {
    **strip.SLICE_REPAIR,
    **strip.RESTITCH,
    "band_min_px": 16,  # a band (and what it leaves of the page) is at least this tall
    "band_seam_min_px": 100,  # a band cut on a seam (no gutter) is at least this tall
    "band_search": 0.12,  # the cut is looked for within this share of the page height around the naive cut
    "band_cut_reach": 0.03,  # junk cut --band: the cut is looked for within this share of the page height (band_reach)
    "page_review_width_tolerance": 0.05,  # size rule: a width this far off the modal width is another size
    "page_review_aspect_margin": 0.03,  # size rule: the middle pages' aspect range widened by this
}
END_PAGES = MappingProxyType(
    {
        "same_size": 0.05,
        "text_plain": 0.60,
        "text_mid": 0.11,
        "text_chroma": 0.005,
        "gray_chroma": 0.003,
        "white_min": 245,  # a white page: uniform, and its darkest channel minimum at least this
        "spread_tolerance": 0.10,
    }
)
SPREAD_WIDTH = (1.8, 2.2)  # size rule: a page this many modal widths wide is a spread ...
WIDE_SHORT = (1.3, 0.85)  # ... as is one wider than 1.3x modal and shorter than 0.85x the middle pages' lowest aspect
INK_DELTA = 40  # band signature: a pixel this far (luma) from the band's median border tone is ink
TEXT_WIDTH = 400  # text features: the page is measured at this width (box filter) ...
TEXT_BORDER = 4  # ... its background is the median luma of this many px around its edge
TEXT_PLAIN = 12  # ... plain: luma at most this far from the background
TEXT_MID = 20  # ... mid-tone: luma more than this far from it, within TEXT_MID_LUMA, not chroma
TEXT_MID_LUMA = (40, 215)
TEXT_CHROMA = 40  # ... chroma: channel spread (max - min) above this
CREDIT_MIN_PAGES = 2  # the last page and 1 other to compare it with
BOTH_BANDS = 2  # a page's top and bottom band
PAGE_HEAD = 3  # a page chapter's head: its first 3 standing real pages (SPEC "Junk decisions", Units: Pages)
HEAD_RESERVE = 2  # head real pages the walk may reach past PAGE_HEAD (the 4th and 5th)


class Band(TypedDict):
    """A credit band on a page (find_band), in source px.

    Its edge ("top" | "bottom"), the row it is cut at, its height, how it is cut ("gap" | "seam"), the signature text
    of its ink box, and its box [x0, y0, x1, y1]; offered: `junk cut --band` cut it (offered_band).
    """

    where: str
    cut: int
    height: int
    how: str
    sig: str
    box: list[int]
    meta: NotRequired[auto_rules.BandMeta]
    offered: NotRequired[bool]


class BandOffer(NamedTuple):
    """A band `junk cut --band` cuts off a page: its edge ("top" | "bottom") and the row named (source px)."""

    where: str
    at: int


class PageOffers(NamedTuple):
    """A chapter's human-offered pages (`junk offer`) and bands (`junk cut --band`), by download index."""

    pages: Collection[int] = ()
    bands: Mapping[int, BandOffer] = MappingProxyType({})


class CutPoints(NamedTuple):
    """Where a page can be cut (cut_points), in source px: its gutters' (first, end) rows, its seams' (row, score)."""

    gutters: list[tuple[int, int]]
    seams: list[tuple[int, float]]


class TextFeatures(TypedDict):
    """A page's share of plain, mid-tone and coloured pixels (text_features)."""

    plain: float
    mid: float
    chroma: float


class EdgeUnit(TypedDict):
    """An edge page's unit (scan).

    Its page (download index), whole-page signature text (None when uniform), frame key text (None when uniform or the
    frame has no content), its text features (tail pages only), whether a person offered it (`junk offer`: a unit
    whatever its place, with no frame key: with_offers), and whether it is a reserve head unit (a page of the 3rd to
    5th real page, frame=None, skipped by seen_units, active once the head walk reaches it: the 3rd always, the 4th and
    5th as head drops shift them into the first PAGE_HEAD standing real pages).
    """

    page: int
    sig: str | None
    frame: str | None
    text: NotRequired[TextFeatures]
    offered: NotRequired[bool]
    reserve: NotRequired[bool]


class PageScan(TypedDict):
    """A page-format chapter's scan (scan), JSON-able; page indexes are download indexes, text in its keys.

    The content pages, every page's size [w, h], the edge pages' units (the pages of the first END_HEAD and last
    END_TAIL real pages, slice_groups, and of the reserve real pages up to the 5th),
    the white pages, {page: its bands}, the halved pairs that gave a band ([first, second], strip.halved_pairs;
    rejoined by decide unless 1 is dropped), {box key: packed edge rows} of the content pages whole and as each band
    crop leaves them, the series' page aspects, the content pages' logos, and {box key: OCR text} of signable edge
    and reserve pages (uncropped and per band crop box).
    """

    layout: Literal["pages"]
    split: Literal[False]
    content: list[int]
    sizes: list[list[int]]
    edges: list[EdgeUnit]
    white: list[int]
    bands: dict[str, list[Band]]
    halves: list[list[int]]
    rows: dict[str, list[str]]
    aspects: list[float]
    marks: list[logo_units.Logo]
    badge_keys: list[str]  # the badge ids searched (store.badge_id), sorted: the current-scan test compares them
    # before badges: a field named badges hides the module in the annotations after it
    badge_skipped: list[badges.Found]  # shape matches on art, never blanked (badges.Finds.skipped)
    badges: list[badges.Found]  # the matches found (badges.search_pages)
    edge_ocr: NotRequired[dict[str, str]]
    clip_sha: NotRequired[str]
    edge_clip: NotRequired[dict[str, str]]
    real_pages: NotRequired[bool]  # its edges are chosen by real page; read only by the current-scan test


class SplitOffers(TypedDict):
    """A stitched chapter's offered units (with_offers), page indexes as download indexes, text in its keys.

    The units of the images a person offered (`junk offer`), {image: [the band `junk cut --band` cut off it]}, each
    banded image's size [w, h], and the chapter's content page indexes (absent in scans stored before it was recorded).
    """

    edges: list[EdgeUnit]
    bands: dict[str, list[Band]]
    sizes: dict[str, list[int]]
    content: NotRequired[list[int]]


class SplitScan(TypedDict):
    """A split page-format chapter's scan (stitched or re-sliced): that it is split, and how (no logos).

    pages: a re-sliced chapter's page count (split_of), None for a stitched one. offers: a stitched chapter's offered
    units, absent when it has none (with_offers).
    """

    layout: Literal["pages"]
    split: Literal[True]
    pages: int | None
    marks: list[logo_units.Logo]
    badge_keys: list[str]  # as PageScan's
    badge_skipped: list[badges.Found]  # before badges, as PageScan's
    badges: list[badges.Found]
    offers: NotRequired[SplitOffers]


class Split(NamedTuple):
    """How a page chapter is split (split_of): pages, a re-sliced chapter's page count, or None when it is stitched."""

    pages: int | None


def split_of(
    image: Callable[[int], Image.Image], sizes: Sequence[strip.Size], aspects: Sequence[float] | None
) -> Split | None:
    """Return how a page chapter is split, or None when it is not (SPEC "Junk decisions", Pages).

    image(k), sizes: its content pages (not cover-named), in order; aspects: the series' page aspect candidates.
    Stitched (strip.is_stitched): cut per image. Re-sliced (strip.reslice_pages by its sizes, then
    strip.cuts_on_boundaries by its pixels): its stack cut into the recorded page count. The 1 owner of the split
    decision: junk's scan and the calibration spread call it.
    """
    if strip.is_stitched(sizes, aspects):
        return Split(None)
    n = strip.reslice_pages(sizes, aspects)
    if n is not None and strip.cuts_on_boundaries(image, sizes, n):
        return Split(n)
    return None


OFFERED = "offered by a person"  # an offered page's candidate reason (`junk offer`)
CUT_BAND = "cut by junk cut at row"  # a `junk cut --band` band's candidate reason, its cut row after it


class PageUnit(TypedDict):
    """An undecided edge page: its kind ("page" by its signature, "frame" by its frame), key text, page, reasons.

    offered: a person offered the page (`junk offer`). text: OCR text of the uncropped page (matching unit.png and
    fit_unit_rgb for Claude and ml_scorer). ocr_text / ocr_height: kept-crop OCR text and pixel height on active edge
    pages eligible for the OCR keyword candidate rule (candidates.select). partner: the other page of the slice-repair
    pair the edit joins this page with (never a halved pair): candidates.select offers both together.
    """

    kind: Literal["page", "frame"]
    key: str
    page: int
    reasons: list[str]
    offered: bool
    text: NotRequired[str]
    ocr_text: NotRequired[str]
    ocr_height: NotRequired[int]
    clip: NotRequired[str]
    partner: NotRequired[int]


class BandUnit(TypedDict):
    """An undecided band: its key (signature text), page, edge, box [x0, y0, x1, y1], reasons, and optional OCR text.

    offered: `junk cut --band` cut it (its decision undone): a person's candidate, never a review's.
    """

    kind: Literal["band"]
    key: str
    page: int
    where: str
    box: list[int]
    reasons: list[str]
    offered: NotRequired[bool]
    text: NotRequired[str]


class PageDecision(TypedDict):
    """What decisions make of a page-format scan (decide): the chapter edit's page-layout keys, the undecided units.

    kept_problem: why the edit is refused (every content page dropped), else None.
    """

    edit: plan.PageLayoutEdit
    undecided: list[PageUnit | BandUnit]
    kept_problem: str | None


# ---------------------------------------------------------------- page measurements


def is_white(im: Image.Image, white_min: float = END_PAGES["white_min"]) -> bool:
    """Return whether im is a white page: uniform, and every channel's minimum at least white_min."""
    lo_hi = images.rgb_extrema(im)
    return images.is_uniform(im) and min(lo for lo, _ in lo_hi) >= white_min


def ink_box(im: Image.Image) -> images.Box | None:
    """Box of the band's ink (pixels more than INK_DELTA luma from the median of its border pixels), or None."""
    g = np.asarray(im.convert("L"), np.int16)
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    ink = np.abs(g - np.median(border)) > INK_DELTA
    ys, xs = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if not len(ys):
        return None
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def _sharpest_row(g: Image.Image, y: float, step: float) -> int:
    """Full-resolution row within +-1.5 analysis rows of y where the image changes most."""
    y0, y1 = max(1, int(y - 1.5 * step)), min(g.height - 1, int(y + 1.5 * step) + 1)
    rows = np.asarray(g.crop((0, y0 - 1, g.width, y1)), np.float32)
    return y0 + int(np.abs(np.diff(rows, axis=0)).mean(axis=1).argmax())


class _Cut(NamedTuple):
    """Where a band is cut off its page (source px), how ("gap" | "seam"), and for a gap cut the gutter's rows."""

    at: int
    how: str
    run: tuple[int, int] | None


def _gutters(uniform: NDArray[np.bool_], step: float) -> Iterator[tuple[float, float]]:
    """(start, end) in source px of each run of uniform analysis rows (step source px each), in order."""
    y, n = 0, len(uniform)
    while y < n:
        if not uniform[y]:
            y += 1
            continue
        e = y
        while e < n and uniform[e]:
            e += 1
        yield y * step, e * step
        y = e


def _nearest_gutter(
    gutters: Iterable[tuple[float, float]], naive: float, reach: float, h: int
) -> tuple[float, tuple[int, int]] | None:
    """Return (the point nearest the naive cut, the gutter's rows rounded) of the gutters overlapping naive +- reach.

    None when there is none. A page's own top or bottom margin (a gutter at row 0 or the page end h) is no seam.
    """
    lo, hi = naive - reach, naive + reach
    best: tuple[float, tuple[int, int]] | None = None
    for ys, ye in gutters:
        if ye >= lo and ys <= hi and ys > 0 and ye < h:
            c = min(max(naive, ys), ye)
            if best is None or abs(c - naive) < abs(best[0] - naive):
                best = (c, (round(ys), round(ye)))
    return best


def _nearest_seam(a: NDArray[np.float32], step: float, naive: float, reach: float, max_seam_score: float) -> int | None:
    """Return the analysis row within naive +- reach nearest the naive cut whose seam_score is high enough.

    Its discontinuity (seam_score) is at least max_seam_score, the higher score on a tie; None when there is none.
    """
    lo, hi = naive - reach, naive + reach
    best: tuple[tuple[float, float], int] | None = None
    for k in range(max(strip.SEAM_ROWS, int(lo / step)), min(len(a) - strip.SEAM_ROWS, int(hi / step) + 1) + 1):
        score = strip.seam_score(a[k - strip.SEAM_ROWS : k], a[k : k + strip.SEAM_ROWS])
        if score >= max_seam_score and (best is None or (abs(k * step - naive), -score) < best[0]):
            best = ((abs(k * step - naive), -score), k)
    return None if best is None else best[1]


class _Analysis(NamedTuple):
    """A page in grayscale (g), at analysis width (a: 1 row per `step` source rows)."""

    g: Image.Image
    a: NDArray[np.float32]
    step: float


def _analysis(im: Image.Image, cfg: BandSettings) -> _Analysis:
    w, h = im.size
    aw = cfg["analysis_width"]
    n = max(2 * strip.SEAM_ROWS + 2, round(h * aw / w))
    g = im.convert("L")
    return _Analysis(g, np.asarray(g.resize((aw, n)), np.float32), h / n)


def _band_cut(im: Image.Image, naive: float, reach: float, cfg: BandSettings) -> _Cut | None:
    """Return where to cut a band off a page: at the gutter or seam nearest row `naive` within `reach` rows.

    The gutter point nearest the naive cut (moved to the gutter edge's sharpest row when it is not the naive cut
    itself), else the seam nearest it at full resolution; None when neither (never cut through art).
    """
    h = im.height
    g, a, step = _analysis(im, cfg)
    gap = _nearest_gutter(_gutters(strip.blank_rows(a, cfg), step), naive, reach, h)
    if gap is not None:
        cut, run = gap
        if cut != naive:  # on the gutter's edge
            at_end = cut < naive
            cut = _sharpest_row(g, cut, step)
            run = (run[0], cut) if at_end else (cut, run[1])
        return _Cut(round(cut), "gap", run)
    k = _nearest_seam(a, step, naive, reach, cfg["max_seam_score"])
    if k is None:
        return None
    return _Cut(round(_sharpest_row(g, k * step, step)), "seam", None)


def _band(im: Image.Image, where: str, cut: _Cut, cfg: BandSettings) -> Band | None:
    """Return the band `cut` makes at `where`: {"where", "cut", "height", "how", "sig" (text), "box"}, or None.

    None when it is no band (it or what it leaves under band_min_px, a seam band under band_seam_min_px, its content
    without the gutter rows uniform or without ink). Its signature is of its ink box.
    """
    w, h = im.size
    box = (0, 0, w, cut.at) if where == "top" else (0, cut.at, w, h)
    height = box[3] - box[1]
    if height < cfg["band_min_px"] or h - height < cfg["band_min_px"]:
        return None
    if cut.how == "seam" and height < cfg["band_seam_min_px"]:
        return None
    run = cut.run
    content = im.crop(box if run is None else (0, 0, w, run[0]) if where == "top" else (0, run[1], w, h))
    if content.height < cfg["band_min_px"] or images.is_uniform(content):
        return None
    ink = ink_box(content)
    if ink is None:
        return None
    sig = images.sig_to_str(images.signature(content.crop(ink)))
    return {"where": where, "cut": cut.at, "height": height, "how": cut.how, "sig": sig, "box": list(box)}


def find_band(im: Image.Image, aspect: float, where: str, cfg: BandSettings = BAND) -> Band | None:
    """Find a credit band stitched onto the top or bottom of a page taller than the series shape.

    It is cut at the gutter nearest the naive cut within band_search of the page height, else at the strongest seam
    (seam_score >= max_seam_score) nearest it; none -> None (never cut through art). The band is at least band_min_px
    and not uniform; one under band_seam_min_px counts only when cut on a gutter. Its signature is of its ink box,
    without the gutter rows. Returns {"where", "cut", "height", "how": "gap" | "seam", "sig" (text), "box"} or None
    (source px).
    """
    w, h = im.size
    page_h = w * aspect
    if h <= page_h * (1 + cfg["band_tolerance"]):
        return None
    naive = h - page_h if where == "top" else page_h
    cut = _band_cut(im, naive, cfg["band_search"] * page_h, cfg)
    return None if cut is None else _band(im, where, cut, cfg)


def no_band_text(at: int, cfg: BandSettings = BAND) -> str:
    """Return why a band offer at row `at` gives no band (offered_band None): the command's and the scan's wording."""
    return (
        f"no band near row {at}: no gutter or seam within {cfg['band_cut_reach']:.0%} of the page's height (of twice"
        f" its width when it is taller), or the"
        " band is too small, uniform or without ink"
    )


def band_reach(size: strip.Size, cfg: BandSettings = BAND) -> float:
    """Return how far (rows) from the named row `junk cut --band` looks for a cut on a page of this (w, h).

    band_cut_reach of its height, or of twice its width when it is taller (a stitched image of many pages).
    """
    w, h = size
    return cfg["band_cut_reach"] * min(h, 2 * w)


def offered_band(im: Image.Image, offer: BandOffer, cfg: BandSettings = BAND) -> Band | None:
    """Return the band `junk cut --band` cuts off a page at offer.where, marked offered, or None when it gives none.

    Cut at the gutter, else the seam, nearest the row named within band_reach (_band_cut, as find_band cuts); None when
    there is neither, or the band is no band (_band: too small, uniform, without ink).
    """
    cut = _band_cut(im, offer.at, band_reach(im.size, cfg), cfg)
    band = None if cut is None else _band(im, offer.where, cut, cfg)
    return None if band is None else {**band, "offered": True}


def same_band_gutter(im: Image.Image, aspect: float, offer: BandOffer, cfg: BandSettings = BAND) -> bool:
    """Return whether `find_band` and `offered_band` pick the same unrefined gutter for `offer.where`.

    Used by `rewrite crop-page --decide` so a gap band named inside the same gutter as `find_band` matches even when
    `_band_cut` tightens `find_band`'s band-facing edge via `_sharpest_row` (`cut != naive`).
    """
    w, h = im.size
    page_h = w * aspect
    if h <= page_h * (1 + cfg["band_tolerance"]):
        return False
    _, a, step = _analysis(im, cfg)
    gutters = list(_gutters(strip.blank_rows(a, cfg), step))
    find_naive = h - page_h if offer.where == "top" else page_h
    gap_a = _nearest_gutter(gutters, find_naive, cfg["band_search"] * page_h, h)
    gap_b = _nearest_gutter(gutters, offer.at, band_reach(im.size, cfg), h)
    return gap_a is not None and gap_b is not None and gap_a[1] == gap_b[1]


def cut_points(im: Image.Image, cfg: BandSettings = BAND) -> CutPoints:
    """Return a page's gutters and seams (_band_cut's rules, over the whole page): where `junk cut --band` can cut.

    A gutter at the page's own top or bottom margin is none; a seam is the best-scoring row of each run of analysis
    rows whose seam_score reaches max_seam_score, at full resolution, but one at a gutter's rows (the gutter names it).
    """
    h = im.height
    g, a, step = _analysis(im, cfg)
    gutters = [(round(ys), round(ye)) for ys, ye in _gutters(strip.blank_rows(a, cfg), step) if ys > 0 and ye < h]
    scored = [
        (strip.seam_score(a[k - strip.SEAM_ROWS : k], a[k : k + strip.SEAM_ROWS]), k)
        for k in range(strip.SEAM_ROWS, len(a) - strip.SEAM_ROWS + 1)
    ]
    runs = itertools.groupby(scored, key=lambda sk: sk[0] >= cfg["max_seam_score"])
    best = [max(run) for passing, run in runs if passing]
    seams = [(_sharpest_row(g, k * step, step), round(score, 1)) for score, k in best]
    return CutPoints(gutters, [s for s in seams if not any(ys <= s[0] <= ye for ys, ye in gutters)])


def page_bands(im: Image.Image, aspect: float, cfg: BandSettings = BAND) -> list[Band]:
    """find_band at both edges of a page."""
    return [b for b in (find_band(im, aspect, wh, cfg) for wh in ("top", "bottom")) if b]


def text_features(im: Image.Image) -> TextFeatures:
    """Return a page's share of plain, mid-tone and coloured pixels at TEXT_WIDTH: {"plain", "mid", "chroma"}."""
    im = im.convert("RGB")
    im = im.resize((TEXT_WIDTH, max(1, round(im.height * TEXT_WIDTH / im.width))), Image.Resampling.BOX)
    a = np.asarray(im, np.int16)
    lum = a.mean(axis=2)
    b = TEXT_BORDER
    bg = np.median(np.concatenate([lum[:b].ravel(), lum[-b:].ravel(), lum[:, :b].ravel(), lum[:, -b:].ravel()]))
    d = np.abs(lum - bg)
    chroma = (a.max(axis=2) - a.min(axis=2)) > TEXT_CHROMA
    mid = (d > TEXT_MID) & (lum >= TEXT_MID_LUMA[0]) & (lum <= TEXT_MID_LUMA[1]) & ~chroma
    return {"plain": float((d <= TEXT_PLAIN).mean()), "mid": float(mid.mean()), "chroma": float(chroma.mean())}


def _pack_edges(edges: strip.EdgeRows) -> list[str]:
    top, bottom = edges
    return [base64.b64encode(np.asarray(x, np.uint8).tobytes()).decode() for x in (top, bottom)]


def _unpack_edges(packed: Sequence[str]) -> strip.EdgeRows:
    top, bottom = (
        np.frombuffer(base64.b64decode(x), np.uint8).reshape(strip.SEAM_ROWS, -1).astype(np.float32) for x in packed
    )
    return top, bottom


# ---------------------------------------------------------------- size and text rules (no decode)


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
    """Return the edge pages (of the content pages, `sizes` in order) whose size no middle page of the chapter has.

    Another width ("width") or an aspect outside the middle pages' range ("tall" / "short"); with no middle page, the
    range is the chapter's own shape (strip.chapter_shape), else the series'. Never: exempt band pages, joined pages,
    spreads. `scope` overrides active edge positions, middle-range exclusions, dropped positions (excluded from modal
    width and middle range), and {content index: crop size} for cropped edge pages. Returns [(content index, why)].
    """
    if not sizes:
        return []
    sc = scope or SizeScope()
    edge = strip.edge_indexes(len(sizes)) if sc.edge is None else sc.edge
    mid_exclude = banded if sc.mid_exclude is None else sc.mid_exclude
    kept_sizes = [sizes[i] for i in range(len(sizes)) if i not in sc.dropped] or list(sizes)
    shape = strip.chapter_shape(kept_sizes) or strip.series_shape(aspects)
    width = Counter(w for w, _ in kept_sizes).most_common(1)[0][0]
    wtol, margin = BAND["page_review_width_tolerance"], BAND["page_review_aspect_margin"]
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
    sizes: Sequence[strip.Size], texts: Mapping[int, TextFeatures], cfg: Mapping[str, float] = END_PAGES
) -> int | None:
    """Return the content index of the last page when it is a credit page, else None.

    A credit page: of the modal size, mostly plain, little mid-tone, some colour, in a gray chapter (every other tail
    page under gray_chroma); else None. texts: {content index: features}.
    """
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


# ---------------------------------------------------------------- the scan, which decodes


def _box_key(index: int, box: Sequence[int] | None) -> str:
    return f"{index}" if box is None else f"{index}:{','.join(map(str, box))}"


class _OnePage:
    """Download pages decoded as RGB, holding only the last one asked for (the scan reads 1 page at a time)."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths = paths
        self.opened: dict[int, Image.Image] = {}

    def __call__(self, i: int) -> Image.Image:
        if i not in self.opened:
            self.opened.clear()
            self.opened[i] = images.open_flat(self.paths[i])[0].convert("RGB")
        return self.opened[i]


def _edge_unit(i: int, im: Image.Image, *, uniform: bool, tail: bool, reserve: bool = False) -> EdgeUnit:
    """Return an edge page's unit.

    {"page", "sig" (whole page; None when uniform), "frame" (None when uniform, reserve, or the frame has no content),
    "text" (text_features; tail pages only), "reserve" (True for reserve head pages)}.
    """
    frame_key: str | None = None
    if not uniform and not reserve:
        f = frames.frame(im)
        if frames.has_content(f):
            frame_key = frames.key_text(f)
    unit: EdgeUnit = {
        "page": i,
        "sig": None if uniform else images.sig_to_str(images.signature(im)),
        "frame": frame_key,
    }
    if tail:
        unit["text"] = text_features(im)
    if reserve:
        unit["reserve"] = True
    return unit


def _band_pages(
    names: Sequence[str],
    content: Sequence[int],
    csizes: Sequence[strip.Size],
    shape: float,
    page: Callable[[int], Image.Image],
) -> dict[str, list[Band]]:
    """Return {download index (text): page_bands} of the content pages with a band (strip.band_pages).

    csizes: the content pages' sizes; page(i) decodes.
    """
    bands: dict[str, list[Band]] = {}
    for k in strip.band_pages([names[i] for i in content], csizes, shape):
        i = content[k]
        found = page_bands(page(i), shape)
        if found:
            bands[str(i)] = found
    return bands


def _half_band(b: Band, h_first: int, size: strip.Size) -> Band | None:
    """Return a band found on a halved pair's stack as a band of the half it lies in, or None (it spans both halves).

    h_first: the first half's height; size: the half's own size. The cut leaves at least band_min_px of its half.
    """
    w, h = size
    if b["where"] == "top":
        if b["cut"] > h_first - BAND["band_min_px"]:
            return None
        return {**b, "box": [0, 0, w, b["cut"]]}
    cut = b["cut"] - h_first
    if cut < BAND["band_min_px"]:
        return None
    return {**b, "cut": cut, "box": [0, cut, w, h]}


def _halved_bands(
    content: Sequence[int],
    csizes: Sequence[strip.Size],
    shape: float,
    page: Callable[[int], Image.Image],
) -> tuple[dict[str, list[Band]], list[list[int]]]:
    """Return the bands of the halved pairs (strip.halved_pairs) and the pairs that gave one (download indexes).

    Each pair's 2 images are stacked and band-scanned at its outer edges only; a band is kept when it lies inside 1
    half (_half_band) and is signable.
    """
    bands: dict[str, list[Band]] = {}
    halves: list[list[int]] = []
    for pair in strip.halved_pairs(csizes, shape):
        a, b = content[pair.first], content[pair.second]
        top, bottom = page(a), page(b)
        stack = Image.new("RGB", (top.width, top.height + bottom.height))
        stack.paste(top, (0, 0))
        stack.paste(bottom, (0, top.height))
        found = False
        for where in pair.edges:
            band = find_band(stack, shape, where)
            i, im = (a, top) if where == "top" else (b, bottom)
            half = None if band is None else _half_band(band, top.height, im.size)
            if half is not None and not store.unsignable("band", half["sig"]):
                bands.setdefault(str(i), []).append(half)
                found = True
        if found:
            halves.append([a, b])
    return bands, halves


def _page_rows(i: int, im: Image.Image, found: Sequence[Band], size: strip.Size) -> dict[str, list[str]]:
    """Return {_box_key: packed edge rows} of a content page, whole and as each crop of its bands `found` leaves it.

    Slice repair runs on the pages decisions keep, cropped where cropped.
    """
    rows = {_box_key(i, None): _pack_edges(strip.edge_rows(im))}
    for box in _crop_boxes(found, size):
        rows[_box_key(i, box)] = _pack_edges(strip.edge_rows(im.crop(images.as_box(box))))
    return rows


def _collect_band_ocr(
    sc: PageScan, page: _OnePage
) -> list[tuple[Band, Image.Image, auto_rules.BandMetrics, list[str]]]:
    """Return signable band crops with their metrics and QR URLs, ready for batched OCR."""
    todo: list[tuple[Band, Image.Image, auto_rules.BandMetrics, list[str]]] = []
    for key, listed in sc["bands"].items():
        i = int(key)
        for b in listed:
            if store.unsignable("band", b["sig"]):
                continue
            x0, y0, x1, y1 = b["box"]
            crop = page(i).crop((x0, y0, x1, y1))
            rgb = np.asarray(crop)
            todo.append((b, crop, auto_rules.band_metrics(rgb), auto_rules.qr_urls(rgb)))
    return todo


def _collect_edge_ocr(sc: PageScan, page: _OnePage) -> list[tuple[str, Image.Image]]:
    """Return `(box_key, image)` for signable edge/reserve pages (uncropped and per band crop box)."""
    todo: list[tuple[str, Image.Image]] = []
    seen_keys: set[str] = set()
    for u in sc["edges"]:
        sig = u["sig"]
        if sig is None or (not u["frame"] and store.unsignable("page", sig)):
            continue
        i = u["page"]
        full_im = page(i)
        found = [b for b in sc["bands"].get(str(i), ()) if not store.unsignable("band", b["sig"])]
        boxes: list[list[int] | None] = [None]
        if found:
            boxes.extend(_crop_boxes(found, (sc["sizes"][i][0], sc["sizes"][i][1])))
        for box in boxes:
            k = _box_key(i, box)
            if k not in seen_keys:
                seen_keys.add(k)
                todo.append((k, full_im if box is None else full_im.crop(images.as_box(box))))
    return todo


def _collect_edge_clip(
    sc: PageScan,
    page: _OnePage,
    decoded: Mapping[str, Image.Image] = MappingProxyType({}),
    skip_clip: Container[int] = (),
) -> list[tuple[str, Image.Image]]:
    """Return `(page_key, uncropped_image)` for signable non-framed non-offered edge/reserve pages."""
    todo: list[tuple[str, Image.Image]] = []
    seen_pages: set[int] = set()
    for u in sc["edges"]:
        sig = u["sig"]
        i = u["page"]
        if sig is None or u["frame"] is not None or u.get("offered") or i in skip_clip:
            continue
        if store.unsignable("page", sig):
            continue
        if i not in seen_pages:
            seen_pages.add(i)
            key = str(i)
            todo.append((key, decoded[key] if key in decoded else page(i)))
    return todo


def _attach_clip(
    sc: PageScan,
    page: _OnePage,
    embed: ml_scorer.ClipEmbed,
    decoded: Mapping[str, Image.Image] = MappingProxyType({}),
    skip_clip: Container[int] = (),
) -> None:
    """Attach scan-time CLIP embeddings (`edge_clip`) and `clip_sha`, reusing already-decoded edge images."""
    todo = _collect_edge_clip(sc, page, decoded, skip_clip)
    vecs = embed.embed([im for _, im in todo]) if todo else []
    sc["edge_clip"] = {key: vec for (key, _), vec in zip(todo, vecs, strict=True)}
    sc["clip_sha"] = embed.clip_sha


def attach_page_clip(
    sc: PageScan | SplitScan,
    paths: Sequence[Path],
    embed: ml_scorer.ClipEmbed,
    *,
    skip_clip: Container[int] = (),
) -> None:
    """Attach scan-time CLIP embeddings (`edge_clip`, `clip_sha`) to an unsplit page scan."""
    if sc["split"] is True:
        return
    _attach_clip(sc, _OnePage(paths), embed, skip_clip=skip_clip)


def attach_page_ocr(
    sc: PageScan | SplitScan,
    paths: Sequence[Path],
    ocr_texts: Callable[[Sequence[Image.Image]], list[str]],
    *,
    embed: ml_scorer.ClipEmbed | None = None,
    skip_clip: Container[int] = (),
) -> None:
    """Attach band metrics/QR/OCR (`meta`), edge/reserve page OCR (`edge_ocr`), and optional CLIP embeddings.

    Reuses 1 `_OnePage(paths)` decode cache across band OCR, edge OCR, and scan-time CLIP embedding.
    """
    if sc["split"] is True:
        return
    page = _OnePage(paths)
    band_todo = _collect_band_ocr(sc, page)
    edge_todo = _collect_edge_ocr(sc, page)
    if not band_todo and not edge_todo:
        sc["edge_ocr"] = {}
    else:
        n_bands = len(band_todo)
        try:
            read = ocr_texts([im for _, im, _, _ in band_todo] + [im for _, im in edge_todo])
        except ocr.OcrError as e:
            if e.index < n_bands:
                b = band_todo[e.index][0]
                where = next(
                    (f"page {p} {b['where']} band" for p, listed in sc["bands"].items() if any(x is b for x in listed)),
                    f"{b['where']} band",
                )
            else:
                where = f"edge page {edge_todo[e.index - n_bands][0]}"
            msg = f"OCR of {where} failed: {type(e.cause).__name__}: {e.cause}"
            raise RuntimeError(msg) from e
        for (b, _, metrics, urls), txt in zip(band_todo, read[:n_bands], strict=True):
            b["meta"] = {**metrics, "ocr_text": txt, "qr_urls": urls}
        sc["edge_ocr"] = {key: txt for (key, _), txt in zip(edge_todo, read[n_bands:], strict=True)}
    if embed is not None:
        _attach_clip(sc, page, embed, dict(edge_todo), skip_clip)


def scan(
    paths: Sequence[Path],
    names: Sequence[str],
    sizes: Sequence[strip.Size],
    uniform: Sequence[bool],
    aspects: Sequence[float] | None,
) -> PageScan | SplitScan:
    """Scan a page-format chapter.

    paths, names, sizes: every page of the download in archive order; uniform: per page, True when it has no junk
    signature (images.measure_pages); aspects: the series' page aspect candidates (strip.page_aspect). Returns a
    JSON-able dict; page indexes are download indexes.
    """
    content = strip.content_indexes(names)
    csizes = [sizes[i] for i in content]
    page = _OnePage(paths)
    split = split_of(lambda k: page(content[k]), csizes, aspects)
    if split is not None:
        return {
            "layout": "pages",
            "split": True,
            "pages": split.pages,
            "marks": [],
            "badge_keys": [],
            "badges": [],
            "badge_skipped": [],
        }
    shape = strip.series_shape(aspects)
    white = [i for i in content if uniform[i] and is_white(page(i))]
    bands = _band_pages(names, content, csizes, shape, page)
    halved, halves = _halved_bands(content, csizes, shape, page)
    bands |= halved
    rows: dict[str, list[str]]
    logos: list[logo_units.Logo]
    rows, logos = {}, []
    for i in content:
        rows |= _page_rows(i, page(i), bands.get(str(i), []), sizes[i])
        logo = logo_units.measure(i, page(i))
        if logo is not None:
            logos.append(logo)
    groups = slice_groups(content, sizes, rows)
    edge_set = {i for g in [*groups[: strip.END_HEAD], *groups[-strip.END_TAIL :]] for i in g}
    # the 3rd head real page is a reserve unit too (no frame key, no sightings) that the walk always activates
    reserve = {i for g in groups[strip.END_HEAD : PAGE_HEAD + HEAD_RESERVE] for i in g} - edge_set
    text_pages = set(content[-strip.END_TAIL :])  # end_text_page reads the last END_TAIL images
    edges = [
        _edge_unit(i, page(i), uniform=uniform[i], tail=i in text_pages, reserve=i in reserve)
        for i in content
        if i in edge_set | reserve
    ]
    return {
        "layout": "pages",
        "split": False,
        "real_pages": True,
        "content": content,
        "sizes": [list(s) for s in sizes],
        "edges": edges,
        "white": white,
        "bands": bands,
        "halves": halves,
        "rows": rows,
        "aspects": list(aspects or []),
        "marks": logos,
        "badge_keys": [],  # chapter_scan.scan_pages searches the badges
        "badges": [],
        "badge_skipped": [],
        "edge_ocr": {},
    }


def with_offers(
    sc: PageScan | SplitScan,
    paths: Sequence[Path],
    content: Sequence[int],
    uniform: Sequence[bool],
    offers: PageOffers,
) -> PageScan | SplitScan:
    """Return a page scan with the pages a person offered (`junk offer`) as units, and the bands `junk cut --band` cut.

    An offered edge page's unit is marked; an offered content page that is no edge page gets a unit like an edge
    page's (decoded as the scan decodes). An offered unit holds no frame key: it is decided and offered by its page
    signature only (a frame decision matches any page with a like border, and a story page's border is no junk mark),
    and no frame sighting is recorded for it. Each band offer on a content page cuts its page (offered_band): the band
    replaces a band the scan found at that edge, and the page's edge rows are measured again with its crops; its page's
    edge unit then holds no frame key (the border takes in the band: a frame decision or sighting would match the cut
    block on other chapters' pages, never the page that stays); one that gives no band adds nothing. content: the
    chapter's content pages (strip.content_indexes; a page scan's own). A stitched scan gets its offers on content
    pages as `offers` (_split_offers); a re-sliced one is returned as it is (an offer the scan cannot apply is
    chapter_scan.offer_problems').
    """
    if sc["split"] is True:
        return sc if sc["pages"] is not None else _split_offers(sc, paths, content, uniform, offers)
    offered, bands = offers
    have = {u["page"] for u in sc["edges"]}
    page = _OnePage(paths)
    added = [
        _edge_unit(i, page(i), uniform=uniform[i], tail=False) for i in sc["content"] if i in offered and i not in have
    ]
    edges = sorted([*sc["edges"], *added], key=lambda u: u["page"])
    for u in edges:
        if u["page"] in offered:
            u["offered"] = True
            u["frame"] = None
            u.pop("reserve", None)
    found = {k: list(v) for k, v in sc["bands"].items()}
    rows = dict(sc["rows"])
    for i, offer in sorted(bands.items()):
        band = offered_band(page(i), offer) if i in sc["content"] else None
        if band is None:
            continue
        found[str(i)] = [*(b for b in found.get(str(i), []) if b["where"] != offer.where), band]
        rows |= _page_rows(i, page(i), found[str(i)], (sc["sizes"][i][0], sc["sizes"][i][1]))
        for u in edges:
            if u["page"] == i:
                u["frame"] = None
    return {**sc, "edges": edges, "bands": found, "rows": rows}


def _split_offers(
    sc: SplitScan, paths: Sequence[Path], content: Sequence[int], uniform: Sequence[bool], offers: PageOffers
) -> SplitScan:
    """Return a stitched scan with its offers on content images as `offers`, or as it is when none makes a unit.

    An offered image is a unit as an offered page is (with_offers: no frame key); a band offer cuts its image
    (offered_band), one that gives no band adds nothing.
    """
    page = _OnePage(paths)
    edges: list[EdgeUnit] = []
    for i in content:
        if i in offers.pages:
            unit = _edge_unit(i, page(i), uniform=uniform[i], tail=False)
            edges.append({**unit, "frame": None, "offered": True})
    found: dict[str, list[Band]] = {}
    sizes: dict[str, list[int]] = {}
    for i, offer in sorted(offers.bands.items()):
        band = offered_band(page(i), offer) if i in content else None
        if band is not None:
            found[str(i)], sizes[str(i)] = [band], list(page(i).size)
    if not edges and not found:
        return sc
    return {**sc, "offers": {"edges": edges, "bands": found, "sizes": sizes, "content": list(content)}}


def scan_edges(sc: PageScan | SplitScan) -> list[EdgeUnit]:
    """Return a page-format scan's page units: a page scan's edge pages, a stitched scan's offered images, else none."""
    if sc["split"] is False:
        return sc["edges"]
    offers = sc.get("offers")
    return [] if offers is None else offers["edges"]


def scan_bands(sc: PageScan | SplitScan) -> dict[str, list[Band]]:
    """Return a page-format scan's bands by page: a page scan's, those cut off a stitched scan's images, else none."""
    if sc["split"] is False:
        return sc["bands"]
    offers = sc.get("offers")
    return {} if offers is None else offers["bands"]


def holds_band(sc: PageScan | SplitScan, page: int) -> bool:
    """Whether page `page` holds a signable band, so it may hold story beside it (SPEC "Junk decisions", ML gate)."""
    return any(not store.unsignable("band", b["sig"]) for b in scan_bands(sc).get(str(page), ()))


def _crop(found: Iterable[Band], size: strip.Size) -> list[int] | None:
    """Return the kept box of a page once bands `found` are cut off, or None when it would keep under band_min_px."""
    w, h = size
    top = max((b["cut"] for b in found if b["where"] == "top"), default=0)
    bottom = min((b["cut"] for b in found if b["where"] == "bottom"), default=h)
    if bottom - top < BAND["band_min_px"]:
        return None
    return [0, top, w, bottom]


def _crop_boxes(found: Sequence[Band], size: strip.Size) -> list[list[int]]:
    """Every box a page can be cropped to by a non-empty subset of its bands."""
    out = [_crop([b], size) for b in found]
    if len(found) == BOTH_BANDS:
        out.append(_crop(found, size))
    return [b for b in out if b is not None]


# ---------------------------------------------------------------- decide (no decode)


def page_decision(unit: EdgeUnit, decide_unit: store.DecideUnit) -> db.Row | None:
    """Return the row deciding an edge page from its whole-page signature and its frame, or None.

    The signature by page decisions and the frame by frame decisions: the first in lookup order (store.in_lookup_order),
    the page's on a tie; None when neither decides.
    """
    page = decide_unit("page", unit["sig"]) if unit["sig"] else None
    frame = decide_unit("frame", unit["frame"]) if unit["frame"] else None
    hits = [r for r in (page, frame) if r is not None]
    return store.in_lookup_order(hits)[0] if hits else None


class _EdgePass(NamedTuple):
    """What decisions make of the edge pages.

    The pages dropped as junk, and {page: (kind, key text)} of the signed ones no decision covers: by their frame when
    it has one, else by their signature.
    """

    drops: set[int]
    undecided: dict[int, tuple[Literal["page", "frame"], str]]


def _edge_pass(edges: Iterable[EdgeUnit], decide_unit: store.DecideUnit) -> _EdgePass:
    """Apply the page and frame decisions to the edge pages (page_decision)."""
    drops: set[int]
    undecided: dict[int, tuple[Literal["page", "frame"], str]]
    drops, undecided = set(), {}
    for u in edges:
        row = page_decision(u, decide_unit)
        if row is None:
            if u["sig"] is not None:
                undecided[u["page"]] = ("frame", u["frame"]) if u["frame"] else ("page", u["sig"])
        elif row["verdict"] == "junk":
            drops.add(u["page"])
    return _EdgePass(drops, undecided)


def _white_ends(rest: Sequence[int], white: Container[int]) -> set[int]:
    """Return the white pages at either end of the pages `rest` (in order), unless every page is white."""
    lead = next((n for n, i in enumerate(rest) if i not in white), len(rest))
    if lead == len(rest):
        return set()
    trail = next(n for n in range(len(rest) - 1, -1, -1) if rest[n] not in white)
    return set(rest[:lead]) | set(rest[trail + 1 :])


class _BandPass(NamedTuple):
    """What band decisions make of the band pages.

    {page: kept box} of the cropped ones, the undecided band units, the pages with a signable band (but those judged as
    pages, _band_pass), and the pages whose junk bands would leave almost nothing (kept whole).
    """

    crops: dict[int, list[int]]
    units: list[BandUnit]
    banded: set[int]
    too_much: set[int]


def _band_unit(i: int, b: Band, others: Iterable[Band], *, own_shape: bool) -> BandUnit:
    """Return an undecided band's unit: offered at 1 chapter (D5.16), or only by recurrence when `own_shape`.

    own_shape: its page is of its chapter's shape (_own_shape_pages): what lies past the series shape there is
    usually art, unique to its page. The unit's box is the band's rows that its page's other band (`others`) does not
    cover: where the 2 cross, the shared rows lie on the junk band's side, so the band that is the page shows the page.
    A band `junk cut --band` cut (its decision undone) is offered whatever its page's shape, as a person's candidate.
    """
    x0, y0, x1, y1 = b["box"]
    for o in others:
        if b["where"] == "top" and o["where"] == "bottom":
            y1 = min(y1, o["box"][1])
        elif b["where"] == "bottom" and o["where"] == "top":
            y0 = max(y0, o["box"][3])
    unit: BandUnit = {
        "kind": "band",
        "key": b["sig"],
        "page": i,
        "where": b["where"],
        "box": [x0, y0, x1, y1],
        "reasons": [] if own_shape else ["band"],
    }
    if b.get("offered", False):
        unit["reasons"] = [f"{CUT_BAND} {b['cut']}"]
        unit["offered"] = True
    if (meta := b.get("meta")) is not None and meta["ocr_text"]:
        unit["text"] = meta["ocr_text"]
    return unit


def _own_shape_pages(sc: PageScan) -> set[int]:
    """Return the content pages (download indexes) of their chapter's shape and width.

    Within band_tolerance of strip.chapter_shape (the bound strip.band_pages uses, on both sides), and within
    page_review_width_tolerance of the chapter's most common width (a page of another width is another source's,
    which page_candidates would offer by its width were it not a band page). Empty when the chapter has no shape.
    """
    sizes = [(w, h) for w, h in (sc["sizes"][i] for i in sc["content"])]
    shape = strip.chapter_shape(sizes)
    if shape is None:
        return set()
    tol, wtol = BAND["band_tolerance"], BAND["page_review_width_tolerance"]
    width = Counter(w for w, _ in sizes).most_common(1)[0][0]
    return {
        i
        for i, (w, h) in zip(sc["content"], sizes, strict=True)
        if abs(w / width - 1) <= wtol and w * shape * (1 - tol) <= h <= w * shape * (1 + tol)
    }


def _band_rule_verdict(b: Band, words: ocr.WordLists | None) -> str | None:
    if words is None or (meta := b.get("meta")) is None:
        return None
    return auto_rules.band_verdict(meta, b["height"], words)


def _page_band_hits(
    i: int,
    found: Sequence[Band],
    *,
    in_own_shape: bool,
    decide_unit: store.DecideUnit,
    words: ocr.WordLists | None,
) -> tuple[list[Band], list[BandUnit], bool]:
    hits: list[Band] = []
    units: list[BandUnit] = []
    decided = False
    for b in found:
        row = decide_unit("band", b["sig"])
        if row is not None:
            decided = True
            if row["verdict"] == "junk":
                hits.append(b)
            continue
        rule = _band_rule_verdict(b, words)
        if rule == "junk":
            log.info("junk rule:band-ocr-junk: page %d %s band", i, b["where"])
            decided = True
            hits.append(b)
        else:
            if rule == "keep":
                log.info("junk rule:band-art-keep: page %d %s band suppressed", i, b["where"])
            units.append(_band_unit(i, b, [o for o in found if o is not b], own_shape=in_own_shape or rule == "keep"))
    return hits, units, decided


def _band_pass(
    sc: PageScan,
    skip: Container[int],
    decide_unit: store.DecideUnit,
    words: ocr.WordLists | None = None,
) -> _BandPass:
    """Apply band decisions and deterministic rules to the band pages of `sc` (excluding `skip`).

    An unsignable band is no band (no decision could be written on it): the page is judged as a page. An undecided
    band on a page in `own_shape` (_own_shape_pages) has no per-chapter reason, so a page whose bands are all such is
    judged as a page too (not banded): no unit of it would offer it otherwise. A page holding a band `junk cut --band`
    cut is banded whatever its shape.
    """
    sizes = [(w, h) for w, h in sc["sizes"]]
    own_shape = _own_shape_pages(sc)
    crops: dict[int, list[int]] = {}
    units: list[BandUnit] = []
    banded: set[int] = set()
    too_much: set[int] = set()
    for key, listed in sc["bands"].items():
        i = int(key)
        if i in skip:
            continue
        found = [b for b in listed if not store.unsignable("band", b["sig"])]
        if not found:
            continue
        hits, page_units_, decided = _page_band_hits(
            i, found, in_own_shape=i in own_shape, decide_unit=decide_unit, words=words
        )
        units.extend(page_units_)
        if decided or i not in own_shape or any(b.get("offered", False) for b in found):
            banded.add(i)
        box = _crop(hits, sizes[i]) if hits else None
        if box is not None:
            crops[i] = box
        elif hits:
            too_much.add(i)  # the bands would leave almost nothing: the page stays whole and is a candidate
    return _BandPass(crops, units, banded, too_much)


def _joins(
    keep: Sequence[int], sizes: Sequence[strip.Size], crops: Mapping[int, list[int]], rows: Mapping[str, Sequence[str]]
) -> list[list[int]]:
    """Run slice repair over the kept pages (in order), cropped where cropped: [[page, sliver]] of the joins it makes.

    rows: the scan's packed edge rows.
    """
    ksizes = [(crops[i][2] - crops[i][0], crops[i][3] - crops[i][1]) if i in crops else sizes[i] for i in keep]
    edges = {
        j: _unpack_edges(rows[_box_key(keep[j], crops.get(keep[j]))])
        for k in strip.slice_pairs(ksizes)
        for j in (k - 1, k)
    }
    return [[keep[j["page"]], keep[j["sliver"]]] for j in strip.find_slices(ksizes, edges) if j["join"]]


def slice_groups(
    content: Sequence[int], sizes: Sequence[Sequence[int]], rows: Mapping[str, Sequence[str]]
) -> list[list[int]]:
    """Return the chapter's real pages: its content pages in order, each with the slivers slice repair joins under it.

    Slice repair runs over every content page before any decision (no drops, no crops) on the scan's edge rows; a
    chapter with no such join has real pages of 1 page each (SPEC "Junk decisions", Units: Pages).
    """
    joined = {(a, b) for a, b in _joins(content, [(w, h) for w, h in sizes], {}, rows)}
    groups: list[list[int]] = []
    for prev, i in zip([None, *content], content, strict=False):
        if groups and (prev, i) in joined:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def scan_groups(sc: PageScan) -> list[list[int]]:
    """Return an unsplit page scan's real pages (slice_groups over its content, sizes and edge rows)."""
    return slice_groups(sc["content"], sc["sizes"], sc["rows"])


def active_head_pages(groups: Sequence[Sequence[int]], drops: Container[int]) -> set[int]:
    """Return the active head download-page indexes (SPEC "Junk decisions", Units: Pages).

    Walks the first PAGE_HEAD + HEAD_RESERVE real pages until PAGE_HEAD of them stand (a real page stands while any
    of its pages is not dropped) or the walk is exhausted. Every page of a visited real page is active.
    """
    active: set[int] = set()
    kept = 0
    for group in groups[: PAGE_HEAD + HEAD_RESERVE]:
        active.update(group)
        if any(i not in drops for i in group):
            kept += 1
            if kept >= PAGE_HEAD:
                break
    return active


def _active_edge_pass(sc: PageScan, decide_unit: store.DecideUnit) -> tuple[_EdgePass, set[int], set[int]]:
    """Run `_edge_pass` and `_white_ends` to a fixed point as head drops activate reserve pages."""
    content = sc["content"]
    groups = scan_groups(sc)
    white = set(sc["white"])
    drops: set[int] = set()
    active_head: set[int] = set()
    edge = _EdgePass(set(), {})
    for _ in range(HEAD_RESERVE + 1):
        active_head = active_head_pages(groups, drops)
        active_units = [u for u in sc["edges"] if not u.get("reserve") or u["page"] in active_head]
        edge = _edge_pass(active_units, decide_unit)
        next_drops = edge.drops | _white_ends([i for i in content if i not in edge.drops], white)
        # a real page whose every other page is dropped loses its white slivers too (a card's blank strip)
        next_drops |= {
            i
            for g in groups
            if any(j in next_drops for j in g) and all(j in next_drops or j in white for j in g)
            for i in g
        }
        if next_drops == drops:
            break
        drops = next_drops
    # On the final pass (HEAD_RESERVE + 1), active_head already covers every real page of the head walk.
    return edge, drops, active_head


def _reasons(
    sc: PageScan, band: _BandPass, joined: set[int], drops: Collection[int], active_head: Collection[int]
) -> dict[int, list[str]]:
    """Return the per-chapter candidate reasons of a scan's active edge pages (SPEC "Junk decisions", candidates).

    {page: [reason]}: size, else text (end_text_page; never a banded or joined page). An edge page whose bands are all
    decided (`junk` or `keep`, none `too_much` or `junk cut --band`) or suppressed (`reasons == []`) is judged by its
    kept crop's size (or uncropped size when no band is cropped); a page with an offered undecided band is offered by
    its band unit alone.
    """
    content = sc["content"]
    position = {i: k for k, i in enumerate(content)}
    offered_bands = {u["page"] for u in band.units if u["reasons"]}
    head_k = [position[i] for i in active_head if i not in drops]
    tail = {i for g in scan_groups(sc)[-strip.END_TAIL :] for i in g}
    tail_k = [position[i] for i in tail if i not in drops]
    active_edge_k = sorted(set(head_k) | set(tail_k))
    active_edge_pages = {content[k] for k in active_edge_k}
    person_cut = {int(p) for p, found in sc["bands"].items() if any(b.get("offered", False) for b in found)}
    edge_exempt = band.banded & (offered_bands | person_cut | band.too_much)
    cropped = active_edge_pages & set(band.crops) - offered_bands - person_cut - band.too_much
    csizes = [(w, h) for w, h in (sc["sizes"][i] for i in content)]
    boxes = {position[i]: band.crops[i] for i in cropped}
    scope = SizeScope(
        edge=active_edge_k,
        mid_exclude={position[i] for i in band.banded if i in position},
        dropped={position[i] for i in drops if i in position},
        cropped={k: (b[2] - b[0], b[3] - b[1]) for k, b in boxes.items()},
    )
    reasons = {
        content[k]: [why]
        for k, why in page_candidates(
            csizes,
            sc["aspects"],
            {position[i] for i in edge_exempt if i in position},
            {position[i] for i in joined if i in position},
            scope,
        )
    }
    texts = {position[u["page"]]: u["text"] for u in sc["edges"] if "text" in u}
    if len(texts) == min(strip.END_TAIL, len(content)) and content:
        last = end_text_page(csizes, texts)
        if last is not None and content[last] not in band.banded | joined and content[last] not in reasons:
            reasons[content[last]] = ["text"]
    return reasons


def decide(sc: PageScan | SplitScan, decide_unit: store.DecideUnit, words: ocr.WordLists | None = None) -> PageDecision:
    """Apply decisions to a page-format scan.

    decide_unit(kind, key text) -> the deciding row or None. Returns {"edit": the page-layout keys of the chapter edit,
    "undecided": [{"kind", "key", "page", "where"?, "reasons"}]}.
    """
    if sc["split"] is True:
        return _split_decide(sc, decide_unit)
    content, sizes = sc["content"], [(w, h) for w, h in sc["sizes"]]
    edge, drops, active_head = _active_edge_pass(sc, decide_unit)
    problem = plan.DROPS_EVERY_PAGE if content and set(content) <= drops else None
    band = _band_pass(sc, drops, decide_unit, words)
    joins = _joins([i for i in content if i not in drops], sizes, band.crops, sc["rows"])
    halved = {i for pair in sc["halves"] if not drops & set(pair) for i in pair}  # rejoined halved pairs
    partner = {a: b for x, y in joins if not {x, y} & halved for a, b in ((x, y), (y, x))}
    # a halved pair is 1 image: rejoined (once: a band cropped off its second half can make slice repair find it too)
    joins += [p for p in sc["halves"] if not drops & set(p) and p not in joins]
    joined = {i for pair in joins for i in pair}
    reasons = _reasons(sc, band, joined, drops, active_head)
    active_pages = {u["page"] for u in sc["edges"] if not u.get("reserve") or u["page"] in active_head}
    # "band" for an active edge page whose junk bands would leave too little (undecided bands are offered by own units)
    for i in sorted(band.too_much & active_pages):
        reasons.setdefault(i, []).append("band")
    offered = {u["page"] for u in sc["edges"] if u.get("offered")}
    offered_bands = {u["page"] for u in band.units if u["reasons"]}
    person_cut = {int(p) for p, found in sc["bands"].items() if any(b.get("offered", False) for b in found)}
    # a slice-repair pair's pages read their OCR (candidates.select offers them together); a halved pair's do not
    ocr_exempt = person_cut | offered_bands | halved | band.too_much
    edge_ocr = sc.get("edge_ocr", {})
    edge_clip = sc.get("edge_clip", {})
    undecided: list[PageUnit] = []
    for i, (kind, key) in sorted(edge.undecided.items()):
        if i in drops:
            continue
        why = reasons.get(i, []) + ([OFFERED] if i in offered else [])
        unit: PageUnit = {"kind": kind, "key": key, "page": i, "reasons": why, "offered": i in offered}
        if i in partner:
            unit["partner"] = partner[i]
        # Uncropped page text matches unit.png / fit_unit_rgb for Claude and ml_scorer train-serve parity.
        full_txt = edge_ocr.get(_box_key(i, None), "")
        if full_txt:
            unit["text"] = full_txt
        if i not in ocr_exempt:
            crop_box = band.crops.get(i)
            kept_txt = edge_ocr.get(_box_key(i, crop_box), "")
            if kept_txt:
                unit["ocr_text"] = kept_txt
                unit["ocr_height"] = (crop_box[3] - crop_box[1]) if crop_box is not None else sizes[i][1]
            if kind == "page" and crop_box is None and i not in offered and (clip_b64 := edge_clip.get(str(i))):
                unit["clip"] = clip_b64
        undecided.append(unit)
    return {
        "edit": {
            "split": False,
            "split_pages": None,
            "drop_pages": sorted(drops),
            "bands": [{"page": i, "box": band.crops[i]} for i in sorted(band.crops)],
            "join": joins,
        },
        "undecided": undecided + band.units,
        "kept_problem": problem,
    }


def _split_decide(sc: SplitScan, decide_unit: store.DecideUnit) -> PageDecision:
    """Apply decisions to a split scan: a stitched chapter's offered images and bands, else nothing but its split.

    A junk image is dropped; each band on an image not dropped is decided as any band (_page_band_hits, offered: a
    person's candidate), a junk one cropped off. White ends, joins and the size and text reasons do not apply: a
    stitched image is no page of the series' shape. Dropping every content image sets kept_problem.
    """
    offers = sc.get("offers") or {"edges": [], "bands": {}, "sizes": {}}
    edge = _edge_pass(offers["edges"], decide_unit)
    content = offers.get("content")
    problem = plan.DROPS_EVERY_PAGE if content and set(content) <= edge.drops else None
    crops: dict[int, list[int]] = {}
    units: list[BandUnit] = []
    for key, listed in offers["bands"].items():
        i = int(key)
        found = [b for b in listed if not store.unsignable("band", b["sig"])]
        if i in edge.drops or not found:
            continue
        hits, band_units, _ = _page_band_hits(i, found, in_own_shape=True, decide_unit=decide_unit, words=None)
        units.extend(band_units)
        w, h = offers["sizes"][key]
        box = _crop(hits, (w, h)) if hits else None
        if box is not None:
            crops[i] = box
    pages: list[PageUnit] = [
        {"kind": kind, "key": key, "page": i, "reasons": [OFFERED], "offered": True}
        for i, (kind, key) in sorted(edge.undecided.items())
    ]
    edit: plan.PageLayoutEdit = {
        "split": True,
        "split_pages": sc["pages"],
        "drop_pages": sorted(edge.drops),
        "bands": [{"page": i, "box": crops[i]} for i in sorted(crops)],
        "join": [],
    }
    return {"edit": edit, "undecided": [*pages, *units], "kept_problem": problem}
