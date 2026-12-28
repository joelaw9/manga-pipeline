"""Segment phase: pixels to blocks and leaves (SPEC "Junk decisions", Units).

Segments a chapter's stacked canvas into non-noise `block` and `leaf` units using voids, agreed junctions, and (for
non-stitched tall `pages` pages across the whole chapter) closest interior seams within `+-TALL_PAGE_WINDOW` of
`excess` (no minimum block height). `segment_chapter` runs in 1 streaming pass over `seams.find_seams`, signing
end-zone leaves (`pages` layout with `cv.split is None` only; `strip` emits blocks only) from native pages and blocks
from scaled page crops without re-decoding pages (flushing at every settled agreed junction and void). Segment
filters no `page_end` block: Propose and Determination do.
"""

import base64
import binascii
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import canvas, seams
from manga_pipeline.replies import Json

SEGMENT_VERSION = 5
BAND_SEARCH = 0.12  # page-end block reach share of canvas page_th
TALL_PAGE_WINDOW = 0.03  # +-3% of page_th around excess where a seam splits a tall page

type UnitKind = Literal["block", "leaf"]
type Ground = Literal["own"]
type PageEnd = Literal["top", "bottom"]


class Unit(TypedDict):
    """1 segmented block or leaf unit on a chapter canvas."""

    id: int
    kind: UnitKind
    rows: tuple[int, int]
    box: tuple[int, int, int, int]
    pages: list[canvas.PageSpan]
    zone: canvas.Zone
    ground: Ground
    signature: str
    parent: int | None
    members: list[int]
    page_index: int | None
    page_end: PageEnd | None
    seams: list[seams.Seam]


@dataclass(frozen=True)
class SegmentResult:
    """Output of `segment_chapter`: version, canvas, whole-canvas seams, tall-page cuts, and signed units."""

    version: int
    cv: canvas.Canvas
    canvas_seams: seams.CanvasSeams
    units: tuple[Unit, ...]
    extra_splits: tuple[int, ...]


def _subtract_ranges(lo: int, hi: int, taken: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return `[lo, hi)` minus any overlapping `taken` intervals."""
    merged: list[tuple[int, int]] = []
    for a, b in sorted(taken):
        if b <= lo or a >= hi:
            continue
        ca, cb = max(lo, a), min(hi, b)
        if ca >= cb:
            continue
        if merged and ca <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], cb))
        else:
            merged.append((ca, cb))
    out: list[tuple[int, int]] = []
    pos = lo
    for a, b in merged:
        if pos < a:
            out.append((pos, a))
        pos = max(pos, b)
    if pos < hi:
        out.append((pos, hi))
    return out


def _split_at_boundaries(
    intervals: Sequence[tuple[int, int]],
    voids: Sequence[tuple[int, int]],
    agreed_junctions: Sequence[int],
) -> list[tuple[int, int]]:
    """Split intervals at voids (dropping void rows) and agreed junctions (strictly inside)."""
    after_voids: list[tuple[int, int]] = []
    for lo, hi in intervals:
        after_voids.extend(_subtract_ranges(lo, hi, voids))
    out: list[tuple[int, int]] = []
    for lo, hi in after_voids:
        inner = [j for j in agreed_junctions if lo < j < hi]
        pts = [lo, *inner, hi]
        out.extend((a, b) for a, b in pairwise(pts) if a < b)
    return out


def _trim_blank(blank: NDArray[np.bool_], lo: int, hi: int) -> tuple[int, int] | None:
    ink = np.flatnonzero(~blank[lo:hi])
    if ink.size == 0:
        return None
    return lo + int(ink[0]), lo + int(ink[-1]) + 1


def segment_range(
    cv: canvas.Canvas,
    cs: seams.CanvasSeams,
    rows: tuple[int, int] | None = None,
    *,
    taken: Sequence[tuple[int, int]] = (),
    extra_splits: Sequence[int] = (),
) -> list[tuple[int, int]]:
    """Partition canvas `rows` `[lo, hi)` minus `taken` at voids, agreed junctions, and `extra_splits`."""
    lo, end = (0, cv.height) if rows is None else rows
    if not (0 <= lo <= end <= cv.height):
        msg = f"canvas range [{lo}, {end}) out of bounds for height {cv.height}"
        raise ValueError(msg)
    for a, b in taken:
        if not (0 <= a < b <= cv.height):
            msg = f"taken range [{a}, {b}) out of bounds or empty for height {cv.height}"
            raise ValueError(msg)
    for r in extra_splits:
        if not (0 < r < cv.height):
            msg = f"extra split row {r} out of bounds for height {cv.height}"
            raise ValueError(msg)
    if lo == end:
        return []
    kept = _subtract_ranges(lo, end, taken)
    boundaries = tuple(sorted({*cs.agreed_junctions, *extra_splits}))
    split = _split_at_boundaries(kept, cs.voids, boundaries)
    out: list[tuple[int, int]] = []
    for a, b in split:
        trimmed = _trim_blank(cs.blank, a, b)
        if trimmed is not None:
            out.append(trimmed)
    return out


def _sign_crop(im: Image.Image) -> str | None:
    """Return signature text for `im`, or None when uniform or unsignable (noise is not a unit)."""
    if images.is_uniform(im):
        return None
    sig = images.signature(im)
    if images.unsignable(sig):
        return None
    return images.sig_to_str(sig)


def _tall_geometry(cv: canvas.Canvas, page_pos: int) -> tuple[float, float, int] | None:
    """Return `(page_th, excess, reach)` when `page_pos` is a tall non-stitched `pages` page, else None."""
    if cv.split is not None or cv.page_shape is None:
        return None
    p = cv.pages[page_pos]
    page_th = cv.width * cv.page_shape
    if p["th"] <= page_th * (1 + strip.SLICE_REPAIR["band_tolerance"]):
        return None
    excess = p["th"] - page_th
    return page_th, excess, int(excess + round(page_th * BAND_SEARCH))


def _page_end_tag(
    cv: canvas.Canvas,
    page_pos: int,
    block_rows: tuple[int, int],
    *,
    is_first: bool,
    is_last: bool,
) -> PageEnd | None:
    """Return `'top'` or `'bottom'` for a page-end block on a tall non-stitched page, else None."""
    geom = _tall_geometry(cv, page_pos)
    if geom is None:
        return None
    _, _, reach = geom
    p = cv.pages[page_pos]
    b0, b1 = block_rows
    p_end = p["top"] + p["th"]
    if (b0, b1) == (p["top"], p_end) or not (p["top"] <= b0 < b1 <= p_end):
        return None
    can_top = is_first and b1 <= p["top"] + reach
    can_bot = is_last and b0 >= p_end - reach
    if can_top and can_bot:
        return "top" if (b0 - p["top"]) <= (p_end - b1) else "bottom"
    if can_top or can_bot:
        return "top" if can_top else "bottom"
    return None


def _containing_page_pos(cv: canvas.Canvas, rows: tuple[int, int]) -> int | None:
    b0, b1 = rows
    for pos, p in enumerate(cv.pages):
        if p["th"] > 0 and p["top"] <= b0 and b1 <= p["top"] + p["th"]:
            return pos
    return None


def _assemble_crop(parts: Sequence[tuple[int, Image.Image]], width: int, lo: int, hi: int) -> Image.Image:
    out = Image.new("RGB", (width, hi - lo), "white")
    for p_top, im in parts:
        a = max(lo, p_top)
        b = min(hi, p_top + im.height)
        if a < b:
            out.paste(im.crop((0, a - p_top, width, b - p_top)), (0, a - lo))
    return out


def _trailing_blank(blank: NDArray[np.bool_]) -> int:
    non_blank = np.flatnonzero(~blank)
    if non_blank.size == 0:
        return blank.shape[0]
    return blank.shape[0] - int(non_blank[-1]) - 1


def _has_ink_outside(blank: NDArray[np.bool_], lo: int, hi: int, taken: Sequence[tuple[int, int]]) -> bool:
    return any(not bool(blank[a:b].all()) for a, b in _subtract_ranges(lo, hi, taken))


class _BlockSigner:
    """Signs blocks incrementally during `seams.find_seams` with 1 decode per page.

    Buffers scaled pages only across unsettled rows; `on_settled` flushes at every settled agreed junction
    (`width_change`, `has_blank`, `has_break`) and every settled void, freeing memory immediately.
    """

    def __init__(self, cv: canvas.Canvas, min_void: int, ez_set: set[int]) -> None:
        self._cv = cv
        self._void_min = min_void
        self._ez_set = ez_set
        self.leaf_sigs: dict[int, str] = {}
        self.block_sigs: dict[tuple[int, int], str | None] = {}
        self._parts: list[tuple[int, Image.Image]] = []
        self._seg_blanks: list[NDArray[np.bool_]] = []
        self._seg_start: int | None = None
        self._buf_end = 0
        self._blank_run = 0
        self._maybe_void = False

    def _reset(self) -> None:
        self._parts.clear()
        self._seg_blanks.clear()
        self._seg_start = None
        self._blank_run = 0
        self._maybe_void = False

    def _sign_prefix(self, prefix_blank: NDArray[np.bool_], seg_start: int) -> None:
        voids, _ = seams.split_blank_runs(prefix_blank, self._void_min)
        pos = 0
        n = prefix_blank.shape[0]
        intervals: list[tuple[int, int]] = []
        for vs, ve in voids:
            if pos < vs:
                intervals.append((pos, vs))
            pos = ve
        if pos < n:
            intervals.append((pos, n))
        for a, b in intervals:
            trimmed = _trim_blank(prefix_blank, a, b)
            if trimmed is None:
                continue
            lo = seg_start + trimmed[0]
            hi = seg_start + trimmed[1]
            self.block_sigs[lo, hi] = _sign_crop(_assemble_crop(self._parts, self._cv.width, lo, hi))

    def _flush_up_to(self, cut_row: int) -> None:
        if self._seg_start is None or not self._parts or cut_row <= self._seg_start:
            return
        seg_start = self._seg_start
        cut_end = min(cut_row, self._buf_end)
        blank = np.concatenate(self._seg_blanks)
        prefix_len = cut_end - seg_start
        self._sign_prefix(blank[:prefix_len], seg_start)
        new_parts: list[tuple[int, Image.Image]] = []
        for p_start, im in self._parts:
            p_end = p_start + im.height
            if p_end <= cut_end:
                continue
            if p_start < cut_end:
                new_parts.append((cut_end, im.crop((0, cut_end - p_start, self._cv.width, im.height))))
            else:
                new_parts.append((p_start, im))
        new_blank = blank[prefix_len:]
        if new_parts:
            self._parts = new_parts
            self._seg_blanks = [new_blank]
            self._seg_start = cut_end
            self._blank_run = _trailing_blank(new_blank)
        else:
            self._reset()

    def flush(self) -> None:
        """Sign and clear any trailing open segment at end of chapter."""
        self._flush_up_to(self._buf_end)

    def on_page(self, k: int, native_im: Image.Image, scaled: Image.Image, blank_slice: NDArray[np.bool_]) -> None:
        p = self._cv.pages[k]
        if self._cv.layout == "pages" and self._cv.split is None and k in self._ez_set:
            sig = _sign_crop(native_im)
            if sig is not None:
                self.leaf_sigs[k] = sig
        if self._seg_start is None:
            self._seg_start = p["top"]
        self._parts.append((p["top"], scaled))
        self._seg_blanks.append(blank_slice)
        self._buf_end = p["top"] + blank_slice.shape[0]
        non_blank = np.flatnonzero(~blank_slice)
        if non_blank.size == 0:
            self._blank_run += blank_slice.shape[0]
            if self._blank_run >= self._void_min:
                self._maybe_void = True
            return
        lead = int(non_blank[0])
        if self._blank_run + lead >= self._void_min or seams.split_blank_runs(blank_slice, self._void_min)[0]:
            self._maybe_void = True
        self._blank_run = blank_slice.shape[0] - int(non_blank[-1]) - 1

    def on_settled(self, newly_agreed: tuple[int, ...], safe_up_to: int) -> None:
        for j_row in newly_agreed:
            self._flush_up_to(j_row)
        if not self._maybe_void or self._seg_start is None or not self._parts or safe_up_to <= self._seg_start:
            return
        buf_len = self._buf_end - self._seg_start
        limit = min(safe_up_to, self._buf_end) - self._seg_start
        voids, _ = seams.split_blank_runs(np.concatenate(self._seg_blanks)[:limit], self._void_min)
        if voids:
            self._flush_up_to(self._seg_start + voids[-1][1])
        if limit == buf_len:
            self._maybe_void = False


@dataclass(frozen=True)
class _TallCandidate:
    dist: float
    neg_rank: tuple[int, int, float]
    cut: int
    is_void: bool


def _gap_dist_cut_edge(span: tuple[int, int], target: float, side: PageEnd) -> tuple[float, int, int]:
    """Return `(dist, cut_row, reach_edge)` for a blank span `[start, end)` on `side`."""
    start, end = span
    dist = 0.0 if start <= target <= end else float(min(abs(start - target), abs(end - target)))
    if side == "top":
        return dist, end, start
    return dist, start, end


def _in_side_reach(edge: int, page_bounds: tuple[int, int], reach: int, side: PageEnd) -> bool:
    p_top, p_end = page_bounds
    return (p_top <= edge <= p_top + reach) if side == "top" else (p_end - reach <= edge <= p_end)


def _pick_tall_side(
    voids: Sequence[tuple[int, int]],
    interior: Sequence[seams.Seam],
    page_bounds: tuple[int, int],
    geom: tuple[float, float, int],
    side: PageEnd,
) -> _TallCandidate | None:
    p_top, p_end = page_bounds
    page_th, excess, reach = geom
    target = p_top + excess if side == "top" else p_end - excess
    win = round(page_th * TALL_PAGE_WINDOW)
    # Any qualifying void within +-TALL_PAGE_WINDOW suppresses non-void extra splits on this side.
    void_hits: list[_TallCandidate] = []
    for vs, ve in voids:
        dist, cut, reach_edge = _gap_dist_cut_edge((vs, ve), target, side)
        if _in_side_reach(reach_edge, page_bounds, reach, side) and dist <= win:
            void_hits.append(_TallCandidate(dist, (-5, -(ve - vs), 0.0), cut, is_void=True))
    if void_hits:
        return min(void_hits, key=lambda c: (c.dist, c.neg_rank))
    found: list[_TallCandidate] = []
    for s in interior:
        if "gutter" in s["kinds"]:
            dist, cut, reach_edge = _gap_dist_cut_edge((s["start"], s["end"]), target, side)
            if not _in_side_reach(reach_edge, page_bounds, reach, side):
                continue
        else:
            cut = s["row"]
            dist = abs(float(cut) - target)
            if not ((p_top < cut <= p_top + reach) if side == "top" else (p_end - reach <= cut < p_end)):
                continue
        if dist <= win:
            rk = seams.strength(s)
            found.append(_TallCandidate(dist, (-rk[0], -rk[1], -rk[2]), cut, is_void=False))
    if not found:
        return None
    return min(found, key=lambda c: (c.dist, c.neg_rank))


def _tall_page_splits(
    cv: canvas.Canvas,
    cs: seams.CanvasSeams,
    cache: dict[str, Image.Image],
) -> tuple[int, ...]:
    """Find whole-chapter interior seam splits within +-3% of `excess` on tall non-stitched `pages` pages."""
    if cv.split is not None or cv.page_shape is None:
        return ()
    first_set = set(cv.end_zones.first_pages)
    last_set = set(cv.end_zones.last_pages)
    cuts: set[int] = set()
    for pos, p in enumerate(cv.pages):
        geom = _tall_geometry(cv, pos)
        if geom is None:
            continue
        p_top, p_end = p["top"], p["top"] + p["th"]
        # Clamp voids overlapping page margins (excluding a completely blank page).
        page_voids = [
            (max(vs, p_top), min(ve, p_end))
            for vs, ve in cs.voids
            if vs < p_end and ve > p_top and not (vs <= p_top and ve >= p_end)
        ]
        # ponytail: interior_seams scans the full page, not only the windows its 2 cuts are picked in.
        interior = seams.interior_seams(cv, p_top, p_end, canvas_seams=cs, cache=cache)
        top = _pick_tall_side(page_voids, interior, (p_top, p_end), geom, "top")
        bot = _pick_tall_side(page_voids, interior, (p_top, p_end), geom, "bottom")
        chosen: list[_TallCandidate] = []
        if top is not None and bot is not None:
            if top.cut < bot.cut:
                chosen.extend((top, bot))
            else:
                top_key = (top.dist, 0 if pos in first_set else 1, top.neg_rank)
                bot_key = (bot.dist, 0 if pos in last_set else 1, bot.neg_rank)
                chosen.append(top if top_key <= bot_key else bot)
        elif top is not None:
            chosen.append(top)
        elif bot is not None:
            chosen.append(bot)
        for cand in chosen:
            if not cand.is_void:
                cuts.add(cand.cut)
    return tuple(sorted(cuts))


def _assign_page_ends(
    cv: canvas.Canvas,
    cs: seams.CanvasSeams,
    blocks: Sequence[Unit],
    *,
    taken: Sequence[tuple[int, int]] = (),
) -> None:
    """Tag geometric `page_end` blocks on tall non-stitched `pages` pages across the whole chapter."""
    for u in blocks:
        pos = _containing_page_pos(cv, u["rows"])
        if pos is None:
            continue
        p = cv.pages[pos]
        b0, b1 = u["rows"]
        is_first = not _has_ink_outside(cs.blank, p["top"], b0, taken)
        is_last = not _has_ink_outside(cs.blank, b1, p["top"] + p["th"], taken)
        tag = _page_end_tag(cv, pos, u["rows"], is_first=is_first, is_last=is_last)
        if tag is not None:
            u["page_end"] = tag


def _make_block_unit(
    unit_id: int,
    rows: tuple[int, int],
    cv: canvas.Canvas,
    cs: seams.CanvasSeams,
    sig: str,
) -> Unit:
    b0, b1 = rows
    return {
        "id": unit_id,
        "kind": "block",
        "rows": rows,
        "box": (0, b0, cv.width, b1),
        "pages": canvas.to_page_spans(cv, b0, b1),
        "zone": canvas.zone_of(cv, b0, b1),
        "ground": "own",
        "signature": sig,
        "parent": None,
        "members": [],
        "page_index": None,
        "page_end": None,
        "seams": seams.canvas_seams_in(cs, b0, b1),
    }


def _sign_block(
    cv: canvas.Canvas,
    rows: tuple[int, int],
    signer: _BlockSigner | None,
    cache: dict[str, Image.Image],
) -> str | None:
    if signer is not None and rows in signer.block_sigs:
        return signer.block_sigs[rows]
    b0, b1 = rows
    return _sign_crop(canvas.render_rows(cv, b0, b1, cache))


def _build_leaves(
    cv: canvas.Canvas,
    cs: seams.CanvasSeams,
    ez_pages: Sequence[int],
    leaf_sigs: dict[int, str],
) -> tuple[list[Unit], dict[int, Unit]]:
    leaves: list[Unit] = []
    leaf_by_pos: dict[int, Unit] = {}
    if cv.layout != "pages" or cv.split is not None:
        return leaves, leaf_by_pos
    for pos in ez_pages:
        p = cv.pages[pos]
        if p["th"] <= 0 or pos not in leaf_sigs:
            continue
        p_end = p["top"] + p["th"]
        leaf: Unit = {
            "id": len(leaves),
            "kind": "leaf",
            "rows": (p["top"], p_end),
            "box": (0, p["top"], cv.width, p_end),
            "pages": [{"page": p["page"], "y0": 0, "y1": p["h"]}],
            "zone": canvas.zone_of(cv, p["top"], p_end),
            "ground": "own",
            "signature": leaf_sigs[pos],
            "parent": None,
            "members": [],
            "page_index": p["page"],
            "page_end": None,
            "seams": seams.canvas_seams_in(cs, p["top"], p_end),
        }
        leaves.append(leaf)
        leaf_by_pos[pos] = leaf
    return leaves, leaf_by_pos


def segment_canvas(
    cv: canvas.Canvas,
    *,
    on_page: Callable[[canvas.Canvas, int, canvas.CanvasPage, Image.Image], None] | None = None,
    page_cache: dict[str, Image.Image] | None = None,
) -> SegmentResult:
    """Segment a pre-built `Canvas` into non-noise `block` and `leaf` units in 1 streaming pass."""
    ez_pages = tuple(dict.fromkeys((*cv.end_zones.first_pages, *cv.end_zones.last_pages)))
    ez_set = set(ez_pages)
    min_void = seams.void_min(cv.width)
    signer = _BlockSigner(cv, min_void, ez_set)
    if on_page is None:
        page_hook: seams.PageHook = signer.on_page
    else:

        def _wrapped_hook(k: int, native_im: Image.Image, scaled: Image.Image, blank_slice: NDArray[np.bool_]) -> None:
            signer.on_page(k, native_im, scaled, blank_slice)
            on_page(cv, k, cv.pages[k], native_im)

        page_hook = _wrapped_hook

    cs = seams.find_seams(cv, on_page=page_hook, on_settled=signer.on_settled, page_cache=page_cache)
    signer.flush()

    leaves, leaf_by_pos = _build_leaves(cv, cs, ez_pages, signer.leaf_sigs)
    next_id = len(leaves)
    blocks: list[Unit] = []
    cache: dict[str, Image.Image] = {}
    extra_splits = _tall_page_splits(cv, cs, cache)

    for b0, b1 in segment_range(cv, cs, extra_splits=extra_splits):
        # Exact-fill dedup: drop a block that fills a leaf's page identically.
        pos = _containing_page_pos(cv, (b0, b1))
        if pos is not None and pos in leaf_by_pos:
            lp = cv.pages[pos]
            if (b0, b1) == (lp["top"], lp["top"] + lp["th"]):
                continue
        sig = _sign_block(cv, (b0, b1), signer, cache)
        if sig is None:
            continue
        unit = _make_block_unit(next_id, (b0, b1), cv, cs, sig)
        if pos is not None and pos in leaf_by_pos:
            leaf = leaf_by_pos[pos]
            unit["parent"] = leaf["id"]
            leaf["members"].append(unit["id"])
        blocks.append(unit)
        next_id += 1

    _assign_page_ends(cv, cs, blocks)
    return SegmentResult(
        version=SEGMENT_VERSION,
        cv=cv,
        canvas_seams=cs,
        units=(*leaves, *blocks),
        extra_splits=extra_splits,
    )


def segment_chapter(
    paths: Sequence[str | Path],
    names: Sequence[str],
    sizes: Sequence[strip.Size],
    *,
    layout: canvas.Layout,
    aspects: Sequence[float] | None = None,
) -> SegmentResult:
    """Segment a chapter into non-noise `block` and `leaf` units in 1 streaming pass over `seams.find_seams`."""
    page_cache: dict[str, Image.Image] = {}
    cv = canvas.build_canvas_spec(
        paths, names, sizes, canvas.CanvasSpec(layout=layout, aspects=aspects), page_cache=page_cache
    )
    return segment_canvas(cv, page_cache=page_cache)


def with_extra_splits(result: SegmentResult, extra_splits: Sequence[int]) -> SegmentResult:
    """Return a copy of `result` with `extra_splits` unioned into `result.extra_splits`."""
    merged = tuple(sorted({*result.extra_splits, *extra_splits}))
    return SegmentResult(result.version, result.cv, result.canvas_seams, result.units, merged)


def resegment_range(
    result: SegmentResult,
    rows: tuple[int, int],
    *,
    next_id: int,
    taken: Sequence[tuple[int, int]] = (),
    cache: dict[str, Image.Image] | None = None,
) -> list[Unit]:
    """Incrementally re-segment canvas `rows` `[lo, hi)` after `taken` rows are removed.

    Does not mutate `result.units` (including any leaf's `members` list); callers record new member links themselves.
    """
    if result.units and next_id <= max(u["id"] for u in result.units):
        msg = f"next_id ({next_id}) must exceed existing max unit id"
        raise ValueError(msg)
    cv, cs = result.cv, result.canvas_seams
    leaf_by_page = {
        u["page_index"]: u["id"] for u in result.units if u["kind"] == "leaf" and u["page_index"] is not None
    }
    work_cache = {} if cache is None else cache
    blocks: list[Unit] = []
    cur_id = next_id
    for b0, b1 in segment_range(cv, cs, rows, taken=taken, extra_splits=result.extra_splits):
        pos = _containing_page_pos(cv, (b0, b1))
        if pos is not None:
            lp = cv.pages[pos]
            if lp["page"] in leaf_by_page and (b0, b1) == (lp["top"], lp["top"] + lp["th"]):
                continue
        sig = _sign_block(cv, (b0, b1), None, work_cache)
        if sig is None:
            continue
        unit = _make_block_unit(cur_id, (b0, b1), cv, cs, sig)
        if pos is not None and cv.pages[pos]["page"] in leaf_by_page:
            unit["parent"] = leaf_by_page[cv.pages[pos]["page"]]
        blocks.append(unit)
        cur_id += 1
    _assign_page_ends(cv, cs, blocks, taken=taken)
    return blocks


_JUNCTION_LEN = 7
_UNIT_TUPLE_LEN = 8
_ROW_PAIR_LEN = 2


def serialize_segment(seg: SegmentResult) -> dict[str, Json]:
    """Serialize a `SegmentResult` (excluding local paths and derived unit fields) to compact JSON."""
    cs = seg.canvas_seams
    blank_len = int(cs.blank.size)
    blank_b64 = (
        "" if blank_len == 0 else base64.b64encode(zlib.compress(np.packbits(cs.blank).tobytes())).decode("ascii")
    )
    split_doc: Json = None if seg.cv.split is None else {"kind": seg.cv.split.kind, "pages": seg.cv.split.pages}
    return {
        "version": seg.version,
        "split": split_doc,
        "void_min": int(cs.void_min),
        "blank_len": blank_len,
        "blank_b64": blank_b64,
        "voids": [[a, b] for a, b in cs.voids],
        "gutters": [[a, b] for a, b in cs.gutters],
        "junctions": [
            [
                j["row"],
                j["page_before"],
                j["page_after"],
                j["width_change"],
                j["has_blank"],
                j["has_break"],
                j["agreed"],
            ]
            for j in cs.junctions
        ],
        "agreed_junctions": list(cs.agreed_junctions),
        "extra_splits": list(seg.extra_splits),
        "units": [
            [
                u["id"],
                u["kind"],
                [u["rows"][0], u["rows"][1]],
                u["signature"],
                u["parent"],
                list(u["members"]),
                u["page_index"],
                u["page_end"],
            ]
            for u in seg.units
        ],
    }


def _req_int(val: Json, label: str) -> int:
    if type(val) is not int:
        msg = f"segment.{label} must be int, got {val!r}"
        raise ValueError(msg)
    return val


def _req_opt_int(val: Json, label: str) -> int | None:
    if val is None:
        return None
    return _req_int(val, label)


def _req_bool(val: Json, label: str) -> bool:
    if type(val) is not bool:
        msg = f"segment.{label} must be bool, got {val!r}"
        raise ValueError(msg)
    return val


def _req_str(val: Json, label: str) -> str:
    if not isinstance(val, str):
        msg = f"segment.{label} must be str, got {val!r}"
        raise ValueError(msg)
    return val


def _req_int_list(val: Json, label: str) -> list[int]:
    if not isinstance(val, list):
        msg = f"segment.{label} must be list, got {val!r}"
        raise ValueError(msg)
    return [_req_int(item, f"{label}[]") for item in val]


def _req_pair_tuple(val: Json, label: str, max_height: int) -> tuple[tuple[int, int], ...]:
    if not isinstance(val, list):
        msg = f"segment.{label} must be list, got {val!r}"
        raise ValueError(msg)
    out: list[tuple[int, int]] = []
    for item in val:
        if not isinstance(item, list) or len(item) != _ROW_PAIR_LEN:
            msg = f"segment.{label} item must be [start, end], got {item!r}"
            raise ValueError(msg)
        a = _req_int(item[0], f"{label}[0]")
        b = _req_int(item[1], f"{label}[1]")
        if not (0 <= a < b <= max_height):
            msg = f"segment.{label} range [{a}, {b}) out of bounds for height {max_height}"
            raise ValueError(msg)
        out.append((a, b))
    return tuple(out)


def _parse_split(val: Json) -> canvas.Split | None:
    if val is None:
        return None
    if not isinstance(val, dict) or "kind" not in val or "pages" not in val:
        msg = f"segment.split must be null or {{'kind': ..., 'pages': int | null}}, got {val!r}"
        raise ValueError(msg)
    raw_kind = _req_str(val["kind"], "split.kind")
    if raw_kind not in ("stitched", "resliced", "restitched"):
        msg = f"segment.split.kind must be 'stitched', 'resliced', or 'restitched', got {raw_kind!r}"
        raise ValueError(msg)
    kind: canvas.SplitKind = (
        "stitched" if raw_kind == "stitched" else ("resliced" if raw_kind == "resliced" else "restitched")
    )
    return canvas.Split(kind, _req_opt_int(val["pages"], "split.pages"))


def _parse_blank(raw_doc: dict[str, Json], cv_height: int) -> NDArray[np.bool_]:
    blank_len = _req_int(raw_doc["blank_len"], "blank_len")
    if blank_len != cv_height:
        msg = f"segment.blank_len ({blank_len}) does not match canvas height ({cv_height})"
        raise ValueError(msg)
    blank_b64 = _req_str(raw_doc["blank_b64"], "blank_b64")
    if blank_len == 0:
        if blank_b64 != "":
            msg = "segment.blank_b64 must be empty when blank_len is 0"
            raise ValueError(msg)
        return np.zeros(0, dtype=bool)
    try:
        packed = np.frombuffer(zlib.decompress(base64.b64decode(blank_b64, validate=True)), dtype=np.uint8)
    except (binascii.Error, zlib.error, ValueError) as exc:
        msg = f"segment.blank_b64 is corrupt: {exc}"
        raise ValueError(msg) from exc
    expected_bytes = (blank_len + 7) // 8
    if packed.size != expected_bytes:
        msg = f"segment.blank_b64 decoded {packed.size} bytes, expected {expected_bytes}"
        raise ValueError(msg)
    return np.unpackbits(packed)[:blank_len].astype(bool)


def _parse_junctions(val: Json) -> tuple[seams.Junction, ...]:
    if not isinstance(val, list):
        msg = f"segment.junctions must be list, got {val!r}"
        raise ValueError(msg)
    out: list[seams.Junction] = []
    for item in val:
        if not isinstance(item, list) or len(item) != _JUNCTION_LEN:
            msg = f"segment.junctions item must have {_JUNCTION_LEN} fields, got {item!r}"
            raise ValueError(msg)
        out.append(
            {
                "row": _req_int(item[0], "junction.row"),
                "page_before": _req_int(item[1], "junction.page_before"),
                "page_after": _req_int(item[2], "junction.page_after"),
                "width_change": _req_bool(item[3], "junction.width_change"),
                "has_blank": _req_bool(item[4], "junction.has_blank"),
                "has_break": _req_bool(item[5], "junction.has_break"),
                "agreed": _req_bool(item[6], "junction.agreed"),
            }
        )
    return tuple(out)


def _parse_unit(item: Json, cv: canvas.Canvas, cs: seams.CanvasSeams) -> Unit:
    if not isinstance(item, list) or len(item) != _UNIT_TUPLE_LEN:
        msg = f"segment.units item must have {_UNIT_TUPLE_LEN} fields, got {item!r}"
        raise ValueError(msg)
    uid = _req_int(item[0], "unit.id")
    raw_kind = _req_str(item[1], "unit.kind")
    if raw_kind not in ("block", "leaf"):
        msg = f"segment.unit.kind must be 'block' or 'leaf', got {raw_kind!r}"
        raise ValueError(msg)
    kind: UnitKind = "block" if raw_kind == "block" else "leaf"
    raw_rows = item[2]
    if not isinstance(raw_rows, list) or len(raw_rows) != _ROW_PAIR_LEN:
        msg = f"segment.unit.rows must be [r0, r1], got {raw_rows!r}"
        raise ValueError(msg)
    r0 = _req_int(raw_rows[0], "unit.rows[0]")
    r1 = _req_int(raw_rows[1], "unit.rows[1]")
    canvas.check_rows(cv, r0, r1)
    sig = _req_str(item[3], "unit.signature")
    parent = _req_opt_int(item[4], "unit.parent")
    members = _req_int_list(item[5], "unit.members")
    page_index = _req_opt_int(item[6], "unit.page_index")
    raw_pe = item[7]
    if raw_pe not in (None, "top", "bottom"):
        msg = f"segment.unit.page_end must be null, 'top', or 'bottom', got {raw_pe!r}"
        raise ValueError(msg)
    page_end: PageEnd | None = "top" if raw_pe == "top" else ("bottom" if raw_pe == "bottom" else None)
    if kind == "leaf":
        if page_index is None:
            msg = f"segment.unit {uid} leaf is missing page_index"
            raise ValueError(msg)
        lp = next((p for p in cv.pages if p["page"] == page_index), None)
        if lp is None:
            msg = f"segment.unit {uid} leaf page_index {page_index} not in canvas"
            raise ValueError(msg)
        pages: list[canvas.PageSpan] = [{"page": lp["page"], "y0": 0, "y1": lp["h"]}]
    else:
        pages = canvas.to_page_spans(cv, r0, r1)
    return {
        "id": uid,
        "kind": kind,
        "rows": (r0, r1),
        "box": (0, r0, cv.width, r1),
        "pages": pages,
        "zone": canvas.zone_of(cv, r0, r1),
        "ground": "own",
        "signature": sig,
        "parent": parent,
        "members": members,
        "page_index": page_index,
        "page_end": page_end,
        "seams": seams.canvas_seams_in(cs, r0, r1),
    }


def deserialize_segment(
    raw: Json | None,
    paths: Sequence[str | Path],
    names: Sequence[str],
    sizes: Sequence[strip.Size],
    spec: canvas.CanvasSpec,
) -> SegmentResult:
    """Rebuild a `SegmentResult` from `serialize_segment` output without re-running `split_of` or `find_seams`."""
    if not isinstance(raw, dict):
        msg = f"segment must be a JSON object, got {type(raw).__name__}"
        raise ValueError(msg)
    required = (
        "version",
        "split",
        "void_min",
        "blank_len",
        "blank_b64",
        "voids",
        "gutters",
        "junctions",
        "agreed_junctions",
        "extra_splits",
        "units",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        msg = f"segment missing field(s): {', '.join(missing)}"
        raise ValueError(msg)
    version = _req_int(raw["version"], "version")
    if version != SEGMENT_VERSION:
        msg = f"segment version {version} does not match {SEGMENT_VERSION}"
        raise ValueError(msg)
    split = _parse_split(raw["split"])
    cv = canvas.build_canvas_spec(paths, names, sizes, canvas.CanvasSpec(spec.layout, spec.aspects, split))
    v_min = _req_int(raw["void_min"], "void_min")
    if v_min < 1:
        msg = f"segment.void_min must be >= 1, got {v_min}"
        raise ValueError(msg)
    blank = _parse_blank(raw, cv.height)
    voids = _req_pair_tuple(raw["voids"], "voids", cv.height)
    gutters = _req_pair_tuple(raw["gutters"], "gutters", cv.height)
    junctions = _parse_junctions(raw["junctions"])
    agreed = tuple(_req_int_list(raw["agreed_junctions"], "agreed_junctions"))
    extra_splits = tuple(_req_int_list(raw["extra_splits"], "extra_splits"))
    cs = seams.CanvasSeams(blank, v_min, voids, gutters, junctions, agreed)
    raw_units = raw["units"]
    if not isinstance(raw_units, list):
        msg = f"segment.units must be list, got {raw_units!r}"
        raise ValueError(msg)
    units = tuple(_parse_unit(item, cv, cs) for item in raw_units)
    return SegmentResult(version=version, cv=cv, canvas_seams=cs, units=units, extra_splits=extra_splits)
