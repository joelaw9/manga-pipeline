"""Segment phase: pixels to blocks and leaves (SPEC "Junk decisions", Units; Phase 1.2 + 1.4).

Segments a chapter's stacked canvas into non-noise `block` and `leaf` units using voids, agreed junctions, and (for
non-stitched tall `pages` pages across the whole chapter, D46) closest interior seams within `+-TALL_PAGE_WINDOW` of
`excess` (no minimum block height, D3). `segment_chapter` runs in 1 streaming pass over `seams.find_seams`, signing
end-zone leaves (`pages` layout with `cv.split is None` only; `strip` emits blocks only) from native pages and blocks
from scaled page crops without re-decoding pages (flushing at every settled agreed junction and void). All filtering
of `page_end` blocks belongs in Propose/Determination, not Segment.
"""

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

SEGMENT_VERSION = 3
BAND_SEARCH = 0.12  # page-end block reach share of canvas page_th (matches page_units.BAND["band_search"])
TALL_PAGE_WINDOW = 0.03  # +-3% of page_th around excess (D46 exception, phase1/whole_chapter_tall_funnel.json)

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
    """Return signature text for `im`, or None when uniform or unsignable (D20 noise filter)."""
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
    """Return `'top'` or `'bottom'` for a page-end block on a tall non-stitched page (inv. D10), else None."""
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
    """Find whole-chapter interior seam splits within +-3% of `excess` on tall non-stitched `pages` pages (D46)."""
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
        # ponytail: full-page interior_seams matches the measured funnel; window if profiling warrants it later.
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

    cs = seams.find_seams(cv, on_page=page_hook, on_settled=signer.on_settled)
    signer.flush()

    leaves, leaf_by_pos = _build_leaves(cv, cs, ez_pages, signer.leaf_sigs)
    next_id = len(leaves)
    blocks: list[Unit] = []
    cache: dict[str, Image.Image] = {}
    extra_splits = _tall_page_splits(cv, cs, cache)

    for b0, b1 in segment_range(cv, cs, extra_splits=extra_splits):
        # Exact-fill dedup (spec "Units"): drop a block that fills a leaf's page identically.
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
    cv = canvas.build_canvas(paths, names, sizes, layout=layout, aspects=aspects)
    return segment_canvas(cv)


def resegment_range(
    result: SegmentResult,
    rows: tuple[int, int],
    *,
    next_id: int,
    taken: Sequence[tuple[int, int]] = (),
    cache: dict[str, Image.Image] | None = None,
) -> list[Unit]:
    """Incrementally re-segment canvas `rows` `[lo, hi)` after `taken` rows are removed (D9).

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
