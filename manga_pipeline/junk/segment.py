"""Segment phase: pixels to blocks and leaves (SPEC "Junk decisions", Units; Phase 1.2).

Segments a chapter's stacked canvas into non-noise `block` and `leaf` units using voids and agreed junctions as
boundaries (no minimum block height, D3). `segment_chapter` runs in 1 streaming pass over `seams.find_seams`, signing
end-zone leaves from native pages and blocks from scaled page crops without re-decoding pages (blocks whose images
cross a junction are flushed once the following void or agreed junction ends them).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import canvas, seams

SEGMENT_VERSION = 1
BAND_SEARCH = 0.12  # page-end block reach share of canvas page_th (matches page_units.BAND["band_search"])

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
    """Output of `segment_chapter`: version, canvas, whole-canvas seams, and signed units."""

    version: int
    cv: canvas.Canvas
    canvas_seams: seams.CanvasSeams
    units: tuple[Unit, ...]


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
    lo: int = 0,
    hi: int | None = None,
    *,
    taken: Sequence[tuple[int, int]] = (),
) -> list[tuple[int, int]]:
    """Partition canvas rows `[lo, hi)` minus `taken` at voids and agreed junctions, trimmed of blank rows."""
    end = cv.height if hi is None else hi
    if not (0 <= lo <= end <= cv.height):
        msg = f"canvas range [{lo}, {end}) out of bounds for height {cv.height}"
        raise ValueError(msg)
    if lo == end:
        return []
    kept = _subtract_ranges(lo, end, taken)
    split = _split_at_boundaries(kept, cs.voids, cs.agreed_junctions)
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


def _unit_interior_seams(cs: seams.CanvasSeams, start: int, end: int) -> list[seams.Seam]:
    """Cheap pre-computed interior seams (gutters and lone junctions) strictly inside `[start, end)`."""
    found: list[seams.Seam] = []
    for gs, ge in cs.gutters:
        if start < gs and ge < end:
            found.append({"row": (gs + ge) // 2, "start": gs, "end": ge, "kinds": ("gutter",), "score": float(ge - gs)})
    for j in cs.junctions:
        if not j["agreed"] and start < j["row"] < end:
            r = j["row"]
            found.append({"row": r, "start": r, "end": r, "kinds": ("lone_junction",), "score": 0.0})
    return sorted(found, key=seams.strength, reverse=True)


def _page_end_tag(
    cv: canvas.Canvas,
    page_pos: int,
    block_rows: tuple[int, int],
    *,
    is_first: bool,
    is_last: bool,
) -> PageEnd | None:
    """Return `'top'` or `'bottom'` for a page-end block on a tall end-zone page (inv. D10), else None."""
    if cv.layout != "pages" or cv.split is not None or cv.page_shape is None:
        return None
    p = cv.pages[page_pos]
    page_th = cv.width * cv.page_shape
    if p["th"] <= page_th * (1 + strip.SLICE_REPAIR["band_tolerance"]):
        return None
    b0, b1 = block_rows
    p_end = p["top"] + p["th"]
    if (b0, b1) == (p["top"], p_end) or not (p["top"] <= b0 < b1 <= p_end):
        return None
    reach = (p["th"] - page_th) + round(page_th * BAND_SEARCH)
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


class _BlockSigner:
    """Signs blocks incrementally during `seams.find_seams` with 1 decode per page.

    Buffers only the currently open trailing segment of scaled pages starting at the most recent void or width-change
    junction; once a void or width change ends that segment, every block inside it is cropped, signed, and freed.
    Blocks cut by a blank/break agreed junction fall back to `render_rows` in `segment_chapter`.
    """

    def __init__(self, cv: canvas.Canvas, void_min: int, ez_set: set[int]) -> None:
        self._cv = cv
        self._void_min = void_min
        self._ez_set = ez_set
        self.leaf_sigs: dict[int, str] = {}
        self.block_sigs: dict[tuple[int, int], str | None] = {}
        self._parts: list[tuple[int, Image.Image]] = []
        self._blank_run = 0
        self._seg_start: int | None = None
        self._seg_blanks: list[NDArray[np.bool_]] = []
        self._prev_w: int | None = None

    def _flush_segment(self) -> None:
        if self._seg_start is None or not self._parts:
            self._reset()
            return
        blank = np.concatenate(self._seg_blanks)
        voids = self._find_voids(blank)
        pos = 0
        n = blank.shape[0]
        intervals: list[tuple[int, int]] = []
        for vs, ve in voids:
            if pos < vs:
                intervals.append((pos, vs))
            pos = ve
        if pos < n:
            intervals.append((pos, n))
        for a, b in intervals:
            trimmed = _trim_blank(blank, a, b)
            if trimmed is None:
                continue
            lo = self._seg_start + trimmed[0]
            hi = self._seg_start + trimmed[1]
            crop = _assemble_crop(self._parts, self._cv.width, lo, hi)
            self.block_sigs[lo, hi] = _sign_crop(crop)
        self._reset()

    def flush(self) -> None:
        """Sign and clear any trailing open segment at end of chapter."""
        self._flush_segment()

    def _find_voids(self, blank: NDArray[np.bool_]) -> list[tuple[int, int]]:
        b_pad = np.concatenate(([False], blank, [False]))
        diff = np.diff(b_pad.astype(np.int8))
        return [
            (int(s), int(e))
            for s, e in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1), strict=True)
            if int(e) - int(s) >= self._void_min
        ]

    def _flush_and_keep_tail(
        self,
        p_top: int,
        scaled: Image.Image,
        blank_slice: NDArray[np.bool_],
        cut: tuple[int, int],
    ) -> None:
        cut_start, cut_end = cut
        if cut_start == 0:
            self._flush_segment()
        else:
            self._push_chunk(p_top, scaled, blank_slice[:cut_start])
            self._flush_segment()
        tail_blank = blank_slice[cut_end:]
        tail_im = scaled.crop((0, cut_end, self._cv.width, scaled.height))
        self._push_chunk(p_top + cut_end, tail_im, tail_blank)
        last_ink = int(np.flatnonzero(~tail_blank)[-1])
        self._blank_run = tail_blank.shape[0] - last_ink - 1

    def _reset(self) -> None:
        self._parts.clear()
        self._seg_blanks.clear()
        self._seg_start = None
        self._blank_run = 0

    def _push_chunk(self, start: int, scaled: Image.Image, blank_slice: NDArray[np.bool_]) -> None:
        if self._seg_start is None:
            self._seg_start = start
        self._parts.append((start, scaled))
        self._seg_blanks.append(blank_slice)

    def on_page(self, k: int, native_im: Image.Image, scaled: Image.Image, blank_slice: NDArray[np.bool_]) -> None:
        p = self._cv.pages[k]
        if self._cv.split is None and k in self._ez_set:
            sig = _sign_crop(native_im)
            if sig is not None:
                self.leaf_sigs[k] = sig
        if self._prev_w is not None and p["w"] != self._prev_w:
            self._flush_segment()
        self._prev_w = p["w"]
        non_blank = np.flatnonzero(~blank_slice)
        if non_blank.size == 0:
            self._push_chunk(p["top"], scaled, blank_slice)
            self._blank_run += blank_slice.shape[0]
            if self._blank_run >= self._void_min:
                self._flush_segment()
            return
        lead = int(non_blank[0])
        trail = blank_slice.shape[0] - int(non_blank[-1]) - 1
        if trail >= self._void_min:
            self._push_chunk(p["top"], scaled, blank_slice)
            self._flush_segment()
            return
        internal_voids = self._find_voids(blank_slice)
        if internal_voids:
            self._flush_and_keep_tail(p["top"], scaled, blank_slice, internal_voids[-1])
            return
        if self._blank_run + lead >= self._void_min:
            self._flush_and_keep_tail(p["top"], scaled, blank_slice, (0, lead))
            return
        self._push_chunk(p["top"], scaled, blank_slice)
        self._blank_run = trail


def _assign_page_ends(
    cv: canvas.Canvas,
    blocks: Sequence[Unit],
    ez_set: set[int],
) -> None:
    by_page: dict[int, list[Unit]] = {}
    for u in blocks:
        pos = _containing_page_pos(cv, u["rows"])
        if pos is not None and pos in ez_set:
            by_page.setdefault(pos, []).append(u)
    for pos, page_blocks in by_page.items():
        page_blocks.sort(key=lambda u: u["rows"])
        for i, u in enumerate(page_blocks):
            tag = _page_end_tag(cv, pos, u["rows"], is_first=(i == 0), is_last=(i == len(page_blocks) - 1))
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
        "seams": _unit_interior_seams(cs, b0, b1),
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
    if cv.split is not None:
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
            "seams": _unit_interior_seams(cs, p["top"], p_end),
        }
        leaves.append(leaf)
        leaf_by_pos[pos] = leaf
    return leaves, leaf_by_pos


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
    ez_pages = tuple(dict.fromkeys((*cv.end_zones.first_pages, *cv.end_zones.last_pages)))
    ez_set = set(ez_pages)
    void_min = max(1, round(seams.VOID_PX_AT_1000 * cv.width / 1000)) if cv.width > 0 else 1
    signer = _BlockSigner(cv, void_min, ez_set)
    cs = seams.find_seams(cv, on_page=signer.on_page)
    signer.flush()

    leaves, leaf_by_pos = _build_leaves(cv, cs, ez_pages, signer.leaf_sigs)
    next_id = len(leaves)
    blocks: list[Unit] = []
    cache: dict[str, Image.Image] = {}

    for b0, b1 in segment_range(cv, cs):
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

    _assign_page_ends(cv, blocks, ez_set)
    return SegmentResult(version=SEGMENT_VERSION, cv=cv, canvas_seams=cs, units=(*leaves, *blocks))


def resegment_range(
    result: SegmentResult,
    rows: tuple[int, int],
    *,
    next_id: int,
    taken: Sequence[tuple[int, int]] = (),
    cache: dict[str, Image.Image] | None = None,
) -> list[Unit]:
    """Incrementally re-segment canvas `rows` `[lo, hi)` after `taken` rows are removed (D9)."""
    lo, hi = rows
    cv, cs = result.cv, result.canvas_seams
    ez_set = {*cv.end_zones.first_pages, *cv.end_zones.last_pages}
    leaf_by_page = {
        u["page_index"]: u["id"] for u in result.units if u["kind"] == "leaf" and u["page_index"] is not None
    }
    work_cache = {} if cache is None else cache
    blocks: list[Unit] = []
    cur_id = next_id
    for b0, b1 in segment_range(cv, cs, lo, hi, taken=taken):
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
    _assign_page_ends(cv, blocks, ez_set)
    return blocks
