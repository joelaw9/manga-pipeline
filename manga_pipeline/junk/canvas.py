"""Stacked chapter canvas, end zones, and native page coordinate mapping (SPEC "Junk decisions").

The canvas model: a chapter's non-cover pages stacked into 1 column at their most common width, with end zones
(`pages`: first 3 and last 3 content pages, counted as files before any merge (this misses 0 split credit pages across
821 slice-merged edits), halved when 6 or fewer with the extra page in the last zone; `strip`: pixel-bounded
`STRIP_END_ZONE_PX` normalized to 1,000 px width from each end, capped at chapter midpoint),
proportional mapping between canvas rows and native page coordinates (matching `strip.strip_layout` exactly, including
`th == 0` extreme slivers), and the single canonical `Split` / `split_of` check for stitched, re-sliced, or restitched
page chapters.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict

from PIL import Image

from manga_pipeline import images, strip

END_ZONE_PAGES = 3  # pages layout: first and last N content pages forming the end zones (halved when <= 6)
STRIP_END_ZONE_PX = 8000  # strip layout: end zone depth from each end, normalized to 1,000 px width
type Layout = Literal["strip", "pages"]
type Zone = Literal["first", "last", "body"]
type SplitKind = Literal["stitched", "resliced", "restitched"]


class Split(NamedTuple):
    """How a page chapter is split (split_of): kind ('stitched', 'resliced', or 'restitched') and optional pages."""

    kind: SplitKind
    pages: int | None = None


def split_of(
    image: Callable[[int], Image.Image], sizes: Sequence[strip.Size], aspects: Sequence[float] | None
) -> Split | None:
    """Return how a page chapter is split, or None when it is not (SPEC "Junk decisions", Units).

    image(k), sizes: its content pages (not cover-named), in order; aspects: the series' page aspect candidates.
    Check order: re-sliced (strip.reslice_pages by its sizes, then strip.cuts_on_boundaries by its pixels),
    restitched (strip.is_restitched: mid-art-sliced periodic manga pages), then stitched (strip.is_stitched).
    The 1 owner of the split decision: junk's scan, Segment's canvas, and the calibration spread call it.
    """
    n = strip.reslice_pages(sizes, aspects)
    if n is not None and strip.cuts_on_boundaries(image, sizes, n):
        return Split("resliced", n)
    if strip.is_restitched(image, sizes, aspects):
        return Split("restitched")
    if strip.is_stitched(sizes, aspects):
        return Split("stitched")
    return None


class CanvasPage(TypedDict):
    """1 content page placed on a Canvas: archive index, native size, canvas top/height, and local path."""

    page: int
    w: int
    h: int
    top: int
    th: int
    path: str


class PageSpan(TypedDict):
    """A canvas row range projected onto 1 content page's native pixel rows [y0, y1)."""

    page: int
    y0: int
    y1: int


class PageBox(NamedTuple):
    """A canvas box projected onto 1 content page (`pos` in `cv.pages`, archive `page`, native `box`)."""

    pos: int
    page: int
    box: images.Box


class EndZones(NamedTuple):
    """Canvas row boundaries and content-list page indices of the first and last end zones."""

    first_end: int
    last_start: int
    first_pages: tuple[int, ...]
    last_pages: tuple[int, ...]


@dataclass(frozen=True)
class Canvas:
    """A chapter's non-cover pages stacked at modal width, with end zones, layout, split state, and page shape."""

    width: int
    height: int
    pages: tuple[CanvasPage, ...]
    end_zones: EndZones
    split: Split | None
    layout: Layout
    page_shape: float | None


def _end_zones(pages: Sequence[CanvasPage], width: int, height: int, layout: Layout) -> EndZones:
    """Compute end zones: raw pages on `pages`, pixel-bounded `STRIP_END_ZONE_PX` (normalized) on `strip`."""
    n = len(pages)
    if n == 0 or height <= 0:
        return EndZones(0, 0, (), ())
    if layout == "strip":
        ez_px = max(1, round(STRIP_END_ZONE_PX * width / 1000))
        if 2 * ez_px >= height:
            mid = (height + 1) // 2
            first_end, last_start = mid, mid
        else:
            first_end, last_start = ez_px, height - ez_px
        first_pages = tuple(i for i, p in enumerate(pages) if p["th"] > 0 and p["top"] < first_end)
        last_pages = tuple(i for i, p in enumerate(pages) if p["th"] > 0 and p["top"] + p["th"] > last_start)
        return EndZones(first_end, last_start, first_pages, last_pages)
    if n == 1:
        mid = (height + 1) // 2
        return EndZones(mid, mid, (0,), (0,))
    if n <= 2 * END_ZONE_PAGES:
        half = n // 2
        return EndZones(
            pages[half - 1]["top"] + pages[half - 1]["th"],
            pages[half]["top"],
            tuple(range(half)),
            tuple(range(half, n)),
        )
    return EndZones(
        pages[END_ZONE_PAGES - 1]["top"] + pages[END_ZONE_PAGES - 1]["th"],
        pages[n - END_ZONE_PAGES]["top"],
        tuple(range(END_ZONE_PAGES)),
        tuple(range(n - END_ZONE_PAGES, n)),
    )


def check_rows(cv: Canvas, start: int, end: int) -> None:
    """Raise ValueError unless `[start, end)` is a non-empty row range inside `cv`."""
    if not (0 <= start < end <= cv.height):
        msg = f"canvas row range [{start}, {end}) out of bounds for height {cv.height}"
        raise ValueError(msg)


class _Unset(Enum):
    UNSET = 0


_UNSET = _Unset.UNSET


class CanvasSpec(NamedTuple):
    """Layout, page-aspect candidates, and optional precomputed `split` for building a `Canvas`."""

    layout: Layout
    aspects: Sequence[float] | None = None
    split: Split | _Unset | None = _UNSET


def _validate_canvas_inputs(
    paths: Sequence[str | Path],
    names: Sequence[str],
    sizes: Sequence[strip.Size],
    layout: Layout,
) -> None:
    if not (len(paths) == len(names) == len(sizes)):
        msg = f"paths ({len(paths)}), names ({len(names)}), and sizes ({len(sizes)}) must have equal length"
        raise ValueError(msg)
    if layout not in ("strip", "pages"):
        msg = f"layout must be 'strip' or 'pages', got {layout!r}"
        raise ValueError(msg)
    for idx, (w, h) in enumerate(sizes):
        if w <= 0 or h <= 0:
            msg = f"page {idx} has non-positive size {(w, h)}"
            raise ValueError(msg)


def _caching_loader(cpaths: Sequence[str], page_cache: dict[str, Image.Image] | None) -> Callable[[int], Image.Image]:
    def _load(k: int) -> Image.Image:
        path = cpaths[k]
        if page_cache is not None:
            cached = page_cache.get(path)
            if cached is not None:
                return cached
        im = strip.open_page(path)
        if page_cache is not None and len(page_cache) < strip.SAMPLE_PAGES:
            page_cache[path] = im
        return im

    return _load


def build_canvas_spec(
    paths: Sequence[str | Path],
    names: Sequence[str],
    sizes: Sequence[strip.Size],
    spec: CanvasSpec,
    *,
    page_cache: dict[str, Image.Image] | None = None,
) -> Canvas:
    """Build a stacked Canvas over a chapter's non-cover pages from a `CanvasSpec`.

    When `spec.split` is provided (including `None`) on `pages` layout, skips `split_of` pixel decodes. When
    `page_cache` is supplied, reuses cached RGB images across `cuts_on_boundaries` / `is_restitched` and caches up to
    `strip.SAMPLE_PAGES` decoded pages for `seams.find_seams` to consume.
    """
    _validate_canvas_inputs(paths, names, sizes, spec.layout)
    content = strip.content_indexes(names)
    cpaths = [str(paths[i]) for i in content]
    csizes = [sizes[i] for i in content]
    width, laid, height = strip.strip_layout(csizes)
    pages: list[CanvasPage] = [
        {"page": page_idx, "w": lp["w"], "h": lp["h"], "top": lp["top"], "th": lp["th"], "path": path}
        for page_idx, path, lp in zip(content, cpaths, laid, strict=True)
    ]
    if spec.layout == "pages":
        if isinstance(spec.split, _Unset):
            split = split_of(_caching_loader(cpaths, page_cache), csizes, spec.aspects) if csizes else None
        else:
            split = spec.split
        page_shape: float | None = strip.series_shape(spec.aspects)
    else:
        split = None
        page_shape = None
    return Canvas(
        width=width,
        height=height,
        pages=tuple(pages),
        end_zones=_end_zones(pages, width, height, spec.layout),
        split=split,
        layout=spec.layout,
        page_shape=page_shape,
    )


def build_canvas(
    paths: Sequence[str | Path],
    names: Sequence[str],
    sizes: Sequence[strip.Size],
    *,
    layout: Layout,
    aspects: Sequence[float] | None = None,
) -> Canvas:
    """Build a stacked Canvas over a chapter's non-cover pages.

    Validates matching sequence lengths, known layout, and strictly positive page sizes. For `pages` layout, checks
    whether the chapter is stitched, re-sliced, or restitched (lazy decode via `strip.open_page`) and records
    `series_shape`.
    """
    return build_canvas_spec(paths, names, sizes, CanvasSpec(layout=layout, aspects=aspects))


def to_page_spans(cv: Canvas, start: int, end: int) -> list[PageSpan]:
    """Project canvas row range [start, end) onto each overlapping content page's native pixel rows."""
    check_rows(cv, start, end)
    spans: list[PageSpan] = []
    for p in cv.pages:
        if p["th"] <= 0:
            continue
        lo = max(start, p["top"])
        hi = min(end, p["top"] + p["th"])
        if lo >= hi:
            continue
        y0 = round((lo - p["top"]) * p["h"] / p["th"])
        y1 = round((hi - p["top"]) * p["h"] / p["th"])
        y0 = max(0, min(y0, p["h"] - 1))
        y1 = max(y0 + 1, min(p["h"], y1))
        spans.append({"page": p["page"], "y0": y0, "y1": y1})
    return spans


def box_to_pages(cv: Canvas, box: images.Box, *, min_share: float = 0.2) -> list[PageBox]:
    """Project a canvas box `(x0, y0, x1, y1)` onto native page boxes, dropping slivers under `min_share`."""
    x0, y0, x1, y1 = box
    box_h = y1 - y0
    if box_h <= 0 or x1 <= x0 or cv.width <= 0:
        return []
    out: list[PageBox] = []
    for pos, p in enumerate(cv.pages):
        if p["th"] <= 0:
            continue
        a, b = max(y0, p["top"]), min(y1, p["top"] + p["th"])
        if b <= a or (min_share > 0.0 and (b - a) < min_share * box_h):
            continue
        sx, sy = p["w"] / cv.width, p["h"] / p["th"]
        native: images.Box = (
            max(0, math.floor(x0 * sx)),
            max(0, math.floor((a - p["top"]) * sy)),
            min(p["w"], math.ceil(x1 * sx)),
            min(p["h"], math.ceil((b - p["top"]) * sy)),
        )
        out.append(PageBox(pos, p["page"], native))
    return out


def merge_spans(spans: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Return sorted, merged non-empty half-open intervals `[start, end)` (overlapping or adjacent joined)."""
    merged: list[tuple[int, int]] = []
    for a, b in sorted((s, e) for s, e in spans if s < e):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return tuple(merged)


def from_page_span(cv: Canvas, page: int, y0: int, y1: int) -> tuple[int, int]:
    """Project native pixel rows [y0, y1) of content archive index `page` onto canvas rows."""
    target = next((p for p in cv.pages if p["page"] == page), None)
    if target is None:
        msg = f"page {page} is not a content page of this canvas"
        raise ValueError(msg)
    if not (0 <= y0 < y1 <= target["h"]):
        msg = f"page {page} row range [{y0}, {y1}) out of bounds for height {target['h']}"
        raise ValueError(msg)
    if target["th"] <= 0:
        msg = f"page {page} has zero canvas height at width {cv.width}"
        raise ValueError(msg)
    top, th, h = target["top"], target["th"], target["h"]
    c0 = top + round(y0 * th / h)
    c1 = top + round(y1 * th / h)
    c0 = max(top, min(c0, top + th - 1))
    c1 = max(c0 + 1, min(top + th, c1))
    return c0, c1


def zone_of(cv: Canvas, start: int, end: int) -> Zone:
    """Return the end zone a canvas row range [start, end) belongs to (any overlap; midpoint tie to 'first')."""
    check_rows(cv, start, end)
    in_first = start < cv.end_zones.first_end
    in_last = end > cv.end_zones.last_start
    if in_first and in_last:
        return "first" if (start + end) <= cv.end_zones.first_end + cv.end_zones.last_start else "last"
    if in_first:
        return "first"
    if in_last:
        return "last"
    return "body"


def render_rows(cv: Canvas, start: int, end: int, cache: dict[str, Image.Image] | None = None) -> Image.Image:
    """Render canvas rows [start, end) at canvas width (delegates to `strip.render_rows`)."""
    check_rows(cv, start, end)
    sources: list[strip.RowSource] = [{"path": p["path"], "top": p["top"], "th": p["th"]} for p in cv.pages]
    return strip.render_rows(sources, cv.width, start, end, cache)
