"""Canvas seams: voids, gutters, agreed/lone junctions, scored breaks, and horizontal borders (SPEC "Junk decisions").

Seam detection in 1 streaming pass over the stacked canvas:
- Blank rows use the exact 2-step resize (`(width, th)` -> `(analysis_width, th)`) so the profile holds 1 row per
  canvas row.
- Junctions are recorded from page tops and marked agreed when width changes, a blank row lies within +-2 rows, or a
  local peak break lies within +-3 rows (computed on a rolling ~31-row grayscale buffer with zero re-decoding).
- Interior seams (gutters, breaks, borders, lone junctions) are computed on demand for a unit with a 6 px break margin
  so 1-3 line promos near unit edges are found (a 40 px margin would miss them).
"""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import strip
from manga_pipeline.junk import canvas, edges

VOID_PX_AT_1000 = 50  # blank run height (at 1000 px width) that ends a block
JUNCTION_BLANK_REACH = 2  # blank row within [row - 2, row + 2) agrees a junction
JUNCTION_BREAK_REACH = 3  # break row within [row - 3, row + 3] agrees a junction
MAX_SEAM = strip.SLICE_REPAIR["max_seam_score"]
JUNCTION_PAD = JUNCTION_BREAK_REACH + 2 * strip.SEAM_ROWS  # 15 rows each side: exact peak competition around sm +- 3
JUNCTION_TAIL_AFTER = JUNCTION_PAD + 1  # rows needed after sm so [sm - 15, sm + 16) is complete

type SeamKind = Literal["gutter", "break", "border", "lone_junction"]
type PageHook = Callable[
    [int, Image.Image, Image.Image, NDArray[np.bool_]], None
]  # (content_idx, native_im, scaled_rgb, blank_slice)
type SettledHook = Callable[[tuple[int, ...], int], None]  # (newly_agreed_rows, safe_up_to)


def void_min(width: int) -> int:
    """Minimum blank run height (rows) that qualifies as a void at canvas `width`."""
    return max(1, round(VOID_PX_AT_1000 * width / 1000)) if width > 0 else 1


class Seam(TypedDict):
    """An interior seam inside a unit, in canvas row coordinates."""

    row: int
    start: int
    end: int
    kinds: tuple[SeamKind, ...]
    score: float


class Junction(TypedDict):
    """Where 2 consecutive content pages meet on the canvas.

    `has_blank` is always measured; `has_break` is skipped (left False) when `width_change` or `has_blank` already
    agrees the junction.
    """

    row: int
    page_before: int
    page_after: int
    width_change: bool
    has_blank: bool
    has_break: bool
    agreed: bool


@dataclass(frozen=True)
class CanvasSeams:
    """Whole-canvas seam summary produced by `find_seams`."""

    blank: NDArray[np.bool_]
    void_min: int
    voids: tuple[tuple[int, int], ...]
    gutters: tuple[tuple[int, int], ...]
    junctions: tuple[Junction, ...]
    agreed_junctions: tuple[int, ...]


@dataclass(frozen=True)
class BreakBounds:
    """Global row bounds for `break_scores` (`lo`/`hi` searched, `global_lo`/`global_hi` zero-pad limits)."""

    lo: int
    hi: int
    offset: int = 0
    global_lo: int | None = None
    global_hi: int | None = None


def break_scores(
    gray: NDArray[np.float32],
    bounds: BreakBounds,
    max_seam: float = MAX_SEAM,
) -> list[tuple[int, float]]:
    """Return `(row, score)` for local-peak breaks in global row range `[bounds.lo, bounds.hi)`.

    A break scores at least `max_seam` and is the peak of its `+-SEAM_ROWS` rows. `bounds.offset` is the global row
    index of `gray[0]`; `global_lo` / `global_hi` (defaulting to `lo` / `hi`) define the zero-padding boundary so local
    slices around junctions score exactly as the full canvas does.
    """
    seam_r = strip.SEAM_ROWS
    glo = bounds.lo if bounds.global_lo is None else bounds.global_lo
    ghi = bounds.hi if bounds.global_hi is None else bounds.global_hi
    if gray.shape[0] < 2 * seam_r or bounds.lo >= bounds.hi or glo >= ghi:
        return []
    slice_end = bounds.offset + gray.shape[0]
    comp_lo = max(glo, bounds.offset + seam_r, bounds.lo - seam_r)
    comp_hi = min(ghi, slice_end - seam_r + 1, bounds.hi + seam_r)
    if comp_hi <= comp_lo:
        return []

    d = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    k = np.arange(comp_lo, comp_hi)
    lk = k - bounds.offset
    win = sliding_window_view(d, seam_r - 1)
    inside = (win[lk - seam_r].sum(axis=1) + win[lk].sum(axis=1)) / (2 * (seam_r - 1))
    scores = d[lk - 1] / np.maximum(inside, 1.0)
    padded = np.pad(scores, seam_r)
    peak = sliding_window_view(padded, 2 * seam_r + 1).max(axis=1)
    hit = (k >= bounds.lo) & (k < bounds.hi) & (scores >= max_seam) & (scores >= peak)
    return [(int(row), float(sc)) for row, sc in zip(k[hit], scores[hit], strict=True)]


def split_blank_runs(
    blank: NDArray[np.bool_], min_void: int
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Split maximal blank runs in `blank` into `(voids, gutters)` at threshold `min_void`."""
    padded = np.concatenate(([False], blank, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    voids: list[tuple[int, int]] = []
    gutters: list[tuple[int, int]] = []
    for s_val, e_val in zip(starts, ends, strict=True):
        s, e = int(s_val), int(e_val)
        if e - s >= min_void:
            voids.append((s, e))
        else:
            gutters.append((s, e))
    return tuple(voids), tuple(gutters)


@dataclass
class _PendingJunction:
    row: int
    page_before: int
    page_after: int
    width_change: bool
    has_blank: bool = False
    has_break: bool = False
    settled: bool = False


class _RollingGray:
    """Bounded rolling grayscale chunks covering enough rows around unsettled junctions."""

    def __init__(self) -> None:
        self._chunks: deque[tuple[int, NDArray[np.float32]]] = deque()

    def push(self, start: int, arr: NDArray[np.float32]) -> None:
        if arr.shape[0] > 0:
            self._chunks.append((start, arr))

    def slice_rows(self, lo: int, hi: int) -> tuple[int, NDArray[np.float32]]:
        parts: list[NDArray[np.float32]] = []
        actual_lo: int | None = None
        for c_start, arr in self._chunks:
            c_end = c_start + arr.shape[0]
            a = max(lo, c_start)
            b = min(hi, c_end)
            if a < b:
                if actual_lo is None:
                    actual_lo = a
                parts.append(arr[a - c_start : b - c_start])
        if not parts or actual_lo is None:
            return lo, np.zeros((0, 0), dtype=np.float32)
        return actual_lo, np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    def trim_before(self, keep_from: int) -> None:
        while self._chunks:
            c_start, arr = self._chunks[0]
            c_end = c_start + arr.shape[0]
            if c_end <= keep_from:
                self._chunks.popleft()
                continue
            if c_start < keep_from:
                self._chunks[0] = (keep_from, arr[keep_from - c_start :])
            break


@dataclass
class _StreamState:
    pending: list[_PendingJunction]
    rolling: _RollingGray
    blank_parts: list[NDArray[np.bool_]]
    total_height: int
    on_settled: SettledHook | None = None


def _settle_junctions(state: _StreamState, covered_end: int, *, force: bool) -> int:
    global_lo = strip.MIN_EDGE_BLOCK_PX
    global_hi = state.total_height - strip.MIN_EDGE_BLOCK_PX + 1
    first_unsettled: int | None = None
    newly_agreed: list[int] = []
    for pj in state.pending:
        if pj.settled:
            continue
        need_end = min(state.total_height, pj.row + JUNCTION_TAIL_AFTER)
        if not force and covered_end < need_end:
            if first_unsettled is None:
                first_unsettled = pj.row
            continue
        win_lo = max(0, pj.row - JUNCTION_BLANK_REACH)
        win_hi = min(state.total_height, pj.row + JUNCTION_BLANK_REACH)
        # Always measure has_blank so Junction accurately reports blank rows even on width changes.
        pj.has_blank = _any_blank(state.blank_parts, win_lo, win_hi)
        if not pj.width_change and not pj.has_blank:
            slo = max(0, pj.row - JUNCTION_PAD)
            shi = min(state.total_height, pj.row + JUNCTION_TAIL_AFTER)
            off, gray = state.rolling.slice_rows(slo, shi)
            bounds = BreakBounds(
                lo=max(0, pj.row - JUNCTION_BREAK_REACH),
                hi=min(state.total_height, pj.row + JUNCTION_BREAK_REACH + 1),
                offset=off,
                global_lo=global_lo,
                global_hi=global_hi,
            )
            pj.has_break = bool(break_scores(gray, bounds, MAX_SEAM))
        pj.settled = True
        if pj.width_change or pj.has_blank or pj.has_break:
            newly_agreed.append(pj.row)
    safe_up_to = covered_end if first_unsettled is None else first_unsettled
    if state.on_settled is not None:
        state.on_settled(tuple(newly_agreed), safe_up_to)
    return max(0, safe_up_to - JUNCTION_PAD)


def _any_blank(parts: Sequence[NDArray[np.bool_]], lo: int, hi: int) -> bool:
    pos = 0
    for part in parts:
        p_end = pos + part.shape[0]
        if p_end <= lo:
            pos = p_end
            continue
        if pos >= hi:
            break
        if bool(part[max(0, lo - pos) : min(part.shape[0], hi - pos)].any()):
            return True
        pos = p_end
    return False


def find_seams(
    cv: canvas.Canvas,
    *,
    on_page: PageHook | None = None,
    on_settled: SettledHook | None = None,
    page_cache: dict[str, Image.Image] | None = None,
) -> CanvasSeams:
    """Compute whole-canvas blank profile, voids, gutters, and agreed/lone junctions in 1 streaming pass."""
    if not cv.pages:
        return CanvasSeams(np.zeros(0, dtype=bool), 1, (), (), (), ())
    min_void = void_min(cv.width)

    analysis_w = strip.RESTITCH["analysis_width"]
    stream = _StreamState(
        pending=[], rolling=_RollingGray(), blank_parts=[], total_height=cv.height, on_settled=on_settled
    )
    prev_page: canvas.CanvasPage | None = None

    for k, p in enumerate(cv.pages):
        if p["th"] <= 0:
            continue
        native_im = (page_cache.pop(p["path"], None) if page_cache is not None else None) or strip.open_page(p["path"])
        scaled = (
            native_im
            if native_im.width == cv.width and native_im.height == p["th"]
            else native_im.resize((cv.width, p["th"]), Image.Resampling.LANCZOS)
        )
        g_scaled = scaled.convert("L")
        g_small = g_scaled.resize((analysis_w, p["th"]))
        blank_slice = strip.blank_rows(np.asarray(g_small, np.float32))
        if on_page is not None:
            on_page(k, native_im, scaled, blank_slice)
        stream.blank_parts.append(blank_slice)
        stream.rolling.push(p["top"], np.asarray(g_scaled, np.float32))
        if prev_page is not None:
            stream.pending.append(
                _PendingJunction(
                    row=p["top"],
                    page_before=prev_page["page"],
                    page_after=p["page"],
                    width_change=p["w"] != prev_page["w"],
                )
            )
        keep_from = _settle_junctions(stream, p["top"] + p["th"], force=False)
        stream.rolling.trim_before(keep_from)
        prev_page = p

    if not stream.blank_parts:
        return CanvasSeams(np.zeros(0, dtype=bool), min_void, (), (), (), ())
    _settle_junctions(stream, cv.height, force=True)
    blank = np.concatenate(stream.blank_parts)
    voids, gutters = split_blank_runs(blank, min_void)
    junctions: tuple[Junction, ...] = tuple(
        {
            "row": pj.row,
            "page_before": pj.page_before,
            "page_after": pj.page_after,
            "width_change": pj.width_change,
            "has_blank": pj.has_blank,
            "has_break": pj.has_break,
            "agreed": pj.width_change or pj.has_blank or pj.has_break,
        }
        for pj in stream.pending
    )
    agreed = tuple(j["row"] for j in junctions if j["agreed"])
    return CanvasSeams(blank, min_void, voids, gutters, junctions, agreed)


_KIND_ORDER: dict[SeamKind, int] = {"gutter": 0, "break": 1, "border": 2, "lone_junction": 3}


def strength(seam: Seam) -> tuple[int, int, float]:
    """Total ordering for interior seams, strongest first when sorted with `reverse=True`."""
    kinds = seam["kinds"]
    if "gutter" in kinds:
        return (4, seam["end"] - seam["start"], 0.0)
    if "break" in kinds and "border" in kinds:
        return (3, 0, seam["score"])
    if "break" in kinds:
        return (2, 0, seam["score"])
    if "border" in kinds:
        return (1, 0, seam["score"])
    return (0, 0, 0.0)


def _merge_seam(by_row: dict[int, Seam], item: Seam) -> None:
    row = item["row"]
    cur = by_row.get(row)
    if cur is None:
        by_row[row] = item
        return
    kind = item["kinds"][0]
    seen_kinds = {*cur["kinds"], kind}
    merged_kinds: tuple[SeamKind, ...] = tuple(k for k in _KIND_ORDER if k in seen_kinds)
    # Keep the break score whenever break and border coincide (different scales: >=3.5 vs 0.30..1.00).
    if kind == "break":
        new_score = item["score"]
    elif "break" in cur["kinds"]:
        new_score = cur["score"]
    else:
        new_score = max(cur["score"], item["score"])
    by_row[row] = {
        "row": row,
        "start": min(cur["start"], item["start"]),
        "end": max(cur["end"], item["end"]),
        "kinds": merged_kinds,
        "score": new_score,
    }


def _add_canvas_seams(by_row: dict[int, Seam], canvas_seams: CanvasSeams, start: int, end: int) -> None:
    for gs, ge in canvas_seams.gutters:
        if start < gs and ge < end:
            row = (gs + ge) // 2
            _merge_seam(by_row, {"row": row, "start": gs, "end": ge, "kinds": ("gutter",), "score": float(ge - gs)})
    for j in canvas_seams.junctions:
        if not j["agreed"] and start < j["row"] < end:
            r = j["row"]
            _merge_seam(by_row, {"row": r, "start": r, "end": r, "kinds": ("lone_junction",), "score": 0.0})


def canvas_seams_in(canvas_seams: CanvasSeams, start: int, end: int) -> list[Seam]:
    """Pre-computed interior seams (gutters and lone junctions) strictly inside `[start, end)`, strongest first."""
    by_row: dict[int, Seam] = {}
    _add_canvas_seams(by_row, canvas_seams, start, end)
    return sorted(by_row.values(), key=strength, reverse=True)


def _add_pixel_seams(
    by_row: dict[int, Seam],
    cv: canvas.Canvas,
    window: tuple[int, int],
    cache: dict[str, Image.Image] | None,
) -> None:
    start, end = window
    seam_r = strip.SEAM_ROWS
    first = start + 1  # exclude unit's own top edge so it cannot suppress interior borders via edges.SEP
    want_breaks = end - start >= 2 * seam_r
    want_borders = first < end
    if not want_breaks and not want_borders:
        return
    # Render 1 RGB slice covering [start, end) plus edges.CONTEXT; reuse its grayscale for break_scores.
    lo_r = max(0, first - edges.CONTEXT) if want_borders else start
    hi_r = min(cv.height, end + edges.CONTEXT) if want_borders else end
    rgb_im = canvas.render_rows(cv, lo_r, hi_r, cache)
    if want_breaks:
        gray_arr = np.asarray(rgb_im.convert("L"), np.float32)
        bounds = BreakBounds(lo=start + seam_r, hi=end - seam_r + 1, offset=lo_r)
        for row, sc in break_scores(gray_arr, bounds, MAX_SEAM):
            _merge_seam(by_row, {"row": row, "start": row, "end": row, "kinds": ("break",), "score": sc})
    if want_borders and hi_r - lo_r > 2 * edges.CONTEXT:
        for rel_row, sc in edges.edge_rows(rgb_im, first - lo_r, end - lo_r):
            abs_row = lo_r + rel_row
            if start < abs_row < end:
                _merge_seam(
                    by_row, {"row": abs_row, "start": abs_row, "end": abs_row, "kinds": ("border",), "score": sc}
                )


def interior_seams(
    cv: canvas.Canvas,
    start: int,
    end: int,
    *,
    canvas_seams: CanvasSeams | None = None,
    cache: dict[str, Image.Image] | None = None,
) -> list[Seam]:
    """Find and rank all interior seams strictly inside canvas rows `[start, end)`, strongest first."""
    canvas.check_rows(cv, start, end)
    by_row: dict[int, Seam] = {}
    if canvas_seams is not None:
        _add_canvas_seams(by_row, canvas_seams, start, end)
    _add_pixel_seams(by_row, cv, (start, end), cache)
    return sorted(by_row.values(), key=strength, reverse=True)
