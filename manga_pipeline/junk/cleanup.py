"""Cleanup phase: trim gaps, drop blank ends, remove inter-taken flats/slivers, merge/divide (SPEC "Junk decisions").

Runs once after the multi-round loop converges, in strict order:
1. Blank-row gutter trim (`cleanup/gap_trim`; bounded per page on non-divided `pages`).
2. Blank end pages (`cleanup/blank_end`).
3. Inter-taken flats and slivers (`cleanup/inter_taken`; never overlaps the caller's `protected_ranges`).
4. Canvas-to-page projection, `edit.normalize_ops(..., layout=cv.layout)`, and blank-surviving-page promotion.
5. `pages`-only `merge` (`cleanup/halved` taking precedence over `cleanup/slice`).
6. `pages`-only `divide` (`cleanup/stitched`, `cleanup/resliced`, or `cleanup/restitched`; `rework=True` runs only
   `restitched`).
7. `kept_problem` refusal on the final post-promotion edit.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import edit, strip
from manga_pipeline.junk import badges, canvas, seams

BLANK_STD = 3
BLANK_INK = 40
WEDGE_PX = 130  # at 1000 px width
MIN_PAGE = strip.RESTITCH["min_page"]
_MIN_TAKEN_FOR_GAP = 2


class CleanupOptions(NamedTuple):
    """Optional protected ranges, image caches, and rework flag for `cleanup.clean`."""

    protected_ranges: Sequence[tuple[int, int]] = ()
    render_cache: dict[str, Image.Image] | None = None
    native_cache: dict[str, Image.Image] | None = None
    rework: bool = False


class CleanupResult(NamedTuple):
    """Final normalized edit and optional refusal reason from `cleanup.clean`."""

    edit: edit.Edit
    kept_problem: str | None


def gutter_px(width: int) -> int:
    """1 gutter in px at canvas `width` (`gap_min_rows` is given at 1000 px width)."""
    return max(1, round(strip.RESTITCH["gap_min_rows"] * width / 1000))


def _wedge_limit(width: int) -> int:
    return max(1, round(WEDGE_PX * width / 1000)) if width > 0 else WEDGE_PX


def _merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((a, b) for a, b in intervals if a < b)
    out: list[tuple[int, int]] = []
    for a, b in ordered:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _cleanup_cause(reason: edit.CleanupReason) -> edit.CleanupCause:
    return {"kind": "cleanup", "reason": reason}


def _page_surviving_spans(ed: edit.Edit, page: int, height: int) -> list[tuple[int, int]]:
    removed = [(op["rows"][0], op["rows"][1]) for op in ed["ops"] if op["op"] == "remove_rows" and op["page"] == page]
    return edit.surviving_row_spans(height, removed)


def _project_rows_to_ops(
    cv: canvas.Canvas,
    ranges: Sequence[tuple[int, int]],
    reason: edit.CleanupReason,
) -> list[edit.EditOp]:
    ops: list[edit.EditOp] = []
    cause = _cleanup_cause(reason)
    for a, b in _merge_intervals(ranges):
        ops.extend(
            {"op": "remove_rows", "page": sp["page"], "rows": [sp["y0"], sp["y1"]], "cause": cause}
            for sp in canvas.to_page_spans(cv, a, b)
        )
    return ops


def _walk_blank(blank: NDArray[np.bool_], bounds: tuple[int, int], start: int, direction: int) -> int:
    lo, hi = bounds
    pos = start
    if direction < 0:
        while pos > lo and bool(blank[pos - 1]):
            pos -= 1
    else:
        while pos < hi and bool(blank[pos]):
            pos += 1
    return pos


def _keep_centered_gutter(combined: Sequence[tuple[int, int]], total: int, gutter: int) -> list[tuple[int, int]]:
    k0 = (total - gutter) // 2
    k1 = k0 + gutter
    out: list[tuple[int, int]] = []
    off = 0
    for a, b in combined:
        seg_len = b - a
        if k1 <= off or k0 >= off + seg_len:
            out.append((a, b))
        else:
            keep_a = a + max(0, k0 - off)
            keep_b = a + min(seg_len, k1 - off)
            if keep_a > a:
                out.append((a, keep_a))
            if b > keep_b:
                out.append((keep_b, b))
        off += seg_len
    return out


def _trim_group(
    blank: NDArray[np.bool_],
    group: tuple[int, int],
    inner_blanks: Sequence[tuple[int, int]],
    bounds: tuple[int, int],
    spec: tuple[int, canvas.Layout],
) -> list[tuple[int, int]]:
    lo, hi = bounds
    gutter, layout = spec
    g0, g1 = group
    b_start = _walk_blank(blank, bounds, g0, -1)
    b_end = _walk_blank(blank, bounds, g1, 1)
    combined = _merge_intervals([(b_start, g0), *inner_blanks, (g1, b_end)])
    total = sum(b - a for a, b in combined)
    if total <= 0:
        return []
    if b_start == lo or b_end == hi:
        return combined
    if layout == "strip" and total < gutter:
        return combined
    if (layout == "pages" and total <= gutter) or total == gutter:
        return []
    return _keep_centered_gutter(combined, total, gutter)


def _trim_in_region(
    blank: NDArray[np.bool_],
    taken: Sequence[tuple[int, int]],
    bounds: tuple[int, int],
    spec: tuple[int, canvas.Layout],
) -> list[tuple[int, int]]:
    lo, hi = bounds
    clipped = _merge_intervals((max(lo, a), min(hi, b)) for a, b in taken if b > lo and a < hi)
    if not clipped:
        return []
    groups: list[tuple[int, int]] = []
    for a, b in clipped:
        if groups and bool(blank[groups[-1][1] : a].all()):
            groups[-1] = (groups[-1][0], b)
        else:
            groups.append((a, b))
    trims: list[tuple[int, int]] = []
    for g0, g1 in groups:
        inner = [
            (clipped[i][1], clipped[i + 1][0])
            for i in range(len(clipped) - 1)
            if g0 <= clipped[i][1] < clipped[i + 1][0] <= g1 and bool(blank[clipped[i][1] : clipped[i + 1][0]].all())
        ]
        trims.extend(_trim_group(blank, (g0, g1), inner, bounds, spec))
    return trims


def _step_gutter_trim(
    cv: canvas.Canvas,
    blank: NDArray[np.bool_],
    taken: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    if not taken or cv.height <= 0:
        return []
    gutter = gutter_px(cv.width)
    if cv.layout == "pages" and cv.split is None:
        out: list[tuple[int, int]] = []
        for lp in cv.pages:
            if lp["th"] > 0:
                out.extend(_trim_in_region(blank, taken, (lp["top"], lp["top"] + lp["th"]), (gutter, "pages")))
        return out
    return _trim_in_region(blank, taken, (0, cv.height), (gutter, cv.layout))


def _step_blank_end_pages(
    cv: canvas.Canvas,
    blank: NDArray[np.bool_],
    already_removed_pages: set[int],
) -> set[int]:
    """Return content page indices that are uniform blank pages at either end (unless all would be removed)."""
    if not cv.pages:
        return set()
    page_is_blank = [
        lp["page"] in already_removed_pages or lp["th"] <= 0 or bool(blank[lp["top"] : lp["top"] + lp["th"]].all())
        for lp in cv.pages
    ]
    end_drop: set[int] = set()
    for lp, is_b in zip(cv.pages, page_is_blank, strict=True):
        if not is_b:
            break
        end_drop.add(lp["page"])
    for lp, is_b in zip(reversed(cv.pages), reversed(page_is_blank), strict=True):
        if not is_b:
            break
        end_drop.add(lp["page"])
    new_drops = end_drop - already_removed_pages
    if len(already_removed_pages | new_drops) >= len(cv.pages):
        return set()
    return new_drops


def _is_flat_region(
    cv: canvas.Canvas,
    lo: int,
    hi: int,
    render_cache: dict[str, Image.Image],
) -> bool:
    if hi <= lo:
        return True
    im = canvas.render_rows(cv, lo, hi, render_cache)
    luma = badges.luma(np.asarray(im)).astype(np.float32)
    med = float(np.median(luma))
    return float(luma.std()) < BLANK_STD and float(np.abs(luma - med).max()) < BLANK_INK


def _step_inter_taken(
    cv: canvas.Canvas,
    blank: NDArray[np.bool_],
    taken: Sequence[tuple[int, int]],
    protected: Sequence[tuple[int, int]],
    render_cache: dict[str, Image.Image],
) -> list[tuple[int, int]]:
    """Remove flat regions and short slivers strictly between 2 taken runs (never touching `protected`)."""
    merged_taken = _merge_intervals(taken)
    if len(merged_taken) < _MIN_TAKEN_FOR_GAP:
        return []
    wedge = _wedge_limit(cv.width)
    prot_merged = _merge_intervals(protected)
    out: list[tuple[int, int]] = []
    for idx in range(len(merged_taken) - 1):
        g0, g1 = merged_taken[idx][1], merged_taken[idx + 1][0]
        if g0 >= g1 or bool(blank[g0:g1].all()):
            continue
        if any(pb > g0 and pa < g1 for pa, pb in prot_merged):
            continue
        if (g1 - g0) < wedge or _is_flat_region(cv, g0, g1, render_cache):
            out.append((g0, g1))
    return out


def _promote_blank_surviving_pages(
    cv: canvas.Canvas,
    ed: edit.Edit,
    blank: NDArray[np.bool_],
    page_heights: Mapping[int, int],
) -> edit.Edit:
    """Promote any `pages` page exposed by `remove_rows` whose surviving rows are all blank; `kept_problem` checks 0."""
    if cv.layout != "pages":
        return ed
    removed_pages = {op["page"] for op in ed["ops"] if op["op"] == "remove_page"}
    touched_pages = {op["page"] for op in ed["ops"] if op["op"] == "remove_rows"}
    extra_ops: list[edit.EditOp] = []
    for lp in cv.pages:
        p = lp["page"]
        if p in removed_pages or p not in touched_pages or lp["th"] <= 0:
            continue
        spans = _page_surviving_spans(ed, p, lp["h"])
        if not spans or all(
            bool(blank[c0:c1].all()) for y0, y1 in spans for c0, c1 in [canvas.from_page_span(cv, p, y0, y1)]
        ):
            rem: edit.RemovePageOp = {"op": "remove_page", "page": p, "cause": _cleanup_cause("blank_end")}
            extra_ops.append(rem)
    if not extra_ops:
        return ed
    return edit.normalize_ops([*ed["ops"], *extra_ops], page_heights, layout=cv.layout)


def _crop_surviving_image(im: Image.Image, spans: Sequence[tuple[int, int]]) -> Image.Image:
    if len(spans) == 1 and spans[0] == (0, im.height):
        return im
    parts = [im.crop((0, y0, im.width, y1)) for y0, y1 in spans]
    if len(parts) == 1:
        return parts[0]
    out = Image.new("RGB", (im.width, sum(p.height for p in parts)))
    y = 0
    for p in parts:
        out.paste(p, (0, y))
        y += p.height
    return out


def _halved_merge_ops(cv: canvas.Canvas, removed_pages: set[int]) -> tuple[list[edit.EditOp], set[int]]:
    ops: list[edit.EditOp] = []
    used: set[int] = set()
    if cv.page_shape is None:
        return ops, used
    orig_sizes = [(lp["w"], lp["h"]) for lp in cv.pages]
    for pair in strip.halved_pairs(orig_sizes, cv.page_shape):
        p_a = cv.pages[pair.first]["page"]
        p_b = cv.pages[pair.second]["page"]
        if p_a in removed_pages or p_b in removed_pages or p_a in used or p_b in used:
            continue
        m_op: edit.MergeOp = {
            "op": "merge",
            "page": p_a,
            "sliver": p_b,
            "cause": {"kind": "cleanup", "reason": "halved"},
        }
        ops.append(m_op)
        used.update((p_a, p_b))
    return ops, used


def _slice_merge_ops(
    cv: canvas.Canvas,
    ed: edit.Edit,
    used: set[int],
    native_cache: dict[str, Image.Image],
) -> list[edit.EditOp]:
    removed_pages = {op["page"] for op in ed["ops"] if op["op"] == "remove_page"}
    surviving = [lp for lp in cv.pages if lp["page"] not in removed_pages]
    ksizes: list[strip.Size] = []
    spans_by_page: dict[int, list[tuple[int, int]]] = {}
    for lp in surviving:
        sp = _page_surviving_spans(ed, lp["page"], lp["h"])
        spans_by_page[lp["page"]] = sp
        ksizes.append((lp["w"], sum(b - a for a, b in sp)))
    slice_idxs = strip.slice_pairs(ksizes)
    if not slice_idxs:
        return []
    edge_map: dict[int, strip.EdgeRows] = {}
    for j in {idx for k in slice_idxs for idx in (k - 1, k)}:
        lp = surviving[j]
        im = native_cache.get(lp["path"])
        if im is None:
            im = strip.open_page(lp["path"])
            native_cache[lp["path"]] = im
        edge_map[j] = strip.edge_rows(_crop_surviving_image(im, spans_by_page[lp["page"]]))
    ops: list[edit.EditOp] = []
    for s in strip.find_slices(ksizes, edge_map):
        if not s["join"]:
            continue
        p_a = surviving[s["page"]]["page"]
        p_b = surviving[s["sliver"]]["page"]
        if p_a in used or p_b in used:
            continue
        m_op: edit.MergeOp = {
            "op": "merge",
            "page": p_a,
            "sliver": p_b,
            "cause": {"kind": "cleanup", "reason": "slice"},
        }
        ops.append(m_op)
        used.add(p_a)
        used.add(p_b)
    return ops


def _step_merge_ops(
    cv: canvas.Canvas,
    ed: edit.Edit,
    native_cache: dict[str, Image.Image],
) -> list[edit.EditOp]:
    if cv.layout != "pages" or cv.split is not None or not cv.pages:
        return []
    removed_pages = {op["page"] for op in ed["ops"] if op["op"] == "remove_page"}
    halved_ops, used = _halved_merge_ops(cv, removed_pages)
    slice_ops = _slice_merge_ops(cv, ed, used, native_cache)
    return [*halved_ops, *slice_ops]


def _step_divide_op(cv: canvas.Canvas, ed: edit.Edit, opt: CleanupOptions) -> list[edit.EditOp]:
    if cv.layout != "pages" or cv.split is None:
        return []
    if cv.split.kind == "restitched":
        removed_pages = {op["page"] for op in ed["ops"] if op["op"] == "remove_page"}
        rows_by_page: dict[int, list[strip.Rows]] = {}
        for op in ed["ops"]:
            if op["op"] == "remove_rows":
                rows_by_page.setdefault(op["page"], []).append((op["rows"][0], op["rows"][1]))
        kept = [lp for lp in cv.pages if lp["page"] not in removed_pages]
        cuts = strip.restitch_cuts(
            [lp["path"] for lp in kept],
            [(lp["w"], lp["h"]) for lp in kept],
            [rows_by_page.get(lp["page"], []) for lp in kept],
        )
        if cuts is None:
            return []
        r_op: edit.DivideOp = {
            "op": "divide",
            "pages": len(cuts) - 1,
            "cuts": cuts,
            "cause": {"kind": "cleanup", "reason": "restitched"},
        }
        return [r_op]
    if opt.rework:
        return []
    reason: edit.DivideReason = "resliced" if cv.split.kind == "resliced" else "stitched"
    d_op: edit.DivideOp = {"op": "divide", "pages": cv.split.pages, "cause": {"kind": "cleanup", "reason": reason}}
    return [d_op]


def _kept_problem(cv: canvas.Canvas, ed: edit.Edit, blank: NDArray[np.bool_]) -> str | None:
    if any(op["op"] in ("remove_page", "remove_rows") for op in ed["ops"]):
        removed_pages = {op["page"] for op in ed["ops"] if op["op"] == "remove_page"}
        surviving_pages = [lp for lp in cv.pages if lp["page"] not in removed_pages]
        if not surviving_pages:
            return f"junk removal would leave 0 of {len(cv.pages)} pages"
        kept_canvas = [
            canvas.from_page_span(cv, lp["page"], y0, y1)
            for lp in surviving_pages
            if lp["th"] > 0
            for y0, y1 in _page_surviving_spans(ed, lp["page"], lp["h"])
        ]
        kept_merged = _merge_intervals(kept_canvas)
        length = sum(b - a for a, b in kept_merged)
        if length <= 0:
            return f"junk removal would leave 0 rows of {cv.height} px"
        all_blank = all(bool(blank[a:b].all()) for a, b in kept_merged)
        if cv.layout == "strip" and ((length < MIN_PAGE <= cv.height) or all_blank):
            return (
                f"junk removal would leave {length} px of the {cv.height} px strip"
                f"{' (only blank rows)' if all_blank else ''} (minimum {MIN_PAGE})"
            )
        if cv.layout == "pages" and all_blank:
            return f"junk removal would leave only blank rows across {len(surviving_pages)} page(s)"
    if (
        cv.layout == "pages"
        and cv.split is not None
        and cv.split.kind == "restitched"
        and not any(op["op"] == "divide" and op["cause"]["reason"] == "restitched" for op in ed["ops"])
    ):
        return "restitched chapter lost page periodicity after junk removal"
    return None


def clean(
    cv: canvas.Canvas,
    cs: seams.CanvasSeams,
    outcome_ops: Sequence[edit.EditOp],
    taken_ranges: Sequence[tuple[int, int]],
    opts: CleanupOptions | None = None,
) -> CleanupResult:
    """Run Cleanup's 7 steps in strict order and return the final normalized edit and optional `kept_problem`."""
    opt = CleanupOptions() if opts is None else opts
    protected_ranges = opt.protected_ranges
    r_cache = {} if opt.render_cache is None else opt.render_cache
    n_cache = {} if opt.native_cache is None else opt.native_cache
    page_heights = {lp["page"]: lp["h"] for lp in cv.pages}
    blank = cs.blank

    trim_ranges = _step_gutter_trim(cv, blank, taken_ranges)
    ops: list[edit.EditOp] = [*outcome_ops, *_project_rows_to_ops(cv, trim_ranges, "gap_trim")]
    # Normalize Step 1 ops so whole-page `remove_rows` outcomes are promoted to `remove_page` before Step 2.
    step1_ed = edit.normalize_ops(ops, page_heights, layout=cv.layout)
    ops = list(step1_ed["ops"])

    initial_removed = {op["page"] for op in ops if op["op"] == "remove_page"}
    blank_ends = _step_blank_end_pages(cv, blank, initial_removed)
    for p in sorted(blank_ends):
        rem: edit.RemovePageOp = {"op": "remove_page", "page": p, "cause": _cleanup_cause("blank_end")}
        ops.append(rem)

    inter_ranges = _step_inter_taken(cv, blank, [*taken_ranges, *trim_ranges], protected_ranges, r_cache)
    ops.extend(_project_rows_to_ops(cv, inter_ranges, "inter_taken"))

    ed = edit.normalize_ops(ops, page_heights, layout=cv.layout)
    ed = _promote_blank_surviving_pages(cv, ed, blank, page_heights)

    merge_ops = [] if opt.rework else _step_merge_ops(cv, ed, n_cache)
    divide_ops = _step_divide_op(cv, ed, opt)
    if merge_ops or divide_ops:
        ed = edit.normalize_ops([*ed["ops"], *merge_ops, *divide_ops], page_heights, layout=cv.layout)

    return CleanupResult(ed, _kept_problem(cv, ed, blank))
