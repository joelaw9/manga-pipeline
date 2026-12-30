"""Outcome phase: resolve decided junk units into edit operations (SPEC "Junk decisions", Outcome).

Resolution rules:
- `ground == "own"` (`block`, `leaf`, passing remembered `cut` placement): `removed` (`remove_rows`).
- `ground == "plain"` (paint template or spot overlay): `blanked` (under paint mask for template, padded box for spot).
  Plain-ground masks from `badges.find` (`mask_source="adaptive"`) are exempt from
  `paint_mask_covers_search`; stored or resolver paint masks (`mask_source="stored"`) must pass the check.
- `ground == "art"` (paint template): `infilled` when `infill=True`, `determiner != "ml"`, paint mask covers search
  mask, and `infill_safety` passes (LaMa geometry caps + non-empty exterior contour); else `kept`.
- No rule resolves a unit as `subtracted`.
- `contains junk` units are `kept` with note unless a remembered-geometry placement resolving their `decision_id`
  resolved inside the unit's page and rows.
- Chapter notes report `kept` units only (`junk: kept <desc>: <reason>`); no badge-blank notes.
"""

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import edit, images, strip
from manga_pipeline.junk import (
    badges,
    canvas,
    decision_store,
    propose,
    propose_lookup,
    segment,
)

INFILL_MIN_PAGE_DIM = 32
INFILL_MAX_W_FRAC = 0.60
INFILL_MAX_H_FRAC = 0.35
INFILL_MAX_AREA_FRAC = 0.12
INFILL_AUDIT_RATE = 1.0  # above 0 every surviving infill gets an `infill_audit` row; at 0 none does
CUT_BLANK_TOL = badges.MASK_TOL  # JPEG ringing tolerance outside remembered-cut search mask
BLANK_STD = 3
BLANK_INK = 40
EDGE_RING_PX = 6
EDGE_PLAIN_DELTA = 24
EDGE_PLAIN_MIN = 0.89
EDGE_INK_DELTA = 60
EDGE_INK_MIN = 0.025
_RESOLVABLE_ERRORS = (ValueError, KeyError, IndexError, OSError, cv2.error)


class UnitResolution(NamedTuple):
    """1 resolved or kept judgement prepared for `judged_unit` persistence."""

    unit_id: int
    key_kind: str
    key_value: str
    nature: str
    determiner: str
    decision_id: int | None
    rule: str | None
    resolution: str | None
    note: str | None
    ops: tuple[edit.EditOp, ...] = ()


class InfillCandidate(NamedTuple):
    """1 `infilled` overlay awaiting post-cleanup survival filtering and audit PNG rendering."""

    unit_id: int
    decision_id: int | None
    page: int
    box: tuple[int, int, int, int]
    mask: str
    rows: tuple[int, int]


class ResolveOptions(NamedTuple):
    """Inputs for `outcome.resolve`."""

    decisions: decision_store.Decisions | None = None
    watermark_ids: frozenset[int] = frozenset()
    evidence: Mapping[int, propose.UnitEvidence] | None = None
    native_cache: dict[str, Image.Image] | None = None


class OutcomeResult(NamedTuple):
    """Output of `outcome.resolve` for 1 round."""

    ops: list[edit.EditOp]
    resolutions: dict[int, UnitResolution]
    taken_ranges: list[tuple[int, int]]
    non_repeating_taken: list[tuple[int, int]]
    kept_notes: list[str]
    infill_candidates: list[InfillCandidate]


def _luma(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    return badges.luma(rgb).astype(np.float32)


def paint_mask_covers_search(
    paint_mask_str: str,
    paint_box: tuple[int, int, int, int],
    badge_mask: NDArray[np.bool_],
    tight_box: tuple[int, int, int, int],
) -> bool:
    """Return True iff every True pixel of `badge_mask` (at `tight_box`) is covered by `paint_mask_str`."""
    paint_mask = images.mask_of(paint_mask_str, paint_box)
    px0, py0, px1, py1 = paint_box
    tx0, ty0, tx1, ty1 = tight_box
    ys, xs = np.nonzero(badge_mask)
    if ys.size == 0:
        return True
    if int(ty1 - ty0) != badge_mask.shape[0] or int(tx1 - tx0) != badge_mask.shape[1]:
        resized = cv2.resize(
            badge_mask.astype(np.uint8),
            (max(1, tx1 - tx0), max(1, ty1 - ty0)),
            interpolation=cv2.INTER_NEAREST,
        )
        ys, xs = np.nonzero(resized > 0)
    gy = ty0 + ys
    gx = tx0 + xs
    inside = (gx >= px0) & (gx < px1) & (gy >= py0) & (gy < py1)
    if not bool(inside.all()):
        return False
    return bool(paint_mask[gy - py0, gx - px0].all())


def _infill_bounds_error(w_img: int, h_img: int, paint_box: tuple[int, int, int, int]) -> str | None:
    if h_img < INFILL_MIN_PAGE_DIM or w_img < INFILL_MIN_PAGE_DIM:
        return f"page too small for infill ({w_img}x{h_img} < {INFILL_MIN_PAGE_DIM})"
    x0, y0, x1, y1 = paint_box
    if not (0 <= x0 < x1 <= w_img and 0 <= y0 < y1 <= h_img):
        return "infill box out of bounds"
    return None


def infill_limits(w_img: int, h_img: int) -> tuple[int, int, int] | None:
    """Return `(max_w, max_h, max_area)` px limits for LaMa infill on a `w_img x h_img` page, or None if too small."""
    if h_img < INFILL_MIN_PAGE_DIM or w_img < INFILL_MIN_PAGE_DIM:
        return None
    max_w = math.floor(INFILL_MAX_W_FRAC * w_img)
    max_h = math.floor(min(INFILL_MAX_H_FRAC * w_img, h_img - 1))
    max_area = math.floor(INFILL_MAX_AREA_FRAC * min(w_img * w_img, w_img * h_img))
    return max_w, max_h, max_area


def _infill_size_error(w_img: int, h_img: int, bw: int, bh: int, mask_px: int) -> str | None:
    if mask_px == 0:
        return "empty infill mask"
    limits = infill_limits(w_img, h_img)
    if limits is None:
        return f"page too small for infill ({w_img}x{h_img} < {INFILL_MIN_PAGE_DIM})"
    max_w, max_h, max_area = limits
    if bw > max_w:
        return f"infill width {bw}px exceeds {INFILL_MAX_W_FRAC:.0%} of page width ({max_w}px)"
    if bh > max_h:
        return f"infill height {bh}px exceeds limit ({max_h}px)"
    if mask_px > max_area:
        return f"infill area {mask_px}px exceeds limit ({max_area}px)"
    return None


def infill_safety_for_size(
    w_img: int,
    h_img: int,
    paint_box: tuple[int, int, int, int],
    paint_mask_str: str,
) -> tuple[bool, str | None]:
    """Validate LaMa geometry bounds and exterior contour presence from page dimensions alone.

    Caps are expressed in page-width units (`w_img`) so long strip height does not inflate allowed stamp extent,
    while clamping to `h_img` for short wide slices.
    """
    bounds_err = _infill_bounds_error(w_img, h_img, paint_box)
    if bounds_err is not None:
        return False, bounds_err
    x0, y0, x1, y1 = paint_box
    paint_mask = images.mask_of(paint_mask_str, paint_box)
    size_err = _infill_size_error(w_img, h_img, x1 - x0, y1 - y0, int(paint_mask.sum()))
    if size_err is not None:
        return False, size_err

    rx0, ry0 = max(0, x0 - 1), max(0, y0 - 1)
    rx1, ry1 = min(w_img, x1 + 1), min(h_img, y1 + 1)
    full_mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    full_mask[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0] = paint_mask.astype(np.uint8)
    contour = (cv2.dilate(full_mask, np.ones((3, 3), dtype=np.uint8)) > 0) & (full_mask == 0)
    if not bool(contour.any()):
        return False, "empty infill contour"
    return True, None


def plain_share(off: NDArray[np.float64]) -> float:
    """Return the share of pixels that count as plain ground, given each one's distance from the median colour."""
    return float((off <= EDGE_PLAIN_DELTA).mean())


def median_distance(pixels: NDArray[np.int16]) -> NDArray[np.float64]:
    """Return each `(n, 3)` pixel's largest channel distance from the pixels' median colour."""
    return np.abs(pixels - np.median(pixels, axis=0)).max(axis=1)


def mask_edge_ink(rgb: NDArray[np.uint8], box: images.Box, mask: str) -> bool:
    """Return whether drawn ink crosses the paint mask's edge on plain ground.

    Lettering that touches a stamp and that OCR does not read shows only here: the ring just outside the mask is nearly
    all 1 colour, with a share strongly off it. On art a line crossing the edge is normal and LaMa continues it.
    Slices `rgb` internally to `box` padded by `EDGE_RING_PX` so callers pass full pages without pre-copying.
    """
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        msg = f"mask_edge_ink box {box} out of bounds for {w}x{h}"
        raise ValueError(msg)
    cx0, cy0 = max(0, x0 - EDGE_RING_PX), max(0, y0 - EDGE_RING_PX)
    cx1, cy1 = min(w, x1 + EDGE_RING_PX), min(h, y1 + EDGE_RING_PX)
    patch = np.asarray(rgb[cy0:cy1, cx0:cx1], dtype=np.int16)
    painted = np.zeros(patch.shape[:2], dtype=np.uint8)
    painted[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = images.mask_of(mask, box)
    side = 2 * EDGE_RING_PX + 1
    ring = patch[(cv2.dilate(painted, np.ones((side, side), dtype=np.uint8)) > 0) & (painted == 0)]
    if ring.size == 0:
        return False
    off = median_distance(ring)
    plain = plain_share(off)
    ink = float((off > EDGE_INK_DELTA).mean())
    return plain >= EDGE_PLAIN_MIN and ink >= EDGE_INK_MIN


def infill_safety(
    rgb: NDArray[np.uint8],
    paint_box: tuple[int, int, int, int],
    paint_mask_str: str,
) -> tuple[bool, str | None]:
    """Validate LaMa geometry bounds and exterior contour presence for an `infill` overlay."""
    h_img, w_img = rgb.shape[:2]
    return infill_safety_for_size(w_img, h_img, paint_box, paint_mask_str)


def cut_rows_blank_outside_mask(
    rgb: NDArray[np.uint8],
    rows_y0: int,
    rows_y1: int,
    tight_box: tuple[int, int, int, int],
    badge_mask: NDArray[np.bool_],
) -> tuple[bool, str | None]:
    """Return `(True, None)` iff pixels in `rgb[rows_y0:rows_y1]` outside the dilated search mask are blank."""
    h_img, w_img = rgb.shape[:2]
    y0, y1 = max(0, rows_y0), min(h_img, rows_y1)
    if y0 >= y1:
        return False, "cut rows out of bounds"
    band = _luma(rgb[y0:y1])
    bh, bw = band.shape
    excl = np.zeros((bh, bw), dtype=np.uint8)
    tx0, ty0, tx1, ty1 = tight_box
    tw, th = max(1, tx1 - tx0), max(1, ty1 - ty0)
    resized = (
        cv2.resize(badge_mask.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
        if badge_mask.shape != (th, tw)
        else badge_mask
    )
    sy0, sy1 = max(y0, ty0), min(y1, ty1)
    sx0, sx1 = max(0, tx0), min(w_img, tx1)
    if sx0 < sx1 and sy0 < sy1:
        excl[sy0 - y0 : sy1 - y0, sx0:sx1] = resized[sy0 - ty0 : sy1 - ty0, sx0 - tx0 : sx1 - tx0].astype(np.uint8)
    if badges.MARK_DILATE > 0:
        k = np.ones((2 * badges.MARK_DILATE + 1, 2 * badges.MARK_DILATE + 1), dtype=np.uint8)
        excl = cv2.dilate(excl, k)
    outside = band[excl == 0]
    if outside.size == 0:
        return True, None
    med = float(np.median(outside))
    diff = np.abs(outside - med)
    plain_share = float((diff <= CUT_BLANK_TOL).mean())
    if plain_share >= badges.RING_MIN or (float(outside.std()) < BLANK_STD and float(diff.max()) < BLANK_INK):
        return True, None
    return False, f"remembered cut has non-blank pixels outside mask (plain {plain_share:.2f})"


def _cause_for(unit_id: int, j: propose_lookup.Judgement) -> edit.UnitCause:
    return {"kind": "unit", "unit": unit_id, "decision": j.decision_id, "rule": j.rule}


def _load_page_rgb(
    cv: canvas.Canvas,
    page: int,
    native_cache: dict[str, Image.Image],
) -> tuple[canvas.CanvasPage, NDArray[np.uint8]]:
    lp = next((p for p in cv.pages if p["page"] == page), None)
    if lp is None:
        msg = f"page {page} not found on canvas"
        raise KeyError(msg)
    im = native_cache.get(lp["path"])
    if im is None:
        im = strip.open_page(lp["path"])
        native_cache[lp["path"]] = im
    return lp, np.asarray(im)


def _key_for_unit(
    default_kind: str,
    default_value: str,
    unit_id: int,
    j: propose_lookup.Judgement,
    evidence: Mapping[int, propose.UnitEvidence] | None,
) -> tuple[str, str]:
    if j.from_parent is None and j.key_kind == "wording" and evidence is not None:
        ev = evidence.get(unit_id)
        if ev is not None and ev.wording is not None:
            return "wording", ev.wording
    return default_kind, default_value


def _kept_res(
    uid: int,
    key: tuple[str, str],
    j: propose_lookup.Judgement,
    reason: str,
) -> UnitResolution:
    return UnitResolution(uid, key[0], key[1], j.nature, j.determiner, j.decision_id, j.rule, "kept", reason)


class _ResolveContext(NamedTuple):
    cv: canvas.Canvas
    search_by_id: Mapping[int, decision_store.SearchTemplate]
    evidence: Mapping[int, propose.UnitEvidence] | None
    native_cache: dict[str, Image.Image]


def _cut_span_if_clean(
    rgb: NDArray[np.uint8],
    page_h: int,
    p: propose_lookup.Placement,
    tpl: decision_store.SearchTemplate,
) -> tuple[tuple[int, int] | None, str | None]:
    """Return `((y0, y1), None)` for a clean remembered cut, else `(None, reason)`."""
    y0, y1 = propose_lookup.cut_row_span(p["tight"], p["pad_top"], p["pad_bottom"], page_h)
    ok, why = cut_rows_blank_outside_mask(rgb, y0, y1, p["tight"], tpl.badge.mask)
    if not ok:
        return None, why or "non-blank pixels outside cut mask"
    return (y0, y1), None


def _art_paint_rejection(
    rgb: NDArray[np.uint8],
    p: propose_lookup.Placement,
    tpl: decision_store.SearchTemplate,
    determiner: str,
) -> str | None:
    """Return the rejection reason for an on-art paint placement, or None if infill applies."""
    if not paint_mask_covers_search(p["mask"], p["box"], tpl.badge.mask, p["tight"]):
        return "paint mask does not cover search mask"
    if not p["infill"]:
        return "on art with infill disabled"
    if determiner == decision_store.ML:
        return "infill is disallowed for ML decisions"
    ok, why = infill_safety(rgb, p["box"], p["mask"])
    if not ok:
        return why or "infill safety check failed"
    return None


def _paint_rejection(
    rgb: NDArray[np.uint8],
    p: propose_lookup.Placement,
    tpl: decision_store.SearchTemplate,
    determiner: str,
) -> str | None:
    """Return the rejection reason for a paint placement, preserving distinct plain vs art rules."""
    if not p["mask"]:
        return "template match has no paint mask"
    if p["ground"] == "plain":
        if p.get("mask_source", "adaptive") == "stored" and not paint_mask_covers_search(
            p["mask"], p["box"], tpl.badge.mask, p["tight"]
        ):
            return "paint mask does not cover search mask"
        return None
    return _art_paint_rejection(rgb, p, tpl, determiner)


def placement_coverage(
    rgb: NDArray[np.uint8],
    p: propose_lookup.Placement,
    tpl: decision_store.SearchTemplate,
) -> tuple[images.Box, NDArray[np.bool_] | None] | None:
    """Return `(box, mask)` for an applicable placement (`mask=None` for cuts), else None on reject or bad geometry."""
    try:
        if p["tpl_kind"] == "cut":
            span, _ = _cut_span_if_clean(rgb, rgb.shape[0], p, tpl)
            if span is None:
                return None
            return (0, span[0], rgb.shape[1], span[1]), None
        if _paint_rejection(rgb, p, tpl, tpl.decision.determiner) is not None:
            return None
        return p["box"], images.mask_of(p["mask"], p["box"])
    except (ValueError, cv2.error):
        return None


def _resolve_cut_placement(
    p: propose_lookup.Placement,
    j: propose_lookup.Judgement,
    key: tuple[str, str],
    page_info: tuple[canvas.CanvasPage, NDArray[np.uint8]],
    tpl: decision_store.SearchTemplate,
) -> UnitResolution:
    lp, rgb = page_info
    span, why = _cut_span_if_clean(rgb, lp["h"], p, tpl)
    if span is None:
        return _kept_res(p["id"], key, j, why or "non-blank pixels outside cut mask")
    y0, y1 = span
    op: edit.RemoveRowsOp = {
        "op": "remove_rows",
        "page": p["page"],
        "rows": [y0, y1],
        "cause": _cause_for(p["id"], j),
    }
    return UnitResolution(
        p["id"], key[0], key[1], j.nature, j.determiner, j.decision_id, j.rule, "removed", None, (op,)
    )


def _resolve_paint_placement(
    p: propose_lookup.Placement,
    j: propose_lookup.Judgement,
    key: tuple[str, str],
    rgb: NDArray[np.uint8],
    tpl: decision_store.SearchTemplate,
) -> tuple[UnitResolution, InfillCandidate | None]:
    pid = p["id"]
    why = _paint_rejection(rgb, p, tpl, j.determiner)
    if why is not None:
        return _kept_res(pid, key, j, why), None
    if p["ground"] == "plain":
        b_op: edit.BlankOp = {
            "op": "blank",
            "page": p["page"],
            "box": list(p["box"]),
            "fill": list(p["fill"]),
            "mask": p["mask"],
            "cause": _cause_for(pid, j),
        }
        res = UnitResolution(
            pid, key[0], key[1], j.nature, j.determiner, j.decision_id, j.rule, "blanked", None, (b_op,)
        )
        return res, None
    i_op: edit.InfillOp = {
        "op": "infill",
        "page": p["page"],
        "box": list(p["box"]),
        "mask": p["mask"],
        "cause": _cause_for(pid, j),
    }
    cand = InfillCandidate(pid, p["decision_id"], p["page"], p["box"], p["mask"], p["rows"])
    res = UnitResolution(pid, key[0], key[1], j.nature, j.determiner, j.decision_id, j.rule, "infilled", None, (i_op,))
    return res, cand


def _resolve_placement(
    ctx: _ResolveContext,
    p: propose_lookup.Placement,
    j: propose_lookup.Judgement,
) -> tuple[UnitResolution, InfillCandidate | None]:
    pid = p["id"]
    key = _key_for_unit("template", p["template_id"], pid, j, ctx.evidence)
    tpl = ctx.search_by_id.get(p["decision_id"])
    if tpl is None:
        return _kept_res(pid, key, j, f"missing search template for decision {p['decision_id']}"), None
    try:
        lp, rgb = _load_page_rgb(ctx.cv, p["page"], ctx.native_cache)
        if p["tpl_kind"] == "cut":
            return _resolve_cut_placement(p, j, key, (lp, rgb), tpl), None
        return _resolve_paint_placement(p, j, key, rgb, tpl)
    except _RESOLVABLE_ERRORS as exc:
        return _kept_res(pid, key, j, f"placement {pid} (page {p['page']}) resolution error: {exc}"), None


def _resolve_spot(
    ctx: _ResolveContext,
    s: propose_lookup.Spot,
    j: propose_lookup.Judgement,
) -> UnitResolution:
    sid = s["id"]
    key = _key_for_unit("template", s["template"], sid, j, ctx.evidence)
    if j.nature == "content":
        return UnitResolution(sid, key[0], key[1], j.nature, j.determiner, j.decision_id, j.rule, None, None)
    if j.nature != "junk":
        return _kept_res(sid, key, j, "contains junk")
    try:
        op: edit.BlankOp = {
            "op": "blank",
            "page": s["page"],
            "box": list(s["box"]),
            "fill": list(s["fill"]),
            "cause": _cause_for(sid, j),
        }
        return UnitResolution(
            sid, key[0], key[1], j.nature, j.determiner, j.decision_id, j.rule, "blanked", None, (op,)
        )
    except _RESOLVABLE_ERRORS as exc:
        return _kept_res(sid, key, j, f"spot resolution error: {exc}")


def _resolve_own_unit(
    ctx: _ResolveContext,
    u: segment.Unit,
    j: propose_lookup.Judgement,
) -> UnitResolution:
    uid = u["id"]
    key = _key_for_unit("signature", u["signature"], uid, j, ctx.evidence)
    if j.nature == "content":
        return UnitResolution(uid, key[0], key[1], j.nature, j.determiner, j.decision_id, j.rule, None, None)
    if j.nature == "contains junk":
        return _kept_res(uid, key, j, "contains junk")
    try:
        spans = canvas.to_page_spans(ctx.cv, u["rows"][0], u["rows"][1])
        if not spans:
            return _kept_res(uid, key, j, "no page spans")
        cause = _cause_for(uid, j)
        ops: tuple[edit.EditOp, ...] = tuple(
            {"op": "remove_rows", "page": sp["page"], "rows": [sp["y0"], sp["y1"]], "cause": cause} for sp in spans
        )
        return UnitResolution(uid, key[0], key[1], j.nature, j.determiner, j.decision_id, j.rule, "removed", None, ops)
    except _RESOLVABLE_ERRORS as exc:
        return _kept_res(uid, key, j, f"unit resolution error: {exc}")


def _clear_resolved_contains_junk(
    units: Sequence[segment.Unit],
    resolutions: dict[int, UnitResolution],
    resolved_placements: Sequence[tuple[int, int, tuple[int, int]]],
) -> None:
    if not resolved_placements:
        return
    for u in units:
        uid = u["id"]
        res = resolutions.get(uid)
        if res is None or res.nature != "contains junk" or res.decision_id is None:
            continue
        u0, u1 = u["rows"]
        u_pages = {sp["page"] for sp in u["pages"]}
        matched = any(
            resolves_id == res.decision_id and p_page in u_pages and p_rows[0] >= u0 and p_rows[1] <= u1
            for resolves_id, p_page, p_rows in resolved_placements
        )
        if matched:
            resolutions[uid] = res._replace(resolution=None, note=None)


def format_kept_notes(
    resolutions: Mapping[int, UnitResolution],
    by_id: Mapping[int, segment.Unit],
    placements: Mapping[int, propose_lookup.Placement],
    spots: Mapping[int, propose_lookup.Spot],
) -> list[str]:
    """Format 1 chapter note per `kept` resolution (`junk: kept <desc>: <reason>`)."""
    return [
        f"junk: kept {_describe_unit(uid, by_id, placements, spots)}: {res.note or 'no safe resolution'}"
        for uid, res in sorted(resolutions.items())
        if res.resolution == "kept"
    ]


def _describe_unit(
    uid: int,
    by_id: Mapping[int, segment.Unit],
    placements: Mapping[int, propose_lookup.Placement],
    spots: Mapping[int, propose_lookup.Spot],
) -> str:
    if (u := by_id.get(uid)) is not None:
        return f"{u['kind']} {uid} rows {u['rows'][0]}:{u['rows'][1]}"
    if (p := placements.get(uid)) is not None:
        return f"placement {uid} page {p['page']}"
    if (s := spots.get(uid)) is not None:
        return f"spot {uid} page {s['page']}"
    return f"unit {uid}"


class _OutcomeState(NamedTuple):
    ops: list[edit.EditOp]
    resolutions: dict[int, UnitResolution]
    taken_ranges: list[tuple[int, int]]
    non_repeating_taken: list[tuple[int, int]]
    infill_candidates: list[InfillCandidate]
    resolved_placements: list[tuple[int, int, tuple[int, int]]]


def _resolve_units_into(
    ctx: _ResolveContext,
    units: Sequence[segment.Unit],
    judgements: Mapping[int, propose_lookup.Judgement],
    watermark_ids: frozenset[int],
    st: _OutcomeState,
) -> None:
    for u in units:
        if (j := judgements.get(u["id"])) is None:
            continue
        res = _resolve_own_unit(ctx, u, j)
        st.resolutions[u["id"]] = res
        st.ops.extend(res.ops)
        if res.resolution == "removed":
            st.taken_ranges.append(u["rows"])
            if u["id"] not in watermark_ids and u["parent"] not in watermark_ids and j.from_parent not in watermark_ids:
                st.non_repeating_taken.append(u["rows"])


def _resolve_overlays_into(
    ctx: _ResolveContext,
    extras: propose_lookup.PageScanExtras,
    judgements: Mapping[int, propose_lookup.Judgement],
    st: _OutcomeState,
) -> None:
    for p in extras.placements:
        if (j := judgements.get(p["id"])) is None:
            continue
        res, cand = _resolve_placement(ctx, p, j)
        st.resolutions[p["id"]] = res
        st.ops.extend(res.ops)
        if cand is not None:
            st.infill_candidates.append(cand)
        if res.resolution == "removed":
            st.taken_ranges.append(p["rows"])
            st.non_repeating_taken.append(p["rows"])
        tpl = ctx.search_by_id.get(p["decision_id"])
        if (
            res.resolution in ("removed", "blanked", "infilled")
            and tpl is not None
            and tpl.decision.resolves is not None
        ):
            st.resolved_placements.append((tpl.decision.resolves, p["page"], p["rows"]))
    for s in extras.spots:
        if (j := judgements.get(s["id"])) is None:
            continue
        res = _resolve_spot(ctx, s, j)
        st.resolutions[s["id"]] = res
        st.ops.extend(res.ops)


def resolve(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    extras: propose_lookup.PageScanExtras,
    judgements: Mapping[int, propose_lookup.Judgement],
    opts: ResolveOptions | None = None,
) -> OutcomeResult:
    """Resolve every judged unit and overlay into edit ops, kept notes, taken ranges, and infill candidates."""
    opt = ResolveOptions() if opts is None else opts
    if opt.decisions is None:
        msg = "ResolveOptions.decisions is required"
        raise ValueError(msg)
    work_cache = {} if opt.native_cache is None else opt.native_cache
    search_by_id = {t.decision.id: t for t in opt.decisions.search_templates().values()}
    ctx = _ResolveContext(cv, search_by_id, opt.evidence, work_cache)
    st = _OutcomeState([], {}, [], [], [], [])
    _resolve_units_into(ctx, units, judgements, opt.watermark_ids, st)
    _resolve_overlays_into(ctx, extras, judgements, st)
    _clear_resolved_contains_junk(units, st.resolutions, st.resolved_placements)
    by_id = {u["id"]: u for u in units}
    p_by_id = {p["id"]: p for p in extras.placements}
    s_by_id = {s["id"]: s for s in extras.spots}
    kept_notes = format_kept_notes(st.resolutions, by_id, p_by_id, s_by_id)
    return OutcomeResult(
        st.ops, st.resolutions, st.taken_ranges, st.non_repeating_taken, kept_notes, st.infill_candidates
    )
