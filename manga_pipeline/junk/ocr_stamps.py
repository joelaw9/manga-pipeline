"""Deterministic cross-series OCR-anchored stamp inpainting (SPEC "Junk decisions").

Matches 7 compact scanlator/aggregator stamp profiles (`asura`, `lua`, `violet`, `madara`, `drake`, `harimanga`,
`likemanga`) from 2D `PP-OCRv6` boxes projected to native page coordinates, building either filled-pill or sparse
per-line dilated masks ready for LaMa ONNX inpainting.

All-or-nothing refusal per unit: refuses the entire unit if any anchor splits across pages (including <20% slivers via
`canvas.box_to_pages(..., min_share=0.0)`), any padded stamp crosses onto a neighboring page, any non-stamp OCR line
hits a junk keyword (`ocr.text_hits(residual, 0, words)`) or pure-junk domain, any stamp overlaps a non-stamp OCR box
within `STORY_OCR_MARGIN` px, exceeds its profile's size/area cap, or fails `outcome.infill_safety`.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import auto_rules, canvas, ocr, outcome, segment

DEDUP_IOU_MIN = 0.5
LINE_DILATE_PX = 6
STORY_OCR_MARGIN = 4
COMPANION_H_GAP = 0.5
COMPANION_V_ABOVE = 0.5
COMPANION_V_BELOW = 1.2
MAX_STAMP_W_FRAC = 0.55
MAX_STAMP_H_FRAC = 0.25
MAX_STAMP_AREA_FRAC = 0.08
_FAST_TOKENS = (
    "asura",
    "luacomic",
    "luascans",
    "violetscans",
    "madarascans",
    "drakescans",
    "harimanga",
    "likemanga",
)


@dataclass(frozen=True)
class StampProfile:
    """1 full-line-anchored OCR stamp profile and its native mask padding rules."""

    name: str
    anchor: re.Pattern[str]
    companions: tuple[re.Pattern[str], ...]
    mode: Literal["pill", "lines"]
    pad_l: float = 0.0
    pad_r: float = 0.0
    pad_t: float = 0.0
    pad_b: float = 0.0
    asura_icon_side: bool = False
    max_w_frac: float = MAX_STAMP_W_FRAC
    max_h_frac: float = MAX_STAMP_H_FRAC
    max_area_frac: float = MAX_STAMP_AREA_FRAC


PROFILES: tuple[StampProfile, ...] = (
    StampProfile(
        name="asura",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?asura(?:(?:scans|comic)\.(?:com|net|gg|org)|\.gg)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(),
        mode="pill",
        pad_t=0.45,
        pad_b=0.45,
        asura_icon_side=True,
    ),
    StampProfile(
        name="lua",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?lua(?:comic|scans)\.(?:net|com)[\W_]*$", re.IGNORECASE),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="pill",
        pad_l=1.6,
        pad_r=0.6,
        pad_t=0.45,
        pad_b=0.45,
    ),
    StampProfile(
        name="violet",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?violetscans\.org[\W_]*$", re.IGNORECASE),
        companions=(re.compile(r"^read\s+(?:this\s+series\s+)?(?:only\s+)?at:?$", re.IGNORECASE),),
        mode="pill",
        pad_l=1.6,
        pad_r=0.6,
        pad_t=0.45,
        pad_b=0.45,
    ),
    StampProfile(
        name="madara",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?madarascans\.com[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        pad_l=1.8,
        pad_r=0.6,
        pad_t=0.55,
        pad_b=0.55,
    ),
    StampProfile(
        name="drake",
        anchor=re.compile(
            r"^[\W_]*(?:read\s+at\s+)?(?:https?://)?(?:www\.)?drakescans\.com[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(
            re.compile(r"^read\s+at:?$", re.IGNORECASE),
            re.compile(r"^to\s+support\s+us!?$", re.IGNORECASE),
        ),
        mode="lines",
    ),
    StampProfile(
        name="harimanga",
        anchor=re.compile(
            r"^[\W_]*(?:read\s+at\s+)?(?:https?://)?(?:www\.)?harimanga\.(?:com|me)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="lines",
    ),
    StampProfile(
        name="likemanga",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?likemanga\.io[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="lines",
    ),
)


class StampContext(NamedTuple):
    """Word lists, native page cache, and exclusion ranges for `find_stamps`."""

    words: ocr.WordLists
    domains: Sequence[str]
    native_cache: dict[str, Image.Image]
    taken_ranges: Sequence[tuple[int, int]] = ()
    existing_overlays: Mapping[int, Sequence[images.Box]] | None = None


class _PageBounds(NamedTuple):
    w: int
    h: int
    has_prev_page: bool
    has_next_page: bool


class StampMatch(NamedTuple):
    """1 verified stamp infill ready for `edit.InfillOp` and `infill_audit`."""

    profile: str
    page: int
    box: images.Box
    mask: str
    rows: tuple[int, int]


class StampResult(NamedTuple):
    """Outcome of `find_stamps` for 1 unit."""

    matches: tuple[StampMatch, ...]
    refused: str | None = None


class _NativeBox(NamedTuple):
    idx: int
    pos: int
    page: int
    box: images.Box
    text: str
    norm: str


class _StampBuildCtx(NamedTuple):
    cv: canvas.Canvas
    native_cache: dict[str, Image.Image]
    page_items: Sequence[_NativeBox]


def might_contain_stamp(text: str) -> bool:
    """Fast substring pre-filter checking whether OCR text might hold any profiled stamp anchor."""
    low = text.lower()
    return any(tok in low for tok in _FAST_TOKENS)


def _iou(a: images.Box, b: images.Box) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _boxes_overlap(a: images.Box, b: images.Box, margin: int = 0) -> bool:
    return (a[0] - margin) < b[2] and (b[0] - margin) < a[2] and (a[1] - margin) < b[3] and (b[1] - margin) < a[3]


def _box_area(box: images.Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _dedup_boxes(boxes: Sequence[ocr.TextBox]) -> list[tuple[images.Box, str, str]]:
    kept: list[tuple[images.Box, str, str]] = []
    for box, text in sorted(boxes, key=lambda item: -_box_area(item[0])):
        norm = ocr.normalize(text)
        if not norm:
            continue
        if any(kn == norm and _iou(kb, box) > DEDUP_IOU_MIN for kb, _, kn in kept):
            continue
        kept.append((box, text, norm))
    return kept


def _row_overlaps(y0: int, y1: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(y0 < r1 and r0 < y1 for r0, r1 in ranges)


def _project_unit_boxes(
    cv: canvas.Canvas,
    top: int,
    ocr_boxes: Sequence[ocr.TextBox],
    taken_ranges: Sequence[tuple[int, int]],
    existing_overlays: Mapping[int, Sequence[images.Box]],
) -> tuple[list[_NativeBox], str | None]:
    items: list[_NativeBox] = []
    for idx, (local_box, raw_text, norm) in enumerate(_dedup_boxes(ocr_boxes)):
        lx0, ly0, lx1, ly1 = local_box
        cbox: images.Box = (lx0, ly0 + top, lx1, ly1 + top)
        if _row_overlaps(cbox[1], cbox[3], taken_ranges):
            continue
        spans = canvas.box_to_pages(cv, cbox, min_share=0.0)
        if not spans:
            continue
        if any(p.anchor.match(norm) for p in PROFILES) and len(spans) > 1:
            return [], "stamp anchor spans multiple pages"
        for sp in spans:
            if any(_boxes_overlap(sp.box, ob) for ob in existing_overlays.get(sp.page, ())):
                continue
            items.append(_NativeBox(idx, sp.pos, sp.page, sp.box, raw_text, norm))
    return items, None


def _match_profile(norm: str) -> StampProfile | None:
    for profile in PROFILES:
        if profile.anchor.match(norm):
            return profile
    return None


def _is_companion(anchor: _NativeBox, cand: _NativeBox, profile: StampProfile) -> bool:
    if cand.pos != anchor.pos or not any(rx.match(cand.norm) for rx in profile.companions):
        return False
    ax0, ay0, ax1, ay1 = anchor.box
    cx0, cy0, cx1, cy1 = cand.box
    bh = max(1, ay1 - ay0)
    h_gap = max(cx0 - ax1, ax0 - cx1)
    if h_gap > COMPANION_H_GAP * bh:
        return False
    return cy1 >= ay0 - COMPANION_V_ABOVE * bh and cy0 <= ay1 + COMPANION_V_BELOW * bh


def _anchor_pad(box: images.Box, profile: StampProfile) -> tuple[float, float, float, float]:
    x0, y0, _, y1 = box
    bh = max(1, y1 - y0)
    if profile.asura_icon_side:
        pad_l, pad_r = (0.5 * bh, 2.0 * bh) if x0 < bh else (1.6 * bh, 0.5 * bh)
    else:
        pad_l, pad_r = profile.pad_l * bh, profile.pad_r * bh
    return pad_l, pad_r, profile.pad_t * bh, profile.pad_b * bh


def _build_stamp_geometry(
    anchor: _NativeBox,
    companions: Sequence[_NativeBox],
    profile: StampProfile,
    bounds: _PageBounds,
) -> tuple[images.Box, str] | str:
    page_w, page_h, has_prev_page, has_next_page = bounds
    rects: list[images.Box] = []
    if profile.mode == "pill":
        pad_l, pad_r, pad_t, pad_b = _anchor_pad(anchor.box, profile)
        ax0, ay0, ax1, ay1 = anchor.box
        raw_y0 = ay0 - pad_t
        raw_y1 = ay1 + pad_b
        if (raw_y0 < 0 and has_prev_page) or (raw_y1 > page_h and has_next_page):
            return f"{profile.name} padded pill crosses page boundary"
        rects.append(
            (
                max(0, math.floor(ax0 - pad_l)),
                max(0, math.floor(raw_y0)),
                min(page_w, math.ceil(ax1 + pad_r)),
                min(page_h, math.ceil(raw_y1)),
            )
        )
        for comp in companions:
            cx0, cy0, cx1, cy1 = comp.box
            ry0, ry1 = cy0 - LINE_DILATE_PX, cy1 + LINE_DILATE_PX
            if (ry0 < 0 and has_prev_page) or (ry1 > page_h and has_next_page):
                return f"{profile.name} companion crosses page boundary"
            rects.append(
                (
                    max(0, cx0 - LINE_DILATE_PX),
                    max(0, ry0),
                    min(page_w, cx1 + LINE_DILATE_PX),
                    min(page_h, ry1),
                )
            )
        ux0 = min(r[0] for r in rects)
        uy0 = min(r[1] for r in rects)
        ux1 = max(r[2] for r in rects)
        uy1 = max(r[3] for r in rects)
        mask = np.ones((uy1 - uy0, ux1 - ux0), dtype=bool)
        return (ux0, uy0, ux1, uy1), images.mask_text(mask)

    for line_item in (anchor, *companions):
        lx0, ly0, lx1, ly1 = line_item.box
        ry0, ry1 = ly0 - LINE_DILATE_PX, ly1 + LINE_DILATE_PX
        if (ry0 < 0 and has_prev_page) or (ry1 > page_h and has_next_page):
            return f"{profile.name} line box crosses page boundary"
        rects.append(
            (
                max(0, lx0 - LINE_DILATE_PX),
                max(0, ry0),
                min(page_w, lx1 + LINE_DILATE_PX),
                min(page_h, ry1),
            )
        )
    ux0 = min(r[0] for r in rects)
    uy0 = min(r[1] for r in rects)
    ux1 = max(r[2] for r in rects)
    uy1 = max(r[3] for r in rects)
    mask = np.zeros((uy1 - uy0, ux1 - ux0), dtype=bool)
    for rx0, ry0, rx1, ry1 in rects:
        mask[ry0 - uy0 : ry1 - uy0, rx0 - ux0 : rx1 - ux0] = True
    return (ux0, uy0, ux1, uy1), images.mask_text(mask)


def _check_residual(
    items: Sequence[_NativeBox],
    used_indices: set[int],
    words: ocr.WordLists,
    domains: Sequence[str],
) -> str | None:
    residual_lines = list(dict.fromkeys(it.text for it in items if it.idx not in used_indices))
    if not residual_lines:
        return None
    residual_text = "\n".join(residual_lines)
    hits = ocr.text_hits(residual_text, 0, words)
    if hits:
        return f"residual junk keyword: {hits[0]}"
    dom_rule = auto_rules.domain_or_qr_junk(residual_text, (), words, domains=domains)
    if dom_rule is not None:
        return f"residual junk domain: {dom_rule}"
    return None


def _stamp_cap_error(profile: StampProfile, lp: canvas.CanvasPage, box: images.Box, mask_px: int) -> str | None:
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw > profile.max_w_frac * lp["w"]:
        return f"{profile.name} stamp width {bw}px exceeds cap"
    if bh > profile.max_h_frac * lp["w"]:
        return f"{profile.name} stamp height {bh}px exceeds cap"
    if mask_px > profile.max_area_frac * min(lp["w"] * lp["w"], lp["w"] * lp["h"]):
        return f"{profile.name} stamp area {mask_px}px exceeds cap"
    return None


def _build_one_stamp(
    anchor: _NativeBox,
    companions: Sequence[_NativeBox],
    profile: StampProfile,
    used_indices: set[int],
    ctx: _StampBuildCtx,
) -> StampMatch | str:
    lp = ctx.cv.pages[anchor.pos]
    bounds = _PageBounds(lp["w"], lp["h"], anchor.pos > 0, anchor.pos + 1 < len(ctx.cv.pages))
    built = _build_stamp_geometry(anchor, companions, profile, bounds)
    if isinstance(built, str):
        return built
    box, mask_str = built
    cap_err = _stamp_cap_error(profile, lp, box, int(images.mask_of(mask_str, box).sum()))
    if cap_err is not None:
        return cap_err
    for other in ctx.page_items:
        if (
            other.pos == anchor.pos
            and other.idx not in used_indices
            and _boxes_overlap(box, other.box, STORY_OCR_MARGIN)
        ):
            return f"{profile.name} stamp overlaps non-stamp OCR text"
    im = ctx.native_cache.get(lp["path"])
    if im is None:
        im = strip.open_page(lp["path"])
        ctx.native_cache[lp["path"]] = im
    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    ok, why = outcome.infill_safety(rgb, box, mask_str)
    if not ok:
        return why or "infill safety check failed"
    sy = lp["th"] / lp["h"]
    c0 = lp["top"] + math.floor(box[1] * sy)
    c1 = lp["top"] + min(lp["th"], math.ceil(box[3] * sy))
    return StampMatch(profile.name, anchor.page, box, mask_str, (c0, max(c0 + 1, c1)))


def _cluster_anchors(
    items: Sequence[_NativeBox],
) -> tuple[list[tuple[_NativeBox, StampProfile, list[_NativeBox]]], set[int]]:
    anchors = [(it, prof) for it in items if (prof := _match_profile(it.norm)) is not None]
    used_indices: set[int] = set()
    clusters: list[tuple[_NativeBox, StampProfile, list[_NativeBox]]] = []
    for anchor, prof in anchors:
        if anchor.idx in used_indices:
            continue
        used_indices.add(anchor.idx)
        comps: list[_NativeBox] = []
        for cand in items:
            if cand.idx not in used_indices and _is_companion(anchor, cand, prof):
                used_indices.add(cand.idx)
                comps.append(cand)
        clusters.append((anchor, prof, comps))
    return clusters, used_indices


def find_stamps(
    cv: canvas.Canvas,
    unit: segment.Unit,
    ocr_boxes: Sequence[ocr.TextBox],
    ctx: StampContext,
) -> StampResult:
    """Detect and validate all OCR-anchored stamps inside `unit`; refuses all-or-nothing on any hazard."""
    items, proj_err = _project_unit_boxes(
        cv,
        unit["rows"][0],
        ocr_boxes,
        ctx.taken_ranges,
        ctx.existing_overlays or {},
    )
    if proj_err is not None:
        return StampResult((), proj_err)
    clusters, used_indices = _cluster_anchors(items)
    if not clusters:
        return StampResult(())
    residual_err = _check_residual(items, used_indices, ctx.words, ctx.domains)
    if residual_err is not None:
        return StampResult((), residual_err)

    build_ctx = _StampBuildCtx(cv, ctx.native_cache, items)
    matches: list[StampMatch] = []
    for anchor, prof, comps in clusters:
        built = _build_one_stamp(anchor, comps, prof, used_indices, build_ctx)
        if isinstance(built, str):
            return StampResult((), built)
        matches.append(built)
    return StampResult(tuple(matches))
