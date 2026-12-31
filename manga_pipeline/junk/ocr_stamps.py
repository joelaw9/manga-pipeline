"""Deterministic cross-series OCR-anchored stamp inpainting (SPEC "Junk decisions").

Matches 18 compact scanlator/aggregator stamp profiles from 2D `PP-OCRv6` boxes projected to native page coordinates,
building either filled-pill or sparse per-line dilated masks ready for LaMa ONNX inpainting.

Pill profiles scale padding from anchor character width (`cw = (ax1 - ax0) / max(1, len(norm))`) with an 8 px
minimum LaMa clearance floor; `asura` selects icon side from left/right Sobel gradient density
on the native page. An anchor touching an existing overlay is painted already and skipped. All-or-nothing refusal per
unit: refuses the entire unit if any other anchor splits across pages (including <20% slivers via
`canvas.box_to_pages(..., min_share=0.0)`), any padded stamp crosses onto a neighboring page
(the top of an anchor line whose profile sets `seam_rows` excepted), any non-stamp OCR line hits a junk keyword
(`ocr.text_hits(residual, 0, words)`), pure-junk domain, or unsuppressed promo phrase, any stamp overlaps a non-stamp
OCR box within `STORY_OCR_MARGIN` px, exceeds its profile's size/area cap, fails `outcome.infill_safety_for_size`, or
has drawn ink crossing its mask's edge on plain ground (`_ink_crosses_edge`).
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import auto_rules, canvas, ocr, outcome, propose, segment

DEDUP_IOU_MIN = 0.5
LINE_DILATE_PX = 8
MIN_PAD_PX = 8
STORY_OCR_MARGIN = 4
COMPANION_H_GAP = 0.5
COMPANION_V_GAP = 1.2
_COMPANION_CW_FACTOR = 2.0
_ASURA_ZONE_INNER_CW = 1.6
_ASURA_ZONE_OUTER_CW = 5.0
_ASURA_BAND_PAD_CW = 0.8
_ASURA_GRAD_THRESHOLD = 60.0
_ASURA_SIDE_RATIO = 2.5
_ASURA_MIN_ZONE_PX = 4
MAX_STAMP_W_FRAC = 0.55
MAX_STAMP_H_FRAC = 0.25
MAX_STAMP_AREA_FRAC = 0.10
_SEAM_PLAIN_MIN = 0.95


@dataclass(frozen=True)
class StampProfile:
    """1 full-line-anchored OCR stamp profile and its native mask padding rules.

    `seam_rows` (line mode): below a page seam, on art the anchor's mask starts at this row of its page or lower so the
    infill has the page's own art above the stamp to join; when its clearance reaches into rows `0..seam_rows - 1` on
    plain ground (`_first_painted_row`), it is not held to `seam_rows` and starts at `max(0, ly0 - LINE_DILATE_PX)`.
    None refuses an anchor whose clearance crosses the seam.
    """

    name: str
    anchor: re.Pattern[str]
    companions: tuple[re.Pattern[str], ...]
    mode: Literal["pill", "lines"]
    pad_l: float = 0.0
    pad_r: float = 0.0
    pad_t: float = 0.0
    pad_b: float = 0.0
    asura_icon_side: bool = False
    seam_rows: int | None = None
    companion_v_gap: float = COMPANION_V_GAP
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
        pad_l=6.2,
        pad_r=2.5,
        pad_t=1.6,
        pad_b=1.6,
        asura_icon_side=True,
    ),
    StampProfile(
        name="lua",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?lua(?:comic|scans)\.(?:net|com|org)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="pill",
        pad_l=6.2,
        pad_r=5.0,
        pad_t=2.0,
        pad_b=2.0,
    ),
    StampProfile(
        name="violet",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:w{3,4}\.)?violetscans[.,:]?(?:org|com)[\W_]*$", re.IGNORECASE),
        # OCR reads the colon as a letter.
        companions=(re.compile(r"^read\s+(?:this\s+series\s+)?(?:only\s+)?at[:!.il1]?$", re.IGNORECASE),),
        mode="pill",
        pad_l=8.5,
        pad_r=5.0,
        pad_t=4.5,
        pad_b=3.2,
    ),
    StampProfile(
        name="madara",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?madarascans\.com[\W_]*$", re.IGNORECASE),
        companions=(re.compile(r"^read\s+(?:only\s+)?at:?$", re.IGNORECASE),),
        mode="pill",
        pad_l=9.8,
        pad_r=2.8,
        pad_t=4.2,
        pad_b=3.0,
    ),
    StampProfile(
        name="drake",
        anchor=re.compile(
            r"^[\W_]*(?:(?:read\s+at|at|website)\s*)?(?:https?://)?(?:www\.)?drakescans[.,:]?com[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(
            re.compile(r"^read\s+at:?$", re.IGNORECASE),
            re.compile(r"^to\s+support\s+us!?$", re.IGNORECASE),
        ),
        mode="pill",
        pad_l=5.0,
        pad_r=1.0,
        pad_t=1.6,
        pad_b=0.8,
    ),
    StampProfile(
        name="likemanga",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?l[ij]kemanga[.,:\s]?(?:io|jo|ink)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(),
        mode="lines",
        seam_rows=4,
    ),
    StampProfile(
        name="mangastic",
        # OCR misreads or loses the dot.
        anchor=re.compile(
            r"^[\W_]*(?:read\s+at\s+)?(?:https?://)?(?:www\.)?mangastic9?[.,:]?(?:com|me|cc)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="lines",
    ),
    StampProfile(
        name="mangayy",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?mangayy[.,:]?(?:org|com)[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="lines",
    ),
    StampProfile(
        name="1stkissmanga",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?1stkissmanga[.,:]?(?:io|me|com)[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="lines",
    ),
    StampProfile(
        name="manhuaplus",
        anchor=re.compile(
            r"^[\W_]*(?:read\s+(?:first\s+)?at\s+)?(?:https?://)?(?:www\.)?manhuaplus[.,:]?com[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+(?:first\s+)?at:?$", re.IGNORECASE),),
        mode="lines",
    ),
    StampProfile(
        name="manhuaga",
        anchor=re.compile(
            r"^[\W_]*(?:read\s+at\s+)?(?:https?://)?(?:www\.)?manhuaga[.,:]?com[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="lines",
    ),
    StampProfile(
        name="mgread",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?mgread[.,:]?(?:io|com)[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="lines",
    ),
    StampProfile(
        name="acloudmerge",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?acloudmerge[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(
            re.compile(r"^colamanga(?:\s*[.,]?\s*com?)?$", re.IGNORECASE),
            re.compile(r"^[.,]?\s?com$", re.IGNORECASE),
        ),
        mode="lines",
    ),
    StampProfile(
        name="artlapsa",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?artlapsa[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        pad_l=5.2,
        pad_r=0.8,
        pad_t=2.0,
        pad_b=1.5,
    ),
    StampProfile(
        name="rinkocomics",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?rinkocomics[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        pad_l=7.4,
        pad_r=2.0,
        pad_t=3.8,
        pad_b=2.8,
    ),
    StampProfile(
        name="asmotoon",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?asmotoon[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="pill",
        pad_l=2.2,
        pad_r=2.2,
        pad_t=1.6,
        pad_b=1.2,
    ),
    StampProfile(
        name="nightscans",
        anchor=re.compile(
            r"^[\W_]*(?:(?:read\s+at|from)[:\s]+)?(?:https?://)?(?:www\.)?night-?scans[.,:]?(?:org|com|net)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="pill",
        pad_l=6.8,
        pad_r=3.5,
        pad_t=2.5,
        pad_b=2.0,
    ),
    StampProfile(
        name="bibimanga",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?bibimanga[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(re.compile(r"^bibimanga$", re.IGNORECASE),),
        mode="pill",
        pad_l=15.0,
        pad_r=1.8,
        pad_t=15.0,
        pad_b=6.5,
        companion_v_gap=1.8,
    ),
)


class StampContext(NamedTuple):
    """Word lists, exclusion ranges, and optional native page cache for `find_stamps`."""

    words: ocr.WordLists
    domains: Sequence[str]
    taken_ranges: Sequence[tuple[int, int]] = ()
    existing_overlays: Mapping[int, Sequence[images.Box]] | None = None
    native_cache: dict[str, Image.Image] | None = None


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
    """Outcome of `find_stamps` for 1 unit; `lines`: the canvas rows of each address not painted before."""

    matches: tuple[StampMatch, ...]
    refused: str | None = None
    lines: tuple[tuple[int, int], ...] = ()


class _NativeBox(NamedTuple):
    idx: int
    pos: int
    page: int
    box: images.Box
    text: str
    norm: str


class _StampBuildCtx(NamedTuple):
    cv: canvas.Canvas
    page_items: Sequence[_NativeBox]
    native_cache: dict[str, Image.Image] | None = None


def might_contain_stamp(text: str) -> bool:
    """Return whether any line of the OCR text is a profiled stamp anchor."""
    return any(_match_profile(ocr.normalize(line)) is not None for line in text.splitlines())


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
    kept: list[tuple[int, images.Box, str, str]] = []
    for orig_idx, (box, text) in sorted(enumerate(boxes), key=lambda item: -_box_area(item[1][0])):
        norm = ocr.normalize(text)
        if not norm:
            continue
        if any(kn == norm and _iou(kb, box) > DEDUP_IOU_MIN for _, kb, _, kn in kept):
            continue
        kept.append((orig_idx, box, text, norm))
    kept.sort(key=lambda item: item[0])
    return [(box, text, norm) for _, box, text, norm in kept]


def _row_overlaps(y0: int, y1: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(y0 < r1 and r0 < y1 for r0, r1 in ranges)


def _project_unit_boxes(
    cv: canvas.Canvas,
    top: int,
    ocr_boxes: Sequence[ocr.TextBox],
    taken_ranges: Sequence[tuple[int, int]],
    existing_overlays: Mapping[int, Sequence[images.Box]],
) -> tuple[list[_NativeBox], tuple[tuple[int, int], ...], str | None]:
    items: list[_NativeBox] = []
    lines: list[tuple[int, int]] = []
    split = False
    for idx, (local_box, raw_text, norm) in enumerate(_dedup_boxes(ocr_boxes)):
        lx0, ly0, lx1, ly1 = local_box
        cbox: images.Box = (lx0, ly0 + top, lx1, ly1 + top)
        if _row_overlaps(cbox[1], cbox[3], taken_ranges):
            continue
        spans = canvas.box_to_pages(cv, cbox, min_share=0.0)
        if not spans:
            continue
        bare = [sp for sp in spans if not any(_boxes_overlap(sp.box, ob) for ob in existing_overlays.get(sp.page, ()))]
        if _match_profile(norm) is not None:
            if len(bare) < len(spans):
                continue  # painted already; OCR may read its line a few rows over a page seam
            lines.append((cbox[1], cbox[3]))
            if len(spans) > 1:
                split = True
        items.extend(_NativeBox(idx, sp.pos, sp.page, sp.box, raw_text, norm) for sp in bare)
    return items, tuple(lines), "stamp anchor spans multiple pages" if split else None


def _match_profile(norm: str) -> StampProfile | None:
    for profile in PROFILES:
        if profile.anchor.match(norm):
            return profile
    return None


def _char_width(anchor: _NativeBox) -> float:
    return max(1.0, (anchor.box[2] - anchor.box[0]) / max(1, len(anchor.norm)))


def _is_companion(anchor: _NativeBox, cand: _NativeBox, profile: StampProfile) -> bool:
    if cand.pos != anchor.pos or not any(rx.match(cand.norm) for rx in profile.companions):
        return False
    ax0, ay0, ax1, ay1 = anchor.box
    cx0, cy0, cx1, cy1 = cand.box
    scale = max(float(max(1, ay1 - ay0)), _COMPANION_CW_FACTOR * _char_width(anchor))
    h_gap = max(cx0 - ax1, ax0 - cx1)
    if h_gap > COMPANION_H_GAP * scale:
        return False
    v_gap = max(ay0 - cy1, cy0 - ay1)
    return v_gap <= profile.companion_v_gap * scale


def _grad_density(gray: NDArray[np.float32], x0: int, x1: int) -> float:
    """Strong Sobel edge pixels normalized by band height only, favouring the unclipped side near a page edge."""
    if x1 - x0 < _ASURA_MIN_ZONE_PX or gray.shape[0] < _ASURA_MIN_ZONE_PX:
        return 0.0
    patch = gray[:, x0:x1]
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    return float((np.hypot(gx, gy) > _ASURA_GRAD_THRESHOLD).sum()) / float(patch.shape[0])


def _native_page(lp: canvas.CanvasPage, native_cache: dict[str, Image.Image] | None) -> Image.Image:
    return strip.cached_page(native_cache, lp["path"])


def _detect_asura_side(
    lp: canvas.CanvasPage,
    box: images.Box,
    cw: float,
    native_cache: dict[str, Image.Image] | None,
) -> Literal["left", "right", "both"]:
    ax0, ay0, ax1, ay1 = box
    im = _native_page(lp, native_cache)
    by0 = max(0, math.floor(ay0 - _ASURA_BAND_PAD_CW * cw))
    by1 = min(im.height, math.ceil(ay1 + _ASURA_BAND_PAD_CW * cw))
    if by1 - by0 < _ASURA_MIN_ZONE_PX:
        return "both"
    band_rgb = np.ascontiguousarray(np.asarray(im.crop((0, by0, im.width, by1)).convert("RGB")))
    gray = np.asarray(cv2.cvtColor(band_rgb, cv2.COLOR_RGB2GRAY), dtype=np.float32)
    w = im.width
    ls = _grad_density(
        gray, max(0, round(ax0 - _ASURA_ZONE_OUTER_CW * cw)), max(0, round(ax0 - _ASURA_ZONE_INNER_CW * cw))
    )
    rs = _grad_density(
        gray, min(w, round(ax1 + _ASURA_ZONE_INNER_CW * cw)), min(w, round(ax1 + _ASURA_ZONE_OUTER_CW * cw))
    )
    if rs > 0.0 and rs >= _ASURA_SIDE_RATIO * ls:
        return "right"
    if ls > 0.0 and ls >= _ASURA_SIDE_RATIO * rs:
        return "left"
    return "both"


def _anchor_pad(
    anchor: _NativeBox,
    profile: StampProfile,
    lp: canvas.CanvasPage,
    native_cache: dict[str, Image.Image] | None,
) -> tuple[float, float, float, float]:
    cw = _char_width(anchor)
    if profile.asura_icon_side:
        side = _detect_asura_side(lp, anchor.box, cw, native_cache)
        if side == "right":
            pl, pr = profile.pad_r, profile.pad_l
        elif side == "both":
            pl, pr = profile.pad_l, profile.pad_l
        else:
            pl, pr = profile.pad_l, profile.pad_r
    else:
        pl, pr = profile.pad_l, profile.pad_r
    floor = float(MIN_PAD_PX)
    return max(floor, pl * cw), max(floor, pr * cw), max(floor, profile.pad_t * cw), max(floor, profile.pad_b * cw)


def _plain_share_of(page: Image.Image, box: images.Box) -> float:
    crop = page.crop(box)
    rows = np.asarray(crop.convert("RGB"), dtype=np.int16).reshape(-1, 3)
    return outcome.plain_share(outcome.median_distance(rows))


def _first_painted_row(anchor: _NativeBox, seam_rows: int, ctx: _StampBuildCtx) -> int:
    """Return the first row to paint below a page seam: 0 on plain ground, else `seam_rows`.

    Plain ground needs no rows above the stamp to join; art does. Rows `0..seam_rows - 1` across the dilated line width
    pass outright at `_SEAM_PLAIN_MIN`; in `[outcome.EDGE_PLAIN_MIN, _SEAM_PLAIN_MIN)` (where the stamp's own tops
    can occupy those rows), the previous page's bottom `seam_rows` over the same span must also reach
    `_SEAM_PLAIN_MIN` so continuing art across the seam stays bridged.
    """
    x0, _, x1, _ = anchor.box
    page = _native_page(ctx.cv.pages[anchor.pos], ctx.native_cache)
    bx0, bx1 = max(0, x0 - LINE_DILATE_PX), min(page.width, x1 + LINE_DILATE_PX)
    curr_plain = _plain_share_of(page, (bx0, 0, bx1, min(page.height, seam_rows)))
    if curr_plain >= _SEAM_PLAIN_MIN:
        return 0
    if curr_plain < outcome.EDGE_PLAIN_MIN:
        return seam_rows
    prev = _native_page(ctx.cv.pages[anchor.pos - 1], ctx.native_cache)
    px0 = min(prev.width - 1, max(0, round(bx0 * prev.width / page.width)))
    px1 = min(prev.width, max(px0 + 1, round(bx1 * prev.width / page.width)))
    prev_plain = _plain_share_of(prev, (px0, max(0, prev.height - seam_rows), px1, prev.height))
    return 0 if prev_plain >= _SEAM_PLAIN_MIN else seam_rows


def _build_stamp_geometry(
    anchor: _NativeBox,
    companions: Sequence[_NativeBox],
    profile: StampProfile,
    bounds: _PageBounds,
    ctx: _StampBuildCtx,
) -> tuple[images.Box, str] | str:
    page_w, page_h, has_prev_page, has_next_page = bounds
    rects: list[images.Box] = []
    if profile.mode == "pill":
        ax0, ay0, ax1, ay1 = anchor.box
        if (ax1 - ax0) < (ay1 - ay0):
            return f"{profile.name} anchor is rotated vertically"
        pad_l, pad_r, pad_t, pad_b = _anchor_pad(anchor, profile, ctx.cv.pages[anchor.pos], ctx.native_cache)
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
        if line_item is anchor and has_prev_page and profile.seam_rows is not None and ry0 < profile.seam_rows:
            ry0 = max(ry0, _first_painted_row(anchor, profile.seam_rows, ctx))
        if (ry0 < 0 and has_prev_page) or (ry1 > page_h and has_next_page) or min(page_h, ry1) <= ry0:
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
    if not ocr.is_suppressed(residual_text, words) and propose.has_promo_phrase(propose.join_split_tlds(residual_text)):
        return "residual junk promo phrase"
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


def _ink_crosses_edge(page: Image.Image, box: images.Box, mask: str) -> bool:
    """Return whether drawn ink crosses the paint mask's edge on plain ground (delegates to `outcome.mask_edge_ink`)."""
    x0, y0, x1, y1 = box
    pad = outcome.EDGE_RING_PX
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(page.width, x1 + pad), min(page.height, y1 + pad)
    crop = np.asarray(page.crop((cx0, cy0, cx1, cy1)).convert("RGB"), dtype=np.uint8)
    shifted = (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)
    return outcome.mask_edge_ink(crop, shifted, mask)


def _build_one_stamp(
    anchor: _NativeBox,
    companions: Sequence[_NativeBox],
    profile: StampProfile,
    used_indices: set[int],
    ctx: _StampBuildCtx,
) -> StampMatch | str:
    lp = ctx.cv.pages[anchor.pos]
    stitched = ctx.cv.layout == "strip" or ctx.cv.split is not None
    bounds = _PageBounds(lp["w"], lp["h"], stitched and anchor.pos > 0, stitched and anchor.pos + 1 < len(ctx.cv.pages))
    built = _build_stamp_geometry(anchor, companions, profile, bounds, ctx)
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
    ok, why = outcome.infill_safety_for_size(lp["w"], lp["h"], box, mask_str)
    if not ok:
        return why or "infill safety check failed"
    if _ink_crosses_edge(_native_page(lp, ctx.native_cache), box, mask_str):
        return f"{profile.name} stamp edge crosses ink on plain ground"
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


def residual_clean(
    cv: canvas.Canvas,
    unit: segment.Unit,
    ocr_boxes: Sequence[ocr.TextBox],
    ctx: StampContext,
) -> bool:
    """Return whether `unit`'s non-taken, non-overlaid OCR boxes hold no junk keyword, domain, or promo phrase."""
    items, _, proj_err = _project_unit_boxes(
        cv,
        unit["rows"][0],
        ocr_boxes,
        ctx.taken_ranges,
        ctx.existing_overlays or {},
    )
    return proj_err is None and _check_residual(items, set(), ctx.words, ctx.domains) is None


def find_stamps(
    cv: canvas.Canvas,
    unit: segment.Unit,
    ocr_boxes: Sequence[ocr.TextBox],
    ctx: StampContext,
) -> StampResult:
    """Detect and validate all OCR-anchored stamps inside `unit`; refuses all-or-nothing on any hazard."""
    items, lines, proj_err = _project_unit_boxes(
        cv,
        unit["rows"][0],
        ocr_boxes,
        ctx.taken_ranges,
        ctx.existing_overlays or {},
    )
    if proj_err is not None:
        return StampResult((), proj_err, lines)
    clusters, used_indices = _cluster_anchors(items)
    if not clusters:
        return StampResult(())
    residual_err = _check_residual(items, used_indices, ctx.words, ctx.domains)
    if residual_err is not None:
        return StampResult((), residual_err, lines)

    build_ctx = _StampBuildCtx(cv, items, ctx.native_cache)
    matches: list[StampMatch] = []
    for anchor, prof, comps in clusters:
        built = _build_one_stamp(anchor, comps, prof, used_indices, build_ctx)
        if isinstance(built, str):
            return StampResult((), built, lines)
        matches.append(built)
    return StampResult(tuple(matches), None, lines)
