"""Badges (SPEC "Junk decisions": units, keys): a mark a person named once, found and blanked wherever it appears.

A person names a box around a scanlator's or aggregator's mark (`junk blank`). Its fill is the median colour of the
RING px frame around the named box (marks.ring_stats); its mask is the pixels whose luma differs from the fill's by more
than MASK_TOL; its template is the mask's tight box (luma and mask), so the named box only selects the mark. A badge
decision's key is the template with the width of the chapter it was named in and the fill override, if any.

find() looks for a chapter's badges on 1 page, in luma (a page convert grayed still matches): each template scaled by
the chapter's width over its own (1 scale per chapter), its tight box correlated with the page on a copy DOWN times
smaller, each candidate placed again at full scale and kept when its mean |luma difference| over the mask is at most
DELTA_MAX and its mask pixels stand out from the ring around it (CONTRAST_SHARE of them differ from the ring's median by
more than MASK_TOL / 2: a flat patch of the mark's own colour is no match). A match never overlaps one found or
skipped before it; where several solid shape badges fit 1 mark, the best fitting takes it (find). A match's fill is the
ring median around its tight box grown by PAD px, or the override, and its ring share that ring's. A box match paints
only the mark (_mark_paint): its blank box is its tight box grown by GROW px, clamped to the page; its blank mask the
pixels there agreeing with the template extended by its ground, grown by MARK_DILATE px, less those off the template by
more than MARK_LINE (a line crossing the mark stays); it is filled flat with its fill under that mask. A match on art
(no fill override, ring share under RING_MIN) is skipped (_on_art), a box match as a shape match.
Pixels are uint8 arrays; boxes are (x0, y0, x1, y1), end-exclusive.
"""

import base64
import io
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple, Self

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import marks

# Calibrated, and frozen: stored badge decisions match by these values.
MASK_TOL = 40  # luma difference from the fill that makes a pixel part of the mark
MIN_PX = 30  # a mark has at least this many mask pixels
PAD = 3  # px around a match's tight box its ring is measured around
# px a box match's blank box adds around its tight box: chapter 7810's stamp fringe and compression ringing reach 7 px
# from its mark
GROW = 8
# A box match's mark-only paint (_mark_paint):
MARK_AGREE = 20  # a pixel agrees with the extended template when its luma is within this of it
MARK_LINE = 60  # a pixel off the extended template by more than this is never painted (a line or art crossing a mark)
MARK_DILATE = 3  # px the agreeing pixels grow
DELTA_MAX = 28  # mean |luma difference| over the mask a match may have
CORR_MIN = 0.5  # Pearson correlation of the template's and the match's luma over the whole tight box
# Remembered cuts (full-ones anchor templates skipping _stands_out): calibrated on 36 real-fixture + 12
# adversarial-banner TPs (48/48 pass; max TP delta=10.03, min TP corr=0.915) and 64 simple-shape FPs (6 pass).
CUT_DELTA_MAX = 18
CUT_CORR_MIN = 0.80
CUT_INK_TOL = 20  # luma delta from band median marking ink when locating a cut anchor box
CUT_MIN_H = 4
CUT_MIN_W = 4
CONTRAST_SHARE = 0.6  # share of a match's mask pixels that must differ from its ring's median by > MASK_TOL / 2
DOWN = 4  # the candidate search runs on copies this many times smaller
MIN_SEARCH_PX = 6  # a template is searched at full scale when DOWN would leave it under this many px on a side
CANDIDATES = 40  # best candidate positions placed again per template and page, none near a better one
POOL = 20000  # best positions of the small search the candidates are picked from
BAND_ROWS = 4096  # rows of positions the small search scores at once: the score map of a long page takes much memory
SEARCH_CORR = 0.3  # a small-search position's correlation with the template (whole tight box) is at least this
NEAR = DOWN + 2  # px around a candidate searched again at full scale
KEY_PARTS = 3  # template | width | fill; a shape badge's key adds | SHAPE
RING_FILL = "ring"
SHAPE = "shape"
# A shape badge: a polygon a person traced (calibrated values).
MIN_POINTS = 3  # a polygon has at least this many points
SHAPE_DELTA_MAX = 40  # a shape's DELTA_MAX: its outline holds some of the mark's own ground, unlike at a sighting
AGREE_TOL = 20  # a shape's pixel is painted when its luma is within this of the template's
SHAPE_CLOSE = 3  # px: the square that closes a shape's agreeing pixels (compression speckle)
SHAPE_PAD = 6  # px a non-solid shape's paint and polygon grow (scale and antialiasing between chapters)
SOLID_PAD = 8  # px a solid shape's polygon grows for full-enclosure LaMa infill clearance
SOLID_GRAD_MIN = 0.25  # minimum Sobel gx and gy Pearson correlation over b.mask for solid=True shapes
EXACT_GRAD_MIN = 0.95  # the same for exact ones: a re-encoded copy of the page they were cut from passes, no sibling
# decimals of a Sobel correlation that rank 2 sightings: templates cut from the same pixels score 1 but for rounding
GRAD_PLACES = 6
RING_MIN = 0.98  # a match (box or shape) whose ring share is under this is on art: skipped, never painted


@dataclass(frozen=True)
class Badge:
    """A badge's template: its luma (the mask's tight box) and mask, its chapter's width, the fill override or None.

    shape: a polygon a person traced (make_shape): its mask is the filled polygon, not the pixels off the ring's colour.
    exact: a solid shape whose paint only its own previewed page may get: a sighting needs EXACT_GRAD_MIN.
    """

    luma: NDArray[np.uint8]
    mask: NDArray[np.bool_]
    width: int
    fill: tuple[int, int, int] | None
    shape: bool
    solid: bool = False
    exact: bool = False

    def key_text(self) -> str:
        """Return the badge as a decision key: its luma + mask PNG (base64) | its width | its fill override or ring.

        A shape badge's key adds | SHAPE; a box badge's has 3 parts.
        """
        la = np.dstack([self.luma, self.mask.astype(np.uint8) * 255])
        buf = io.BytesIO()
        Image.fromarray(la, "LA").save(buf, "PNG")
        fill = RING_FILL if self.fill is None else ",".join(str(v) for v in self.fill)
        kind = f"|{SHAPE}" if self.shape else ""
        return f"{base64.b64encode(buf.getvalue()).decode('ascii')}|{self.width}|{fill}{kind}"

    @classmethod
    def from_key(cls, text: str) -> Self:
        """Return the badge a decision key (key_text) holds; ValueError for a malformed one."""
        parts = text.split("|")
        shape = len(parts) == KEY_PARTS + 1 and parts[KEY_PARTS] == SHAPE
        if len(parts) != KEY_PARTS + shape or not parts[1].isdecimal():
            msg = f"not a badge key: {text[:40]}..."
            raise ValueError(msg)
        a = np.asarray(Image.open(io.BytesIO(base64.b64decode(parts[0]))).convert("LA"))
        fill = None if parts[2] == RING_FILL else parse_fill(parts[2])
        return cls(a[..., 0].copy(), a[..., 1] > marks.MASK_HALF, int(parts[1]), fill, shape)


def parse_fill(text: str) -> tuple[int, int, int]:
    """Return `R,G,B` as a colour; ValueError for anything else."""
    parts = text.split(",")
    if len(parts) != images.RGB_CHANNELS or not all(p.isdecimal() and int(p) <= images.CHANNEL_MAX for p in parts):
        msg = f"a fill is R,G,B with each 0..255, got {text}"
        raise ValueError(msg)
    r, g, b = (int(p) for p in parts)
    return r, g, b


@dataclass(frozen=True)
class Match:
    """A badge found on a page: the index of its badge, its tight and blank boxes, fill, ring share and score.

    shape: its badge is a shape badge (Badge.shape), else a box badge.
    """

    badge: int
    tight: images.Box
    box: images.Box
    fill: tuple[int, int, int]
    ring_frac: float
    delta: float
    corr: float
    mask: str  # the blank mask (images.mask_text, the size of box): its paint
    flat: bool  # its mask filled with fill (images.paint_blank): true for every match
    shape: bool
    # a shape match's scaled polygon at its tight box: the pixels no other match may share (find, footprint_overlaps)
    polygon: NDArray[np.bool_] | None = field(default=None, compare=False, repr=False)
    grad: float = 0.0  # Sobel gradient correlation for solid shape matches; 0 otherwise


def luma(rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Return an RGB page's luma (cv2's BT.601 weights)."""
    return np.asarray(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY), dtype=np.uint8)


def _luma_of(fill: Sequence[int]) -> float:
    r, g, b = (float(v) for v in fill)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _ring_fill(rgb: NDArray[np.uint8], box: Sequence[int]) -> tuple[tuple[int, int, int], float]:
    fill, frac = marks.ring_stats(rgb, box)
    r, g, b = (int(v) for v in fill)
    return (r, g, b), frac


def make(rgb: NDArray[np.uint8], box: Sequence[int], width: int, fill: tuple[int, int, int] | None) -> Badge:
    """Return the badge a person's box on a page (RGB) names; width: its chapter's width; fill: the override or None.

    ValueError for a box outside the page or one whose mark has fewer than MIN_PX pixels.
    """
    x0, y0, x1, y1 = box
    h, w = rgb.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        msg = f"box {tuple(box)} is not inside the {w}x{h} page"
        raise ValueError(msg)
    ring, _ = _ring_fill(rgb, box)
    area = luma(rgb)[y0:y1, x0:x1]
    mask = np.abs(area.astype(np.int16) - round(_luma_of(ring))) > MASK_TOL
    if int(mask.sum()) < MIN_PX:
        n = int(mask.sum())
        msg = f"box {tuple(box)} holds {n} pixels unlike its ring's colour {ring}: no mark (at least {MIN_PX})"
        raise ValueError(msg)
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    ty0, ty1, tx0, tx1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    return Badge(area[ty0:ty1, tx0:tx1].copy(), mask[ty0:ty1, tx0:tx1].copy(), width, fill, shape=False)


def make_shape(
    rgb: NDArray[np.uint8],
    points: Sequence[tuple[int, int]],
    width: int,
    fill: tuple[int, int, int] | None,
    *,
    solid: bool = False,
) -> Badge:
    """Return the shape badge a person's polygon on a page (RGB) names.

    Its mask is the filled polygon, its template the polygon's tight box; width: its chapter's width; fill: the
    override or None; solid: paint the entire grown polygon without AGREE_TOL pixel subtraction.

    ValueError for fewer than MIN_POINTS points, a point outside the page or a polygon of fewer than MIN_PX pixels.
    """
    h, w = rgb.shape[:2]
    if len(points) < MIN_POINTS:
        msg = f"a shape has at least {MIN_POINTS} points, got {len(points)}"
        raise ValueError(msg)
    for x, y in points:
        if not (0 <= x < w and 0 <= y < h):
            msg = f"point {x},{y} is not inside the {w}x{h} page"
            raise ValueError(msg)
    poly = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly, [np.array(points, dtype=np.int32)], 1)
    mask = poly > 0
    if int(mask.sum()) < MIN_PX:
        msg = f"the shape holds {int(mask.sum())} pixels: no mark (at least {MIN_PX})"
        raise ValueError(msg)
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    return Badge(luma(rgb)[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy(), width, fill, shape=True, solid=solid)


def search_key(badge: Badge) -> str:
    """Return the 2-part `<base64_la_png>|<width>` key stored in `decision_key` for `found_by='search'` decisions."""
    la = np.dstack([badge.luma, badge.mask.astype(np.uint8) * 255])
    buf = io.BytesIO()
    Image.fromarray(la, "LA").save(buf, "PNG")
    return f"{base64.b64encode(buf.getvalue()).decode('ascii')}|{badge.width}"


def make_cut_template(
    rgb: NDArray[np.uint8],
    y0: int,
    y1: int,
    width: int,
    box: images.Box | None = None,
) -> tuple[Badge, int, int]:
    """Build a full-ones anchor `Badge` for a remembered cut over `rgb[y0:y1]`.

    Returns `(badge, pad_top, pad_bottom)` in native pixel rows. Raises `ValueError` for invalid bounds or
    insufficient ink inside `[y0, y1)`.
    """
    h, w = rgb.shape[:2]
    if not (0 <= y0 < y1 <= h):
        msg = f"cut row range [{y0}, {y1}) is not inside page height {h}"
        raise ValueError(msg)
    lu = luma(rgb)
    if box is not None:
        bx0, by0, bx1, by1 = box
        if not (0 <= bx0 < bx1 <= w and y0 <= by0 < by1 <= y1):
            msg = f"cut anchor box {box} must lie inside width {w} and rows [{y0}, {y1})"
            raise ValueError(msg)
        if by1 - by0 < CUT_MIN_H or bx1 - bx0 < CUT_MIN_W:
            msg = f"cut anchor box {box} is too small (minimum {CUT_MIN_W}x{CUT_MIN_H})"
            raise ValueError(msg)
        sub = lu[by0:by1, bx0:bx1].copy()
        return Badge(sub, np.ones(sub.shape, dtype=bool), width, None, shape=False), by0 - y0, y1 - by1
    band = lu[y0:y1]
    med = float(np.median(band))
    ink = np.abs(band.astype(np.int16) - round(med)) > CUT_INK_TOL
    if int(ink.sum()) < MIN_PX:
        msg = f"rows [{y0}, {y1}) hold {int(ink.sum())} ink pixels: need at least {MIN_PX} (or pass --box)"
        raise ValueError(msg)
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    ay0, ay1 = y0 + int(rows[0]), y0 + int(rows[-1]) + 1
    ax0, ax1 = int(cols[0]), int(cols[-1]) + 1
    if ay1 - ay0 < CUT_MIN_H or ax1 - ax0 < CUT_MIN_W:
        msg = f"ink box ({ax0}, {ay0}, {ax1}, {ay1}) is too small (minimum {CUT_MIN_W}x{CUT_MIN_H})"
        raise ValueError(msg)
    sub = lu[ay0:ay1, ax0:ax1].copy()
    return Badge(sub, np.ones(sub.shape, dtype=bool), width, None, shape=False), ay0 - y0, y1 - ay1


def scaled(badge: Badge, width: int) -> Badge:
    """Return the badge scaled to a chapter `width` wide (its luma by area, its mask by nearest)."""
    if width == badge.width:
        return badge
    s = width / badge.width
    h, w = badge.luma.shape
    size = (max(1, round(w * s)), max(1, round(h * s)))
    lu = cv2.resize(badge.luma, size, interpolation=cv2.INTER_AREA)
    return replace(badge, luma=np.asarray(lu, dtype=np.uint8), mask=_resized(badge.mask, size), width=width)


def _resized(mask: NDArray[np.bool_], size: tuple[int, int]) -> NDArray[np.bool_]:
    """Return a mask resized to `size` (w, h) by nearest."""
    return np.asarray(cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0, dtype=bool)


def _mark_paint(page: NDArray[np.uint8], b: Badge, tight: images.Box, ring: float) -> tuple[images.Box, str] | None:
    """Return a box match's blank box and paint mask (images.mask_text), None when no pixel agrees.

    Its blank box: its tight box grown by GROW px, clamped to the page. The template extended there by its ground (the
    median luma of its non-mark pixels; `ring`, the match's ring luma, for a template with none); the pixels within
    MARK_AGREE of it agree; the paint is the agreeing pixels grown by MARK_DILATE px, less every pixel off it by more
    than MARK_LINE.
    """
    h, w = page.shape
    box = _grown(tight, GROW, w, h)
    x0, y0, x1, y1 = box
    ground = float(np.median(b.luma[~b.mask])) if not b.mask.all() else ring
    templ = np.full((y1 - y0, x1 - x0), ground, np.float32)
    th, tw = b.luma.shape
    templ[tight[1] - y0 : tight[1] - y0 + th, tight[0] - x0 : tight[0] - x0 + tw] = b.luma
    diff = np.abs(page[y0:y1, x0:x1].astype(np.float32) - templ)
    agree = (diff <= MARK_AGREE).astype(np.uint8)
    k = np.ones((2 * MARK_DILATE + 1, 2 * MARK_DILATE + 1), np.uint8)
    paint = (cv2.dilate(agree, k) > 0) & (diff <= MARK_LINE)
    if not paint.any():
        return None
    return box, images.mask_text(paint)


def _on_art(badge: Badge, frac: float) -> bool:
    """Return whether a match of `badge` with ring share `frac` lies on art: skipped, never painted."""
    return badge.fill is None and frac < RING_MIN


def _sqdiff(page: NDArray[np.uint8], b: Badge) -> NDArray[np.float32]:
    """Return the mean squared difference over the mask at every position (cv2.TM_SQDIFF with the mask)."""
    res = cv2.matchTemplate(page, b.luma, cv2.TM_SQDIFF, mask=b.mask.astype(np.uint8))
    return np.asarray(res, dtype=np.float32) / np.float32(max(1, int(b.mask.sum())))


def _small(a: NDArray[np.uint8], f: int) -> NDArray[np.uint8]:
    h, w = a.shape[:2]
    return np.asarray(cv2.resize(a, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA), dtype=np.uint8)


def _band_pool(band: NDArray[np.uint8], sb: Badge) -> tuple[NDArray[np.float32], NDArray[np.intp]]:
    """Return the best POOL scores of at least SEARCH_CORR and their positions in the band, best first."""
    # a shape is correlated over its mask alone: the rest of its tight box is ground that differs per sighting
    scores = (
        cv2.matchTemplate(band, sb.luma, cv2.TM_CCOEFF_NORMED, mask=sb.mask.astype(np.uint8))
        if sb.shape
        else cv2.matchTemplate(band, sb.luma, cv2.TM_CCOEFF_NORMED)
    )
    flat = np.nan_to_num(np.asarray(scores, dtype=np.float32), nan=-1.0, posinf=-1.0, neginf=-1.0).ravel()
    at = np.flatnonzero(flat >= SEARCH_CORR)
    at = at[np.argsort(-flat[at], kind="stable")[:POOL]]
    return flat[at], at


def _candidates(page: NDArray[np.uint8], b: Badge) -> list[tuple[int, int]]:
    """Return the best CANDIDATES positions (x, y) of the template on the page, full scale, best first.

    Positions of equal scores come in page order.
    """
    th, tw = b.luma.shape
    f = DOWN if min(th, tw) // DOWN >= MIN_SEARCH_PX else 1
    sb = (
        b
        if f == 1
        else Badge(_small(b.luma, f), _small(b.mask.astype(np.uint8) * 255, f) > marks.MASK_HALF, 0, None, b.shape)
    )
    sp = page if f == 1 else _small(page, f)
    if sb.luma.shape[0] > sp.shape[0] or sb.luma.shape[1] > sp.shape[1] or not sb.mask.any():
        return []
    sh, sw = sb.luma.shape
    rows, width = sp.shape[0] - sh + 1, sp.shape[1] - sw + 1
    bands = [_band_pool(sp[y : min(y + BAND_ROWS, rows) + sh - 1], sb) for y in range(0, rows, BAND_ROWS)]
    scores = np.concatenate([s for s, _ in bands])
    at = np.concatenate([p + n * BAND_ROWS * width for n, (_, p) in enumerate(bands)])
    pool = at[np.argsort(-scores, kind="stable")[:POOL]]
    picked: list[tuple[int, int]] = []
    for i in pool:  # best first, none within half a template of a better one
        x, y = int(i % width), int(i // width)
        if all(abs(x - px) * 2 >= sw or abs(y - py) * 2 >= sh for px, py in picked):
            picked.append((x, y))
            if len(picked) == CANDIDATES:
                break
    return [(x * f, y * f) for x, y in picked]


def _refine_place(page: NDArray[np.uint8], b: Badge, x: int, y: int, *, corr: bool) -> tuple[int, int, float]:
    """Refine `(x, y)` within `NEAR` via `TM_CCOEFF_NORMED` (`corr=True`) or masked sqdiff; return `(bx, by, delta)`."""
    th, tw = b.luma.shape
    ph, pw = page.shape
    x0, y0 = max(0, x - NEAR), max(0, y - NEAR)
    x1, y1 = min(pw, x + NEAR + tw), min(ph, y + NEAR + th)
    patch = page[y0:y1, x0:x1]
    if corr:
        res = (
            cv2.matchTemplate(patch, b.luma, cv2.TM_CCOEFF_NORMED)
            if bool(b.mask.all())
            else cv2.matchTemplate(patch, b.luma, cv2.TM_CCOEFF_NORMED, mask=b.mask.astype(np.uint8))
        )
        res = np.nan_to_num(np.asarray(res, dtype=np.float32), nan=-1.0, posinf=-1.0, neginf=-1.0)
        iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
    else:
        res = _sqdiff(patch, b)
        iy, ix = np.unravel_index(int(np.argmin(res)), res.shape)
    bx, by = x0 + int(ix), y0 + int(iy)
    area = page[by : by + th, bx : bx + tw].astype(np.int16)
    delta = float(np.abs(area - b.luma.astype(np.int16))[b.mask].mean())
    return bx, by, delta


def _pearson(a: NDArray[np.float64], t: NDArray[np.float64]) -> float:
    """Return the Pearson correlation between 2 flat float64 arrays (0.0 when either std is 0)."""
    sa, st = float(a.std()), float(t.std())
    if sa == 0.0 or st == 0.0:
        return 0.0
    return float(((a - a.mean()) * (t - t.mean())).mean() / (sa * st))


def _corr(page: NDArray[np.uint8], b: Badge, tight: images.Box) -> float:
    """Return the Pearson correlation of the template's luma and the page's at `tight` (0 when either is flat)."""
    x0, y0, x1, y1 = tight
    return _pearson(page[y0:y1, x0:x1].astype(np.float64).ravel(), b.luma.astype(np.float64).ravel())


def _stands_out(page: NDArray[np.uint8], b: Badge, tight: images.Box) -> bool:
    """Whether the mask pixels at `tight` stand out from the ring around it (CONTRAST_SHARE of them by > MASK_TOL/2)."""
    x0, y0, x1, y1 = tight
    ring, _ = marks.ring_stats(np.dstack([page] * images.RGB_CHANNELS), tight)
    pix = page[y0:y1, x0:x1].astype(np.int16)[b.mask]
    return float((np.abs(pix - int(ring[0])) > MASK_TOL / 2).mean()) >= CONTRAST_SHARE


def paint_text(fill: Sequence[int], *, shape: bool) -> str:
    """Return how a match is blanked, as printed: `fill R,G,B` (a box match) or `shape fill R,G,B`."""
    colour = f"fill {','.join(map(str, fill))}"
    return f"shape {colour}" if shape else colour


def overlaps(a: images.Box, b: images.Box) -> bool:
    """Return whether 2 boxes share any pixel."""
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def _grown(tight: images.Box, pad: int, w: int, h: int) -> images.Box:
    """Return a tight box grown by `pad` px, clamped to a `w` x `h` page."""
    x0, y0, x1, y1 = tight
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


class Finds(NamedTuple):
    """A page's badge matches (blanked) and its matches skipped on art.

    skipped: ring share under RING_MIN with no fill override; never blanked, only listed.
    """

    matches: list[Match]
    skipped: list[Match]


class _Search(NamedTuple):
    """A page being searched: its pixels and luma, the pixels taken by a match, the matches found and skipped."""

    rgb: NDArray[np.uint8]
    page: NDArray[np.uint8]
    taken: NDArray[np.bool_]
    found: list[Match]
    skipped: list[Match]


def _find_box(state: _Search, i: int, badge: Badge, b: Badge, *, is_cut: bool) -> None:
    th, tw = b.luma.shape
    h, w = state.page.shape
    for x, y in _candidates(state.page, b):
        bx, by, delta = _refine_place(state.page, b, x, y, corr=False)
        tight = (bx, by, bx + tw, by + th)
        if delta > (CUT_DELTA_MAX if is_cut else DELTA_MAX) or any(
            overlaps(tight, m.tight) for m in [*state.found, *state.skipped]
        ):
            continue
        corr = _corr(state.page, b, tight)
        if is_cut:
            if corr < CUT_CORR_MIN:
                continue
            m = Match(i, tight, tight, badge.fill or (255, 255, 255), 1.0, delta, corr, "", flat=True, shape=False)
            state.found.append(m)
            state.taken[by : by + th, bx : bx + tw] = True
            continue
        if corr < CORR_MIN or not _stands_out(state.page, b, tight):
            continue
        fill, frac = _ring_fill(state.rgb, _grown(tight, PAD, w, h))
        paint = _mark_paint(state.page, b, tight, _luma_of(fill))
        if paint is None:
            continue
        m = Match(i, tight, paint[0], badge.fill or fill, frac, delta, corr, paint[1], flat=True, shape=False)
        (state.skipped if _on_art(badge, frac) else state.found).append(m)
        state.taken[by : by + th, bx : bx + tw] = True


def _fits(b: Badge, w: int, h: int) -> bool:
    """Return whether a scaled badge's template fits inside a `w` x `h` page."""
    th, tw = b.luma.shape
    return th <= h and tw <= w


def find(
    rgb: NDArray[np.uint8],
    badges: Sequence[Badge],
    width: int,
    *,
    cut_indices: Collection[int] = (),
) -> Finds:
    """Return the badges found on a page (RGB) of a chapter `width` wide, best first.

    Box badges take their marks first, then the shape badges that are not solid, each group in the order given, each
    badge's candidates best first. The solid shape badges' sightings follow together, the highest Sobel gradient
    correlation first (of equal ones, to GRAD_PLACES decimals, the larger mask, then the order given): of 2 that fit 1
    mark, the better one takes it. A box match never overlaps (tight boxes) a box match found or skipped before it; a
    shape match's mask never shares a pixel with an earlier match's (a box match's tight box, a shape match's mask, a
    skipped one's too).
    Indices in `cut_indices` (remembered cuts) bypass `_mark_paint` returning None so the placement is still returned.
    """
    page = luma(rgb)
    h, w = page.shape
    state = _Search(rgb, page, np.zeros((h, w), dtype=bool), [], [])
    fitting = [(i, b) for i, b in enumerate(scaled(badge, width) for badge in badges) if _fits(b, w, h)]
    for i, b in fitting:
        if not b.shape:
            _find_box(state, i, badges[i], b, is_cut=i in cut_indices)
    for i, b in fitting:
        if b.shape and not b.solid:
            for s in _sightings(page, i, b):
                _claim(state, s)
    solid = [s for i, b in fitting if b.solid for s in _sightings(page, i, b)]
    for s in sorted(solid, key=lambda s: (-round(s.grad, GRAD_PLACES), -int(s.template.mask.sum()))):
        _claim(state, s)
    return Finds(sorted(state.found, key=lambda m: m.delta), sorted(state.skipped, key=lambda m: m.delta))


def _masked_corr(area: NDArray[np.uint8], b: Badge) -> float:
    """Return the Pearson correlation of the template's and `area`'s luma over the mask (0 when either is flat)."""
    return _pearson(area.astype(np.float64)[b.mask], b.luma.astype(np.float64)[b.mask])


class _SolidGrads(NamedTuple):
    """Precomputed Sobel x and y gradients over a solid template's mask."""

    tgx: NDArray[np.float64]
    tgy: NDArray[np.float64]


def _solid_template_grads(b: Badge) -> _SolidGrads | None:
    """Return 2D Sobel gradients over `b.mask`, or None if the mask is empty or either axis is flat."""
    if not bool(b.mask.any()):
        return None
    tgx = cv2.Sobel(b.luma, cv2.CV_32F, 1, 0, ksize=3)[b.mask].astype(np.float64)
    tgy = cv2.Sobel(b.luma, cv2.CV_32F, 0, 1, ksize=3)[b.mask].astype(np.float64)
    if float(tgx.std()) == 0.0 or float(tgy.std()) == 0.0:
        return None
    return _SolidGrads(tgx, tgy)


def _solid_grad_corr(area: NDArray[np.uint8], mask: NDArray[np.bool_], grads: _SolidGrads) -> float:
    """Return `min(gx_corr, gy_corr)` between `area` and precomputed template gradients over `mask`."""
    agx = cv2.Sobel(area, cv2.CV_32F, 1, 0, ksize=3)[mask].astype(np.float64)
    agy = cv2.Sobel(area, cv2.CV_32F, 0, 1, ksize=3)[mask].astype(np.float64)
    return min(_pearson(agx, grads.tgx), _pearson(agy, grads.tgy))


class _Sighting(NamedTuple):
    """A place a scaled shape badge fits: its index, the badge, its tight box, scores and Sobel correlation."""

    badge: int
    template: Badge
    tight: images.Box
    delta: float
    corr: float
    grad: float  # 0 for a badge that is not solid


def _sightings(page: NDArray[np.uint8], i: int, b: Badge) -> list[_Sighting]:
    """Return the places scaled shape badge `b` (index `i`) fits on a page, best candidate first, taken or not.

    Solid shapes refine via `_refine_place(..., corr=True)` and require 2D Sobel gradient correlation
    >= `SOLID_GRAD_MIN` over `b.mask`, exact ones >= `EXACT_GRAD_MIN`.
    """
    grads = _solid_template_grads(b) if b.solid else None
    if b.solid and grads is None:
        return []
    grad_min = EXACT_GRAD_MIN if b.exact else SOLID_GRAD_MIN
    th, tw = b.luma.shape
    out: list[_Sighting] = []
    for x, y in _candidates(page, b):
        bx, by, delta = _refine_place(page, b, x, y, corr=b.solid)
        if delta > SHAPE_DELTA_MAX:
            continue
        area = page[by : by + th, bx : bx + tw]
        corr = _masked_corr(area, b)
        if corr < CORR_MIN:
            continue
        grad = 0.0 if grads is None else _solid_grad_corr(area, b.mask, grads)
        if grads is not None and grad < grad_min:
            continue
        out.append(_Sighting(i, b, (bx, by, bx + tw, by + th), delta, corr, grad))
    return out


def _claim(state: _Search, s: _Sighting) -> None:
    """Make a sighting a match (found, or skipped on art) unless its mask shares a pixel with an earlier match.

    An earlier match's pixels are its tight box or its mask (`state.taken`); the sighting's ring leaves out the blank
    boxes of all earlier matches. A sighting with no ring pixel or nothing to paint is no match.
    """
    b = s.template
    x0, y0, x1, y1 = s.tight
    if bool((state.taken[y0:y1, x0:x1] & b.mask).any()):
        return
    ring = _shape_ring(state.rgb, b, s.tight, [m.box for m in [*state.found, *state.skipped]])
    paint = _shape_paint(state.page, b, s.tight)
    if ring is None or paint is None:
        return
    fill, frac = ring
    box, mask = paint
    m = Match(
        s.badge,
        s.tight,
        box,
        b.fill or fill,
        frac,
        s.delta,
        s.corr,
        mask,
        flat=True,
        shape=True,
        polygon=b.mask,
        grad=s.grad,
    )
    (state.skipped if _on_art(b, frac) else state.found).append(m)
    state.taken[y0:y1, x0:x1] |= b.mask


def _poly_pad(b: Badge) -> int:
    return SOLID_PAD if b.solid else SHAPE_PAD


def _polygon(b: Badge, tight: images.Box, shape: tuple[int, int]) -> tuple[images.Box, NDArray[np.bool_]]:
    """Return the region around a sighting and its polygon grown by `_poly_pad(b)` there.

    The region: its tight box grown by `_poly_pad(b)` + RING, clamped to a page of `shape` (h, w).
    """
    h, w = shape
    pad = _poly_pad(b)
    bx, by, ex, ey = tight
    region = _grown(tight, pad + marks.RING, w, h)
    rx0, ry0, rx1, ry1 = region
    poly = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    poly[by - ry0 : ey - ry0, bx - rx0 : ex - rx0] = b.mask
    return region, cv2.dilate(poly, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0


def _shape_ring(
    rgb: NDArray[np.uint8], b: Badge, tight: images.Box, boxes: Sequence[Sequence[int]]
) -> tuple[tuple[int, int, int], float] | None:
    """Return a sighting's ring fill and share, None when no ring pixel is left.

    Its ring: the RING px around its polygon grown by `_poly_pad(b)`, inside the page, less `boxes` (earlier blank
    boxes).
    """
    (rx0, ry0, rx1, ry1), grown = _polygon(b, tight, rgb.shape[:2])
    k = np.ones((2 * marks.RING + 1, 2 * marks.RING + 1), np.uint8)
    ring = (cv2.dilate(grown.astype(np.uint8), k) > 0) & ~grown
    for x0, y0, x1, y1 in boxes:
        ring[max(0, y0 - ry0) : max(0, y1 - ry0), max(0, x0 - rx0) : max(0, x1 - rx0)] = False
    px = rgb[ry0:ry1, rx0:rx1][ring].astype(np.int16)
    if not len(px):
        return None
    med = np.median(px, axis=0)
    r, g, bl = (round(float(v)) for v in med)
    return (r, g, bl), float((np.abs(px - med).max(axis=1) <= marks.RING_TOL).mean())


def _shape_paint(page: NDArray[np.uint8], b: Badge, tight: images.Box) -> tuple[images.Box, str] | None:
    """Return a sighting's blank box and paint mask (images.mask_text), None when no pixel agrees.

    No contrast test as a box badge's: a traced shape holds its mark's own ground, and the masked correlation already
    refuses a flat area. When `b.solid` is True, its paint is the full polygon grown by `SOLID_PAD`; otherwise the mask
    pixels within AGREE_TOL of the template, closed by SHAPE_CLOSE, grown by SHAPE_PAD, inside the polygon grown by
    SHAPE_PAD. Its blank box is the paint's tight box.
    """
    bx, by, ex, ey = tight
    (rx0, ry0, _, _), grown = _polygon(b, tight, page.shape)
    if b.solid:
        paint = grown
    else:
        area = page[by:ey, bx:ex].astype(np.int16)
        agree = (b.mask & (np.abs(area - b.luma.astype(np.int16)) <= AGREE_TOL)).astype(np.uint8)
        full = np.zeros(grown.shape, np.uint8)
        full[by - ry0 : ey - ry0, bx - rx0 : ex - rx0] = cv2.morphologyEx(
            agree, cv2.MORPH_CLOSE, np.ones((SHAPE_CLOSE, SHAPE_CLOSE), np.uint8)
        )
        paint = (cv2.dilate(full, np.ones((2 * SHAPE_PAD + 1, 2 * SHAPE_PAD + 1), np.uint8)) > 0) & grown
    if not paint.any():
        return None
    ys, xs = np.nonzero(paint)
    py0, py1, px0, px1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    return (rx0 + px0, ry0 + py0, rx0 + px1, ry0 + py1), images.mask_text(paint[py0:py1, px0:px1])


def footprint_overlaps(a: Match, b: Match) -> bool:
    """Return whether 2 matches on a page share a pixel as find tells them apart.

    A shape match's pixels are its scaled polygon at its tight box, any other's its tight box.
    """
    if not overlaps(a.tight, b.tight):
        return False
    area = (
        min(a.tight[0], b.tight[0]),
        min(a.tight[1], b.tight[1]),
        max(a.tight[2], b.tight[2]),
        max(a.tight[3], b.tight[3]),
    )
    return bool((_footprint(a, area) & _footprint(b, area)).any())


def _footprint(m: Match, area: images.Box) -> NDArray[np.bool_]:
    """Return a match's pixels (footprint_overlaps) inside `area`, as a mask of its size."""
    ax0, ay0, ax1, ay1 = area
    out = np.zeros((ay1 - ay0, ax1 - ax0), bool)
    x0, y0, x1, y1 = m.tight
    out[y0 - ay0 : y1 - ay0, x0 - ax0 : x1 - ax0] = True if m.polygon is None else m.polygon
    return out


class Found(marks.Placed):
    """A match a chapter's badge search found (search): its badge's id (store's badge_id), blank box, fill, ring share.

    page and tight: its page (download index) and the badge's matched box there; box: the blank box (Match.box);
    mask: Match.mask; flat: Match.flat;
    shape: Match.shape, written always (a stored scan's match without it predates mark-only paint: the scan is stale).
    """

    id: str
    box: list[int]
    fill: list[int]
    ring_frac: float
    mask: str
    flat: bool
    shape: bool


def as_found(badge_id: str, page: int, m: Match) -> Found:
    """Return a page's match as a search stores it."""
    return {
        "id": badge_id,
        "page": page,
        "tight": list(m.tight),
        "box": list(m.box),
        "fill": list(m.fill),
        "ring_frac": m.ring_frac,
        "mask": m.mask,
        "flat": m.flat,
        "shape": m.shape,
    }
