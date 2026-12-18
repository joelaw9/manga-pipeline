"""Badges (SPEC "Junk decisions": units, keys): a mark a person named once, found and blanked wherever it appears.

A person names a box around a scanlator's or aggregator's mark (`junk blank`). Its fill is the median colour of the
RING px frame around the named box (marks.ring_stats); its mask is the pixels whose luma differs from the fill's by more
than MASK_TOL; its template is the mask's tight box (luma and mask), so the named box only selects the mark. A badge
decision's key is the template with the width of the chapter it was named in and the fill override, if any.

find() looks for a chapter's badges on 1 page, in luma (a page convert grayed still matches): each template scaled by
the chapter's width over its own (1 scale per chapter), its tight box correlated with the page on a copy DOWN times
smaller, each candidate placed again at full scale and kept when its mean |luma difference| over the mask is at most
DELTA_MAX and its mask pixels stand out from the ring around it (CONTRAST_SHARE of them differ from the ring's median by
more than MASK_TOL / 2: a flat patch of the mark's own colour is no match). A match never overlaps one found before
it. A match's fill is the ring median around its tight box grown by PAD px, or the override, and its ring share that
ring's. A match on art (a badge with no fill override, ring share under FLAT_RING) is inpainted (images.paint_blank)
under its blank mask: the badge's solid mask (solid), scaled as the template, placed at the tight box and grown by GROW
px; its blank box is its tight box grown by GROW px, which clips the mask at a page edge. Any other match is filled flat
over its blank box, its tight box grown by PAD px.
Pixels are uint8 arrays; boxes are (x0, y0, x1, y1), end-exclusive.
"""

import base64
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import marks

# Calibrated in plan junk-badge-blank phase 1 (agent-workspace/badge-calibration); fixed once decisions exist.
MASK_TOL = 40  # luma difference from the fill that makes a pixel part of the mark
MIN_PX = 30  # a mark has at least this many mask pixels
PAD = 3  # px a flat blank box adds around a match's tight box; its ring is measured around that box
# px a blank mask, and its blank box, add around a match's solid mask and tight box (a match on art, inpainted):
# chapter 7810's stamp fringe and compression ringing reach 7 px from its solid mask (plan badge-mask-inpaint, step 2)
GROW = 8
FLAT_RING = 0.9  # a match whose ring share is at least this is on a plain ground: filled flat, not inpainted
DELTA_MAX = 28  # mean |luma difference| over the mask a match may have
CORR_MIN = 0.5  # Pearson correlation of the template's and the match's luma over the whole tight box
CONTRAST_SHARE = 0.6  # share of a match's mask pixels that must differ from its ring's median by > MASK_TOL / 2
DOWN = 4  # the candidate search runs on copies this many times smaller
MIN_SEARCH_PX = 6  # a template is searched at full scale when DOWN would leave it under this many px on a side
CANDIDATES = 40  # best candidate positions placed again per template and page, none near a better one
POOL = 20000  # best positions of the small search the candidates are picked from
SEARCH_CORR = 0.3  # a small-search position's correlation with the template (whole tight box) is at least this
NEAR = DOWN + 2  # px around a candidate searched again at full scale
CLOSE = 7  # px: the square that closes a hollow mark's outline into its solid mask
KEY_PARTS = 3  # template | width | fill
RING_FILL = "ring"


@dataclass(frozen=True)
class Badge:
    """A badge's template: its luma (the mask's tight box) and mask, its chapter's width, the fill override or None."""

    luma: NDArray[np.uint8]
    mask: NDArray[np.bool_]
    width: int
    fill: tuple[int, int, int] | None

    def key_text(self) -> str:
        """Return the badge as a decision key: its luma + mask PNG (base64) | its width | its fill override or ring."""
        la = np.dstack([self.luma, self.mask.astype(np.uint8) * 255])
        buf = io.BytesIO()
        Image.fromarray(la, "LA").save(buf, "PNG")
        fill = RING_FILL if self.fill is None else ",".join(str(v) for v in self.fill)
        return f"{base64.b64encode(buf.getvalue()).decode('ascii')}|{self.width}|{fill}"

    @classmethod
    def from_key(cls, text: str) -> Self:
        """Return the badge a decision key (key_text) holds; ValueError for a malformed one."""
        parts = text.split("|")
        if len(parts) != KEY_PARTS or not parts[1].isdecimal():
            msg = f"not a badge key: {text[:40]}..."
            raise ValueError(msg)
        a = np.asarray(Image.open(io.BytesIO(base64.b64decode(parts[0]))).convert("LA"))
        fill = None if parts[2] == RING_FILL else parse_fill(parts[2])
        return cls(a[..., 0].copy(), a[..., 1] > marks.MASK_HALF, int(parts[1]), fill)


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
    """A badge found on a page: the index of its badge, its tight and blank boxes, fill, ring share and score."""

    badge: int
    tight: images.Box
    box: images.Box
    fill: tuple[int, int, int]
    ring_frac: float
    delta: float
    corr: float
    mask: str | None  # the blank mask (images.mask_text, the size of box) of a match on art; None: filled flat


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
    return Badge(area[ty0:ty1, tx0:tx1].copy(), mask[ty0:ty1, tx0:tx1].copy(), width, fill)


def scaled(badge: Badge, width: int) -> Badge:
    """Return the badge scaled to a chapter `width` wide (its luma by area, its mask by nearest)."""
    if width == badge.width:
        return badge
    s = width / badge.width
    h, w = badge.luma.shape
    size = (max(1, round(w * s)), max(1, round(h * s)))
    lu = cv2.resize(badge.luma, size, interpolation=cv2.INTER_AREA)
    return Badge(np.asarray(lu, dtype=np.uint8), _resized(badge.mask, size), width, badge.fill)


def _resized(mask: NDArray[np.bool_], size: tuple[int, int]) -> NDArray[np.bool_]:
    """Return a mask resized to `size` (w, h) by nearest."""
    return np.asarray(cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0, dtype=bool)


def solid(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return a template's solid mask: its mask closed by a CLOSE x CLOSE square and its outer contours filled.

    A hollow outline letter's inside joins its outline, so the blank takes the whole letter.
    """
    kernel = np.ones((CLOSE, CLOSE), np.uint8)
    # padded first: past the template's edge is no mark, so the closing never fills along its edges
    closed = cv2.morphologyEx(np.pad(mask, CLOSE).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(closed)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out[CLOSE:-CLOSE, CLOSE:-CLOSE] > 0


def _blank_mask(shape: NDArray[np.bool_], tight: images.Box, box: images.Box) -> str:
    """Return a match's blank mask: `shape` (its solid mask) at `tight`, grown by GROW px, clipped to the blank box."""
    bx, by = tight[0], tight[1]
    grown = cv2.dilate(np.pad(shape, GROW).astype(np.uint8), np.ones((2 * GROW + 1, 2 * GROW + 1), np.uint8)) > 0
    ox, oy = box[0] - (bx - GROW), box[1] - (by - GROW)
    return images.mask_text(grown[oy : oy + box[3] - box[1], ox : ox + box[2] - box[0]])


def _sqdiff(page: NDArray[np.uint8], b: Badge) -> NDArray[np.float32]:
    """Return the mean squared difference over the mask at every position (cv2.TM_SQDIFF with the mask)."""
    res = cv2.matchTemplate(page, b.luma, cv2.TM_SQDIFF, mask=b.mask.astype(np.uint8))
    return np.asarray(res, dtype=np.float32) / np.float32(max(1, int(b.mask.sum())))


def _small(a: NDArray[np.uint8], f: int) -> NDArray[np.uint8]:
    h, w = a.shape[:2]
    return np.asarray(cv2.resize(a, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA), dtype=np.uint8)


def _candidates(page: NDArray[np.uint8], b: Badge) -> list[tuple[int, int]]:
    """Return the best CANDIDATES positions (x, y) of the template on the page, full scale, best first."""
    th, tw = b.luma.shape
    f = DOWN if min(th, tw) // DOWN >= MIN_SEARCH_PX else 1
    sb = b if f == 1 else Badge(_small(b.luma, f), _small(b.mask.astype(np.uint8) * 255, f) > marks.MASK_HALF, 0, None)
    sp = page if f == 1 else _small(page, f)
    if sb.luma.shape[0] > sp.shape[0] or sb.luma.shape[1] > sp.shape[1] or not sb.mask.any():
        return []
    res = np.nan_to_num(
        np.asarray(cv2.matchTemplate(sp, sb.luma, cv2.TM_CCOEFF_NORMED), dtype=np.float32), nan=-1.0, posinf=-1.0
    )
    flat = res.ravel()
    n = min(POOL, flat.size)
    pool = np.argpartition(-flat, n - 1)[:n]
    pool = pool[flat[pool] >= SEARCH_CORR]
    pool = pool[np.argsort(-flat[pool])]
    width = res.shape[1]
    sh, sw = sb.luma.shape
    picked: list[tuple[int, int]] = []
    for i in pool:  # best first, none within half a template of a better one
        x, y = int(i % width), int(i // width)
        if all(abs(x - px) * 2 >= sw or abs(y - py) * 2 >= sh for px, py in picked):
            picked.append((x, y))
            if len(picked) == CANDIDATES:
                break
    return [(x * f, y * f) for x, y in picked]


def _place(page: NDArray[np.uint8], b: Badge, x: int, y: int) -> tuple[int, int, float]:
    """Return the full-scale position near (x, y) with the least mean |difference| over the mask, and that mean."""
    th, tw = b.luma.shape
    ph, pw = page.shape
    x0, y0 = max(0, x - NEAR), max(0, y - NEAR)
    x1, y1 = min(pw, x + NEAR + tw), min(ph, y + NEAR + th)
    res = _sqdiff(page[y0:y1, x0:x1], b)
    iy, ix = np.unravel_index(int(np.argmin(res)), res.shape)
    bx, by = x0 + int(ix), y0 + int(iy)
    area = page[by : by + th, bx : bx + tw].astype(np.int16)
    delta = float(np.abs(area - b.luma.astype(np.int16))[b.mask].mean())
    return bx, by, delta


def _corr(page: NDArray[np.uint8], b: Badge, tight: images.Box) -> float:
    """Return the Pearson correlation of the template's luma and the page's at `tight` (0 when either is flat)."""
    x0, y0, x1, y1 = tight
    a = page[y0:y1, x0:x1].astype(np.float64).ravel()
    t = b.luma.astype(np.float64).ravel()
    sa, st = a.std(), t.std()
    if sa == 0 or st == 0:
        return 0.0
    return float(((a - a.mean()) * (t - t.mean())).mean() / (sa * st))


def _stands_out(page: NDArray[np.uint8], b: Badge, tight: images.Box) -> bool:
    """Whether the mask pixels at `tight` stand out from the ring around it (CONTRAST_SHARE of them by > MASK_TOL/2)."""
    x0, y0, x1, y1 = tight
    ring, _ = marks.ring_stats(np.dstack([page] * images.RGB_CHANNELS), tight)
    pix = page[y0:y1, x0:x1].astype(np.int16)[b.mask]
    return float((np.abs(pix - int(ring[0])) > MASK_TOL / 2).mean()) >= CONTRAST_SHARE


def paint_text(fill: Sequence[int], mask: str | None) -> str:
    """Return how a match is blanked, as printed: `inpaint` for one with a mask, else `fill R,G,B`."""
    return "inpaint" if mask is not None else f"fill {','.join(map(str, fill))}"


def overlaps(a: images.Box, b: images.Box) -> bool:
    """Return whether 2 boxes share any pixel."""
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def _grown(tight: images.Box, pad: int, w: int, h: int) -> images.Box:
    """Return a tight box grown by `pad` px, clamped to a `w` x `h` page."""
    x0, y0, x1, y1 = tight
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def find(rgb: NDArray[np.uint8], badges: Sequence[Badge], width: int) -> list[Match]:
    """Return the badges found on a page (RGB) of a chapter `width` wide, best first.

    A match never overlaps one found before it: badges are searched in the order given, each one's candidates best
    first.
    """
    page = luma(rgb)
    h, w = page.shape
    found: list[Match] = []
    for i, badge in enumerate(badges):
        b = scaled(badge, width)
        th, tw = b.luma.shape
        if th > h or tw > w:
            continue
        shape = None if badge.fill is not None else _resized(solid(badge.mask), (tw, th))
        for x, y in _candidates(page, b):
            bx, by, delta = _place(page, b, x, y)
            tight = (bx, by, bx + tw, by + th)
            if delta > DELTA_MAX or any(overlaps(tight, m.tight) for m in found):
                continue
            corr = _corr(page, b, tight)
            if corr < CORR_MIN or not _stands_out(page, b, tight):
                continue
            box = _grown(tight, PAD, w, h)
            fill, frac = _ring_fill(rgb, box)
            mask = None
            if shape is not None and frac < FLAT_RING:
                box = _grown(tight, GROW, w, h)
                mask = _blank_mask(shape, tight, box)
            found.append(Match(i, tight, box, badge.fill or fill, frac, delta, corr, mask))
    return sorted(found, key=lambda m: m.delta)


class Found(marks.Placed):
    """A match a chapter's badge search found (search): its badge's id (store's badge_id), blank box, fill, ring share.

    page and tight: its page (download index) and the badge's matched box there; box: the blank box (tight +- PAD, or
    +- GROW with a mask);
    mask: Match.mask, written always (a stored scan's match without it predates blank masks: the scan is stale).
    """

    id: str
    box: list[int]
    fill: list[int]
    ring_frac: float
    mask: str | None


class StripFound(Found, marks.StripPlaced):
    """A match of a strip chapter, with its tight box's rows [start, end) in the strip as the scan lays it."""


def _found(badge_id: str, page: int, m: Match) -> Found:
    return {
        "id": badge_id,
        "page": page,
        "tight": list(m.tight),
        "box": list(m.box),
        "fill": list(m.fill),
        "ring_frac": m.ring_frac,
        "mask": m.mask,
    }


def _pages(
    paths: Sequence[Path], names: Sequence[str], sizes: Sequence[strip.Size], wanted: Mapping[str, Badge]
) -> list[tuple[Found, strip.LaidPage]]:
    """Return each match on the content pages, with its page laid as a strip lays it (strip.strip_layout).

    Each content page is decoded once, and only when there is a badge to search for; the chapter's width is its content
    pages' most common width.
    """
    if not wanted:
        return []
    content = strip.content_indexes(names)
    width, laid, _ = strip.strip_layout([sizes[i] for i in content])
    ids = sorted(wanted)
    found: list[tuple[Found, strip.LaidPage]] = []
    for i, lp in zip(content, laid, strict=True):
        rgb = np.asarray(strip.open_page(paths[i]))
        found.extend((_found(ids[m.badge], i, m), lp) for m in find(rgb, [wanted[k] for k in ids], width))
    return found


def search_pages(
    paths: Sequence[Path], names: Sequence[str], sizes: Sequence[strip.Size], wanted: Mapping[str, Badge]
) -> list[Found]:
    """Search a page chapter's content pages for its series' badges ({badge id: badge})."""
    return [f for f, _ in _pages(paths, names, sizes, wanted)]


def search_strip(
    paths: Sequence[Path], names: Sequence[str], sizes: Sequence[strip.Size], wanted: Mapping[str, Badge]
) -> list[StripFound]:
    """Search a strip chapter's content pages for its series' badges, each match with its rows in the strip."""
    out: list[StripFound] = []
    for f, lp in _pages(paths, names, sizes, wanted):
        _, y0, _, y1 = f["tight"]
        out.append({**f, "rows": [lp["top"] + y0 * lp["th"] // lp["h"], lp["top"] + -(-y1 * lp["th"] // lp["h"])]})
    return out
