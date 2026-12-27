"""Lift a scanlator site's half-transparent stamp off a chapter's pages (SPEC "Conversion", Site marks).

Inside a stamp the page shows art * THROUGH + the stamp's own light. THROUGH is a constant of the stamp; its light is
estimated from the chapter's own stamps (at least MIN_GROUP of 1 size, alike on the pixel grid), so what the site's
resizing and the file's compression did to it is in the estimate. The art is then (page - light) / THROUGH.

find() searches 1 page, solve() turns a chapter's finds into lifts, lift() applies 1. Pure but for the page files find()
reads and the 2 pictures beside this module:
- thunder.png: the stamp "READ THIS SERIES ON: EN-THUNDERSCANS.COM" in luma, the median of its finds in the library.
- thunder-outline.png: its shape at twice that size, with OUTLINE_MARGIN px around it.
Both were measured on published chapters (plan site-marks-lift; agent-workspace/site-marks:
b1_shape.py, b2_pictures.py).
Every number below was fixed by those measurements.
"""

import functools
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import images

type Gray = NDArray[np.float32]
type Mask = NDArray[np.bool_]
type Rgb = NDArray[np.uint8]
type Point = NDArray[np.float64]  # (x, y)

PICTURE = Path(__file__).with_name("thunder.png")
OUTLINE = Path(__file__).with_name("thunder-outline.png")
OUTLINE_MARGIN = 14
THROUGH = 0.297  # the share of the art the stamp lets through (.290-.298 in the 9 files measured)

# find
WIDTHS = tuple(0.15 * 1.05**k for k in range(18))  # the stamp's width over the page's
WINDOW, WINDOW_STEP, WINDOW_REST = 3400, 3000, 400  # px: a tall page is searched in windows that overlap
PEAKS, PLACES = 3, 4  # the places read per width, and kept per window
REFIT_SIZE = (0.85, 1.18)  # a refit changes the size by this much at most: a stamp is where it was found
COARSE_MIN = 0.3  # a place under this at half size is not refitted
MIN_ROWS = 6  # px: the stamp at half size is at least this high
SCORE_MIN = 0.60  # correlation of the visible part (nothing measured lay between .52 and .79)
VISIBLE_MIN = 0.35  # the share of the stamp on the page
SAME_PLACE = 40  # px: finds nearer than this are 1 stamp
CROP_MARGIN = 60  # px kept around a find

# solve
MARGIN = 22  # px around the stamp in the working box
SAME_SIZE = 0.006
START_GROUP, MIN_GROUP = 5, 7  # a group is started from 5 stamps, and lifted when it ends with 7
ON_GRID, ALIKE = 0.08, 0.05  # px: a place this near a whole pixel is on it; fractions this near are alike
SETTLED = 0.03  # px
TURNS, ROUNDS = 5, 6  # of light and places in turn, and of the light within 1 turn
FINEST = 0.003  # px: the search for a place ends at this step (0.01 put 1 stamp on the wrong side of ON_GRID)
AROUND = [np.array([x, y], dtype=np.float64) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]
REACH = 1.6  # px a place may move in 1 round
EDGE = 25  # luma step that makes an edge of the stamp
BRIGHT, BRIGHT_SEEN = 235, 3  # luma of art bright enough to read the rim from, and the stamps that must show it
RIM = np.ones((5, 5), np.uint8)  # the rim: 2 px each side of the outline, where the stamp's edge fades
PLATE, LETTER = 63, 230  # luma of the picture's black plate, which adds no light, and of its white letters
DIM, LIT = 170, 10  # luma: a letter's light (255 * (1 - THROUGH) = 179) is at least DIM, the plate's at most LIT
TOO_LIT = 190  # luma: the letters' median light is at most this (175-181 in 18 real groups), else the stamp is opaque
WRONG_MAX = 0.02  # the share of the letters or of the plate with another light (at most .012 in 18 real groups)
KNOWN_MIN = 40  # px of letters, and of plate, to tell by
PLACE_OFF = 0.25  # px a found place may be off: only what is letter, or plate, at each corner of that counts
FAR_OUT = 30  # levels outside 0-255 that make a lifted pixel out of range
GROUP_OUT_MAX, MARK_OUT_MAX = 0.10, 0.15  # the share out of range of a group's median stamp, and of 1 stamp
UNTOUCHED = 0.985  # a pixel letting more than this through is not lifted
NOISE = 45.0  # levels: the size of the compression noise once lifted
_WORST = 1e3  # the cost of a place out of reach
_K3 = np.ones((3, 3), np.uint8)
_K7 = np.ones((7, 7), np.uint8)


@dataclass(frozen=True, eq=False)
class Place:
    """A stamp found on a page: the page around it (gray where the crop leaves the page) and where it lies."""

    page: str
    score: float
    x: int  # the crop's corner on the page
    y: int
    crop: Rgb
    on_page: Mask
    affine: NDArray[np.float64]  # 2x3: the picture's pixels -> the crop's


@dataclass(frozen=True, eq=False)
class Lift:
    """A stamp to take off a page, in a box at (x, y): its light and the share it lets through, per pixel."""

    page: str
    x: int
    y: int
    light: Gray
    through: Gray

    def box(self) -> images.Box:
        """Return the box (x0, y0, x1, y1) around the pixels the stamp covers."""
        ys, xs = np.nonzero(self.through < UNTOUCHED)
        return (
            self.x + int(xs.min()),
            self.y + int(ys.min()),
            self.x + int(xs.max()) + 1,
            self.y + int(ys.max()) + 1,
        )


class Solution(NamedTuple):
    """A chapter's lifts, and the page of each stamp left as it is."""

    lifts: list[Lift]
    left: list[str]


# ---------------------------------------------------------------- the pictures


class Stamp(NamedTuple):
    """The search picture and the outline."""

    picture: Gray
    outline: Mask  # at twice the picture's size, OUTLINE_MARGIN around it


def read_stamp(picture_file: Path, outline_file: Path) -> Stamp:
    """Return a stamp's pictures. OSError names files that cannot be read, ValueError 2 that do not fit."""
    try:
        with Image.open(picture_file) as p, Image.open(outline_file) as o:
            picture = np.asarray(p.convert("L"), dtype=np.float32)
            outline = np.asarray(o.convert("L"), dtype=np.float32) > 0
    except OSError as e:
        msg = f"site mark pictures {picture_file} and {outline_file} cannot be read: {e}"
        raise OSError(msg) from e
    want = tuple(2 * (n + 2 * OUTLINE_MARGIN) for n in picture.shape)
    if outline.shape != want:
        msg = f"site mark picture {outline_file} is {outline.shape}, {picture_file} needs {want}"
        raise ValueError(msg)
    return Stamp(picture, outline)


@functools.cache
def _stamp() -> Stamp:
    """Return the shipped stamp, read once per process."""
    return read_stamp(PICTURE, OUTLINE)


def _luma(rgb: Rgb) -> Gray:
    return np.asarray(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY), dtype=np.float32)


# ---------------------------------------------------------------- find: 1 page, in a page worker


class _Candidate(NamedTuple):
    score: float
    x: int
    y: int
    ratio: float  # the stamp's size over the picture's


class _Fit(NamedTuple):
    score: float
    affine: NDArray[np.float64]


def find(path: Path) -> list[Place]:
    """Return the stamps on the page file, best first: at SCORE_MIN, with VISIBLE_MIN of each on the page."""
    cv2.setNumThreads(1)  # a page worker's core is its own
    im, _ = images.open_image(path)
    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    page = _luma(rgb)
    fits: list[_Fit] = []
    for top in range(0, max(1, page.shape[0] - WINDOW_REST), WINDOW_STEP):
        for fit in _search(page[top : top + WINDOW]):
            fit.affine[1, 2] += top
            fits.append(fit)
    kept: list[_Fit] = []
    for fit in sorted(fits, key=lambda f: -f.score):
        if all(np.hypot(*(fit.affine[:, 2] - k.affine[:, 2])) >= SAME_PLACE for k in kept):
            kept.append(fit)
    return [_cut(path.name, rgb, fit) for fit in kept]


def _candidates(half: Gray, page_width: int, picture: Gray) -> list[_Candidate]:
    """Return the PLACES best places on the half-size page over all widths, none on another."""
    mh, mw = picture.shape
    found: list[_Candidate] = []
    for width in WIDTHS:
        ratio = width * page_width / mw
        w, h = round(mw * ratio / 2), round(mh * ratio / 2)
        if w >= half.shape[1] or h >= half.shape[0] or h < MIN_ROWS:
            continue
        small = cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA)
        corr = np.nan_to_num(
            cv2.matchTemplate(half, small, cv2.TM_CCOEFF_NORMED), copy=True, nan=-1.0, posinf=-1.0, neginf=-1.0
        )
        for _ in range(PEAKS):
            _, best, _, (x, y) = cv2.minMaxLoc(corr)
            found.append(_Candidate(best, x * 2, y * 2, ratio))
            corr[max(0, y - h // 2) : y + h // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1] = -1
    found.sort(reverse=True)
    kept: list[_Candidate] = []
    for c in found:
        if all(abs(c.x - k.x) > 0.3 * mw * k.ratio or abs(c.y - k.y) > 0.5 * mh * k.ratio for k in kept):
            kept.append(c)
        if len(kept) == PLACES:
            break
    return kept


def _search(window: Gray) -> list[_Fit]:
    """Return the stamps in 1 window of a page: searched at half size, each place refitted at full size.

    The window is padded, so a stamp the page's edge cuts is found too and scored on its visible part.
    """
    picture = _stamp().picture
    height, width = window.shape
    pad = int(0.4 * max(WIDTHS) * width)
    padded = np.asarray(cv2.copyMakeBorder(window, pad, pad, pad, pad, cv2.BORDER_REPLICATE), dtype=np.float32)
    on_page = np.zeros(padded.shape, np.uint8)
    on_page[pad : pad + height, pad : pad + width] = 1
    half = np.asarray(cv2.resize(padded, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), dtype=np.float32)
    fits: list[_Fit] = []
    for c in _candidates(half, width, picture):
        fit = _refit(padded, on_page, picture, c) if c.score >= COARSE_MIN else None
        if fit is not None:
            fit.affine[:, 2] -= pad
            fits.append(fit)
    return fits


def _refit(padded: Gray, on_page: NDArray[np.uint8], picture: Gray, c: _Candidate) -> _Fit | None:
    """Return the place fitted at full size with its score, or None when it is no stamp."""
    mh, mw = picture.shape
    around = int(0.12 * mw * c.ratio) + 8
    left, top = max(0, c.x - around), max(0, c.y - around)
    cut = (
        slice(top, top + int(mh * c.ratio) + 2 * around),
        slice(left, left + int(mw * c.ratio) + 2 * around),
    )
    start = np.array([[c.ratio, 0, c.x - left], [0, c.ratio, c.y - top]], dtype=np.float32)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
    try:
        _, fitted = cv2.findTransformECC(picture, padded[cut], start, cv2.MOTION_AFFINE, stop, on_page[cut], 3)
    except cv2.error:  # it does not converge where there is no stamp
        return None
    affine = np.asarray(fitted, dtype=np.float64)
    affine[:, 2] += (left, top)
    size = float(np.hypot(*affine[:, 0]))
    if (
        not REFIT_SIZE[0] < size / c.ratio < REFIT_SIZE[1] or abs(affine[0, 1]) >= 0.05 * size + 0.02
    ):  # a stamp never leans
        return None
    back = cv2.WARP_INVERSE_MAP
    seen = cv2.warpAffine(padded, affine, (mw, mh), flags=cv2.INTER_LINEAR | back)
    visible = cv2.warpAffine(on_page, affine, (mw, mh), flags=cv2.INTER_NEAREST | back) > 0
    if visible.mean() < VISIBLE_MIN:
        return None
    score = _correlation(np.asarray(seen, dtype=np.float32)[visible], picture[visible])
    return _Fit(score, affine) if score >= SCORE_MIN else None


def _correlation(a: Gray, b: Gray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def _cut(page: str, rgb: Rgb, fit: _Fit) -> Place:
    """Return the find with the page around it, CROP_MARGIN px on every side."""
    mh, mw = _stamp().picture.shape
    corners = fit.affine[:, :2] @ np.array([[0, mw, 0, mw], [0, 0, mh, mh]]) + fit.affine[:, 2:]
    x0, y0 = (int(v) - CROP_MARGIN for v in np.floor(corners.min(axis=1)))
    x1, y1 = (int(v) + CROP_MARGIN for v in np.ceil(corners.max(axis=1)))
    height, width = rgb.shape[:2]
    crop = np.full((y1 - y0, x1 - x0, 3), 128, np.uint8)
    on_page = np.zeros(crop.shape[:2], dtype=bool)
    top, bottom, left, right = max(0, y0), min(height, y1), max(0, x0), min(width, x1)
    inside = (slice(top - y0, bottom - y0), slice(left - x0, right - x0))
    crop[inside] = rgb[top:bottom, left:right]
    on_page[inside] = True
    affine = fit.affine.copy()
    affine[:, 2] -= (x0, y0)
    return Place(page, fit.score, x0, y0, crop, on_page, affine)


# ---------------------------------------------------------------- solve: 1 chapter's stamps


@dataclass(eq=False)
class _Size:
    """The stamps of 1 size, each in a working box of the same shape whose corner is on a whole pixel of its page."""

    places: list[Place]
    corners: list[tuple[int, int]]  # the box's corner in the place's crop
    lumas: list[Gray]
    on_page: list[Mask]
    outline: Mask
    ratio: float  # the stamp's size over the picture's
    at: Point = field(init=False)  # n x 2: where each stamp lies in its box, off the size's common place

    def __post_init__(self) -> None:
        """Start with every stamp where its find put it."""
        self.at = np.zeros((len(self.places), 2))


@dataclass(eq=False)
class _Group:
    """Stamps of a size alike on the pixel grid: their indexes in it, each one's whole-pixel place, their light."""

    members: list[int]
    at: Point
    light: Gray


def solve(places: Sequence[Place]) -> Solution:
    """Return the chapter's lifts and the stamps left: those of no group of MIN_GROUP, or out of range once lifted."""
    cv2.setNumThreads(1)
    lifts: list[Lift] = []
    left: list[str] = []
    rest = list(places)
    while rest:
        same, rest, ratio = _one_size(rest)
        if len(same) < MIN_GROUP:
            left += [p.page for p in same]
            continue
        size = _boxes(same, ratio)
        groups, spare = _groups(size)
        left += [same[i].page for i in spare]
        for group in groups:
            for i, lifted in zip(group.members, _group_lifts(size, group), strict=True):
                if lifted is None:
                    left.append(same[i].page)
                else:
                    lifts.append(lifted)
    return Solution(lifts, left)


def _one_size(places: Sequence[Place]) -> tuple[list[Place], list[Place], float]:
    """Return the stamps of the commonest size, the others, and that size over the picture's."""
    sizes = np.array([np.hypot(*p.affine[:, 0]) for p in places])
    alike = [int((np.abs(sizes / s - 1) < SAME_SIZE).sum()) for s in sizes]
    ratio = sizes[int(np.argmax(alike))]
    ratio = float(np.median(sizes[np.abs(sizes / ratio - 1) < SAME_SIZE]))
    same = np.abs(sizes / ratio - 1) < SAME_SIZE
    return (
        [p for p, s in zip(places, same, strict=True) if s],
        [p for p, s in zip(places, same, strict=True) if not s],
        ratio,
    )


def _boxes(places: list[Place], ratio: float) -> _Size:
    stamp = _stamp()
    mh, mw = stamp.picture.shape
    w, h = int(mw * ratio) + 2 * MARGIN, int(mh * ratio) + 2 * MARGIN
    corners = [
        (round(float(p.affine[0, 2])) - MARGIN, round(float(p.affine[1, 2])) - MARGIN) for p in places
    ]  # round() and np.round both take a half to the even number
    boxes = [(slice(y, y + h), slice(x, x + w)) for x, y in corners]
    # the outline has 1 px of zeros added around it, so its shape closes at its own edge
    offset = MARGIN - OUTLINE_MARGIN * ratio - ratio / 2
    fit = np.array([[ratio / 2, 0, offset], [0, ratio / 2, offset]], dtype=np.float32)
    shape = np.pad(stamp.outline, 1).astype(np.float32)
    outline = cv2.warpAffine(shape, fit, (w, h), flags=cv2.INTER_LINEAR) * 2 > 1
    return _Size(
        places,
        corners,
        [_luma(p.crop)[box] for p, box in zip(places, boxes, strict=True)],
        [p.on_page[box] for p, box in zip(places, boxes, strict=True)],
        np.asarray(outline, dtype=bool),
        ratio,
    )


def _smooth(art: Gray) -> Gray:
    return np.asarray(cv2.GaussianBlur(cv2.medianBlur(art, 5), (0, 0), 1.2), dtype=np.float32)


def _spread(art: Gray) -> Gray:
    """Return the local variance."""
    squares = cv2.GaussianBlur(art * art, (0, 0), 2)
    return np.asarray(squares - cv2.GaussianBlur(art, (0, 0), 2) ** 2, dtype=np.float32).clip(0)


def _shift(a: Gray, at: Point, *, back: bool = False) -> Gray:
    """Return a moved by at (x, y), or moved back by it."""
    h, w = a.shape
    move = np.array([[1, 0, at[0]], [0, 1, at[1]]], dtype=np.float64)
    flags = cv2.INTER_CUBIC | (cv2.WARP_INVERSE_MAP if back else 0)
    return np.asarray(cv2.warpAffine(a, move, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE), dtype=np.float32)


def _weighted_median(values: Gray, weights: Gray) -> Gray:
    """Return the weighted median over the first axis."""
    order = np.argsort(values, axis=0)
    share = np.cumsum(np.take_along_axis(weights, order, 0), axis=0)
    middle = (share >= share[-1] / 2).argmax(axis=0)
    return np.take_along_axis(np.take_along_axis(values, order, 0), middle[None], 0)[0]


def _estimate(size: _Size, members: Sequence[int], at: Point) -> Gray:
    """Return the stamp's light from the members, each at its place.

    Each page gives page - THROUGH * its own lifted, smoothed art; the median over the pages, flat art counting most,
    is the next round's light.
    """
    pages = [_shift(size.lumas[i], at[i], back=True) for i in members]
    usable = [
        cv2.erode(size.on_page[i].astype(np.uint8), _K3, borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0
        for i in members
    ]
    light = np.percentile(np.where(np.stack(usable), np.stack(pages), 0), 85, axis=0) - 255 * THROUGH
    light = np.asarray(light.clip(0, 255 * (1 - THROUGH)), dtype=np.float32)
    for _ in range(ROUNDS):
        lights: list[Gray] = []
        weights: list[Gray] = []
        for page, ok in zip(pages, usable, strict=True):
            seen = np.where(size.outline, (page - light) / THROUGH, page).clip(0, 255)
            art = _smooth(np.asarray(seen, dtype=np.float32))
            lights.append((page - THROUGH * art).astype(np.float32))
            weights.append((ok / (1 + _spread(art) / 60) + 1e-6).astype(np.float32))
        light = _weighted_median(np.stack(lights), np.stack(weights)).clip(0, 255)
    return light


def _edges(light: Gray, outline: Mask) -> Mask:
    """Return the pixels at the edges of the stamp's own light (its letters), inside its outline."""
    steep = cv2.morphologyEx(light, cv2.MORPH_GRADIENT, _K3) > EDGE
    inside = cv2.erode(outline.astype(np.uint8), _K3) > 0
    return np.asarray(cv2.dilate((steep & inside).astype(np.uint8), _K3) > 0, dtype=bool)


def _place(page: Gray, edges: Mask, light: Gray, start: Point) -> Point:
    """Return where the stamp lies: the place that leaves the least step in the art at the stamp's edges.

    edges: _edges on the page. None there: start.
    """
    at_edge = edges[:-1, :-1]
    if not at_edge.any():
        return start

    def cost(at: Point) -> float:
        if np.abs(at - start).max() > REACH:
            return _WORST
        art = ((page - _shift(light, at)) / THROUGH).clip(-40, 295)
        across = np.abs(np.diff(art, axis=1))[:-1][at_edge].mean()
        down = np.abs(np.diff(art, axis=0))[:, :-1][at_edge].mean()
        return float(across + down)

    steps = np.arange(-1.5, 1.51, 0.5)
    first = min((start + np.array([x, y]) for x in steps for y in steps), key=lambda at: (cost(at), *at.tolist()))
    at, best, step = first, cost(first), 0.25
    while step > FINEST:  # the best of the 8 places a step away, else half the step
        value, place = min(((cost(at + step * way), at + step * way) for way in AROUND), key=lambda found: found[0])
        if value < best:
            at, best = place, value
        else:
            step /= 2
    return at


def _whole(at: Point) -> Point:
    """Return the nearest whole pixels."""
    return np.asarray(np.round(at), dtype=np.float64)


def _settle(size: _Size, members: Sequence[int], start: Point) -> Point:
    """Return every stamp's place, the members' settled: the light and the places in turn, near-whole places snapped."""
    at = start.copy()
    rows = np.array(members)
    for turn in range(TURNS):
        light = _estimate(size, members, at)
        edges = _edges(light, size.outline)
        new = np.array([_place(size.lumas[i], edges & size.on_page[i], light, at[i]) for i in members])
        new -= np.quantile(new, 0.5, axis=0, method="lower")  # a stamp's own place: between 2 it could be half a pixel
        whole = _whole(new)
        snaps = (np.abs(new - whole) < ON_GRID).all(axis=1)
        new[snaps] = whole[snaps]
        still = np.abs(new - at[rows]).max() < SETTLED
        at[rows] = new
        if turn and still:
            break
    return at


def _groups(size: _Size) -> tuple[list[_Group], list[int]]:
    """Return the size's groups of stamps alike on the pixel grid (at least MIN_GROUP each), and the stamps in none.

    2 at most: those on whole pixels, and the most that share another fraction of one. Pixels are never resampled.
    """
    everyone = list(range(len(size.places)))
    at = _settle(size, everyone, size.at)
    near = _whole(at)
    off: Point = at - near
    whole = [i for i in everyone if not off[i].any()]
    rest = [i for i in everyone if i not in whole]

    def apart(i: int, j: int) -> Point:
        """Return how far j's fraction lies from i's: +.49 and -.49 are .02 apart."""
        return (off[j] - off[i] + 0.5) % 1 - 0.5

    alike = [[j for j in rest if np.abs(apart(i, j)).max() < ALIKE] for i in rest]
    between = max(alike, key=len) if alike else rest
    groups: list[_Group] = []
    if len(whole) >= START_GROUP:
        groups.append(_grouped(size, whole, at))
    if len(between) >= START_GROUP:
        first = between[0]
        common: Point = off[first] + np.array([apart(first, j) for j in between], dtype=np.float64).mean(axis=0)
        groups.append(_grouped(size, between, _whole(at - common)))
    spare = [i for i in everyone if not any(i in g.members for g in groups)]
    joined: list[_Group] = []
    for i in list(spare):  # the clean light of a group may show that a leftover stands on whole pixels after all
        for g in groups:
            edges = _edges(g.light, size.outline) & size.on_page[i]
            place = _place(size.lumas[i], edges, g.light, near[i])
            if np.abs(place - _whole(place)).max() < ON_GRID:
                g.members.append(i)
                g.at[i] = _whole(place)
                spare.remove(i)
                joined.append(g)
                break
    for g in [g for g in groups if len(g.members) < MIN_GROUP]:
        spare += g.members
        groups.remove(g)
    for g in groups:
        if g in joined:
            g.light = _estimate(size, g.members, g.at)
    return groups, spare


def _grouped(size: _Size, members: list[int], start: Point) -> _Group:
    at = _settle(size, members, start)
    return _Group(list(members), at, _estimate(size, members, at))


def _light_is_right(size: _Size, group: _Group) -> bool:
    """Tell whether the light is the shipped picture's: strong at the letters, none on the plate, within 1 px.

    Where no page has white art under a letter, or every page has the same edge under the stamp, that art is in the
    light, and the lifted art is wrong, all inside 0-255.
    """
    on_page = np.any([cv2.erode(size.on_page[i].astype(np.uint8), _K3) > 0 for i in group.members], axis=0)
    known = ((_stamp().picture.astype(np.float32) - PLATE) / (LETTER - PLATE)).clip(0, 1) * 255 * (1 - THROUGH)
    x, y = np.median([size.places[i].affine[:, 2] - size.corners[i] - group.at[i] for i in group.members], axis=0)
    h, w = size.outline.shape
    fits = [
        np.array([[size.ratio, 0, x + dx], [0, size.ratio, y + dy]], dtype=np.float64)
        for dx in (-PLACE_OFF, PLACE_OFF)
        for dy in (-PLACE_OFF, PLACE_OFF)
    ]
    placed = np.stack([cv2.warpAffine(known, fit, (w, h), flags=cv2.INTER_LINEAR) for fit in fits])
    letters = (placed.min(axis=0) >= DIM) & size.outline & on_page
    plate = (cv2.dilate(placed.max(axis=0), _K3) < LIT) & (cv2.erode(size.outline.astype(np.uint8), RIM) > 0) & on_page
    if min(letters.sum(), plate.sum()) < KNOWN_MIN:
        return False
    dim = (cv2.dilate(group.light, _K3)[letters] < DIM).mean()
    lit = (cv2.erode(group.light, _K3)[plate] > LIT).mean()
    return bool(max(dim, lit) <= WRONG_MAX and np.median(group.light[letters]) <= TOO_LIT)


def _through(size: _Size, group: _Group) -> tuple[Gray, Mask]:
    """Return the share let through per pixel, and the rim, where the stamp's edge fades and adds no light.

    On the rim it is what bright art shows there: the median over the members whose art is bright on both sides, at
    least 3 of them.
    """
    outline = size.outline.astype(np.uint8)
    core = cv2.erode(outline, _K3) > 0
    rim = (cv2.dilate(outline, RIM) - cv2.erode(outline, RIM)) > 0
    seen: list[Gray] = []
    for i in group.members:
        page = _shift(size.lumas[i], group.at[i], back=True)
        bright_out = cv2.dilate(np.where(size.outline, 0, page).astype(np.float32), _K7) > BRIGHT
        bright_in = cv2.dilate(np.where(core, page, 0).astype(np.float32), _K7) > 225 * THROUGH
        seen.append(np.where(bright_out & bright_in & size.on_page[i], page, np.nan).astype(np.float32))
    shown = np.stack(seen)
    known = rim & (np.isfinite(shown).sum(axis=0) >= BRIGHT_SEEN)
    through = np.where(size.outline, THROUGH, 1).astype(np.float32)
    if known.any():
        through[known] = (np.nanmedian(shown[:, known], axis=0) / 255).clip(THROUGH * 0.7, 1)
    return through, np.asarray(rim, dtype=bool)


def _group_lifts(size: _Size, group: _Group) -> list[Lift | None]:
    """Return each member's lift, None for one left.

    Every one is left when the group's light is not the stamp's, when fewer than MIN_GROUP show any letter, and when the
    group's median is out of range too much.
    """
    if not _light_is_right(size, group):
        return [None] * len(group.members)
    through, rim = _through(size, group)
    light = np.where(rim | ~size.outline, 0, group.light).astype(np.float32)
    edges = _edges(group.light, size.outline)
    lifts: list[Lift] = []
    out: list[float] = []
    for i in group.members:
        place, (x, y), at = size.places[i], size.corners[i], group.at[i]
        one = Lift(place.page, place.x + x, place.y + y, _shift(light, at), _shift(through, at).clip(THROUGH * 0.4, 1))
        lifts.append(one)
        h, w = light.shape
        out.append(
            _out_of_range(place.crop[y : y + h, x : x + w], one, size.on_page[i])
            if (edges & size.on_page[i]).any()
            else 1.0
        )
    lettered = sum(bool((edges & size.on_page[i]).any()) for i in group.members)
    if lettered < MIN_GROUP or np.median(out) > GROUP_OUT_MAX:
        return [None] * len(lifts)
    return [one if share <= MARK_OUT_MAX else None for one, share in zip(lifts, out, strict=True)]


def _art(rgb: Rgb, one: Lift, covered: Mask) -> Gray:
    """Return the box's pixels, unclipped, with the stamp off where it covers them."""
    page = rgb.astype(np.float32)
    lifted = (page - one.light[..., None]) / one.through[..., None]
    return np.where(covered[..., None], lifted, page).astype(np.float32)


def _out_of_range(rgb: Rgb, one: Lift, on_page: Mask) -> float:
    """Return the share of the lifted values more than FAR_OUT outside 0-255 (1.0 when nothing is covered)."""
    covered = (one.through < UNTOUCHED) & on_page
    values = _art(rgb, one, covered)[covered]
    return float(((values < -FAR_OUT) | (values > 255 + FAR_OUT)).mean()) if values.size else 1.0


# ---------------------------------------------------------------- lift: 1 stamp off 1 page


def lift(rgb: Rgb, one: Lift) -> Rgb:
    """Return the page with the stamp off; no pixel it does not cover changes.

    Lifting multiplies the file's compression noise by 1 / THROUGH: steps of that size are evened out before the values
    are clamped, so white stays white. Line art and screentone are far stronger steps.
    """
    height, width = rgb.shape[:2]
    h, w = one.light.shape
    top, bottom, left, right = max(0, one.y), min(height, one.y + h), max(0, one.x), min(width, one.x + w)
    box = (slice(top - one.y, bottom - one.y), slice(left - one.x, right - one.x))
    here = Lift(one.page, left, top, one.light[box], one.through[box])
    area = rgb[top:bottom, left:right]
    covered = here.through < UNTOUCHED
    art = _art(area, here, covered)
    even = np.asarray(cv2.bilateralFilter(art, 5, NOISE, 1.6), dtype=np.float32)
    out = rgb.copy()
    out[top:bottom, left:right] = np.where(covered[..., None], np.round(even).clip(0, 255), area).astype(np.uint8)
    return out
