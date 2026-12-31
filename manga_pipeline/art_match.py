"""How much of a download's art a published copy holds (SPEC "Library copies", the same art).

A copy's pages are laid out as 1 narrow grey strip, so how a source slices or scales them does not matter; other
side margins, or spreads cut into single pages, change the art's scale and lower the match. Windows of the download's
strip are searched in the published one. Pure: page bytes in, a number out; no config, archive or
database.
"""

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import images

WIDTH = 64  # a strip's width in px
BLUR = 3.0  # sigma of the blur taken off a strip: shading goes, lines stay
WINDOWS = 36  # windows of the download's strip; with 12 the score depends on where they fall
WINDOW = 64  # rows of a window
PLACES = (0.1, 0.3, 0.5, 0.7, 0.9)  # a window's places within its share of the strip: the most detailed is taken
EDGE = 4  # px left off a window's sides: the copies' margins differ
DETAIL = 2.0  # standard deviation below which a window holds no detail


def _grey(data: bytes) -> NDArray[np.uint8]:
    """Return a page as grey rows WIDTH px wide, at least 1."""
    grey = cv2.cvtColor(images.open_rgb(data), cv2.COLOR_RGB2GRAY)
    height, width = grey.shape[:2]
    size = (WIDTH, max(1, round(height * WIDTH / width)))
    return np.asarray(cv2.resize(grey, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)


def strip(pages: Sequence[bytes]) -> NDArray[np.float32]:
    """Return the pages, in reading order, as 1 grey strip WIDTH px wide less its own blur.

    ValueError for no pages; images.DECODE_ERRORS for a page that cannot be decoded.
    """
    if not pages:
        msg = "no pages to lay out"
        raise ValueError(msg)
    Image.init()  # Pillow registers its plugins once, before the threads use them
    with ThreadPoolExecutor(min(images.MEASURE_WORKERS, os.cpu_count() or 1)) as pool:
        rows = np.vstack(list(pool.map(_grey, pages))).astype(np.float32)
    return np.asarray(rows - cv2.GaussianBlur(rows, (0, 0), BLUR), dtype=np.float32)


def match(ours: NDArray[np.float32], theirs: NDArray[np.float32]) -> float | None:
    """Return the median of the best correlations of ours' windows in theirs (strips), at most 1.

    None when they cannot be compared: ours under 2 windows long, theirs under 1, or fewer than half the windows with
    detail.
    """
    if len(ours) < 2 * WINDOW or len(theirs) < WINDOW:
        return None
    share = (len(ours) - WINDOW) / WINDOWS
    found: list[float] = []
    for i in range(WINDOWS):
        starts = [int(share * (i + place)) for place in PLACES]
        window = max((ours[s : s + WINDOW] for s in starts), key=lambda w: float(w.std()))[:, EDGE:-EDGE]
        if window.std() >= DETAIL:
            found.append(cv2.minMaxLoc(cv2.matchTemplate(theirs, window, cv2.TM_CCOEFF_NORMED))[1])
    return float(np.median(found)) if len(found) >= WINDOWS / 2 else None
