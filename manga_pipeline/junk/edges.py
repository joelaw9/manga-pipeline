"""Straight horizontal edge rows of a strip (SPEC "Junk decisions", decision commands: `junk cut --spans` edges).

A scanlator banner glued to story art is 1 span; the row where it meets the art is a straight edge across the strip's
width, while an art edge curves or slants. Per column, a row's change is the largest channel change between the means
of the 2 rows above it and the 2 rows from it on; the column peaks at the row when that change stands above its
neighbours' and above every change 2 to NEAR rows away. A row's score is the fraction of columns peaking at it or a
row next to it, so a straight edge scores high and a curve, a fade or noise does not. Measured on the 2026-12-09 hand
reviews (plan junk-cut-span-edges): the 13 boundaries there that lie on a straight edge inside a span all score 0.33
or more, 12 at the exact row.
"""

import numpy as np
from numpy.typing import NDArray
from PIL import Image

# changes are in 2x units: |(row i-2 + row i-1) - (row i + row i+1)|, int16, so no rounding
LEVEL = 4  # a column's change at a peak is more than this many levels (2 x LEVEL in 2x units)
NEAR = 8  # ... and more than MARGIN above its change at every row 2 to NEAR rows away
MARGIN = 2  # 2x units: a uint8 fade's changes differ by 1 or 2 from row to row (0..255 over 40 rows listed 3 rows at 0)
SEP = 8  # a listed row scores more than the SEP rows above it and at least the SEP rows below
MIN_SCORE = 0.3  # the hand reviews' straight-edge boundaries scored 0.33 to 1.00, their cuts through art 0.02 to 0.23
CONTEXT = 2 + NEAR  # rows a caller renders beyond the rows it asks about: their windows reach that far


def _max_shifted(out: NDArray[np.int16], a: NDArray[np.int16], k: int) -> None:
    """Set out[i] to max(out[i], a[i + k]) where i + k lies inside a, in place."""
    if k > 0:
        np.maximum(out[:-k], a[k:], out=out[:-k])
    else:
        np.maximum(out[-k:], a[:k], out=out[-k:])


def _changes(px: NDArray[np.uint8]) -> NDArray[np.int16]:
    """Return per row i and column the change across row i in 2x units; -1 where its 2-row windows leave px."""
    d = np.full(px.shape[:2], -1, np.int16)
    pair = px[:-1].astype(np.int16) + px[1:]  # pair[j]: rows j and j + 1
    d[2 : px.shape[0] - 1] = np.abs(pair[:-2] - pair[2:]).max(axis=2)
    return d


def _peaks(d: NDArray[np.int16]) -> NDArray[np.bool_]:
    """Return per row and column whether the column peaks at the row."""
    side, far = np.full_like(d, -1), np.full_like(d, -1)
    for k in (-1, 1):
        _max_shifted(side, d, k)
    for k in range(2, NEAR + 1):
        _max_shifted(far, d, -k)
        _max_shifted(far, d, k)
    return (d > 2 * LEVEL) & (d >= side) & (d > far + MARGIN)


def edge_rows(im: Image.Image, lo: int, hi: int) -> list[tuple[int, float]]:
    """Return (row, score) of each straight horizontal edge of `im` in its rows [lo, hi), in row order.

    Rows within CONTEXT of im's ends are not listed. A row is picked when its score is at least MIN_SCORE, more than
    the SEP rows above and at least the SEP rows below (rows outside [lo, hi) score 0); it is given as the row of it
    and its 2 neighbours at which the most columns peak (the upper on a tie), its score rounded to 2 places. Column
    peaks outside [lo, hi) are dropped first: an edge just outside (a span's own start) neither lists nor hides one.
    """
    px = np.asarray(im if im.mode == "RGB" else im.convert("RGB"))
    lo, hi = max(lo, CONTEXT), min(hi, px.shape[0] - CONTEXT)
    if lo >= hi:
        return []
    peaks = _peaks(_changes(px))
    peaks[:lo] = False
    peaks[hi:] = False
    exact = peaks.mean(axis=1)
    near = peaks.copy()
    near[1:] |= peaks[:-1]
    near[:-1] |= peaks[1:]
    score = np.zeros(px.shape[0])
    score[lo:hi] = near[lo:hi].mean(axis=1)
    out: list[tuple[int, float]] = []
    for i in (int(i) for i in np.flatnonzero(score >= MIN_SCORE)):
        if (
            score[max(0, i - SEP) : i].max(initial=0) >= score[i]
            or score[i + 1 : i + SEP + 1].max(initial=0) > score[i]
        ):
            continue
        row = i - 1 + int(np.argmax(exact[i - 1 : i + 2]))  # inside [lo, hi): no column peaks outside
        out.append((row, round(float(score[i]), 2)))
    return out
