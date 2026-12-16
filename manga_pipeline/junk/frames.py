"""Template frames (SPEC "Junk decisions", units): a page's outer border, shrunk, as a scanlator template page's key.

Copied from the bulk converter's optimizer/frames.py (signature and matching; its cross-series index is not ported). The
constants are frozen: the imported frame decisions were made with them.

The frame is the page shrunk to W x H RGB (BOX) keeping only the outer MARGIN_X / MARGIN_Y cells on every side. It
carries template content (`has_content`) when it is not one plain tone and at least INK_FRAC of its cells are
mid-tone or coloured. 2 frames match when the RMS of their RGB difference is <= RMS_MAX and their aspects (height /
width) are within ASPECT_TOL.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image

W, H = 48, 72  # shrunk page, cells
MARGIN_X, MARGIN_Y = 4, 6  # frame width in cells (8% of W / H)
RMS_MAX = 18  # match: RMS of the RGB difference over the frame cells
ASPECT_TOL = 0.12  # match: aspect ratios within this fraction
PLAIN_BAND = 8  # luma distance from the median counted as "the same tone"
PLAIN_FRAC = 0.85  # plain frame: at least this share of the cells within PLAIN_BAND
INK_LO, INK_HI = 40, 200  # mid-tone luma range [INK_LO, INK_HI)
INK_CHROMA = 24  # coloured cell: channel spread above this
INK_FRAC = 0.30  # template content: at least this share of mid-tone or coloured cells

_MASK = np.zeros((H, W), dtype=bool)
_MASK[:MARGIN_Y] = _MASK[-MARGIN_Y:] = True
_MASK[:, :MARGIN_X] = _MASK[:, -MARGIN_X:] = True
CELLS = int(_MASK.sum())


class Frame(NamedTuple):
    """A page's frame: its cells' RGB vector and the page's aspect."""

    vec: NDArray[np.uint8]  # CELLS * 3 (RGB per frame cell, row-major)
    aspect: float  # page height / width


def frame_of_small(small: NDArray[np.uint8], aspect: float) -> Frame:
    """Frame from an (H, W, 3) uint8 shrunk page."""
    small = np.asarray(small, dtype=np.uint8)
    if small.shape != (H, W, 3):
        msg = f"shrunk page must be {(H, W, 3)}, got {small.shape}"
        raise ValueError(msg)
    return Frame(small[_MASK].reshape(-1), float(aspect))


def frame(im: Image.Image) -> Frame:
    """Return the frame of a PIL page."""
    w, h = im.size
    return frame_of_small(np.asarray(im.convert("RGB").resize((W, H), Image.Resampling.BOX)), h / w)


def has_content(f: Frame) -> bool:
    """Return whether the frame carries template content (not one plain tone, >= INK_FRAC inked cells)."""
    cells = f.vec.reshape(-1, 3).astype(np.int16)
    lum = cells.mean(axis=1)
    if (np.abs(lum - np.median(lum)) <= PLAIN_BAND).mean() >= PLAIN_FRAC:
        return False
    inked = ((lum >= INK_LO) & (lum < INK_HI)) | ((cells.max(axis=1) - cells.min(axis=1)) > INK_CHROMA)
    return bool(inked.mean() >= INK_FRAC)


def distance(a: Frame, b: Frame) -> float:
    """RMS of the RGB difference between 2 frames (0-255 scale)."""
    d = a.vec.astype(np.float64) - b.vec.astype(np.float64)
    return float(np.sqrt((d**2).mean()))


def matches(a: Frame, b: Frame) -> bool:
    """Return whether 2 frames match: aspects within ASPECT_TOL and RGB difference RMS <= RMS_MAX."""
    return abs(a.aspect - b.aspect) <= ASPECT_TOL * max(a.aspect, b.aspect) and distance(a, b) <= RMS_MAX


# matches_many's exact form of RMS <= RMS_MAX: the sum of squared differences (an integer) <= RMS_MAX^2 * cells * 3.
# Every partial sum is an integer below 2^53, so distance's float mean is that sum / (cells * 3) correctly rounded,
# and its sqrt is <= RMS_MAX exactly when the sum is <= _SUM_MAX.
_SUM_MAX = RMS_MAX**2 * CELLS * 3
_BLOCK = 66  # values per block sum (CELLS * 3 = 48 blocks of 66)


def block_sums(vecs: NDArray[np.uint8]) -> NDArray[np.int64]:
    """Return each frame vector's block sums (_BLOCK values each), matches_many's coarse bound's input."""
    return vecs.reshape(vecs.shape[0], vecs.shape[1] // _BLOCK, _BLOCK).sum(axis=2, dtype=np.int64)


def matches_many(
    vecs: NDArray[np.uint8], sums: NDArray[np.int64], aspects: NDArray[np.float64], f: Frame
) -> NDArray[np.bool_]:
    """Return which stored frames match f (matches, row by row): 1 bool per row of vecs.

    sums: block_sums(vecs). A row is dropped first when its aspect fails, then when its block sums prove its squared
    difference over _SUM_MAX (Cauchy-Schwarz: a block's squared differences sum to at least its sum's difference
    squared over _BLOCK), then the exact integer sum decides.
    """
    out = np.abs(aspects - f.aspect) <= ASPECT_TOL * np.maximum(aspects, f.aspect)
    q = f.vec.astype(np.int64)
    pos = np.flatnonzero(out)
    coarse = ((sums[pos] - block_sums(f.vec[None, :])) ** 2).sum(axis=1)
    out[pos[coarse > _SUM_MAX * _BLOCK]] = False
    pos = np.flatnonzero(out)
    d = vecs[pos].astype(np.int64) - q
    out[pos[(d * d).sum(axis=1) > _SUM_MAX]] = False
    return out


def from_bytes(blob: bytes, aspect: float) -> Frame:
    """Frame from its stored bytes. A vector of another length was made with other geometry: ValueError."""
    vec = np.frombuffer(blob, np.uint8)
    if vec.size != CELLS * 3:
        msg = f"stored frame has {vec.size} bytes, expected {CELLS * 3} (CELLS * 3)"
        raise ValueError(msg)
    return Frame(vec, float(aspect))


def key_text(f: Frame) -> str:
    """Return the frame as a decision key: the vector in hex, '|', the aspect."""
    return f"{f.vec.tobytes().hex()}|{f.aspect!r}"


def from_key(text: str) -> Frame:
    """Return the frame a decision key (key_text) holds."""
    vec, aspect = text.split("|")
    return from_bytes(bytes.fromhex(vec), float(aspect))
