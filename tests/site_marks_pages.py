"""Synthetic manga pages stamped with the shipped site mark (SPEC "Conversion", Site marks), for the tests.

A page is art * (1 - a * (1 - THROUGH)) + a * light: the shipped outline is a, the shipped picture gives the light. The
real stamp is a black plate, which adds no light, with white letters, which add 255 * (1 - THROUGH).
"""

from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from manga_pipeline.convert import site_marks

RATIO = 0.7  # the stamp's size over the shipped picture's: 162 px on the 500 px pages
SIZE = (500, 420)
AT = (150, 180)  # where the stamp's picture starts
PLATE, LETTER = 63, 230  # luma of the shipped picture's plate, and from where on it is a letter


class Stamped(NamedTuple):
    """A page's art, the page with its stamp, and where a lift may change it: the outline and 2 px around it."""

    art: np.ndarray
    page: np.ndarray
    covered: np.ndarray

    def save(self, path):
        """Write the stamped page as a PNG; return its path."""
        Image.fromarray(self.page).save(path)
        return path


def art(seed, size=SIZE):
    """Return a page of paper, a gray tone, a shaded area and line art, different for every seed."""
    rng = np.random.default_rng(seed)
    w, h = size
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    for _ in range(3 * h // 100):
        x, y, tone = int(rng.integers(0, w)), int(rng.integers(0, h)), int(rng.integers(60, 230))
        d.rectangle((x, y, x + 130, y + 90), fill=(tone, tone, tone))
    for _ in range(5 * h // 100):
        x, y = (int(v) for v in rng.integers(0, (w, h)))
        dx, dy = (int(v) for v in rng.integers(-90, 90, 2))
        d.line((x, y, x + dx, y + dy), fill=0, width=3)
    return np.asarray(im)


def stamp(page_art, at=AT, *, through=site_marks.THROUGH, light_add=0.0):
    """Stamp the art with the picture's corner at `at` (x, y).

    through and light_add make it another stamp.
    """
    h, w = page_art.shape[:2]
    with Image.open(site_marks.PICTURE) as p, Image.open(site_marks.OUTLINE) as o:
        picture = np.asarray(p.convert("L"), dtype=np.float32)
        outline = np.asarray(o.convert("L"), dtype=np.float32) / 255
    move = np.array([[RATIO, 0, at[0]], [0, RATIO, at[1]]], dtype=np.float64)
    light = ((picture - PLATE) / (LETTER - PLATE)).clip(0, 1) * 255 * (1 - site_marks.THROUGH)
    light = cv2.warpAffine(light, move, (w, h), borderMode=cv2.BORDER_REPLICATE)
    edge = site_marks.OUTLINE_MARGIN * RATIO
    move = np.array([[RATIO / 2, 0, at[0] - edge], [0, RATIO / 2, at[1] - edge]], dtype=np.float64)
    a = cv2.warpAffine(outline, move, (w, h))
    page = page_art * (1 - a * (1 - through))[..., None] + (a * (light + light_add))[..., None]
    return Stamped(
        page_art, np.round(page).clip(0, 255).astype(np.uint8), cv2.dilate(a, np.ones((5, 5), np.uint8)) > 0.5
    )


def stamped(n, at=AT):
    """Return n stamped pages, each of its own art, the stamp at `at` (seed 0's art hides its stamp from the search)."""
    return [stamp(art(seed), at) for seed in range(1, n + 1)]


def place(i, one, at=AT):
    """Return stamped page i ("001.png" for 0) as find gives it, the whole page the crop and the place exact."""
    return site_marks.Place(
        f"{i + 1:03d}.png",
        1.0,
        0,
        0,
        one.page,
        np.ones(one.page.shape[:2], dtype=bool),
        np.array([[RATIO, 0, at[0]], [0, RATIO, at[1]]], dtype=np.float64),
    )
