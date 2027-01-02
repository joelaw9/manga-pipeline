"""Test pages and chapters for the convert tests.

Synthetic colour and gray pages as JPEG / PNG / WebP bytes, a CBZ of them, its extraction and measurement, and a plan
of it (convert.plan.build).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from manga_pipeline import archive, config, edit, images
from manga_pipeline.convert import image, pages, plan, vship

from tests import base_cfg
from tests import pages as test_pages

NO_EDIT: edit.Edit = edit.empty_edit()
QUALITY = {"gray": 80, "colour": 80}


def colour(size=(96, 128), seed=1):
    """Draw a colour panel: a gradient and filled circles."""
    rng = np.random.default_rng(seed)
    w, h = size
    grad = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    im = Image.fromarray(
        np.dstack([np.repeat(grad, w, 1), np.full((h, w), 120, np.uint8), np.repeat(255 - grad, w, 1)]), "RGB"
    )
    d = ImageDraw.Draw(im)
    for _ in range(4):
        x, y = rng.integers(0, w), rng.integers(0, h)
        d.ellipse((x, y, x + 20, y + 20), fill=tuple(int(c) for c in rng.integers(0, 255, 3)))
    return im


def gray(size=(96, 128), seed=2):
    """Draw a gray page: paper, strokes, a frame."""
    rng = np.random.default_rng(seed)
    im = Image.new("L", size, 255)
    d = ImageDraw.Draw(im)
    w, h = size
    for _ in range(10):
        x, y = rng.integers(0, w), rng.integers(0, h)
        d.line((x, y, x + 20, y + 30), fill=0, width=2)
    d.rectangle((2, 2, w - 3, h - 3), outline=0, width=2)
    return im


def encoded(im, fmt, **opts):
    """Return im saved in format `fmt` with Pillow's save options `opts`, as bytes."""
    return test_pages.encode(im, fmt, **opts)


def jpeg(im, quality=92):
    """Return im as JPEG bytes at `quality`, converted to RGB unless its mode is L, RGB or CMYK."""
    return test_pages.jpeg(im.convert("RGB") if im.mode not in ("L", "RGB", "CMYK") else im, quality=quality)


def png(im):
    """Return im as PNG bytes."""
    return test_pages.png(im)


def webp(im, *, lossless=False):
    """Return im as WebP bytes: lossless, or lossy at quality 80."""
    return test_pages.webp(im, lossless=lossless)


class Chapter:
    """A CBZ of members, extracted into x/ and measured, with its folders under root."""

    def __init__(self, root, members):
        """Write the CBZ of `members` under root, extract it into x/ and measure its pages."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cbz = self.root / "chapter.cbz"
        archive.write(self.cbz, members)
        self.x = self.root / "x"
        self.files, _, problems = pages.extract_members(self.cbz, self.x)
        assert not problems, problems
        self.measured = images.measure_pages(self.cbz)
        self.out, self.work, self.rendered_dir = self.root / "out", self.root / "work", self.root / "render"

    def plan(self, edit=None, layout="pages", page_aspect=None, quality=QUALITY):
        """Build the chapter's plan (no edit by default) for the series layout, at `quality`, with its routes."""
        p = plan.build(
            "test chapter",
            zip(self.measured, self.files, strict=True),
            edit or NO_EDIT,
            plan.SeriesLayout(layout, page_aspect),
            each=map,
        )
        p.quality = dict(quality)
        return plan.routes(p)

    def run(self, chapter_plan, *, inpainter=None):
        """Execute `chapter_plan` on the extracted pages, without a cover; return image.process_chapter's record."""
        avif_first = chapter_plan.outcomes.avif is not None
        painted = (
            image.paint_pages(
                chapter_plan,
                self.x,
                self.root / "painted",
                inpainter=inpainter,
                each=lambda fn, names: image.on_pages(fn, names, workers=base_cfg()["convert"]["page_threads"]),
            )
            if avif_first
            else {}
        )
        src = image.sources(chapter_plan, self.x, painted, self.root / "sources")
        rendered = image.render(chapter_plan, src, self.rendered_dir, runs=1, each=map) if chapter_plan.render else []
        with ThreadPoolExecutor(2) as pool:
            return image.process_chapter(
                image.PageFiles.of(self.x, rendered),
                self.out,
                work_dir=self.work,
                encoder=image.Encoder(pool, scorer(), tool_paths()),
                chapter_plan=chapter_plan,
            )


def tool_paths():
    """Return the test config's paths of avifenc, jpegtran and oxipng, by tool name."""
    return {name: str(config.abs_path(base_cfg()["tools"][name])) for name in ("avifenc", "jpegtran", "oxipng")}


def scorer():
    """Return a vship.Scorer of the test config's vship tool."""
    cfg = base_cfg()
    return vship.Scorer(cfg["tools"]["vship"], gpu=cfg["convert"]["gpu"], threads=cfg["convert"]["score_threads"])
