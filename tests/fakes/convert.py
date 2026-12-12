"""Fakes of the convert stage's outside world (SPEC "Tests": offline, no GPU): the 3 image tools and the scorer.

fake_run stands in for convert.tools.run and does each tool's job with Pillow, so the files it writes are real images
of the right format: avifenc writes an AVIF of the feed (gray for --yuv 400), jpegtran and oxipng copy their input
(lossless by definition). Every call is appended to CALLS as (tool name, args), and each avifenc output's quality is
recorded in QUALITIES (read with quality_of).

install also runs the page workers as threads (convert.image.pool), so the fake tools reach them.

FakeScorer stands in for convert.vship.Scorer. Its score comes from SCORE(ref path, avif path), by default 90; a test
sets its own, e.g. reading the quality with quality_of(dec).

install(setattr) puts both in place and makes the tool files the config names, for a test (monkeypatch.setattr) or a
process run as a world (tests/world_run.py).
"""

import pickle
import shutil
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar

from PIL import Image

from manga_pipeline import config, fleet, images
from manga_pipeline.convert import image, pages, tools, vship

from tests import base_cfg

REAL_RUN = tools.run  # taken at import, before install replaces it
REAL_SCORER = vship.Scorer  # taken at import, before install replaces it
REAL_FLEET_TOOLS = fleet.tool_versions  # taken at import, before install replaces it
CALLS = []
QUALITIES: dict[Path, int] = {}
DEFAULT_SCORE = 90.0
SCORE: list[Callable[..., float]] = [lambda _ref, _dec: DEFAULT_SCORE]  # 1-element holder: tests replace SCORE[0]


def quality_of(path: Path) -> int:
    """Return the quality fake_run last encoded path at."""
    return QUALITIES[Path(path)]


def _tool(path):
    return Path(path).name.removesuffix(".exe")


def _after(args, flag):
    return args[args.index(flag) + 1]


def fake_run(*args, timeout=None):
    del timeout
    args = [str(a) for a in args]
    name, rest = _tool(args[0]), args[1:]
    CALLS.append((name, rest))
    if name == "avifenc":
        feed, out = rest[-2], rest[-1]
        q = int(_after(rest, "-q"))
        yuv = _after(rest, "--yuv")
        if yuv not in ("400", "420", "422", "444"):
            msg = f"fake avifenc: invalid --yuv {yuv!r}"
            raise ValueError(msg)
        QUALITIES[Path(out)] = q
        with Image.open(feed) as src:
            if src.mode == "CMYK":
                msg = "fake avifenc: CMYK input is not supported"
                raise ValueError(msg)
            has_alpha = "A" in src.getbands() or src.has_transparency_data
            mode = ("LA" if has_alpha else "L") if yuv == "400" else ("RGBA" if has_alpha else "RGB")
            im = src.convert(mode)
            im.save(out, "AVIF", quality=q, speed=10)
    elif name == "jpegtran":
        data = Path(rest[-1]).read_bytes()
        if images.detect(data) != images.JPEG:
            msg = f"fake jpegtran: not a JPEG file: {rest[-1]}"
            raise ValueError(msg)
        if "-grayscale" in rest and not pages.jpeg_gray(data):
            msg = f"fake jpegtran: -grayscale refused non-YCbCr/gray JPEG: {rest[-1]}"
            raise ValueError(msg)
        shutil.copyfile(rest[-1], _after(rest, "-outfile"))
    elif name == "oxipng":
        data = Path(rest[-1]).read_bytes()
        if images.detect(data) != images.PNG:
            msg = f"fake oxipng: not a PNG file: {rest[-1]}"
            raise ValueError(msg)
        shutil.copyfile(rest[-1], _after(rest, "--out"))
    else:
        msg = f"fake_run: no fake for tool {args[0]}"
        raise AssertionError(msg)


class FakeScorer:
    made: ClassVar[list[Path]] = []  # every construction's path: a test can count them

    def __init__(self, path):
        FakeScorer.made.append(Path(path))
        self.path = Path(path)
        self.threads = ThreadPoolExecutor(vship.SCORE_THREADS, thread_name_prefix="fake-vship")

    def score_files(self, reference, distorted):
        ref_path, dist_path = Path(reference), Path(distorted)
        with Image.open(ref_path) as ref_im, Image.open(dist_path) as dist_im:
            ref_im.load()
            dist_im.load()
            if ref_im.size != dist_im.size:
                msg = f"fake scorer: size mismatch {ref_im.size} vs {dist_im.size}"
                raise ValueError(msg)
        return SCORE[0](ref_path, dist_path)


# What fleet.tool_versions reports for the fake tools (SPEC "State": the tools' versions enter the fleet digest).
FAKE_TOOL_VERSIONS = {"avifenc": "fake", "jpegtran": "fake", "oxipng": "fake", "vship": "fake"}


def _pickled_result(fn, args, kwargs):
    """Run fn in the worker and pickle its result or its error, as a spawned process sends either back."""
    try:
        result = fn(*args, **kwargs)
    except Exception as e:
        pickle.dumps(e)
        raise
    pickle.dumps(result)
    return result


class PicklingPool(ThreadPoolExecutor):
    """The page workers as threads (the fake tools reach them) that pickle each job as the real spawn pool does.

    image.pool is a spawn ProcessPoolExecutor: a job's function and arguments, and its result, cross a process boundary
    by pickle. A lambda or a closure sent to a worker fails there; it fails here too.
    """

    def submit(self, fn, /, *args, **kwargs) -> Future:
        """Pickle the job, then run it on a thread and pickle its result."""
        pickle.dumps((fn, args, kwargs))
        return super().submit(_pickled_result, fn, args, kwargs)


def install(patch):
    """Put the fakes in place and create the tool files the config names.

    patch(target, name, value), e.g. monkeypatch.setattr, puts each fake in place; the tool files make the "image
    tools" preflight check pass.
    """
    for name in (*tools.NAMES, "vship"):
        path = config.abs_path(base_cfg()["tools"][name])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    patch(tools, "run", fake_run)
    patch(image, "pool", PicklingPool)  # threads: the fake tools reach the workers
    patch(vship, "Scorer", FakeScorer)
    patch(fleet, "tool_versions", lambda _cfg: dict(FAKE_TOOL_VERSIONS))  # the fakes have no version to print
    CALLS.clear()
    QUALITIES.clear()
    SCORE[0] = lambda _ref, _dec: DEFAULT_SCORE
