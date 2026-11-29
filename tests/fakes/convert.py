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

import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar

from PIL import Image

from manga_pipeline import config, fleet
from manga_pipeline.convert import image, tools, vship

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
        QUALITIES[Path(out)] = q
        with Image.open(feed) as src:
            im = src.convert("L" if _after(rest, "--yuv") == "400" else "RGB")
            im.save(out, "AVIF", quality=q, speed=10)
    elif name == "jpegtran":
        shutil.copyfile(rest[-1], _after(rest, "-outfile"))
    elif name == "oxipng":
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
        return SCORE[0](Path(reference), Path(distorted))


# What fleet.tool_versions reports for the fake tools (SPEC "State": the tools' versions enter the fleet digest).
FAKE_TOOL_VERSIONS = {"avifenc": "fake", "jpegtran": "fake", "oxipng": "fake", "vship": "fake"}


def install(patch):
    """Put the fakes in place and create the tool files the config names.

    patch(target, name, value), e.g. monkeypatch.setattr, puts each fake in place; the tool files make the "image
    tools" preflight check pass.
    """
    for name in (*tools.NAMES, "vship"):
        path = config.abs_path(config.cached()["tools"][name])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    patch(tools, "run", fake_run)
    patch(image, "pool", ThreadPoolExecutor)  # threads: the fake tools reach the workers
    patch(vship, "Scorer", FakeScorer)
    patch(fleet, "tool_versions", lambda _cfg: dict(FAKE_TOOL_VERSIONS))  # the fakes have no version to print
    CALLS.clear()
    QUALITIES.clear()
    SCORE[0] = lambda _ref, _dec: DEFAULT_SCORE
