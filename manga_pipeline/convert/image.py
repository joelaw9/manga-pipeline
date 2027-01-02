"""Execute a chapter plan (SPEC "Conversion").

Settings are constants (every chapter of the library is encoded alike); the page workers, the scorer and the tool paths
are the caller's Encoder.

process_chapter tries the plan's outcomes in order; a measured failure (the SSIMULACRA2 floor after the q90 retry, the
AVIF size gate) moves to the next:
- rendered pages (crops, joins, split, strip, a blank, or a JPEG XL page among the kept): AVIF, floor only; else the
  rendered pages lossless.
- JPEG / PNG / lossless WebP: AVIF (q90 retry per page) under floor + size gate; else the lossless path.
- mixed with lossy WebP: AVIF under both gates; else untouched. Lossy WebP / GIF / AVIF: untouched.
Gray, tinted and gray-mark pages encode 4:0:0 (scored against the gray version); colour pages keep their source's
chroma; a colour JPEG the plan marked jpeg_feed is fed to avifenc as is. The lossless path grays gray and gray-mark
JPEG / PNG pages (a JPEG only when jpegtran can: jpeg_gray), and of a rendered chapter's PNGs only the gray ones; a
lossless WebP passes through.
Blanks (the plan's edits["blank"]: logos and badges) and lifts (edits["lift"]: site marks) make a chapter render, so
both its outcomes store them: paint_pages writes each such page as a PNG, which sources() puts in place of the page for
the render.

Work files go to the work folder the caller gives (inside the chapter's scratch folder), never elsewhere.
"""

import functools
import itertools
import math
import multiprocessing
import os
import shutil
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    FIRST_EXCEPTION,
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, Self, TypedDict

import numpy as np
from PIL import Image

from manga_pipeline import archive, images, strip
from manga_pipeline.convert import covers, pages, plan, site_marks, tools, vship

AVIF_QUALITY = 80  # the uncalibrated quality, and the ceiling (SPEC "Calibration")
RETRY_QUALITY = 90  # a page under the floor is encoded once more at this
SPEED = 6
SCORE_FLOOR = 80  # SSIMULACRA2, rounded to 2 decimals
MAX_SIZE_RATIO = 0.90  # page route: AVIF total bytes at most this share of the source pages' bytes
RENDERED_FMT = "RENDERED"  # task format of a rendered PNG page
LOSSLESS_GRAY = (images.GRAY, images.GRAY_MARK)  # the lossless path drops their colour channels (kept pages only)


class PageTask(TypedDict):
    """1 AVIF page to encode: source, output, work folder, optional shared ref_dir, format, class, --yuv, JPEG feed.

    q: the quality encoded first; retry_q: the quality of the one retry under the floor (None: no retry); ref_dir:
    shared folder for reference PNGs reused across qualities; ref_ready: True when src is already an 8-bit sRGB PNG
    with no alpha or non-sRGB ICC profile (so a non-4:0:0 encode uses src directly as its reference and feed).
    """

    src: str
    out: str
    tmp: str
    ref_dir: NotRequired[str]
    ref_ready: NotRequired[bool]
    fmt: str
    cls: str
    yuv: str
    jpeg_feed: bool
    q: int
    retry_q: int | None


class EncodeTask(PageTask):
    """A PageTask as a worker takes it: with the image tools' paths by tool name."""

    tools: dict[str, str]


class Encoded(TypedDict):
    """1 encode's worker result: its score reference PNG and encoded AVIF (paths), the AVIF's bytes, its seconds."""

    ref: str
    dec: str
    bytes_out: int
    sec: float


class AvifPage(plan.PageClass):
    """A finished AVIF page's record: its name, source format and bytes, --yuv, feed, last quality, score, outcome."""

    name: str
    fmt: str
    yuv: str
    jpeg_feed: bool
    bytes_in: int
    q: int
    score: float
    bytes_out: int
    ok: bool
    retried: bool
    sec: float


class LosslessTask(TypedDict):
    """1 page for the lossless path: its source, output and work folder, format, class, jpeg_gray and grayable.

    grayable: whether its class lets the path gray it (a JPEG only when jpeg_gray too).
    """

    src: str
    out: str
    tmp: str
    fmt: str
    cls: str
    jpeg_gray: bool
    grayable: bool


class LosslessJob(LosslessTask):
    """A LosslessTask as a worker takes it: with the image tools' paths by tool name."""

    tools: dict[str, str]


class LosslessPage(plan.PageClass):
    """A lossless page's record.

    Its name, its source file (src), format, bytes in and out, its pixel check (verify) and whether it grayed.
    """

    name: str
    src: str
    fmt: str
    bytes_in: int
    bytes_out: int
    verify: str
    grayed: bool


class Reshape(TypedDict):
    """A rendered outcome's reshape: its kind (reshape_kind), pages in and out."""

    kind: str
    pages_in: int
    pages_out: int


class OutputPage(TypedDict):
    """An output page: its file name and sha1."""

    name: str
    sha1: str


class LosslessSource(TypedDict):
    """A lossless output page's source file (its path) and the pixel check it passed ("exact" or "luma")."""

    source: str
    mode: str


class ChapterRecord(TypedDict):
    """process_chapter's record (its docstring names each key); avif_rejected, the page records and reshape only set.

    avif_rejected: why the first AVIF attempt failed; avif_pages: the last AVIF attempt's; lossless_pages: the lossless
    outcome's; reshape: the rendered outcome's, when it stood.
    """

    route: str | None
    pages: int
    formats: dict[str, int]
    dropped: list[str]
    bytes_in: int
    outcome: str
    edits: str
    gate: str | None
    avif_rejected: NotRequired[str]
    avif_pages: NotRequired[list[AvifPage]]
    lossless_pages: NotRequired[list[LosslessPage]]
    reshape: NotRequired[Reshape]
    quality: dict[str, int]
    blanked: list[str]
    mean_score: float | None
    min_score: float | None
    gray: bool
    cover: covers.InsertedCover | None
    bytes_out: int
    output: list[OutputPage]
    scores: dict[str, float]
    lossless: dict[str, LosslessSource]


def _end_with_parent() -> None:
    """Wait for this worker's parent process to end, then end the worker."""
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _watch_parent() -> None:
    """Start the thread that ends this worker with its parent: a killed parent stops no worker itself."""
    threading.Thread(target=_end_with_parent, daemon=True).start()


def pool(workers: int) -> ProcessPoolExecutor:
    """Return new page workers: processes that end with this one, however it ends.

    Spawned: never a fork of a process holding the GPU context and scorer threads.
    """
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_watch_parent)


def results[T](
    jobs: Sequence[Future[T]],
    *,
    on_progress: Callable[[], object] | None = None,
) -> list[T]:
    """Return the jobs' results in order; on an error, cancel the queued ones, wait for the running ones, raise.

    Of several errors the first in the jobs' order is raised. `on_progress`, when given, runs strictly on the calling
    thread as futures finish (never inside worker threads or future done-callbacks).
    """
    try:
        if on_progress is None:
            wait(jobs, return_when=FIRST_EXCEPTION)
        else:
            pending: set[Future[T]] = set(jobs)
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                if any(f.exception() is not None for f in done):
                    break
                on_progress()
    finally:
        wait([j for j in jobs if not j.cancel()])  # the running ones (a cancelled one is never waited for)
    return [j.result() for j in jobs if not j.cancelled()]


def on_pages[T, R](
    fn: Callable[[T], R],
    items: Iterable[T],
    /,
    *,
    workers: int,
    on_progress: Callable[[], object] | None = None,
) -> list[R]:
    """Return fn of each item (1 page's work), in order, run in `workers` threads; errors as `results` raises them.

    Threads, not the page workers: an infill's model is loaded once, in this process.
    """
    if workers < 1:
        msg = f"convert.page_threads must be at least 1, got {workers}"
        raise ValueError(msg)
    Image.init()  # before the threads: Pillow's plugins register once, and a page opened meanwhile would miss some
    with ThreadPoolExecutor(workers) as threads:
        return results([threads.submit(fn, item) for item in items], on_progress=on_progress)


def _tmp(tmp: str | Path, src: str | Path, tag: str, ext: str = "png") -> Path:
    # built by concatenation: Path.with_suffix would cut dotted stems ("Ch.5_p001" -> "Ch.ref.png")
    return Path(tmp) / f"{Path(src).stem}.{tag}.{ext}"


def encode_page(job: tuple[EncodeTask, int, bool]) -> Encoded:
    """Run the worker half of 1 AVIF page attempt (job: (task, q, retry)).

    Decode the page, write its score reference, encode at q at the planned chroma. When task["ref_ready"] is true (a
    non-4:0:0, non-JPEG-feed page already rendered as a clean RGB PNG), task["src"] is reused directly as the
    reference. Otherwise the reference is our decode (images.open_image), as a gray version for a 4:0:0 encode, written
    into task["ref_dir"] when given (reused if already present) else task["tmp"]. jpeg_feed: avifenc reads the JPEG
    page itself, else the reference PNG. retry: whether this is a page's encode after one under the floor; at 4:2:0
    from the PNG it uses --sharpyuv (a fed JPEG brings its own chroma planes). The encoded AVIF is decoded directly by
    Pillow in vship.Scorer.score_files. Returns {"ref", "dec", "bytes_out", "sec"}.
    """
    task, q, retry = job
    src, out, tmp = Path(task["src"]), Path(task["out"]), Path(task["tmp"])
    t0 = time.perf_counter()
    if task["jpeg_feed"] and (task["fmt"] != images.JPEG or task["yuv"] == "400"):
        msg = f"{src.name}: a JPEG feed needs a colour-encoded JPEG page, not {task['fmt']} at --yuv {task['yuv']}"
        raise ValueError(msg)
    if task.get("ref_ready") and task["yuv"] != "400" and not task["jpeg_feed"]:
        ref = src
    else:
        ref_root = Path(task["ref_dir"]) if "ref_dir" in task else tmp
        ref = _tmp(ref_root, src, "gray" if task["yuv"] == "400" else "ref")
        if not ("ref_dir" in task and ref.is_file()):
            im, alpha = images.open_image(src)
            if task["yuv"] == "400":
                images.save_png(images.to_gray(im, alpha=alpha), ref)
            else:
                images.save_png(im.convert("RGBA" if alpha else "RGB"), ref)
    feed, extra = (src, ("--ignore-exif", "--ignore-xmp")) if task["jpeg_feed"] else (ref, ())
    if retry and task["yuv"] == "420" and not task["jpeg_feed"]:
        extra = ("--sharpyuv",)
    t = task["tools"]
    tools.run(t["avifenc"], "-q", q, "-s", SPEED, "-j", 1, "--yuv", task["yuv"], *extra, feed, out)
    return {"ref": str(ref), "dec": str(out), "bytes_out": out.stat().st_size, "sec": time.perf_counter() - t0}


def _cleanup(task: PageTask) -> None:
    """Remove a page's work files in task["tmp"] (the .avif is the output; a shared ref_dir is kept for the caller)."""
    src, tmp = Path(task["src"]), Path(task["tmp"])
    for tag in ("ref", "gray"):
        _tmp(tmp, src, tag).unlink(missing_ok=True)


type _Scored = tuple[float, float]  # a page's score and the seconds scoring took
type _JobFuture = Future[Encoded] | Future[_Scored]  # avif_pages' jobs: a page's encode or its score


@dataclass(frozen=True)
class _Encoding:
    """A page's encode in the workers: its task's index and the future of its Encoded."""

    page: int
    future: Future[Encoded]


@dataclass(frozen=True)
class _Scoring:
    """A page's score in the scorer's threads: its task's index, its encode and the future of its score."""

    page: int
    encoded: Encoded
    future: Future[_Scored]


def _cancel(jobs: Collection[_JobFuture]) -> None:
    """Cancel queued work and wait for running work, so no page is still writing into the chapter's folders."""
    for g in jobs:
        g.cancel()
    for g in jobs:
        if not g.cancelled():
            g.exception()  # waits for it to finish; its own error is not raised here


def _retry_q(task: PageTask, score: float, tried: list[int]) -> int | None:
    """Return the quality a page scored under SCORE_FLOOR at its first quality is encoded at once more, else None.

    tried: the qualities encoded.
    """
    return task["retry_q"] if score < SCORE_FLOOR and len(tried) == 1 else None


def _drop_queued(jobs: dict[_JobFuture, _Encoding | _Scoring]) -> None:
    """Cancel the queued jobs and forget them; the running ones stay."""
    for g in [g for g in jobs if g.cancel()]:
        jobs.pop(g)


def _page_record(task: PageTask, tried: list[int], score: float, bytes_out: int, sec: float) -> AvifPage:
    """Return a finished AVIF page's record; tried: the qualities encoded, the last the one scored."""
    src = Path(task["src"])
    return {
        "name": src.name,
        "fmt": task["fmt"],
        "class": task["cls"],
        "yuv": task["yuv"],
        "jpeg_feed": task["jpeg_feed"],
        "bytes_in": src.stat().st_size,
        "q": tried[-1],
        "score": score,
        "bytes_out": bytes_out,
        "ok": score >= SCORE_FLOOR,
        "retried": len(tried) > 1,
        "sec": round(sec, 2),
    }


class Encoder:
    """The page encodes of a run.

    Its page workers (pool), the GPU scorer and the image tools' paths, which every encode needs. A task names no
    tools: the Encoder gives each its own.
    """

    def __init__(
        self,
        pool: Executor,
        scorer: vship.Scorer,
        tool_paths: dict[str, str],
        *,
        on_progress: Callable[[], object] | None = None,
    ) -> None:
        """Store the run's page workers (pool), the GPU scorer, tool paths, and optional progress callback."""
        self.pool, self.scorer, self.tool_paths, self.on_progress = pool, scorer, tool_paths, on_progress

    def map[T, R](self, fn: Callable[[T], R], items: Iterable[T], /) -> list[R]:
        """Return fn of each item, in order, run in the page workers; an error is raised as `results` raises it."""
        return results([self.pool.submit(fn, item) for item in items], on_progress=self.on_progress)

    def _score(self, ref: str, dec: str) -> tuple[float, float]:
        t0 = time.perf_counter()
        return self.scorer.score_files(ref, dec), time.perf_counter() - t0

    def _progress(self) -> None:
        if self.on_progress is not None:
            self.on_progress()

    def avif_pages(
        self, tasks: Sequence[PageTask], *, stop_on_fail: bool = False
    ) -> tuple[list[AvifPage], AvifPage | None]:
        """Encode and score AVIF pages.

        Workers in the pool encode each page (encode_page); scorer threads in this process decode and score each AVIF
        against its reference (scorer.score_files); a page under SCORE_FLOOR (its score rounded to 2 decimals) is
        encoded once more, as a retry, at task["retry_q"] (None: no retry, a calibration probe). With stop_on_fail, once
        a page fails after its retry the queued work is cancelled and the running work waited for.
        An exception cancels the rest, waits for the running work and is raised.
        task: {"src", "out", "tmp", "fmt", "cls", "yuv", "jpeg_feed", "q", "retry_q"} (optional "ref_dir", "ref_ready").
        Returns (the finished pages' records in task order, the failing page's record or None): {"name", "fmt",
        "class", "yuv", "jpeg_feed", "bytes_in", "q", "score", "bytes_out", "ok", "retried", "sec"}.
        """
        jobs: dict[_JobFuture, _Encoding | _Scoring]
        recs: dict[int, AvifPage]
        failed: AvifPage | None
        jobs, recs, failed = {}, {}, None
        qs: list[list[int]] = [[] for _ in tasks]
        secs = [0.0] * len(tasks)

        scorers = self.scorer.threads  # the scorer's own threads: their GPU handles live as long as it does

        def encode(i: int, q: int, *, retry: bool) -> None:
            qs[i].append(q)
            job: EncodeTask = {**tasks[i], "tools": self.tool_paths}
            future = self.pool.submit(encode_page, (job, q, retry))
            jobs[future] = _Encoding(i, future)

        for i, t in enumerate(tasks):
            encode(i, t["q"], retry=False)
        try:
            while jobs:
                # Future is invariant: typeshed's wait takes futures of 1 result type, these are encodes and scores.
                done, _ = wait(jobs, return_when=FIRST_COMPLETED)  # pyright: ignore[reportArgumentType]
                for f in done:
                    work = jobs.pop(f)
                    i = work.page
                    if isinstance(work, _Encoding):  # encoded: score it
                        r = work.future.result()
                        secs[i] += r["sec"]
                        scoring = scorers.submit(self._score, r["ref"], r["dec"])
                        jobs[scoring] = _Scoring(i, r, scoring)
                        continue
                    score, sec = work.future.result()
                    task = tasks[i]
                    s = round(score, 2)
                    secs[i] += sec
                    retry_q = _retry_q(task, s, qs[i])
                    if retry_q is not None:
                        if failed is None:
                            encode(i, retry_q, retry=True)
                        else:
                            _cleanup(task)
                        continue
                    _cleanup(task)
                    recs[i] = _page_record(task, qs[i], s, work.encoded["bytes_out"], secs[i])
                    if stop_on_fail and failed is None and not recs[i]["ok"]:
                        failed = recs[i]
                        _drop_queued(jobs)
                self._progress()
        except BaseException:
            _cancel(jobs)
            raise
        return [recs[i] for i in sorted(recs)], failed

    def cover(self, data: bytes, page_width: int, work_dir: Path) -> plan.CoverAvif:
        """Encode a volume cover's AVIF (covers) at page_width, through the AVIF gate at q80 (q90 retry).

        At its own class, with colour covers at 4:4:4 (gray/tinted/gray-mark at 4:0:0). Returns {"ok", "score", "class",
        "yuv"} and, when it passed, "path" (in work_dir) and "bytes".
        """
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True)
        cls, yuv = covers.cover_class(data)
        src = work_dir / f"{archive.COVER_STEM}.png"
        covers.scaled(data, page_width).save(src, "PNG")
        task: PageTask = {
            "src": str(src),
            "out": str(work_dir / f"{archive.COVER_STEM}.avif"),
            "tmp": str(work_dir),
            "fmt": RENDERED_FMT,
            "cls": cls,
            "yuv": yuv,
            "jpeg_feed": False,
            "q": AVIF_QUALITY,
            "retry_q": RETRY_QUALITY,
        }
        (r,), _ = self.avif_pages([task])
        if not r["ok"]:
            return {"ok": False, "score": r["score"], "class": cls, "yuv": yuv}
        return {
            "ok": True,
            "path": Path(task["out"]),
            "score": r["score"],
            "bytes": r["bytes_out"],
            "class": cls,
            "yuv": yuv,
        }

    def lossless_pages(self, tasks: Sequence[LosslessTask]) -> list[LosslessPage]:
        """Run each page through lossless_page in the workers (task: lossless_page's, without "tools").

        An exception cancels the rest, waits for what runs and is raised.
        """
        jobs: list[LosslessJob] = [{**t, "tools": self.tool_paths} for t in tasks]
        return self.map(lossless_page, jobs)


def grays_losslessly(cls: str, entry: plan.PlanPage) -> bool:
    """Return whether the lossless path stores this page gray.

    It does for a gray or gray-mark PNG, or such a JPEG jpegtran can gray (jpeg_gray); a CMYK, YCCK or RGB-coded JPEG
    stays exact, a lossless WebP passes through.
    """
    fmt = entry["format"]
    return cls in LOSSLESS_GRAY and (fmt == images.PNG or (fmt == images.JPEG and entry["jpeg_gray"]))


def lossless_page(task: LosslessJob) -> LosslessPage:
    """Store 1 page on the lossless path with jpegtran / oxipng.

    A grayable JPEG / PNG page loses its colour channels (a JPEG only when jpeg_gray; the caller decides grayable: from
    a kept page's class, from a rendered page's class and its own pixels), a lossless WebP passes through. Verifies
    pixels; an output not smaller than its source keeps the source bytes. task: {"src", "out", "tmp", "fmt", "cls",
    "jpeg_gray", "grayable", "tools"}. Returns the record, "grayed" telling whether the page lost colour.
    """
    src, out, tmp = Path(task["src"]), Path(task["out"]), Path(task["tmp"])
    im, alpha = images.open_image(src)
    with Image.open(src) as raw:
        src_mode, icc = raw.mode, raw.info.get("icc_profile")
    fmt, t = task["fmt"], task["tools"]
    gray = task["grayable"] and (fmt != images.JPEG or task["jpeg_gray"])
    if fmt == images.JPEG:
        # a non-sRGB profile defines the colours; a 1-component page keeps its (GRAY) profile when grayed, a colour
        # container grayed to Y drops it
        keep_icc = not images.is_srgb(icc) and (not gray or src_mode == images.GRAY_JPEG_MODE)
        tools.run(
            t["jpegtran"],
            *(["-grayscale"] if gray else []),
            "-copy",
            "icc" if keep_icc else "none",
            "-optimize",
            "-progressive",
            "-outfile",
            out,
            src,
        )
    elif fmt == images.PNG:
        feed = src
        if gray and src_mode in ("RGB", "RGBA", "P", "PA"):  # 8-bit colour container -> true gray
            feed = _tmp(tmp, src, "gray")
            images.save_png(images.to_gray(im, alpha=alpha), feed)
        tools.run(t["oxipng"], "-o", "4", "--strip", "safe", "-t", "1", "--out", out, feed)
    else:  # lossless WebP passes through
        shutil.copyfile(src, out)
    mode = "luma" if gray else "exact"
    ok, diff = pages.pixels_match(src.read_bytes(), out.read_bytes(), mode)
    if not ok:
        msg = f"lossless verification failed: {src.name} ({mode}, max difference {diff})"
        raise RuntimeError(msg)
    grayed = gray and fmt in (images.JPEG, images.PNG)
    if out.stat().st_size >= src.stat().st_size:  # optimisation did not help: keep the original bytes
        shutil.copyfile(src, out)
        mode = "exact"
        if src_mode not in images.GRAY_MODES:
            grayed = False
    return {
        "name": src.name,
        "src": str(src),
        "fmt": fmt,
        "class": task["cls"],
        "bytes_in": src.stat().st_size,
        "bytes_out": out.stat().st_size,
        "verify": mode,
        "grayed": grayed,
    }


def reshape_kind(edits: plan.PlannedEdits) -> str:
    """Return a rendered chapter's reshape: restitch (a strip), split (stitched, re-sliced), rejoin (crops, joins).

    blank when only blanks, with or without lifts, render it; lift when lifts alone do; decode when no edit renders
    (rendered for a JPEG XL page: its pages decoded whole).
    """
    if not plan.edit_renders(edits):
        return "decode"
    if edits["strip"]:
        return "restitch"
    if edits["split"]:
        return "split"
    if edits["crop"] or edits["join"]:
        return "rejoin"
    return "blank" if edits["blank"] else "lift"


def paint_pages(
    chapter_plan: plan.ChapterPlan,
    x_dir: Path,
    out_dir: Path,
    *,
    inpainter: images.Inpainter | None = None,
    each: Callable[[Callable[[str], Path], Sequence[str]], list[Path]],
) -> dict[str, Path]:
    """Apply the plan's lifts and blanks: {page name: its painted PNG in out_dir}, alpha kept ({} when it has none).

    A page's lifts, then its blanks in the plan's order, go into 1 PNG; `each` runs the pages (e.g. `on_pages`).
    """
    lifts, blanks = chapter_plan.edits["lift"], chapter_plan.edits["blank"]

    def paint(name: str) -> Path:
        im, alpha = images.open_image(Path(x_dir) / name)
        a = np.asarray(im.convert("RGB"))
        for one in (one for one in lifts if one.page == name):
            a = site_marks.lift(a, one)
        for b in (b for b in blanks if b["page"] == name):
            mask = b["mask"]
            if mask is not None and not b["flat"]:
                if inpainter is None:
                    msg = f"masked infill on {name} requires an inpainter"
                    raise ValueError(msg)
                a = images.inpaint_blank(a, b["box"], mask, inpainter)
            else:
                a = images.paint_blank(a, b["box"], b["fill"], mask, flat=b["flat"])
        painted = Image.fromarray(a)
        if alpha:
            painted.putalpha(im.getchannel("A"))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        path = Path(out_dir) / (Path(name).stem + ".png")
        images.save_png(painted, path)
        return path

    names = list(dict.fromkeys([one.page for one in lifts] + [b["page"] for b in blanks]))
    return dict(zip(names, each(paint, names), strict=True))


def sources(chapter_plan: plan.ChapterPlan, x_dir: Path, painted: Mapping[str, Path], out_dir: Path) -> Path:
    """Return the folder a render reads the pages from.

    x_dir, or (with painted pages) out_dir holding every kept page under its own name, a painted one as its PNG (pages
    are decoded by content, not by extension).
    """
    if not painted:
        return Path(x_dir)
    Path(out_dir).mkdir(parents=True)
    for q in chapter_plan.kept():
        shutil.copyfile(painted.get(q["name"], Path(x_dir) / q["name"]), Path(out_dir) / q["name"])
    return Path(out_dir)


def render(
    chapter_plan: plan.ChapterPlan,
    x_dir: Path,
    out_dir: Path,
    *,
    runs: int,
    each: plan.Each[Sequence[strip.RenderOutput], list[Path]],
) -> list[Path]:
    """Render the plan's pages as PNGs in out_dir, in order; return their paths.

    The pages are split into at most `runs` runs of neighbours, each given to strip.render through `each`: neighbours
    share the source pages it holds decoded.
    """
    outputs = chapter_plan.render
    render_run = functools.partial(
        strip.render, x_dir=x_dir, out_dir=out_dir, strip=chapter_plan.edits["strip"] or chapter_plan.edits["split"]
    )
    written = each(render_run, itertools.batched(outputs, math.ceil(len(outputs) / runs), strict=False))
    return list(itertools.chain.from_iterable(written))


@dataclass(frozen=True)
class PageFiles:
    """A chapter's page sources.

    Its extracted download and the plan's rendered PNGs (in order, made from the painted sources; [] when it renders
    nothing).
    """

    extracted: Path
    rendered: list[Path]

    @classmethod
    def of(cls, extracted: Path, rendered: Iterable[Path]) -> Self:
        """Build the PageFiles of the folder and rendered paths as the plan's steps give them."""
        return cls(Path(extracted), [Path(p) for p in rendered])

    def original(self, name: str) -> Path:
        """Return the page as downloaded."""
        return self.extracted / name


@dataclass(frozen=True)
class _AvifStood:
    """An AVIF attempt that stood: its outcome, its pages' records and its reshape (a rendered one's, else None)."""

    outcome: plan.AvifOutcome
    pages: list[AvifPage]
    reshape: Reshape | None


@dataclass(frozen=True)
class _LosslessStood:
    """The lossless attempt (it always stands): its outcome, its pages' records and its reshape (a rendered one's)."""

    outcome: plan.LastOutcome
    pages: list[LosslessPage]
    reshape: Reshape | None


@dataclass(frozen=True)
class _UntouchedStood:
    """The untouched attempt (it always stands): its outcome."""

    outcome: plan.LastOutcome


type _Stood = _AvifStood | _LosslessStood | _UntouchedStood


@dataclass(frozen=True)
class _Rejected:
    """A rejected AVIF attempt: why, and the records of the pages it encoded."""

    why: str
    pages: list[AvifPage]


class _Chapter:
    """1 chapter plan executed into out_dir (the attempts of process_chapter)."""

    def __init__(
        self, pages: PageFiles, out_dir: Path, tmp: Path, *, encoder: Encoder, chapter_plan: plan.RoutedPlan
    ) -> None:
        self.pages, self.out, self.tmp = pages, out_dir, tmp
        self.encoder, self.plan = encoder, chapter_plan
        self.kept = chapter_plan.kept()

    def task(self, src: Path, cls: str, yuv: str, fmt: str, *, jpeg_feed: bool) -> PageTask:
        return {
            "src": str(src),
            "out": str(self.tmp / (Path(src).stem + ".avif")),
            "tmp": str(self.tmp),
            "fmt": fmt,
            "cls": cls,
            "yuv": yuv,
            "jpeg_feed": jpeg_feed,
            "q": self.plan.quality[plan.quality_group(yuv)],
            "retry_q": RETRY_QUALITY,
        }

    def avif(self, results: list[AvifPage], failed: AvifPage | None, *, size_gate: bool) -> str | None:
        """Accept or reject an AVIF attempt: None when accepted, else why not."""
        if failed:
            return f"page {failed['name']} scored {failed['score']} at q{failed['q']}"
        total, bytes_in = sum(r["bytes_out"] for r in results), sum(q["bytes"] for q in self.kept)
        if size_gate and total > MAX_SIZE_RATIO * bytes_in:
            return f"AVIF total {total / bytes_in:.1%} of original > {MAX_SIZE_RATIO:.0%}"
        for r in results:
            stem = Path(r["name"]).stem
            shutil.move(self.tmp / f"{stem}.avif", self.out / f"{stem}.avif")
        return None

    def rendered_avif(self, o: plan.AvifOutcome) -> _AvifStood | _Rejected:
        ch = self.plan
        tasks: list[PageTask] = []
        for p, r in zip(self.pages.rendered, ch.render, strict=True):
            task = self.task(p, r["class"], r["yuv"], RENDERED_FMT, jpeg_feed=False)
            if strip.composited(r) and r["yuv"] != "400":
                task["ref_ready"] = True
            tasks.append(task)
        results, failed = self.encoder.avif_pages(tasks, stop_on_fail=True)
        why = self.avif(results, failed, size_gate=False)
        return _Rejected(why, results) if why is not None else _AvifStood(o, results, self.reshape())

    def reshape(self) -> Reshape:
        """Return the rendered plan's reshape: its kind, the kept pages in and the rendered pages out."""
        ch = self.plan
        return {"kind": reshape_kind(ch.edits), "pages_in": len(self.kept), "pages_out": len(self.pages.rendered)}

    def pages_avif(self, o: plan.AvifOutcome, *, size_gate: bool) -> _AvifStood | _Rejected:
        ch = self.plan
        tasks: list[PageTask] = []
        for q in self.kept:
            cls = ch.classes[q["name"]]
            yuv = plan.yuv_for(cls, q["chroma"])
            tasks.append(
                self.task(self.pages.original(q["name"]), cls, yuv, q["format"], jpeg_feed=plan.feeds_jpeg(q, yuv))
            )
        results, failed = self.encoder.avif_pages(tasks, stop_on_fail=True)
        why = self.avif(results, failed, size_gate=size_gate)
        return _Rejected(why, results) if why is not None else _AvifStood(o, results, None)

    def lossless(self, o: plan.LastOutcome) -> _LosslessStood:
        if o["edits"] == "all":
            return self.rendered_lossless(o)
        tasks: list[LosslessTask] = [
            {
                "src": str(self.pages.original(q["name"])),
                "out": str(self.out / (Path(q["name"]).stem + images.EXTENSION[q["format"]])),
                "tmp": str(self.tmp),
                "fmt": q["format"],
                "cls": self.plan.classes[q["name"]],
                "jpeg_gray": q["jpeg_gray"],
                "grayable": self.plan.classes[q["name"]] in LOSSLESS_GRAY,
            }
            for q in self.kept
        ]
        return _LosslessStood(o, self.encoder.lossless_pages(tasks), None)

    def rendered_lossless(self, o: plan.LastOutcome) -> _LosslessStood:
        """Store the rendered pages (painted where the plan blanks or lifts) on the lossless path, as PNGs."""
        tasks: list[LosslessTask] = [
            {
                "src": str(p),
                "out": str(self.out / (p.stem + images.EXTENSION[images.PNG])),
                "tmp": str(self.tmp),
                "fmt": images.PNG,
                "cls": r["class"],
                "jpeg_gray": False,
                # a rendered page's class is its sources', and the post-check classes its own pixels: a crop moves the
                # colour tiles, so a gray-mark's badge or faint specks can class colour there; only a gray page that
                # the post-check also sees without colour is grayed
                "grayable": r["class"] == images.GRAY and not pages.has_colour(pages.Page(p.read_bytes())),
            }
            for p, r in zip(self.pages.rendered, self.plan.render, strict=True)
        ]
        return _LosslessStood(o, self.encoder.lossless_pages(tasks), self.reshape())

    def untouched(self, o: plan.LastOutcome) -> _UntouchedStood:
        for q in self.kept:
            shutil.copyfile(self.pages.original(q["name"]), self.out / q["name"])
        return _UntouchedStood(o)

    def first_standing(self) -> tuple[_Stood, list[_Rejected]]:
        """Try the plan's outcomes in order; return the attempt that stood and the rejected one before it, if any.

        The AVIF outcome first, when the plan has one; a rejected one's output pages and AVIFs are cleared. The last
        outcome always stands.
        """
        rejected: list[_Rejected] = []
        avif = self.plan.outcomes.avif
        if avif is not None:
            tried = self.avif_attempt(avif)
            if not isinstance(tried, _Rejected):
                return tried, rejected
            rejected.append(tried)
            _clear(self.out)
            for f in self.tmp.glob("*.avif"):
                f.unlink()
        return self.last_attempt(self.plan.outcomes.last), rejected

    def avif_attempt(self, o: plan.AvifOutcome) -> _AvifStood | _Rejected:
        """Run the AVIF outcome into out_dir: the attempt that stood, or the rejected one."""
        if o["edits"] == "all":
            return self.rendered_avif(o)
        return self.pages_avif(o, size_gate=o["gate"] == "floor+size")

    def last_attempt(self, o: plan.LastOutcome) -> _LosslessStood | _UntouchedStood:
        """Run the last outcome into out_dir: it always stands."""
        if o["outcome"] == "lossless":
            return self.lossless(o)
        return self.untouched(o)


def _clear(d: Path) -> None:
    for p in Path(d).iterdir():
        p.unlink()


def output_gray(chapter_plan: plan.ChapterPlan, outcome: plan.Outcome, lossless_pages: Sequence[LosslessPage]) -> bool:
    """Return whether every page the outcome stores is gray.

    ComicInfo BlackAndWhite. An AVIF page of a gray / tinted / gray-mark class is 4:0:0; the lossless path grays gray
    and gray-mark JPEG / PNG pages; a rendered chapter's lossless pages are gray when the path grayed them
    (lossless_pages' "grayed": rendered_lossless decides it on each page's own pixels); untouched pages are stored as
    they are (only a gray page is gray). An inserted volume cover is not counted, nor the page it replaces
    (BlackAndWhite describes the chapter's own pages). lossless_pages: the lossless outcome's records ([] for another).
    """
    kind = outcome["outcome"]

    def replaced(name: str) -> bool:
        return replaced_by_cover(name, inserted=bool(outcome["cover"]))

    if outcome["edits"] == "all" and kind == "avif":
        return all(r["class"] in plan.GRAYISH for r in chapter_plan.render if not replaced(r["name"]))
    if outcome["edits"] == "all":
        return all(p["grayed"] for p in lossless_pages if not replaced(p["name"]))
    kept = [(chapter_plan.classes[q["name"]], q) for q in chapter_plan.kept() if not replaced(q["name"])]
    if kind == "avif":
        return all(cls in plan.GRAYISH for cls, _ in kept)
    if kind == "lossless":
        return all(cls == images.GRAY or grays_losslessly(cls, q) for cls, q in kept)
    return all(cls == images.GRAY for cls, _ in kept)


def process_chapter(
    pages: PageFiles, out_dir: Path, *, work_dir: Path, encoder: Encoder, chapter_plan: plan.RoutedPlan
) -> ChapterRecord:
    """Execute a chapter plan and return its record.

    pages (its PageFiles), output pages in out_dir, work files in work_dir; encoder: the run's Encoder. Tries the
    outcomes in order; the last one (untouched or lossless) always stands. The one that stands inserts the volume cover
    its plan gave it (plan.routes), in place of a page named 000_cover. Returns the record: {"outcome", "edits",
    "route", "pages", "formats", "dropped", "bytes_in", "bytes_out", "avif_rejected"? (why the first AVIF attempt
    failed), "avif_pages"?, "lossless_pages"?, "reshape"?, "blanked" (the pages blanked: an AVIF outcome's and a
    rendered lossless one's), "cover" (the inserted cover {"name", "format", "score", "bytes"} or None), "quality",
    "mean_score", "min_score" (the AVIF pages', when an AVIF outcome stood, else None), "gray", "output": [{"name",
    "sha1"}], "scores": {output name: score}, "lossless": {output name: {"source": its path, "mode"}}}.
    """
    out_dir, tmp = Path(out_dir), Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    ch = chapter_plan
    run = _Chapter(pages, out_dir, tmp, encoder=encoder, chapter_plan=ch)
    stood, rejected = run.first_standing()
    o = stood.outcome
    avif = stood.pages if isinstance(stood, _AvifStood) else []
    inserted = None if o["cover"] is None else covers.insert(out_dir, o["cover"])
    outputs = sorted(out_dir.iterdir(), key=lambda p: archive.natural_key(p.name))
    if len(outputs) != o["pages_out"]:
        msg = f"{ch.name}: {len(outputs)} output pages, the outcome writes {o['pages_out']}"
        raise RuntimeError(msg)
    lossless_pages = stood.pages if isinstance(stood, _LosslessStood) else []
    scores, lossless = _output_checks(avif, lossless_pages, outputs, inserted)
    rec: ChapterRecord = {
        "route": ch.route,
        "pages": len(run.kept),
        "formats": dict(Counter(q["format"] for q in run.kept)),
        "dropped": [d["page"] for d in ch.edits["drop"]],
        "bytes_in": sum(q["bytes"] for q in run.kept),
        "outcome": o["outcome"],
        "edits": o["edits"],
        "gate": o["gate"],
        "quality": ch.quality,
        "blanked": sorted({b["page"] for b in ch.edits["blank"]}, key=archive.natural_key) if blanks_applied(o) else [],
        "mean_score": round(sum(r["score"] for r in avif) / len(avif), 2) if avif else None,
        "min_score": min((r["score"] for r in avif), default=None),
        "gray": output_gray(ch, o, lossless_pages),
        "cover": inserted,
        "bytes_out": sum(p.stat().st_size for p in outputs),
        "output": [{"name": p.name, "sha1": archive.sha1(p.read_bytes())} for p in outputs],
        "scores": scores,
        "lossless": lossless,
    }
    _record_attempts(rec, stood, rejected)
    return rec


def replaced_by_cover(name: str, *, inserted: bool) -> bool:
    """Return whether an inserted volume cover replaced the page of this name: the page named 000_cover, if any."""
    return inserted and Path(name).stem == archive.COVER_STEM


def blanks_applied(outcome: plan.Outcome) -> bool:
    """Return whether the outcome stores the plan's blanks: an AVIF one, or a rendered chapter's lossless one.

    A plan with blanks or lifts renders (plan.edit_renders), so both its outcomes store them.
    """
    return outcome["outcome"] == "avif" or outcome["edits"] == "all"


def _record_attempts(rec: ChapterRecord, stood: _Stood, rejected: list[_Rejected]) -> None:
    """Add to the record what the attempts left.

    The first rejection's reason, the last AVIF attempt's pages, the lossless pages and a rendered reshape that stood.
    """
    if rejected:
        rec["avif_rejected"] = rejected[0].why
    if isinstance(stood, _AvifStood):
        rec["avif_pages"] = stood.pages
    elif rejected:
        rec["avif_pages"] = rejected[-1].pages
    if isinstance(stood, _LosslessStood):
        rec["lossless_pages"] = stood.pages
    if not isinstance(stood, _UntouchedStood) and stood.reshape is not None:
        rec["reshape"] = stood.reshape


def _output_checks(
    avif: list[AvifPage], lossless_pages: list[LosslessPage], outputs: list[Path], inserted: covers.InsertedCover | None
) -> tuple[dict[str, float], dict[str, LosslessSource]]:
    """Return the output pages' scores ({output name: score}) and lossless sources ({output name: {source, mode}}).

    avif: the AVIF pages of an AVIF outcome that stood, lossless_pages those of a lossless one ([] for another). The
    inserted cover replaced any page of its stem: its own score stands, nothing of that stem is lossless.
    """
    scores = {Path(r["name"]).stem + ".avif": r["score"] for r in avif}
    stems = {Path(p.name).stem: p.name for p in outputs}
    lossless: dict[str, LosslessSource] = {
        stems[Path(r["name"]).stem]: {"source": r["src"], "mode": r["verify"]} for r in lossless_pages
    }
    if inserted:
        scores = {k: v for k, v in scores.items() if not replaced_by_cover(k, inserted=True)}
        lossless = {k: v for k, v in lossless.items() if not replaced_by_cover(k, inserted=True)}
        if inserted["score"] is not None:
            scores[inserted["name"]] = inserted["score"]
    return scores, lossless
