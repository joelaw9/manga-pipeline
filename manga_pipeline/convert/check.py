"""The post-check of a staged chapter (SPEC "Conversion").

ComicInfo.xml is not checked (export adds it), and the size rule compares page bytes, not archive sizes (the download is
deflated, the staged file stored).
"""

import os
import zipfile
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import ReadOnly, TypedDict

from PIL import Image

from manga_pipeline import archive, images
from manga_pipeline.convert import covers, image, pages

CHECK_WORKERS = 4  # default thread cap for parallel page decoding

# the page formats Kavita shows (its parser's image extensions at v0.9.1.4: png, jpeg, jpg, webp, gif, avif)
KAVITA_FORMATS = frozenset(
    {images.JPEG, images.PNG, images.GIF, images.WEBP_LOSSY, images.WEBP_LOSSLESS, images.WEBP_ANIMATED, images.AVIF}
)


class Staged(TypedDict):
    """What the post-check reads of image.process_chapter's record (read only: an image.ChapterRecord is one)."""

    outcome: ReadOnly[str]
    gate: ReadOnly[str | None]
    edits: ReadOnly[str]
    lossless: ReadOnly[Mapping[str, image.LosslessSource]]
    scores: ReadOnly[Mapping[str, float]]
    output: ReadOnly[Sequence[image.OutputPage]]
    cover: ReadOnly[covers.InsertedCover | None]


class SourceBytes(TypedDict):
    """A kept source page as the size rule reads it: its size in bytes (read only: a plan.PlanPage is one)."""

    bytes: ReadOnly[int]


def _extensions(fmt: str) -> tuple[str | None, ...]:
    return pages.EXT_ALIASES.get(fmt, (images.EXTENSION.get(fmt),))


@dataclass
class _Read:
    """The page pass's outputs.

    Its failures, the pages' formats, the decodable pages ({"name", "sha1"}) and the bytes of every page read.
    """

    fails: list[str] = field(default_factory=list)
    fmts: Counter[str] = field(default_factory=Counter)
    actual: list[image.OutputPage] = field(default_factory=list)
    out_bytes: int = 0


@dataclass(frozen=True)
class _PageCheck:
    """Result of checking 1 archive page entry."""

    fails: list[str]
    fmt: str
    actual: image.OutputPage | None
    nbytes: int


def _check_one_page(name: str, data: bytes, rec: Staged) -> _PageCheck:
    """Validate 1 page's format, extension, decodability, lossless match, and AVIF score."""
    fails: list[str] = []
    fmt = images.detect(data)
    if fmt not in KAVITA_FORMATS:
        fails.append(f"unreadable-format: {name} is {fmt}")
    if PurePosixPath(name).suffix.lower() not in _extensions(fmt):
        fails.append(f"extension-mismatch: {name} is {fmt}")
    page = pages.Page(data)
    try:
        page.raw()
    except MemoryError:
        raise
    except Exception as e:  # noqa: BLE001  # any Pillow error on an output page is an undecodable page
        fails.append(f"undecodable-page: {name}: {type(e).__name__}")
        return _PageCheck(fails, fmt, None, len(data))
    if name in rec["lossless"]:
        fails += _lossless_fails(name, page, rec["lossless"][name])
    if rec["outcome"] == "avif":
        fails += _score_fails(name, rec["scores"].get(name))
    return _PageCheck(fails, fmt, {"name": name, "sha1": archive.sha1(data)}, len(data))


def _append_page(read: _Read, result: _PageCheck) -> None:
    read.out_bytes += result.nbytes
    read.fmts[result.fmt] += 1
    read.fails.extend(result.fails)
    if result.actual is not None:
        read.actual.append(result.actual)


def _read_pages_parallel(
    z: zipfile.ZipFile,
    infos: list[zipfile.ZipInfo],
    extra_set: set[str],
    rec: Staged,
    workers: int,
) -> tuple[_Read, str | None]:
    """Read archive entries once on the main thread (checking CRCs) and decode pages with bounded in-flight memory."""
    Image.init()
    read = _Read()
    max_in_flight = workers * 2
    in_flight: deque[Future[_PageCheck]] = deque()
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for info in infos:
            try:
                data = z.read(info)
            except zipfile.BadZipFile:
                return read, info.filename
            if info.filename in extra_set:
                continue  # discard non-page bytes immediately after CRC check
            in_flight.append(pool.submit(_check_one_page, info.filename, data, rec))
            if len(in_flight) >= max_in_flight:
                _append_page(read, in_flight.popleft().result())
        while in_flight:
            _append_page(read, in_flight.popleft().result())
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return read, None


def check(cbz: Path, rec: Staged, kept: Sequence[SourceBytes], *, workers: int = 1) -> list[str]:
    """Return the post-check's failures ([] when the staged CBZ passes).

    rec: image.process_chapter's record (a lossless page's source by its path); kept: the plan's kept pages ([{"name",
    "bytes"}]); workers: decode threads for pages (default 1; bounded sliding window holds at most 2 * workers pages).
    """
    if isinstance(workers, bool) or workers < 1:
        msg = f"workers must be a positive integer, got {workers!r}"
        raise ValueError(msg)
    with zipfile.ZipFile(cbz) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        names = [i.filename for i in infos]
        extra = [n for n in names if PurePosixPath(n).suffix.lower() not in archive.IMAGE_EXTS]
        extra_set = set(extra)
        page_count = len(infos) - len(extra)
        max_workers = min(workers, os.cpu_count() or 1, max(1, page_count))
        if max_workers == 1:
            read, bad = _read_pages(z, infos, extra_set, rec)
        else:
            read, bad = _read_pages_parallel(z, infos, extra_set, rec, max_workers)
    if bad is not None:
        return [f"crc-fail: {bad}"]
    return [
        *_entry_fails(infos, extra),
        *read.fails,
        *_sequence_fails(read.actual, rec["output"]),
        *_format_fails(rec, read.fmts),
        *_order_fails(names),
        *_size_fails(rec, kept, read.out_bytes),
    ]


def _entry_fails(infos: list[zipfile.ZipInfo], extra: list[str]) -> list[str]:
    """Return the archive's own failures: not store mode, folders, entries that are not pages."""
    fails: list[str] = []
    if any(i.compress_type != zipfile.ZIP_STORED for i in infos):
        fails.append("not-store-mode")
    if any("/" in i.filename for i in infos):
        fails.append("nested-entries")
    if extra:
        fails.append(f"unexpected-files: {extra[:5]}")
    return fails


def _read_pages(
    z: zipfile.ZipFile, infos: list[zipfile.ZipInfo], extra_set: set[str], rec: Staged
) -> tuple[_Read, str | None]:
    """Read each entry once (verifying CRC) and check each page in order.

    Returns (read results, corrupt member name or None).
    """
    read = _Read()
    for info in infos:
        try:
            data = z.read(info)
        except zipfile.BadZipFile:
            return read, info.filename
        if info.filename in extra_set:
            continue
        _append_page(read, _check_one_page(info.filename, data, rec))
    return read, None


def _lossless_fails(name: str, page: pages.Page, source: image.LosslessSource) -> list[str]:
    """Check a lossless page against its source ({"source": its path, "mode"}).

    A luma check on a colour source is checked exact.
    """
    fails: list[str] = []
    mode = source["mode"]
    original = pages.Page(Path(source["source"]).read_bytes())
    if mode == "luma" and pages.has_colour(original):
        fails.append(f"luma-check-on-colour-page: {name}")
        mode = "exact"
    if not pages.pixels_match(original, page, mode)[0]:
        fails.append(f"lossless-mismatch ({mode}): {name}")
    return fails


def _score_fails(name: str, score: float | None) -> list[str]:
    """Check an AVIF page's score: present and at least the floor."""
    if score is None:
        return [f"score-missing: {name}"]
    if score < image.SCORE_FLOOR:
        return [f"score-below-min: {name} {score:.2f}"]
    return []


def _sequence_fails(actual: list[image.OutputPage], expected: Sequence[image.OutputPage]) -> list[str]:
    """Check the decodable pages against the record's output.

    The same count, then the same names and contents in order.
    """
    if len(actual) != len(expected):
        return [f"page-count: {len(actual)} != expected {len(expected)}"]
    if actual != expected:
        got, want = [p["name"] for p in actual], [p["name"] for p in expected]
        return ["page-order-mismatch: names differ" if got != want else "page-content-mismatch"]
    return []


def _format_fails(rec: Staged, fmts: Counter[str]) -> list[str]:
    """Check that an AVIF outcome holds AVIF pages only."""
    if rec["outcome"] == "avif" and set(fmts) != {images.AVIF}:
        return ["mixed-formats: " + "+".join(sorted(fmts))]
    return []


def _order_fails(names: list[str]) -> list[str]:
    """Check that the entries sort the same naturally and plainly."""
    if sorted(names, key=archive.natural_key) != sorted(names):
        return ["page-order-ambiguous: natural and lexical order differ"]
    return []


def _size_fails(rec: Staged, kept: Sequence[SourceBytes], out_bytes: int) -> list[str]:
    """Check that the lossless and size-gated AVIF outcomes are not larger than the source pages.

    A rendered chapter's lossless pages are left out: they are new images, not the source pages stored losslessly.
    """
    if rec["edits"] == "all" or not (rec["outcome"] == "lossless" or rec.get("gate") == "floor+size"):
        return []
    source_bytes = sum(q["bytes"] for q in kept)
    if rec["cover"]:  # an inserted volume cover's bytes are left out
        out_bytes -= rec["cover"]["bytes"]
    if out_bytes > source_bytes:
        return [f"output-larger-than-input: {out_bytes} > {source_bytes} page bytes"]
    return []
