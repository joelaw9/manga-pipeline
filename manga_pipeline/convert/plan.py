"""The chapter plan (SPEC "Conversion"): what convert.image.process_chapter executes for 1 chapter.

A slim builder in place of the bulk converter's planner: its route table and render specs are copied from
optimizer/plan_routes.py (volume covers and force_avif included), its page entry from optimizer/plan.py page_entry.

Inputs: the download's measured pages (images.measure_pages), the extracted page files, the junk stage's edit
(chapter_edit, checked by check_edit), the series' layout and page aspect, and the AVIF quality per encode group.
"""

import itertools
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict, final

from manga_pipeline import archive, db, edit, images, strip
from manga_pipeline.convert import pages as page_reads

# LEGACY (dropped in PR 4.5b): re-exported so existing Phase 4 callers stay untouched in PR 4.5a.
from manga_pipeline.junk.legacy_types import BandCrop, Blank, ChapterEdit, PageLayoutEdit, RemovedRange
from manga_pipeline.replies import Json

__all__ = ["BandCrop", "Blank", "ChapterEdit", "PageLayoutEdit", "RemovedRange"]

RENDERED = "rendered-avif"
AVIF_SOURCES = frozenset({images.JPEG, images.PNG, images.WEBP_LOSSLESS})  # chapters of only these: AVIF, else lossless
UNTOUCHED_SOURCES = frozenset({images.WEBP_LOSSY, images.GIF, images.AVIF})  # only these: untouched
GRAYISH = (images.GRAY, images.TINTED, images.GRAY_MARK)  # encoded without chroma
COVER_FORMATS = (images.AVIF, images.JPEG, images.PNG, images.WEBP_LOSSY)  # chapter formats a volume cover can match
QUALITY_GROUPS = ("gray", "colour")  # encode groups: 1 AVIF quality each
CLASS_RANK = {images.GRAY: 0, images.TINTED: 1, images.GRAY_MARK: 2, images.COLOUR: 3}  # rendered page = max
CHROMA_RANK = {"420": 0, "422": 1, "444": 2}  # rendered page = max
TURNED = range(2, 9)  # EXIF orientations readers apply: a rotation or mirror
EDIT_KEYS: dict[str, tuple[type[object], ...]] = {
    "drop_pages": (list,),
    "strip_removed": (list,),
    "bands": (list,),
    "join": (list,),
    "split": (bool,),
    "split_pages": (int, type(None)),
    "blank": (list,),
}
BOX_SIDES = 4  # a box: [left, top, right, bottom]
PAIR_LEN = 2  # a join entry: [page, sliver]


class EditPage(TypedDict):
    """A page as an edit names it: its name, download index, (w, h) and whether it is cover-named."""

    name: str
    index: int
    size: strip.Size
    cover: bool


class PlanPage(EditPage):
    """A plan's page (page_entry): its measured fields, what the plan reads from its file, its (w, h), cover-named.

    jpeg_feed and jpeg_gray (pages.jpeg_feed / jpeg_gray) are False for a page that is not a JPEG.
    """

    sha1: str
    format: str
    chroma: str
    jpeg_feed: bool
    jpeg_gray: bool
    bytes: int


class Drop(TypedDict):
    """A planned drop: the page (by name) left out."""

    page: str


class Crop(TypedDict):
    """A planned crop: a page (by name) cropped to its box [left, top, right, bottom], end-exclusive."""

    page: str
    box: list[int]


class Join(TypedDict):
    """A planned join: the sliver (by name) joined under its page."""

    page: str
    sliver: str


class PlannedBlank(TypedDict):
    """A planned blank: a box [left, top, right, bottom] on a page (by name) filled with fill [r, g, b].

    mask: Blank.mask (inpainted under it, or filled when flat), None for none; flat: Blank.flat, False for none.
    """

    page: str
    box: list[int]
    fill: list[int]
    mask: str | None
    flat: bool


class StripSpec(strip.RenderStrip):
    """A strip or split spec: the render strip, its cuts and a split's irregular images.

    cuts: where its output pages are cut (kept coordinates); irregular: the split images not within the snap window of
    a whole number of pages (a strip has none); resliced: a re-sliced chapter's page count, else None.
    """

    cuts: list[int]
    irregular: list[str]
    resliced: int | None


class PlannedEdits(TypedDict):
    """The edit in page names (the bulk converter's planned-edit shape); split and strip None when not planned."""

    drop: list[Drop]
    crop: list[Crop]
    join: list[Join]
    split: StripSpec | None
    strip: StripSpec | None
    blank: list[PlannedBlank]


# The "class" key (a keyword, so the functional syntax): a page class (images), the most colourful of its sources.
PageClass = TypedDict("PageClass", {"class": str})


class PartsPage(strip.PartsOutput, PageClass):
    """A rendered page stacked from its source pages' parts: its sources ("src"), class and avifenc --yuv."""

    src: list[str]
    yuv: str


class RowsPage(strip.RowsOutput, PageClass):
    """A rendered page of strip rows: its sources ("src"), class and avifenc --yuv."""

    src: list[str]
    yuv: str


type RenderPage = PartsPage | RowsPage


class PassedAvif(PageClass):
    """A volume cover's AVIF that passed the gate (image.Encoder.cover): its file, score, bytes, class and --yuv."""

    ok: Literal[True]
    path: Path
    score: float
    bytes: int
    yuv: str


class FailedAvif(PageClass):
    """A volume cover's AVIF that failed the AVIF gate (image.Encoder.cover): its score, class and --yuv; no file."""

    ok: Literal[False]
    score: float
    yuv: str


type CoverAvif = PassedAvif | FailedAvif


class VolumeCover(TypedDict):
    """A chapter's volume cover as routes reads it: its file's bytes, the page width it goes in at, its AVIF encode."""

    data: bytes
    width: int
    avif: CoverAvif


@final
class AvifCover(TypedDict):
    """An outcome's volume cover in AVIF: its AVIF that passed the gate, copied in."""

    avif: PassedAvif


@final
class EncodedCover(TypedDict):
    """An outcome's volume cover in its pages' format (JPEG, PNG or lossy WebP): encoded from data at width."""

    format: str
    data: bytes
    width: int


type OutcomeCover = AvifCover | EncodedCover


class AvifOutcome(TypedDict):
    """A planned AVIF outcome: its gate can refuse it, and a refused one moves to the plan's last outcome.

    gate "floor" or "floor+size"; edits "all" or "drops"; cover the volume cover it inserts (None: it takes none);
    pages_out its expected pages, the cover included.
    """

    outcome: Literal["avif"]
    gate: Literal["floor", "floor+size"]
    edits: Literal["all", "drops"]
    cover: OutcomeCover | None
    pages_out: int


class LastOutcome(TypedDict):
    """A plan's last outcome, lossless or untouched: it has no gate, so it always stands.

    edits "drops" (the kept pages) or "all" (a rendered plan's rendered pages, lossless); cover the volume cover it
    inserts (None: it takes none); pages_out its expected pages, the cover included.
    """

    outcome: Literal["lossless", "untouched"]
    gate: None
    edits: Literal["all", "drops"]
    cover: OutcomeCover | None
    pages_out: int


type Outcome = AvifOutcome | LastOutcome  # a planned outcome


class Outcomes(NamedTuple):
    """A plan's outcomes in the order they are tried: its AVIF outcome (None: it has none), then its last one."""

    avif: AvifOutcome | None
    last: LastOutcome


EditError = edit.EditError


DROPS_EVERY_PAGE = "the chapter edit drops every page"  # NeedsHuman's reason when nothing is left


class NeedsHuman(ValueError):  # noqa: N818  # a signal, not an error (PEP 8: the Error suffix is for errors)
    """The chapter cannot be planned and no attempt can change that (the stage makes it needs_human)."""


@dataclass(frozen=True)
class SeriesLayout:
    """A series' conversion layout (series_conversion).

    Its kind, "strip" or "pages", and its page aspects (a list) or None.
    """

    kind: str
    page_aspect: list[float] | None


@dataclass
class ChapterPlan:
    """What process_chapter executes for 1 chapter: its pages, edits, page classes, render, route and outcomes."""

    name: str
    pages: list[PlanPage]
    edits: PlannedEdits
    classes: dict[str, str]  # {page name: page class}
    quality: dict[str, int] = field(default_factory=dict)  # {encode group: AVIF q}, set once calibration chose it
    render: list[RenderPage] = field(default_factory=list)  # rendered pages

    def kept(self) -> list[PlanPage]:
        """Return the plan's pages the edit does not drop, in order."""
        dropped = {d["page"] for d in self.edits["drop"]}
        return [q for q in self.pages if q["name"] not in dropped]


@dataclass(kw_only=True)
class RoutedPlan(ChapterPlan):
    """A chapter plan with its route and outcomes (routes): what process_chapter executes."""

    route: str
    outcomes: Outcomes  # tried in order; a measured failure of the AVIF one moves to the last, which always stands
    force_avif: bool  # the volume cover needs the chapter in AVIF (its AVIF cover passed)


def check_edit(text: str) -> ChapterEdit:
    """Return the chapter_edit row's edit (JSON text) as a dict, checked.

    Checked: exactly EDIT_KEYS with their types, indexes ints, no page dropped twice, ranges ({start, end, why,
    decision?, hash?}, 0 <= start < end) and boxes of ints. Raises EditError naming what is wrong.
    """
    try:
        edit = json.loads(text)
    except (TypeError, ValueError) as e:
        msg = f"chapter_edit is not JSON: {e}"
        raise EditError(msg) from e
    _check_keys(edit)
    _check_drops(edit["drop_pages"])
    _check_strip_removed(edit["strip_removed"])
    _check_bands(edit["bands"])
    _check_joins(edit["join"])
    _check_blanks(edit["blank"])
    return edit


def read_page_aspect(series_id: int, text: str) -> list[float]:
    """Return a series' page aspects (series_conversion.page_aspect, JSON text), checked.

    RuntimeError unless they are a non-empty list of numbers.
    """
    aspect = json.loads(text)
    _check_page_aspect(series_id, aspect)
    return aspect


def series_layout(conn: db.Connection, series_id: int) -> SeriesLayout:
    """Return the series' layout and page aspects (series_conversion), the 1 reader of both.

    What convert plans a chapter with, and so what our copy's page count is planned with.
    """
    row = conn.execute(
        "SELECT layout, page_aspect FROM series_conversion WHERE series_id = %s", (series_id,)
    ).fetchone()
    if row is None:
        msg = f"series {series_id} has no layout (series_conversion)"
        raise RuntimeError(msg)
    aspect = None if row["page_aspect"] is None else read_page_aspect(series_id, row["page_aspect"])
    return SeriesLayout(row["layout"], aspect)


def _check_page_aspect(series_id: int, aspect: Json) -> None:
    if not isinstance(aspect, list) or not aspect or not all(isinstance(a, (int, float)) for a in aspect):
        msg = f"series {series_id} page_aspect must be a non-empty list of numbers, got {aspect!r}"
        raise RuntimeError(msg)


def _ints(values: Sequence[Json], what: str) -> list[int]:
    ints = [v for v in values if type(v) is int]
    if len(ints) < len(values):
        msg = f"chapter_edit {what} must hold integers, got {values!r}"
        raise EditError(msg)
    return ints


def _check_keys(edit: Json) -> None:
    """Check that the edit is a dict of exactly EDIT_KEYS, each of its type."""
    if not isinstance(edit, dict) or set(edit) != set(EDIT_KEYS):
        msg = f"chapter_edit keys must be {sorted(EDIT_KEYS)}, got {sorted(edit) if isinstance(edit, dict) else edit!r}"
        raise EditError(msg)
    for key, kinds in EDIT_KEYS.items():
        if type(edit[key]) not in kinds:
            msg = f"chapter_edit {key} must be a {' or '.join(k.__name__ for k in kinds)}, got {edit[key]!r}"
            raise EditError(msg)
    n = edit["split_pages"]
    if type(n) is int and (n < strip.RESLICE_MIN_N or edit["split"] is not True):
        msg = f"chapter_edit split_pages must be null, or {strip.RESLICE_MIN_N} or more with split true, got {n!r}"
        raise EditError(msg)


def _check_drops(drops: list[Json]) -> None:
    """drop_pages: integers, none twice."""
    _ints(drops, "drop_pages")
    if len(set(drops)) < len(drops):
        msg = f"chapter_edit drop_pages names a page twice: {drops!r}"
        raise EditError(msg)


def _signature(x: Json) -> bool:
    """Return whether x is a unit's signature text: as images.sig_to_str writes it, a finite aspect > 0, not uniform.

    Historical chapter_edit rows may carry near-uniform hashes written before unsignable widened to PHASH_THRESHOLD, so
    reading an edit refuses exact uniform tiles only; new edits never write near-uniform hashes (store.Decisions.decide
    skips unsignable units).
    """
    if not isinstance(x, str):
        return False
    try:
        sig = images.sig_from_str(x)
    except ValueError:
        return False
    tiles, aspect = sig
    return (
        images.sig_to_str(sig) == x
        and all(0 <= t < 1 << 64 for t in tiles)
        and math.isfinite(aspect)
        and aspect > 0
        and not (set(tiles) <= images.uniform_tiles())
    )


def _check_strip_removed(ranges: list[Json]) -> None:
    """strip_removed: {start, end, why, decision?, hash?} ranges of integers, 0 <= start < end.

    decision an integer; hash a signature's text, only beside a decision.
    """
    for r in ranges:
        if (
            not isinstance(r, dict)
            or not {"start", "end", "why"} <= set(r) <= {"start", "end", "why", "decision", "hash"}
            or not isinstance(r["why"], str)
            or ("decision" in r and type(r["decision"]) is not int)
            or ("hash" in r and ("decision" not in r or not _signature(r["hash"])))
        ):
            msg = f"chapter_edit strip_removed entries are {{start, end, why, decision?, hash?}}, got {r!r}"
            raise EditError(msg)
        start, end = _ints([r["start"], r["end"]], "strip_removed start / end")
        if not 0 <= start < end:
            msg = f"chapter_edit strip_removed rows {start}-{end} are not 0 <= start < end"
            raise EditError(msg)


def _check_bands(bands: list[Json]) -> None:
    """bands: {page, box: [l, t, r, b]} of integers."""
    for b in bands:
        if (
            not isinstance(b, dict)
            or set(b) != {"page", "box"}
            or not isinstance(b["box"], list)
            or len(b["box"]) != BOX_SIDES
        ):
            msg = f"chapter_edit bands entries are {{page, box: [l, t, r, b]}}, got {b!r}"
            raise EditError(msg)
        _ints([b["page"], *b["box"]], "bands page / box")


def _check_joins(joins: list[Json]) -> None:
    """join: [page, sliver] pairs of integers."""
    for pair in joins:
        if not isinstance(pair, list) or len(pair) != PAIR_LEN:
            msg = f"chapter_edit join entries are [page, sliver] pairs, got {pair!r}"
            raise EditError(msg)
        _ints(pair, "join")


def _check_blanks(blanks: list[Json]) -> None:
    """Check blank entries: {page, box: [l, t, r, b], fill: [r, g, b]} of integers, mask?, flat?.

    mask: a blank mask the size of box; flat: true, and only beside a mask.
    """
    for b in blanks:
        if (
            not isinstance(b, dict)
            or set(b) - {"mask", "flat"} != {"page", "box", "fill"}
            or not isinstance(b["box"], list)
            or len(b["box"]) != BOX_SIDES
            or not isinstance(b["fill"], list)
            or len(b["fill"]) != images.RGB_CHANNELS
        ):
            msg = (
                f"chapter_edit blank entries are {{page, box: [l, t, r, b], fill: [r, g, b], mask?, flat?}}, got {b!r}"
            )
            raise EditError(msg)
        if "flat" in b and (b["flat"] is not True or "mask" not in b):
            msg = f"chapter_edit blank flat is true and beside a mask, got {b!r}"
            raise EditError(msg)
        ints = _ints([b["page"], *b["box"], *b["fill"]], "blank page / box / fill")
        if "mask" in b:
            mask = b["mask"]
            if not isinstance(mask, str):
                msg = f"chapter_edit blank mask is a string, got {mask!r}"
                raise EditError(msg)
            try:
                images.mask_of(mask, ints[1 : 1 + BOX_SIDES])
            except ValueError as e:
                msg = f"chapter_edit blank on page {b['page']}: {e}"
                raise EditError(msg) from e


def page_entry(page: images.MeasuredPage, path: Path) -> PlanPage:
    """Return a measured page (images.measure_pages) with what the plan adds from its file.

    It adds jpeg_feed, jpeg_gray (JPEG only), size, cover-named. Raises NeedsHuman for an EXIF orientation of 2-8 (a
    rotation or mirror readers apply).
    """
    data = Path(path).read_bytes()
    fmt = page["format"]
    if fmt in (images.JPEG, images.PNG, images.WEBP_LOSSY, images.WEBP_LOSSLESS, images.JXL):
        turn = images.exif_orientation(data)
        if turn in TURNED:
            msg = f"page {page['name']} has EXIF orientation {turn} (a rotation or mirror)"
            raise NeedsHuman(msg)
    is_jpeg = fmt == images.JPEG
    return {
        "name": Path(path).name,
        "index": page["index"],
        "sha1": page["sha1"],
        "format": fmt,
        "chroma": page["chroma"],
        "jpeg_feed": is_jpeg and page_reads.jpeg_feed(data),
        "jpeg_gray": is_jpeg and page_reads.jpeg_gray(data),
        "size": (page["width"], page["height"]),
        "bytes": page["bytes"],
        "cover": archive.is_cover_name(page["name"]),
    }


def yuv_for(cls: str, source_chroma: str) -> str:
    """Return avifenc's --yuv for a page of this class: 400 for gray / tinted / gray-mark, else the source's chroma."""
    return "400" if cls in GRAYISH else source_chroma


def feeds_jpeg(entry: PlanPage, yuv: str) -> bool:
    """Return whether the AVIF encode of this page at this --yuv feeds avifenc the JPEG itself.

    A colour (not 4:0:0) encode of a JPEG jpeg_feed allows; every other encode feeds the decoded PNG.
    """
    return entry["format"] == images.JPEG and yuv != "400" and entry["jpeg_feed"]


def quality_group(yuv: str) -> str:
    """Return the encode group of a page encoded at this avifenc --yuv: gray (4:0:0) or colour."""
    return "gray" if yuv == "400" else "colour"


def route(fmts: Iterable[str]) -> str:
    """Chapter route from the set of page formats. An animated WebP is GIF class."""
    fmts = {images.GIF if f == images.WEBP_ANIMATED else f for f in fmts}
    if fmts <= AVIF_SOURCES:
        return "avif"
    if fmts <= AVIF_SOURCES | {images.WEBP_LOSSY} and fmts & AVIF_SOURCES:
        return "avif-or-untouched"  # mixed with lossy WebP: no lossless form unifies it
    if fmts <= UNTOUCHED_SOURCES:
        return "untouched"
    return "untouched-flag"  # GIF / AVIF / unknown mixed with something else (a JXL page renders: build)


def _merge_row_spans(spans: Sequence[tuple[int, int]]) -> list[list[int]]:
    """Return sorted spans with overlapping or adjacent intervals merged."""
    merged: list[list[int]] = []
    for s, e in sorted(spans):
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _strip_spec_from_ops(
    content: list[EditPage],
    dropped: set[int],
    rows_by_page: Mapping[int, Sequence[tuple[int, int]]],
    x_dir: Path,
) -> StripSpec:
    """Build a strip chapter's `StripSpec` from `remove_page` and `remove_rows` ops."""
    sizes = [q["size"] for q in content]
    rows = [strip.page_rows(images.open_flat(x_dir / q["name"])[0]) for q in content]
    st = strip.make_strip([x_dir / q["name"] for q in content], sizes, rows)
    raw_removed: list[tuple[int, int]] = []
    for q, p in zip(content, st.pages, strict=True):
        idx = q["index"]
        if idx in dropped:
            raw_removed.append((p["top"], p["top"] + p["th"]))
            continue
        for y0, y1 in rows_by_page.get(idx, ()):
            s = p["top"] + round(y0 * p["th"] / p["h"])
            e = p["top"] + round(y1 * p["th"] / p["h"])
            if e > s:
                raw_removed.append((s, e))
    removed: list[strip.RowRange] = [{"start": s, "end": e} for s, e in _merge_row_spans(raw_removed)]
    cut = strip.cut_strip(st.height, strip.find_gaps(st), removed)
    if not cut["kept"]:
        raise NeedsHuman(DROPS_EVERY_PAGE)
    pages: list[strip.NamedRows] = [
        {"name": q["name"], "top": p["top"], "th": p["th"]} for q, p in zip(content, st.pages, strict=True)
    ]
    return {
        "width": st.width,
        "pages": pages,
        "kept": cut["kept"],
        "cuts": cut["cuts"],
        "irregular": [],
        "resliced": None,
    }


def _resliced_spec_from_ops(
    content: list[EditPage],
    dropped: set[int],
    rows_by_page: Mapping[int, Sequence[tuple[int, int]]],
    pages_n: int,
) -> StripSpec:
    """Build a re-sliced chapter's `StripSpec` by intersecting original equal cuts with surviving rows."""
    if not content:
        raise NeedsHuman(DROPS_EVERY_PAGE)
    orig_width, orig_laid, orig_height = strip.strip_layout([q["size"] for q in content])
    orig_cuts = strip.page_cuts(orig_height, pages_n)
    raw_kept: list[tuple[int, int]] = []
    for q, p in zip(content, orig_laid, strict=True):
        if q["index"] in dropped:
            continue
        _, h = q["size"]
        for sy0, sy1 in edit.surviving_row_spans(h, rows_by_page.get(q["index"], ())):
            s = p["top"] + round(sy0 * p["th"] / p["h"])
            e = p["top"] + round(sy1 * p["th"] / p["h"])
            if e > s:
                raw_kept.append((s, e))
    kept = _merge_row_spans(raw_kept)
    if not kept:
        raise NeedsHuman(DROPS_EVERY_PAGE)
    cuts = [0]
    for c0, c1 in itertools.pairwise(orig_cuts):
        h_i = sum(max(0, min(b, c1) - max(a, c0)) for a, b in kept)
        if h_i > 0:
            cuts.append(cuts[-1] + h_i)
    if len(cuts) < strip.RESLICE_MIN_N:
        raise NeedsHuman(DROPS_EVERY_PAGE)
    return {
        "width": orig_width,
        "pages": [{"name": q["name"], "top": p["top"], "th": p["th"]} for q, p in zip(content, orig_laid, strict=True)],
        "kept": kept,
        "cuts": cuts,
        "irregular": [],
        "resliced": pages_n,
    }


def _stitched_spec_from_ops(
    content: list[EditPage],
    dropped: set[int],
    rows_by_page: Mapping[int, Sequence[tuple[int, int]]],
    page_aspect: list[float] | None,
) -> StripSpec:
    """Build a stitched chapter's `StripSpec` summing surviving heights per kept image."""
    kept_pages = [q for q in content if q["index"] not in dropped]
    if not kept_pages:
        raise NeedsHuman(DROPS_EVERY_PAGE)
    width, laid, _ = strip.strip_layout([q["size"] for q in kept_pages])
    all_spans: list[tuple[int, int]] = []
    heights: list[strip.Size] = []
    for q, p in zip(kept_pages, laid, strict=True):
        _, h = q["size"]
        mapped = [
            (p["top"] + round(sy0 * p["th"] / p["h"]), p["top"] + round(sy1 * p["th"] / p["h"]))
            for sy0, sy1 in edit.surviving_row_spans(h, rows_by_page.get(q["index"], ()))
        ]
        mapped = [(s, e) for s, e in mapped if e > s]
        if not mapped:
            msg = f"edit remove_rows on split page {q['name']} leaves no row of the stack"
            raise EditError(msg)
        all_spans.extend(mapped)
        heights.append((width, sum(e - s for s, e in mapped)))
    pl = strip.plan_pages([q["name"] for q in kept_pages], heights, page_aspect, pages_n=None)
    return {
        "width": width,
        "pages": [{"name": q["name"], "top": p["top"], "th": p["th"]} for q, p in zip(kept_pages, laid, strict=True)],
        "kept": _merge_row_spans(all_spans),
        "cuts": list(pl["cuts"]),
        "irregular": [i["page"] for i in pl["irregular"]],
        "resliced": None,
    }


def _split_spec_from_ops(
    content: list[EditPage],
    dropped: set[int],
    rows_by_page: Mapping[int, Sequence[tuple[int, int]]],
    pages_n: int | None,
    page_aspect: list[float] | None,
) -> StripSpec:
    """Build a divided `pages` chapter's `StripSpec` from `remove_page`, `remove_rows`, and `divide` ops."""
    if pages_n is not None:
        return _resliced_spec_from_ops(content, dropped, rows_by_page, pages_n)
    return _stitched_spec_from_ops(content, dropped, rows_by_page, page_aspect)


def _blank_from_op(op: edit.BlankOp | edit.InfillOp, page_name: str) -> PlannedBlank:
    if op["op"] == "blank":
        return {
            "page": page_name,
            "box": list(op["box"]),
            "fill": list(op["fill"]),
            "mask": op.get("mask"),
            "flat": "mask" in op,
        }
    return {
        "page": page_name,
        "box": list(op["box"]),
        "fill": [0, 0, 0],
        "mask": op["mask"],
        "flat": False,
    }


def _collect_edit_ops(
    ch_edit: edit.Edit, by_index: Mapping[int, EditPage]
) -> tuple[set[int], dict[int, list[tuple[int, int]]], list[edit.MergeOp], edit.DivideOp | None, list[PlannedBlank]]:
    dropped: set[int] = set()
    rows_by_page: dict[int, list[tuple[int, int]]] = {}
    merges: list[edit.MergeOp] = []
    divide_op: edit.DivideOp | None = None
    blanks: list[PlannedBlank] = []
    for op in ch_edit["ops"]:
        if op["op"] == "remove_page":
            dropped.add(op["page"])
        elif op["op"] == "remove_rows":
            rows_by_page.setdefault(op["page"], []).append((op["rows"][0], op["rows"][1]))
        elif op["op"] == "blank" or op["op"] == "infill":
            blanks.append(_blank_from_op(op, by_index[op["page"]]["name"]))
        elif op["op"] == "merge":
            merges.append(op)
        else:
            divide_op = op
    return dropped, rows_by_page, merges, divide_op, blanks


def _edits_from_ops(
    entries: Sequence[EditPage], ch_edit: edit.Edit, layout: SeriesLayout, files: Sequence[Path]
) -> PlannedEdits:
    """Convert a redesigned `edit.Edit` into `PlannedEdits` (page names, multi-slice crops, infill, strip/divide)."""
    edit.validate_against_pages(ch_edit, entries, layout.kind)
    by_index = {q["index"]: q for q in entries}
    content = [q for q in entries if not q["cover"]]
    dropped, rows_by_page, merges, divide_op, blanks = _collect_edit_ops(ch_edit, by_index)
    out: PlannedEdits = {"drop": [], "crop": [], "join": [], "split": None, "strip": None, "blank": blanks}
    if layout.kind == "strip":
        if content:
            out["strip"] = _strip_spec_from_ops(content, dropped, rows_by_page, files[0].parent)
        return out
    out["drop"] = [{"page": by_index[i]["name"]} for i in sorted(dropped)]
    out["join"] = [{"page": by_index[op["page"]]["name"], "sliver": by_index[op["sliver"]]["name"]} for op in merges]
    if divide_op is not None:
        out["split"] = _split_spec_from_ops(content, dropped, rows_by_page, divide_op["pages"], layout.page_aspect)
        return out
    for q in content:
        idx = q["index"]
        if idx in dropped or idx not in rows_by_page:
            continue
        w, h = q["size"]
        for sy0, sy1 in edit.surviving_row_spans(h, rows_by_page[idx]):
            out["crop"].append({"page": q["name"], "box": [0, sy0, w, sy1]})
    return out


def _edits(
    entries: Sequence[EditPage], ch_edit: edit.Edit | ChapterEdit, layout: SeriesLayout, files: Sequence[Path]
) -> PlannedEdits:
    """Return the edit in page names (the bulk converter's planned-edit shape).

    Supports both the redesigned `edit.Edit` (`_edits_from_ops`) and, temporarily during PR 4.5a, legacy `ChapterEdit`.
    """
    if "ops" in ch_edit:
        return _edits_from_ops(entries, ch_edit, layout, files)
    # LEGACY (dropped in PR 4.5b)
    return _legacy_edits(entries, ch_edit, layout, files)


def _legacy_edits(
    entries: Sequence[EditPage], edit: ChapterEdit, layout: SeriesLayout, files: Sequence[Path]
) -> PlannedEdits:
    """LEGACY (dropped in PR 4.5b): convert a legacy `ChapterEdit` into `PlannedEdits`."""
    by_index = {q["index"]: q for q in entries}

    def name(i: int, what: str) -> str:
        if i not in by_index:
            msg = f"chapter_edit {what} names page {i}, the chapter has pages 0-{len(entries) - 1}"
            raise EditError(msg)
        return by_index[i]["name"]

    content = [q for q in entries if not q["cover"]]
    out: PlannedEdits = {
        "drop": [],
        "crop": [],
        "join": [],
        "split": None,
        "strip": None,
        "blank": _blanks(entries, edit, name),
    }
    if layout.kind == "strip":
        if edit["drop_pages"] or edit["bands"] or edit["join"] or edit["split"]:
            msg = "chapter_edit of a strip chapter may hold strip_removed only"
            raise EditError(msg)
        if content:  # its pages have their files, all in 1 folder
            out["strip"] = _strip_spec(content, edit, files[0].parent)
        elif edit["strip_removed"]:
            msg = f"chapter_edit strip_removed ends past the strip's 0 rows: {edit['strip_removed']!r}"
            raise EditError(msg)
        return out
    if edit["strip_removed"]:
        msg = "chapter_edit of a page chapter holds strip_removed"
        raise EditError(msg)
    out["drop"] = [{"page": name(i, "drop_pages")} for i in edit["drop_pages"]]
    out["crop"] = [{"page": name(b["page"], "bands"), "box": b["box"]} for b in edit["bands"]]
    _check_banded(entries, edit, by_index)
    _check_joined(entries, edit)
    out["join"] = [{"page": name(a, "join"), "sliver": name(b, "join")} for a, b in edit["join"]]
    if edit["split"]:
        out["split"] = _split_spec(content, edit, out, layout.page_aspect)
    return out


def _strip_spec(content: list[EditPage], edit: ChapterEdit, x_dir: Path) -> StripSpec:
    """Return a strip chapter's strip spec ({"width", "pages", "kept", "cuts"}) over its non-cover pages (1 or more).

    The edit's removed rows taken out; x_dir: the folder of the pages' files. Raises EditError for rows past the strip,
    NeedsHuman when nothing is kept.
    """
    sizes = [q["size"] for q in content]
    rows = [strip.page_rows(images.open_flat(x_dir / q["name"])[0]) for q in content]
    st = strip.make_strip([x_dir / q["name"] for q in content], sizes, rows)
    past = [r for r in edit["strip_removed"] if r["end"] > st.height]
    if past:
        msg = f"chapter_edit strip_removed ends past the strip's {st.height} rows: {past!r}"
        raise EditError(msg)
    cut = strip.cut_strip(st.height, strip.find_gaps(st), edit["strip_removed"])
    if not cut["kept"]:
        raise NeedsHuman(DROPS_EVERY_PAGE)
    pages: list[strip.NamedRows] = [
        {"name": q["name"], "top": p["top"], "th": p["th"]} for q, p in zip(content, st.pages, strict=True)
    ]
    return {
        "width": st.width,
        "pages": pages,
        "kept": cut["kept"],
        "cuts": cut["cuts"],
        "irregular": [],
        "resliced": None,
    }


def _check_banded(entries: Sequence[EditPage], edit: ChapterEdit, by_index: dict[int, EditPage]) -> None:
    """Check that drops and bands spare cover-named pages.

    Bands name a page once, never a dropped one, with the box inside it.
    """
    banded = [b["page"] for b in edit["bands"]]
    if {q["index"] for q in entries if q["cover"]} & {*edit["drop_pages"], *banded}:
        msg = "chapter_edit drops or crops a cover-named page"
        raise EditError(msg)
    if len(set(banded)) < len(banded) or set(banded) & set(edit["drop_pages"]):
        msg = f"chapter_edit bands name a page twice or a dropped page: {edit['bands']!r}"
        raise EditError(msg)
    for b in edit["bands"]:
        (left, top, right, bottom), (w, h) = b["box"], by_index[b["page"]]["size"]
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            msg = f"chapter_edit band box {b['box']} is not inside page {b['page']} ({w} x {h})"
            raise EditError(msg)


def _check_joined(entries: Sequence[EditPage], edit: ChapterEdit) -> None:
    """Join pairs chain each page to 1 sliver, spare dropped and cover-named pages, and never form a cycle."""
    pages_, slivers = [a for a, _ in edit["join"]], [b for _, b in edit["join"]]
    if len(set(pages_)) < len(pages_) or len(set(slivers)) < len(slivers) or any(a == b for a, b in edit["join"]):
        msg = f"chapter_edit join pairs must chain each page to 1 sliver: {edit['join']!r}"
        raise EditError(msg)
    unjoinable = set(edit["drop_pages"]) | {q["index"] for q in entries if q["cover"]}
    if unjoinable & {i for pair in edit["join"] for i in pair}:
        msg = f"chapter_edit join names a dropped or cover-named page: {edit['join']!r}"
        raise EditError(msg)
    attach = dict(zip(pages_, slivers, strict=True))
    for start in attach:  # a chain must end: a cycle would never stop joining
        seen, at = {start}, start
        while at in attach:
            at = attach[at]
            if at in seen:
                msg = f"chapter_edit join pairs form a cycle: {edit['join']!r}"
                raise EditError(msg)
            seen.add(at)


def _split_spec(
    content: list[EditPage], edit: ChapterEdit, edits: PlannedEdits, page_aspect: list[float] | None
) -> StripSpec:
    """Return a split chapter's spec ({"width", "pages", "kept", "cuts", "irregular", "resliced"}).

    Its non-cover pages not dropped (edits["drop"]), each banded one's crop rows only (edits["crop"]: a box spanning its
    page's width), laid at the chapter's width; then cut: a re-sliced chapter's stack into its recorded page count
    (split_pages), else each image, as cropped, at the series' page aspect. The cuts are in kept coordinates. Raises
    EditError for a join, a drop or a band in a re-sliced chapter, or a band narrower than its page; NeedsHuman when
    every image is dropped.
    """
    if edit["join"]:
        msg = "chapter_edit of a split chapter holds a join"
        raise EditError(msg)
    if edit["split_pages"] is not None and (edit["drop_pages"] or edit["bands"]):
        msg = "chapter_edit of a re-sliced chapter holds a drop or a band"
        raise EditError(msg)
    dropped = {d["page"] for d in edits["drop"]}
    boxes = {c["page"]: c["box"] for c in edits["crop"]}
    kept = [q for q in content if q["name"] not in dropped]
    if not kept:
        raise NeedsHuman(DROPS_EVERY_PAGE)
    width, laid, _ = strip.strip_layout([q["size"] for q in kept])
    spans: list[strip.Rows] = []  # each image's rows in the stack: all of them, or its band crop's
    for q, p in zip(kept, laid, strict=True):
        box = boxes.get(q["name"])
        if box is None:
            spans.append((p["top"], p["top"] + p["th"]))
            continue
        left, top, right, bottom = box
        if left != 0 or right != q["size"][0]:
            msg = f"chapter_edit band box {box} of split page {q['name']} does not span its width"
            raise EditError(msg)
        s, e = p["top"] + round(top * p["th"] / p["h"]), p["top"] + round(bottom * p["th"] / p["h"])
        if e <= s:
            msg = f"chapter_edit band box {box} of split page {q['name']} keeps no row of the stack"
            raise EditError(msg)
        spans.append((s, e))
    rows: list[list[int]] = []
    for s, e in spans:  # adjacent spans merged: a chapter with no band keeps [[0, height]]
        if rows and rows[-1][1] == s:
            rows[-1][1] = e
        else:
            rows.append([s, e])
    heights = [(width, e - s) for s, e in spans]
    pl = strip.plan_pages([q["name"] for q in kept], heights, page_aspect, pages_n=edit["split_pages"])
    return {
        "width": width,
        "pages": [{"name": q["name"], "top": p["top"], "th": p["th"]} for q, p in zip(kept, laid, strict=True)],
        "kept": rows,
        "cuts": list(pl["cuts"]),
        "irregular": [i["page"] for i in pl["irregular"]],
        "resliced": edit["split_pages"],
    }


def _blanks(entries: Sequence[EditPage], edit: ChapterEdit, name: Callable[[int, str], str]) -> list[PlannedBlank]:
    """Return the edit's blanks (logos and badges) in page names, checked, in their order (painted in it).

    Never on a dropped or cover-named page, the box inside its page (end-exclusive) and the fill 1 RGB colour; a page
    may have several, overlapping or not.
    """
    by_index = {q["index"]: q for q in entries}
    out: list[PlannedBlank] = []
    for b in edit["blank"]:
        page = name(b["page"], "blank")
        q = by_index[b["page"]]
        if b["page"] in edit["drop_pages"] or q["cover"]:
            msg = f"chapter_edit blank on page {b['page']}: a dropped or cover-named page"
            raise EditError(msg)
        (left, top, right, bottom), (w, h) = b["box"], q["size"]
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            msg = f"chapter_edit blank box {b['box']} is not inside page {b['page']} ({w} x {h})"
            raise EditError(msg)
        if not all(0 <= v <= images.CHANNEL_MAX for v in b["fill"]):
            msg = f"chapter_edit blank fill {b['fill']} is not an RGB colour"
            raise EditError(msg)
        out.append(
            {
                "page": page,
                "box": list(b["box"]),
                "fill": list(b["fill"]),
                "mask": b.get("mask"),
                "flat": b.get("flat", False),
            }
        )
    return out


def render_pages(plan: ChapterPlan) -> list[RenderPage]:
    """Return the rendered outcome's output pages (strip.render specs) of a plan that renders (build).

    Cover-named pages first under their own stems, then 001, 002, ... (strip / split rows in kept coordinates, or
    page-format pages with their crop boxes and joined slivers). Each gets the class of the source pages it is made of
    (the most colourful), its avifenc yuv (a colour page: the fullest chroma of its colour sources) and its source
    page names ("src").
    """
    e = plan.edits
    dropped = {d["page"] for d in e["drop"]}
    by_name = {q["name"]: q for q in plan.pages}

    def classed(src: list[str]) -> tuple[str, str]:
        """Return (class, yuv) of a page made of these source pages."""
        cls = max((plan.classes[x] for x in src), key=CLASS_RANK.__getitem__)
        colour = [by_name[x]["chroma"] for x in src if plan.classes[x] == images.COLOUR]
        return cls, yuv_for(cls, max(colour, default="420", key=CHROMA_RANK.__getitem__))

    out: list[RenderPage] = []
    for q in plan.pages:
        if q["cover"] and q["name"] not in dropped:
            cls, yuv = classed([q["name"]])
            out.append(
                {
                    "name": Path(q["name"]).stem,
                    "parts": [(q["name"], None)],
                    "src": [q["name"]],
                    "class": cls,
                    "yuv": yuv,
                }
            )
    st = e["strip"] or e["split"]
    if st:
        for n, (a, b) in enumerate(zip(st["cuts"], st["cuts"][1:], strict=False), 1):
            src = [
                p["name"]
                for s, t in strip.kept_ranges(st["kept"], a, b)
                for p in st["pages"]
                if p["top"] < t and s < p["top"] + p["th"]
            ]
            src = list(dict.fromkeys(src))
            cls, yuv = classed(src)
            out.append({"name": strip.output_name(n), "rows": [a, b], "src": src, "class": cls, "yuv": yuv})
    else:
        boxes_by_page: dict[str, list[list[int]]] = {}
        for cr in e["crop"]:
            boxes_by_page.setdefault(cr["page"], []).append(cr["box"])
        attach = {j["page"]: j["sliver"] for j in e["join"]}
        slivers, n = set(attach.values()), 0
        for q in plan.pages:
            if q["cover"] or q["name"] in dropped or q["name"] in slivers:
                continue
            chain = [q["name"]]
            while chain[-1] in attach:  # a page cut into 3+ pieces joins every piece
                chain.append(attach[chain[-1]])
            n += 1
            cls, yuv = classed(chain)
            parts: list[tuple[str, Sequence[int] | None]] = [
                (x, b) for x in chain for b in (boxes_by_page.get(x) or [None])
            ]
            out.append(
                {
                    "name": strip.output_name(n),
                    "parts": parts,
                    "src": chain,
                    "class": cls,
                    "yuv": yuv,
                }
            )
    return out


def needs_conversion(fmts: Iterable[str]) -> bool:
    """Return whether a volume cover cannot match every page of these formats.

    True for a format with no cover encoding, or more than 1 format.
    """
    fmts = set(fmts)
    return bool(fmts - set(COVER_FORMATS)) or len(fmts) > 1


def cover_format(fmts: Iterable[str]) -> str | None:
    """Return the volume cover's encoding for pages of these formats: the 1 format they share, or None.

    None when needs_conversion. No pages count as AVIF.
    """
    fmts = set(fmts)
    if needs_conversion(fmts):
        return None
    return next(iter(fmts)) if fmts else images.AVIF


def routes(plan: ChapterPlan, *, cover: VolumeCover | None = None) -> RoutedPlan:
    """Return the plan with its route, force_avif and outcomes.

    Each outcome a measured attempt, a failure moving to the next, with the volume cover it inserts in it ("cover": its
    format and its passed AVIF or its data; None when it takes none) and its expected pages ("pages_out", the cover
    included). cover: None (the chapter takes no volume cover), else the volume cover with its AVIF encode. An AVIF
    cover that failed the gate goes in no AVIF outcome. A rendered plan: AVIF under the floor, else its rendered pages
    lossless (the cover as PNG). A plan that is not rendered, whose AVIF cover passed and whose non-cover pages share no
    cover format: AVIF under the floor, else untouched (force_avif).
    """
    kept = plan.kept()
    all_fmts = sorted({q["format"] for q in kept})
    src = sorted({q["format"] for q in kept if not q["cover"]})
    has_cover_page = any(Path(q["name"]).stem == archive.COVER_STEM for q in kept)

    def taken(cover_fmts: Iterable[str]) -> OutcomeCover | None:
        fmt = cover_format(cover_fmts) if cover is not None else None
        if cover is None or fmt is None:
            return None
        if fmt != images.AVIF:
            return {"format": fmt, "data": cover["data"], "width": cover["width"]}
        avif = cover["avif"]
        if avif["ok"] is False:  # the discriminant: a failed AVIF goes in no outcome
            return None
        return {"avif": avif}

    def pages_out(inserted: OutcomeCover | None, pages: int) -> int:
        replaced = 1 if inserted and has_cover_page else 0
        return pages + bool(inserted) - replaced

    def avif(gate: Literal["floor", "floor+size"], edits: Literal["all", "drops"], pages: int) -> AvifOutcome:
        inserted = taken([images.AVIF])
        return {
            "outcome": "avif",
            "gate": gate,
            "edits": edits,
            "cover": inserted,
            "pages_out": pages_out(inserted, pages),
        }

    def last(name: Literal["lossless", "untouched"]) -> LastOutcome:
        if plan.render:  # its rendered pages, as PNGs
            inserted = taken([images.PNG])
            return {
                "outcome": name,
                "gate": None,
                "edits": "all",
                "cover": inserted,
                "pages_out": pages_out(inserted, len(plan.render)),
            }
        inserted = taken(src)
        return {"outcome": name, "gate": None, "edits": "drops", "cover": inserted, "pages_out": pages_out(inserted, n)}

    n = len(kept)
    base = route(all_fmts)
    force_avif = not plan.render and cover is not None and cover["avif"]["ok"] and needs_conversion(src)
    tried, last_kind = _outcome_kinds(plan, base, n, force_avif=force_avif)
    outcomes = Outcomes(None if tried is None else avif(*tried), last(last_kind))
    carried = {f.name: getattr(plan, f.name) for f in fields(ChapterPlan)}  # the plan whole: every field of it
    return RoutedPlan(
        **carried,
        route=RENDERED if plan.render else "avif" if force_avif else base,
        outcomes=outcomes,
        force_avif=force_avif,
    )


type _AvifKind = tuple[
    Literal["floor", "floor+size"], Literal["all", "drops"], int
]  # an AVIF outcome's gate, edits, pages


def _outcome_kinds(
    plan: ChapterPlan, base: str, n: int, *, force_avif: bool
) -> tuple[_AvifKind | None, Literal["lossless", "untouched"]]:
    """Return the kind of a plan's AVIF outcome (None: it has none) and of its last one (routes).

    A rendered plan: AVIF under the floor, else its rendered pages lossless; force_avif: AVIF under the floor over the
    n kept pages, else untouched; the avif route: AVIF under the floor and the size gate, else lossless;
    avif-or-untouched: that AVIF, else untouched; any other route: untouched.
    """
    if plan.render:  # SPEC "Conversion", Route: never its original pages, which hold its junk
        return ("floor", "all", len(plan.render)), "lossless"
    if force_avif:
        return ("floor", "drops", n), "untouched"
    if base == "avif":
        return ("floor+size", "drops", n), "lossless"
    if base == "avif-or-untouched":
        return ("floor+size", "drops", n), "untouched"
    return None, "untouched"


def avif_groups(plan: RoutedPlan) -> list[str]:
    """Return the encode groups of the pages a plan's AVIF outcome encodes, sorted; [] when it has none."""
    if plan.outcomes.avif is None:
        return []
    if plan.render:
        yuvs = {r["yuv"] for r in plan.render}
    else:
        yuvs = {yuv_for(plan.classes[q["name"]], q["chroma"]) for q in plan.kept()}
    return sorted({quality_group(y) for y in yuvs})


def build(
    name: str,
    measured: Sequence[images.MeasuredPage],
    files: Sequence[Path],
    ch_edit: edit.Edit | ChapterEdit,
    layout: SeriesLayout,
) -> ChapterPlan:
    """Build the ChapterPlan of 1 chapter.

    measured: images.measure_pages of the download; files: its pages' extracted files (pages.extract_members), in the
    same order; ch_edit: redesigned `edit.Edit` (or legacy `ChapterEdit` during PR 4.5a); layout: the series'
    SeriesLayout. Raises NeedsHuman (an EXIF rotation, a strip/split edit that removes every row) and EditError.
    Route and outcomes are set after, by routes: they depend on the volume cover's AVIF encode; the quality is set by
    the caller once calibration chose it.
    """
    files = [Path(f) for f in files]
    entries = [page_entry(p, f) for p, f in zip(measured, files, strict=True)]
    plan = ChapterPlan(
        name=name,
        pages=entries,
        edits=_edits(entries, ch_edit, layout, files),
        classes={q["name"]: p["colour_class"] for q, p in zip(entries, measured, strict=True)},
    )
    if edit_renders(plan.edits) or any(q["format"] == images.JXL for q in plan.kept()):
        plan.render = render_pages(plan)  # a JPEG XL page renders: Kavita cannot show one, so none goes out as it is
    return plan


def edit_renders(edits: PlannedEdits) -> bool:
    """Return whether a planned edit makes its chapter render: crops, joins, a split, a strip or a blank.

    A blank renders so that every outcome stores its blanked pages (SPEC "Conversion").
    """
    return bool(edits["crop"] or edits["join"] or edits["split"] or edits["strip"] or edits["blank"])


def reshaped(
    pages: Sequence[images.MeasuredPage], ch_edit: edit.Edit | ChapterEdit, page_aspect: list[float] | None
) -> int:
    """Return how many fewer pages a page-layout edit's joins and split make than the images they are made of.

    pages: a download's measured pages (page rows), in order; ch_edit: redesigned `edit.Edit` (or legacy `ChapterEdit`
    during PR 4.5a); page_aspect: the series'. A join's sliver is no page; a split chapter's kept images become its cut
    pages (a stitched one's more pages than images: negative). Drops and crops change no count here (SPEC "Library
    copies"). Through _edits, as convert plans it: EditError for an edit convert would refuse, NeedsHuman for one that
    drops every image.
    """
    entries: list[EditPage] = [
        {
            "name": p["name"],
            "index": p["index"],
            "size": (p["width"], p["height"]),
            "cover": archive.is_cover_name(p["name"]),
        }
        for p in pages
    ]
    split = _edits(entries, ch_edit, SeriesLayout("pages", page_aspect), [])["split"]
    if "ops" in ch_edit:
        if split is None:
            return sum(1 for op in ch_edit["ops"] if op["op"] == "merge")
        dropped = {op["page"] for op in ch_edit["ops"] if op["op"] == "remove_page"}
        kept = sum(not q["cover"] and q["index"] not in dropped for q in entries)
        return kept - (len(split["cuts"]) - 1)
    if split is None:
        return len(ch_edit["join"])
    dropped = set(ch_edit["drop_pages"])
    kept = sum(not q["cover"] and q["index"] not in dropped for q in entries)
    return kept - (len(split["cuts"]) - 1)
