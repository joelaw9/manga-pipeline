"""`rewrite cut-strip` (SPEC "Retroactive updates", strip cuts): row ranges cut out of a published strip file.

A person names 1 or more strip-row ranges (`head:N`, `tail:N`, or `A:B`, 0-indexed, end exclusive) on a confirmed
pipeline or bulk file of a strip-layout series. Content slices (cover members excluded via `strip.content_indexes`)
are stacked at their modal width (`strip.strip_layout`); wholly covered slices are omitted and boundary slices are
cropped at native resolution and re-encoded in their own format (AVIF through `stages/convert.encoder` with series
calibrated quality and preserved `av1C` chroma, failing fast on SSIMULACRA2 failure after q90 retry; PNG lossless
preserving colour on `gray-mark` slices; any other boundary format refused). Every untouched member is copied byte for
byte (`rewrite.copy_replacing(..., replace=...)`) with `ComicInfo.xml` updated (`PageCount`, dropped/renumbered `Page`
entries, and `ImageSize`/`ImageWidth`/`ImageHeight` on rebuilt entries). Queued on the file's row (`pending_removed`,
which may be `'{}'` when no slice is omitted) and settled as a restorable replace. With `--decide`, runs a library-only
whole-strip edge scan (`scan_edges`) and judges decidable edge blocks through `page_removal.judge_units`, recording
series-scoped `block` junk decisions in 1 junk act and adding guaranteed-edge normalized rows to `pending_junk`.
`--dry-run` (`preview`) writes 1 ruled PNG per merged range under `<paths.scratch>/cut-strip/<file id>/`.
"""

import contextlib
import logging
import math
import shutil
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from manga_pipeline import (
    archive,
    comicinfo,
    config,
    db,
    errors,
    images,
    measures,
    page_removal,
    rebuild_encode,
    rewrite,
    strip,
    workflow,
)
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.convert import calibrate, image
from manga_pipeline.junk import anchored as an
from manga_pipeline.junk import band_cut, candidates, groups, ocr, sheet_draw, store, strip_units
from manga_pipeline.stages import junk as junk_stage

log = logging.getLogger(__name__)

SOURCE = "rewrite cut-strip"  # junk_decision.source written by --decide
EDGE_PAD = 2000  # extra px decoded past EDGE_PX so edge-touching gaps and blocks are exact
CONTEXT = 300  # strip rows shown above and below each merged range in --dry-run PNGs
RULER_W = 64  # dry-run row ruler column width (px)
RULER_STEP = 100  # dry-run row ruler label interval (strip rows)
RULER_TICK = 12  # dry-run ruler tick length (px)
_RANGE_PARTS = 2  # A:B, head:N, or tail:N
_NORM_WIDTH = 1000  # measures.junk / measures.strip_length reference width (px)


@dataclass(frozen=True)
class RangeSpec:
    """1 parsed RANGE argument before resolving against a strip's height: head:N, tail:N, or A:B."""

    kind: Literal["head", "tail", "abs"]
    start: int
    end: int


@dataclass(frozen=True)
class ContentSlice:
    """1 content slice of a library strip CBZ: its archive index, name, format, native size, and stacked rows."""

    archive_index: int
    name: str
    fmt: str
    width: int
    height: int
    top: int
    th: int


@dataclass(frozen=True)
class StripLayout:
    """Stacked layout of a library strip CBZ: all archive pages, content slices, modal width, height, ComicInfo."""

    all_pages: list[str]
    slices: list[ContentSlice]
    width: int
    height: int
    strip_length: int
    old_xml: bytes


@dataclass(frozen=True)
class RebuiltSlice:
    """A boundary slice to crop at native resolution and re-encode: the slice and its kept native row spans."""

    slice: ContentSlice
    kept_native: list[strip.Rows]

    @property
    def new_height(self) -> int:
        """Total height in native pixels after vertically joining kept spans."""
        return sum(hi - lo for lo, hi in self.kept_native)


@dataclass(frozen=True)
class CutPlan:
    """How merged cut ranges affect a library strip's slices: omitted, rebuilt, and untouched."""

    omitted: list[ContentSlice]
    rebuilt: list[RebuiltSlice]
    untouched: list[ContentSlice]

    @property
    def omitted_idx(self) -> set[int]:
        """Archive indexes of slices omitted from the output CBZ."""
        return {s.archive_index for s in self.omitted}

    @property
    def omitted_names(self) -> set[str]:
        """Member names of slices omitted from the output CBZ."""
        return {s.name for s in self.omitted}

    @property
    def rebuilt_idx(self) -> set[int]:
        """Archive indexes of boundary slices rebuilt in place."""
        return {r.slice.archive_index for r in self.rebuilt}


class CutBlock(NamedTuple):
    """A decidable edge block wholly inside a merged cut range: rows [start, end), edge, and signature text."""

    start: int
    end: int
    where: str
    sig: str


class MatchedUnit(NamedTuple):
    """1 matched strip unit (`why == "match"`): cut rows `[start, end)` and enclosing edge block bounds."""

    start: int
    end: int
    block_start: int
    block_end: int


_BLOCK_SPEC: page_removal.JudgeSpec[CutBlock] = page_removal.JudgeSpec(
    kind="block",
    source=SOURCE,
    key_of=lambda b: b.sig,
    lookup=lambda b, d: d("block", b.sig),
)


# ---------------------------------------------------------------- range parsing


def _ascii_int(token: str) -> int | None:
    return int(token) if token.isascii() and token.isdecimal() else None


def parse_specs(tokens: Sequence[str]) -> list[RangeSpec]:
    """Parse RANGE tokens (`head:N`, `tail:N`, or `A:B`); raise workflow.Refused (exit 2) on malformed syntax."""
    if not tokens:
        msg = "no range named"
        raise workflow.Refused(msg)
    out: list[RangeSpec] = []
    for raw in tokens:
        parts = raw.split(":")
        if len(parts) != _RANGE_PARTS:
            msg = f"{raw!r}: expected head:N, tail:N, or A:B"
            raise workflow.Refused(msg)
        left, right = parts
        if left in ("head", "tail"):
            n = _ascii_int(right)
            if n is None or n <= 0:
                msg = f"{raw!r}: {left}:N requires a positive whole number N"
                raise workflow.Refused(msg)
            out.append(RangeSpec("head", 0, n) if left == "head" else RangeSpec("tail", n, 0))
            continue
        a, b = _ascii_int(left), _ascii_int(right)
        if a is None or b is None or a >= b:
            msg = f"{raw!r}: A:B requires whole numbers with A < B"
            raise workflow.Refused(msg)
        out.append(RangeSpec("abs", a, b))
    return out


def resolve_ranges(specs: Sequence[RangeSpec], height: int) -> list[strip.Rows]:
    """Resolve specs against `height`; refuse overlaps (Refused) and out-of-bounds (CommandError); merge adjacent."""
    raw: list[strip.Rows] = []
    for sp in specs:
        if sp.kind == "head":
            s, e = 0, sp.end
        elif sp.kind == "tail":
            s, e = height - sp.start, height
        else:
            s, e = sp.start, sp.end
        if s < 0 or e > height:
            msg = f"range {s}:{e} is outside strip rows 0..{height}"
            raise errors.CommandError(msg)
        raw.append((s, e))
    raw.sort()
    merged: list[strip.Rows] = []
    for s, e in raw:
        if merged and s < merged[-1][1]:
            msg = f"overlapping ranges: {merged[-1][0]}:{merged[-1][1]} and {s}:{e}"
            raise workflow.Refused(msg)
        if merged and s == merged[-1][1]:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


# ---------------------------------------------------------------- archive layout & slice mapping


def _slice_size(arch_idx: int, name: str, data: bytes) -> tuple[int, int]:
    """Read (width, height) from slice bytes via header first, falling back to full decode; CommandError on failure."""
    size = images.dimensions(data)
    if size is not None:
        return size
    try:
        return images.open_image(data)[0].size
    except band_cut.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"slice {arch_idx} ({name}) cannot be decoded: {e}"
        raise errors.CommandError(msg) from e


def read_strip(source: Path, *, require_comicinfo: bool = True) -> StripLayout:
    """Read a library strip CBZ's content slices (headers 1 member at a time) and optional ComicInfo.xml."""
    if not errors.exists(source):
        msg = f"its library file {source} is missing"
        raise errors.CommandError(msg)
    try:
        with zipfile.ZipFile(source) as z:
            all_pages = archive.archive_pages(z.namelist())
            if require_comicinfo:
                old_xml = archive.read_comicinfo_zip(z)
                if old_xml is None:
                    msg = f"its library file {source} holds no ComicInfo.xml"
                    raise errors.CommandError(msg)
            else:
                old_xml = b""
            content_idx = strip.content_indexes(all_pages)
            if not content_idx:
                msg = f"its library file {source} holds no content slices (cover-only or empty)"
                raise errors.CommandError(msg)
            raw_info: list[tuple[int, str, str, int, int]] = []
            for arch_idx in content_idx:
                name = all_pages[arch_idx]
                data = z.read(name)
                fmt = rebuild_encode.detect_format(data)
                w, h = _slice_size(arch_idx, name, data)
                raw_info.append((arch_idx, name, fmt, w, h))
    except archive.UNREADABLE as e:
        msg = f"its library file {source} cannot be read: {e}"
        raise errors.CommandError(msg) from e
    sizes = [(w, h) for _, _, _, w, h in raw_info]
    width, laid, height = strip.strip_layout(sizes)
    slices = [
        ContentSlice(arch_idx, name, fmt, w, h, p["top"], p["th"])
        for (arch_idx, name, fmt, w, h), p in zip(raw_info, laid, strict=True)
    ]
    lib_len = measures.strip_length([{"width": s.width, "height": s.height} for s in slices])
    return StripLayout(all_pages, slices, width, height, lib_len, old_xml)


def _map_native_spans(s: ContentSlice, kept_strip: Sequence[strip.Rows], strip_width: int) -> list[strip.Rows]:
    """Map kept strip-row spans inside slice `s` back to native row spans in [0, s.height]."""
    out: list[strip.Rows] = []
    for lo, hi in kept_strip:
        if s.width == strip_width and s.th == s.height:
            n_lo, n_hi = lo - s.top, hi - s.top
        else:
            n_lo = max(0, min(s.height, round((lo - s.top) * s.height / s.th)))
            n_hi = max(0, min(s.height, round((hi - s.top) * s.height / s.th)))
        if n_hi > n_lo:
            if out and n_lo <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], n_hi))
            else:
                out.append((n_lo, n_hi))
    return out


def plan_slice_cuts(layout: StripLayout, cut_ranges: Sequence[strip.Rows]) -> CutPlan:
    """Classify each content slice as untouched, omitted, or rebuilt; refuse empty result or non-AVIF/PNG boundary."""
    omitted: list[ContentSlice] = []
    rebuilt: list[RebuiltSlice] = []
    untouched: list[ContentSlice] = []
    for s in layout.slices:
        end = s.top + s.th
        kept_strip = an.uncovered(s.top, end, cut_ranges)
        if kept_strip == [(s.top, end)]:
            untouched.append(s)
            continue
        if not kept_strip:
            omitted.append(s)
            continue
        kept_native = _map_native_spans(s, kept_strip, layout.width)
        if not kept_native:
            omitted.append(s)
        elif kept_native == [(0, s.height)]:
            untouched.append(s)
        else:
            rebuilt.append(RebuiltSlice(s, kept_native))
    if not untouched and not rebuilt:
        msg = "cut ranges would leave no content rows"
        raise errors.CommandError(msg)
    if not omitted and not rebuilt:
        msg = "cut ranges would not remove any native rows"
        raise errors.CommandError(msg)
    for r in rebuilt:
        rebuild_encode.check_format(
            r.slice.archive_index,
            r.slice.name,
            r.slice.fmt,
            allowed=rebuild_encode.STRIP_FORMATS,
            unit_label="slice",
        )
    return CutPlan(omitted, rebuilt, untouched)


# ---------------------------------------------------------------- whole-strip edge scan (reusable by Phase 4)


def _decode_slice_at_width(z: zipfile.ZipFile, s: ContentSlice, width: int) -> Image.Image:
    """Decode 1 content slice from `z` onto white RGB and resize to modal `width` if needed."""
    try:
        im = images.open_flat(z.read(s.name))[0].convert("RGB")
    except band_cut.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"slice {s.archive_index} ({s.name}) cannot be decoded: {e}"
        raise errors.CommandError(msg) from e
    return im if im.width == width else im.resize((width, s.th), Image.Resampling.LANCZOS)


def _stack_slices(
    slices: Sequence[ContentSlice],
    decoded: Mapping[int, Image.Image],
    width: int,
    start: int,
    end: int,
) -> Image.Image:
    """Vertically paste decoded content slices covering strip rows [start, end) into 1 RGB image."""
    out = Image.new("RGB", (width, end - start), "white")
    for s in slices:
        lo, hi = max(start, s.top), min(end, s.top + s.th)
        if lo >= hi:
            continue
        im = decoded[s.archive_index]
        out.paste(im.crop((0, lo - s.top, width, hi - s.top)), (0, lo - start))
    return out


def _edge_chunk_bounds(z: zipfile.ZipFile, layout: StripLayout) -> tuple[int, int, int, int, dict[int, Image.Image]]:
    """Decode edge slices from head through EDGE_PX+EDGE_PAD and symmetrically from tail until a blank row.

    Returns (head_idx, head_end, tail_idx, tail_start, decoded_by_archive_index).
    """
    slices, w, h = layout.slices, layout.width, layout.height
    head_lim = min(h, strip_units.EDGE_PX + EDGE_PAD)
    tail_lim = max(0, h - strip_units.EDGE_PX - EDGE_PAD)
    decoded: dict[int, Image.Image] = {}
    row_profiles: dict[int, NDArray[np.bool_]] = {}

    def get_rows(idx: int) -> NDArray[np.bool_]:
        s = slices[idx]
        if s.archive_index not in decoded:
            decoded[s.archive_index] = _decode_slice_at_width(z, s, w)
        if idx not in row_profiles:
            row_profiles[idx] = strip.page_rows(decoded[s.archive_index])
        return row_profiles[idx]

    head_idx = 0
    for idx, s in enumerate(slices):
        r = get_rows(idx)
        head_idx = idx
        if s.top + s.th >= head_lim and bool(r[-1]):
            break
    head_end = slices[head_idx].top + slices[head_idx].th

    n = len(slices)
    tail_idx = n
    for idx in range(n - 1, -1, -1):
        if idx <= head_idx:
            tail_idx = idx
            break
        s = slices[idx]
        r = get_rows(idx)
        tail_idx = idx
        if s.top <= tail_lim and bool(r[0]):
            break
    tail_start = slices[tail_idx].top if tail_idx < n else h
    return head_idx, head_end, tail_idx, tail_start, decoded


def scan_edges(source: Path, layout: StripLayout | None = None) -> strip_units.StripScan:
    """Run a library-only whole-strip edge scan without OCR, logo scan, disk extraction, or middle-slice decoding.

    Matches the measured `whole_strip` construction: decodes head slices through EDGE_PX + EDGE_PAD until a blank row
    and symmetrically from tail. Short strips (`head_end >= tail_start`) stack once; long strips run `strip.page_rows`
    once on each stacked edge chunk with synthetic non-blank (`np.zeros`) filling `[head_end, tail_start)` so no
    artificial gap forms at seams. Reusable by Phase 4 (`junk sweep`).
    """
    laid = read_strip(source) if layout is None else layout
    w, h = laid.width, laid.height
    try:
        with zipfile.ZipFile(source) as z:
            head_idx, head_end, tail_idx, tail_start, decoded = _edge_chunk_bounds(z, laid)
            if head_end >= tail_start:
                for s in laid.slices:
                    if s.archive_index not in decoded:
                        decoded[s.archive_index] = _decode_slice_at_width(z, s, w)
    except archive.UNREADABLE as e:
        msg = f"its library file {source} cannot be read: {e}"
        raise errors.CommandError(msg) from e
    if head_end >= tail_start:
        full_im = _stack_slices(laid.slices, decoded, w, 0, h)
        st = strip.make_strip(["whole"], [(w, h)], [strip.page_rows(full_im)])

        def render_full(start: int, end: int) -> Image.Image:
            return full_im.crop((0, start, w, end))

        return strip_units.scan(st, ocr_texts=None, render=render_full, include_middle=False)
    head_im = _stack_slices(laid.slices[: head_idx + 1], decoded, w, 0, head_end)
    tail_im = _stack_slices(laid.slices[tail_idx:], decoded, w, tail_start, h)
    mid_h = tail_start - head_end
    mid_n = max(1, round(mid_h * strip.RESTITCH["analysis_width"] / w))
    st = strip.make_strip(
        ["head", "mid", "tail"],
        [(w, head_end), (w, mid_h), (w, h - tail_start)],
        [strip.page_rows(head_im), np.zeros(mid_n, dtype=bool), strip.page_rows(tail_im)],
    )

    def render_edges(start: int, end: int) -> Image.Image:
        if end <= head_end:
            return head_im.crop((0, start, w, end))
        if start >= tail_start:
            return tail_im.crop((0, start - tail_start, w, end - tail_start))
        msg = f"edge scan requested un-decoded middle rows {start}:{end} (decoded 0:{head_end} and {tail_start}:{h})"
        raise ValueError(msg)

    return strip_units.scan(st, ocr_texts=None, render=render_edges, include_middle=False)


# ---------------------------------------------------------------- --decide blocks & guaranteed edge window


def decide_blocks(scan: strip_units.StripScan, cut_ranges: Sequence[strip.Rows]) -> tuple[list[CutBlock], list[str]]:
    """Return (decidable edge blocks wholly inside merged cut ranges, notes for non-decided units and ranges)."""
    height = scan["height"]
    stub = strip.Strip([], scan["width"], height, np.empty(0, dtype=bool), 0.0, np.empty(0, dtype=np.float64))
    all_blocks = strip.content_blocks(stub, ((g[0], g[1]) for g in scan["gaps"]))
    edge_by_rows = {(b["start"], b["end"]): b for b in scan["blocks"]}
    decidable: list[CutBlock] = []
    notes: list[str] = []
    seen_blocks: set[strip.Rows] = set()
    for cs, ce in cut_ranges:
        if cs >= strip_units.EDGE_PX and ce <= height - strip_units.EDGE_PX:
            notes.append(f"range {cs}:{ce}: outside the {strip_units.EDGE_PX} px edge window: cut with no decision")
            continue
        overlaps = [(bs, be) for bs, be in all_blocks if bs < ce and cs < be]
        if not overlaps:
            notes.append(f"range {cs}:{ce}: blank rows only (no content block): cut with no decision")
            continue
        for bs, be in overlaps:
            if (bs, be) in seen_blocks:
                continue
            seen_blocks.add((bs, be))
            where = strip.edge_region(bs, be, height, strip_units.EDGE_PX)
            if bs < cs or be > ce:
                notes.append(f"block {bs}:{be}: only partly covered by cut range {cs}:{ce}: cut with no decision")
            elif where is None:
                notes.append(f"block {bs}:{be}: outside the {strip_units.EDGE_PX} px edge window: cut with no decision")
            elif be - bs < strip.MIN_EDGE_BLOCK_PX:
                notes.append(
                    f"block {bs}:{be} ({where}): under {strip.MIN_EDGE_BLOCK_PX} px ({be - bs} px): "
                    "cut with no decision"
                )
            elif (bs, be) not in edge_by_rows:
                notes.append(f"block {bs}:{be} ({where}): uniform (no key): cut with no decision")
            else:
                decidable.append(CutBlock(bs, be, where, edge_by_rows[(bs, be)]["sig"]))
    return decidable, notes


def guaranteed_edge(file: db.Row, width: int, height: int, lib_strip_length: int) -> int:
    """Return max px from either library strip end guaranteed inside the download's EDGE_PX window (0 = none).

    Joined files return 0. Non-joined pipeline files narrow EDGE_PX by `ceil((strip_length - lib_strip_length) *
    width / 1000)`. Non-joined bulk files (whose `strip_length` is absent or measured from the library file by
    validation) guarantee EDGE_PX only when `previous is None` and `junk == 0`, else 0.
    """
    if file["joined_parts"] is not None or width <= 0 or height <= 0:
        return 0
    if file["origin"] == "pipeline" and file["strip_length"] is not None:
        lost_norm = max(0.0, float(file["strip_length"]) - float(lib_strip_length))
        shift_px = math.ceil(lost_norm * width / _NORM_WIDTH)
        return max(0, strip_units.EDGE_PX - shift_px)
    if file["origin"] == "bulk" and file["previous"] is None and file["junk"] == 0:
        return strip_units.EDGE_PX
    return 0


def in_guaranteed_edge(start: int, end: int, height: int, margin: int) -> bool:
    """Return whether library strip rows [start, end) lie within `margin` px of the head or tail."""
    return margin > 0 and (end <= margin or start >= height - margin)


def _format_verdict(
    v: page_removal.JudgedUnit[CutBlock],
    series_key: str,
    *,
    written_id: int | None = None,
    guaranteed: bool = True,
) -> str:
    """Format 1 per-block `--decide` verdict line (for `run`, refusal errors, and `--dry-run --decide`)."""
    b = v.unit
    prefix = f"block {b.start}:{b.end} ({b.where})"
    note = (
        " (not counted in this file's junk: not guaranteed inside the download's edge window)"
        if not guaranteed and v.kind in ("new", "decided", "same_key")
        else ""
    )
    if v.kind == "no_key":
        return f"{prefix}: uniform or unsignable (no key): cut with no decision"
    if v.kind == "same_key":
        return f"{prefix}: matches an earlier block's decision in this run: no second decision{note}"
    if v.kind == "decided" and v.deciding is not None:
        return f"{prefix}: already decided by decision {v.deciding['id']} (junk): no new decision{note}"
    if v.kind == "refused" and v.deciding is not None:
        return f"{prefix}: kept: {store.covered_text(v.deciding, series_key)}"
    if written_id is not None:
        retired = f" (retired ml decision {v.retire_ml})" if v.retire_ml is not None else ""
        return f"{prefix}: recorded block junk decision {written_id}{retired}{note}"
    retiring = f" (retiring ml decision {v.retire_ml})" if v.retire_ml is not None else ""
    return f"{prefix}: would record a block junk decision{retiring}{note}"


def _check_refused(verdicts: Sequence[page_removal.JudgedUnit[CutBlock]], series_key: str) -> None:
    """Raise errors.CommandError naming every keep-refused block when any verdict is refused."""
    refused = [v for v in verdicts if v.kind == "refused"]
    if refused:
        msg = "\n".join(_format_verdict(v, series_key) for v in refused)
        raise errors.CommandError(msg)


# ---------------------------------------------------------------- boundary slice cropping & re-encoding


def _crop_slice(im: Image.Image, spans: Sequence[strip.Rows]) -> Image.Image:
    """Crop `im` to native-row spans [(lo, hi)] and stack vertically."""
    w = im.width
    if len(spans) == 1:
        lo, hi = spans[0]
        return im.crop((0, lo, w, hi))
    total_h = sum(hi - lo for lo, hi in spans)
    cropped = Image.new(im.mode, (w, total_h))
    y = 0
    for lo, hi in spans:
        cropped.paste(im.crop((0, lo, w, hi)), (0, y))
        y += hi - lo
    return cropped


def _encode_opts(
    file_id: int,
    get_encoder: Callable[[], image.Encoder] | None = None,
) -> rebuild_encode.EncodeOptions:
    return rebuild_encode.EncodeOptions(
        file_id=file_id,
        unit_label="slice",
        scratch_prefix="cut-strip-work-",
        allowed_formats=rebuild_encode.STRIP_FORMATS,
        get_encoder=get_encoder,
    )


def _encode_rebuilt(
    cfg: config.Config,
    source: Path,
    rebuilt: Sequence[RebuiltSlice],
    cal_q: Mapping[str, int],
    opts: rebuild_encode.EncodeOptions,
) -> tuple[dict[str, bytes], dict[int, tuple[int, int, int]]]:
    """Crop and re-encode every boundary slice via `rebuild_encode.encode_rebuilt`."""
    if not rebuilt:
        return {}, {}
    with workflow.share_errors():
        try:
            with zipfile.ZipFile(source) as z:
                raw_by_name = {r.slice.name: z.read(r.slice.name) for r in rebuilt}
        except archive.UNREADABLE as e:
            msg = f"its library file {source} cannot be read: {e}"
            raise errors.CommandError(msg) from e
    members: list[rebuild_encode.RebuiltMember] = []
    for r in rebuilt:
        orig = raw_by_name[r.slice.name]
        try:
            im, _ = images.open_image(orig)
        except band_cut.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            msg = f"slice {r.slice.archive_index} ({r.slice.name}) cannot be decoded: {e}"
            raise errors.CommandError(msg) from e
        members.append(
            rebuild_encode.RebuiltMember(
                archive_index=r.slice.archive_index,
                name=r.slice.name,
                image=_crop_slice(im, r.kept_native),
                fmt=r.slice.fmt,
                raw_source=orig,
            )
        )
    return rebuild_encode.encode_rebuilt(cfg, members, cal_q, opts)


# ---------------------------------------------------------------- ComicInfo rebuild


def _parse_comicinfo(old_xml: bytes, omitted_idx: set[int]) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Validate old ComicInfo.xml fields and Page entry indexes early (CommandError on unparseable XML)."""
    try:
        fields = comicinfo.valid_fields(old_xml)
        entries = comicinfo.read_pages(old_xml)
        page_removal.renumbered(entries, omitted_idx)  # validates every Image attribute parses as int
    except comicinfo.UNPARSEABLE as e:
        msg = f"its ComicInfo.xml cannot be rebuilt: {e}"
        raise errors.CommandError(msg) from e
    return fields, entries


def _build_comicinfo(
    old_fields: Mapping[str, str],
    old_entries: Sequence[dict[str, str]],
    omitted_idx: set[int],
    rebuilt_meta: Mapping[int, tuple[int, int, int]],
    new_page_count: int,
) -> bytes:
    """Build updated ComicInfo.xml: PageCount, dropped/renumbered Pages, and rebuilt ImageSize/Width/Height."""
    updated: list[dict[str, str]] = []
    for e in old_entries:
        idx = int(e["Image"])
        if idx in rebuilt_meta:
            nbytes, w, h = rebuilt_meta[idx]
            updated.append(e | {"ImageSize": str(nbytes), "ImageWidth": str(w), "ImageHeight": str(h)})
        else:
            updated.append(e)
    entries = page_removal.renumbered(updated, omitted_idx)
    try:
        return comicinfo.build(dict(old_fields) | {"PageCount": str(new_page_count)}, entries)
    except comicinfo.UNPARSEABLE as e:
        msg = f"its ComicInfo.xml cannot be rebuilt: {e}"
        raise errors.CommandError(msg) from e


# ---------------------------------------------------------------- dry-run PNG drawing


def _render_window(source: Path, layout: StripLayout, lo: int, hi: int) -> Image.Image:
    """Render strip rows [lo, hi) by decoding only the content slices overlapping [lo, hi)."""
    overlapping = [s for s in layout.slices if s.top < hi and s.top + s.th > lo]
    try:
        with zipfile.ZipFile(source) as z:
            decoded = {s.archive_index: _decode_slice_at_width(z, s, layout.width) for s in overlapping}
    except archive.UNREADABLE as e:
        msg = f"its library file {source} cannot be read: {e}"
        raise errors.CommandError(msg) from e
    return _stack_slices(overlapping, decoded, layout.width, lo, hi)


def _draw_preview_sheet(strip_im: Image.Image, lo: int, hi: int, cut_range: strip.Rows) -> Image.Image:
    """Draw 1 ruled preview PNG showing [lo, hi) with cut_range washed grey, ruler every 100 px, and red cut lines."""
    scale = min(1.0, (groups.SHEET_LONG_EDGE - RULER_W) / strip_im.width)
    img_w = max(1, round(strip_im.width * scale))
    img_h = max(1, round((hi - lo) * scale))
    pg = sheet_draw.SheetPage(lo, hi, scale, img_h)
    resized = strip_im.resize((img_w, img_h), Image.Resampling.LANCZOS) if scale < 1.0 else strip_im.copy()
    sheet_draw.washed(resized, pg, [cut_range])
    sheet = Image.new("RGB", (RULER_W + img_w, img_h), "white")
    sheet.paste(resized, (RULER_W, 0))
    draw = ImageDraw.Draw(sheet)
    font = sheet_draw.font()
    for r in range(-(-pg.a // RULER_STEP) * RULER_STEP, pg.b + 1, RULER_STEP):
        if pg.a <= r <= pg.b:
            y = pg.y(r)
            draw.line((RULER_W - RULER_TICK, y, RULER_W - 1, y), fill="black")
            draw.text((2, max(0, y - sheet_draw.FONT_PX // 2)), str(r), fill="black", font=font)
    cs, ce = cut_range
    for y in (pg.y(cs), pg.bottom(ce)):
        draw.line((RULER_W, y, RULER_W + img_w - 1, y), fill=sheet_draw.RED, width=2)
    return sheet


# ---------------------------------------------------------------- public entry points


def _command_text(file_id: int, ranges: Sequence[str]) -> str:
    """Return the junk_act.command text for a `rewrite cut-strip --decide` act."""
    return " ".join(["rewrite cut-strip", str(file_id), *ranges, "--decide"])


def _summary_lines(file_id: int, cut_ranges: Sequence[strip.Rows], cut_plan: CutPlan) -> list[str]:
    total_px = sum(e - s for s, e in cut_ranges)
    rng_text = ", ".join(f"{s}:{e}" for s, e in cut_ranges)
    lines = [
        (
            f"file {file_id}: cutting {total_px} px ({rng_text}): "
            f"dropping {len(cut_plan.omitted)} slice(s), re-encoding {len(cut_plan.rebuilt)} slice(s)"
        )
    ]
    if cut_plan.omitted:
        lines.append(f"drop {len(cut_plan.omitted)} slice(s): {', '.join(s.name for s in cut_plan.omitted)}")
    if cut_plan.rebuilt:
        desc = ", ".join(
            f"{r.slice.name} ({r.slice.fmt}, {r.slice.width}x{r.slice.height} -> {r.slice.width}x{r.new_height})"
            for r in cut_plan.rebuilt
        )
        lines.append(f"re-encode {len(cut_plan.rebuilt)} slice(s): {desc}")
    return lines


@dataclass(frozen=True)
class _QueueInputs:
    first: db.Row
    layout: StripLayout
    cut_plan: CutPlan
    seen: kavita_client.SeriesFile
    staged: Path
    size: int
    blocks: list[CutBlock]
    decide: bool
    cmd_text: str
    images_by_key: Mapping[str, str]
    matched_units: Sequence[MatchedUnit] = ()
    cap: int | None = None


@dataclass(frozen=True)
class _QueueOutcome:
    key: str
    act: int | None
    verdicts: list[page_removal.JudgedUnit[CutBlock]]
    written_ids: dict[strip.Rows, int]
    margin: int
    used_folders: set[str]


def _build_media(
    cfg: config.Config,
    source: Path,
    layout: StripLayout,
    series_key_: str,
    verdicts: Sequence[page_removal.JudgedUnit[CutBlock]],
) -> dict[str, page_removal.DecidedMedia]:
    """Decode overlapping slices once, build unit/context images, and run batched OCR for `"new"` cut blocks."""
    new_items = [(v.key, v.unit) for v in verdicts if v.kind == "new" and v.key is not None]
    if not new_items:
        return {}
    windows = [
        (max(0, b.start - candidates.CONTEXT_PX), min(layout.height, b.end + candidates.CONTEXT_PX))
        for _, b in new_items
    ]
    overlapping = [s for s in layout.slices if any(s.top < hi and s.top + s.th > lo for lo, hi in windows)]
    with workflow.share_errors():
        try:
            with zipfile.ZipFile(source) as z:
                decoded = {s.archive_index: _decode_slice_at_width(z, s, layout.width) for s in overlapping}
        except archive.UNREADABLE as e:
            msg = f"its library file {source} cannot be read: {e}"
            raise errors.CommandError(msg) from e
    unit_ims: list[Image.Image] = []
    context_ims: list[Image.Image] = []
    for (_, b), (lo, hi) in zip(new_items, windows, strict=True):
        near_slices = [s for s in overlapping if s.top < hi and s.top + s.th > lo]
        ctx_strip = _stack_slices(near_slices, decoded, layout.width, lo, hi)
        unit_ims.append(ctx_strip.crop((0, b.start - lo, layout.width, b.end - lo)))
        context_ims.append(junk_stage.strip_context(ctx_strip, (lo, hi), (b.start, b.end), []))
    try:
        texts = ocr.texts(unit_ims, cfg["junk"]["ocr_device"], cfg["junk"]["ocr_workers"])
    except ocr.OcrError as e:
        _, b = new_items[e.index]
        msg = f"OCR of strip rows {b.start}-{b.end} failed: {type(e.cause).__name__}: {e.cause}"
        raise errors.CommandError(msg) from e
    media: dict[str, page_removal.DecidedMedia] = {}
    for (key, b), unit_im, context_im, txt in zip(new_items, unit_ims, context_ims, texts, strict=True):
        info = candidates.decided_info(
            series_key_,
            "block",
            SOURCE,
            txt,
            {"where": b.where, "rows": [b.start, b.end], "height": layout.height},
        )
        media[key] = page_removal.DecidedMedia(unit_im, context_im, info)
    return media


def _queue_cut(cfg: config.Config, conn: db.Connection, inp: _QueueInputs) -> _QueueOutcome:
    with db.transaction(conn):
        now = page_removal.rechecked(cfg, conn, inp.first, layout="strip")
        if inp.cap is not None:
            rewrite.check_cap(conn, inp.cap)
        key = ""
        verdicts: list[page_removal.JudgedUnit[CutBlock]] = []
        margin = 0
        pending_junk: float | None = None
        if inp.decide:
            key = page_removal.series_key(now)
            verdicts = page_removal.judge_units(store.index(conn), key, inp.blocks, _BLOCK_SPEC)
            _check_refused(verdicts, key)
            margin = guaranteed_edge(now, inp.layout.width, inp.layout.height, inp.layout.strip_length)
            guaranteed_rows = sum(
                v.unit.end - v.unit.start
                for v in verdicts
                if v.kind in ("new", "decided", "same_key")
                and in_guaranteed_edge(v.unit.start, v.unit.end, inp.layout.height, margin)
            )
            pending_junk = (guaranteed_rows * _NORM_WIDTH / inp.layout.width) if guaranteed_rows > 0 else None
        elif inp.matched_units:
            margin = guaranteed_edge(now, inp.layout.width, inp.layout.height, inp.layout.strip_length)
            guaranteed_rows = sum(
                u.end - u.start
                for u in inp.matched_units
                if in_guaranteed_edge(u.block_start, u.block_end, inp.layout.height, margin)
            )
            pending_junk = (guaranteed_rows * _NORM_WIDTH / inp.layout.width) if guaranteed_rows > 0 else None
        pending = page_removal.build_pending(
            cfg,
            now,
            inp.seen,
            page_removal.PendingEdit(
                staged=inp.staged,
                size=inp.size,
                all_pages=inp.layout.all_pages,
                removed=sorted(inp.cut_plan.omitted_idx),
                rebuilt_idx=inp.cut_plan.rebuilt_idx,
                junk=pending_junk,
            ),
        )
        rewrite.queue_pending(conn, now["id"], pending)
        act: int | None = None
        written_ids: dict[strip.Rows, int] = {}
        used_folders: set[str] = set()
        if inp.decide:
            act_info = page_removal.DecisionAct(key, _BLOCK_SPEC, inp.cmd_text, inp.images_by_key)
            act, written_pairs, used_folders = page_removal.write_decisions(conn, verdicts, act_info)
            written_ids = {(u.start, u.end): did for u, did in written_pairs}
    return _QueueOutcome(
        key=key, act=act, verdicts=verdicts, written_ids=written_ids, margin=margin, used_folders=used_folders
    )


def _check_cut_ranges(cut_ranges: Sequence[strip.Rows], height: int) -> None:
    """Validate sweep-supplied strip ranges: non-empty, within `[0, height]`, sorted and strictly disjoint."""
    if not cut_ranges:
        msg = "no cut ranges"
        raise errors.CommandError(msg)
    prev_end: int | None = None
    for s, e in cut_ranges:
        if not (0 <= s < e <= height):
            msg = f"range {s}:{e} is outside strip rows 0..{height}"
            raise errors.CommandError(msg)
        if prev_end is not None and s <= prev_end:
            msg = f"ranges must be sorted and strictly disjoint: {prev_end} vs {s}:{e}"
            raise errors.CommandError(msg)
        prev_end = e


@dataclass(frozen=True)
class _StagePlan:
    first: db.Row
    source: Path
    layout: StripLayout
    cut_plan: CutPlan
    old_fields: Mapping[str, str]
    old_entries: Sequence[dict[str, str]]
    blocks: list[CutBlock]
    decide: bool
    cmd_text: str
    series_key: str = ""
    pre_verdicts: Sequence[page_removal.JudgedUnit[CutBlock]] = ()
    matched_units: Sequence[MatchedUnit] = ()
    listing: Mapping[Path, kavita_client.SeriesFile] | None = None
    cap: int | None = None
    get_encoder: Callable[[], image.Encoder] | None = None


def _stage_and_queue(ctx: workflow.Context, file_id: int, plan: _StagePlan) -> _QueueOutcome:
    """Verify Kavita page count, build decide media, re-encode slices, stage CBZ + images, and queue atomically."""
    cfg, conn = ctx.cfg, ctx.conn
    seen = page_removal.listed(ctx, plan.first, plan.source, listing=plan.listing)
    if seen["pages"] != len(plan.layout.all_pages):
        msg = (
            f"Kavita lists {seen['pages']} pages, the library file holds {len(plan.layout.all_pages)}: "
            "let Kavita read it first"
        )
        raise errors.CommandError(msg)
    media_by_key = (
        _build_media(cfg, plan.source, plan.layout, plan.series_key, plan.pre_verdicts) if plan.decide else {}
    )
    cal_q = calibrate.quality(calibrate.rows(conn, plan.first["series_id"]))
    replaced_bytes, rebuilt_meta = _encode_rebuilt(
        cfg, plan.source, plan.cut_plan.rebuilt, cal_q, _encode_opts(file_id, plan.get_encoder)
    )
    new_page_count = len(plan.layout.all_pages) - len(plan.cut_plan.omitted_idx)
    new_xml = _build_comicinfo(
        plan.old_fields, plan.old_entries, plan.cut_plan.omitted_idx, rebuilt_meta, new_page_count
    )
    staged = config.abs_path(cfg["paths"]["staging"]) / f"cut-strip-{file_id}-{uuid.uuid4().hex}.cbz"
    staged_images: dict[str, str] = {}
    try:
        if media_by_key:
            staged_images = page_removal.stage_decision_images(cfg, plan.series_key, file_id, "block", media_by_key)
        size = page_removal.stage_copy(
            plan.source, staged, new_xml, omit=plan.cut_plan.omitted_names, replace=replaced_bytes
        )
        outcome = _queue_cut(
            cfg,
            conn,
            _QueueInputs(
                first=plan.first,
                layout=plan.layout,
                cut_plan=plan.cut_plan,
                seen=seen,
                staged=staged,
                size=size,
                blocks=plan.blocks,
                decide=plan.decide,
                cmd_text=plan.cmd_text,
                images_by_key=staged_images,
                matched_units=plan.matched_units,
                cap=plan.cap,
            ),
        )
    except BaseException:
        with contextlib.suppress(OSError):
            staged.unlink(missing_ok=True)
        page_removal.cleanup_decision_images(cfg, staged_images.values())
        raise
    page_removal.cleanup_decision_images(cfg, set(staged_images.values()) - outcome.used_folders)
    return outcome


def run(ctx: workflow.Context, file_id: int, ranges: Sequence[str], *, decide: bool = False) -> list[str]:
    """Queue cutting row ranges out of a published strip file; return the output lines.

    workflow.Refused (exit 2) at export.retention_days 0 or on malformed/overlapping ranges; errors.CommandError
    (exit 1) when not queued; Unreachable from the share or Kavita stops it with nothing queued.
    """
    if ctx.cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: the version a strip cut replaces would not be kept"
        raise workflow.Refused(msg)
    specs = parse_specs(ranges)
    cfg, conn = ctx.cfg, ctx.conn
    first = page_removal.checked(cfg, conn, file_id, layout="strip")
    key = page_removal.series_key(first) if decide else ""
    source = config.to_local(cfg, first["library_path"])
    with workflow.share_errors():
        layout = read_strip(source)
        cut_ranges = resolve_ranges(specs, layout.height)
        cut_plan = plan_slice_cuts(layout, cut_ranges)
        old_fields, old_entries = _parse_comicinfo(layout.old_xml, cut_plan.omitted_idx)
        blocks, skip_notes = decide_blocks(scan_edges(source, layout), cut_ranges) if decide else ([], [])
    pre_verdicts = page_removal.judge_units(store.index(conn), key, blocks, _BLOCK_SPEC) if decide else []
    if decide:
        _check_refused(pre_verdicts, key)
    outcome = _stage_and_queue(
        ctx,
        file_id,
        _StagePlan(
            first=first,
            source=source,
            layout=layout,
            cut_plan=cut_plan,
            old_fields=old_fields,
            old_entries=old_entries,
            blocks=blocks,
            decide=decide,
            cmd_text=_command_text(file_id, ranges),
            series_key=key,
            pre_verdicts=pre_verdicts,
        ),
    )
    log.info(
        "cut-strip: %s: ranges %s queued (%d omitted, %d rebuilt)",
        first["library_path"],
        cut_ranges,
        len(cut_plan.omitted_idx),
        len(cut_plan.rebuilt),
    )
    lines = _summary_lines(file_id, cut_ranges, cut_plan)
    if decide:
        lines.extend(skip_notes)
        lines.extend(
            _format_verdict(
                v,
                outcome.key,
                written_id=outcome.written_ids.get((v.unit.start, v.unit.end)),
                guaranteed=in_guaranteed_edge(v.unit.start, v.unit.end, layout.height, outcome.margin),
            )
            for v in outcome.verdicts
        )
        if outcome.act is not None:
            lines.append(f"junk act {outcome.act}: undo it with junk undo {outcome.act}")
    return lines


def queue_from_sweep(
    ctx: workflow.Context,
    file_id: int,
    cut_ranges: Sequence[strip.Rows],
    matched_units: Sequence[MatchedUnit],
    batch: page_removal.SweepBatch,
) -> list[str]:
    """Queue cutting settled strip ranges from a swept file without writing new junk decisions.

    Verifies `UNCHANGED` against `batch.swept_row`, reuses `batch.listing` and `batch.get_encoder` when provided,
    enforces `batch.cap` inside the queuing transaction (`rewrite.CapReachedError`, unlinking the staged copy), and
    records `pending_junk` over guaranteed-edge `matched_units` (checked by enclosing edge block bounds).
    """
    if ctx.cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: the version a strip cut replaces would not be kept"
        raise workflow.Refused(msg)
    if batch.swept_row["id"] != file_id:
        msg = f"swept_row id {batch.swept_row['id']} does not match file_id {file_id}"
        raise ValueError(msg)
    if not cut_ranges:
        msg = "no cut ranges"
        raise errors.CommandError(msg)
    cfg, conn = ctx.cfg, ctx.conn
    first = page_removal.checked_swept(cfg, conn, batch.swept_row, layout="strip")
    source = config.to_local(cfg, first["library_path"])
    with workflow.share_errors():
        layout = read_strip(source)
        _check_cut_ranges(cut_ranges, layout.height)
        cut_plan = plan_slice_cuts(layout, cut_ranges)
        old_fields, old_entries = _parse_comicinfo(layout.old_xml, cut_plan.omitted_idx)
    _stage_and_queue(
        ctx,
        file_id,
        _StagePlan(
            first=first,
            source=source,
            layout=layout,
            cut_plan=cut_plan,
            old_fields=old_fields,
            old_entries=old_entries,
            blocks=[],
            decide=False,
            cmd_text="",
            matched_units=matched_units,
            listing=batch.listing,
            cap=batch.cap,
            get_encoder=batch.get_encoder,
        ),
    )
    log.info(
        "cut-strip (sweep): %s: ranges %s queued (%d omitted, %d rebuilt)",
        first["library_path"],
        cut_ranges,
        len(cut_plan.omitted_idx),
        len(cut_plan.rebuilt),
    )
    return _summary_lines(file_id, cut_ranges, cut_plan)


def preview(
    cfg: config.Config, conn: db.Connection, file_id: int, ranges: Sequence[str], *, decide: bool = False
) -> list[str]:
    """Write 1 ruled preview PNG per merged range under <paths.scratch>/cut-strip/<file id>/; return the lines.

    Prints slices dropped and re-encoded and, with `decide=True`, per-block verdicts (keeps that would refuse it and
    non-counted notes included). Queues nothing and writes no decision.
    """
    specs = parse_specs(ranges)
    file = page_removal.checked(cfg, conn, file_id, layout="strip")
    key = page_removal.series_key(file) if decide else ""
    source = config.to_local(cfg, file["library_path"])
    out = config.abs_path(cfg["paths"]["scratch"]) / "cut-strip" / str(file_id)
    windows: list[tuple[strip.Rows, int, int, Image.Image]] = []
    with workflow.share_errors():
        layout = read_strip(source)
        cut_ranges = resolve_ranges(specs, layout.height)
        cut_plan = plan_slice_cuts(layout, cut_ranges)
        for cs, ce in cut_ranges:
            lo, hi = max(0, cs - CONTEXT), min(layout.height, ce + CONTEXT)
            windows.append(((cs, ce), lo, hi, _render_window(source, layout, lo, hi)))
        if decide:
            blocks, skip_notes = decide_blocks(scan_edges(source, layout), cut_ranges)
        else:
            blocks, skip_notes = [], []
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for (cs, ce), lo, hi, strip_im in windows:
        png = out / f"cut-{cs}-{ce}.png"
        images.save_png(_draw_preview_sheet(strip_im, lo, hi, (cs, ce)), png)
        lines.append(f"range {cs}:{ce} ({ce - cs} px): {png}")
    lines.extend(_summary_lines(file_id, cut_ranges, cut_plan)[1:])
    if decide:
        margin = guaranteed_edge(file, layout.width, layout.height, layout.strip_length)
        verdicts = page_removal.judge_units(store.index(conn), key, blocks, _BLOCK_SPEC)
        lines.extend(skip_notes)
        lines.extend(
            _format_verdict(
                v,
                key,
                guaranteed=in_guaranteed_edge(v.unit.start, v.unit.end, layout.height, margin),
            )
            for v in verdicts
        )
    return lines
