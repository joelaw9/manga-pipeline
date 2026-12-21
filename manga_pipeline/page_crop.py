"""`rewrite crop-page` (SPEC "Retroactive updates", page band crops): credit bands cropped off published pages.

A person names 1 or more `PAGE:top|bottom:ROW` specs (PAGE 0-indexed in archive order, ROW > 0) on a confirmed
pipeline or bulk file of a page-layout series. Each named page (content page only, format allowed by
`rebuild_encode.PAGE_FORMATS`) has its band located via `page_units.offered_band`, cropped at the cut(s), and
re-encoded in its own format through `rebuild_encode.encode_rebuilt`. Untouched members are copied byte for byte
(`rewrite.copy_replacing(..., replace=...)`) with `ComicInfo.xml` updated (`ImageSize`, `ImageWidth`, `ImageHeight`
on cropped `<Page>` entries; `PageCount` unchanged). Queued on the file's row (`pending_removed = '{}'`,
`pending_junk = NULL`, `carry_cover` when page 0 is cropped) and settled as a restorable replace. With `--decide`,
matches each band against `page_units.find_band` (by `images.matches` or `page_units.same_band_gutter` for gap cuts)
and judges matching bands via `page_removal.judge_units`, recording series-scoped `band` junk decisions in 1 junk act.
`--dry-run` (`preview`) writes 1 ruled PNG per named page under `<paths.scratch>/crop-page/<file id>/`.
"""

import contextlib
import logging
import shutil
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from manga_pipeline import (
    archive,
    comicinfo,
    config,
    db,
    errors,
    images,
    page_removal,
    rebuild_encode,
    rewrite,
    strip,
    workflow,
)
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.convert import calibrate
from manga_pipeline.junk import band_cut, candidates, chapter_scan, legacy_types, ocr, page_units, sheet_draw, store

log = logging.getLogger(__name__)

SOURCE = "rewrite crop-page"  # junk_decision.source written by --decide
_SPEC_PARTS = 3  # PAGE:top|bottom:ROW
_SHEET_H = 1400  # dry-run max height (px), matching band_cut.SHEET_H
_RULER_W = 56  # dry-run row ruler column width (px)
_RULER_STEP = 50  # dry-run tick interval (rows); number printed every 2nd tick (100 rows)
_SHADE = (255, 0, 0)  # band tint RGB
_SHADE_ALPHA = 0.35
_GUTTER_COLOR = (0, 140, 220)  # ruler marker colour for cut_points gutters
_SEAM_COLOR = (230, 130, 0)  # ruler marker colour for cut_points seams


@dataclass(frozen=True)
class CropSpec:
    """1 parsed `PAGE:top|bottom:ROW` argument."""

    page: int
    where: Literal["top", "bottom"]
    at: int


class DecidableBand(NamedTuple):
    """A cropped band matching the junk stage's `find_band` cut: ready for `page_removal.judge_units`."""

    page: int
    name: str
    where: str
    sig: str
    box: images.Box


@dataclass(frozen=True)
class _PageWork:
    """1 named library page prepared for cropping or dry-run preview."""

    page: int
    name: str
    fmt: str
    raw: bytes
    decoded: Image.Image
    rgb: Image.Image
    bands: list[tuple[CropSpec, page_units.Band]]
    missed: list[tuple[CropSpec, list[str]]]
    crop_box: images.Box | None
    points: page_units.CutPoints | None


@dataclass(frozen=True)
class _FilePlan:
    """Everything read from the library file before Kavita, encoding, or queueing."""

    all_pages: list[str]
    old_fields: dict[str, str]
    old_entries: list[dict[str, str]]
    pages: list[_PageWork]
    shape: float | None
    raw_by_page: dict[int, bytes]


@dataclass(frozen=True)
class _QueueInputs:
    first: db.Row
    all_pages: list[str]
    rebuilt_idx: set[int]
    seen: kavita_client.SeriesFile
    staged: Path
    size: int
    decidable: list[DecidableBand]
    decide: bool
    cmd_text: str
    images_by_key: Mapping[str, str]
    layout: str
    cap: int | None = None


class BoxEdits(NamedTuple):
    """A swept file's exact page edits (`run_boxes`): crop boxes by page, badge blanks, and its series' layout."""

    boxes: Mapping[int, images.Box]
    blanks: Sequence[legacy_types.Blank]
    layout: str


@dataclass(frozen=True)
class _QueueOutcome:
    key: str
    act: int | None
    verdicts: list[page_removal.JudgedUnit[DecidableBand]]
    written_ids: dict[tuple[int, str], int]
    used_folders: set[str]


_BAND_SPEC: page_removal.JudgeSpec[DecidableBand] = page_removal.JudgeSpec(
    kind="band",
    source=SOURCE,
    key_of=lambda b: b.sig,
    lookup=lambda b, d: d("band", b.sig),
)


# ---------------------------------------------------------------- spec parsing


def _ascii_int(token: str) -> int | None:
    return int(token) if token.isascii() and token.isdecimal() else None


def parse_specs(tokens: Sequence[str]) -> list[CropSpec]:
    """Parse `PAGE:top|bottom:ROW` tokens; raise `workflow.Refused` (exit 2) on bad syntax or duplicate (page, side)."""
    if not tokens:
        msg = "no crop spec named"
        raise workflow.Refused(msg)
    out: list[CropSpec] = []
    seen: set[tuple[int, str]] = set()
    for raw in tokens:
        parts = raw.split(":")
        if len(parts) != _SPEC_PARTS:
            msg = f"{raw!r}: expected PAGE:top|bottom:ROW"
            raise workflow.Refused(msg)
        page_s, side, row_s = parts
        page = _ascii_int(page_s)
        row = _ascii_int(row_s)
        if page is None or side not in ("top", "bottom") or row is None or row <= 0:
            msg = f"{raw!r}: expected non-negative PAGE, top|bottom, and positive ROW"
            raise workflow.Refused(msg)
        where: Literal["top", "bottom"] = "top" if side == "top" else "bottom"
        if (page, where) in seen:
            msg = f"page {page} {where} named twice"
            raise workflow.Refused(msg)
        seen.add((page, where))
        out.append(CropSpec(page, where, row))
    return out


# ---------------------------------------------------------------- library reads & band planning


def _points_lines(points: page_units.CutPoints) -> list[str]:
    gutters = ", ".join(f"{a}:{b}" for a, b in points.gutters) or "none"
    seams = ", ".join(f"{r} ({s})" for r, s in points.seams) or "none"
    return [f"gutters (rows): {gutters}", f"seams (row, score): {seams}"]


def _page_size(arch_idx: int, name: str, data: bytes) -> strip.Size:
    size = images.dimensions(data)
    if size is not None:
        return size
    try:
        return images.open_image(data)[0].size
    except band_cut.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"page {arch_idx} ({name}) cannot be decoded: {e}"
        raise errors.CommandError(msg) from e


def _parse_comicinfo(old_xml: bytes) -> tuple[dict[str, str], list[dict[str, str]]]:
    try:
        fields = comicinfo.valid_fields(old_xml)
        entries = comicinfo.read_pages(old_xml)
        for e in entries:
            int(e["Image"])
    except comicinfo.UNPARSEABLE as e:
        msg = f"its ComicInfo.xml cannot be rebuilt: {e}"
        raise errors.CommandError(msg) from e
    return fields, entries


def _build_comicinfo(
    old_fields: Mapping[str, str],
    old_entries: Sequence[dict[str, str]],
    rebuilt_meta: Mapping[int, tuple[int, int, int]],
    page_count: int,
) -> bytes:
    updated: list[dict[str, str]] = []
    for e in old_entries:
        idx = int(e["Image"])
        if idx in rebuilt_meta:
            nbytes, w, h = rebuilt_meta[idx]
            updated.append(e | {"ImageSize": str(nbytes), "ImageWidth": str(w), "ImageHeight": str(h)})
        else:
            updated.append(e)
    try:
        return comicinfo.build(dict(old_fields) | {"PageCount": str(page_count)}, updated)
    except comicinfo.UNPARSEABLE as e:
        msg = f"its ComicInfo.xml cannot be rebuilt: {e}"
        raise errors.CommandError(msg) from e


def _series_shape(
    conn: db.Connection,
    series_id: int,
    z: zipfile.ZipFile,
    all_pages: Sequence[str],
    known_sizes: Mapping[int, strip.Size],
) -> float:
    aspects, stored = chapter_scan.page_aspects(conn, series_id, ())
    if stored:
        return strip.series_shape(aspects)
    content_sizes = [
        known_sizes[idx] if idx in known_sizes else _page_size(idx, all_pages[idx], z.read(all_pages[idx]))
        for idx in strip.content_indexes(all_pages)
    ]
    return strip.series_shape(strip.page_aspect([content_sizes]) or [])


def _plan_page(
    page: int,
    name: str,
    raw: bytes,
    page_specs: Sequence[CropSpec],
    *,
    allow_missing_band: bool,
) -> _PageWork:
    fmt = rebuild_encode.detect_format(raw)
    rebuild_encode.check_format(page, name, fmt, allowed=rebuild_encode.PAGE_FORMATS, unit_label="page")
    try:
        decoded, alpha = images.open_image(raw)
    except band_cut.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"page {page} ({name}) cannot be decoded: {e}"
        raise errors.CommandError(msg) from e
    rgb = images.flatten(decoded, alpha=alpha)[0].convert("RGB")
    bands: list[tuple[CropSpec, page_units.Band]] = []
    missed: list[tuple[CropSpec, list[str]]] = []
    points: page_units.CutPoints | None = None
    for sp in page_specs:
        band = page_units.offered_band(rgb, page_units.BandOffer(sp.where, sp.at))
        if band is None:
            if points is None:
                points = page_units.cut_points(rgb)
            miss_lines = [
                (
                    f"page {page} ({name}) {sp.where} at row {sp.at}: {page_units.no_band_text(sp.at)} "
                    f"(reach {round(page_units.band_reach(rgb.size))} rows)"
                ),
                *_points_lines(points),
            ]
            if not allow_missing_band:
                raise errors.CommandError("\n".join(miss_lines))
            missed.append((sp, miss_lines))
        else:
            bands.append((sp, band))
    crop_box: images.Box | None = None
    if bands:
        top_cut = next((b["cut"] for s, b in bands if s.where == "top"), 0)
        bottom_cut = next((b["cut"] for s, b in bands if s.where == "bottom"), rgb.height)
        if top_cut >= bottom_cut or bottom_cut - top_cut < page_units.BAND["band_min_px"]:
            msg = (
                f"page {page} ({name}): top cut ({top_cut}) and bottom cut ({bottom_cut}) "
                f"leave fewer than {page_units.BAND['band_min_px']} rows"
            )
            raise errors.CommandError(msg)
        crop_box = (0, top_cut, rgb.width, bottom_cut)
    return _PageWork(page, name, fmt, raw, decoded, rgb, bands, missed, crop_box, points)


@dataclass(frozen=True)
class _ReadOpts:
    decide: bool
    allow_missing_band: bool
    read_media: bool = False


def _read_plan(
    source: Path,
    specs: Sequence[CropSpec],
    conn: db.Connection,
    series_id: int,
    opts: _ReadOpts,
) -> _FilePlan:
    if not errors.exists(source):
        msg = f"its library file {source} is missing"
        raise errors.CommandError(msg)
    by_page: dict[int, list[CropSpec]] = {}
    for sp in specs:
        by_page.setdefault(sp.page, []).append(sp)
    try:
        with zipfile.ZipFile(source) as z:
            all_pages = archive.archive_pages(z.namelist())
            old_xml = archive.read_comicinfo_zip(z)
            if old_xml is None:
                msg = f"its library file {source} holds no ComicInfo.xml"
                raise errors.CommandError(msg)
            old_fields, old_entries = _parse_comicinfo(old_xml)
            pages_work: list[_PageWork] = []
            known_sizes: dict[int, strip.Size] = {}
            for page in sorted(by_page):
                if not 0 <= page < len(all_pages):
                    msg = f"page {page} outside 0..{len(all_pages) - 1}"
                    raise errors.CommandError(msg)
                name = all_pages[page]
                if archive.is_cover_name(name):
                    msg = f"page {page} ({name}) is a volume cover: covers are the cover rewrite's"
                    raise errors.CommandError(msg)
                pw = _plan_page(page, name, z.read(name), by_page[page], allow_missing_band=opts.allow_missing_band)
                pages_work.append(pw)
                known_sizes[page] = pw.rgb.size
            shape = _series_shape(conn, series_id, z, all_pages, known_sizes) if opts.decide else None
            raw_by_page: dict[int, bytes] = {}
            if opts.read_media:
                raw_by_page = {pw.page: pw.raw for pw in pages_work}
                neighbours = {
                    j for p in by_page for j in (p - 1, p + 1) if 0 <= j < len(all_pages) and j not in raw_by_page
                }
                for j in sorted(neighbours):
                    raw_by_page[j] = z.read(all_pages[j])
    except archive.UNREADABLE as e:
        msg = f"its library file {source} cannot be read: {e}"
        raise errors.CommandError(msg) from e
    return _FilePlan(all_pages, old_fields, old_entries, pages_work, shape, raw_by_page)


# ---------------------------------------------------------------- --decide matching & formatting


def _collect_decidable(pages_work: Sequence[_PageWork], shape: float) -> tuple[list[DecidableBand], list[str]]:
    """Match each cropped band against `page_units.find_band` (or same gutter for gap cuts)."""
    decidable: list[DecidableBand] = []
    notes: list[str] = []
    tol = page_units.BAND["band_tolerance"]
    for pw in pages_work:
        page_h = pw.rgb.width * shape
        is_tall = pw.rgb.height > page_h * (1 + tol)
        for sp, offered in pw.bands:
            found = page_units.find_band(pw.rgb, shape, sp.where)
            if found is None:
                if not is_tall:
                    notes.append(
                        f"page {pw.page} ({pw.name}) {sp.where}: not taller than series shape "
                        f"({pw.rgb.height / pw.rgb.width:.3f} <= {shape * (1 + tol):.3f}): cropped with no decision"
                    )
                else:
                    notes.append(
                        f"page {pw.page} ({pw.name}) {sp.where}: "
                        "stage scan would not cut here: cropped with no decision"
                    )
                continue
            if images.matches(images.sig_from_str(found["sig"]), images.sig_from_str(offered["sig"])) or (
                found["how"] == "gap"
                and offered["how"] == "gap"
                and page_units.same_band_gutter(pw.rgb, shape, page_units.BandOffer(sp.where, sp.at))
            ):
                decidable.append(DecidableBand(pw.page, pw.name, sp.where, found["sig"], images.as_box(found["box"])))
            else:
                notes.append(
                    f"page {pw.page} ({pw.name}) {sp.where}: stage scan would cut it elsewhere "
                    f"(row {found['cut']}, {found['how']}): cropped with no decision"
                )
    return decidable, notes


def _format_verdict(
    v: page_removal.JudgedUnit[DecidableBand],
    series_key: str,
    *,
    written_id: int | None = None,
) -> str:
    b = v.unit
    prefix = f"page {b.page} ({b.name}) {b.where}"
    if v.kind == "no_key":
        return f"{prefix}: uniform or unsignable (no key): cropped with no decision"
    if v.kind == "same_key":
        return f"{prefix}: matches an earlier band's decision in this run: no second decision"
    if v.kind == "decided" and v.deciding is not None:
        return f"{prefix}: already decided by decision {v.deciding['id']} (junk): no new decision"
    if v.kind == "refused" and v.deciding is not None:
        return f"{prefix}: kept: {store.covered_text(v.deciding, series_key)}"
    if written_id is not None:
        retired = f" (retired ml decision {v.retire_ml})" if v.retire_ml is not None else ""
        return f"{prefix}: recorded band junk decision {written_id}{retired}"
    retiring = f" (retiring ml decision {v.retire_ml})" if v.retire_ml is not None else ""
    return f"{prefix}: would record a band junk decision{retiring}"


def _check_refused(verdicts: Sequence[page_removal.JudgedUnit[DecidableBand]], series_key: str) -> None:
    refused = [v for v in verdicts if v.kind == "refused"]
    if refused:
        msg = "\n".join(_format_verdict(v, series_key) for v in refused)
        raise errors.CommandError(msg)


# ---------------------------------------------------------------- dry-run PNG drawing


def _draw_preview_page(
    rgb: Image.Image,
    bands: Sequence[page_units.Band],
    points: page_units.CutPoints,
) -> Image.Image:
    """Draw 1 ruled PNG of `rgb` with cut bands shaded red, red cut lines, and `cut_points` marked on the ruler."""
    scale = min(1.0, _SHEET_H / rgb.height)
    page_w = max(1, round(rgb.width * scale))
    page_h = max(1, round(rgb.height * scale))
    page = rgb.resize((page_w, page_h), Image.Resampling.LANCZOS) if scale < 1.0 else rgb.copy()
    for band in bands:
        x0, y0, x1, y1 = (round(v * scale) for v in band["box"])
        y1 = max(y0 + 1, min(page_h, y1))
        tint = Image.new("RGB", (x1 - x0, y1 - y0), _SHADE)
        part = page.crop((x0, y0, x1, y1))
        page.paste(Image.blend(part, tint, _SHADE_ALPHA), (x0, y0))
    sheet = Image.new("RGB", (_RULER_W + page_w, page_h), "white")
    sheet.paste(page, (_RULER_W, 0))
    draw = ImageDraw.Draw(sheet)
    font = sheet_draw.font()
    for r in range(0, rgb.height, _RULER_STEP):
        y = min(page_h - 1, round(r * scale))
        major = r % (2 * _RULER_STEP) == 0
        draw.line((_RULER_W - (12 if major else 6), y, _RULER_W - 1, y), fill="black")
        if major:
            draw.text((2, max(0, y - sheet_draw.FONT_PX // 2)), str(r), fill="black", font=font)
    for gs, ge in points.gutters:
        y0 = min(page_h - 1, round(gs * scale))
        y1 = min(page_h - 1, max(y0, round(ge * scale)))
        draw.line((_RULER_W - 3, y0, _RULER_W - 3, y1), fill=_GUTTER_COLOR, width=3)
    for row, _score in points.seams:
        y = min(page_h - 1, round(row * scale))
        draw.line((_RULER_W - 14, y, _RULER_W - 1, y), fill=_SEAM_COLOR, width=2)
    for band in bands:
        y = min(page_h - 1, round(band["cut"] * scale))
        draw.line((0, y, sheet.width - 1, y), fill=sheet_draw.RED, width=2)
    return sheet


# ---------------------------------------------------------------- public entry points


def _command_text(file_id: int, specs_raw: Sequence[str]) -> str:
    return " ".join(["rewrite crop-page", str(file_id), *specs_raw, "--decide"])


def _summary_lines(file_id: int, pages_work: Sequence[_PageWork]) -> list[str]:
    total_bands = sum(len(pw.bands) for pw in pages_work)
    lines = [f"file {file_id}: cropping {total_bands} band(s) across {len(pages_work)} page(s)"]
    for pw in pages_work:
        new_h = pw.crop_box[3] - pw.crop_box[1] if pw.crop_box is not None else pw.rgb.height
        band_desc = ", ".join(f"{sp.where} cut at row {b['cut']} ({b['how']}, {b['height']} px)" for sp, b in pw.bands)
        lines.append(
            f"page {pw.page} ({pw.name}, {pw.fmt}, "
            f"{pw.rgb.width}x{pw.rgb.height} -> {pw.rgb.width}x{new_h}): {band_desc}"
        )
    return lines


def _build_media(
    cfg: config.Config,
    plan: _FilePlan,
    series_key_: str,
    verdicts: Sequence[page_removal.JudgedUnit[DecidableBand]],
) -> dict[str, page_removal.DecidedMedia]:
    """Build in-memory band unit/context images and `CandidateInfo` (with RapidOCR text) for `"new"` band verdicts."""
    new_items = [(v.key, v.unit) for v in verdicts if v.kind == "new" and v.key is not None]
    if not new_items:
        return {}
    rgb_by_page = {pw.page: pw.rgb for pw in plan.pages}
    unit_ims = [rgb_by_page[b.page].crop(b.box) for _, b in new_items]
    try:
        texts = ocr.texts(unit_ims, cfg["junk"]["ocr_device"], cfg["junk"]["ocr_workers"])
    except ocr.OcrError as e:
        _, b = new_items[e.index]
        msg = f"OCR of page {b.page} {b.where} band failed: {type(e.cause).__name__}: {e.cause}"
        raise errors.CommandError(msg) from e
    media: dict[str, page_removal.DecidedMedia] = {}
    for (key, b), unit_im, txt in zip(new_items, unit_ims, texts, strict=True):
        page_rgb = rgb_by_page[b.page]
        box_list = list(b.box)
        context_im = page_removal.page_context_image(plan.raw_by_page, len(plan.all_pages), b.page, page_rgb, box_list)
        info = candidates.decided_info(
            series_key_, "band", SOURCE, txt, {"page": b.page, "where": b.where, "box": box_list}
        )
        media[key] = page_removal.DecidedMedia(unit_im, context_im, info)
    return media


def _queue_crop(cfg: config.Config, conn: db.Connection, inp: _QueueInputs) -> _QueueOutcome:
    with db.transaction(conn):
        now = page_removal.rechecked(cfg, conn, inp.first, layout=inp.layout)
        if inp.cap is not None:
            rewrite.check_cap(conn, inp.cap)
        key = ""
        verdicts: list[page_removal.JudgedUnit[DecidableBand]] = []
        if inp.decide:
            key = page_removal.series_key(now)
            verdicts = page_removal.judge_units(store.index(conn), key, inp.decidable, _BAND_SPEC)
            _check_refused(verdicts, key)
        pending = page_removal.build_pending(
            cfg,
            now,
            inp.seen,
            page_removal.PendingEdit(
                staged=inp.staged,
                size=inp.size,
                all_pages=inp.all_pages,
                removed=[],
                rebuilt_idx=inp.rebuilt_idx,
                junk=None,
            ),
        )
        rewrite.queue_pending(conn, now["id"], pending)
        act: int | None = None
        written_ids: dict[tuple[int, str], int] = {}
        used_folders: set[str] = set()
        if inp.decide:
            act_info = page_removal.DecisionAct(key, _BAND_SPEC, inp.cmd_text, inp.images_by_key)
            act, written_pairs, used_folders = page_removal.write_decisions(conn, verdicts, act_info)
            written_ids = {(u.page, u.where): did for u, did in written_pairs}
    return _QueueOutcome(key=key, act=act, verdicts=verdicts, written_ids=written_ids, used_folders=used_folders)


def run(ctx: workflow.Context, file_id: int, specs_raw: Sequence[str], *, decide: bool = False) -> list[str]:
    """Queue cropping credit bands off named pages of a published page file; return the output lines.

    `workflow.Refused` (exit 2) at `export.retention_days` 0 or on malformed/duplicate specs; `errors.CommandError`
    (exit 1) when not queued; `Unreachable` from the share or Kavita stops it with nothing queued.
    """
    if ctx.cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: the version a page crop replaces would not be kept"
        raise workflow.Refused(msg)
    specs = parse_specs(specs_raw)
    cfg, conn = ctx.cfg, ctx.conn
    first = page_removal.checked(cfg, conn, file_id, layout="pages")
    key = page_removal.series_key(first) if decide else ""
    source = config.to_local(cfg, first["library_path"])
    with workflow.share_errors():
        plan = _read_plan(
            source,
            specs,
            conn,
            first["series_id"],
            _ReadOpts(decide=decide, allow_missing_band=False, read_media=decide),
        )
    decidable, skip_notes = (
        _collect_decidable(plan.pages, plan.shape) if decide and plan.shape is not None else ([], [])
    )
    pre_verdicts = page_removal.judge_units(store.index(conn), key, decidable, _BAND_SPEC) if decide else []
    if decide:
        _check_refused(pre_verdicts, key)
    seen = page_removal.listed(ctx, first, source)
    if seen["pages"] != len(plan.all_pages):
        msg = (
            f"Kavita lists {seen['pages']} pages, the library file holds {len(plan.all_pages)}: "
            "let Kavita read it first"
        )
        raise errors.CommandError(msg)
    media_by_key = _build_media(cfg, plan, key, pre_verdicts) if decide else {}
    members = [
        rebuild_encode.RebuiltMember(
            archive_index=pw.page,
            name=pw.name,
            image=pw.decoded.crop(pw.crop_box),
            fmt=pw.fmt,
            raw_source=pw.raw,
        )
        for pw in plan.pages
        if pw.crop_box is not None
    ]
    cal_q = calibrate.quality(calibrate.rows(conn, first["series_id"]))
    opts = rebuild_encode.EncodeOptions(
        file_id=file_id,
        unit_label="page",
        scratch_prefix="crop-page-work-",
        allowed_formats=rebuild_encode.PAGE_FORMATS,
    )
    replaced_bytes, rebuilt_meta = rebuild_encode.encode_rebuilt(cfg, members, cal_q, opts)
    new_xml = _build_comicinfo(plan.old_fields, plan.old_entries, rebuilt_meta, len(plan.all_pages))
    staged = config.abs_path(cfg["paths"]["staging"]) / f"crop-page-{file_id}-{uuid.uuid4().hex}.cbz"
    rebuilt_idx = {pw.page for pw in plan.pages}
    staged_images: dict[str, str] = {}
    try:
        if media_by_key:
            staged_images = page_removal.stage_decision_images(cfg, key, file_id, "band", media_by_key)
        size = page_removal.stage_copy(source, staged, new_xml, replace=replaced_bytes)
        outcome = _queue_crop(
            cfg,
            conn,
            _QueueInputs(
                first=first,
                all_pages=plan.all_pages,
                rebuilt_idx=rebuilt_idx,
                seen=seen,
                staged=staged,
                size=size,
                decidable=decidable,
                decide=decide,
                cmd_text=_command_text(file_id, specs_raw),
                images_by_key=staged_images,
                layout="pages",
            ),
        )
    except BaseException:
        with contextlib.suppress(OSError):
            staged.unlink(missing_ok=True)
        page_removal.cleanup_decision_images(cfg, staged_images.values())
        raise
    page_removal.cleanup_decision_images(cfg, set(staged_images.values()) - outcome.used_folders)
    log.info("crop-page: %s: %d page(s) queued", first["library_path"], len(plan.pages))
    lines = _summary_lines(file_id, plan.pages)
    if decide:
        lines.extend(skip_notes)
        lines.extend(
            _format_verdict(v, outcome.key, written_id=outcome.written_ids.get((v.unit.page, v.unit.where)))
            for v in outcome.verdicts
        )
        if outcome.act is not None:
            lines.append(f"junk act {outcome.act}: undo it with junk undo {outcome.act}")
    return lines


def _validate_box(page: int, name: str, box: images.Box, size: strip.Size) -> None:
    """Validate an exact vertical crop box against a decoded page's `(width, height)`."""
    w, h = size
    x0, y0, x1, y1 = box
    if x0 != 0 or x1 != w or not (0 <= y0 < y1 <= h):
        msg = f"page {page} ({name}): crop box {box} is invalid for {w}x{h} page"
        raise errors.CommandError(msg)
    if y1 - y0 < page_units.BAND["band_min_px"]:
        msg = f"page {page} ({name}): crop box {box} leaves fewer than {page_units.BAND['band_min_px']} rows"
        raise errors.CommandError(msg)
    if y0 == 0 and y1 == h:
        msg = f"page {page} ({name}): crop box {box} leaves the page unchanged"
        raise errors.CommandError(msg)


def _blanked(page: int, name: str, im: Image.Image, blanks: Sequence[legacy_types.Blank]) -> Image.Image:
    """Return the page with its blanks painted in order, alpha kept, as convert paints them (`image.blank_pages`)."""
    a = np.asarray(im.convert("RGB"))
    try:
        for b in blanks:
            a = images.paint_blank(a, b["box"], b["fill"], b.get("mask"), flat=b.get("flat", False))
    except ValueError as e:
        msg = f"page {page} ({name}): {e}"
        raise errors.CommandError(msg) from e
    out = Image.fromarray(a)
    if "A" in im.getbands():
        out.putalpha(im.getchannel("A"))
    return out


def _read_boxes_plan(
    source: Path,
    boxes: Mapping[int, images.Box],
    blanks: Mapping[int, Sequence[legacy_types.Blank]],
    allowed: frozenset[str],
) -> tuple[list[str], dict[str, str], list[dict[str, str]], list[rebuild_encode.RebuiltMember]]:
    """Read a library CBZ and build `RebuiltMember`s: each page's blanks painted, then its exact-box crop, alpha kept.

    Without `offered_band`.
    """
    if not errors.exists(source):
        msg = f"its library file {source} is missing"
        raise errors.CommandError(msg)
    try:
        with zipfile.ZipFile(source) as z:
            all_pages = archive.archive_pages(z.namelist())
            old_xml = archive.read_comicinfo_zip(z)
            if old_xml is None:
                msg = f"its library file {source} holds no ComicInfo.xml"
                raise errors.CommandError(msg)
            old_fields, old_entries = _parse_comicinfo(old_xml)
            members: list[rebuild_encode.RebuiltMember] = []
            for page in sorted({*boxes, *blanks}):
                if not 0 <= page < len(all_pages):
                    msg = f"page {page} outside 0..{len(all_pages) - 1}"
                    raise errors.CommandError(msg)
                name = all_pages[page]
                if archive.is_cover_name(name):
                    msg = f"page {page} ({name}) is a volume cover: covers are the cover rewrite's"
                    raise errors.CommandError(msg)
                raw = z.read(name)
                fmt = rebuild_encode.detect_format(raw)
                rebuild_encode.check_format(page, name, fmt, allowed=allowed, unit_label="page")
                try:
                    decoded, _ = images.open_image(raw)
                except band_cut.DECODE_ERRORS as e:
                    if errors.is_share_error(e):
                        raise
                    msg = f"page {page} ({name}) cannot be decoded: {e}"
                    raise errors.CommandError(msg) from e
                edited = _blanked(page, name, decoded, blanks[page]) if page in blanks else decoded
                if page in boxes:
                    _validate_box(page, name, boxes[page], decoded.size)
                    edited = edited.crop(boxes[page])
                members.append(
                    rebuild_encode.RebuiltMember(
                        archive_index=page,
                        name=name,
                        image=edited,
                        fmt=fmt,
                        raw_source=raw,
                    )
                )
    except archive.UNREADABLE as e:
        msg = f"its library file {source} cannot be read: {e}"
        raise errors.CommandError(msg) from e
    return all_pages, old_fields, old_entries, members


def run_boxes(
    ctx: workflow.Context,
    file_id: int,
    edits: BoxEdits,
    batch: page_removal.SweepBatch,
) -> list[str]:
    """Queue a swept file's exact-box crops and blanks without calling `offered_band` or writing decisions.

    `blanks` are painted before a page's crop, in source-page pixels, as convert paints them; a `strip` file takes
    blanks only. Verifies `UNCHANGED` against `batch.swept_row`, reuses `batch.listing` and `batch.get_encoder` when
    provided, and enforces `batch.cap` inside the queuing transaction (`rewrite.CapReachedError`, unlinking the staged
    copy).
    """
    if ctx.cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: the version a page crop replaces would not be kept"
        raise workflow.Refused(msg)
    if batch.swept_row["id"] != file_id:
        msg = f"swept_row id {batch.swept_row['id']} does not match file_id {file_id}"
        raise ValueError(msg)
    boxes, blanks, layout = edits
    if not boxes and not blanks:
        msg = "no crop boxes or blanks named"
        raise errors.CommandError(msg)
    if layout == "strip" and boxes:
        msg = "a strip file takes no crop boxes"
        raise ValueError(msg)
    by_page: dict[int, list[legacy_types.Blank]] = {}
    for b in blanks:
        by_page.setdefault(b["page"], []).append(b)
    allowed = rebuild_encode.STRIP_FORMATS if layout == "strip" else rebuild_encode.PAGE_FORMATS
    cfg, conn = ctx.cfg, ctx.conn
    first = page_removal.checked_swept(cfg, conn, batch.swept_row, layout=layout)
    source = config.to_local(cfg, first["library_path"])
    with workflow.share_errors():
        all_pages, old_fields, old_entries, members = _read_boxes_plan(source, boxes, by_page, allowed)
    seen = page_removal.listed(ctx, first, source, listing=batch.listing)
    if seen["pages"] != len(all_pages):
        msg = f"Kavita lists {seen['pages']} pages, the library file holds {len(all_pages)}: let Kavita read it first"
        raise errors.CommandError(msg)
    cal_q = calibrate.quality(calibrate.rows(conn, first["series_id"]))
    opts = rebuild_encode.EncodeOptions(
        file_id=file_id,
        unit_label="page",
        scratch_prefix="crop-page-work-",
        allowed_formats=allowed,
        get_encoder=batch.get_encoder,
    )
    replaced_bytes, rebuilt_meta = rebuild_encode.encode_rebuilt(cfg, members, cal_q, opts)
    new_xml = _build_comicinfo(old_fields, old_entries, rebuilt_meta, len(all_pages))
    staged = config.abs_path(cfg["paths"]["staging"]) / f"crop-page-{file_id}-{uuid.uuid4().hex}.cbz"
    try:
        size = page_removal.stage_copy(source, staged, new_xml, replace=replaced_bytes)
        _queue_crop(
            cfg,
            conn,
            _QueueInputs(
                first=first,
                all_pages=all_pages,
                rebuilt_idx={*boxes, *by_page},
                seen=seen,
                staged=staged,
                size=size,
                decidable=[],
                decide=False,
                cmd_text="",
                images_by_key={},
                layout=layout,
                cap=batch.cap,
            ),
        )
    except BaseException:
        with contextlib.suppress(OSError):
            staged.unlink(missing_ok=True)
        raise
    done = [
        *([f"cropping {len(boxes)} page(s)"] if boxes else []),
        *([f"blanking {len(blanks)} box(es) on {len(by_page)} page(s)"] if blanks else []),
    ]
    log.info("crop-page (sweep): %s: %s queued", first["library_path"], ", ".join(done))
    return [f"file {file_id}: {', '.join(done)}"]


def preview(
    cfg: config.Config, conn: db.Connection, file_id: int, specs_raw: Sequence[str], *, decide: bool = False
) -> list[str]:
    """Write 1 ruled PNG per named page under `<paths.scratch>/crop-page/<file id>/`; return the output lines.

    Even when a named row gives no band, draws the page's `cut_points` on its ruled PNG and prints `no_band_text`
    and `cut_points`, exiting cleanly without writing anything to the database or staging. With `decide=True`, prints
    per-band verdicts including keeps that would refuse it and non-decidable reasons.
    """
    specs = parse_specs(specs_raw)
    file = page_removal.checked(cfg, conn, file_id, layout="pages")
    key = page_removal.series_key(file) if decide else ""
    source = config.to_local(cfg, file["library_path"])
    out = config.abs_path(cfg["paths"]["scratch"]) / "crop-page" / str(file_id)
    with workflow.share_errors():
        plan = _read_plan(source, specs, conn, file["series_id"], _ReadOpts(decide=decide, allow_missing_band=True))
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for pw in plan.pages:
        points = pw.points if pw.points is not None else page_units.cut_points(pw.rgb)
        png = out / f"page-{pw.page:04d}.png"
        images.save_png(_draw_preview_page(pw.rgb, [b for _, b in pw.bands], points), png)
        lines.append(f"page {pw.page} ({pw.name}, {pw.fmt}, {pw.rgb.width}x{pw.rgb.height}): {png}")
        for sp, b in pw.bands:
            lines.append(f"  {sp.where}: cut at row {b['cut']} ({b['how']}), {b['height']} px")
        for _sp, miss_lines in pw.missed:
            lines.extend(miss_lines)
    if decide and plan.shape is not None:
        decidable, skip_notes = _collect_decidable(plan.pages, plan.shape)
        verdicts = page_removal.judge_units(store.index(conn), key, decidable, _BAND_SPEC)
        lines.extend(skip_notes)
        lines.extend(_format_verdict(v, key) for v in verdicts)
    return lines
