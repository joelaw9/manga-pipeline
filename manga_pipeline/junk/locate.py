"""Where the mark of a resolver worklist item lies (SPEC "Junk decisions", The resolver: Place).

A worklist item holds a key and a published file, not a position. Each item's sample file is cut into units again,
every unit matching the item (when none does, the rows where its kept picture is found) is read with the primary OCR,
and the lines naming a site are checked against the series' active search templates (filtering out lines already
covered); remaining lines become places: a page, a box in that page's own pixels, grown over the banner's other lines
between them, and a picture. When every matching unit (or the rows of its kept picture) has site lines and all are
covered, no pictures are drawn and `covered_by` lists the covering decision IDs. When the built-in stamp rules
(`ocr_stamps.py`) paint every matching unit on the file's next junk run (`_painted_by_rules`), `covered_by` holds the
item's own decision. `locate.py` changes no decision.
"""

import logging
import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from manga_pipeline import config, db, errors, images, library_copy, rework, strip, workflow
from manga_pipeline.convert import plan
from manga_pipeline.junk import (
    auto_rules,
    badges,
    canvas,
    cut,
    decision_store,
    geometry_cmd,
    junk_domains,
    marks,
    ocr,
    ocr_stamps,
    outcome,
    propose,
    propose_lookup,
    question_store,
    resolver_store,
    segment,
    sheet_draw,
)

log = logging.getLogger(__name__)

JOIN_SHARE = 0.3  # lines at most this share of the page's width apart, across and down, are 1 place
SLIVER_SHARE = 0.2  # a line's part on a page is dropped when it is under this share of the line's height
COVER_SHARE = 0.85  # share of a projected line's area covered by active template masks/bands to skip it
MAX_PLACES = 3  # places given per item, top first
MARGIN = 300  # px of the page shown around a place
PICTURE_W = 200  # px wide a kept picture and the pages are compared at
PICTURE_ROWS = 400  # rows of the kept picture searched for, from its top; the rest is compared in parts this tall
PICTURE_SLACK = 2  # rows, at PICTURE_W, a picture's scaling may shift it by
PICTURE_MIN = 0.90  # correlation at which the kept picture is found: foreign pages reach 0.803 at most
PICTURE_FLAT_STD = 2.0  # a picture whose luma varies no more than this is not searched

type Box = tuple[int, int, int, int]


class Place(NamedTuple):
    """1 spot of a page naming a site: archive page index, box in the page's pixels, its canvas rows, its picture."""

    page: int
    box: Box
    rows: strip.Rows
    picture: Path
    page_size: tuple[int, int] | None = None
    ring_frac: float | None = None
    infill_limits: tuple[int, int, int] | None = None
    unit_rows: strip.Rows | None = None


class Found(NamedTuple):
    """An item's places (at most MAX_PLACES of `total`); with none, why, or the active decisions that settle it."""

    places: tuple[Place, ...]
    total: int
    is_strip: bool
    reason: str | None
    covered_by: tuple[int, ...] = ()
    from_original: bool = False
    undoable: bool = False  # its file has an original a rebuild can start from


class _File(NamedTuple):
    """1 published file cut into units: its archive's page indexes by content page, and whether original was read."""

    seg: segment.SegmentResult
    indexes: Sequence[int]
    from_original: bool
    undoable: bool
    removed_by_page: Mapping[int, Sequence[tuple[int, int]]]
    greys: list[NDArray[np.uint8]]  # its pages as `_grey` gives them, filled at the first picture search
    limit: str | None  # the only copy whose templates apply to it; None: all do


class _Read(NamedTuple):
    """A unit's canvas rows and every text box read in them, in the rows' own pixels."""

    rows: strip.Rows
    boxes: Sequence[ocr.TextBox]


class _UnitLine(NamedTuple):
    """1 text line projected onto a page, and the canvas rows of the unit it was read in."""

    span: canvas.PageBox
    unit_rows: strip.Rows


class _UnitText(NamedTuple):
    """The unsuppressed text lines of an item's units: those naming a site, the others, and if any unit had no site."""

    site: list[_UnitLine]
    other: list[_UnitLine]
    missing_site: bool


class _Region(NamedTuple):
    """1 applicable search-template region on a native page (`mask=None` covers the full `box`)."""

    decision_id: int
    box: Box
    mask: NDArray[np.bool_] | None


class _CoverageCtx(NamedTuple):
    """Search templates per series that apply to 1 file, and its cache of applicable page regions."""

    templates_by_key: Mapping[str, tuple[decision_store.SearchTemplate, ...]]
    cache: dict[tuple[str, int], tuple[_Region, ...] | None]  # None: the template search failed on the page


def _not_found(reason: str) -> Found:
    return Found((), 0, is_strip=False, reason=reason)


def _near(a: Box, b: Box, gap: float) -> bool:
    """Return whether 2 boxes lie at most `gap` px apart, both across and down."""
    return max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3]) <= gap


def join_spans(cv: canvas.Canvas, spans: Sequence[canvas.PageBox]) -> list[canvas.PageBox]:
    """Join projected page boxes top first when near, never across 2 pages."""
    out: list[canvas.PageBox] = []
    for span in sorted(spans, key=lambda s: (s.pos, s.box[1])):
        gap = JOIN_SHARE * cv.pages[span.pos]["w"]
        near = next((i for i, o in enumerate(out) if o.pos == span.pos and _near(o.box, span.box, gap)), None)
        if near is None:
            out.append(span)
            continue
        (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = out[near].box, span.box
        out[near] = canvas.PageBox(span.pos, span.page, (min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)))
    return out


def _grown(span: canvas.PageBox, site: Sequence[_UnitLine], other: Sequence[_UnitLine]) -> canvas.PageBox:
    """Return a place grown over the text lines that name no site but lie between 2 of its site lines.

    A banner's widest line often names no site. Such a line shares columns with the place, and site lines of its own
    unit end above its middle and start below it, so dialogue beside a 1-line stamp never joins.
    """
    x0, y0, x1, y1 = span.box
    own = [
        s
        for s in site
        if s.span.pos == span.pos
        and x0 <= s.span.box[0]
        and s.span.box[2] <= x1
        and y0 <= s.span.box[1]
        and s.span.box[3] <= y1
    ]
    boxes = [span.box]
    for line in other:
        lx0, ly0, lx1, ly1 = line.span.box
        if line.span.pos != span.pos or min(lx1, x1) <= max(lx0, x0):
            continue
        mid = (ly0 + ly1) / 2
        unit = [s.span.box for s in own if s.unit_rows == line.unit_rows]
        if any(b[3] <= mid for b in unit) and any(b[1] >= mid for b in unit):
            boxes.append(line.span.box)
    return canvas.PageBox(
        span.pos,
        span.page,
        (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)),
    )


def _page_regions(cv: canvas.Canvas, pos: int, series_key: str, cov_ctx: _CoverageCtx) -> tuple[_Region, ...] | None:
    """Return cached applicable search-template regions on `cv.pages[pos]` for `series_key`, None when unknown."""
    key = (series_key, pos)
    if key in cov_ctx.cache:
        return cov_ctx.cache[key]
    templates = cov_ctx.templates_by_key.get(series_key, ())
    if not templates:
        cov_ctx.cache[key] = ()
        return ()
    lp = cv.pages[pos]
    im = strip.open_page(lp["path"])
    rgb = np.asarray(im)
    try:
        collector = propose_lookup.PageExtrasCollector(templates, collect_logos=False, collect_text_features=False)
        collector.on_page(cv, pos, lp, im)
        extras = collector.finish(cv, (), cached_logos=(), cached_text_features={})
    except (ValueError, cv2.error) as e:
        log.warning("junk resolve: skipping template coverage on page %s (%s): %s", lp["page"], series_key, e)
        cov_ctx.cache[key] = None
        return None
    by_id = {t.decision.id: t for t in templates}
    regions: list[_Region] = []
    for p in extras.placements:
        tpl = by_id.get(p["decision_id"])
        if tpl is None:
            continue
        hit = outcome.placement_coverage(rgb, p, tpl)
        if hit is not None:
            regions.append(_Region(p["decision_id"], hit[0], hit[1]))
    result = tuple(regions)
    cov_ctx.cache[key] = result
    return result


def _covering_ids(box: Box, regions: Sequence[_Region]) -> tuple[int, ...]:
    """Return sorted decision IDs whose masks/bands cover >= `COVER_SHARE` of `box`, else `()`."""
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0 or not regions:
        return ()
    cov = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    contributing: set[int] = set()
    for reg in regions:
        rx0, ry0, rx1, ry1 = reg.box
        ix0, iy0 = max(x0, rx0), max(y0, ry0)
        ix1, iy1 = min(x1, rx1), min(y1, ry1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        if reg.mask is None:
            cov[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = True
            contributing.add(reg.decision_id)
            continue
        slice_mask = reg.mask[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0]
        if bool(slice_mask.any()):
            cov[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] |= slice_mask
            contributing.add(reg.decision_id)
    if float(cov.mean()) >= COVER_SHARE:
        return tuple(sorted(contributing))
    return ()


def _names_site(line: str, words: ocr.WordLists) -> bool:
    """Return whether 1 unsuppressed text line names a site, promo phrase, or known stamp."""
    if ocr.is_suppressed(line, words):
        return False
    return (
        bool(ocr.text_hits(line, 0, words))
        or auto_rules.domain_or_qr_junk(line, (), words) is not None
        or propose.has_promo_phrase(line)
        or ocr_stamps.might_contain_stamp(line)
    )


def _matches(seg: segment.SegmentResult, item: resolver_store.WorklistItem) -> list[segment.Unit]:
    """Return every unit matching the item's own key or another key of its group, exact own-key matches first."""
    keys = (item.key_value, *(k for k in item.member_keys if k != item.key_value))
    matched = [u for u in seg.units if any(decision_store.keys_match("signature", u["signature"], k) for k in keys)]
    return sorted(matched, key=lambda u: 0 if u["signature"] == item.key_value else 1)


def _grey(im: Image.Image) -> NDArray[np.uint8]:
    """Return an image in grey, PICTURE_W px wide."""
    grey = np.asarray(im.convert("L"))
    size = (PICTURE_W, max(1, round(grey.shape[0] * PICTURE_W / grey.shape[1])))
    return np.asarray(cv2.resize(grey, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)


def picture_hits(pages: Sequence[NDArray[np.uint8]], picture: NDArray[np.uint8]) -> list[tuple[int, int]]:
    """Return the places (page position, top row) correlating with a picture at PICTURE_MIN, at most 2 per page.

    A page's second place starts more than half the picture's height from its first.
    """
    if float(picture.std()) <= PICTURE_FLAT_STD:
        return []
    out: list[tuple[int, int]] = []
    half = len(picture) // 2
    for pos, page in enumerate(pages):
        if len(page) < len(picture):
            continue
        scores = np.nan_to_num(cv2.matchTemplate(page, picture, cv2.TM_CCOEFF_NORMED)[:, 0], posinf=0.0, neginf=0.0)
        for _ in range(2):
            y = int(scores.argmax())
            if scores[y] < PICTURE_MIN:
                break
            out.append((pos, y))
            scores[max(0, y - half) : y + half + 1] = -1.0
    return out


def _holds_picture(page: NDArray[np.uint8], picture: NDArray[np.uint8], y: int) -> bool:
    """Return whether a page holds the whole picture from row y: every part of it correlates at PICTURE_MIN there.

    The parts are equal and at most PICTURE_ROWS tall, so 1 changed part is not averaged away; a flat one is refused.
    """
    if y + len(picture) > len(page) + PICTURE_SLACK:
        return False
    for part in np.array_split(picture, math.ceil(len(picture) / PICTURE_ROWS)):
        window = page[max(0, y - PICTURE_SLACK) : y + len(part) + PICTURE_SLACK]
        if float(part.std()) <= PICTURE_FLAT_STD:
            return False
        scores = cv2.matchTemplate(window, part[: len(window)], cv2.TM_CCOEFF_NORMED)
        if np.nan_to_num(scores, posinf=0.0, neginf=0.0).max() < PICTURE_MIN:
            return False
        y += len(part)
    return True


def _picture_rows(cfg: config.Config, file: _File, item: resolver_store.WorklistItem) -> strip.Rows | None:
    """Return the canvas rows the item's kept picture covers in its file; None when not at exactly 1 place."""
    with workflow.share_errors():
        kept = question_store.kept_images(cfg, item.decision_images)
        if kept == "none":
            return None
        try:
            picture = _grey(strip.open_page(Path(kept) / "unit.png"))
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            log.warning("junk resolve: the kept picture %s cannot be read: %s", item.decision_images, e)
            return None
    cv = file.seg.cv
    if not file.greys:
        file.greys.extend(_grey(strip.open_page(p["path"])) for p in cv.pages)
    hits = picture_hits(file.greys, picture[:PICTURE_ROWS])
    if len(hits) != 1:
        return None
    ((pos, y),) = hits
    grey = file.greys[pos]
    if not _holds_picture(grey, picture, y):
        return None
    p = cv.pages[pos]
    scale = p["th"] / len(grey)
    return p["top"] + math.floor(y * scale), p["top"] + min(p["th"], math.ceil((y + len(picture)) * scale))


def _draw(page: Image.Image, box: Box, dest: Path) -> None:
    """Write the place's picture: the box in red with MARGIN px around it, and rulers in the page's own pixels."""
    x0, y0, x1, y1 = box
    cx0, cy0 = max(0, x0 - MARGIN), max(0, y0 - MARGIN)
    cx1, cy1 = min(page.width, x1 + MARGIN), min(page.height, y1 + MARGIN)
    sheet, scale = cut.ruled_crop(page, (cx0, cy0, cx1, cy1))
    draw = ImageDraw.Draw(sheet)
    left, top = cut.RULER_W + round((x0 - cx0) * scale), round((y0 - cy0) * scale)
    right, bottom = cut.RULER_W + round((x1 - cx0) * scale) - 1, round((y1 - cy0) * scale) - 1
    draw.rectangle((left, top, max(left, right), max(top, bottom)), outline=sheet_draw.RED, width=2)
    sheet.save(dest)


def _open(cfg: config.Config, conn: db.Connection, file_id: int, work: Path) -> _File | str:
    """Cut a published file into units as the junk stage does; the reason when it cannot be."""
    row = conn.execute(
        """SELECT id, series_id, original, library_path, junk_dossier, origin, joined_parts, source_name,
            source, identity, replaced
        FROM published_file WHERE id = %s AND state = 'confirmed'""",
        (file_id,),
    ).fetchone()
    if row is None:
        return "its file is no longer published"
    series = plan.series_layout(conn, row["series_id"])
    dossier = cut.load_dossier(conn, row, None, is_file=True)
    with workflow.share_errors():
        try:
            cbz = geometry_cmd.published_cbz(cfg, row)
            orig = row["original"]
            from_original = (
                cbz is not None
                and bool(orig)
                and not workflow.unusable_here(orig)
                and cbz == config.to_local(cfg, orig)
            )
            undoable = rework.has_on_disk_original(cfg, row)
        except config.PathError as e:
            return f"its file's path is not usable: {e}"
        if cbz is None:
            return "its file is not on this machine"
        pages = geometry_cmd.read_cbz(cbz) if dossier is None else geometry_cmd.read_cbz(cbz, need_digest=True)
    if pages is None:
        return "its archive cannot be read"
    paths, names, sizes = geometry_cmd.extract_to(work, geometry_cmd.target_tag(file_id, is_file=True), pages)
    removed_by_page: dict[int, list[tuple[int, int]]] = {}
    if dossier is not None and pages.digest is not None:
        page_heights = {archive_idx: h for archive_idx, (_, h) in zip(pages.indexes, sizes, strict=True)}
        removed_by_page, _ = cut.dossier_removed_by_page(dossier[0], dossier[1], pages.digest, page_heights)
    layout: canvas.Layout = "strip" if series.kind == "strip" else "pages"
    aspects = series.page_aspect if layout == "pages" else None
    try:
        seg = segment.segment_chapter(paths, names, sizes, layout=layout, aspects=aspects)
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        return f"a page cannot be decoded: {type(e).__name__}"
    return _File(seg, pages.indexes, from_original, undoable, removed_by_page, [], library_copy.file_copy_limit(row))


def _read(cfg: config.Config, cv: canvas.Canvas, rows: strip.Rows) -> _Read:
    """Read the text boxes of a unit's canvas rows."""
    return _Read(rows, ocr.boxes(canvas.render_rows(cv, *rows), cfg["junk"]["ocr_device"], ocr.models_dir(cfg)))


def _projected_lines(words: ocr.WordLists, cv: canvas.Canvas, units: Sequence[_Read]) -> _UnitText:
    """Return the unsuppressed text lines of the units read, projected onto their pages."""
    site: list[_UnitLine] = []
    other: list[_UnitLine] = []
    missing_site = False
    for (top, end), boxes in units:
        found = len(site)
        for (x0, y0, x1, y1), line in boxes:
            if ocr.is_suppressed(line, words):
                continue
            spans = canvas.box_to_pages(cv, (x0, y0 + top, x1, y1 + top), min_share=SLIVER_SHARE)
            (site if _names_site(line, words) else other).extend(_UnitLine(s, (top, end)) for s in spans)
        missing_site = missing_site or len(site) == found
    return _UnitText(site, other, missing_site)


def _span_unit_rows(cv: canvas.Canvas, span: canvas.PageBox, items: Sequence[_UnitLine]) -> strip.Rows | None:
    sx0, sy0, sx1, sy1 = span.box
    rows = [
        ur
        for s, ur in items
        if s.pos == span.pos and sx0 <= s.box[0] and s.box[2] <= sx1 and sy0 <= s.box[1] and s.box[3] <= sy1
    ]
    if not rows:
        return None
    u0, u1 = min(r[0] for r in rows), max(r[1] for r in rows)
    if cv.layout == "strip":
        return (u0, u1)
    p = cv.pages[span.pos]
    if p["th"] <= 0:
        return None
    n0 = max(0, min(p["h"], math.floor((u0 - p["top"]) * p["h"] / p["th"])))
    n1 = max(0, min(p["h"], math.ceil((u1 - p["top"]) * p["h"] / p["th"])))
    return (n0, n1) if n1 > n0 else None


def _place_ring_frac(rgb: NDArray[np.uint8], box: Box) -> float:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    padded = (max(0, x0 - badges.PAD), max(0, y0 - badges.PAD), min(w, x1 + badges.PAD), min(h, y1 + badges.PAD))
    _, ring_frac = marks.ring_stats(rgb, padded)
    return ring_frac


def _filter_dossier_removed(
    projected: Sequence[_UnitLine],
    file: _File,
) -> list[_UnitLine]:
    if not file.removed_by_page:
        return list(projected)
    return [
        entry
        for entry in projected
        if not cut.range_covered(
            entry.span.box[1], entry.span.box[3], file.removed_by_page.get(file.indexes[entry.span.page], ())
        )
    ]


def _filter_template_covered(
    cv: canvas.Canvas,
    series_key: str,
    projected: Sequence[_UnitLine],
    cov_ctx: _CoverageCtx,
) -> tuple[list[_UnitLine], tuple[int, ...]]:
    if not cov_ctx.templates_by_key.get(series_key):
        return list(projected), ()
    uncovered: list[_UnitLine] = []
    covering_ids: set[int] = set()
    for line in projected:
        ids = _covering_ids(line.span.box, _page_regions(cv, line.span.pos, series_key, cov_ctx) or ())
        if ids:
            covering_ids.update(ids)
        else:
            uncovered.append(line)
    return uncovered, tuple(sorted(covering_ids))


def _untouched(file: _File, series_key: str, rows: strip.Rows, cov_ctx: _CoverageCtx) -> bool:
    """Return whether no removal of the current dossier and no search template's paint or cut reaches a unit's rows.

    False when the template search failed on a page.
    """
    cv = file.seg.cv
    for pos, page, (_, y0, _, y1) in canvas.box_to_pages(cv, (0, rows[0], cv.width, rows[1]), min_share=0.0):
        regions = _page_regions(cv, pos, series_key, cov_ctx)
        if regions is None:
            return False
        taken = [*file.removed_by_page.get(file.indexes[page], ()), *((r.box[1], r.box[3]) for r in regions)]
        if any(a < y1 and y0 < b for a, b in taken):
            return False
    return True


def _painted_by_rules(
    cfg: config.Config,
    file: _File,
    item: resolver_store.WorklistItem,
    units: Sequence[tuple[segment.Unit, _Read]],
    cov_ctx: _CoverageCtx,
) -> tuple[str, ...]:
    """Return the built-in stamp rules that paint every matching unit, `()` when 1 is left.

    Only for an item of 1 file with an active `contains junk` decision: the junk stage paints no other unit's stamps
    for a decision, and each file's text and art decide anew whether a rule refuses. Units a removal or a search
    template reaches are left out: the junk stage applies those first, and the rules then read other lines. Not seen
    here: a junk QR code in the unit, which makes the junk stage skip it, and a logo's blank over the stamp.
    """
    if item.decision_id is None or item.nature != "contains junk" or len(item.file_ids) != 1:
        return ()
    ctx = ocr_stamps.StampContext(cfg["junk"], junk_domains.PURE_JUNK_DOMAINS, native_cache={})
    names: set[str] = set()
    for unit, read in units:
        matches = ocr_stamps.find_stamps(file.seg.cv, unit, read.boxes, ctx).matches
        if not matches:
            return ()
        names.update(m.profile for m in matches)
    if not all(_untouched(file, item.series_key, read.rows, cov_ctx) for _, read in units):
        return ()
    return tuple(sorted(names))


def _find(
    cfg: config.Config,
    file: _File,
    item: resolver_store.WorklistItem,
    stem: Path,
    cov_ctx: _CoverageCtx,
) -> Found:
    """Return an item's uncovered places in its matching units, else in the rows of its kept picture.

    When every site line of either path is covered by active search templates, returns `covered_by` and
    `from_original` with no pictures. A unit-matched item whose units the built-in stamp rules paint is covered by
    its own decision.
    """
    cv = file.seg.cv
    units = _matches(file.seg, item)
    if units:
        read = [_read(cfg, cv, u["rows"]) for u in units]
        rules = _painted_by_rules(cfg, file, item, list(zip(units, read, strict=True)), cov_ctx)
        if rules and item.decision_id is not None:
            log.info(
                "junk resolve: file %s decision %s is painted by the stamp rules %s",
                item.sample_file_id,
                item.decision_id,
                ", ".join(rules),
            )
            return Found((), 0, cv.layout == "strip", None, (item.decision_id,), file.from_original)
        return _places(file, item, stem, cov_ctx, _projected_lines(cfg["junk"], cv, read))
    rows = _picture_rows(cfg, file, item)
    if rows is None:
        return _not_found("no unit of its file matches its key")
    found = _places(file, item, stem, cov_ctx, _projected_lines(cfg["junk"], cv, [_read(cfg, cv, rows)]))
    if found.reason is None:
        return found
    at = canvas.box_to_pages(cv, (0, rows[0], cv.width, rows[1]))[0]
    return _not_found(
        f"{found.reason}; its kept picture was found on page {file.indexes[at.page]}"
        f" from page row {at.box[1]} to {at.box[3]}"
    )


def _places(
    file: _File, item: resolver_store.WorklistItem, stem: Path, cov_ctx: _CoverageCtx, text: _UnitText
) -> Found:
    """Return the places of read units' uncovered site lines, or `covered_by` when all their lines are covered."""
    cv = file.seg.cv
    if not text.site:
        return _not_found("no text line of its unit names a site")
    projected = _filter_dossier_removed(text.site, file)
    if not projected:
        reason = (
            "no text line of another matching unit names a site"
            if text.missing_site
            else "all site lines are already removed in its file's current dossier"
        )
        return _not_found(reason)
    uncovered, covering_ids = _filter_template_covered(cv, item.series_key, projected, cov_ctx)
    if not uncovered:
        if text.missing_site:
            return _not_found("no text line of another matching unit names a site")
        return Found(
            (),
            0,
            is_strip=cv.layout == "strip",
            reason=None,
            covered_by=covering_ids,
            from_original=file.from_original,
        )
    spans = join_spans(cv, [line.span for line in uncovered])
    out: list[Place] = []
    for n, joined in enumerate(spans[:MAX_PLACES], 1):
        span = _grown(joined, uncovered, text.other)
        p = cv.pages[span.pos]
        sy = p["th"] / p["h"]
        rows = (p["top"] + math.floor(span.box[1] * sy), p["top"] + min(p["th"], math.ceil(span.box[3] * sy)))
        picture = stem.with_name(f"{stem.name}-{n}.png")
        page_im = strip.open_page(p["path"])
        _draw(page_im, span.box, picture)
        rgb = np.asarray(page_im)
        out.append(
            Place(
                file.indexes[span.page],
                span.box,
                rows,
                picture,
                page_size=(p["w"], p["h"]),
                ring_frac=_place_ring_frac(rgb, span.box),
                infill_limits=outcome.infill_limits(p["w"], p["h"]),
                unit_rows=_span_unit_rows(cv, joined, uncovered),
            )
        )
    return Found(
        tuple(out), len(spans), cv.layout == "strip", None, from_original=file.from_original, undoable=file.undoable
    )


def locate(
    cfg: config.Config,
    conn: db.Connection,
    items: Sequence[resolver_store.WorklistItem],
    work: Path,
    dest: Path,
) -> list[Found]:
    """Return each item's uncovered places (or `covered_by`), in the items' order. Each file is opened once.

    work: where a file's pages are extracted (removed after it). dest: where the pictures go.
    """
    out = [_not_found(f"its key is a {it.key_kind}, not a picture") for it in items]
    by_file: dict[int, list[int]] = {}
    for i, it in enumerate(items):
        if it.key_kind == "signature":
            by_file.setdefault(it.sample_file_id, []).append(i)
    templates_by_key: dict[str, tuple[decision_store.SearchTemplate, ...]] = {}
    for sk in {items[i].series_key for positions in by_file.values() for i in positions}:
        templates_by_key[sk] = tuple(decision_store.search_templates(conn, sk).values())
    for file_id, positions in by_file.items():
        try:
            file = _open(cfg, conn, file_id, work)
            if isinstance(file, str):
                for i in positions:
                    out[i] = _not_found(file)
                continue
            usable = {
                sk: tuple(t for t in templates if decision_store.applies(t.decision, file.limit))
                for sk, templates in templates_by_key.items()
            }
            cov_ctx = _CoverageCtx(usable, {})
            for i in positions:
                out[i] = _find(cfg, file, items[i], dest / f"place-{i + 1}", cov_ctx)
        finally:
            shutil.rmtree(work / "x", ignore_errors=True)
    for i, found in enumerate(out, 1):
        if found.reason is not None:
            log.info("junk resolve: item %d has no place: %s", i, found.reason)
    return out
