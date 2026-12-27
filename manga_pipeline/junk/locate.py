"""Where the mark of a resolver worklist item lies (SPEC "Junk decisions", The resolver: Place).

A worklist item holds a key and a published file, not a position. Each item's sample file is cut into units again, the
unit matching the item is read with the primary OCR, and the lines naming a site become places: a page, a box in that
page's own pixels and a picture. A place is a hint for Claude; it changes no decision.
"""

import logging
import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from manga_pipeline import config, db, errors, images, strip, workflow
from manga_pipeline.convert import plan
from manga_pipeline.junk import auto_rules, canvas, cut, groups, ocr, resolver_store, segment, sheet_draw

log = logging.getLogger(__name__)

JOIN_SHARE = 0.3  # lines at most this share of the page's width apart, across and down, are 1 place
SLIVER_SHARE = 0.2  # a line's part on a page is dropped when it is under this share of the line's height
MAX_PLACES = 3  # places given per item, top first
MARGIN = 300  # px of the page shown around a place
X_RULER_H = 20  # px of the picture's column ruler, below the page

type Box = tuple[int, int, int, int]


class Place(NamedTuple):
    """1 spot of a page naming a site: archive page index, box in the page's pixels, its canvas rows, its picture."""

    page: int
    box: Box
    rows: strip.Rows
    picture: Path


class Found(NamedTuple):
    """An item's places (at most MAX_PLACES of `total`); with none, why."""

    places: tuple[Place, ...]
    total: int
    is_strip: bool
    reason: str | None


class _Span(NamedTuple):
    """A box on 1 canvas page (`pos`: its position in `cv.pages`), in the page's own pixels."""

    pos: int
    box: Box


class _File(NamedTuple):
    """1 published file cut into units: its archive's page indexes by content page."""

    seg: segment.SegmentResult
    indexes: Sequence[int]


def _not_found(reason: str) -> Found:
    return Found((), 0, is_strip=False, reason=reason)


def _on_pages(cv: canvas.Canvas, box: Box) -> list[_Span]:
    """Return a canvas box as 1 span per page it lies on, without the slivers it leaves on a neighbour."""
    x0, y0, x1, y1 = box
    out: list[_Span] = []
    for pos, p in enumerate(cv.pages):
        a, b = max(y0, p["top"]), min(y1, p["top"] + p["th"])
        if b - a < SLIVER_SHARE * (y1 - y0) or b <= a:
            continue
        sx, sy = p["w"] / cv.width, p["h"] / p["th"]
        native = (
            max(0, math.floor(x0 * sx)),
            max(0, math.floor((a - p["top"]) * sy)),
            min(p["w"], math.ceil(x1 * sx)),
            min(p["h"], math.ceil((b - p["top"]) * sy)),
        )
        out.append(_Span(pos, native))
    return out


def _near(a: Box, b: Box, gap: float) -> bool:
    """Return whether 2 boxes lie at most `gap` px apart, both across and down."""
    return max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3]) <= gap


def join_lines(cv: canvas.Canvas, lines: Sequence[Box]) -> list[_Span]:
    """Return the canvas boxes `lines` as places, top first: joined when near, never across 2 pages."""
    out: list[_Span] = []
    for span in sorted((s for line in lines for s in _on_pages(cv, line)), key=lambda s: (s.pos, s.box[1])):
        gap = JOIN_SHARE * cv.pages[span.pos]["w"]
        near = next((i for i, o in enumerate(out) if o.pos == span.pos and _near(o.box, span.box, gap)), None)
        if near is None:
            out.append(span)
            continue
        (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = out[near].box, span.box
        out[near] = _Span(span.pos, (min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)))
    return out


def _names_site(line: str, words: ocr.WordLists) -> bool:
    """Return whether 1 text line names a site: a junk word (a weak one at any unit height) or a pure-junk domain."""
    return bool(ocr.text_hits(line, 0, words)) or auto_rules.domain_or_qr_junk(line, (), words) is not None


def _match(seg: segment.SegmentResult, item: resolver_store.WorklistItem) -> segment.Unit | None:
    """Return the unit with the item's own key, else near it, else the same for another key of its group."""
    for key in (item.key_value, *(k for k in item.member_keys if k != item.key_value)):
        near = [u for u in seg.units if resolver_store.keys_match("signature", u["signature"], key)]
        if near:
            return next((u for u in near if u["signature"] == key), near[0])
    return None


def _draw(path: str, box: Box, dest: Path) -> None:
    """Write the place's picture: the box in red with MARGIN px around it, and rulers in the page's own pixels."""
    page = Image.fromarray(np.asarray(strip.open_page(path)))
    x0, y0, x1, y1 = box
    cx0, cy0 = max(0, x0 - MARGIN), max(0, y0 - MARGIN)
    cx1, cy1 = min(page.width, x1 + MARGIN), min(page.height, y1 + MARGIN)
    crop = page.crop((cx0, cy0, cx1, cy1))
    long = groups.SHEET_LONG_EDGE
    pixels = groups.SHEET_PIXELS - (cut.RULER_W + X_RULER_H) * long
    scale = min(
        1.0,
        (long - cut.RULER_W) / crop.width,
        (long - X_RULER_H) / crop.height,
        math.sqrt(pixels / (crop.width * crop.height)),
    )
    w, h = max(1, int(crop.width * scale)), max(1, int(crop.height * scale))
    sheet = Image.new("RGB", (cut.RULER_W + w, h + X_RULER_H), cut.WHITE)
    sheet.paste(crop.resize((w, h)), (cut.RULER_W, 0))
    draw = ImageDraw.Draw(sheet)
    cut.draw_ruler(draw, sheet_draw.SheetPage(cy0, cy1, scale, h))
    for col in range(math.ceil(cx0 / cut.RULER_STEP) * cut.RULER_STEP, cx1, cut.RULER_STEP):
        x = cut.RULER_W + round((col - cx0) * scale)
        draw.line((x, h, x, h + 4), fill=cut.BLACK, width=1)
        draw.text((x + 2, h + 2), str(col), fill=cut.BLACK, font=sheet_draw.font())
    left, top = cut.RULER_W + round((x0 - cx0) * scale), round((y0 - cy0) * scale)
    right, bottom = cut.RULER_W + round((x1 - cx0) * scale) - 1, round((y1 - cy0) * scale) - 1
    draw.rectangle((left, top, max(left, right), max(top, bottom)), outline=sheet_draw.RED, width=2)
    sheet.save(dest)


def _open(cfg: config.Config, conn: db.Connection, file_id: int, work: Path) -> _File | str:
    """Cut a published file into units as the junk stage does; the reason when it cannot be."""
    row = conn.execute(
        "SELECT series_id, original, library_path FROM published_file WHERE id = %s AND state = 'confirmed'",
        (file_id,),
    ).fetchone()
    if row is None:
        return "its file is no longer published"
    series = plan.series_layout(conn, row["series_id"])
    with workflow.share_errors():
        try:
            cbz = cut.published_cbz(cfg, row)
        except config.PathError as e:
            return f"its file's path is not usable: {e}"
        if cbz is None:
            return "its file is not on this machine"
        pages = cut.read_cbz(cbz)
    if pages is None:
        return "its archive cannot be read"
    paths, names, sizes = cut.extract_to(work, cut.target_tag(file_id, is_file=True), pages)
    layout: canvas.Layout = "strip" if series.kind == "strip" else "pages"
    aspects = series.page_aspect if layout == "pages" else None
    try:
        seg = segment.segment_chapter(paths, names, sizes, layout=layout, aspects=aspects)
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        return f"a page cannot be decoded: {type(e).__name__}"
    return _File(seg, pages.indexes)


def _find(cfg: config.Config, file: _File, item: resolver_store.WorklistItem, stem: Path) -> Found:
    """Return an item's places on its opened file, their pictures written to `<stem>-<n>.png`."""
    unit = _match(file.seg, item)
    if unit is None:
        return _not_found("no unit of its file matches its key")
    cv, (top, end) = file.seg.cv, unit["rows"]
    read = ocr.boxes(canvas.render_rows(cv, top, end), cfg["junk"]["ocr_device"], ocr.models_dir(cfg))
    hits = [(x0, y0 + top, x1, y1 + top) for (x0, y0, x1, y1), line in read if _names_site(line, cfg["junk"])]
    spans = join_lines(cv, hits)
    if not spans:
        return _not_found("no text line of its unit names a site")
    out: list[Place] = []
    for n, (pos, box) in enumerate(spans[:MAX_PLACES], 1):
        p = cv.pages[pos]
        sy = p["th"] / p["h"]
        rows = (p["top"] + math.floor(box[1] * sy), p["top"] + min(p["th"], math.ceil(box[3] * sy)))
        picture = stem.with_name(f"{stem.name}-{n}.png")
        _draw(p["path"], box, picture)
        out.append(Place(file.indexes[p["page"]], box, rows, picture))
    return Found(tuple(out), len(spans), cv.layout == "strip", None)


def locate(
    cfg: config.Config,
    conn: db.Connection,
    items: Sequence[resolver_store.WorklistItem],
    work: Path,
    dest: Path,
) -> list[Found]:
    """Return each item's places, in the items' order. Each file is opened once.

    work: where a file's pages are extracted (removed after it). dest: where the pictures go.
    """
    out = [_not_found(f"its key is a {it.key_kind}, not a picture") for it in items]
    by_file: dict[int, list[int]] = {}
    for i, it in enumerate(items):
        if it.key_kind == "signature":
            by_file.setdefault(it.sample_file_id, []).append(i)
    for file_id, positions in by_file.items():
        try:
            file = _open(cfg, conn, file_id, work)
            for i in positions:
                out[i] = (
                    _not_found(file) if isinstance(file, str) else _find(cfg, file, items[i], dest / f"place-{i + 1}")
                )
        finally:
            shutil.rmtree(work / "x", ignore_errors=True)
    for i, found in enumerate(out, 1):
        if found.reason is not None:
            log.info("junk resolve: item %d has no place: %s", i, found.reason)
    return out
