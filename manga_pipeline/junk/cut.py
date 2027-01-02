"""`junk cut` (SPEC "Junk decisions", decision commands): unified strip & pages remembered cuts.

- `junk seams QUESTION_ID`
- `junk seams [--file] ID [PAGE|START:END|head|tail]`
- `junk cut CHAPTER[:PAGE] START:END [--box X0,Y0,X1,Y1] [--resolves ID] [--record DIGEST | --apply-if-clean]`

Writes `found_by='search'` decisions with `geometry={"kind": "cut", "pad_top": ..., "pad_bottom": ...}` via
`decision_store.upsert` and snapshots under `<paths.candidates>/decided/` via `question_store.write_decided_images`.
Overlap refusal is scoped strictly to active `tpl.kind == "cut"` templates of the series. Performs a 2-stage pre-store
check across all open chapters and confirmed published files of the series (`original` when usable and present, else
`library_path`; no `reach` row is inserted) and warns/blocks `--apply-if-clean` on `staff_credits.runs_over` hits.
"""

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from manga_pipeline import config, db, edit, errors, images, library_copy, strip, workflow
from manga_pipeline.junk import (
    badges,
    canvas,
    cleanup,
    decision_store,
    dossier_store,
    geometry_cmd,
    groups,
    outcome,
    propose_lookup,
    question_store,
    resolver_store,
    seams,
    segment,
    sheet_draw,
    staff_credits,
)
from manga_pipeline.replies import Json

CONTEXT = 300  # rows shown above and below a strip window or proposal sheet
PREVIEW_CONTEXT = 160  # rows shown above and below a cut in a `junk resolve` preview
UNLIKE_W = 200  # px: the width cut rows are compared at
UNLIKE_LEVELS = 40  # gray levels apart that make a pixel unlike
UNLIKE_SHIFT = 6  # rows (at UNLIKE_W) 2 cuts are moved against each other to find their best fit
UNLIKE_MAX = 0.05  # a cut with a larger unlike share in another file is shown there before it is recorded
LOOKS_MAX = 6  # other files shown at most
SHEET_W = 400  # sheet width (px)
SEAM_WINDOW = 1200  # default head/tail window height (canvas rows)
RULER_W = 64
X_RULER_H = 20
_RULER_STEPS = (100, 200, 500, 1000, 2000)
_Y_LABEL_MIN_PX = 18
_X_LABEL_MIN_PX = 42
BOX_PARTS = 4
RANGE_PARTS = 2
FORM_PARTS = 2
SEAM_ARGS_MAX = 2
MIN_STRIP_KEPT = cleanup.MIN_PAGE
SOURCE = "junk cut"

GREEN = (0, 170, 0)
ORANGE = (255, 140, 0)
BLUE = (0, 90, 255)
PURPLE = (150, 0, 200)
RED = (220, 0, 0)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)


class CutArgs(NamedTuple):
    """A cut proposal's arguments: target id, optional native page, row span, anchor box, resolves, is_file."""

    chapter: int
    page: int | None
    start: int
    end: int
    box: images.Box | None = None
    resolves: int | None = None
    is_file: bool = False


def _parse_where(where: str, *, is_file: bool = False) -> tuple[int, int | None]:
    parts = where.split(":")
    if len(parts) > FORM_PARTS or not all(p.isdecimal() for p in parts):
        noun = "FILE" if is_file else "CHAPTER"
        msg = f"junk cut takes {noun} or {noun}:PAGE, got {where!r}"
        raise workflow.Refused(msg)
    return int(parts[0]), int(parts[1]) if len(parts) == FORM_PARTS else None


def parse_row_range(text: str, *, label: str = "junk cut") -> tuple[int, int]:
    """Parse `START:END` row bounds; raise `workflow.Refused` with `label` when malformed."""
    parts = text.split(":")
    if len(parts) != RANGE_PARTS or not all(p.isdecimal() for p in parts):
        msg = f"{label} takes START:END, got {text!r}"
        raise workflow.Refused(msg)
    start, end = int(parts[0]), int(parts[1])
    if start >= end:
        msg = f"{text!r}: START must be below END"
        raise workflow.Refused(msg)
    return start, end


def _parse_box(box: str | None) -> images.Box | None:
    if box is None:
        return None
    parts = box.split(",")
    if len(parts) != BOX_PARTS or not all(p.isdecimal() for p in parts):
        msg = f"--box takes X0,Y0,X1,Y1, got {box!r}"
        raise workflow.Refused(msg)
    x0, y0, x1, y1 = (int(p) for p in parts)
    if x1 <= x0 or y1 <= y0:
        msg = f"--box {box!r}: right and bottom must exceed left and top"
        raise workflow.Refused(msg)
    return (x0, y0, x1, y1)


def parse(
    where: str,
    row_range: str,
    box: str | None = None,
    resolves: int | None = None,
    *,
    is_file: bool = False,
) -> CutArgs:
    """Parse `junk cut [--file] ID[:PAGE] START:END [--box X0,Y0,X1,Y1] [--resolves ID]`; `Refused` otherwise."""
    chapter, page = _parse_where(where, is_file=is_file)
    start, end = parse_row_range(row_range)
    parsed_box = _parse_box(box)
    if resolves is not None and resolves <= 0:
        msg = f"--resolves must be a positive decision id, got {resolves}"
        raise workflow.Refused(msg)
    return CutArgs(chapter, page, start, end, parsed_box, resolves, is_file=is_file)


def command_text(args: CutArgs) -> str:
    """Return the canonical command string recorded on an act."""
    flag = "--file " if args.is_file else ""
    where = f"{args.chapter}" if args.page is None else f"{args.chapter}:{args.page}"
    box = "" if args.box is None else f" --box {','.join(map(str, args.box))}"
    res = "" if args.resolves is None else f" --resolves {args.resolves}"
    return f"junk cut {flag}{where} {args.start}:{args.end}{box}{res}"


def state(conn: db.Connection, key: str) -> Json:
    """Return the database part of the inputs digest: all active search template decision ids of the series."""
    return sorted(t.decision.id for t in decision_store.search_templates(conn, key).values())


def _digest(form: Json, db_state: Json, chapters: Sequence[tuple[int, str]]) -> str:
    value: Json = [form, db_state, sorted([list(c) for c in chapters])]
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()[: geometry_cmd.DIGEST_HEX]


def range_covered(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    """Return whether `[start, end)` lies wholly inside any span of `spans`."""
    return any(r0 <= start and end <= r1 for r0, r1 in spans)


def load_dossier(
    conn: db.Connection,
    target: db.Row,
    pub_fallback: db.Row | None,
    *,
    is_file: bool,
) -> tuple[str, Json] | None:
    """Return `(content_digest, document)` for the target's current `junk_dossier`, else None."""
    dossier_id = target["junk_dossier"] if is_file else (pub_fallback["junk_dossier"] if pub_fallback else None)
    if dossier_id is None:
        return None
    row = dossier_store.by_id(conn, int(dossier_id))
    if row is None:
        return None
    return row.content_digest, row.document


def _op_removed_span(op: Json, page_heights: Mapping[int, int]) -> tuple[int, tuple[int, int]] | None:
    if not isinstance(op, dict):
        return None
    page = op.get("page")
    if not (isinstance(page, int) and not isinstance(page, bool) and page in page_heights):
        return None
    h = page_heights[page]
    kind = op.get("op")
    if kind == "remove_page":
        return (page, (0, h)) if h > 0 else None
    if kind == "remove_rows":
        rows = op.get("rows")
        if isinstance(rows, list) and len(rows) == RANGE_PARTS:
            r0, r1 = rows[0], rows[1]
            if isinstance(r0, int) and not isinstance(r0, bool) and isinstance(r1, int) and not isinstance(r1, bool):
                y0, y1 = max(0, r0), min(h, r1)
                return (page, (y0, y1)) if y1 > y0 else None
    return None


def dossier_removed_by_page(
    dossier_digest: str,
    dossier_doc: Json,
    actual_digest: str,
    page_heights: Mapping[int, int],
) -> tuple[dict[int, list[tuple[int, int]]], bool]:
    """Return `(removed_spans_by_page, mismatch)` from a dossier's `remove_page`/`remove_rows` ops."""
    if dossier_digest != actual_digest:
        return {}, True
    edit_doc = dossier_doc.get("edit") if isinstance(dossier_doc, dict) else None
    ops = edit_doc.get("ops") if isinstance(edit_doc, dict) else None
    raw: dict[int, list[tuple[int, int]]] = {}
    if isinstance(ops, list):
        for op in ops:
            span = _op_removed_span(op, page_heights)
            if span is not None:
                raw.setdefault(span[0], []).append(span[1])
    return {p: edit.merge_intervals(spans) for p, spans in raw.items()}, False


class _DossierRefusalCtx(NamedTuple):
    dossier: tuple[str, Json]
    actual_digest: str
    cv: canvas.Canvas
    page: int
    span: tuple[int, int]
    anchor: tuple[int, int]


def _check_dossier_removed(args: CutArgs, ctx: _DossierRefusalCtx | None) -> None:
    if ctx is None or (args.resolves is None and resolver_store.active_resolve() is None):
        return
    page_heights = {p["page"]: p["h"] for p in ctx.cv.pages}
    removed_by_page, _ = dossier_removed_by_page(ctx.dossier[0], ctx.dossier[1], ctx.actual_digest, page_heights)
    page_removed = removed_by_page.get(ctx.page, ())
    y0, y1 = ctx.span
    if range_covered(y0, y1, page_removed) or range_covered(ctx.anchor[0], ctx.anchor[1], page_removed):
        label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
        msg = f"{label} page {ctx.page}: rows {y0}:{y1} are already removed in this file's current dossier"
        raise workflow.Refused(msg)


def _build_extracted_canvas(
    work: Path,
    tag: str,
    pages: geometry_cmd.CbzPages,
    layout: canvas.Layout,
    *,
    page_cache: dict[str, Image.Image] | None = None,
) -> tuple[canvas.Canvas, list[Path], list[str], list[strip.Size]]:
    paths, names, sizes = geometry_cmd.extract_to(work, tag, pages)
    cv = (
        canvas.build_canvas(paths, names, sizes, layout=layout)
        if page_cache is None
        else canvas.build_canvas_spec(paths, names, sizes, canvas.CanvasSpec(layout=layout), page_cache=page_cache)
    )
    # Remap CanvasPage["page"] back to archive indexes (not content-list indexes).
    remapped: tuple[canvas.CanvasPage, ...] = tuple(
        {
            "page": pages.indexes[i],
            "w": p["w"],
            "h": p["h"],
            "top": p["top"],
            "th": p["th"],
            "path": p["path"],
        }
        for i, p in enumerate(cv.pages)
    )
    cv = canvas.Canvas(cv.width, cv.height, remapped, cv.end_zones, cv.split, cv.layout, cv.page_shape)
    return cv, paths, names, sizes


def _load_chapter_series(conn: db.Connection, chapter_id: int) -> tuple[db.Row, db.Row, canvas.Layout, db.Row | None]:
    return geometry_cmd.load_target(conn, chapter_id, is_file=False, verb="inspect seams")


# ---------------------------------------------------------------- junk seams


def _resolve_seams_target(
    conn: db.Connection,
    args: Sequence[str],
    *,
    is_file: bool = False,
) -> tuple[db.Row, db.Row, canvas.Layout, db.Row | None, str | None]:
    if not args or len(args) > SEAM_ARGS_MAX:
        msg = "junk seams takes QUESTION_ID, CHAPTER, or CHAPTER PAGE|START:END|head|tail"
        raise workflow.Refused(msg)
    first = args[0]
    if not first.isdecimal():
        msg = f"junk seams takes a numeric id, got {first!r}"
        raise workflow.Refused(msg)
    ident = int(first)
    if is_file:
        pub, ser, layout, fb = geometry_cmd.load_target(conn, ident, is_file=True, verb="inspect seams")
        return pub, ser, layout, fb, args[1] if len(args) == SEAM_ARGS_MAX else None
    if len(args) == 1:
        q_rows = question_store.open_by_ids(conn, [ident])
        if q_rows:
            q = q_rows[0]
            series = conn.execute("SELECT * FROM series WHERE rules_key = %s", (q.series_key,)).fetchone()
            if series is None:
                msg = f"question {ident}: no series has key {q.series_key!r}"
                raise workflow.Refused(msg)
            waiting = conn.execute(
                """SELECT c.id FROM chapter c JOIN scan s ON s.chapter_id = c.id
                WHERE c.series_id = %s AND s.questions::jsonb @> to_jsonb(%s::bigint)
                ORDER BY c.id LIMIT 1""",
                (series["id"], ident),
            ).fetchone()
            if waiting is None:
                msg = f"question {ident} has no waiting chapter"
                raise workflow.Refused(msg)
            ch, ser, layout, fb = _load_chapter_series(conn, int(waiting["id"]))
            return ch, ser, layout, fb, None
    ch, ser, layout, fb = _load_chapter_series(conn, ident)
    return ch, ser, layout, fb, args[1] if len(args) == SEAM_ARGS_MAX else None


def _ruler_step(scale: float, min_px: int) -> int:
    return next((step for step in _RULER_STEPS if step * scale >= min_px), _RULER_STEPS[-1])


def draw_ruler(draw: ImageDraw.ImageDraw, pg: sheet_draw.SheetPage, y_offset: int = 0) -> None:
    """Draw a sheet's row numbers in its left RULER_W px using a scale-aware step from `_RULER_STEPS`."""
    font = sheet_draw.font()
    step = _ruler_step(pg.scale, _Y_LABEL_MIN_PX)
    first = (pg.a // step) * step
    drew = False
    for row in range(first, pg.b + 1, step):
        if row < pg.a:
            continue
        drew = True
        y = pg.y(row)
        draw.line((RULER_W - 8, y, RULER_W - 1, y), fill=BLACK, width=1)
        draw.text((2, max(0, min(pg.last_text(), y - 6))), str(row + y_offset), fill=BLACK, font=font)
    if not drew:
        y = pg.y(pg.a)
        draw.line((RULER_W - 8, y, RULER_W - 1, y), fill=BLACK, width=1)
        draw.text((2, max(0, min(pg.last_text(), y - 6))), str(pg.a + y_offset), fill=BLACK, font=font)


def draw_x_ruler(draw: ImageDraw.ImageDraw, x0: int, x1: int, scale: float, y_top: int) -> None:
    """Draw column numbers across `[x0, x1)` along `y_top` using a scale-aware step from `_RULER_STEPS`."""
    font = sheet_draw.font()
    step = _ruler_step(scale, _X_LABEL_MIN_PX)
    for col in range(math.ceil(x0 / step) * step, x1, step):
        x = RULER_W + round((col - x0) * scale)
        draw.line((x, y_top, x, y_top + 4), fill=BLACK, width=1)
        draw.text((x + 2, y_top + 2), str(col), fill=BLACK, font=font)


def ruled_crop(page: Image.Image, box: images.Box | None = None) -> tuple[Image.Image, float]:
    """Return `(sheet, scale)` of `page` cropped to `box` with native X/Y rulers inside sheet size caps."""
    cx0, cy0, cx1, cy1 = (0, 0, page.width, page.height) if box is None else box
    crop = page.crop((cx0, cy0, cx1, cy1))
    long = groups.SHEET_LONG_EDGE
    pixels = groups.SHEET_PIXELS - (RULER_W + X_RULER_H) * long
    scale = min(
        1.0,
        (long - RULER_W) / crop.width,
        (long - X_RULER_H) / crop.height,
        math.sqrt(pixels / (crop.width * crop.height)),
    )
    w, h = max(1, int(crop.width * scale)), max(1, int(crop.height * scale))
    sheet = Image.new("RGB", (RULER_W + w, h + X_RULER_H), WHITE)
    sheet.paste(crop.resize((w, h)), (RULER_W, 0))
    draw = ImageDraw.Draw(sheet)
    draw_ruler(draw, sheet_draw.SheetPage(cy0, cy1, scale, h))
    draw_x_ruler(draw, cx0, cx1, scale, h)
    return sheet, scale


class _PagesSheetCtx(NamedTuple):
    dest: Path
    target_id: int
    is_file: bool = False
    removed_by_page: Mapping[int, Sequence[tuple[int, int]]] = MappingProxyType({})
    dossier_mismatch: bool = False


def _draw_pages_seam_sheet(
    ctx: _PagesSheetCtx,
    lp: canvas.CanvasPage,
    cs: seams.CanvasSeams,
    cv: canvas.Canvas,
) -> tuple[Path, list[str]]:
    dest, target_id, is_file = ctx.dest, ctx.target_id, ctx.is_file
    im = Image.fromarray(np.asarray(strip.open_page(lp["path"])))
    scale = min(1.0, SHEET_W / im.width)
    sh = max(1, round(im.height * scale))
    sw = max(1, round(im.width * scale))
    scaled = im.resize((sw, sh))
    pg = sheet_draw.SheetPage(0, lp["h"], scale, sh)
    removed = ctx.removed_by_page.get(lp["page"], ())
    if removed:
        sheet_draw.washed(scaled, pg, list(removed))
    sheet = Image.new("RGB", (RULER_W + sw + 260, sh), WHITE)
    sheet.paste(scaled, (RULER_W, 0))
    draw = ImageDraw.Draw(sheet)
    draw_ruler(draw, pg)

    label = geometry_cmd.target_label(target_id, is_file=is_file)
    tag = geometry_cmd.target_tag(target_id, is_file=is_file)
    lines = [f"{label} page {lp['page']} ({lp['w']}x{lp['h']} px, native rows):"]
    if ctx.dossier_mismatch:
        lines.append("note: opened archive differs from junk_dossier; already-removed overlay skipped")
    lines.extend(f"  already removed {y0}:{y1} ({y1 - y0} px)" for y0, y1 in removed)
    top, th, h = lp["top"], lp["th"], lp["h"]
    if th > 0:
        clipped_voids = [
            (max(0, round((max(top, v0) - top) * h / th)), min(h, round((min(top + th, v1) - top) * h / th)))
            for v0, v1 in cs.voids
            if v1 > top and v0 < top + th and (min(top + th, v1) - max(top, v0)) < th
        ]
        for ny0, ny1 in clipped_voids:
            if ny1 <= ny0:
                continue
            y0, y1 = pg.span(ny0, ny1)
            draw.rectangle((RULER_W, y0, RULER_W + sw - 1, y1), outline=BLUE, width=2)
            lines.append(f"  void {ny0}:{ny1} ({ny1 - ny0} px)")
            lines.append(f"    candidate top 0:{ny0} ({ny0} px) | bottom {ny1}:{h} ({h - ny1} px)")
        clipped_gutters = [
            (max(0, round((max(top, g0) - top) * h / th)), min(h, round((min(top + th, g1) - top) * h / th)))
            for g0, g1 in cs.gutters
            if g1 > top and g0 < top + th and (min(top + th, g1) - max(top, g0)) < th
        ]
        for ny0, ny1 in clipped_gutters:
            if ny1 > ny0:
                y0, y1 = pg.span(ny0, ny1)
                draw.rectangle((RULER_W, y0, RULER_W + sw - 1, y1), outline=BLUE, width=1)
        for sm in seams.interior_seams(cv, top, top + th, canvas_seams=cs):
            ny = max(0, min(h - 1, round((sm["row"] - top) * h / th)))
            y = pg.y(ny)
            draw.line((RULER_W, y, RULER_W + sw - 1, y), fill=ORANGE, width=2)
            kinds = "+".join(sm["kinds"])
            lines.append(f"  seam {kinds} at row {ny} (score {sm['score']:.2f})")
            lines.append(f"    candidate top 0:{ny} ({ny} px) | bottom {ny}:{h} ({h - ny} px)")
            draw.text(
                (RULER_W + sw + 4, min(pg.last_text(), y)),
                f"{kinds} {ny} | t 0:{ny} b {ny}:{h}",
                fill=ORANGE,
                font=sheet_draw.font(),
            )
    out = dest / f"seams-{tag}-p{lp['page']}.png"
    sheet.save(out)
    lines.append(f"sheet: {out}")
    return out, lines


class _StripSheetCtx(NamedTuple):
    cfg: config.Config
    dest: Path
    target_id: int
    is_file: bool = False
    removed_by_page: Mapping[int, Sequence[tuple[int, int]]] = MappingProxyType({})
    dossier_mismatch: bool = False


def _draw_strip_markers(
    draw: ImageDraw.ImageDraw,
    pg: sheet_draw.SheetPage,
    sw: int,
    seg: segment.SegmentResult,
) -> list[str]:
    a, b = pg.a, pg.b
    cv, cs = seg.cv, seg.canvas_seams
    font = sheet_draw.font()
    lines: list[str] = []
    for v0, v1 in cs.voids:
        if v1 > a and v0 < b:
            y0, y1 = pg.span(v0, v1)
            draw.rectangle((RULER_W, y0, RULER_W + sw - 1, y1), outline=BLUE, width=2)
            lines.append(f"  void {v0}:{v1} ({v1 - v0} px)")
            lines.append(
                f"    candidate top {a}:{max(a, v0)} ({max(0, v0 - a)} px)"
                f" | bottom {min(b, v1)}:{b} ({max(0, b - v1)} px)"
            )
    for g0, g1 in cs.gutters:
        if g1 > a and g0 < b:
            y0, y1 = pg.span(g0, g1)
            draw.rectangle((RULER_W, y0, RULER_W + sw - 1, y1), outline=BLUE, width=1)
            lines.append(f"  gutter {g0}:{g1} ({g1 - g0} px)")
    for j in cs.junctions:
        if a <= j["row"] < b:
            y = pg.y(j["row"])
            tag = "agreed" if j["agreed"] else "lone"
            draw.line((RULER_W, y, RULER_W + sw - 1, y), fill=PURPLE, width=2)
            draw.text((RULER_W + sw + 4, min(pg.last_text(), y)), f"junc({tag}) {j['row']}", fill=PURPLE, font=font)
            lines.append(f"  junction({tag}) at {j['row']} (p{j['page_before']}->p{j['page_after']})")
    for sm in seams.interior_seams(cv, a, b, canvas_seams=cs):
        y = pg.y(sm["row"])
        kinds = "+".join(sm["kinds"])
        draw.line((RULER_W, y, RULER_W + sw - 1, y), fill=ORANGE, width=1)
        lines.append(f"  seam {kinds} at {sm['row']} (score {sm['score']:.2f})")
        lines.append(
            f"    candidate top {a}:{sm['row']} ({sm['row'] - a} px) | bottom {sm['row']}:{b} ({b - sm['row']} px)"
        )
    return lines


def _draw_strip_seam_sheet(
    ctx: _StripSheetCtx,
    seg: segment.SegmentResult,
    window: tuple[int, int],
    label: str,
) -> tuple[Path, list[str]]:
    cv = seg.cv
    a, b = max(0, window[0]), min(cv.height, window[1])
    t_label = geometry_cmd.target_label(ctx.target_id, is_file=ctx.is_file)
    if a >= b:
        msg = f"{t_label}: empty seam window {a}:{b}"
        raise workflow.Refused(msg)
    scale = min(1.0, SHEET_W / cv.width)
    sh = max(1, round((b - a) * scale))
    sw = max(1, round(cv.width * scale))
    strip_im = canvas.render_rows(cv, a, b).resize((sw, sh))
    pg = sheet_draw.SheetPage(a, b, scale, sh)
    visible_pages = {p["page"] for p in cv.pages if p["th"] > 0}
    canvas_removed = edit.merge_intervals(
        canvas.from_page_span(cv, p_idx, y0, y1)
        for p_idx, spans in ctx.removed_by_page.items()
        if p_idx in visible_pages
        for y0, y1 in spans
    )
    if canvas_removed:
        sheet_draw.washed(strip_im, pg, canvas_removed)
    sheet = Image.new("RGB", (RULER_W + sw + 240, sh), WHITE)
    sheet.paste(strip_im, (RULER_W, 0))
    draw = ImageDraw.Draw(sheet)
    draw_ruler(draw, pg)

    lines = [f"{t_label} strip rows {a}:{b} (canvas width {cv.width}):"]
    if ctx.dossier_mismatch:
        lines.append("note: opened archive differs from junk_dossier; already-removed overlay skipped")
    lines.extend(f"  already removed {r0}:{r1} ({r1 - r0} px)" for r0, r1 in canvas_removed if r1 > a and r0 < b)
    lines.extend(_draw_strip_markers(draw, pg, sw, seg))
    lines.extend(
        f"  unit {u['id']} ({u['kind']}) {u['rows'][0]}:{u['rows'][1]}"
        for u in seg.units
        if u["rows"][1] > a and u["rows"][0] < b
    )
    credit_runs = staff_credits.runs_over(
        lambda r0, r1: canvas.render_rows(cv, r0, r1),
        (cv.width, cv.height),
        [(a, b)],
        ctx.cfg["junk"]["ocr_device"],
    )
    lines.extend(f"  credit {cr.start}:{cr.end} roles={','.join(cr.roles)}" for cr in credit_runs)
    out = ctx.dest / f"seams-{geometry_cmd.target_tag(ctx.target_id, is_file=ctx.is_file)}-{label}.png"
    sheet.save(out)
    lines.append(f"sheet: {out}")
    return out, lines


def _seams_pages(
    ctx: _PagesSheetCtx,
    spec: str | None,
    cv: canvas.Canvas,
    cs: seams.CanvasSeams,
) -> list[str]:
    target_id, is_file = ctx.target_id, ctx.is_file
    if spec is None:
        end_pages = [cv.pages[0]] if len(cv.pages) == 1 else [cv.pages[0], cv.pages[-1]]
    elif spec == "head":
        end_pages = [cv.pages[0]]
    elif spec == "tail":
        end_pages = [cv.pages[-1]]
    elif spec.isdecimal():
        page_idx = int(spec)
        found = next((p for p in cv.pages if p["page"] == page_idx), None)
        if found is None:
            msg = f"{geometry_cmd.target_label(target_id, is_file=is_file)}: page {page_idx} is no content page"
            raise workflow.Refused(msg)
        end_pages = [found]
    else:
        msg = f"junk seams on a pages series takes PAGE, head, or tail, got {spec!r}"
        raise workflow.Refused(msg)
    out: list[str] = []
    for lp in end_pages:
        _, lines = _draw_pages_seam_sheet(ctx, lp, cs, cv)
        out.extend(lines)
    return out


def _seams_strip(
    ctx: _StripSheetCtx,
    spec: str | None,
    seg: segment.SegmentResult,
) -> list[str]:
    h = seg.cv.height
    if spec is None:
        windows = [("head", (0, min(h, SEAM_WINDOW)))]
        if h > SEAM_WINDOW:
            windows.append(("tail", (max(0, h - SEAM_WINDOW), h)))
    elif spec == "head":
        windows = [("head", (0, min(h, SEAM_WINDOW)))]
    elif spec == "tail":
        windows = [("tail", (max(0, h - SEAM_WINDOW), h))]
    elif ":" in spec:
        a, b = parse_row_range(spec, label="junk seams")
        windows = [(f"{a}-{b}", (max(0, a - CONTEXT), min(h, b + CONTEXT)))]
    else:
        msg = f"junk seams on a strip series takes head, tail, or START:END, got {spec!r}"
        raise workflow.Refused(msg)
    out: list[str] = []
    for label, win in windows:
        _, lines = _draw_strip_seam_sheet(ctx, seg, win, label)
        out.extend(lines)
    return out


def seams_sheet(cfg: config.Config, args: Sequence[str], *, is_file: bool = False) -> list[str]:
    """Draw seam sheets for a question, chapter, published file, page, or strip window (`junk seams`)."""
    with db.read_only_snapshot(cfg) as conn:
        target, _, layout, pub_fallback, spec = _resolve_seams_target(conn, args, is_file=is_file)
        dossier = load_dossier(conn, target, pub_fallback, is_file=is_file)
    label = geometry_cmd.target_label(int(target["id"]), is_file=is_file)
    cbz = geometry_cmd.resolve_target_cbz(cfg, target, pub_fallback, is_file=is_file)
    if cbz is None:
        msg = f"{label}: no readable download, retention original, or published file on this machine"
        raise workflow.Refused(msg)
    pages = geometry_cmd.read_cbz(cbz, need_digest=True)
    if pages is None or pages.digest is None:
        msg = f"{label}: its archive cannot be read ({cbz.name})"
        raise workflow.Refused(msg)
    with geometry_cmd.workspace(cfg) as work:
        dest = geometry_cmd.sheet_folder(work)
        page_cache: dict[str, Image.Image] = {}
        cv, _paths, _names, _sizes = _build_extracted_canvas(
            work, geometry_cmd.target_tag(int(target["id"]), is_file=is_file), pages, layout, page_cache=page_cache
        )
        page_heights = {p["page"]: p["h"] for p in cv.pages}
        removed_by_page, mismatch = (
            dossier_removed_by_page(dossier[0], dossier[1], pages.digest, page_heights)
            if dossier is not None
            else ({}, False)
        )
        if layout == "pages":
            cs = seams.find_seams(cv, page_cache=page_cache)
            pages_ctx = _PagesSheetCtx(
                dest,
                int(target["id"]),
                is_file=is_file,
                removed_by_page=removed_by_page,
                dossier_mismatch=mismatch,
            )
            return _seams_pages(pages_ctx, spec, cv, cs)
        seg = segment.segment_canvas(cv, page_cache=page_cache)
        ctx = _StripSheetCtx(
            cfg,
            dest,
            int(target["id"]),
            is_file=is_file,
            removed_by_page=removed_by_page,
            dossier_mismatch=mismatch,
        )
        return _seams_strip(ctx, spec, seg)


# ---------------------------------------------------------------- proposal & 2-stage check


class _Inputs(NamedTuple):
    chapter: db.Row
    series: db.Row
    key: str
    layout: canvas.Layout
    cuts: list[decision_store.SearchTemplate]
    state: Json
    files: list[db.Row]
    pub_fallback: db.Row | None = None


def _inputs(conn: db.Connection, args: CutArgs) -> _Inputs:
    target, series, layout, pub_fallback = geometry_cmd.load_target(
        conn, args.chapter, is_file=args.is_file, verb="cut"
    )
    key = decision_store.series_key(series)
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    geometry_cmd.check_resolves_active(conn, key, args.resolves, label=label)
    all_tpls = decision_store.search_templates(conn, key)
    cuts = [t for t in all_tpls.values() if t.kind == "cut"]
    files = library_copy.confirmed_files(conn, series["id"])
    return _Inputs(target, series, key, layout, cuts, state(conn, key), files, pub_fallback)


def _map_cut(cv: canvas.Canvas, args: CutArgs) -> tuple[canvas.CanvasPage, int, int, images.Box | None]:
    """Map `args` to `(canvas_page, native_y0, native_y1, native_box)`; refuse cross-page cuts."""
    if args.page is not None:
        lp = next((p for p in cv.pages if p["page"] == args.page), None)
        if lp is None:
            msg = f"chapter {args.chapter}: page {args.page} is no content page"
            raise workflow.Refused(msg)
        if args.end > lp["h"]:
            msg = f"chapter {args.chapter} page {args.page}: rows {args.start}:{args.end} exceed height {lp['h']}"
            raise workflow.Refused(msg)
        return lp, args.start, args.end, args.box
    if args.end > cv.height:
        msg = f"chapter {args.chapter}: rows {args.start}:{args.end} exceed canvas height {cv.height}"
        raise workflow.Refused(msg)
    for lp in cv.pages:
        p0, p1 = lp["top"], lp["top"] + lp["th"]
        if p0 <= args.start and args.end <= p1:
            scale_y = lp["h"] / lp["th"]
            ny0 = max(0, round((args.start - p0) * scale_y))
            ny1 = min(lp["h"], max(ny0 + 1, round((args.end - p0) * scale_y)))
            nbox: images.Box | None = None
            if args.box is not None:
                bx0, by0, bx1, by1 = args.box
                if not (0 <= bx0 < bx1 <= cv.width and args.start <= by0 < by1 <= args.end):
                    msg = (
                        f"chapter {args.chapter}: --box {args.box} must lie inside width {cv.width}"
                        f" and rows [{args.start}, {args.end})"
                    )
                    raise workflow.Refused(msg)
                scale_x = lp["w"] / cv.width
                nbox = (
                    round(bx0 * scale_x),
                    round((by0 - p0) * scale_y),
                    round(bx1 * scale_x),
                    round((by1 - p0) * scale_y),
                )
            return lp, ny0, ny1, nbox
        if lp["top"] < args.end and args.start < p1:
            msg = (
                f"chapter {args.chapter}: rows {args.start}:{args.end} cross page boundary at row {p1}:"
                " cut 1 page at a time"
            )
            raise workflow.Refused(msg)
    msg = f"chapter {args.chapter}: rows {args.start}:{args.end} do not fall on a content page"
    raise workflow.Refused(msg)


def _check_cut_overlap(
    args: CutArgs,
    inp: _Inputs,
    rgb: np.ndarray,
    width: int,
    own: badges.Match,
) -> None:
    if not inp.cuts:
        return
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    tail = "" if resolver_store.active_resolve() is not None else ": undo its act first to cut it anew"
    old = badges.find(rgb, [t.badge for t in inp.cuts], width, cut_indices=range(len(inp.cuts)))
    for m in old.matches:
        if badges.overlaps(m.tight, own.tight):
            tpl = inp.cuts[m.badge]
            pad_top, pad_bottom = propose_lookup.scale_cut_pads(tpl.pad_top, tpl.pad_bottom, width, tpl.badge.width)
            ry0, ry1 = propose_lookup.cut_row_span(m.tight, pad_top, pad_bottom, rgb.shape[0])
            ok, why = outcome.cut_rows_blank_outside_mask(rgb, ry0, ry1, m.tight, tpl.badge.mask)
            if ok and ry0 <= own.tight[1] and own.tight[3] <= ry1:
                msg = f"{label}: cut decision {tpl.decision.id} already cuts this anchor{tail}"
            elif not ok:
                msg = f"{label}: cut decision {tpl.decision.id} matches this anchor but skips it here ({why}){tail}"
            else:
                msg = (
                    f"{label}: cut decision {tpl.decision.id} matches this anchor"
                    f" but cuts only rows {ry0}:{ry1} (not {own.tight[1]}:{own.tight[3]}){tail}"
                )
            raise workflow.Refused(msg)


def _kept_violation(
    label: str,
    layout: canvas.Layout,
    page_heights: Sequence[int],
    page_widths: Sequence[int],
    removed_by_page: dict[int, list[tuple[int, int]]],
) -> str | None:
    if not removed_by_page:
        return None
    if layout == "pages":
        for i, h in enumerate(page_heights):
            if _remaining_px(h, removed_by_page.get(i, [])) > 0:
                return None
        return f"{label}: would drop all {len(page_heights)} content pages"
    modal_w, laid, total_h = strip.strip_layout(list(zip(page_widths, page_heights, strict=True)))
    del modal_w
    kept_px = 0
    for i, lp in enumerate(laid):
        rem = _remaining_px(lp["h"], removed_by_page.get(i, []))
        kept_px += round(rem * lp["th"] / lp["h"]) if lp["h"] > 0 else 0
    if kept_px <= 0:
        return f"{label}: would leave 0 px of the {total_h} px strip"
    if total_h >= MIN_STRIP_KEPT and kept_px < MIN_STRIP_KEPT:
        return f"{label}: would leave {kept_px} px of the {total_h} px strip (minimum {MIN_STRIP_KEPT})"
    return None


def _remaining_px(height: int, intervals: Sequence[tuple[int, int]]) -> int:
    return sum(b - a for a, b in edit.surviving_row_spans(height, intervals))


class _Band(NamedTuple):
    """A place's cut rows in gray at `UNLIKE_W` px wide, and the anchor's first row among them."""

    gray: np.ndarray
    anchor: int


class _Cutter(NamedTuple):
    """A cut template as the series is checked with: its badge and pads, its target's label and cut rows.

    Without `bands` no file's rows are compared.
    """

    badge: badges.Badge
    pads: tuple[int, int]
    own: str
    bands: list[_Band]


def band(rgb: np.ndarray, place: geometry_cmd.Place) -> _Band:
    """Return a place's cut rows as `unlike` compares them."""
    w = rgb.shape[1]
    gray = cv2.cvtColor(np.ascontiguousarray(rgb[place.y0 : place.y1]), cv2.COLOR_RGB2GRAY)
    size = (UNLIKE_W, max(1, len(gray) * UNLIKE_W // w))
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.int16)
    return _Band(small, (place.tight[1] - place.y0) * UNLIKE_W // w)


def unlike(a: _Band, b: _Band) -> float:
    """Return the share of pixels over `UNLIKE_LEVELS` apart where 2 cuts' rows fit best, anchor on anchor.

    Only rows both have are compared, and a shift moves a quarter of them at most: a thin cut keeps rows to compare.
    """
    best, level = 1.0, a.anchor - b.anchor
    shared = min(len(a.gray), len(b.gray) + level) - max(0, level)
    most = min(UNLIKE_SHIFT, max(0, shared) // 4)
    for shift in range(-most, most + 1):
        off = level + shift
        top, bottom = max(0, off), min(len(a.gray), len(b.gray) + off)
        if bottom <= top:
            continue
        apart = np.abs(a.gray[top:bottom] - b.gray[top - off : bottom - off]) > UNLIKE_LEVELS
        best = min(best, float(apart.mean()))
    return best


def _page_places(
    rgb: np.ndarray, page: int, width: int, badge: badges.Badge, pads: tuple[int, int]
) -> tuple[list[geometry_cmd.Place], int]:
    """Return where the template cuts a page of a chapter `width` px wide, and how many matches it skips."""
    pad_top, pad_bottom = propose_lookup.scale_cut_pads(pads[0], pads[1], width, badge.width)
    places: list[geometry_cmd.Place] = []
    rejected = 0
    for m in badges.find(rgb, [badge], width, cut_indices={0}).matches:
        y0, y1 = propose_lookup.cut_row_span(m.tight, pad_top, pad_bottom, rgb.shape[0])
        if outcome.cut_rows_blank_outside_mask(rgb, y0, y1, m.tight, badge.mask)[0]:
            places.append(geometry_cmd.Place(page, y0, y1, m.tight))
        else:
            rejected += 1
    return places, rejected


def _scan_one_cbz(
    label: str,
    cbz: Path,
    layout: canvas.Layout,
    cutter: _Cutter,
) -> geometry_cmd.Scan | None:
    pages = geometry_cmd.read_cbz(cbz)
    if pages is None:
        return None
    hits = 0
    rejected = 0
    removed_by_page: dict[int, list[tuple[int, int]]] = {}
    looks: list[geometry_cmd.Look] = []
    for i, raw in enumerate(pages.raws):
        try:
            rgb = images.open_rgb(raw)
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            return None
        places, skipped = _page_places(rgb, pages.indexes[i], pages.width, cutter.badge, cutter.pads)
        hits += len(places)
        rejected += skipped
        if places:
            removed_by_page[i] = [(p.y0, p.y1) for p in places]
        if cutter.bands and label != cutter.own:
            looks.extend(
                geometry_cmd.Look(label, cbz, p, min(unlike(rows, own) for own in cutter.bands))
                for p in places
                for rows in [band(rgb, p)]
            )
    violation = _kept_violation(
        label,
        layout,
        [h for _, h in pages.sizes],
        [w for w, _ in pages.sizes],
        removed_by_page,
    )
    return geometry_cmd.Scan(hits, rejected, violation, max(looks, key=lambda look: look.unlike, default=None))


def _run_two_stage_check(
    cfg: config.Config,
    files: geometry_cmd.SeriesFiles,
    layout: canvas.Layout,
    cutter: _Cutter,
    *,
    on_progress: Callable[[], object] | None = None,
) -> geometry_cmd.CheckSummary:
    return geometry_cmd.scan_series_cbzs(
        cfg,
        files.open_rows,
        files.pub_rows,
        lambda label, cbz: _scan_one_cbz(label, cbz, layout, cutter),
        on_progress=on_progress,
    )


def _sheet_images(
    rgb: np.ndarray,
    y0: int,
    y1: int,
    anchor: images.Box,
) -> tuple[Image.Image, Image.Image]:
    """Return `(unit_im, context_im)` for `decided/` storage and proposal preview."""
    return Image.fromarray(rgb[y0:y1, :]), _context_image(rgb, y0, y1, anchor, CONTEXT)


def _context_image(rgb: np.ndarray, y0: int, y1: int, anchor: images.Box, context: int) -> Image.Image:
    """Return the cut rows washed grey, with `context` rows above and below and the anchor outlined."""
    h, w = rgb.shape[:2]
    c0, c1 = max(0, y0 - context), min(h, y1 + context)
    ctx_arr = rgb[c0:c1, :].copy()
    ctx_im = Image.fromarray(ctx_arr)
    pg = sheet_draw.SheetPage(c0, c1, 1.0, c1 - c0)
    sheet_draw.washed(ctx_im, pg, [(y0, y1)])
    draw = ImageDraw.Draw(ctx_im)
    ax0, ay0, ax1, ay1 = anchor
    draw.rectangle((ax0, ay0 - c0, ax1 - 1, ay1 - c0 - 1), outline=ORANGE, width=2)
    draw.line((0, y0 - c0, w - 1, y0 - c0), fill=GREEN, width=2)
    draw.line((0, y1 - c0 - 1, w - 1, y1 - c0 - 1), fill=GREEN, width=2)
    return ctx_im


def _place_tiles(label: str, rgb: np.ndarray, place: geometry_cmd.Place) -> list[tuple[str, Image.Image]]:
    """Return a cut place as labelled tiles at `TILE_W` px wide at most, split where 1 is taller than a sheet."""
    im = _context_image(rgb, place.y0, place.y1, place.tight, PREVIEW_CONTEXT)
    if im.width > geometry_cmd.TILE_W:
        im = im.resize((geometry_cmd.TILE_W, max(1, round(im.height * geometry_cmd.TILE_W / im.width))))
    name = f"{label} page {place.page}: rows {place.y0}:{place.y1} go (grey)"
    step = geometry_cmd.tile_max_h(geometry_cmd.TILE_W + 8)
    return [
        (name if top == 0 else f"{name}, continued", im.crop((0, top, im.width, min(im.height, top + step))))
        for top in range(0, im.height, step)
    ]


class _Plan(NamedTuple):
    inputs: _Inputs
    badge: badges.Badge
    pad_top: int
    pad_bottom: int
    page: int
    y0: int
    y1: int
    own: badges.Match
    unit_im: Image.Image
    context_im: Image.Image
    summary: geometry_cmd.CheckSummary | None
    credits: list[staff_credits.CreditRun]
    digest: str
    pages: geometry_cmd.CbzPages
    learned_on: str
    limit: str | None

    @property
    def clean(self) -> bool:
        return self.summary is not None and not self.summary.stage2_failures and not self.credits


def _credits(
    cfg: config.Config, cv: canvas.Canvas, rows: tuple[int, int], digest: str
) -> list[staff_credits.CreditRun]:
    """Return the official staff credits on the cut's canvas rows; none for a proposal already previewed as clean."""
    active = resolver_store.active_resolve()
    if active is not None and geometry_cmd.marker_path(active[1], digest, "preview").is_file():
        return []
    return staff_credits.runs_over(
        lambda r0, r1: canvas.render_rows(cv, r0, r1), (cv.width, cv.height), [rows], cfg["junk"]["ocr_device"]
    )


def _plan(
    cfg: config.Config,
    args: CutArgs,
    *,
    run_check: bool = True,
    on_progress: Callable[[], object] | None = None,
) -> _Plan:
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    with db.read_only_snapshot(cfg) as conn:
        inp = _inputs(conn, args)
        dossier = load_dossier(conn, inp.chapter, inp.pub_fallback, is_file=args.is_file)
        db_digest: str | None = (
            str(inp.chapter["content_digest"]) if (not args.is_file and inp.chapter["content_digest"]) else None
        )
        if args.is_file and dossier is not None:
            db_digest = dossier[0]
    opened = geometry_cmd.target_archive(cfg, inp.chapter, inp.pub_fallback, inp.files, is_file=args.is_file)
    if opened is None:
        msg = f"{label}: no usable download, retention original, or published file on this machine"
        raise workflow.Refused(msg)
    inp = inp._replace(cuts=[t for t in inp.cuts if decision_store.applies(t.decision, opened.limit)])
    pages = geometry_cmd.read_cbz(opened.cbz, need_digest=True)
    if pages is None or pages.digest is None:
        msg = f"{label}: its archive cannot be read ({opened.cbz.name})"
        raise workflow.Refused(msg)
    content_digest = db_digest if db_digest is not None else pages.digest
    with geometry_cmd.workspace(cfg) as work:
        cv, _, _, _ = _build_extracted_canvas(
            work, geometry_cmd.target_tag(args.chapter, is_file=args.is_file), pages, inp.layout
        )
        lp, y0, y1, nbox = _map_cut(cv, args)
        rgb = np.asarray(strip.open_page(lp["path"]))
        try:
            badge, pad_top, pad_bottom = badges.make_cut_template(rgb, y0, y1, pages.width, box=nbox)
        except ValueError as e:
            msg = f"{label}: {e}"
            raise workflow.Refused(msg) from None
        finds = badges.find(rgb, [badge], pages.width, cut_indices={0})
        anchor_box: images.Box = nbox if nbox is not None else (0, y0 + pad_top, rgb.shape[1], y1 - pad_bottom)
        own_hits = [m for m in finds.matches if badges.overlaps(m.tight, anchor_box)]
        if not own_hits:
            msg = f"{label}: cut anchor is not found again inside rows {y0}:{y1}"
            raise workflow.Refused(msg)
        own = own_hits[0]
        ok, why = outcome.cut_rows_blank_outside_mask(rgb, y0, y1, own.tight, badge.mask)
        if not ok:
            msg = f"{label}: cut refused ({why})"
            raise workflow.Refused(msg)
        _check_cut_overlap(args, inp, rgb, pages.width, own)
        refusal_ctx = (
            _DossierRefusalCtx(dossier, pages.digest, cv, lp["page"], (y0, y1), (own.tight[1], own.tight[3]))
            if dossier is not None
            else None
        )
        _check_dossier_removed(args, refusal_ctx)
        summary = (
            _run_two_stage_check(
                cfg,
                geometry_cmd.load_series_chapters(cfg, inp.series["id"], opened.copy),
                inp.layout,
                _Cutter(badge, (pad_top, pad_bottom), label, []),
                on_progress=on_progress,
            )
            if run_check
            else None
        )
        form: list[Json] = [
            "cut",
            "file" if args.is_file else "chapter",
            args.chapter,
            lp["page"],
            y0,
            y1,
            pad_top,
            pad_bottom,
            badges.search_key(badge),
        ]
        if args.box is not None:
            form.append(list(args.box))
        if args.resolves is not None:
            form.append(["resolves", args.resolves])
        digest = _digest(form, inp.state, [(args.chapter, content_digest)])
        credit_runs = _credits(cfg, cv, canvas.from_page_span(cv, lp["page"], y0, y1), digest)
        unit_im, context_im = _sheet_images(rgb, y0, y1, own.tight)
    return _Plan(
        inputs=inp,
        badge=badge,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        page=lp["page"],
        y0=y0,
        y1=y1,
        own=own,
        unit_im=unit_im,
        context_im=context_im,
        summary=summary,
        credits=credit_runs,
        digest=digest,
        pages=pages,
        learned_on=opened.copy,
        limit=opened.limit,
    )


def _summary_lines(plan: _Plan, args: CutArgs) -> list[str]:
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    lines = [
        (
            f"{label} page {plan.page}: cut rows {plan.y0}:{plan.y1}"
            f" (pad top {plan.pad_top}, bottom {plan.pad_bottom}, anchor {plan.own.tight})"
        ),
    ]
    if plan.summary is not None:
        lines.extend(geometry_cmd.summary_lines(plan.summary))
    lines.extend(
        f"warning: official staff credit at canvas rows {cr.start}:{cr.end} ({', '.join(cr.roles)})"
        for cr in plan.credits
    )
    return lines


def _save_preview(cfg: config.Config, args: CutArgs, plan: _Plan) -> Path:
    with geometry_cmd.workspace(cfg) as work:
        dest = geometry_cmd.sheet_folder(work)
        out = (
            dest
            / f"cut-{geometry_cmd.target_tag(args.chapter, is_file=args.is_file)}-p{plan.page}-{plan.y0}-{plan.y1}.png"
        )
        plan.context_im.save(out)
        return out


def propose(cfg: config.Config, args: CutArgs) -> list[str]:
    """Propose a remembered cut decision, writing only its preview sheet; return lines with its digest."""
    plan = _plan(cfg, args)
    if plan.summary is not None:
        geometry_cmd.save_proposal_cache(
            cfg,
            plan.digest,
            plan.inputs.key,
            plan.inputs.state,
            geometry_cmd.ProposalCache(plan.summary.matched_pub_ids),
        )
    out = _save_preview(cfg, args, plan)
    return [
        *_summary_lines(plan, args),
        f"sheet: {out}",
        f"digest: {plan.digest} (record it with --record DIGEST)",
    ]


def _meta(args: CutArgs, plan: _Plan) -> geometry_cmd.ProposalMeta:
    inp = plan.inputs
    return geometry_cmd.ProposalMeta(
        int(inp.series["id"]),
        inp.key,
        inp.state,
        args.chapter,
        args.is_file,
        inp.chapter,
        plan.digest,
        args.resolves,
        plan.learned_on,
        plan.limit,
    )


def _write_cut(
    cfg: config.Config,
    conn: db.Connection,
    args: CutArgs,
    plan: _Plan,
    matched_pub_ids: Sequence[int],
) -> tuple[int, list[str]]:
    geom = json.dumps({"kind": "cut", "pad_top": plan.pad_top, "pad_bottom": plan.pad_bottom}, separators=(",", ":"))
    spec = geometry_cmd.SearchDecisionWrite(
        _meta(args, plan),
        "cut",
        command_text(args),
        badges.search_key(plan.badge),
        geom,
        plan.page,
        plan.own.tight,
        (plan.y0, plan.y1),
        plan.unit_im,
        plan.context_im,
        matched_pub_ids,
        state,
        "search",
    )
    act, tail = geometry_cmd.write_search_decision(cfg, conn, spec)
    return act, [*_summary_lines(plan, args), *tail]


def _series_check(
    cfg: config.Config,
    args: CutArgs,
    plan: _Plan,
    bands: list[_Band],
    *,
    on_progress: Callable[[], object] | None = None,
) -> geometry_cmd.CheckSummary:
    """Check a planned cut against the series' open chapters and confirmed files as they are now.

    `bands` are the target's own cut rows, which the other files' are compared with.
    """
    files = geometry_cmd.load_series_chapters(cfg, plan.inputs.series["id"], plan.learned_on)
    own = geometry_cmd.scan_label(args.chapter, is_file=args.is_file)
    cutter = _Cutter(plan.badge, (plan.pad_top, plan.pad_bottom), own, bands)
    return _run_two_stage_check(cfg, files, plan.inputs.layout, cutter, on_progress=on_progress)


def record(
    cfg: config.Config,
    conn: db.Connection,
    args: CutArgs,
    given: str,
) -> tuple[int, list[str]]:
    """Record a remembered cut proposal in 1 act when its digest is still `given`; return `(act_id, lines)`."""
    geometry_cmd.ensure_record_allowed()
    plan = _plan(cfg, args, run_check=False)
    cutter = _Cutter(
        plan.badge, (plan.pad_top, plan.pad_bottom), geometry_cmd.scan_label(args.chapter, is_file=args.is_file), []
    )
    matched = geometry_cmd.matched_for_record(
        cfg,
        _meta(args, plan),
        given,
        lambda files: _run_two_stage_check(cfg, files, plan.inputs.layout, cutter),
    )
    return _write_cut(cfg, conn, args, plan, matched)


def _own_places[R](
    cfg: config.Config,
    args: CutArgs,
    plan: _Plan,
    use: Callable[[np.ndarray, geometry_cmd.Place], R],
    *,
    on_progress: Callable[[], object] | None = None,
) -> list[R]:
    """Return `use` of each place a planned cut's template cuts in its own target, over all its pages.

    Refused when the rows the cut names are not among them.
    """
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    pads = (plan.pad_top, plan.pad_bottom)

    def on_page(at: tuple[int, bytes]) -> list[R]:
        rgb = geometry_cmd.decode_page(label, at[1])
        places = _page_places(rgb, at[0], plan.pages.width, plan.badge, pads)[0]
        if at[0] == plan.page and not any(p.y0 < plan.y1 and plan.y0 < p.y1 for p in places):
            msg = f"{label}: the template does not cut its own rows {plan.y0}:{plan.y1}: change the rows"
            raise workflow.Refused(msg)
        return [use(rgb, p) for p in places]

    found = geometry_cmd.in_threads(
        cfg, on_page, list(zip(plan.pages.indexes, plan.pages.raws, strict=True)), on_progress=on_progress
    )
    return [r for on in found for r in on]


def _own_tiles(
    cfg: config.Config,
    args: CutArgs,
    plan: _Plan,
    *,
    on_progress: Callable[[], object] | None = None,
) -> list[tuple[str, Image.Image]]:
    """Return the tiles of every place the template cuts in its own target."""
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    found = _own_places(cfg, args, plan, lambda rgb, p: _place_tiles(label, rgb, p), on_progress=on_progress)
    return [t for tiles in found for t in tiles]


def _look_tiles(look: geometry_cmd.Look) -> list[tuple[str, Image.Image]]:
    """Return the tiles of the place where another file's cut differs most, read from the file again."""
    pages = geometry_cmd.read_cbz(look.cbz)
    if pages is None:
        msg = f"{look.label}: its archive cannot be read ({look.cbz.name})"
        raise workflow.Refused(msg)
    rgb = geometry_cmd.decode_page(look.label, pages.raws[pages.indexes.index(look.place.page)])
    return _place_tiles(f"{look.label} ({look.unlike:.0%} different),", rgb, look.place)


def _save_previews(
    args: CutArgs, plan: _Plan, folder: Path, kind: str, tiles: Sequence[tuple[str, Image.Image]]
) -> list[str]:
    """Write a cut's preview sheets into the session's folder; return their `matches:` lines."""
    stem = f"cut-{geometry_cmd.target_tag(args.chapter, is_file=args.is_file)}-p{plan.page}-{plan.y0}-{plan.y1}-{kind}"
    lines: list[str] = []
    for i, sheet in enumerate(geometry_cmd.stacked_sheets(tiles), 1):
        path = folder / f"{stem}-{i}.png"
        sheet.save(path)
        lines.append(f"matches: {path}")
    return lines


def _confirm_cached_cut(
    cfg: config.Config,
    conn: db.Connection,
    args: CutArgs,
    state_ctx: tuple[_Plan, geometry_cmd.ProposalCache],
    *,
    on_progress: Callable[[], object] | None = None,
) -> tuple[int | None, list[str]]:
    """Confirm a previewed cut on Call 3 using cached series results, scanning only delta/skipped rows."""
    plan, cached = state_ctx
    delta = geometry_cmd.delta_series_rows(cfg, int(plan.inputs.series["id"]), plan.learned_on, cached)
    if delta is None:
        return _confirm_full_cut(cfg, conn, args, plan, on_progress=on_progress)
    files, current_pub_ids = delta
    delta_checked = 0
    delta_matched: set[int] = set()
    if files.open_rows or files.pub_rows:
        cutter = _Cutter(
            plan.badge,
            (plan.pad_top, plan.pad_bottom),
            geometry_cmd.scan_label(args.chapter, is_file=args.is_file),
            [],
        )
        delta_summary = _run_two_stage_check(cfg, files, plan.inputs.layout, cutter, on_progress=on_progress)
        if delta_summary.stage2_failures:
            return None, [
                *_summary_lines(plan._replace(summary=delta_summary), args),
                "nothing recorded: the series check refused this cut: change the rows or record no_safe_geometry",
                f"digest: {plan.digest}",
            ]
        delta_checked = delta_summary.open_checked + delta_summary.pub_checked
        delta_matched = set(delta_summary.matched_pub_ids)
        plan = plan._replace(summary=delta_summary)
    matched = sorted({i for i in cached.matched_pub_ids if i in current_pub_ids} | delta_matched)
    act, lines = _write_cut(cfg, conn, args, plan, matched)
    lines.insert(1, f"series check reused from previous call; {delta_checked} new file(s) checked")
    return act, lines


def _confirm_full_cut(
    cfg: config.Config,
    conn: db.Connection,
    args: CutArgs,
    plan: _Plan,
    *,
    on_progress: Callable[[], object] | None = None,
) -> tuple[int | None, list[str]]:
    summary = _series_check(cfg, args, plan, [], on_progress=on_progress)
    plan = plan._replace(summary=summary)
    if not plan.clean:
        return None, [
            *_summary_lines(plan, args),
            "nothing recorded: the series check refused this cut: change the rows or record no_safe_geometry",
            f"digest: {plan.digest}",
        ]
    return _write_cut(cfg, conn, args, plan, summary.matched_pub_ids)


def _apply_previewed(
    cfg: config.Config, conn: db.Connection, args: CutArgs, folder: Path
) -> tuple[int | None, list[str]]:
    """Preview a cut's own target first; given again, check the series and record when clean.

    A cut that differs in other files is shown there once more before it is recorded, reusing the series check on
    the 3rd call (scanning only newly added or previously skipped rows).
    """
    beat = workflow.Heartbeat(conn, resolver_store.OWNER).beat
    plan = _plan(cfg, args, run_check=False)
    marker = geometry_cmd.marker_path(folder, plan.digest, "preview")
    if not marker.is_file():
        sheets = _save_previews(args, plan, folder, "matches", _own_tiles(cfg, args, plan, on_progress=beat))
        if plan.credits:
            tail = "nothing recorded: the rows hold official staff credits: change them or record no_safe_geometry"
        else:
            marker.write_text("ok\n", encoding="utf-8")
            tail = (
                "preview written (nothing recorded): Read every matches sheet above; if only junk is grey, re-run the"
                " exact same command to check the series and record, else change the rows or record no_safe_geometry"
            )
        return None, [*_summary_lines(plan, args), *sheets, tail, f"digest: {plan.digest}"]
    shown = geometry_cmd.marker_path(folder, plan.digest, "others")
    cache_file = geometry_cmd.proposal_cache_path(cfg, plan.digest)
    if shown.is_file():
        cached = geometry_cmd.load_proposal_cache(cfg, plan.digest, plan.inputs.key, plan.inputs.state)
        act, lines = (
            _confirm_cached_cut(cfg, conn, args, (plan, cached), on_progress=beat)
            if cached is not None
            else _confirm_full_cut(cfg, conn, args, plan, on_progress=beat)
        )
        if act is not None:
            geometry_cmd.clear_resolve_markers(marker, shown, cache_file)
        return act, lines
    summary = _series_check(cfg, args, plan, _own_places(cfg, args, plan, band, on_progress=beat), on_progress=beat)
    plan = plan._replace(summary=summary)
    if not plan.clean:
        return None, [
            *_summary_lines(plan, args),
            "nothing recorded: the series check refused this cut: change the rows or record no_safe_geometry",
            f"digest: {plan.digest}",
        ]
    differing = sorted((k for k in summary.looks if k.unlike > UNLIKE_MAX), key=lambda k: -k.unlike)[:LOOKS_MAX]
    if differing:
        geometry_cmd.save_proposal_cache(
            cfg,
            plan.digest,
            plan.inputs.key,
            plan.inputs.state,
            geometry_cmd.ProposalCache(
                summary.matched_pub_ids,
                list(summary.checked_open_ids),
                list(summary.checked_pub_ids),
            ),
        )
        sheets = _save_previews(
            args,
            plan,
            folder,
            "others",
            [t for tiles in geometry_cmd.in_threads(cfg, _look_tiles, differing, on_progress=beat) for t in tiles],
        )
        shown.write_text("ok\n", encoding="utf-8")
        return None, [
            *_summary_lines(plan, args),
            *sheets,
            (
                "nothing recorded: this cut looks different in the files above: Read every matches sheet; if only junk"
                " is grey in each, re-run the exact same command to record, else change the rows or record"
                " no_safe_geometry"
            ),
            f"digest: {plan.digest}",
        ]
    act, lines = _write_cut(cfg, conn, args, plan, summary.matched_pub_ids)
    geometry_cmd.clear_resolve_markers(marker, shown, cache_file)
    return act, lines


def apply_if_clean(
    cfg: config.Config,
    conn: db.Connection,
    args: CutArgs,
) -> tuple[int | None, list[str]]:
    """Check and record immediately when clean (0 stage-2 failures, 0 staff-credit warnings); else print proposal.

    Inside `junk resolve`, the first call only previews the cut in its own target.
    """
    if (active := resolver_store.active_resolve()) is not None:
        return _apply_previewed(cfg, conn, args, active[1])
    plan = _plan(cfg, args)
    matched = plan.summary.matched_pub_ids if plan.summary is not None else []
    if not plan.clean:
        geometry_cmd.save_proposal_cache(
            cfg, plan.digest, plan.inputs.key, plan.inputs.state, geometry_cmd.ProposalCache(matched)
        )
        out = _save_preview(cfg, args, plan)
        return None, [
            *_summary_lines(plan, args),
            f"sheet: {out}",
            "--apply-if-clean did not record: resolve warnings/failures or record manually with --record DIGEST",
            f"digest: {plan.digest}",
        ]
    return _write_cut(cfg, conn, args, plan, matched)
