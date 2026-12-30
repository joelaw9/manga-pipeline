"""`junk cut` (SPEC "Junk decisions", decision commands): unified strip & pages remembered cuts.

- `junk cut --seams QUESTION_ID`
- `junk cut --seams CHAPTER`
- `junk cut --seams CHAPTER PAGE|START:END|head|tail`
- `junk cut CHAPTER[:PAGE] START:END [--box X0,Y0,X1,Y1] [--resolves ID] [--record DIGEST | --apply-if-clean]`

Writes `found_by='search'` decisions with `geometry={"kind": "cut", "pad_top": ..., "pad_bottom": ...}` via
`decision_store.upsert` and snapshots under `<paths.candidates>/decided/` via `question_store.write_decided_images`.
Overlap refusal is scoped strictly to active `tpl.kind == "cut"` templates of the series. Performs a 2-stage pre-store
check across all open chapters and confirmed published files of the series (`original` when usable and present, else
`library_path`; no `reach` row is inserted) and warns/blocks `--apply-if-clean` on `staff_credits.runs_over` hits.
"""

import contextlib
import hashlib
import json
import math
import shutil
import time
import uuid
import zipfile
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from manga_pipeline import archive, config, db, errors, images, retention, strip, workflow
from manga_pipeline.junk import (
    badges,
    canvas,
    cleanup,
    decision_store,
    dossier_store,
    groups,
    outcome,
    propose_lookup,
    question_store,
    reach,
    resolver_store,
    seams,
    segment,
    sheet_draw,
    staff_credits,
)
from manga_pipeline.replies import Json

DIGEST_HEX = 16  # hex digits of a digest
SCRATCH = "junk-cut"  # <paths.scratch>/junk-cut/<pid>/: a call's sheets (outside a review) and its pages (x/)
PROPOSALS_DIR = "proposals"  # <paths.scratch>/junk-cut/proposals/<digest>.json: cached matched published_file_ids
PROPOSAL_TTL_S = 86400  # prune proposal cache files older than 24h when writing a new entry
CONTEXT = 300  # rows shown above and below a strip window or proposal sheet
PREVIEW_CONTEXT = 160  # rows shown above and below a cut in a `junk resolve` preview
TILE_W = 960  # px: preview sheets keep 1:1 native scale up to this width
LABEL_H = 18  # px above each tile for its label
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
_WEBP_MIN_LEN = 16  # RIFF + size + WEBP + chunk fourcc
_VP8X_FLAGS_LEN = 21  # header bytes needed to read the VP8X flags byte
_VP8X_FLAGS_BYTE = 20  # VP8X feature flags (0: static, no alpha, no ICC, no EXIF/XMP, no animation)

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


def target_label(target_id: int, *, is_file: bool) -> str:
    """Return `'file ID'` or `'chapter ID'` for logs and errors."""
    return f"file {target_id}" if is_file else f"chapter {target_id}"


def target_tag(target_id: int, *, is_file: bool) -> str:
    """Return `'fID'` or `'ID'` for sheet filenames."""
    return f"f{target_id}" if is_file else str(target_id)


def scan_label(target_id: int, *, is_file: bool) -> str:
    """Return `'published file ID'` or `'chapter ID'` matching `scan_series_cbzs`."""
    return f"published file {target_id}" if is_file else f"chapter {target_id}"


def target_info_fields(target_id: int, *, is_file: bool) -> tuple[int | None, int | None]:
    """Return `(chapter, file)` fields for `DecidedInfo`."""
    return (None, target_id) if is_file else (target_id, None)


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


@contextlib.contextmanager
def workspace(cfg: config.Config) -> Generator[Path]:
    """Yield this call's scratch folder (`groups.scratch_folder`); its extracted pages (`x/`) are removed on exit."""
    own = groups.scratch_folder(cfg, SCRATCH)
    try:
        yield own
    finally:
        shutil.rmtree(own / "x", ignore_errors=True)


def sheet_folder(work: Path) -> Path:
    """Return where sheets go: `MANGA_JUNK_RESOLVE_DIR` inside `junk resolve`, else `work`."""
    if (active := resolver_store.active_resolve()) is not None:
        dest = active[1]
        dest.mkdir(parents=True, exist_ok=True)
        return dest
    work.mkdir(parents=True, exist_ok=True)
    return work


def state(conn: db.Connection, key: str) -> Json:
    """Return the database part of the inputs digest: all active search template decision ids of the series."""
    return sorted(t.decision.id for t in decision_store.search_templates(conn, key).values())


def _digest(form: Json, db_state: Json, chapters: Sequence[tuple[int, str]]) -> str:
    value: Json = [form, db_state, sorted([list(c) for c in chapters])]
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()[:DIGEST_HEX]


def _usable_local(cfg: config.Config, stored: str | None) -> Path | None:
    if not stored or workflow.unusable_here(stored):
        return None
    path = config.to_local(cfg, stored)
    return path if errors.exists(path) else None


def _chapter_cbz(cfg: config.Config, row: db.Row) -> Path | None:
    """Return an open chapter's local download or retention copy, else None."""
    stored = row["download_path"]
    if not stored or workflow.unusable_here(stored) or not row["content_digest"]:
        return None
    path = config.to_local(cfg, stored)
    with workflow.share_errors():
        if errors.exists(path):
            return path
        return retention.find(cfg, path, row["content_digest"])


def published_cbz(cfg: config.Config, row: db.Row) -> Path | None:
    """Return a confirmed published file's `original` when usable and present, else `library_path`, else None."""
    with workflow.share_errors():
        return _usable_local(cfg, row["original"]) or _usable_local(cfg, row["library_path"])


class CbzPages(NamedTuple):
    """A chapter/file's content pages read into memory (raw bytes) with archive indexes, sizes, and optional digest."""

    indexes: list[int]
    names: list[str]
    raws: list[bytes]
    sizes: list[strip.Size]
    width: int
    digest: str | None = None


def read_cbz(cbz: Path, *, need_digest: bool = False) -> CbzPages | None:
    """Read a CBZ's content page bytes and sizes (plus full archive digest only when `need_digest=True`)."""
    try:
        with zipfile.ZipFile(cbz) as z:
            names = archive.archive_pages(z.namelist())
            content = strip.content_indexes(names)
            if need_digest:
                content_set = set(content)
                raws: list[bytes] = []
                sha1s: list[str] = []
                for i, name in enumerate(names):
                    data = z.read(name)
                    sha1s.append(archive.sha1(data))
                    if i in content_set:
                        raws.append(data)
                digest = archive.sha1s_digest(sha1s)
            else:
                raws = [z.read(names[i]) for i in content]
                digest = None
            sizes = [images.dimensions(r) or images.open_flat(r)[0].size for r in raws]
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        return None
    if not content or (need_digest and digest is None):
        return None
    width, _, _ = strip.strip_layout(sizes)
    return CbzPages(content, names, raws, sizes, width, digest)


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
    return {p: list(canvas.merge_spans(spans)) for p, spans in raw.items()}, False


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
        label = target_label(args.chapter, is_file=args.is_file)
        msg = f"{label} page {ctx.page}: rows {y0}:{y1} are already removed in this file's current dossier"
        raise workflow.Refused(msg)


def require_written(target_id: int, res: decision_store.UpsertResult, *, is_file: bool = False) -> int:
    """Return the written decision id, or raise `workflow.Refused` if an existing owner kept the exact template key."""
    if res.decision_id is None:
        kept = ", ".join(map(str, res.kept_decision_ids))
        msg = f"{target_label(target_id, is_file=is_file)}: decision {kept} already owns this exact template key"
        raise workflow.Refused(msg)
    return res.decision_id


def extract_to(work: Path, tag: str, pages: CbzPages) -> tuple[list[Path], list[str], list[strip.Size]]:
    """Write content pages under `work/x/<tag>/` so `canvas.build_canvas` / `segment_chapter` can open them lazily."""
    folder = work / "x" / tag
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    names: list[str] = []
    sizes: list[strip.Size] = []
    for n, (raw, size) in enumerate(zip(pages.raws, pages.sizes, strict=True)):
        ext = Path(pages.names[pages.indexes[n]]).suffix or ".png"
        dest = folder / f"{n:04d}{ext}"
        dest.write_bytes(raw)
        paths.append(dest)
        names.append(f"{n:04d}{ext}")
        sizes.append(size)
    return paths, names, sizes


def _build_extracted_canvas(
    work: Path,
    tag: str,
    pages: CbzPages,
    layout: canvas.Layout,
    *,
    page_cache: dict[str, Image.Image] | None = None,
) -> tuple[canvas.Canvas, list[Path], list[str], list[strip.Size]]:
    paths, names, sizes = extract_to(work, tag, pages)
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


def published_file_for_chapter(conn: db.Connection, chapter: db.Row) -> db.Row | None:
    """Return the confirmed `published_file` for `chapter` (prefer `published_file_id`, else newest dossier link)."""
    pf_id = chapter["published_file_id"]
    if pf_id is not None:
        row = conn.execute(
            "SELECT id, original, library_path, junk_dossier FROM published_file WHERE id = %s AND state = 'confirmed'",
            (pf_id,),
        ).fetchone()
        if row is not None:
            return row
    return conn.execute(
        """SELECT pf.id, pf.original, pf.library_path, pf.junk_dossier
           FROM published_file pf
           JOIN dossier d ON d.id = pf.junk_dossier
           WHERE pf.state = 'confirmed' AND d.chapter_id = %s
           ORDER BY pf.id DESC LIMIT 1""",
        (chapter["id"],),
    ).fetchone()


def load_target(
    conn: db.Connection,
    target_id: int,
    *,
    is_file: bool,
    verb: str = "cut",
) -> tuple[db.Row, db.Row, canvas.Layout, db.Row | None]:
    """Load `(target_row, series_row, layout, pub_fallback)` for a chapter or confirmed published file."""
    label = target_label(target_id, is_file=is_file)
    if is_file:
        pub = conn.execute(
            "SELECT * FROM published_file WHERE id = %s AND state = 'confirmed'",
            (target_id,),
        ).fetchone()
        if pub is None:
            msg = f"no confirmed published file {target_id}"
            raise workflow.Refused(msg)
        series = db.one_row(
            conn,
            "SELECT s.*, sc.layout FROM series s LEFT JOIN series_conversion sc ON sc.series_id = s.id WHERE s.id = %s",
            (pub["series_id"],),
        )
        pub_fallback: db.Row | None = pub
        target = pub
    else:
        chapter = conn.execute("SELECT * FROM chapter WHERE id = %s", (target_id,)).fetchone()
        if chapter is None:
            msg = f"no chapter {target_id}"
            raise workflow.Refused(msg)
        series = db.one_row(
            conn,
            "SELECT s.*, sc.layout FROM series s LEFT JOIN series_conversion sc ON sc.series_id = s.id WHERE s.id = %s",
            (chapter["series_id"],),
        )
        pub_fallback = published_file_for_chapter(conn, chapter)
        target = chapter
    if not series["rules_key"]:
        msg = f"{label}: series {series['id']} has no folder yet: {verb} once it is admitted"
        raise workflow.Refused(msg)
    if series["layout"] not in ("pages", "strip"):
        msg = f"{label}: its series' layout is not decided yet"
        raise workflow.Refused(msg)
    resolver_store.check_series_in_scope(decision_store.series_key(series))
    layout: canvas.Layout = "strip" if series["layout"] == "strip" else "pages"
    return target, series, layout, pub_fallback


def resolve_target_cbz(
    cfg: config.Config,
    target: db.Row,
    pub_fallback: db.Row | None,
    *,
    is_file: bool,
) -> Path | None:
    """Resolve local CBZ path for a chapter (download/retention, else pub fallback) or published file."""
    if is_file:
        return published_cbz(cfg, target)
    cbz = _chapter_cbz(cfg, target)
    if cbz is not None:
        return cbz
    return None if pub_fallback is None else published_cbz(cfg, pub_fallback)


def check_target_state(
    conn: db.Connection,
    target_id: int,
    expected: db.Row,
    given: str,
    *,
    is_file: bool,
) -> None:
    """Verify the target row has not changed between proposal and commit."""
    if is_file:
        pf = conn.execute(
            "SELECT library_path, junk_dossier, state FROM published_file WHERE id = %s",
            (target_id,),
        ).fetchone()
        if (
            pf is None
            or pf["state"] != "confirmed"
            or pf["library_path"] != expected["library_path"]
            or pf["junk_dossier"] != expected["junk_dossier"]
        ):
            msg = f"stale: file {target_id} changed since digest {given} was proposed"
            raise workflow.Refused(msg)
        return
    ch = conn.execute("SELECT content_digest FROM chapter WHERE id = %s", (target_id,)).fetchone()
    if ch is None or ch["content_digest"] != expected["content_digest"]:
        msg = f"stale: chapter {target_id} changed since digest {given} was proposed"
        raise workflow.Refused(msg)


def resolve_determiner(conn: db.Connection, resolves: int | None) -> str:
    """Return `'human'` outside `junk resolve`; inside it inherit `--resolves`'s determiner (else `'claude'`)."""
    if resolver_store.active_resolve() is None:
        return "human"
    if resolves is None:
        return "claude"
    target = decision_store.get(conn, resolves)
    if target is None or not target.active:
        msg = f"stale: --resolves {resolves} is no longer an active decision"
        raise workflow.Refused(msg)
    return target.determiner


def _load_chapter_series(conn: db.Connection, chapter_id: int) -> tuple[db.Row, db.Row, canvas.Layout, db.Row | None]:
    return load_target(conn, chapter_id, is_file=False, verb="cut")


# ---------------------------------------------------------------- --seams


def _resolve_seams_target(
    conn: db.Connection,
    args: Sequence[str],
    *,
    is_file: bool = False,
) -> tuple[db.Row, db.Row, canvas.Layout, db.Row | None, str | None]:
    if not args or len(args) > SEAM_ARGS_MAX:
        msg = "--seams takes QUESTION_ID, CHAPTER, or CHAPTER PAGE|START:END|head|tail"
        raise workflow.Refused(msg)
    first = args[0]
    if not first.isdecimal():
        msg = f"--seams takes a numeric id, got {first!r}"
        raise workflow.Refused(msg)
    ident = int(first)
    if is_file:
        pub, ser, layout, fb = load_target(conn, ident, is_file=True, verb="cut")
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

    label = target_label(target_id, is_file=is_file)
    tag = target_tag(target_id, is_file=is_file)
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
    t_label = target_label(ctx.target_id, is_file=ctx.is_file)
    if a >= b:
        msg = f"{t_label}: empty seam window {a}:{b}"
        raise workflow.Refused(msg)
    scale = min(1.0, SHEET_W / cv.width)
    sh = max(1, round((b - a) * scale))
    sw = max(1, round(cv.width * scale))
    strip_im = canvas.render_rows(cv, a, b).resize((sw, sh))
    pg = sheet_draw.SheetPage(a, b, scale, sh)
    visible_pages = {p["page"] for p in cv.pages if p["th"] > 0}
    canvas_removed = list(
        canvas.merge_spans(
            [
                canvas.from_page_span(cv, p_idx, y0, y1)
                for p_idx, spans in ctx.removed_by_page.items()
                if p_idx in visible_pages
                for y0, y1 in spans
            ]
        )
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
    out = ctx.dest / f"seams-{target_tag(ctx.target_id, is_file=ctx.is_file)}-{label}.png"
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
            msg = f"{target_label(target_id, is_file=is_file)}: page {page_idx} is no content page"
            raise workflow.Refused(msg)
        end_pages = [found]
    else:
        msg = f"--seams on a pages series takes PAGE, head, or tail, got {spec!r}"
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
        a, b = parse_row_range(spec)
        windows = [(f"{a}-{b}", (max(0, a - CONTEXT), min(h, b + CONTEXT)))]
    else:
        msg = f"--seams on a strip series takes head, tail, or START:END, got {spec!r}"
        raise workflow.Refused(msg)
    out: list[str] = []
    for label, win in windows:
        _, lines = _draw_strip_seam_sheet(ctx, seg, win, label)
        out.extend(lines)
    return out


def seams_sheet(cfg: config.Config, args: Sequence[str], *, is_file: bool = False) -> list[str]:
    """Draw seam sheets for a question, chapter, published file, page, or strip window (`junk cut --seams`)."""
    with db.read_only_snapshot(cfg) as conn:
        target, _, layout, pub_fallback, spec = _resolve_seams_target(conn, args, is_file=is_file)
        dossier = load_dossier(conn, target, pub_fallback, is_file=is_file)
    label = target_label(int(target["id"]), is_file=is_file)
    cbz = resolve_target_cbz(cfg, target, pub_fallback, is_file=is_file)
    if cbz is None:
        msg = f"{label}: no readable download, retention original, or published file on this machine"
        raise workflow.Refused(msg)
    pages = read_cbz(cbz, need_digest=True)
    if pages is None or pages.digest is None:
        msg = f"{label}: its archive cannot be read ({cbz.name})"
        raise workflow.Refused(msg)
    with workspace(cfg) as work:
        dest = sheet_folder(work)
        page_cache: dict[str, Image.Image] = {}
        cv, _paths, _names, _sizes = _build_extracted_canvas(
            work, target_tag(int(target["id"]), is_file=is_file), pages, layout, page_cache=page_cache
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
    pub_fallback: db.Row | None = None


def _inputs(conn: db.Connection, args: CutArgs) -> _Inputs:
    target, series, layout, pub_fallback = load_target(conn, args.chapter, is_file=args.is_file, verb="cut")
    key = decision_store.series_key(series)
    label = target_label(args.chapter, is_file=args.is_file)
    if args.resolves is not None:
        resolved = decision_store.get(conn, args.resolves)
        if resolved is None or not resolved.active or resolved.series_key != key:
            msg = f"{label}: --resolves {args.resolves} is not an active decision of series {key}"
            raise workflow.Refused(msg)
    all_tpls = decision_store.search_templates(conn, key)
    cuts = [t for t in all_tpls.values() if t.kind == "cut"]
    return _Inputs(target, series, key, layout, cuts, state(conn, key), pub_fallback)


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
    label = target_label(args.chapter, is_file=args.is_file)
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


def _proposal_cache_dir(cfg: config.Config) -> Path:
    return config.abs_path(cfg["paths"]["scratch"]) / SCRATCH / PROPOSALS_DIR


def proposal_cache_path(cfg: config.Config, digest: str) -> Path:
    """Return the scratch cache JSON path for proposal `digest`."""
    return _proposal_cache_dir(cfg) / f"{digest}.json"


class ProposalCache(NamedTuple):
    """Cached series-check result for a proposal digest."""

    matched_pub_ids: list[int]
    checked_open_ids: list[int] | None = None
    checked_pub_ids: list[int] | None = None


def _is_positive_int_list(value: Json) -> list[int] | None:
    if not isinstance(value, list) or not all(type(i) is int and i > 0 for i in value):
        return None
    return [i for i in value if type(i) is int]


def save_proposal_cache(
    cfg: config.Config,
    digest: str,
    series_key: str,
    db_state: Json,
    cache: ProposalCache,
) -> None:
    """Persist cached series-check ids for `digest` under scratch, pruning entries older than `PROPOSAL_TTL_S`."""
    folder = _proposal_cache_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - PROPOSAL_TTL_S
    for entry in folder.glob("*.json"):
        with contextlib.suppress(OSError):
            if entry.stat().st_mtime < cutoff:
                entry.unlink(missing_ok=True)
    payload: dict[str, Json] = {
        "digest": digest,
        "series_key": series_key,
        "state": db_state,
        "matched_pub_ids": sorted({int(i) for i in cache.matched_pub_ids}),
    }
    if cache.checked_open_ids is not None:
        payload["checked_open_ids"] = sorted({int(i) for i in cache.checked_open_ids})
    if cache.checked_pub_ids is not None:
        payload["checked_pub_ids"] = sorted({int(i) for i in cache.checked_pub_ids})
    target = proposal_cache_path(cfg, digest)
    part = folder / f"{digest}-{uuid.uuid4().hex[:8]}.json.part"
    part.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    part.replace(target)


def load_proposal_cache(
    cfg: config.Config,
    digest: str,
    series_key: str,
    db_state: Json,
) -> ProposalCache | None:
    """Return cached series-check ids for `digest` when valid and matching state, else None."""
    target = proposal_cache_path(cfg, digest)
    try:
        raw: Json = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("digest") != digest or raw.get("series_key") != series_key or raw.get("state") != db_state:
        return None
    ids = _is_positive_int_list(raw.get("matched_pub_ids"))
    if ids is None:
        return None
    raw_open = raw.get("checked_open_ids")
    raw_pub = raw.get("checked_pub_ids")
    checked_open = None if raw_open is None else _is_positive_int_list(raw_open)
    checked_pub = None if raw_pub is None else _is_positive_int_list(raw_pub)
    if (raw_open is not None and checked_open is None) or (raw_pub is not None and checked_pub is None):
        return None
    return ProposalCache(ids, checked_open, checked_pub)


def load_series_chapters(conn: db.Connection, series_id: int) -> tuple[list[db.Row], list[db.Row]]:
    """Return `(open_chapters, confirmed_published_files)` for `series_id`, ordered by id."""
    open_rows = conn.execute(
        """SELECT id, content_digest, download_path FROM chapter
        WHERE series_id = %s AND status <> 'done' ORDER BY id""",
        (series_id,),
    ).fetchall()
    pub_rows = conn.execute(
        "SELECT id, original, library_path FROM published_file WHERE series_id = %s AND state = 'confirmed'"
        " ORDER BY id",
        (series_id,),
    ).fetchall()
    return open_rows, pub_rows


class Place(NamedTuple):
    """1 place a cut template takes rows: archive page, its rows and the anchor's box in the page's own pixels."""

    page: int
    y0: int
    y1: int
    tight: images.Box


class Look(NamedTuple):
    """Where a file's cut differs most from the template's own: its place and the share of unlike pixels."""

    label: str
    cbz: Path
    place: Place
    unlike: float


class Scan(NamedTuple):
    """What a template does in 1 file: clean hits, matches skipped, why the file refuses it, its worst cut."""

    hits: int
    rejected: int
    violation: str | None = None
    look: Look | None = None


class CheckSummary(NamedTuple):
    """Counts and matched published file ids from a pre-store series geometry check."""

    open_checked: int
    open_hits: int
    open_rejected: int
    pub_checked: int
    pub_hits: int
    pub_rejected: int
    matched_pub_ids: list[int]
    stage2_failures: list[str]
    skipped: list[str]
    looks: tuple[Look, ...] = ()
    checked_open_ids: tuple[int, ...] = ()
    checked_pub_ids: tuple[int, ...] = ()


def summary_lines(summary: CheckSummary, *, rejected_label: str = "non-blank skipped") -> list[str]:
    """Format open-chapter and published-file pre-store check summary lines."""
    pub_list = f" [{', '.join(map(str, summary.matched_pub_ids))}]" if summary.matched_pub_ids else ""
    lines = [
        (
            f"open chapters: checked {summary.open_checked}, {summary.open_hits} clean hit(s),"
            f" {summary.open_rejected} {rejected_label}"
        ),
        (
            f"published files: checked {summary.pub_checked}, {summary.pub_hits} clean hit(s){pub_list},"
            f" {summary.pub_rejected} {rejected_label}"
        ),
    ]
    if summary.looks:
        worst = max(summary.looks, key=lambda look: look.unlike)
        lines.append(f"most unlike the template's own rows: {worst.label} page {worst.place.page} ({worst.unlike:.1%})")
    lines.extend(f"stage 2 refused: {fail}" for fail in summary.stage2_failures)
    lines.extend(f"skipped: {skip}" for skip in summary.skipped)
    return lines


def in_threads[T, R](cfg: config.Config, fn: Callable[[T], R], items: Sequence[T]) -> list[R]:
    """Return `fn` of each item, in input order, run on `convert.workers` threads at once.

    Once a call fails (or the wait is interrupted), the calls not started are cancelled; the first failed item's error
    is raised. OpenCV's own threads are off meanwhile: each worker's core is its own.
    """
    own_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(cfg["convert"]["workers"]) as pool:
            futures = [pool.submit(fn, item) for item in items]
            try:
                wait(futures, return_when=FIRST_EXCEPTION)
            finally:
                for f in futures:
                    f.cancel()  # only calls not started: a done or running one stays as it is
        for f in futures:
            if not f.cancelled() and (e := f.exception()) is not None:
                raise e
        return [f.result() for f in futures]
    finally:
        cv2.setNumThreads(own_threads)


def scan_series_cbzs(
    cfg: config.Config,
    open_rows: Sequence[db.Row],
    pub_rows: Sequence[db.Row],
    scan_one: Callable[[str, Path], Scan | None],
) -> CheckSummary:
    """Scan all open chapters and confirmed published files of a series via `scan_one`, several at once."""

    def scan(find: Callable[[config.Config, db.Row], Path | None], *, is_file: bool, row: db.Row) -> Scan | str:
        label = scan_label(int(row["id"]), is_file=is_file)
        cbz = find(cfg, row)
        if cbz is None:
            return f"{label} (unavailable)"
        res = scan_one(label, cbz)
        return f"{label} (unreadable)" if res is None else res

    scanned = in_threads(
        cfg,
        lambda job: scan(job[0], is_file=job[1], row=job[2]),
        [
            *((_chapter_cbz, False, row) for row in open_rows),
            *((published_cbz, True, row) for row in pub_rows),
        ],
    )
    open_checked = open_hits = open_rejected = 0
    pub_checked = pub_hits = pub_rejected = 0
    checked_open_ids: list[int] = []
    checked_pub_ids: list[int] = []
    matched_pub_ids: list[int] = []
    stage2_failures: list[str] = []
    skipped: list[str] = []

    for row, res in zip(open_rows, scanned[: len(open_rows)], strict=True):
        if isinstance(res, str):
            skipped.append(res)
            continue
        hits, rej, violation, _ = res
        open_checked += 1
        checked_open_ids.append(int(row["id"]))
        open_hits += hits
        open_rejected += rej
        if violation is not None:
            stage2_failures.append(violation)

    for row, res in zip(pub_rows, scanned[len(open_rows) :], strict=True):
        if isinstance(res, str):
            skipped.append(res)
            continue
        hits, rej, violation, _ = res
        pub_checked += 1
        checked_pub_ids.append(int(row["id"]))
        pub_hits += hits
        pub_rejected += rej
        if hits > 0:
            matched_pub_ids.append(int(row["id"]))
        if violation is not None:
            stage2_failures.append(violation)

    return CheckSummary(
        open_checked,
        open_hits,
        open_rejected,
        pub_checked,
        pub_hits,
        pub_rejected,
        matched_pub_ids,
        stage2_failures,
        skipped,
        tuple(res.look for res in scanned if isinstance(res, Scan) and res.look is not None),
        tuple(checked_open_ids),
        tuple(checked_pub_ids),
    )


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
    merged: list[tuple[int, int]] = []
    for a, b in sorted(intervals):
        lo, hi = max(0, a), min(height, b)
        if lo >= hi:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return height - sum(b - a for a, b in merged)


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


def band(rgb: np.ndarray, place: Place) -> _Band:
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
) -> tuple[list[Place], int]:
    """Return where the template cuts a page of a chapter `width` px wide, and how many matches it skips."""
    pad_top, pad_bottom = propose_lookup.scale_cut_pads(pads[0], pads[1], width, badge.width)
    places: list[Place] = []
    rejected = 0
    for m in badges.find(rgb, [badge], width, cut_indices={0}).matches:
        y0, y1 = propose_lookup.cut_row_span(m.tight, pad_top, pad_bottom, rgb.shape[0])
        if outcome.cut_rows_blank_outside_mask(rgb, y0, y1, m.tight, badge.mask)[0]:
            places.append(Place(page, y0, y1, m.tight))
        else:
            rejected += 1
    return places, rejected


def decode_scan_page(raw: bytes) -> NDArray[np.uint8]:
    """Decode a page to contiguous uint8 RGB, using OpenCV for static VP8 or zero-flag VP8X WebP."""
    if (
        len(raw) >= _WEBP_MIN_LEN
        and raw[:4] == b"RIFF"
        and raw[8:12] == b"WEBP"
        and (
            raw[12:16] == b"VP8 "
            or (raw[12:16] == b"VP8X" and len(raw) >= _VP8X_FLAGS_LEN and raw[_VP8X_FLAGS_BYTE] == 0)
        )
    ):
        try:
            rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR_RGB)
        except cv2.error:
            rgb = None
        if rgb is not None and rgb.ndim == images.RGB_CHANNELS and rgb.shape[2] == images.RGB_CHANNELS:
            return np.ascontiguousarray(rgb, dtype=np.uint8)
    return np.ascontiguousarray(images.open_flat(raw)[0].convert("RGB"), dtype=np.uint8)


def decode_page(label: str, raw: bytes) -> np.ndarray:
    """Return a page decoded as the scan decodes it (RGB, composited onto white); Refused when it cannot be."""
    try:
        return decode_scan_page(raw)
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"{label}: cannot decode a page ({e})"
        raise workflow.Refused(msg) from None


def _scan_one_cbz(
    label: str,
    cbz: Path,
    layout: canvas.Layout,
    cutter: _Cutter,
) -> Scan | None:
    pages = read_cbz(cbz)
    if pages is None:
        return None
    hits = 0
    rejected = 0
    removed_by_page: dict[int, list[tuple[int, int]]] = {}
    looks: list[Look] = []
    for i, raw in enumerate(pages.raws):
        try:
            rgb = decode_scan_page(raw)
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
                Look(label, cbz, p, min(unlike(rows, own) for own in cutter.bands))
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
    return Scan(hits, rejected, violation, max(looks, key=lambda look: look.unlike, default=None))


def _run_two_stage_check(
    cfg: config.Config,
    open_rows: Sequence[db.Row],
    pub_rows: Sequence[db.Row],
    layout: canvas.Layout,
    cutter: _Cutter,
) -> CheckSummary:
    return scan_series_cbzs(
        cfg,
        open_rows,
        pub_rows,
        lambda label, cbz: _scan_one_cbz(label, cbz, layout, cutter),
    )


def tile_max_h(sheet_w: int) -> int:
    """Return the tallest tile a preview sheet `sheet_w` px wide holds within `groups` image caps."""
    return max(1, min(groups.SHEET_LONG_EDGE, groups.SHEET_PIXELS // sheet_w) - 4 - LABEL_H)


def stacked_sheets(tiles: Sequence[tuple[str, Image.Image]]) -> list[Image.Image]:
    """Pack preview tiles 1 per row at 1:1 scale up to `TILE_W`, split within `groups` image caps."""
    if not tiles:
        return [Image.new("RGB", (TILE_W, LABEL_H + 4), "white")]
    width_scaled = [
        (
            label,
            im.resize((round(im.width * s), max(1, round(im.height * s))))
            if (s := min(1.0, TILE_W / im.width)) < 1
            else im,
        )
        for label, im in tiles
    ]
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    label_w = max(math.ceil(measure.textlength(lbl)) for lbl, _ in width_scaled) + 6
    sheet_w = min(TILE_W + 8, max(200, max(im.width for _, im in width_scaled) + 8, label_w))
    max_h = LABEL_H + tile_max_h(sheet_w)
    max_tile_h = max_h - LABEL_H
    scaled = [
        (
            label,
            im.resize((max(1, round(im.width * (max_tile_h / im.height))), max_tile_h))
            if im.height > max_tile_h
            else im,
        )
        for label, im in width_scaled
    ]
    pages: list[list[tuple[str, Image.Image]]] = []
    cur: list[tuple[str, Image.Image]] = []
    cur_h = 0
    for item in scaled:
        tile_h = LABEL_H + item[1].height
        if cur and cur_h + tile_h > max_h:
            pages.append(cur)
            cur = []
            cur_h = 0
        cur.append(item)
        cur_h += tile_h
    if cur:
        pages.append(cur)
    out: list[Image.Image] = []
    for page in pages:
        total_h = sum(LABEL_H + im.height for _, im in page) + 4
        sheet = Image.new("RGB", (sheet_w, total_h), "white")
        draw = ImageDraw.Draw(sheet)
        y = 0
        for label, im in page:
            draw.text((2, y + 2), label, fill=(0, 0, 0))
            sheet.paste(im, (4, y + LABEL_H))
            y += LABEL_H + im.height
        out.append(sheet)
    return out


def marker_path(folder: Path, digest: str, kind: str) -> Path:
    """Return the file in a `junk resolve` session's folder that marks a proposal's `kind` of sheets as written."""
    return folder / f"{kind}-{digest}.ok"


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


def _place_tiles(label: str, rgb: np.ndarray, place: Place) -> list[tuple[str, Image.Image]]:
    """Return a cut place as labelled tiles at `TILE_W` px wide at most, split where 1 is taller than a sheet."""
    im = _context_image(rgb, place.y0, place.y1, place.tight, PREVIEW_CONTEXT)
    if im.width > TILE_W:
        im = im.resize((TILE_W, max(1, round(im.height * TILE_W / im.width))))
    name = f"{label} page {place.page}: rows {place.y0}:{place.y1} go (grey)"
    step = tile_max_h(TILE_W + 8)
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
    summary: CheckSummary | None
    credits: list[staff_credits.CreditRun]
    digest: str
    pages: CbzPages

    @property
    def clean(self) -> bool:
        return self.summary is not None and not self.summary.stage2_failures and not self.credits


def _credits(
    cfg: config.Config, cv: canvas.Canvas, rows: tuple[int, int], digest: str
) -> list[staff_credits.CreditRun]:
    """Return the official staff credits on the cut's canvas rows; none for a proposal already previewed as clean."""
    active = resolver_store.active_resolve()
    if active is not None and marker_path(active[1], digest, "preview").is_file():
        return []
    return staff_credits.runs_over(
        lambda r0, r1: canvas.render_rows(cv, r0, r1), (cv.width, cv.height), [rows], cfg["junk"]["ocr_device"]
    )


def _plan(cfg: config.Config, args: CutArgs, *, run_check: bool = True) -> _Plan:
    label = target_label(args.chapter, is_file=args.is_file)
    with db.read_only_snapshot(cfg) as conn:
        inp = _inputs(conn, args)
        open_rows, pub_rows = load_series_chapters(conn, inp.series["id"]) if run_check else ([], [])
        dossier = load_dossier(conn, inp.chapter, inp.pub_fallback, is_file=args.is_file)
        db_digest: str | None = (
            str(inp.chapter["content_digest"]) if (not args.is_file and inp.chapter["content_digest"]) else None
        )
        if args.is_file and dossier is not None:
            db_digest = dossier[0]
    cbz = resolve_target_cbz(cfg, inp.chapter, inp.pub_fallback, is_file=args.is_file)
    if cbz is None:
        msg = f"{label}: no usable download, retention original, or published file on this machine"
        raise workflow.Refused(msg)
    pages = read_cbz(cbz, need_digest=True)
    if pages is None or pages.digest is None:
        msg = f"{label}: its archive cannot be read ({cbz.name})"
        raise workflow.Refused(msg)
    content_digest = db_digest if db_digest is not None else pages.digest
    with workspace(cfg) as work:
        cv, _, _, _ = _build_extracted_canvas(work, target_tag(args.chapter, is_file=args.is_file), pages, inp.layout)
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
            _run_two_stage_check(cfg, open_rows, pub_rows, inp.layout, _Cutter(badge, (pad_top, pad_bottom), label, []))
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
    )


def _summary_lines(plan: _Plan, args: CutArgs) -> list[str]:
    label = target_label(args.chapter, is_file=args.is_file)
    lines = [
        (
            f"{label} page {plan.page}: cut rows {plan.y0}:{plan.y1}"
            f" (pad top {plan.pad_top}, bottom {plan.pad_bottom}, anchor {plan.own.tight})"
        ),
    ]
    if plan.summary is not None:
        lines.extend(summary_lines(plan.summary))
    lines.extend(
        f"warning: official staff credit at canvas rows {cr.start}:{cr.end} ({', '.join(cr.roles)})"
        for cr in plan.credits
    )
    return lines


def _save_preview(cfg: config.Config, args: CutArgs, plan: _Plan) -> Path:
    with workspace(cfg) as work:
        dest = sheet_folder(work)
        out = dest / f"cut-{target_tag(args.chapter, is_file=args.is_file)}-p{plan.page}-{plan.y0}-{plan.y1}.png"
        plan.context_im.save(out)
        return out


def propose(cfg: config.Config, args: CutArgs) -> list[str]:
    """Propose a remembered cut decision, writing only its preview sheet; return lines with its digest."""
    plan = _plan(cfg, args)
    if plan.summary is not None:
        save_proposal_cache(
            cfg, plan.digest, plan.inputs.key, plan.inputs.state, ProposalCache(plan.summary.matched_pub_ids)
        )
    out = _save_preview(cfg, args, plan)
    return [
        *_summary_lines(plan, args),
        f"sheet: {out}",
        f"digest: {plan.digest} (record it with --record DIGEST)",
    ]


def _check_state(conn: db.Connection, inp: _Inputs, args: CutArgs, given: str) -> None:
    if state(conn, inp.key) != inp.state:
        msg = f"stale: the inputs of digest {given} changed (a search decision of the series changed since)"
        raise workflow.Refused(msg)
    check_target_state(conn, args.chapter, inp.chapter, given, is_file=args.is_file)
    if args.resolves is not None:
        target = decision_store.get(conn, args.resolves)
        if target is None or not target.active or target.series_key != inp.key:
            msg = f"stale: --resolves {args.resolves} is no longer an active decision of series {inp.key}"
            raise workflow.Refused(msg)


def _write_cut(
    cfg: config.Config,
    conn: db.Connection,
    args: CutArgs,
    plan: _Plan,
    matched_pub_ids: Sequence[int],
) -> tuple[int, list[str]]:
    inp = plan.inputs
    key = badges.search_key(plan.badge)
    geom = json.dumps(
        {"kind": "cut", "pad_top": plan.pad_top, "pad_bottom": plan.pad_bottom},
        separators=(",", ":"),
    )
    ch_field, file_field = target_info_fields(args.chapter, is_file=args.is_file)
    info: question_store.DecidedInfo = {
        "series": inp.key,
        "kind": "cut",
        "command": command_text(args),
        "chapter": ch_field,
        "page": plan.page,
        "box": list(plan.own.tight),
        "rows": [plan.y0, plan.y1],
    }
    if file_field is not None:
        info["file"] = file_field
    prefix = "f" if args.is_file else "c"
    name = question_store.decided_folder_name(inp.key, "cut", key, f"{prefix}{args.chapter}-{uuid.uuid4().hex[:8]}")
    with workflow.share_errors():
        written = question_store.write_decided_images(cfg, name, plan.unit_im, plan.context_im, info)
    try:
        with db.transaction(conn):
            _check_state(conn, inp, args, plan.digest)
            determiner = resolve_determiner(conn, args.resolves)
            at = db.now(conn)
            act = decision_store.new_act(conn, command_text(args), at)
            res = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=inp.key,
                    nature="junk",
                    determiner=determiner,
                    decided_at=at,
                    keys=(decision_store.KeySpec("template", key),),
                    command=command_text(args),
                    found_by="search",
                    resolves=args.resolves,
                    images=name,
                    geometry=geom,
                ),
                act_id=act,
            )
            decision_id = require_written(args.chapter, res, is_file=args.is_file)
            reached = reach.record_for_files(conn, matched_pub_ids, decision_id)
            conn.execute("DELETE FROM scan WHERE series_id = %s", (inp.series["id"],))
    except BaseException:
        shutil.rmtree(written, ignore_errors=True)
        raise
    return act, [
        *_summary_lines(plan, args),
        f"{target_label(args.chapter, is_file=args.is_file)} page {plan.page}: cut decision {decision_id} recorded",
        f"junk act {act}: undo it with junk undo {act}",
        (
            f"the series' chapters at junk are scanned again; published files: "
            f"{reached} added to reach (junk reach --series {inp.series['id']})"
        ),
    ]


def _series_check(cfg: config.Config, args: CutArgs, plan: _Plan, bands: list[_Band]) -> CheckSummary:
    """Check a planned cut against the series' open chapters and confirmed files as they are now.

    `bands` are the target's own cut rows, which the other files' are compared with.
    """
    with db.read_only_snapshot(cfg) as ro:
        open_rows, pub_rows = load_series_chapters(ro, plan.inputs.series["id"])
    own = scan_label(args.chapter, is_file=args.is_file)
    cutter = _Cutter(plan.badge, (plan.pad_top, plan.pad_bottom), own, bands)
    return _run_two_stage_check(cfg, open_rows, pub_rows, plan.inputs.layout, cutter)


def record(
    cfg: config.Config,
    conn: db.Connection,
    args: CutArgs,
    given: str,
) -> tuple[int, list[str]]:
    """Record a remembered cut proposal in 1 act when its digest is still `given`; return `(act_id, lines)`."""
    if resolver_store.active_resolve() is not None:
        msg = "manual --record override is refused inside junk resolve: use --apply-if-clean"
        raise workflow.Refused(msg)
    plan = _plan(cfg, args, run_check=False)
    if plan.digest != given:
        msg = f"stale: the inputs digest is {plan.digest} now, not {given}"
        raise workflow.Refused(msg)
    cached = load_proposal_cache(cfg, plan.digest, plan.inputs.key, plan.inputs.state)
    matched = cached.matched_pub_ids if cached is not None else _series_check(cfg, args, plan, []).matched_pub_ids
    return _write_cut(cfg, conn, args, plan, matched)


def _own_places[R](cfg: config.Config, args: CutArgs, plan: _Plan, use: Callable[[np.ndarray, Place], R]) -> list[R]:
    """Return `use` of each place a planned cut's template cuts in its own target, over all its pages.

    Refused when the rows the cut names are not among them.
    """
    label = target_label(args.chapter, is_file=args.is_file)
    pads = (plan.pad_top, plan.pad_bottom)

    def on_page(at: tuple[int, bytes]) -> list[R]:
        rgb = decode_page(label, at[1])
        places = _page_places(rgb, at[0], plan.pages.width, plan.badge, pads)[0]
        if at[0] == plan.page and not any(p.y0 < plan.y1 and plan.y0 < p.y1 for p in places):
            msg = f"{label}: the template does not cut its own rows {plan.y0}:{plan.y1}: change the rows"
            raise workflow.Refused(msg)
        return [use(rgb, p) for p in places]

    found = in_threads(cfg, on_page, list(zip(plan.pages.indexes, plan.pages.raws, strict=True)))
    return [r for on in found for r in on]


def _own_tiles(cfg: config.Config, args: CutArgs, plan: _Plan) -> list[tuple[str, Image.Image]]:
    """Return the tiles of every place the template cuts in its own target."""
    label = target_label(args.chapter, is_file=args.is_file)
    found = _own_places(cfg, args, plan, lambda rgb, p: _place_tiles(label, rgb, p))
    return [t for tiles in found for t in tiles]


def _look_tiles(look: Look) -> list[tuple[str, Image.Image]]:
    """Return the tiles of the place where another file's cut differs most, read from the file again."""
    pages = read_cbz(look.cbz)
    if pages is None:
        msg = f"{look.label}: its archive cannot be read ({look.cbz.name})"
        raise workflow.Refused(msg)
    rgb = decode_page(look.label, pages.raws[pages.indexes.index(look.place.page)])
    return _place_tiles(f"{look.label} ({look.unlike:.0%} different),", rgb, look.place)


def _save_previews(
    args: CutArgs, plan: _Plan, folder: Path, kind: str, tiles: Sequence[tuple[str, Image.Image]]
) -> list[str]:
    """Write a cut's preview sheets into the session's folder; return their `matches:` lines."""
    stem = f"cut-{target_tag(args.chapter, is_file=args.is_file)}-p{plan.page}-{plan.y0}-{plan.y1}-{kind}"
    lines: list[str] = []
    for i, sheet in enumerate(stacked_sheets(tiles), 1):
        path = folder / f"{stem}-{i}.png"
        sheet.save(path)
        lines.append(f"matches: {path}")
    return lines


def _confirm_cached_cut(
    cfg: config.Config,
    conn: db.Connection,
    args: CutArgs,
    plan: _Plan,
    cached: ProposalCache,
) -> tuple[int | None, list[str]]:
    """Confirm a previewed cut on Call 3 using cached series results, scanning only delta/skipped rows."""
    if cached.checked_open_ids is None or cached.checked_pub_ids is None:
        return _confirm_full_cut(cfg, conn, args, plan)
    with db.read_only_snapshot(cfg) as ro:
        open_rows, pub_rows = load_series_chapters(ro, plan.inputs.series["id"])
    checked_open = set(cached.checked_open_ids)
    checked_pub = set(cached.checked_pub_ids)
    delta_open = [r for r in open_rows if int(r["id"]) not in checked_open]
    delta_pub = [r for r in pub_rows if int(r["id"]) not in checked_pub]
    delta_checked = 0
    delta_matched: set[int] = set()
    if delta_open or delta_pub:
        cutter = _Cutter(
            plan.badge, (plan.pad_top, plan.pad_bottom), scan_label(args.chapter, is_file=args.is_file), []
        )
        delta_summary = _run_two_stage_check(cfg, delta_open, delta_pub, plan.inputs.layout, cutter)
        if delta_summary.stage2_failures:
            return None, [
                *_summary_lines(plan._replace(summary=delta_summary), args),
                "nothing recorded: the series check refused this cut: change the rows or record no_safe_geometry",
                f"digest: {plan.digest}",
            ]
        delta_checked = delta_summary.open_checked + delta_summary.pub_checked
        delta_matched = set(delta_summary.matched_pub_ids)
        plan = plan._replace(summary=delta_summary)
    current_pub_ids = {int(r["id"]) for r in pub_rows}
    matched = sorted({i for i in cached.matched_pub_ids if i in current_pub_ids} | delta_matched)
    act, lines = _write_cut(cfg, conn, args, plan, matched)
    lines.insert(1, f"series check reused from previous call; {delta_checked} new file(s) checked")
    return act, lines


def _confirm_full_cut(
    cfg: config.Config,
    conn: db.Connection,
    args: CutArgs,
    plan: _Plan,
) -> tuple[int | None, list[str]]:
    summary = _series_check(cfg, args, plan, [])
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
    plan = _plan(cfg, args, run_check=False)
    marker = marker_path(folder, plan.digest, "preview")
    if not marker.is_file():
        sheets = _save_previews(args, plan, folder, "matches", _own_tiles(cfg, args, plan))
        if plan.credits:
            tail = "nothing recorded: the rows hold official staff credits: change them or record no_safe_geometry"
        else:
            marker.write_text("ok\n", encoding="utf-8")
            tail = (
                "preview written (nothing recorded): Read every matches sheet above; if only junk is grey, re-run the"
                " exact same command to check the series and record, else change the rows or record no_safe_geometry"
            )
        return None, [*_summary_lines(plan, args), *sheets, tail, f"digest: {plan.digest}"]
    shown = marker_path(folder, plan.digest, "others")
    cache_file = proposal_cache_path(cfg, plan.digest)
    if shown.is_file():
        cached = load_proposal_cache(cfg, plan.digest, plan.inputs.key, plan.inputs.state)
        act, lines = (
            _confirm_cached_cut(cfg, conn, args, plan, cached)
            if cached is not None
            else _confirm_full_cut(cfg, conn, args, plan)
        )
        if act is not None:
            marker.unlink(missing_ok=True)
            shown.unlink(missing_ok=True)
            cache_file.unlink(missing_ok=True)
        return act, lines
    summary = _series_check(cfg, args, plan, _own_places(cfg, args, plan, band))
    plan = plan._replace(summary=summary)
    if not plan.clean:
        return None, [
            *_summary_lines(plan, args),
            "nothing recorded: the series check refused this cut: change the rows or record no_safe_geometry",
            f"digest: {plan.digest}",
        ]
    differing = sorted((k for k in summary.looks if k.unlike > UNLIKE_MAX), key=lambda k: -k.unlike)[:LOOKS_MAX]
    if differing:
        save_proposal_cache(
            cfg,
            plan.digest,
            plan.inputs.key,
            plan.inputs.state,
            ProposalCache(
                summary.matched_pub_ids,
                list(summary.checked_open_ids),
                list(summary.checked_pub_ids),
            ),
        )
        sheets = _save_previews(
            args, plan, folder, "others", [t for tiles in in_threads(cfg, _look_tiles, differing) for t in tiles]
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
    marker.unlink(missing_ok=True)
    shown.unlink(missing_ok=True)
    cache_file.unlink(missing_ok=True)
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
        save_proposal_cache(cfg, plan.digest, plan.inputs.key, plan.inputs.state, ProposalCache(matched))
        out = _save_preview(cfg, args, plan)
        return None, [
            *_summary_lines(plan, args),
            f"sheet: {out}",
            "--apply-if-clean did not record: resolve warnings/failures or record manually with --record DIGEST",
            f"digest: {plan.digest}",
        ]
    return _write_cut(cfg, conn, args, plan, matched)
