"""`junk inspect CHAPTER [PAGE]` (SPEC "Junk decisions", decision commands): read-only page inspection.

Reads only the needed pages' bytes directly from the chapter's CBZ (0 disk unpack):
- Without PAGE: draws a contact sheet of the sorted union of the chapter's edge non-cover pages (first 2 and last 3)
  and any scanned non-cover page matching an open page, frame, band or logo candidate of the chapter.
- With PAGE (0-indexed in archive order): draws page PAGE among its neighbours (PAGE-1, PAGE, PAGE+1) boxed red.

Database reads finish in 1 read-only snapshot before any share or archive I/O. Inside a review, sheets go to
`<paths.candidates>/review-<id>-inspect/` (removed by `groups.remove_all`); outside a review, to
`<paths.scratch>/junk-inspect/<pid>/` (folders older than 1 day removed by a later call).
"""

import contextlib
import os
import shutil
import time
import zipfile
from collections.abc import Generator, Iterator, Mapping, Sequence
from pathlib import Path

from PIL import Image, ImageCms, ImageDraw, ImageFont

from manga_pipeline import archive, config, db, errors, images, retention, strip, workflow
from manga_pipeline.junk import candidates, chapter_scan, groups, review, store
from manga_pipeline.stages import junk as junk_stage

SCRATCH = "junk-inspect"
SCRATCH_AGE = 86400  # s: an earlier manual call's scratch folder older than this is removed at the next call
PAGE_KINDS = ("page", "frame", "band", "logo")
DECODE_ERRORS = (*archive.UNREADABLE, SyntaxError, ImageCms.PyCMSError, OSError)


@contextlib.contextmanager
def _snapshot(cfg: config.Config) -> Generator[db.Connection]:
    """Yield a connection inside 1 read-only, repeatable-read transaction."""
    conn = db.read_only(cfg)
    try:
        with conn.transaction():
            yield conn
    finally:
        conn.close()


def _scan_units(sc: chapter_scan.Scan) -> Iterator[tuple[int, str, str]]:
    """Yield `(page_index, kind, key_text)` for each page/frame/band/logo unit in `sc`."""
    if sc["layout"] == "pages" and sc["split"] is False:
        for edge in sc["edges"]:
            if edge["sig"]:
                yield edge["page"], "page", edge["sig"]
            if edge["frame"]:
                yield edge["page"], "frame", edge["frame"]
        for page_text, bands in sc["bands"].items():
            page_idx = int(page_text)
            for band in bands:
                yield page_idx, "band", band["sig"]
    for mark in sc.get("marks", []):
        yield mark["page"], "logo", mark["template"]


def _open_candidates_by_page(conn: db.Connection, series: db.Row, chapter: db.Row) -> dict[int, list[int]]:
    """Return {page_index: sorted open candidate ids} for page/frame/band/logo units of chapter's current scan."""
    if series["rules_key"] is None:
        return {}
    key = store.series_key(series)
    open_rows = [r for r in candidates.open_rows(conn) if r["series_key"] == key and r["kind"] in PAGE_KINDS]
    if not open_rows:
        return {}
    scan_row = junk_stage.current_scan(conn, chapter)
    if scan_row is None:
        return {}
    sc = junk_stage.read_scan(scan_row["scan"])
    parsed = [(int(r["id"]), str(r["kind"]), store.parse_key(r["kind"], r["key"])) for r in open_rows]
    by_page: dict[int, set[int]] = {}
    for page_idx, kind, key_text in _scan_units(sc):
        unit = store.parse_key(kind, key_text)
        for cid, ckind, stored in parsed:
            if ckind == kind and store.matches(stored, unit):  # stored first: logo matching is asymmetric
                by_page.setdefault(page_idx, set()).add(cid)
    return {p: sorted(ids) for p, ids in by_page.items()}


def _find_cbz(cfg: config.Config, row: db.Row) -> Path | None:
    """Return the chapter's usable download path, or its retention original when content_digest is set, else None."""
    stored = row["download_path"]
    if not stored or workflow.unusable_here(stored):
        return None
    local = config.to_local(cfg, stored)
    if errors.exists(local):
        return local
    if not row["content_digest"]:
        return None
    return retention.find(cfg, local, row["content_digest"])


def _dest_dir(cfg: config.Config, review_id: str | None) -> Path:
    """Return the sheet output folder, creating it; outside a review, sweep folders older than SCRATCH_AGE."""
    if review_id:
        dest = groups.folder(cfg, f"{review_id}-inspect")
        dest.mkdir(parents=True, exist_ok=True)
        return dest
    root = config.abs_path(cfg["paths"]["scratch"]) / SCRATCH
    if root.exists():
        cutoff = time.time() - SCRATCH_AGE
        for child in root.iterdir():
            with contextlib.suppress(OSError):
                if child.is_dir() and child.stat().st_mtime < cutoff:
                    shutil.rmtree(child, ignore_errors=True)
    dest = root / str(os.getpid())
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def _contact_sheets(
    dest: Path,
    chapter_id: int,
    selected: Sequence[int],
    decoded: Mapping[int, Image.Image],
    by_page: Mapping[int, Sequence[int]],
) -> list[Path]:
    """Tile `selected` pages into contact sheet PNGs within groups.SHEET_LONG_EDGE x groups.SHEET_PIXELS."""
    cols = min(groups.PER_ROW, len(selected))
    cell_w = groups.SHEET_LONG_EDGE // groups.PER_ROW
    sheet_w = cols * cell_w
    max_h = min(groups.SHEET_LONG_EDGE, groups.SHEET_PIXELS // sheet_w)
    cell_h = max_h - groups.LABEL_PX
    cells: list[Image.Image] = []
    for i in selected:
        im = decoded[i]
        scale = min(cell_w / im.width, cell_h / im.height, 1.0)
        cells.append(im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale)))))
    rows = [list(range(k, min(k + cols, len(selected)))) for k in range(0, len(selected), cols)]
    pages: list[list[list[int]]] = [[]]
    used = 0
    for row in rows:
        h = max(cells[k].height for k in row) + groups.LABEL_PX
        if pages[-1] and used + h > max_h:
            pages.append([])
            used = 0
        pages[-1].append(row)
        used += h
    font = ImageFont.load_default(size=groups.LABEL_PX - 8)
    out: list[Path] = []
    for m, page_rows in enumerate(pages, 1):
        heights = [max(cells[k].height for k in row) + groups.LABEL_PX for row in page_rows]
        sheet = Image.new("RGB", (sheet_w, sum(heights)), "white")
        draw = ImageDraw.Draw(sheet)
        top = 0
        for row, h in zip(page_rows, heights, strict=True):
            for col, k in enumerate(row):
                sheet.paste(cells[k], (col * cell_w, top))
                idx = selected[k]
                cids = by_page.get(idx)
                label = f"p{idx} " + ",".join(f"#{c}" for c in cids) if cids else f"p{idx}"
                draw.text((col * cell_w + 4, top + h - groups.LABEL_PX + 4), label, fill="red", font=font)
            top += h
        path = dest / f"inspect-{chapter_id}-{m}.png"
        images.save_png(sheet, path)
        out.append(path)
    return out


def _page_line(index: int, size: tuple[int, int], by_page: Mapping[int, Sequence[int]]) -> str:
    tags = " " + " ".join(f"#{c}" for c in by_page[index]) if index in by_page else ""
    return f"  page {index}: {size[0]}x{size[1]}{tags}"


def _open_zip(cbz: Path, chapter_id: int) -> zipfile.ZipFile:
    """Open `cbz` as a ZipFile, translating non-share archive errors into workflow.Refused."""
    try:
        return zipfile.ZipFile(cbz)
    except DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"chapter {chapter_id}: cannot read archive or page image ({e})"
        raise workflow.Refused(msg) from None


def _read_contact_pages(
    cbz: Path, chapter_id: int, by_page: Mapping[int, Sequence[int]]
) -> tuple[int, list[int], dict[int, Image.Image]]:
    """Open `cbz`, pick edge + open-candidate non-cover pages, and decode only those pages in memory."""
    with _open_zip(cbz, chapter_id) as z:
        names = archive.archive_pages(z.namelist())
        content = strip.content_indexes(names)
        edge = {content[k] for k in strip.edge_indexes(len(content))}
        content_set = set(content)
        selected = sorted(edge | {p for p in by_page if p in content_set})
        if not selected:
            msg = f"chapter {chapter_id} has no non-cover pages to inspect"
            raise workflow.Refused(msg)
        try:
            decoded = {i: images.open_flat(z.read(names[i]))[0].convert("RGB") for i in selected}
        except DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            msg = f"chapter {chapter_id}: cannot read archive or page image ({e})"
            raise workflow.Refused(msg) from None
    return len(names), selected, decoded


def _read_single_page(cbz: Path, chapter_id: int, page: int) -> tuple[int, tuple[int, int], Image.Image]:
    """Open `cbz`, validate `page`, and render `page` among its neighbours reading only those 1-3 members."""
    with _open_zip(cbz, chapter_id) as z:
        names = archive.archive_pages(z.namelist())
        if not names:
            msg = f"chapter {chapter_id} has no pages"
            raise workflow.Refused(msg)
        if page < 0 or page >= len(names):
            msg = f"chapter {chapter_id}: page {page} out of range (0..{len(names) - 1})"
            raise workflow.Refused(msg)
        lo, hi = max(0, page - 1), min(len(names), page + 2)
        try:
            raw = [z.read(names[j]) for j in range(lo, hi)]
            target = images.open_flat(raw[page - lo])[0].convert("RGB")
            context = junk_stage.page_context(raw, page - lo, page=target)
        except DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            msg = f"chapter {chapter_id}: cannot read archive or page image ({e})"
            raise workflow.Refused(msg) from None
    return len(names), target.size, context


def inspect_chapter(cfg: config.Config, chapter_id: int, page: int | None, review_id: str | None = None) -> list[str]:
    """Render edge + open-candidate pages (or 1 page with neighbours) of `chapter_id`; return summary lines."""
    with _snapshot(cfg) as conn:
        chapter = conn.execute("SELECT * FROM chapter WHERE id = %s", (chapter_id,)).fetchone()
        if chapter is None:
            msg = f"no chapter {chapter_id}"
            raise workflow.Refused(msg)
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (chapter["series_id"],))
        review.check_series_in_scope(conn, series, f"chapter {chapter_id}", review_id)
        by_page = _open_candidates_by_page(conn, series, chapter)
    cbz = _find_cbz(cfg, chapter)
    if cbz is None:
        msg = f"chapter {chapter_id}: no usable download or retention original found"
        raise workflow.Refused(msg)
    if page is None:
        total, selected, decoded = _read_contact_pages(cbz, chapter_id, by_page)
        dest = _dest_dir(cfg, review_id)
        sheet_paths = _contact_sheets(dest, chapter_id, selected, decoded, by_page)
        return [
            f"chapter {chapter_id}: {total} pages ({len(selected)} drawn)",
            *(_page_line(i, decoded[i].size, by_page) for i in selected),
            *(f"sheet: {p}" for p in sheet_paths),
        ]
    total, size, context = _read_single_page(cbz, chapter_id, page)
    dest = _dest_dir(cfg, review_id)
    path = dest / f"inspect-{chapter_id}-p{page}.png"
    images.save_png(context, path)
    return [
        f"chapter {chapter_id}: {total} pages (page {page} with neighbours)",
        _page_line(page, size, by_page),
        f"sheet: {path}",
    ]
