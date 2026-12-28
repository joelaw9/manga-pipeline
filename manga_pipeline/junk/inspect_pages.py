"""`junk inspect [--file] ID [PAGE] [--rulers [--rows START:END]]` (SPEC "Junk decisions", decision commands).

Reads only the needed pages' bytes directly from the chapter's or published file's CBZ (0 disk unpack):
- Without PAGE: draws a contact sheet of the sorted union of the edge non-cover pages (first 2 and last 3)
  and (for chapters) any non-cover page named by an open `question` waiting on `chapter` (via `scan.questions` and
  `info.json`).
- With PAGE (0-indexed in archive order): draws page PAGE among its neighbours (PAGE-1, PAGE, PAGE+1) boxed red.
- With `--rulers` (requiring PAGE): decodes only PAGE and draws 1 sheet (or native rows `[START, END)` with `--rows`)
  with native X and Y pixel rulers via `cut.ruled_crop`.

Database reads finish in 1 read-only snapshot before any share or archive I/O. Inside `junk resolve`, sheets go to
`MANGA_JUNK_RESOLVE_DIR` (cleaned up when the resolver session exits). Inside `junk review`, sheets go to
`<paths.candidates>/review-<id>-inspect/` (removed by `groups.remove_all`); otherwise to
`<paths.scratch>/junk-inspect/<pid>/` (folders older than 1 day removed by a later call).
"""

import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw

from manga_pipeline import archive, config, db, errors, images, retention, strip, workflow
from manga_pipeline.junk import (
    cut,
    decision_store,
    groups,
    question_store,
    resolver_store,
    review,
    scan_store,
    sheet_draw,
)

BOX_W = 4
PAGE_CONTEXT_H, PAGE_GAP = 800, 8


def _px(size: float) -> int:
    return max(1, int(size + 1e-6))


def _page_context(
    sources: Sequence[Path | bytes],
    index: int,
    box: Sequence[int] | None = None,
    *,
    page: Image.Image | None = None,
) -> Image.Image:
    """Return page `index` among its neighbours (`index - 1`, `index`, `index + 1`), boxed red."""
    decoded = images.open_flat(sources[index])[0].convert("RGB") if page is None else page
    near = [
        (j, decoded if j == index else images.open_flat(sources[j])[0].convert("RGB"))
        for j in (index - 1, index, index + 1)
        if 0 <= j < len(sources)
    ]
    gaps = PAGE_GAP * (len(near) - 1)
    h = _px(min(PAGE_CONTEXT_H, (question_store.UNIT_WIDTH - gaps) / sum(im.width / im.height for _, im in near)))
    near = [(j, im.resize((_px(im.width * h / im.height), h))) for j, im in near]
    context = Image.new("RGB", (sum(im.width for _, im in near) + gaps, h), "white")
    draw = ImageDraw.Draw(context)
    x = 0
    for j, im in near:
        context.paste(im, (x, 0))
        if j == index:
            scale = h / decoded.height
            x0, y0, x1, y1 = [round(v * scale) for v in box] if box is not None else [0, 0, im.width, h]
            draw.rectangle((x + x0, y0, x + max(x0, x1 - 1), max(y0, y1 - 1)), outline=sheet_draw.RED, width=BOX_W)
        x += im.width + PAGE_GAP
    return context


SCRATCH = "junk-inspect"


def _open_questions_by_page(
    cfg: config.Config,
    conn: db.Connection,
    series: db.Row,
    chapter: db.Row,
) -> dict[int, list[int]]:
    """Return `{page_index: sorted open question ids}` for `chapter` from `scan.questions` and `info.json`."""
    if series["rules_key"] is None:
        return {}
    scan_row = scan_store.load_scan(conn, int(chapter["id"]))
    if scan_row is None or not scan_row.questions:
        return {}
    key = decision_store.series_key(series)
    open_ids = {r.id for r in question_store.open_rows(conn) if r.series_key == key}
    q_rows = [r for r in question_store.open_by_ids(conn, scan_row.questions) if r.id in open_ids]
    by_page: dict[int, set[int]] = {}
    for q in q_rows:
        dest = question_store.folder(cfg, q.folder)
        try:
            info = question_store.read_info(dest)
        except (OSError, ValueError):
            continue
        if "position" in info and info["position"]["chapter"] == int(chapter["id"]):
            by_page.setdefault(int(info["position"]["page"]), set()).add(q.id)
    return {p: sorted(ids) for p, ids in by_page.items()}


def _usable_local(cfg: config.Config, stored: str | None) -> Path | None:
    if not stored or workflow.unusable_here(stored):
        return None
    local = config.to_local(cfg, stored)
    return local if errors.exists(local) else None


def _find_cbz(cfg: config.Config, row: db.Row, pub_fallback: db.Row | None = None) -> Path | None:
    """Return the chapter's download, retention original, or confirmed published-file fallback, else None."""
    stored = row["download_path"]
    if stored and not workflow.unusable_here(stored):
        local = config.to_local(cfg, stored)
        if errors.exists(local):
            return local
        if row["content_digest"] and (kept := retention.find(cfg, local, row["content_digest"])) is not None:
            return kept
    if pub_fallback is not None:
        return _usable_local(cfg, pub_fallback["original"]) or _usable_local(cfg, pub_fallback["library_path"])
    return None


def _dest_dir(cfg: config.Config, review_id: str | None) -> Path:
    """Return the sheet output folder, creating it: resolver dir, review dir, or scratch folder."""
    if (active := resolver_store.active_resolve()) is not None:
        dest = active[1]
        dest.mkdir(parents=True, exist_ok=True)
        return dest
    if review_id:
        dest = groups.folder(cfg, f"{review_id}-inspect")
        dest.mkdir(parents=True, exist_ok=True)
        return dest
    return groups.scratch_folder(cfg, SCRATCH)


def _contact_sheets(
    dest: Path,
    stem: str,
    selected: Sequence[int],
    decoded: Mapping[int, Image.Image],
    by_page: Mapping[int, Sequence[int]],
) -> list[Path]:
    """Tile `selected` pages into contact sheet PNGs within groups.SHEET_LONG_EDGE x groups.SHEET_PIXELS."""
    items = [
        (
            decoded[idx],
            f"p{idx} " + ",".join(f"#{c}" for c in by_page[idx]) if idx in by_page else f"p{idx}",
        )
        for idx in selected
    ]
    return groups.tile_sheets(items, dest, stem)


def _page_line(index: int, size: tuple[int, int], by_page: Mapping[int, Sequence[int]]) -> str:
    tags = " " + " ".join(f"#{c}" for c in by_page[index]) if index in by_page else ""
    return f"  page {index}: {size[0]}x{size[1]}{tags}"


def _open_zip(cbz: Path, label: str) -> zipfile.ZipFile:
    """Open `cbz` as a ZipFile, translating non-share archive errors into workflow.Refused."""
    try:
        return zipfile.ZipFile(cbz)
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"{label}: cannot read archive or page image ({e})"
        raise workflow.Refused(msg) from None


def _read_contact_pages(
    cbz: Path, label: str, by_page: Mapping[int, Sequence[int]]
) -> tuple[int, list[int], dict[int, Image.Image]]:
    """Open `cbz`, pick edge + open-question non-cover pages, and decode only those pages in memory."""
    with _open_zip(cbz, label) as z:
        names = archive.archive_pages(z.namelist())
        content = strip.content_indexes(names)
        edge = {content[k] for k in strip.edge_indexes(len(content))}
        content_set = set(content)
        selected = sorted(edge | {p for p in by_page if p in content_set})
        if not selected:
            msg = f"{label} has no non-cover pages to inspect"
            raise workflow.Refused(msg)
        try:
            decoded = {i: images.open_flat(z.read(names[i]))[0].convert("RGB") for i in selected}
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            msg = f"{label}: cannot read archive or page image ({e})"
            raise workflow.Refused(msg) from None
    return len(names), selected, decoded


def _read_single_page(cbz: Path, label: str, page: int) -> tuple[int, tuple[int, int], Image.Image]:
    """Open `cbz`, validate `page`, and render `page` among its neighbours reading only those 1-3 members."""
    with _open_zip(cbz, label) as z:
        names = archive.archive_pages(z.namelist())
        if not names:
            msg = f"{label} has no pages"
            raise workflow.Refused(msg)
        if page < 0 or page >= len(names):
            msg = f"{label}: page {page} out of range (0..{len(names) - 1})"
            raise workflow.Refused(msg)
        lo, hi = max(0, page - 1), min(len(names), page + 2)
        try:
            raw = [z.read(names[j]) for j in range(lo, hi)]
            target = images.open_flat(raw[page - lo])[0].convert("RGB")
            context = _page_context(raw, page - lo, page=target)
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            msg = f"{label}: cannot read archive or page image ({e})"
            raise workflow.Refused(msg) from None
    return len(names), target.size, context


class InspectOptions(NamedTuple):
    """Optional single-page native-ruler rendering options for `junk inspect`."""

    rulers: bool = False
    rows: tuple[int, int] | None = None


def _validate_options(page: int | None, opts: InspectOptions) -> None:
    if opts.rows is not None and not opts.rulers:
        msg = "--rows requires --rulers"
        raise workflow.Refused(msg)
    if opts.rulers and page is None:
        msg = "--rulers requires PAGE"
        raise workflow.Refused(msg)


def _read_target_page(cbz: Path, label: str, page: int) -> tuple[int, Image.Image]:
    """Open `cbz`, validate `page`, and decode only `names[page]`."""
    with _open_zip(cbz, label) as z:
        names = archive.archive_pages(z.namelist())
        if not names:
            msg = f"{label} has no pages"
            raise workflow.Refused(msg)
        if page < 0 or page >= len(names):
            msg = f"{label}: page {page} out of range (0..{len(names) - 1})"
            raise workflow.Refused(msg)
        try:
            target = images.open_flat(z.read(names[page]))[0].convert("RGB")
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            msg = f"{label}: cannot read archive or page image ({e})"
            raise workflow.Refused(msg) from None
    return len(names), target


def _render_ruler_sheet(
    target: Image.Image,
    label: str,
    page: int,
    rows: tuple[int, int] | None,
) -> tuple[Image.Image, tuple[int, int]]:
    if rows is None:
        y0, y1 = 0, target.height
    else:
        y0, y1 = rows
        if y0 < 0 or y1 > target.height or y0 >= y1:
            msg = f"{label} page {page}: --rows {y0}:{y1} out of range (0..{target.height})"
            raise workflow.Refused(msg)
    sheet, _ = cut.ruled_crop(target, (0, y0, target.width, y1))
    return sheet, (y0, y1)


class _RenderTarget(NamedTuple):
    cbz: Path
    label: str
    stem: str
    target_ref: str
    by_page: Mapping[int, Sequence[int]]


def _render_target(
    cfg: config.Config,
    target: _RenderTarget,
    page: int | None,
    review_id: str | None,
    opts: InspectOptions,
) -> list[str]:
    cbz, label, stem, by_page = target.cbz, target.label, target.stem, target.by_page
    if page is None:
        total, selected, decoded = _read_contact_pages(cbz, label, by_page)
        dest = _dest_dir(cfg, review_id)
        sheet_paths = _contact_sheets(dest, stem, selected, decoded, by_page)
        return [
            f"{label}: {total} pages ({len(selected)} drawn)",
            *(_page_line(i, decoded[i].size, by_page) for i in selected),
            *(f"sheet: {p}" for p in sheet_paths),
        ]
    if opts.rulers:
        total, image = _read_target_page(cbz, label, page)
        sheet, (y0, y1) = _render_ruler_sheet(image, label, page, opts.rows)
        dest = _dest_dir(cfg, review_id)
        name = f"{stem}-p{page}-rulers.png" if opts.rows is None else f"{stem}-p{page}-r{y0}-{y1}.png"
        path = dest / name
        images.save_png(sheet, path)
        return [
            (
                f"{label}: {total} pages"
                f" (page {page} with native rulers, rows {y0}:{y1}; pass with {target.target_ref}:{page})"
            ),
            _page_line(page, image.size, by_page),
            f"sheet: {path}",
        ]
    total, size, context = _read_single_page(cbz, label, page)
    dest = _dest_dir(cfg, review_id)
    path = dest / f"{stem}-p{page}.png"
    images.save_png(context, path)
    return [
        f"{label}: {total} pages (page {page} with neighbours)",
        _page_line(page, size, by_page),
        f"sheet: {path}",
    ]


def inspect_chapter(
    cfg: config.Config,
    chapter_id: int,
    page: int | None,
    review_id: str | None = None,
    *,
    opts: InspectOptions | None = None,
) -> list[str]:
    """Render edge + open-question pages (or 1 page with neighbours or rulers) of `chapter_id`."""
    opt = InspectOptions() if opts is None else opts
    _validate_options(page, opt)
    with db.read_only_snapshot(cfg) as conn:
        chapter = conn.execute("SELECT * FROM chapter WHERE id = %s", (chapter_id,)).fetchone()
        if chapter is None:
            msg = f"no chapter {chapter_id}"
            raise workflow.Refused(msg)
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (chapter["series_id"],))
        review.check_series_in_scope(conn, series, f"chapter {chapter_id}", review_id)
        resolver_store.check_series_in_scope(series["rules_key"])
        by_page = _open_questions_by_page(cfg, conn, series, chapter)
        pub_fallback = cut.published_file_for_chapter(conn, chapter)
    cbz = _find_cbz(cfg, chapter, pub_fallback)
    if cbz is None:
        msg = f"chapter {chapter_id}: no usable download, retention original, or published file found"
        raise workflow.Refused(msg)
    return _render_target(
        cfg,
        _RenderTarget(cbz, f"chapter {chapter_id}", f"inspect-{chapter_id}", str(chapter_id), by_page),
        page,
        review_id,
        opt,
    )


def inspect_file(
    cfg: config.Config,
    file_id: int,
    page: int | None,
    review_id: str | None = None,
    *,
    opts: InspectOptions | None = None,
) -> list[str]:
    """Render edge pages (or 1 page with neighbours or rulers) of confirmed published `file_id`."""
    opt = InspectOptions() if opts is None else opts
    _validate_options(page, opt)
    with db.read_only_snapshot(cfg) as conn:
        pub = conn.execute(
            "SELECT * FROM published_file WHERE id = %s AND state = 'confirmed'",
            (file_id,),
        ).fetchone()
        if pub is None:
            msg = f"no confirmed published file {file_id}"
            raise workflow.Refused(msg)
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (pub["series_id"],))
        review.check_series_in_scope(conn, series, f"file {file_id}", review_id)
        resolver_store.check_series_in_scope(series["rules_key"])
    cbz = _usable_local(cfg, pub["original"]) or _usable_local(cfg, pub["library_path"])
    if cbz is None:
        msg = f"file {file_id}: no usable original or library file found"
        raise workflow.Refused(msg)
    return _render_target(
        cfg,
        _RenderTarget(cbz, f"file {file_id}", f"inspect-f{file_id}", f"--file {file_id}", {}),
        page,
        review_id,
        opt,
    )
