"""Rework chapters for published files without retained originals (SPEC "Retroactive updates", "Junk decisions").

A rework chapter is a `chapter` row with `kind = 'rewrite'`, `join_parts IS NULL`, and `content_digest IS NOT NULL`
(0 schema changes; discriminator owned by `workflow.REWORK` / `workflow.is_rework`). It runs through:
- `junk` (`stages/junk.py`, reading `published_file.library_path` in-memory with `rework=True` so merge/divide skip;
  an empty edit finishes at `junk` via `workflow.Done(..., finish=True)` updating `published_file.junk_dossier`),
- `convert` (`convert_run`: applies `remove_page`, `remove_rows`, `blank`, and `infill` from the latest dossier, copying
  untouched pages byte-for-byte via `rewrite.copy_replacing` and re-encoding only modified pages in their own format via
  `rebuild_encode.encode_rebuilt` over `PAGE_FORMATS`),
- `comicinfo` (`comicinfo_run`: reads `ComicInfo.xml` from live `published_file.library_path` so concurrent
  `series rename` survives, rebuilds `<Pages>` and `<PageCount>`, updates `chapter.library_path`),
- `publish` (`publish_run`: queues a restorable replace on `published_file` with `pending_copy["rework"] = True`).

`offer_file` handles `junk offer --file` (so `junk/offer.py` never imports `rework`).
"""

import json
import logging
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, TypedDict

import numpy as np
from PIL import Image

from manga_pipeline import (
    archive,
    comicinfo,
    config,
    db,
    edit,
    errors,
    images,
    inpaint,
    rebuild_encode,
    rewrite,
    strip,
    workflow,
)
from manga_pipeline.convert import calibrate, plan
from manga_pipeline.db import sql
from manga_pipeline.junk import dossier_store, offer
from manga_pipeline.stages import convert

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

log = logging.getLogger(__name__)


class ReworkResult(TypedDict):
    """A rework chapter's `convert_result` JSON payload."""

    rework: Literal[True]
    pages_in: int
    pages_out: int
    dropped: list[int]
    dropped_names: list[str]
    format: dict[str, int]
    junk: float
    page0_changed: bool


def is_rework(row: db.Row) -> bool:
    """Return whether a chapter row is a junk rework chapter."""
    return workflow.is_rework(row)


def read_result(text: str) -> ReworkResult:
    """Return a rework chapter's `convert_result` (JSON text); ValueError unless it holds every field's type."""
    raw: Json = json.loads(text)
    match raw:
        case {
            "rework": True,
            "pages_in": int(pages_in),
            "pages_out": int(pages_out),
            "dropped": list(dropped),
            "dropped_names": list(dropped_names),
            "format": dict(formats),
            "junk": int(junk) | float(junk),
            "page0_changed": bool(page0_changed),
        } if not any(isinstance(n, bool) for n in (pages_in, pages_out, junk)):
            result: ReworkResult = {
                "rework": True,
                "pages_in": pages_in,
                "pages_out": pages_out,
                "dropped": [i for i in dropped if isinstance(i, int) and not isinstance(i, bool)],
                "dropped_names": [n for n in dropped_names if isinstance(n, str)],
                "format": {
                    name: count
                    for name, count in formats.items()
                    if isinstance(count, int) and not isinstance(count, bool)
                },
                "junk": junk,
                "page0_changed": page0_changed,
            }
            if (result["dropped"], result["dropped_names"], result["format"]) == (dropped, dropped_names, formats):
                return result
        case _:
            pass
    msg = f"convert_result is not a rework result: {text[:200]}"
    raise ValueError(msg)


def _compute_digest(cbz: Path) -> str | None:
    with workflow.share_errors():
        if not errors.exists(cbz):
            return None
        return archive.digest_or_none(cbz)


def _insert_rework_chapter(
    conn: db.Connection,
    file: db.Row,
    series: db.Row,
    digest: str,
) -> int | None:
    now = db.now(conn)
    row = conn.execute(
        """INSERT INTO chapter (series_id, kind, identity, source, stage, status, published_file_id,
            content_digest, library_path, comicinfo_series, comicinfo_volume, comicinfo_number,
            comicinfo_title, comicinfo_date, naming_kind, naming_volume_source, discovered_at, updated_at)
        VALUES (%s, 'rewrite', %s, %s, 'junk', 'ready', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (published_file_id) WHERE published_file_id IS NOT NULL AND status != 'done' DO NOTHING
        RETURNING id""",
        (
            file["series_id"],
            file["identity"],
            file["source"],
            file["id"],
            digest,
            file["library_path"],
            series["comicinfo_series"],
            file["comicinfo_volume"],
            file["comicinfo_number"],
            file["comicinfo_title"],
            file["comicinfo_date"],
            file["kind"],
            file["volume_source"],
            now,
            now,
        ),
    ).fetchone()
    return None if row is None else int(row[0])


def _transfer_offers(
    conn: db.Connection,
    file_id: int,
    chapter_id: int,
    digest: str,
    new_offers: Sequence[tuple[int, offer.OfferRegion]],
) -> None:
    conn.execute(
        """UPDATE offer SET chapter_id = %s, published_file_id = NULL
        WHERE published_file_id = %s AND content_digest = %s""",
        (chapter_id, file_id, digest),
    )
    stale = conn.execute(
        "DELETE FROM offer WHERE published_file_id = %s RETURNING page",
        (file_id,),
    ).fetchall()
    if stale:
        log.info(
            "rework: file %s chapter %s: dropped %d stale offer(s) for superseded digest (page(s) %s)",
            file_id,
            chapter_id,
            len(stale),
            ", ".join(str(r[0]) for r in stale),
        )
    if not new_offers:
        return
    existing = offer.chapter_offers(conn, chapter_id, digest)
    by_page: dict[int, list[offer.OfferRow]] = {}
    for row in existing:
        by_page.setdefault(row.page, []).append(row)
    for page, region in new_offers:
        page_rows = by_page.get(page, [])
        if any(r.region == region or (region.kind == "rows" and r.region.kind == "page") for r in page_rows):
            continue
        if region.kind == "page":
            subsumed = [r.id for r in page_rows if r.region.kind == "rows"]
            if subsumed:
                conn.execute("DELETE FROM offer WHERE id = ANY(%s)", (subsumed,))
                by_page[page] = [r for r in page_rows if r.id not in subsumed]
        offer.write_page_offer(conn, chapter_id, digest, page, region)


class QueueOptions(NamedTuple):
    """Optional hooks and constraints for `rework.queue`."""

    offers: Sequence[tuple[int, offer.OfferRegion]] = ()
    cap: int | None = None
    after_insert: Callable[[db.Connection, int], object] | None = None
    precomputed_digests: Mapping[int, str] | None = None


def _queue_one(
    cfg: config.Config,
    conn: db.Connection,
    file_id: int,
    opt: QueueOptions,
) -> int | None:
    pre = conn.execute(
        """SELECT p.id, p.state, p.library_path, s.status AS series_status
        FROM published_file p JOIN series s ON s.id = p.series_id WHERE p.id = %s""",
        (file_id,),
    ).fetchone()
    if (
        pre is None
        or pre["state"] != "confirmed"
        or pre["series_status"] != "ok"
        or workflow.unusable_here(pre["library_path"])
    ):
        return None
    if opt.precomputed_digests is not None and file_id in opt.precomputed_digests:
        digest: str | None = opt.precomputed_digests[file_id]
    else:
        digest = _compute_digest(config.to_local(cfg, pre["library_path"]))
    if digest is None:
        return None
    with db.transaction(conn):
        if opt.cap is not None and rewrite.in_flight_count(conn) >= opt.cap:
            return -1
        row = conn.execute(
            sql.SQL("""SELECT p.*, s.status AS series_status, {busy} AS busy
            FROM published_file p JOIN series s ON s.id = p.series_id
            WHERE p.id = %s""").format(busy=rewrite.BUSY.format(p=sql.Identifier("p"))),
            (file_id,),
        ).fetchone()
        if (
            row is None
            or row["state"] != "confirmed"
            or row["series_status"] != "ok"
            or row["busy"]
            or row["library_path"] != pre["library_path"]
        ):
            return None
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (row["series_id"],))
        ch_id = _insert_rework_chapter(conn, row, series, digest)
        if ch_id is None:
            return None
        _transfer_offers(conn, file_id, ch_id, digest, opt.offers)
        if opt.after_insert is not None:
            opt.after_insert(conn, file_id)
        return ch_id


def queue(
    cfg: config.Config,
    conn: db.Connection,
    file_ids: Sequence[int],
    opts: QueueOptions | None = None,
) -> list[int]:
    """Queue rework chapters for confirmed, non-busy published files; return inserted chapter ids.

    Computes the live library CBZ `content_digest` outside any transaction. Inside 1 transaction per file, enforces
    optional `cap` (`rewrite.in_flight_count`), inserts the chapter at `stage = 'junk'`, moves matching
    `published_file_id` offers to `chapter_id`, writes `offers`, and invokes `after_insert(conn, file_id)`.
    """
    opt = QueueOptions() if opts is None else opts
    queued: list[int] = []
    seen: set[int] = set()
    for file_id in file_ids:
        if file_id in seen:
            continue
        seen.add(file_id)
        ch_id = _queue_one(cfg, conn, file_id, opt)
        if ch_id == -1:
            break
        if ch_id is not None:
            queued.append(ch_id)
    if queued:
        log.info("rework: %d chapter(s) queued", len(queued))
    return queued


# --- rework convert stage


@dataclass(frozen=True)
class _PagePlan:
    dropped: set[int]
    overlays: dict[int, list[edit.BlankOp | edit.InfillOp]]
    removed_rows: dict[int, list[tuple[int, int]]]
    modified: set[int]


def _page_size(data: bytes) -> tuple[int, int]:
    size = images.dimensions(data)
    if size is not None:
        return size
    im, _ = images.open_image(data)
    return im.size


def _plan_page_edits(
    ch_edit: edit.Edit,
    page_sizes: Sequence[tuple[int, int]],
) -> tuple[_PagePlan, str | None]:
    dropped: set[int] = set()
    overlays: dict[int, list[edit.BlankOp | edit.InfillOp]] = {}
    removed_rows: dict[int, list[tuple[int, int]]] = {}
    for op in ch_edit["ops"]:
        if op["op"] in ("merge", "divide"):
            return _PagePlan(set(), {}, {}, set()), f"rework edit holds unsupported {op['op']} op"
        if op["op"] == "remove_page":
            dropped.add(op["page"])
        elif op["op"] == "remove_rows":
            removed_rows.setdefault(op["page"], []).append((op["rows"][0], op["rows"][1]))
        elif op["op"] == "blank" or op["op"] == "infill":
            overlays.setdefault(op["page"], []).append(op)
    # On strip layout, edit.normalize_ops preserves full-page remove_rows instead of promoting them.
    for idx, intervals in list(removed_rows.items()):
        if idx in dropped:
            removed_rows.pop(idx, None)
            continue
        _w, h = page_sizes[idx]
        if not edit.surviving_row_spans(h, intervals):
            dropped.add(idx)
            removed_rows.pop(idx, None)
            overlays.pop(idx, None)
    for idx in dropped:
        overlays.pop(idx, None)
    modified = (set(overlays) | set(removed_rows)) - dropped
    return _PagePlan(dropped, overlays, removed_rows, modified), None


def _apply_page_ops(
    im: Image.Image,
    *,
    has_alpha: bool,
    page_overlays: Sequence[edit.BlankOp | edit.InfillOp],
    page_rows: Sequence[tuple[int, int]],
    inpainter: images.Inpainter | None = None,
) -> Image.Image:
    alpha_band = im.getchannel("A") if has_alpha else None
    cur: Image.Image = im
    if page_overlays:
        arr = np.asarray(im.convert("RGB"))
        for op in page_overlays:
            if op["op"] == "blank":
                mask = op.get("mask")
                arr = (
                    images.blank(arr, op["box"], op["fill"])
                    if mask is None
                    else images.paint_blank(arr, op["box"], op["fill"], mask, flat=True)
                )
            else:
                if inpainter is None:
                    msg = "rework infill requires an inpainter"
                    raise ValueError(msg)
                arr = images.inpaint_blank(arr, op["box"], op["mask"], inpainter)
        cur = Image.fromarray(arr)
        if alpha_band is not None:
            cur.putalpha(alpha_band)
    elif alpha_band is not None and "A" not in cur.getbands():
        cur = cur.copy()
        cur.putalpha(alpha_band)
    if page_rows:
        spans = edit.surviving_row_spans(cur.height, page_rows)
        arr = np.asarray(cur)
        if len(spans) == 1:
            a, b = spans[0]
            sliced = arr[a:b]
        else:
            sliced = np.concatenate([arr[a:b] for a, b in spans], axis=0)
        cur = Image.fromarray(sliced, mode=cur.mode)
    return cur


def _build_rebuilt_members(
    members: Sequence[tuple[str, bytes]],
    plan_edits: _PagePlan,
    *,
    inpainter: images.Inpainter | None = None,
) -> tuple[list[rebuild_encode.RebuiltMember], dict[int, str], str | None]:
    rebuilt: list[rebuild_encode.RebuiltMember] = []
    formats: dict[int, str] = {}
    for idx in sorted(plan_edits.modified):
        name, raw = members[idx]
        fmt = rebuild_encode.detect_format(raw)
        try:
            rebuild_encode.check_format(idx, name, fmt, allowed=rebuild_encode.PAGE_FORMATS, unit_label="page")
        except errors.CommandError as e:
            return [], {}, str(e)
        try:
            decoded, has_alpha = images.open_image(raw)
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            return [], {}, f"page {idx} ({name}) cannot be decoded: {e}"
        edited = _apply_page_ops(
            decoded,
            has_alpha=has_alpha,
            page_overlays=plan_edits.overlays.get(idx, ()),
            page_rows=plan_edits.removed_rows.get(idx, ()),
            inpainter=inpainter,
        )
        rebuilt.append(rebuild_encode.RebuiltMember(idx, name, edited, fmt, raw))
        formats[idx] = fmt
    return rebuilt, formats, None


def _output_pages_and_formats(
    members: Sequence[tuple[str, bytes]],
    page_sizes: Sequence[tuple[int, int]],
    plan_edits: _PagePlan,
    rebuilt_meta: Mapping[int, tuple[int, int, int]],
    rebuilt_formats: Mapping[int, str],
) -> tuple[list[convert.StagedPage], dict[str, int]]:
    out_pages: list[convert.StagedPage] = []
    fmt_counts: Counter[str] = Counter()
    new_idx = 0
    for old_idx, (name, raw) in enumerate(members):
        if old_idx in plan_edits.dropped:
            continue
        if old_idx in rebuilt_meta:
            nbytes, w, h = rebuilt_meta[old_idx]
            fmt = rebuilt_formats[old_idx]
        else:
            w, h = page_sizes[old_idx]
            nbytes = len(raw)
            fmt = rebuild_encode.detect_format(raw)
        out_pages.append({"index": new_idx, "name": name, "width": w, "height": h, "bytes": nbytes})
        fmt_counts[fmt] += 1
        new_idx += 1
    return out_pages, dict(fmt_counts)


def _read_live_cbz(
    ctx: workflow.Context, chapter: db.Row, file: db.Row
) -> tuple[Path, list[tuple[str, bytes]], bytes, str | None]:
    source = config.to_local(ctx.cfg, file["library_path"])
    if not errors.exists(source):
        return source, [], b"", f"{source} is missing"
    try:
        actual_digest = archive.digest_or_none(source)
    except archive.UNREADABLE as e:
        return source, [], b"", f"{source} cannot be read: {e}"
    if actual_digest != chapter["content_digest"]:
        return (
            source,
            [],
            b"",
            f"{source} changed since rework scan (digest mismatch)",
        )
    old_xml = archive.read_comicinfo(source)
    if old_xml is None:
        return source, [], b"", f"{source} holds no ComicInfo.xml"
    try:
        members = archive.pages(source)
    except archive.UNREADABLE as e:
        return source, [], b"", f"{source} cannot be read: {e}"
    return source, members, old_xml, None


def _prepare_edit_plan(
    conn: db.Connection,
    series_id: int,
    ch_edit: edit.Edit,
    members: Sequence[tuple[str, bytes]],
    *,
    inpainter: images.Inpainter | None = None,
) -> tuple[list[tuple[int, int]], str, _PagePlan, list[rebuild_encode.RebuiltMember], dict[int, str], str | None]:
    page_sizes: list[tuple[int, int]] = []
    for idx, (name, raw) in enumerate(members):
        try:
            page_sizes.append(_page_size(raw))
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            return [], "", _PagePlan(set(), {}, {}, set()), [], {}, f"page {idx} ({name}) cannot be measured: {e}"
    layout = plan.series_layout(conn, series_id).kind or "pages"
    entries: list[edit.PageEntry] = [
        {"name": name, "index": idx, "size": page_sizes[idx], "cover": archive.is_cover_name(name)}
        for idx, (name, _) in enumerate(members)
    ]
    try:
        edit.validate_against_pages(ch_edit, entries, layout)
    except edit.EditError as e:
        return [], "", _PagePlan(set(), {}, {}, set()), [], {}, f"rework edit invalid: {e}"
    plan_edits, plan_err = _plan_page_edits(ch_edit, page_sizes)
    if plan_err is not None:
        return [], "", _PagePlan(set(), {}, {}, set()), [], {}, plan_err
    if len(plan_edits.dropped) >= len(members):
        return [], "", _PagePlan(set(), {}, {}, set()), [], {}, "rework would leave 0 pages"
    rebuilt, rebuilt_formats, build_err = _build_rebuilt_members(members, plan_edits, inpainter=inpainter)
    return page_sizes, layout, plan_edits, rebuilt, rebuilt_formats, build_err


def convert_run(ctx: workflow.Context, chapter: db.Row) -> workflow.Done | workflow.NeedsHuman:
    """Apply a rework chapter's latest dossier edit, copying untouched pages byte-for-byte."""
    conn = ctx.conn
    file = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (chapter["published_file_id"],))
    ch_edit = dossier_store.edit_for_chapter(conn, chapter["id"])
    if ch_edit is None:
        return workflow.NeedsHuman(f"chapter {chapter['id']} has no dossier for rework")
    source, members, old_xml, err = _read_live_cbz(ctx, chapter, file)
    if err is not None:
        return workflow.NeedsHuman(err)
    needs_inpaint = any(op["op"] == "infill" for op in ch_edit["ops"])
    inpainter = inpaint.for_config(ctx.cfg) if needs_inpaint else None
    page_sizes, layout, plan_edits, rebuilt, rebuilt_formats, prep_err = _prepare_edit_plan(
        conn, int(chapter["series_id"]), ch_edit, members, inpainter=inpainter
    )
    if prep_err is not None:
        return workflow.NeedsHuman(prep_err)
    replaced: dict[str, bytes] = {}
    rebuilt_meta: dict[int, tuple[int, int, int]] = {}
    if rebuilt:
        cal_q = calibrate.quality(calibrate.rows(conn, chapter["series_id"]))
        opts = rebuild_encode.EncodeOptions(
            file_id=int(file["id"]),
            unit_label="page",
            scratch_prefix="rework-",
            allowed_formats=rebuild_encode.PAGE_FORMATS,
        )
        try:
            replaced, rebuilt_meta = rebuild_encode.encode_rebuilt(ctx.cfg, rebuilt, cal_q, opts)
        except errors.CommandError as e:
            return workflow.NeedsHuman(str(e))
    omit_names = [members[i][0] for i in sorted(plan_edits.dropped)]
    staged = config.abs_path(ctx.cfg["paths"]["staging"]) / convert.staged_name(conn, chapter)
    workflow.holds_claim(ctx, chapter)
    size = rewrite.copy_replacing(source, staged, old_xml, omit=omit_names, replace=replaced)
    out_pages, fmt_counts = _output_pages_and_formats(members, page_sizes, plan_edits, rebuilt_meta, rebuilt_formats)
    page_measures: list[edit.PageMeasure] = [{"width": w, "height": h} for w, h in page_sizes]
    result: ReworkResult = {
        "rework": True,
        "pages_in": len(members),
        "pages_out": len(out_pages),
        "dropped": sorted(plan_edits.dropped),
        "dropped_names": omit_names,
        "format": fmt_counts,
        "junk": edit.junk_measure(ch_edit, layout, page_measures),
        "page0_changed": 0 in plan_edits.dropped or 0 in plan_edits.modified,
    }
    stored_staged = config.to_stored(ctx.cfg, staged)

    def record(c: db.Connection) -> None:
        c.execute(
            """UPDATE chapter SET staged_path = %s, staged_size = %s, convert_result = %s, output_pages = %s
            WHERE id = %s""",
            (stored_staged, size, json.dumps(result), json.dumps(out_pages), chapter["id"]),
        )

    return workflow.Done(record)


# --- rework comicinfo & publish stages


def comicinfo_run(ctx: workflow.Context, chapter: db.Row) -> workflow.Done | workflow.NeedsHuman:
    """Rebuild `ComicInfo.xml` on the staged rework CBZ from live `published_file.library_path`."""
    conn = ctx.conn
    file = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (chapter["published_file_id"],))
    source = config.to_local(ctx.cfg, file["library_path"])  # live path survives concurrent series rename
    old_xml = archive.read_comicinfo(source)
    if old_xml is None:
        return workflow.NeedsHuman(f"{source} holds no ComicInfo.xml")
    result = read_result(chapter["convert_result"])
    out_pages = convert.read_output_pages(chapter["output_pages"])
    dropped = set(result["dropped"])
    try:
        old_fields = comicinfo.valid_fields(old_xml)
        old_entries = comicinfo.read_pages(old_xml)
        updated: list[dict[str, str]] = []
        for e in old_entries:
            idx = int(e["Image"])
            if idx in dropped:
                continue
            new_idx = idx - sum(1 for g in dropped if g < idx)
            entry = dict(e) | {"Image": str(new_idx)}
            if 0 <= new_idx < len(out_pages):
                p = out_pages[new_idx]
                entry |= {
                    "ImageSize": str(p["bytes"]),
                    "ImageWidth": str(p["width"]),
                    "ImageHeight": str(p["height"]),
                }
            updated.append(entry)
        xml = comicinfo.build(dict(old_fields) | {"PageCount": str(result["pages_out"])}, updated)
    except comicinfo.UNPARSEABLE as e:
        return workflow.NeedsHuman(f"its ComicInfo.xml cannot be rebuilt: {e}")
    workflow.holds_claim(ctx, chapter)
    staged = config.to_local(ctx.cfg, chapter["staged_path"])
    size = archive.replace_member(staged, archive.COMICINFO, xml)

    def record(c: db.Connection) -> None:
        c.execute(
            "UPDATE chapter SET library_path = %s, staged_size = %s WHERE id = %s",
            (file["library_path"], size, chapter["id"]),
        )

    return workflow.Done(record)


def publish_run(ctx: workflow.Context, chapter: db.Row) -> workflow.Done | workflow.NeedsHuman:
    """Queue a completed rework chapter as a restorable replace on its `published_file` row."""
    conn = ctx.conn
    file = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (chapter["published_file_id"],))
    if (file["pending_path"] == file["library_path"] and file["pending_staged"] == chapter["staged_path"]) or file[
        "indexed_since"
    ] is not None:
        return workflow.Done()
    series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (chapter["series_id"],))
    listed = {f["path"]: f for f in ctx.kavita.series_files(series["kavita_series_id"])}
    seen = listed.get(config.to_local(ctx.cfg, file["library_path"]))
    if seen is None:
        msg = f"Kavita does not list {file['library_path']} in series {series['kavita_series_id']}"
        raise RuntimeError(msg)
    dossier = dossier_store.latest_for_chapter(conn, chapter["id"])
    if dossier is None:
        return workflow.NeedsHuman(f"rework chapter {chapter['id']} has no dossier")
    result = read_result(chapter["convert_result"])
    staged = config.to_local(ctx.cfg, chapter["staged_path"])
    new_digest = archive.pages_digest(staged)
    new_pages = result["pages_out"]
    read = int(seen["pages_read"])
    shift = -sum(1 for p in result["dropped"] if p < read)
    prev_junk = 0.0 if file["junk"] is None else float(file["junk"])
    # Never place unedited, joined_parts, original, or cover_state inside pending_copy["values"].
    pending_copy = json.dumps(
        {
            "rework": True,
            "values": {
                "junk_dossier": dossier.id,
                "junk": prev_junk + result["junk"],
                "pages_out": new_pages,
            },
            "digest": new_digest,
        }
    )
    unedited = None if file["unedited"] is None else json.dumps(file["unedited"])

    def record(c: db.Connection) -> None:
        rewrite.queue_pending(
            c,
            file["id"],
            rewrite.Pending(
                path=file["library_path"],
                staged=chapter["staged_path"],
                size=chapter["staged_size"],
                volume=file["comicinfo_volume"],
                volume_source=file["volume_source"],
                cover=None,
                pages_read=read,
                old_pages=int(seen["pages"]),
                new_pages=new_pages,
                page_shift=shift,
                kavita_modified=seen["modified"],
                carry_cover=result["page0_changed"],
                copy=pending_copy,
                title=file["comicinfo_title"],
                unedited=unedited,
            ),
        )

    return workflow.Done(record)


# --- `junk offer --file`


def _check_row_bounds(raw: bytes, file_id: int, page: int, region: offer.OfferRegion) -> None:
    if region.kind != "rows" or region.end is None:
        return
    try:
        _w, h = _page_size(raw)
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"published file {file_id}: page {page} cannot be decoded: {e}"
        raise workflow.Refused(msg) from e
    if region.end > h:
        msg = f"published file {file_id}: row range {region.start}:{region.end} exceeds page height {h}"
        raise workflow.Refused(msg)


def _check_file_cbz(
    cbz: Path,
    file_id: int,
    page: int,
    region: offer.OfferRegion,
) -> tuple[str, str | None]:
    if not errors.exists(cbz):
        msg = f"published file {file_id}: {cbz} is missing"
        raise workflow.Refused(msg)
    try:
        with zipfile.ZipFile(cbz) as z:
            pages = archive.archive_pages(z.namelist())
            if not pages:
                msg = f"published file {file_id}: archive holds no pages"
                raise workflow.Refused(msg)
            content = set(strip.content_indexes(pages))
            if page >= len(pages):
                msg = f"published file {file_id}: page {page} out of range (0..{len(pages) - 1})"
                raise workflow.Refused(msg)
            if page not in content:
                msg = f"published file {file_id}: page {page} is a cover page, never junk-checked"
                raise workflow.Refused(msg)
            _check_row_bounds(z.read(pages[page]), file_id, page, region)
            digest = archive.sha1s_digest([archive.sha1(z.read(n)) for n in pages])
    except archive.UNREADABLE as e:
        msg = f"published file {file_id}: archive cannot be read: {e}"
        raise workflow.Refused(msg) from e
    if digest is None:
        msg = f"published file {file_id}: archive holds no pages"
        raise workflow.Refused(msg)
    return digest, None


def has_on_disk_original(cfg: config.Config, file: db.Row) -> bool:
    """Return whether `file` is a rebuildable pipeline file with a usable on-disk retained original."""
    if (
        file["origin"] != "pipeline"
        or file["joined_parts"] is not None
        or file["original"] is None
        or file["source_name"] is None
        or workflow.unusable_here(file["original"])
    ):
        return False
    with workflow.share_errors():
        return errors.exists(config.to_local(cfg, file["original"]))


class FileOfferTarget(NamedTuple):
    """Target file, page, and optional region for `junk offer --file` (`None` matches all on `--withdraw`)."""

    file_id: int
    page: int
    region: offer.OfferRegion | None


class FileOfferOptions(NamedTuple):
    """Runtime options for `rework.offer_file`."""

    review_limit: int
    dry_run: bool = False
    withdraw: bool = False


def _withdraw_file_offer(
    conn: db.Connection,
    open_ch: db.Row | None,
    target: FileOfferTarget,
    *,
    dry_run: bool,
) -> list[str]:
    file_id, page, region = target
    if open_ch is not None and is_rework(open_ch) and open_ch["stage"] in offer.STAGES:
        return offer.withdraw(conn, int(open_ch["id"]), page, region=region, dry_run=dry_run)
    targets = [o for o in offer.file_page_offers(conn, file_id, page) if region is None or o.region == region]
    if not targets:
        msg = f"published file {file_id}: page {page} is not offered"
        raise workflow.Refused(msg)
    if dry_run:
        return [f"published file {file_id}: page {page} withdrawn ({len(targets)} offer(s))", offer.DRY_RUN]
    with db.transaction(conn):
        deleted = conn.execute("DELETE FROM offer WHERE id = ANY(%s)", ([o.id for o in targets],)).rowcount
    return [f"published file {file_id}: page {page} withdrawn ({deleted} offer(s))"]


def _load_file_for_offer(
    cfg: config.Config,
    conn: db.Connection,
    target: FileOfferTarget,
    *,
    withdraw: bool,
) -> tuple[db.Row, db.Row | None, str]:
    file_id, page, region = target
    if page < 0:
        msg = f"published file {file_id}: page {page} out of range (pages count from 0)"
        raise workflow.Refused(msg)
    file = conn.execute(
        sql.SQL("""SELECT p.*, s.status AS series_status, {busy} AS busy
        FROM published_file p JOIN series s ON s.id = p.series_id WHERE p.id = %s""").format(
            busy=rewrite.BUSY.format(p=sql.Identifier("p"))
        ),
        (file_id,),
    ).fetchone()
    if file is None:
        msg = f"no published file {file_id}"
        raise workflow.Refused(msg)
    if file["state"] != "confirmed":
        msg = f"published file {file_id} is {file['state']}, not confirmed"
        raise workflow.Refused(msg)
    if not withdraw:
        if file["origin"] == "library":
            msg = f"published file {file_id} is an unconverted adopted file: wait for intake conversion"
            raise workflow.Refused(msg)
        if has_on_disk_original(cfg, file):
            msg = f"published file {file_id} has a retained original: use rewrite rebuild {file_id} --offer {page}"
            raise workflow.Refused(msg)
        if workflow.unusable_here(file["library_path"]):
            msg = f"published file {file_id}: path {file['library_path']} cannot be opened on this machine"
            raise workflow.Refused(msg)
        with workflow.share_errors():
            digest, _ = _check_file_cbz(
                config.to_local(cfg, file["library_path"]), file_id, page, region or offer.WHOLE_PAGE
            )
    else:
        digest = ""
    open_ch = conn.execute(
        "SELECT * FROM chapter WHERE published_file_id = %s AND status <> 'done' ORDER BY id LIMIT 1",
        (file_id,),
    ).fetchone()
    return file, open_ch, digest


def offer_file(
    cfg: config.Config,
    conn: db.Connection,
    target: FileOfferTarget,
    *,
    opts: FileOfferOptions,
) -> list[str]:
    """Handle `junk offer --file ID PAGE [START:END]` without creating a circular import from `junk/offer.py`."""
    file_id, page, raw_region = target
    file, open_ch, digest = _load_file_for_offer(cfg, conn, target, withdraw=opts.withdraw)
    if opts.withdraw:
        return _withdraw_file_offer(conn, open_ch, target, dry_run=opts.dry_run)
    region = raw_region if raw_region is not None else offer.WHOLE_PAGE
    if open_ch is not None and is_rework(open_ch) and open_ch["stage"] in offer.STAGES:
        return offer.offer(
            conn, int(open_ch["id"]), page, opts.review_limit, offer.OfferOptions(region, dry_run=opts.dry_run)
        )
    if file["busy"] or file["series_status"] != "ok":
        why = "busy" if file["busy"] else f"its series is {file['series_status']}"
        msg = f"published file {file_id} cannot be offered now ({why})"
        raise workflow.Refused(msg)
    if opts.dry_run:
        return [f"published file {file_id}: page {page} would be offered and queued for rework", offer.DRY_RUN]
    queued = queue(
        cfg,
        conn,
        [file_id],
        QueueOptions(offers=((page, region),), precomputed_digests={file_id: digest}),
    )
    if not queued:
        msg = f"published file {file_id} became busy; try again"
        raise workflow.Refused(msg)
    return [f"published file {file_id}: page {page} offered; rework chapter {queued[0]} queued"]
