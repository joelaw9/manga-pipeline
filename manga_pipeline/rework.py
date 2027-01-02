"""Rework chapters for published files without retained originals (SPEC "Retroactive updates", "Junk decisions").

A rework chapter is a `chapter` row with `kind = 'rewrite'`, `join_parts IS NULL`, and `content_digest IS NOT NULL`
(0 schema changes; discriminator owned by `workflow.REWORK` / `workflow.is_rework`). It runs through:
- `junk` (`stages/junk.py`, reading `published_file.library_path` in-memory with `rework=True` so `merge` and
  `stitched`/`resliced` `divide` skip while `divide("restitched")` runs; an empty edit finishes at `junk` via
  `workflow.Done(..., finish=True)` updating `published_file.junk_dossier`),
- `convert` (`convert_run`: for ordinary reworks, applies `remove_page`, `remove_rows`, `blank`, and `infill` from the
  latest dossier, copying untouched pages byte-for-byte via `rewrite.copy_replacing` and re-encoding only modified pages
  in their own format via `rebuild_encode.encode_rebuilt` over `PAGE_FORMATS`; for `divide("restitched")`, renders the
  kept content pages via `strip.render` with `blank`/`infill` applied first, re-encodes them in the modal format via
  `rebuild_encode.encode_rebuilt` keeping cover-named pages untouched, and marks `reshaped=True` / `reshape_delta`),
- `comicinfo` (`comicinfo_run`: reads `ComicInfo.xml` from live `published_file.library_path` so concurrent
  `series rename` survives, rebuilds `<Pages>` and `<PageCount>`, preserving `FrontCover` on kept covers when
  `reshaped`, and updates `chapter.library_path`),
- `publish` (`publish_run`: queues a restorable replace on `published_file` with `pending_copy["rework"] = True`,
  updating `published_file.reshaped` on restitched copies when the row tracks it).

`offer_file` handles `junk offer --file` (so `junk/offer.py` never imports `rework`).
"""

import json
import logging
import shutil
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, NotRequired, TypedDict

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
    rewrite_covers,
    strip,
    workflow,
)
from manga_pipeline.convert import calibrate, image, plan
from manga_pipeline.db import sql
from manga_pipeline.junk import dossier_store, infill_audit, offer
from manga_pipeline.stages import comicinfo as comicinfo_stage
from manga_pipeline.stages import convert, publish

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

log = logging.getLogger(__name__)

_AVIF_CHROMA_RANK: dict[str, int] = {"444": 3, "422": 2, "420": 1, "400": 0}
_FORMAT_EXT: dict[str, str] = {
    images.AVIF: ".avif",
    images.PNG: ".png",
    images.JPEG: ".jpg",
    images.WEBP_LOSSY: ".webp",
    images.WEBP_LOSSLESS: ".webp",
}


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
    reshaped: NotRequired[bool]
    reshape_delta: NotRequired[int]


def is_rework(row: db.Row) -> bool:
    """Return whether a chapter row is a junk rework chapter."""
    return workflow.is_rework(row)


def read_result(text: str) -> ReworkResult:
    """Return a rework chapter's `convert_result` (JSON text); ValueError unless it has exactly the fields and types."""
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
            if isinstance(reshaped := raw.get("reshaped"), bool):
                result["reshaped"] = reshaped
            if isinstance(delta := raw.get("reshape_delta"), int) and not isinstance(delta, bool):
                result["reshape_delta"] = delta
            if result == raw:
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
    quiet: bool = False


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
    if queued and not opt.quiet:
        log.info("rework: %d chapter(s) queued", len(queued))
    return queued


# --- rework convert stage


@dataclass(frozen=True)
class _PagePlan:
    dropped: set[int]
    overlays: dict[int, list[edit.BlankOp | edit.InfillOp]]
    removed_rows: dict[int, list[tuple[int, int]]]
    modified: set[int]
    restitch_cuts: list[int] | None = None


def _page_size(data: bytes) -> tuple[int, int]:
    size = images.dimensions(data)
    if size is not None:
        return size
    im, _ = images.open_image(data)
    return im.size


def _parse_plan_op(
    op: edit.EditOp,
    dropped: set[int],
    overlays: dict[int, list[edit.BlankOp | edit.InfillOp]],
    removed_rows: dict[int, list[tuple[int, int]]],
) -> tuple[list[int] | None, str | None]:
    if op["op"] == "merge":
        return None, "rework edit holds unsupported merge op"
    if op["op"] == "divide":
        if op["cause"]["reason"] != "restitched" or "cuts" not in op:
            return None, f"rework edit holds unsupported divide op ({op['cause']['reason']})"
        return list(op["cuts"]), None
    if op["op"] == "remove_page":
        dropped.add(op["page"])
    elif op["op"] == "remove_rows":
        removed_rows.setdefault(op["page"], []).append((op["rows"][0], op["rows"][1]))
    elif op["op"] == "blank" or op["op"] == "infill":
        overlays.setdefault(op["page"], []).append(op)
    return None, None


def _plan_page_edits(
    ch_edit: edit.Edit,
    page_sizes: Sequence[tuple[int, int]],
) -> tuple[_PagePlan, str | None]:
    dropped: set[int] = set()
    overlays: dict[int, list[edit.BlankOp | edit.InfillOp]] = {}
    removed_rows: dict[int, list[tuple[int, int]]] = {}
    restitch_cuts: list[int] | None = None
    for op in ch_edit["ops"]:
        cuts, err = _parse_plan_op(op, dropped, overlays, removed_rows)
        if err is not None:
            return _PagePlan(set(), {}, {}, set()), err
        if cuts is not None:
            restitch_cuts = cuts
    # On strip layout, edit.normalize_ops preserves full-page remove_rows instead of promoting them.
    for idx, intervals in list(removed_rows.items()):
        if idx in dropped or not edit.surviving_row_spans(page_sizes[idx][1], intervals):
            dropped.add(idx)
            removed_rows.pop(idx, None)
            overlays.pop(idx, None)
    for idx in dropped:
        overlays.pop(idx, None)
    modified = (set(overlays) | set(removed_rows)) - dropped
    return _PagePlan(dropped, overlays, removed_rows, modified, restitch_cuts=restitch_cuts), None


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


def _infills(overlays: Sequence[edit.BlankOp | edit.InfillOp]) -> list[edit.InfillOp]:
    return [op for op in overlays if op["op"] == "infill"]


def _decode_page(idx: int, name: str, raw: bytes) -> tuple[Image.Image, bool]:
    """Return images.open_image of the page; errors.CommandError when it cannot be decoded, a share error as it is."""
    try:
        return images.open_image(raw)
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"page {idx} ({name}) cannot be decoded: {e}"
        raise errors.CommandError(msg) from e


class _RebuiltPages(NamedTuple):
    members: list[rebuild_encode.RebuiltMember]
    formats: dict[int, str]
    audits: dict[int, infill_audit.Pair]


def _build_rebuilt_members(
    members: Sequence[tuple[str, bytes]],
    plan_edits: _PagePlan,
    *,
    inpainter: images.Inpainter | None = None,
    page_threads: int,
    on_progress: Callable[[], object] | None = None,
) -> _RebuiltPages | str:
    """Return the changed pages with their infills' audit pictures, or why a page cannot be rebuilt.

    Every page's format is checked before any page is painted.
    """
    formats = {idx: rebuild_encode.detect_format(members[idx][1]) for idx in sorted(plan_edits.modified)}

    def rebuild(idx: int) -> tuple[rebuild_encode.RebuiltMember, dict[int, infill_audit.Pair]]:
        name, raw = members[idx]
        decoded, has_alpha = _decode_page(idx, name, raw)
        overlays = plan_edits.overlays.get(idx, ())
        painted = _apply_page_ops(
            decoded, has_alpha=has_alpha, page_overlays=overlays, page_rows=(), inpainter=inpainter
        )
        audits = infill_audit.crop(_infills(overlays), decoded, painted)
        edited = _apply_page_ops(
            painted, has_alpha=has_alpha, page_overlays=(), page_rows=plan_edits.removed_rows.get(idx, ())
        )
        return rebuild_encode.RebuiltMember(idx, name, edited, formats[idx], raw), audits

    try:
        for idx, fmt in formats.items():
            rebuild_encode.check_format(
                idx, members[idx][0], fmt, allowed=rebuild_encode.PAGE_FORMATS, unit_label="page"
            )
        rebuilt = image.on_pages(rebuild, formats, workers=page_threads, on_progress=on_progress)
    except errors.CommandError as e:
        return str(e)
    return _RebuiltPages(
        [member for member, _ in rebuilt], formats, {unit: pair for _, pairs in rebuilt for unit, pair in pairs.items()}
    )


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
) -> tuple[Path, list[tuple[str, bytes]], str | None]:
    source = config.to_local(ctx.cfg, file["library_path"])
    if not errors.exists(source):
        return source, [], f"{source} is missing"
    try:
        with zipfile.ZipFile(source) as z:
            members = [(n, z.read(n)) for n in archive.archive_pages(z.namelist())]
            actual_digest = archive.sha1s_digest([archive.sha1(d) for _, d in members])
            if actual_digest != chapter["content_digest"]:
                return source, [], f"{source} changed since rework scan (digest mismatch)"
            old_xml = archive.read_comicinfo_zip(z)
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        return source, [], f"{source} is missing"
    except archive.UNREADABLE as e:
        return source, [], f"{source} cannot be read: {e}"
    if old_xml is None:
        return source, [], f"{source} holds no ComicInfo.xml"
    return source, members, None


def _measure_and_validate_edit(
    conn: db.Connection,
    series_id: int,
    ch_edit: edit.Edit,
    members: Sequence[tuple[str, bytes]],
) -> tuple[list[tuple[int, int]], str, _PagePlan, str | None]:
    page_sizes: list[tuple[int, int]] = []
    for idx, (name, raw) in enumerate(members):
        try:
            page_sizes.append(_page_size(raw))
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            return [], "", _PagePlan(set(), {}, {}, set()), f"page {idx} ({name}) cannot be measured: {e}"
    layout = plan.series_layout(conn, series_id).kind or "pages"
    entries: list[edit.PageEntry] = [
        {"name": name, "index": idx, "size": page_sizes[idx], "cover": archive.is_cover_name(name)}
        for idx, (name, _) in enumerate(members)
    ]
    try:
        edit.validate_against_pages(ch_edit, entries, layout)
    except edit.EditError as e:
        return [], "", _PagePlan(set(), {}, {}, set()), f"rework edit invalid: {e}"
    plan_edits, plan_err = _plan_page_edits(ch_edit, page_sizes)
    if plan_err is not None:
        return [], "", _PagePlan(set(), {}, {}, set()), plan_err
    if len(plan_edits.dropped) >= len(members):
        return [], "", _PagePlan(set(), {}, {}, set()), "rework would leave 0 pages"
    return page_sizes, layout, plan_edits, None


def _pick_restitch_format(
    kept_content: Sequence[tuple[int, str, bytes]],
) -> tuple[str, bytes, str | None]:
    kept_fmts: dict[int, str] = {}
    for idx, name, raw in kept_content:
        fmt = rebuild_encode.detect_format(raw)
        try:
            rebuild_encode.check_format(idx, name, fmt, allowed=rebuild_encode.PAGE_FORMATS, unit_label="page")
        except errors.CommandError as e:
            return "", b"", str(e)
        kept_fmts[idx] = fmt
    fmt_counts = Counter(kept_fmts.values())
    modal_fmt = min(fmt_counts, key=lambda f: (-fmt_counts[f], rebuild_encode.FORMAT_ORDER.index(f)))
    if modal_fmt != images.AVIF:
        return modal_fmt, b"", None
    best_rank = -1
    rep_raw = b""
    for idx, _, raw in kept_content:
        if kept_fmts[idx] != images.AVIF:
            continue
        chroma = images.avif_chroma(raw)
        if chroma is None:
            continue
        rank = _AVIF_CHROMA_RANK.get(chroma, -1)
        if rank > best_rank:
            best_rank = rank
            rep_raw = raw
    if best_rank < 0:
        return "", b"", "restitched AVIF rework has no readable av1C chroma box"
    return modal_fmt, rep_raw, None


class _RestitchInput(NamedTuple):
    chapter: db.Row
    file: db.Row
    members: Sequence[tuple[str, bytes]]
    page_sizes: Sequence[tuple[int, int]]
    layout: str
    ch_edit: edit.Edit
    plan_edits: _PagePlan
    restitch_cuts: list[int]
    inpainter: images.Inpainter | None


def _write_restitch_inputs(
    ctx: workflow.Context,
    inp: _RestitchInput,
    kept_content: Sequence[tuple[int, str, bytes]],
    flat_names: Sequence[str],
    x_dir: Path,
) -> dict[int, infill_audit.Pair] | str:
    """Write the kept pages, painted, into x_dir; return their infills' audit pictures, or why a page cannot be read.

    The pages with nothing to paint are written first.
    """
    x_dir.mkdir(parents=True, exist_ok=True)
    overlays = inp.plan_edits.overlays
    to_paint: list[tuple[int, str, bytes, Path]] = []
    for (idx, name, raw), flat_name in zip(kept_content, flat_names, strict=True):
        dest = x_dir / flat_name
        if idx in overlays:
            to_paint.append((idx, name, raw, dest))
        else:
            dest.write_bytes(raw)

    def paint(page: tuple[int, str, bytes, Path]) -> dict[int, infill_audit.Pair]:
        idx, name, raw, dest = page
        decoded, has_alpha = _decode_page(idx, name, raw)
        edited = _apply_page_ops(
            decoded,
            has_alpha=has_alpha,
            page_overlays=overlays[idx],
            page_rows=(),
            inpainter=inp.inpainter,
        )
        images.save_png(edited, dest)
        return infill_audit.crop(_infills(overlays[idx]), decoded, edited)

    try:
        painted = image.on_pages(paint, to_paint, workers=ctx.cfg["convert"]["page_threads"], on_progress=ctx.beat)
    except errors.CommandError as e:
        return str(e)
    return {unit: pair for pairs in painted for unit, pair in pairs.items()}


def _render_and_encode_restitch(
    ctx: workflow.Context,
    inp: _RestitchInput,
    spec: plan.StripSpec,
    fmt_info: tuple[str, bytes],
    dirs: tuple[Path, Path],
) -> tuple[list[rebuild_encode.RebuiltMember], dict[str, bytes], dict[int, tuple[int, int, int]], str | None]:
    modal_fmt, rep_raw = fmt_info
    x_dir, out_dir = dirs
    cuts = spec["cuts"]
    outputs: list[strip.RenderOutput] = [
        {"name": strip.output_name(i), "rows": [cuts[i - 1], cuts[i]]} for i in range(1, len(cuts))
    ]
    render_strip: strip.RenderStrip = {"width": spec["width"], "pages": spec["pages"], "kept": spec["kept"]}
    try:
        rendered_paths = strip.render(outputs, x_dir, out_dir, render_strip)
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        return [], {}, {}, f"restitched rework render decode failed: {e}"
    ext = _FORMAT_EXT[modal_fmt]
    rebuilt: list[rebuild_encode.RebuiltMember] = []
    for pos, png_path in enumerate(rendered_paths, start=1):
        im, _ = images.open_image(png_path)
        rebuilt.append(
            rebuild_encode.RebuiltMember(
                archive_index=pos,
                name=f"{strip.output_name(pos)}{ext}",
                image=im,
                fmt=modal_fmt,
                raw_source=rep_raw,
            )
        )
    cal_q = calibrate.quality(calibrate.rows(ctx.conn, inp.chapter["series_id"]))
    opts = rebuild_encode.EncodeOptions(
        file_id=int(inp.file["id"]),
        unit_label="page",
        scratch_prefix="rework-restitch-",
        allowed_formats=rebuild_encode.PAGE_FORMATS,
        on_progress=ctx.beat,
    )
    try:
        encoded, meta = rebuild_encode.encode_rebuilt(ctx.cfg, rebuilt, cal_q, opts)
    except errors.CommandError as e:
        return [], {}, {}, str(e)
    return rebuilt, encoded, meta, None


class _RestitchKept(NamedTuple):
    covers: Sequence[tuple[int, str, bytes]]
    content: Sequence[tuple[int, str, bytes]]


class _RestitchRendered(NamedTuple):
    rebuilt: Sequence[rebuild_encode.RebuiltMember]
    encoded: Mapping[str, bytes]
    meta: Mapping[int, tuple[int, int, int]]
    audits: Mapping[int, infill_audit.Pair]


def _finalize_restitch(
    ctx: workflow.Context,
    inp: _RestitchInput,
    kept: _RestitchKept,
    modal_fmt: str,
    rendered: _RestitchRendered,
) -> workflow.Done:
    fmt_counts: Counter[str] = Counter()
    combined: list[tuple[str, bytes, tuple[int, int]]] = []
    for idx, name, raw in kept.covers:
        combined.append((name, raw, inp.page_sizes[idx]))
        fmt_counts[rebuild_encode.detect_format(raw)] += 1
    for m in rendered.rebuilt:
        _nbytes, w, h = rendered.meta[m.archive_index]
        combined.append((m.name, rendered.encoded[m.name], (w, h)))
        fmt_counts[modal_fmt] += 1
    combined.sort(key=lambda item: archive.natural_key(item[0]))
    out_pages: list[convert.StagedPage] = [
        {"index": pos, "name": name, "width": size[0], "height": size[1], "bytes": len(data)}
        for pos, (name, data, size) in enumerate(combined)
    ]
    staged = config.abs_path(ctx.cfg["paths"]["staging"]) / convert.staged_name(ctx.conn, inp.chapter)
    workflow.holds_claim(ctx, inp.chapter)
    infill_audit.save(ctx.cfg, rendered.audits, infill_audit.targets(ctx.conn, inp.chapter["id"]))
    staged_size = archive.write(staged, [(n, d) for n, d, _ in combined])
    omit_names = [inp.members[i][0] for i in sorted(inp.plan_edits.dropped)]
    page_measures: list[edit.PageMeasure] = [{"width": w, "height": h} for w, h in inp.page_sizes]
    page0_kept_cover = (
        0 not in inp.plan_edits.dropped
        and archive.is_cover_name(inp.members[0][0])
        and bool(out_pages)
        and out_pages[0]["name"] == inp.members[0][0]
    )
    result: ReworkResult = {
        "rework": True,
        "pages_in": len(inp.members),
        "pages_out": len(out_pages),
        "dropped": sorted(inp.plan_edits.dropped),
        "dropped_names": omit_names,
        "format": dict(fmt_counts),
        "junk": edit.junk_measure(inp.ch_edit, inp.layout, page_measures),
        "page0_changed": not page0_kept_cover,
        "reshaped": True,
        "reshape_delta": len(kept.content) - len(rendered.rebuilt),
    }
    stored_staged = config.to_stored(ctx.cfg, staged)

    def record(c: db.Connection) -> None:
        c.execute(
            """UPDATE chapter SET staged_path = %s, staged_size = %s, convert_result = %s, output_pages = %s
            WHERE id = %s""",
            (stored_staged, staged_size, json.dumps(result), json.dumps(out_pages), inp.chapter["id"]),
        )

    return workflow.Done(record)


def _convert_restitch(ctx: workflow.Context, inp: _RestitchInput) -> workflow.Done | workflow.NeedsHuman:
    kept_covers = [
        (idx, name, raw)
        for idx, (name, raw) in enumerate(inp.members)
        if archive.is_cover_name(name) and idx not in inp.plan_edits.dropped
    ]
    kept_content = [
        (idx, name, raw)
        for idx, (name, raw) in enumerate(inp.members)
        if not archive.is_cover_name(name) and idx not in inp.plan_edits.dropped
    ]
    if not kept_content:
        return workflow.NeedsHuman(plan.DROPS_EVERY_PAGE)
    modal_fmt, rep_raw, fmt_err = _pick_restitch_format(kept_content)
    if fmt_err is not None:
        return workflow.NeedsHuman(fmt_err)
    flat_names = [f"{pos:04d}{Path(name).suffix.lower() or '.bin'}" for pos, (_, name, _) in enumerate(kept_content)]
    edit_entries: list[plan.EditPage] = [
        {"name": flat_name, "index": idx, "size": inp.page_sizes[idx], "cover": False}
        for (idx, _, _), flat_name in zip(kept_content, flat_names, strict=True)
    ]
    try:
        spec = plan.restitched_spec(edit_entries, set(), inp.plan_edits.removed_rows, inp.restitch_cuts)
    except (plan.NeedsHuman, plan.EditError) as e:
        return workflow.NeedsHuman(str(e))
    scratch_dir = config.abs_path(ctx.cfg["paths"]["scratch"]) / workflow.claim_name(inp.chapter)
    x_dir, out_dir = scratch_dir / "in", scratch_dir / "out"
    try:
        audits = _write_restitch_inputs(ctx, inp, kept_content, flat_names, x_dir)
        if isinstance(audits, str):
            return workflow.NeedsHuman(audits)
        rebuilt, encoded, meta, enc_err = _render_and_encode_restitch(
            ctx, inp, spec, (modal_fmt, rep_raw), (x_dir, out_dir)
        )
        if enc_err is not None:
            return workflow.NeedsHuman(enc_err)
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)
    return _finalize_restitch(
        ctx, inp, _RestitchKept(kept_covers, kept_content), modal_fmt, _RestitchRendered(rebuilt, encoded, meta, audits)
    )


class _InPlaceInput(NamedTuple):
    chapter: db.Row
    file: db.Row
    source: Path
    members: Sequence[tuple[str, bytes]]
    page_sizes: Sequence[tuple[int, int]]
    layout: str
    ch_edit: edit.Edit
    plan_edits: _PagePlan
    inpainter: images.Inpainter | None


def _convert_in_place(ctx: workflow.Context, inp: _InPlaceInput) -> workflow.Done | workflow.NeedsHuman:
    conn = ctx.conn
    built = _build_rebuilt_members(
        inp.members,
        inp.plan_edits,
        inpainter=inp.inpainter,
        page_threads=ctx.cfg["convert"]["page_threads"],
        on_progress=ctx.beat,
    )
    if isinstance(built, str):
        return workflow.NeedsHuman(built)
    replaced: dict[str, bytes] = {}
    rebuilt_meta: dict[int, tuple[int, int, int]] = {}
    if built.members:
        cal_q = calibrate.quality(calibrate.rows(conn, inp.chapter["series_id"]))
        opts = rebuild_encode.EncodeOptions(
            file_id=int(inp.file["id"]),
            unit_label="page",
            scratch_prefix="rework-",
            allowed_formats=rebuild_encode.PAGE_FORMATS,
            on_progress=ctx.beat,
        )
        try:
            replaced, rebuilt_meta = rebuild_encode.encode_rebuilt(ctx.cfg, built.members, cal_q, opts)
        except errors.CommandError as e:
            return workflow.NeedsHuman(str(e))
    omit_names = [inp.members[i][0] for i in sorted(inp.plan_edits.dropped)]
    staged = config.abs_path(ctx.cfg["paths"]["staging"]) / convert.staged_name(conn, inp.chapter)
    workflow.holds_claim(ctx, inp.chapter)
    infill_audit.save(ctx.cfg, built.audits, infill_audit.targets(conn, inp.chapter["id"]))
    size = rewrite.copy_replacing(inp.source, staged, None, omit=omit_names, replace=replaced)
    out_pages, fmt_counts = _output_pages_and_formats(
        inp.members, inp.page_sizes, inp.plan_edits, rebuilt_meta, built.formats
    )
    page_measures: list[edit.PageMeasure] = [{"width": w, "height": h} for w, h in inp.page_sizes]
    result: ReworkResult = {
        "rework": True,
        "pages_in": len(inp.members),
        "pages_out": len(out_pages),
        "dropped": sorted(inp.plan_edits.dropped),
        "dropped_names": omit_names,
        "format": fmt_counts,
        "junk": edit.junk_measure(inp.ch_edit, inp.layout, page_measures),
        "page0_changed": 0 in inp.plan_edits.dropped or 0 in inp.plan_edits.modified,
    }
    stored_staged = config.to_stored(ctx.cfg, staged)

    def record(c: db.Connection) -> None:
        c.execute(
            """UPDATE chapter SET staged_path = %s, staged_size = %s, convert_result = %s, output_pages = %s
            WHERE id = %s""",
            (stored_staged, size, json.dumps(result), json.dumps(out_pages), inp.chapter["id"]),
        )

    return workflow.Done(record)


def convert_run(ctx: workflow.Context, chapter: db.Row) -> workflow.Done | workflow.NeedsHuman:
    """Apply a rework chapter's latest dossier edit (in-place byte-for-byte copy or `divide("restitched")` render)."""
    conn = ctx.conn
    file = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (chapter["published_file_id"],))
    ch_edit = dossier_store.edit_for_chapter(conn, chapter["id"])
    if ch_edit is None:
        return workflow.NeedsHuman(f"chapter {chapter['id']} has no dossier for rework")
    source, members, err = _read_live_cbz(ctx, chapter, file)
    if err is not None:
        return workflow.NeedsHuman(err)
    inpainter = inpaint.for_config(ctx.cfg) if any(op["op"] == "infill" for op in ch_edit["ops"]) else None
    page_sizes, layout, plan_edits, prep_err = _measure_and_validate_edit(
        conn, int(chapter["series_id"]), ch_edit, members
    )
    if prep_err is not None:
        return workflow.NeedsHuman(prep_err)
    if plan_edits.restitch_cuts is not None:
        return _convert_restitch(
            ctx,
            _RestitchInput(
                chapter,
                file,
                members,
                page_sizes,
                layout,
                ch_edit,
                plan_edits,
                plan_edits.restitch_cuts,
                inpainter,
            ),
        )
    return _convert_in_place(
        ctx,
        _InPlaceInput(chapter, file, source, members, page_sizes, layout, ch_edit, plan_edits, inpainter),
    )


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
    reshaped = bool(result.get("reshaped", False))
    dropped = set(result["dropped"])
    try:
        old_fields = comicinfo.valid_fields(old_xml)
        old_entries = comicinfo.read_pages(old_xml)
        updated: list[dict[str, str]] = []
        if reshaped:
            layout = plan.series_layout(conn, int(chapter["series_id"])).kind
            had_front_cover = any(e.get("Type") == "FrontCover" for e in old_entries)
            keep_cover = rewrite_covers.cover_volume(file["cover_state"]) is not None or had_front_cover
            built = comicinfo_stage.page_entries(out_pages, cover=False, spreads=layout == "pages")
            for p, entry_raw in zip(out_pages, built, strict=True):
                row_entry = {k: str(v) for k, v in entry_raw.items()}
                if keep_cover and archive.is_cover_name(p["name"]):
                    row_entry["Type"] = "FrontCover"
                updated.append(row_entry)
        else:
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
    size = archive.append_member(staged, archive.COMICINFO, xml)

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
    seen = rewrite.kavita_listed_files(ctx, series["kavita_series_id"], [file["library_path"]])[0]
    dossier = dossier_store.latest_for_chapter(conn, chapter["id"])
    if dossier is None:
        return workflow.NeedsHuman(f"rework chapter {chapter['id']} has no dossier")
    result = read_result(chapter["convert_result"])
    staged = config.to_local(ctx.cfg, chapter["staged_path"])
    publish.require_staged_file(staged, chapter["staged_size"])
    new_pages = result["pages_out"]
    read = int(seen["pages_read"])
    reshaped = bool(result.get("reshaped", False))
    shift = (
        rewrite.copy_shift(read, int(seen["pages"]), new_pages)
        if reshaped
        else -sum(1 for p in result["dropped"] if p < read)
    )
    prev_junk = 0.0 if file["junk"] is None else float(file["junk"])
    values: dict[str, int | float] = {
        "junk_dossier": dossier.id,
        "junk": prev_junk + result["junk"],
        "pages_out": new_pages,
    }
    if reshaped and file["reshaped"] is not None:
        values["reshaped"] = int(file["reshaped"]) + result.get("reshape_delta", 0)
    # Never place unedited, joined_parts, original, or cover_state inside pending_copy["values"].
    pending_copy = json.dumps(
        {
            "rework": True,
            "values": values,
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
        return offer.offer(conn, int(open_ch["id"]), page, offer.OfferOptions(region, dry_run=opts.dry_run))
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
