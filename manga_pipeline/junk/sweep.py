"""`junk sweep` (SPEC "Junk decisions", decision commands): read-only sweep of a series' published files.

Scans the confirmed published files of 1 series (or a `--file` subset) against today's junk decisions using the
junk pipeline (`canvas` -> `segment` -> `propose_lookup` -> `runner.run_chapter(..., write_nothing=True)`) with
zero OCR, zero ML, zero DB writes, and zero questions opened.

1 short read-only snapshot validates the series, its layout, its stored page aspect, and its confirmed files; the
series' naming override layout is checked outside the snapshot, then `decision_store.index` is read once (skipped when
the series has no files), all before any share/CBZ read.
"""

import contextlib
import os
import shutil
import zipfile
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from manga_pipeline import archive, config, db, edit, errors, images, rewrite, strip, volumes, workflow
from manga_pipeline.convert import plan
from manga_pipeline.db import sql
from manga_pipeline.junk import (
    badges,
    blank,
    decision_store,
    dossier_store,
    groups,
    ocr,
    propose_lookup,
    runner,
    segment,
)

if TYPE_CHECKING:
    from PIL import Image

FOLDER = "junk-sweep"
SHEETS = "junk-sweep-sheets"
_FILE_COLS = ("id", "series_id", "origin", "state", "library_path")
_EMPTY_WORDS: ocr.WordLists = {"keywords": [], "weak": [], "paired": [], "suppress": []}


class SweepFile(NamedTuple):
    """1 confirmed published file as the sweep's snapshot read it."""

    id: int
    library_path: str
    origin: str
    busy: bool


class SeriesInfo(NamedTuple):
    """1 series as the sweep's snapshot read it."""

    id: int
    name: str
    layout: str
    rules_key: str
    aspects: list[float] | None
    files: list[SweepFile]


class SweepEntry(NamedTuple):
    """Structured outcome of sweeping 1 file."""

    file: SweepFile
    unusable: bool = False
    unreadable: str | None = None
    problem: str | None = None
    items: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    sheets: tuple[Path, ...] = ()
    ops: tuple[edit.EditOp, ...] = ()


def format_entry(entry: SweepEntry) -> str | None:
    """Format 1 `SweepEntry` as an output line, or `None` when the file is clean."""
    if entry.unusable:
        return _format_line(entry.file, "cannot be opened on this machine", unusable=True)
    if entry.unreadable is not None:
        return _format_line(entry.file, f"unreadable: {entry.unreadable}")
    if entry.problem is not None:
        return _format_line(entry.file, f"problem: {entry.problem}")
    if entry.items or entry.skipped:
        sheet = [f"matches sheet {p}" for p in entry.sheets]
        return _format_line(entry.file, "; ".join((*entry.items, *entry.skipped, *sheet)))
    return None


def _check_override_layout(cfg: config.Config, series: SeriesInfo) -> None:
    """Refuse when the series' override file is malformed or names another layout than stored."""
    try:
        with workflow.share_errors():
            wanted = volumes.override_layout(config.abs_path(cfg["paths"]["naming_overrides"]), series.rules_key)
    except volumes.VolumeError as e:
        raise workflow.Refused(str(e)) from e
    if wanted and wanted != series.layout:
        msg = (
            f"series {series.id} ({series.name}): override layout {wanted!r} differs from stored layout"
            f" {series.layout!r}"
        )
        raise workflow.Refused(msg)


def open_sweep(
    cfg: config.Config,
    conn: db.Connection,
    series_id: int,
    file_ids: Sequence[int] | None = None,
    *,
    sheets: Path | None = None,
) -> tuple[SeriesInfo, Generator[SweepEntry]]:
    """Validate series/files/override layout and load `decision_store.index`; return `(series, lazy entries)`."""
    requested = list(file_ids) if file_ids else []
    if len(set(requested)) != len(requested):
        msg = f"file id named twice: {requested}"
        raise workflow.Refused(msg)
    with db.snapshot(conn):
        series = _read(cfg, conn, series_id, requested)
    _check_override_layout(cfg, series)
    if not series.files:

        def _empty() -> Generator[SweepEntry]:
            yield from ()

        return series, _empty()
    with db.snapshot(conn):
        decisions = decision_store.Decisions.of_index(decision_store.index(conn), series.rules_key)
    work = config.abs_path(cfg["paths"]["scratch"]) / FOLDER / str(os.getpid())

    def _entries() -> Generator[SweepEntry]:
        try:
            for f in series.files:
                if workflow.unusable_here(f.library_path):
                    yield SweepEntry(f, unusable=True)
                    continue
                yield _sweep_file(cfg, series, f, decisions, (work / str(f.id), sheets))
        finally:
            shutil.rmtree(work, ignore_errors=True)

    return series, _entries()


def run(
    cfg: config.Config,
    conn: db.Connection,
    series_id: int,
    file_ids: Sequence[int] | None = None,
) -> list[str]:
    """Return `junk sweep` lines: 1 per listed file, then the total (`conn` is read-only)."""
    sheets = groups.scratch_folder(cfg, SHEETS)
    series, entries = open_sweep(cfg, conn, series_id, file_ids, sheets=sheets)
    if not series.files:
        entries.close()
        return ["files 0, with junk 0, busy 0, adopted 0, unreadable 0"]
    out: list[str] = []
    with_junk = unreadable = 0
    busy = sum(1 for f in series.files if f.busy)
    adopted = sum(1 for f in series.files if f.origin == "library")
    with contextlib.closing(entries):
        for entry in entries:
            line = format_entry(entry)
            if line is not None:
                out.append(line)
            with_junk += bool(entry.items)
            unreadable += entry.unreadable is not None
    total = f"files {len(series.files)}, with junk {with_junk}, busy {busy}, adopted {adopted}, unreadable {unreadable}"
    return [*out, total]


def _read(cfg: config.Config, conn: db.Connection, series_id: int, requested: Sequence[int]) -> SeriesInfo:
    row = conn.execute(
        """SELECT s.*, c.layout, c.page_aspect
        FROM series s LEFT JOIN series_conversion c ON c.series_id = s.id
        WHERE s.id = %s""",
        (series_id,),
    ).fetchone()
    if row is None:
        msg = f"no series {series_id}"
        raise workflow.Refused(msg)
    if not workflow.row_in_scope(cfg, row):
        msg = f"series {series_id} ({row['name']}) is out of scope"
        raise workflow.Refused(msg)
    if row["status"] != "ok":
        msg = f"series {series_id} ({row['name']}) is {row['status']}, not ok"
        raise workflow.Refused(msg)
    if not row["rules_key"]:
        msg = f"series {series_id} ({row['name']}) has no rules key yet"
        raise workflow.Refused(msg)
    if row["layout"] is None:
        msg = f"series {series_id} ({row['name']}) has no layout yet"
        raise workflow.Refused(msg)
    aspects = None if row["page_aspect"] is None else plan.read_page_aspect(series_id, row["page_aspect"])
    files = _read_files(conn, series_id, requested)
    return SeriesInfo(series_id, row["name"], row["layout"], decision_store.series_key(row), aspects, files)


def _read_files(conn: db.Connection, series_id: int, requested: Sequence[int]) -> list[SweepFile]:
    cols_sql = sql.SQL(", ").join(sql.SQL("f.{}").format(sql.Identifier(c)) for c in _FILE_COLS)
    busy_sql = rewrite.BUSY.format(p=sql.Identifier("f"))
    if not requested:
        rows = conn.execute(
            sql.SQL(
                "SELECT {cols}, {busy} AS busy "
                "FROM published_file f WHERE f.series_id = %s AND f.state = 'confirmed' ORDER BY f.id"
            ).format(cols=cols_sql, busy=busy_sql),
            (series_id,),
        ).fetchall()
        return [SweepFile(int(r["id"]), str(r["library_path"]), str(r["origin"]), bool(r["busy"])) for r in rows]
    rows = conn.execute(
        sql.SQL("SELECT {cols}, {busy} AS busy FROM published_file f WHERE f.id = ANY(%s)").format(
            cols=cols_sql, busy=busy_sql
        ),
        (list(requested),),
    ).fetchall()
    by_id = {int(r["id"]): r for r in rows}
    files: list[SweepFile] = []
    for fid in requested:
        r = by_id.get(fid)
        if r is None:
            msg = f"no published file {fid}"
            raise workflow.Refused(msg)
        if int(r["series_id"]) != series_id:
            msg = f"file {fid} is in series {r['series_id']}, not {series_id}"
            raise workflow.Refused(msg)
        if r["state"] != "confirmed":
            msg = f"file {fid} is {r['state']}, not confirmed"
            raise workflow.Refused(msg)
        files.append(SweepFile(int(r["id"]), str(r["library_path"]), str(r["origin"]), bool(r["busy"])))
    return files


def _read_cbz(cbz: Path) -> tuple[list[tuple[str, bytes, strip.Size]], str]:
    """Read and decode every page member of `cbz` inside `share_errors()`."""
    pages: list[tuple[str, bytes, strip.Size]] = []
    sha1s: list[str] = []
    with workflow.share_errors(), zipfile.ZipFile(cbz) as z:
        for name in archive.archive_pages(z.namelist()):
            data = z.read(name)
            sha1s.append(archive.sha1(data))
            im = images.open_flat(data)[0].convert("RGB")
            pages.append((name, data, im.size))
    return pages, archive.sha1s_digest(sha1s) or ""


def _write_extracted(pages: Sequence[tuple[str, bytes, strip.Size]], work: Path) -> list[Path]:
    """Write pre-read page bytes to local scratch `work` (never wrapped in `share_errors()`)."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    paths: list[Path] = []
    for i, (name, data, _size) in enumerate(pages):
        path = work / f"{i:04d}{Path(name).suffix.lower()}"
        path.write_bytes(data)
        paths.append(path)
    return paths


def _sweep_file(
    cfg: config.Config,
    series: SeriesInfo,
    file: SweepFile,
    decisions: decision_store.Decisions,
    folders: tuple[Path, Path | None],
) -> SweepEntry:
    file_work, sheets = folders
    try:
        cbz = config.to_local(cfg, file.library_path)
        with workflow.share_errors():
            if not errors.exists(cbz):
                return SweepEntry(file, unreadable=f"missing ({file.library_path})")
        raw_pages, digest = _read_cbz(cbz)
    except (config.PathError, errors.CommandError, *images.DECODE_ERRORS) as e:
        return SweepEntry(file, unreadable=str(e))
    if not raw_pages:
        return SweepEntry(file, unreadable="no pages")
    names = [name for name, _, _ in raw_pages]
    if not strip.content_indexes(names):
        return SweepEntry(file, unreadable="no content pages")
    sizes = [size for _, _, size in raw_pages]
    try:
        paths = _write_extracted(raw_pages, file_work)
        layout = "strip" if series.layout == "strip" else "pages"
        aspects = series.aspects if layout == "pages" else None
        seg = segment.segment_chapter(paths, names, sizes, layout=layout, aspects=aspects)
        search_tpls = list(decisions.search_templates().values())
        extras = propose_lookup.scan_page_extras(
            seg.cv,
            seg.units,
            search_tpls,
            propose_lookup.ScanExtrasOptions(next_id=runner.overlay_start_id(seg)),
        )
        scan_stub = runner.ScanChapterResult(
            seg=seg,
            extras=extras,
            evidence={},
            sightings=(),
            repeating=propose_lookup.RepeatingResult((), None, frozenset()),
            skipped_ocr_ids=frozenset(),
        )
        opts = runner.RunOptions(
            series_key=series.rules_key,
            chapter_id=None,
            content_digest=digest,
            decided_at="1970-01-01T00:00:00+00:00",
            words=_EMPTY_WORDS,
            series_aspects=aspects,
            ocr_fn=None,
            ocr_version=None,
            write_nothing=True,
            ml_score_fn=None,
        )
        res = runner.run_chapter(seg, decisions, opts, scan=scan_stub)
        if res.status == "needs_human" or res.reason is not None:
            return SweepEntry(file, problem=res.reason or "junk stage refused")
        ops = tuple(res.edit["ops"]) if res.edit is not None else ()
        judged = res.dossier.judged_units if res.dossier is not None else ()
        items = _format_ops(ops, judged, decisions)
        surviving = _surviving_paint(extras.placements, ops)
        skipped = _format_skipped_art(surviving)
        matched_sheets = _matches_sheets(sheets, file, paths, surviving)
        return SweepEntry(file, items=items, skipped=skipped, sheets=matched_sheets, ops=ops)
    finally:
        shutil.rmtree(file_work, ignore_errors=True)


def _cause_label(
    cause: edit.Cause | edit.MergeCause | edit.DivideCause,
    by_decision: Mapping[int, dossier_store.JudgedUnitDraft],
    decisions: decision_store.Decisions,
) -> str:
    if cause["kind"] == "cleanup":
        return f"cleanup {cause['reason']}"
    dec_id = cause["decision"]
    if dec_id is not None:
        unit = by_decision.get(dec_id)
        if unit is not None:
            return f"{unit.nature} #{unit.decision_id}, {unit.determiner}"
        row = decisions.row_by_id(dec_id)
        if row is not None:
            return f"{row.nature} #{row.id}, {row.determiner}"
        return f"decision #{dec_id}"
    if cause["rule"] is not None:
        return f"junk, {cause['rule']}"
    return f"unit {cause['unit']}"


def _format_ops(
    ops: Sequence[edit.EditOp],
    judged: Sequence[dossier_store.JudgedUnitDraft],
    decisions: decision_store.Decisions,
) -> tuple[str, ...]:
    junk_ops = [op for op in ops if op["op"] in ("remove_page", "remove_rows", "blank", "infill")]
    if not any(op["cause"]["kind"] == "unit" for op in junk_ops):
        return ()
    by_decision = {u.decision_id: u for u in judged if u.decision_id is not None}
    out: list[str] = []
    for op in junk_ops:
        who = _cause_label(op["cause"], by_decision, decisions)
        if op["op"] == "remove_page":
            out.append(f"page {op['page']} removed ({who})")
        elif op["op"] == "remove_rows":
            r0, r1 = op["rows"]
            out.append(f"page {op['page']} rows {r0}:{r1} removed ({who})")
        elif op["op"] == "blank":
            out.append(f"page {op['page']} blank box {','.join(map(str, op['box']))} ({who})")
        elif op["op"] == "infill":
            out.append(f"page {op['page']} infill box {','.join(map(str, op['box']))} ({who})")
    return tuple(out)


def _placement_survives(p: propose_lookup.Placement, ops: Sequence[edit.EditOp]) -> bool:
    page = p["page"]
    if any(op["op"] == "remove_page" and op["page"] == page for op in ops):
        return False
    y0, y1 = p["tight"][1], p["tight"][3]
    removed = sorted((op["rows"][0], op["rows"][1]) for op in ops if op["op"] == "remove_rows" and op["page"] == page)
    merged: list[tuple[int, int]] = []
    for r0, r1 in removed:
        if merged and r0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], r1))
        else:
            merged.append((r0, r1))
    return not any(r0 <= y0 and y1 <= r1 for r0, r1 in merged)


def _surviving_paint(
    placements: Sequence[propose_lookup.Placement], ops: Sequence[edit.EditOp]
) -> list[propose_lookup.Placement]:
    return [p for p in placements if p["tpl_kind"] == "paint" and _placement_survives(p, ops)]


def _format_skipped_art(placements: Sequence[propose_lookup.Placement]) -> tuple[str, ...]:
    return tuple(
        f"page {p['page']} {'shape' if p['shape'] else 'box'} skipped on art, ring {round(100 * p['ring_frac'])}%"
        f" (decision #{p['decision_id']})"
        for p in placements
        if p["ground"] == "art"
    )


def _placement_to_found(p: propose_lookup.Placement) -> badges.Found:
    return {
        "id": p["template_id"],
        "page": p["page"],
        "tight": list(p["tight"]),
        "box": list(p["box"]),
        "fill": list(p["fill"]),
        "ring_frac": p["ring_frac"],
        "shape": p["shape"],
        "mask": p["mask"],
        "flat": p["flat"],
    }


def _matches_sheets(
    sheets: Path | None,
    file: SweepFile,
    paths: Sequence[Path],
    paint: Sequence[propose_lookup.Placement],
) -> tuple[Path, ...]:
    if sheets is None or not paint:
        return ()
    hits = [_placement_to_found(p) for p in paint if p["ground"] != "art"]
    skipped = [_placement_to_found(p) for p in paint if p["ground"] == "art"]
    tiles: list[tuple[str, Image.Image]] = []
    for page in sorted({p["page"] for p in paint}):
        rgb = np.asarray(strip.open_page(paths[page]))
        tiles.extend(
            blank.page_tiles(
                f"page {page}",
                rgb,
                [h for h in hits if h["page"] == page],
                [s for s in skipped if s["page"] == page],
            )
        )
    out: list[Path] = []
    for idx, sheet_im in enumerate(blank.matches_sheets(tiles), 1):
        suffix = "" if idx == 1 else f"-{idx}"
        path = sheets / f"file-{file.id}-matches{suffix}.png"
        sheet_im.save(path)
        out.append(path)
    return tuple(out)


def _format_line(file: SweepFile, body: str, *, unusable: bool = False) -> str:
    marks = [
        *(["busy"] if file.busy else []),
        *(["adopted"] if file.origin == "library" else []),
        *(["unusable"] if unusable else []),
    ]
    tag = f" [{', '.join(marks)}]" if marks else ""
    return f"file {file.id} {file.library_path}{tag}: {body}"
