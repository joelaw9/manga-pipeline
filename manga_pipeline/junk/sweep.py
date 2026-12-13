"""`junk sweep` (SPEC "Junk decisions", decision commands): read-only sweep of a series' published files.

Scans the confirmed published files of 1 series (or a `--file` subset) against today's junk decisions without OCR,
writing nothing and queuing nothing. 1 short snapshot reads and validates the series, its layout, its stored page
aspect and its confirmed files; the series' naming override layout is checked outside the snapshot, then `store.index`
is read once (skipped when the series has no files), all before any share/CBZ read.

Page-layout files are extracted to `<paths.scratch>/junk-sweep/<pid>/<file id>/` (removed after each file) and judged
through `chapter_scan.scan_pages(..., ocr_bands=None)` and `page_units.decide(..., words=None)`; each dropped page and
cropped band is attributed to its deciding row (white ends are omitted, `DROPS_EVERY_PAGE` is listed as a problem).
Strip-layout files are scanned in memory over edge slices (`strip_cut.read_strip(..., require_comicinfo=False)`,
`strip_cut.scan_edges`) and matched through `strip_units.match_blocks` (junk rows only) with
`strip_units.kept_problem` checked over settled removals. Cut chains, tail pieces and logos are not swept.
"""

import os
import shutil
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from manga_pipeline import archive, config, db, errors, images, rewrite, strip, strip_cut, volumes, workflow
from manga_pipeline.convert import plan
from manga_pipeline.db import sql
from manga_pipeline.junk import anchored as an
from manga_pipeline.junk import band_cut, chapter_scan, page_units, store, strip_units

FOLDER = "junk-sweep"  # below paths.scratch: each run's folder, <pid>
NOT_SWEPT = "not swept: cut chains, tail pieces, logos"


class _File(NamedTuple):
    """1 confirmed published file as the sweep's snapshot read it."""

    id: int
    library_path: str
    origin: str
    busy: bool


class _Series(NamedTuple):
    """1 series as the sweep's snapshot read it: id, name, layout, rules key, stored aspects and confirmed files."""

    id: int
    name: str
    layout: str
    rules_key: str
    aspects: list[float] | None
    files: list[_File]


class _FileOutcome(NamedTuple):
    """Outcome of sweeping 1 readable file: removable junk items, a kept problem, or an unreadable error."""

    items: tuple[str, ...] = ()
    problem: str | None = None
    unreadable: str | None = None


def _decider(idx: store.Index, series_key: str) -> store.DecideUnit:
    """Return a memoized `DecideUnit` over `idx` for `series_key` in memory."""
    decisions = store.Decisions.of_rows(idx, series_key, [])
    memo: dict[tuple[str, str], db.Row | None] = {}

    def decide_unit(kind: str, text: str) -> db.Row | None:
        if (kind, text) not in memo:
            memo[kind, text] = decisions.decide(kind, store.parse_key(kind, text))
        return memo[kind, text]

    return decide_unit


def _file_line(
    cfg: config.Config,
    series: _Series,
    file: _File,
    decide_unit: store.DecideUnit,
    file_work: Path,
) -> tuple[str | None, bool, bool]:
    """Sweep 1 file; return (output line or None, has_junk, is_unreadable).

    An unusable path is listed with `[unusable]` without opening and is not counted in `unreadable`.
    """
    if workflow.unusable_here(file.library_path):
        return _format_line(file, "cannot be opened on this machine", unusable=True), False, False
    outcome = _sweep_file(cfg, series, file, decide_unit, file_work)
    if outcome.unreadable is not None:
        return _format_line(file, f"unreadable: {outcome.unreadable}"), False, True
    if outcome.problem is not None:
        return _format_line(file, f"problem: {outcome.problem}"), False, False
    if outcome.items:
        return _format_line(file, "; ".join(outcome.items)), True, False
    return None, False, False


def _check_override_layout(cfg: config.Config, series: _Series) -> None:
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


def run(
    cfg: config.Config,
    conn: db.Connection,
    series_id: int,
    file_ids: Sequence[int] | None = None,
) -> list[str]:
    """Return `junk sweep`'s lines: 1 per listed file, then the total. conn: a read-only connection (db.read_only).

    workflow.Refused (exit 2) for an invalid series, override-layout mismatch or `--file` selection;
    errors.Unreachable when the share drops.
    """
    requested = list(file_ids) if file_ids else []
    if len(set(requested)) != len(requested):
        msg = f"file id named twice: {requested}"
        raise workflow.Refused(msg)
    with conn.transaction():
        series = _read(cfg, conn, series_id, requested)
    _check_override_layout(cfg, series)
    if not series.files:
        return [f"files 0, with junk 0, busy 0, adopted 0, unreadable 0; {NOT_SWEPT}"]
    decide_unit = _decider(store.index(conn), series.rules_key)
    work = config.abs_path(cfg["paths"]["scratch"]) / FOLDER / str(os.getpid())
    out: list[str] = []
    with_junk = unreadable = 0
    busy = sum(1 for f in series.files if f.busy)
    adopted = sum(1 for f in series.files if f.origin == "library")
    try:
        for f in series.files:
            line, is_junk, is_unreadable = _file_line(cfg, series, f, decide_unit, work / str(f.id))
            if line is not None:
                out.append(line)
            with_junk += is_junk
            unreadable += is_unreadable
    finally:
        shutil.rmtree(work, ignore_errors=True)
    total = (
        f"files {len(series.files)}, with junk {with_junk}, busy {busy}, adopted {adopted},"
        f" unreadable {unreadable}; {NOT_SWEPT}"
    )
    return [*out, total]


def _read(cfg: config.Config, conn: db.Connection, series_id: int, requested: Sequence[int]) -> _Series:
    """Read and validate the series, its layout/page_aspect, and its confirmed files inside the caller's snapshot."""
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
    return _Series(series_id, row["name"], row["layout"], store.series_key(row), aspects, files)


def _read_files(conn: db.Connection, series_id: int, requested: Sequence[int]) -> list[_File]:
    """Read all confirmed files of `series_id`, or validate and return the requested `--file` subset."""
    busy_sql = rewrite.BUSY.format(p=sql.Identifier("f"))
    if not requested:
        rows = conn.execute(
            sql.SQL(
                "SELECT f.id, f.library_path, f.origin, {busy} AS busy "
                "FROM published_file f WHERE f.series_id = %s AND f.state = 'confirmed' ORDER BY f.id"
            ).format(busy=busy_sql),
            (series_id,),
        ).fetchall()
        return [_File(r["id"], r["library_path"], r["origin"], bool(r["busy"])) for r in rows]
    rows = conn.execute(
        sql.SQL(
            "SELECT f.id, f.series_id, f.library_path, f.origin, f.state, {busy} AS busy "
            "FROM published_file f WHERE f.id = ANY(%s)"
        ).format(busy=busy_sql),
        (list(requested),),
    ).fetchall()
    by_id = {r["id"]: r for r in rows}
    files: list[_File] = []
    for fid in requested:
        r = by_id.get(fid)
        if r is None:
            msg = f"no published file {fid}"
            raise workflow.Refused(msg)
        if r["series_id"] != series_id:
            msg = f"file {fid} is in series {r['series_id']}, not {series_id}"
            raise workflow.Refused(msg)
        if r["state"] != "confirmed":
            msg = f"file {fid} is {r['state']}, not confirmed"
            raise workflow.Refused(msg)
        files.append(_File(r["id"], r["library_path"], r["origin"], bool(r["busy"])))
    return files


def _sweep_file(
    cfg: config.Config,
    series: _Series,
    file: _File,
    decide_unit: store.DecideUnit,
    file_work: Path,
) -> _FileOutcome:
    """Dispatch 1 readable file by series layout, cleaning its scratch folder when done."""
    if series.layout == "strip":
        return _sweep_strip(cfg, file, decide_unit)
    try:
        return _sweep_pages(cfg, file, series.aspects, decide_unit, file_work)
    finally:
        shutil.rmtree(file_work, ignore_errors=True)


def _sweep_pages(
    cfg: config.Config,
    file: _File,
    stored_aspects: list[float] | None,
    decide_unit: store.DecideUnit,
    file_work: Path,
) -> _FileOutcome:
    """Extract, scan, decide and attribute 1 page-layout file without OCR or word lists."""
    try:
        cbz = config.to_local(cfg, file.library_path)
        with workflow.share_errors():
            if not errors.exists(cbz):
                return _FileOutcome(unreadable=f"missing ({file.library_path})")
        names, content, decoded = _read_page_cbz(cbz)
    except band_cut.DECODE_ERRORS as e:
        return _FileOutcome(unreadable=str(e))
    if not content:
        return _FileOutcome(unreadable="no content pages")
    extracted, uniform = _write_extracted(names, decoded, file_work)
    aspects = (
        stored_aspects
        if stored_aspects is not None
        else (strip.page_aspect([[extracted.sizes[i] for i in content]]) or [])
    )
    sc = chapter_scan.scan_pages(extracted, uniform, aspects, offers=None, ocr_bands=None)
    decided = page_units.decide(sc, decide_unit, words=None)
    if decided["kept_problem"] is not None:
        return _FileOutcome(problem=decided["kept_problem"])
    if sc["split"] is True:
        return _FileOutcome()
    return _FileOutcome(items=_page_items(sc, decided["edit"], decide_unit))


def _read_page_cbz(cbz: Path) -> tuple[list[str], list[int], list[tuple[bytes, strip.Size, bool] | None]]:
    """Read a page CBZ's archive names, content indexes, and decoded (bytes, size, uniform) per content page."""
    with workflow.share_errors(), zipfile.ZipFile(cbz) as z:
        names = archive.archive_pages(z.namelist())
        content = strip.content_indexes(names)
        content_set = set(content)
        decoded: list[tuple[bytes, strip.Size, bool] | None] = []
        for i, name in enumerate(names):
            if i not in content_set:
                decoded.append(None)
                continue
            data = z.read(name)
            rgb = images.open_flat(data)[0].convert("RGB")
            decoded.append((data, rgb.size, images.is_uniform(rgb)))
    return names, content, decoded


def _write_extracted(
    names: Sequence[str],
    decoded: Sequence[tuple[bytes, strip.Size, bool] | None],
    work: Path,
) -> tuple[chapter_scan.Extracted, list[bool]]:
    """Write pre-read content pages to local scratch `work`; return (Extracted, uniform)."""
    with workflow.share_errors():
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        paths: list[Path] = []
        sizes: list[strip.Size] = []
        uniform: list[bool] = []
        for i, (name, entry) in enumerate(zip(names, decoded, strict=True)):
            path = work / f"{i:04d}{Path(name).suffix.lower()}"
            paths.append(path)
            if entry is None:
                sizes.append((0, 0))
                uniform.append(True)
                continue
            data, size, is_uniform = entry
            path.write_bytes(data)
            sizes.append(size)
            uniform.append(is_uniform)
    return chapter_scan.Extracted(paths, list(names), sizes), uniform


def _page_items(
    sc: page_units.PageScan,
    edit: plan.PageLayoutEdit,
    decide_unit: store.DecideUnit,
) -> tuple[str, ...]:
    """Attribute each dropped page and each cropped band in `edit` to its deciding junk row."""
    edges = {u["page"]: u for u in sc["edges"]}
    found: list[tuple[int, int, str]] = []
    for p in edit["drop_pages"]:
        unit = edges.get(p)
        if unit is None:
            continue
        row = page_units.page_decision(unit, decide_unit)
        if row is not None and row["verdict"] == "junk":
            found.append((p, 0, f"page {p} ({_describe(row['kind'], row)})"))
    for crop in edit["bands"]:
        p = crop["page"]
        for order, b in enumerate(sc["bands"].get(str(p), ()), start=1):
            if store.unsignable("band", b["sig"]):
                continue
            row = decide_unit("band", b["sig"])
            if row is not None and row["verdict"] == "junk":
                y0, y1 = b["box"][1], b["box"][3]
                found.append((p, order, f"page {p} {b['where']} band rows {y0}:{y1} ({_describe('band', row)})"))
    found.sort()
    return tuple(text for _, _, text in found)


def _sweep_strip(cfg: config.Config, file: _File, decide_unit: store.DecideUnit) -> _FileOutcome:
    """Scan a strip-layout file's edge slices in memory and match edge/short blocks and probes."""
    try:
        cbz = config.to_local(cfg, file.library_path)
        with workflow.share_errors():
            laid = strip_cut.read_strip(cbz, require_comicinfo=False)
            sc = strip_cut.scan_edges(cbz, laid)
    except (errors.CommandError, config.PathError, OSError) as e:
        return _FileOutcome(unreadable=str(e))

    def approve(kind: str, sig: str) -> tuple[str, db.Row] | None:
        row = decide_unit(kind, sig)
        return (kind, row) if row is not None and row["verdict"] == "junk" else None

    found, _ = strip_units.match_blocks(sc["blocks"], approve, sc["short"])
    if not found:
        return _FileOutcome()
    ranges: list[strip_units.Range] = [
        {
            "start": m["start"],
            "end": m["end"],
            "where": m["where"],
            "decision": m["decision"][1]["id"],
            "why": m["why"],
            "sig": m["sig"],
        }
        for m in found
    ]
    layout = an.Layout(sc["height"], sc["width"], sc["spans"], sc["gaps"])
    final = strip_units.settle(layout, ranges, strip_units.gutter(layout.width))
    problem = strip_units.kept_problem(layout, final) if final else None
    if problem is not None:
        return _FileOutcome(problem=problem)
    return _FileOutcome(items=_strip_items(found))


def _strip_items(found: Sequence[strip_units.Matched[tuple[str, db.Row]]]) -> tuple[str, ...]:
    """Format matched strip blocks/probes in row order, naming probe units and each deciding row's kind."""
    ordered = sorted(found, key=lambda m: (m["start"], m["end"]))
    out: list[str] = []
    for m in ordered:
        unit_kind, row = m["decision"]
        prefix = f"probe rows {m['start']}:{m['end']}" if unit_kind == "probe" else f"rows {m['start']}:{m['end']}"
        out.append(f"{prefix} ({_describe(row['kind'], row)})")
    return tuple(out)


def _describe(row_kind: str, row: db.Row) -> str:
    """Return a deciding junk row's wording: stored row or cross-series agreement."""
    agreed = store.agreeing(row)
    if agreed:
        ids = ", ".join(f"#{i}" for i in agreed)
        return f"{row_kind} junk, agreement of {ids}"
    scope = "global" if row["series_key"] == store.GLOBAL else "series"
    return f"{row_kind} junk #{row['id']}, {row['decider']}, {scope}"


def _format_line(file: _File, body: str, *, unusable: bool = False) -> str:
    """Format 1 output line with optional status markers (`busy`, `adopted`, `unusable`)."""
    marks = [
        *(["busy"] if file.busy else []),
        *(["adopted"] if file.origin == "library" else []),
        *(["unusable"] if unusable else []),
    ]
    tag = f" [{', '.join(marks)}]" if marks else ""
    return f"file {file.id} {file.library_path}{tag}: {body}"
