"""`junk sweep` (SPEC "Junk decisions", decision commands): read-only sweep of a series' published files.

Scans the confirmed published files of 1 series (or a `--file` subset) against today's junk decisions without OCR,
writing nothing and queuing nothing. 1 short snapshot reads and validates the series, its layout, its stored page
aspect and its confirmed files; the series' naming override layout is checked outside the snapshot, then `store.index`
is read once (skipped when the series has no files), all before any share/CBZ read.

Page-layout files are extracted to `<paths.scratch>/junk-sweep/<pid>/<file id>/` (removed after each file) and judged
through `chapter_scan.scan_pages` (no OCR or CLIP) and `page_units.decide(..., words=None)`; each dropped page and
cropped band is attributed to its deciding row (white ends are omitted, `DROPS_EVERY_PAGE` is listed as a problem).
Strip-layout files are scanned in memory over edge slices (`strip_cut.read_strip(..., require_comicinfo=False)`,
`strip_cut.scan_edges`) and matched through `strip_units.match_blocks` (junk rows only) with
`strip_units.kept_problem` checked over settled removals. Both layouts are searched for the series' badges
(`badges.search_pages` through the page scan, `badges.search_strip` over a strip's extracted pages, only when the series
has a badge decision); each match the edit leaves is a blank (`legacy_types.Blank`). Cut chains, tail pieces and logos
are not swept.
"""

import contextlib
import os
import shutil
import zipfile
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from manga_pipeline import (
    archive,
    config,
    db,
    errors,
    images,
    page_removal,
    rewrite,
    strip,
    strip_cut,
    volumes,
    workflow,
)
from manga_pipeline.convert import plan
from manga_pipeline.db import sql
from manga_pipeline.junk import anchored as an
from manga_pipeline.junk import (
    badges,
    band_cut,
    blank,
    chapter_scan,
    groups,
    legacy_types,
    logo_units,
    page_units,
    store,
    strip_units,
)

if TYPE_CHECKING:
    from PIL import Image

FOLDER = "junk-sweep"  # below paths.scratch: each run's folder, <pid>
SHEETS = "junk-sweep-sheets"  # below paths.scratch: `junk sweep`'s matches sheets, <pid> (groups.scratch_folder)
NOT_SWEPT = "not swept: cut chains, tail pieces, logos"
MatchedUnit = strip_cut.MatchedUnit
type BadgeRows = dict[str, tuple[db.Row, badges.Badge]]  # the series' active badge decisions by badge id
_FILE_COLS = tuple(dict.fromkeys(("id", "series_id", "origin", "state", *page_removal.UNCHANGED)))


class SweepFile(NamedTuple):
    """1 confirmed published file as the sweep's snapshot read it, with its `UNCHANGED` row snapshot."""

    id: int
    library_path: str
    origin: str
    busy: bool
    row: db.Row


class SeriesInfo(NamedTuple):
    """1 series as the sweep's snapshot read it: id, name, Kavita id, layout, rules key, aspects and files."""

    id: int
    name: str
    kavita_series_id: int | None
    layout: str
    rules_key: str
    aspects: list[float] | None
    files: list[SweepFile]


class SweepEntry(NamedTuple):
    """Structured outcome of sweeping 1 file, carrying both display strings and exact edit payloads."""

    file: SweepFile
    unusable: bool = False
    unreadable: str | None = None
    problem: str | None = None
    items: tuple[str, ...] = ()
    drop_pages: tuple[int, ...] = ()
    band_crops: tuple[tuple[int, images.Box], ...] = ()
    cut_ranges: tuple[strip.Rows, ...] = ()
    matched_units: tuple[MatchedUnit, ...] = ()
    blanks: tuple[legacy_types.Blank, ...] = ()
    skipped: tuple[str, ...] = ()  # its badge matches skipped on art, listed apart: no junk, nothing to queue
    sheet: Path | None = None  # its badge matches' sheet (blank.matches_sheet), when sheets were asked for


def _decider(decisions: store.Decisions) -> store.DecideUnit:
    """Return a memoized `DecideUnit` over `decisions` in memory."""
    memo: dict[tuple[str, str], db.Row | None] = {}

    def decide_unit(kind: str, text: str) -> db.Row | None:
        if (kind, text) not in memo:
            memo[kind, text] = decisions.decide(kind, store.parse_key(kind, text))
        return memo[kind, text]

    return decide_unit


def format_entry(entry: SweepEntry) -> str | None:
    """Format 1 `SweepEntry` as a 4a output line, or `None` when the file is clean."""
    if entry.unusable:
        return _format_line(entry.file, "cannot be opened on this machine", unusable=True)
    if entry.unreadable is not None:
        return _format_line(entry.file, f"unreadable: {entry.unreadable}")
    if entry.problem is not None:
        return _format_line(entry.file, f"problem: {entry.problem}")
    if entry.items or entry.skipped:
        sheet = [] if entry.sheet is None else [f"matches sheet {entry.sheet}"]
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


class SweepOptions(NamedTuple):
    """open_sweep's options: refuse a series Kavita does not hold; where matches sheets go (None for none)."""

    require_kavita: bool = False
    sheets: Path | None = None


def open_sweep(
    cfg: config.Config,
    conn: db.Connection,
    series_id: int,
    file_ids: Sequence[int] | None = None,
    opts: SweepOptions | None = None,
) -> tuple[SeriesInfo, Generator[SweepEntry]]:
    """Validate series/files/override layout and load `store.index` synchronously; return `(series, lazy entries)`.

    Runs its DB read inside `db.snapshot(conn)` (repeatable-read read-only without taking `WRITE_LOCK`), skips
    `store.index` when the series has no files, and returns a generator yielding 1 `SweepEntry` per file lazily
    (cleaning `<paths.scratch>/junk-sweep/<pid>/` in `finally`). sheets: where each file's badge matches sheet is
    written (blank.matches_sheet), None for none.
    """
    options = opts or SweepOptions()
    requested = list(file_ids) if file_ids else []
    if len(set(requested)) != len(requested):
        msg = f"file id named twice: {requested}"
        raise workflow.Refused(msg)
    with db.snapshot(conn):
        series = _read(cfg, conn, series_id, requested, require_kavita=options.require_kavita)
    _check_override_layout(cfg, series)
    if not series.files:

        def _empty() -> Generator[SweepEntry]:
            yield from ()

        return series, _empty()
    decisions = store.Decisions.of_rows(store.index(conn), series.rules_key, [])
    decide_unit = _decider(decisions)
    badge_rows = decisions.badges()
    work = config.abs_path(cfg["paths"]["scratch"]) / FOLDER / str(os.getpid())

    def _entries() -> Generator[SweepEntry]:
        try:
            for f in series.files:
                if workflow.unusable_here(f.library_path):
                    yield SweepEntry(f, unusable=True)
                    continue
                yield _sweep_file(cfg, series, f, (decide_unit, badge_rows), (work / str(f.id), options.sheets))
        finally:
            shutil.rmtree(work, ignore_errors=True)

    return series, _entries()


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
    sheets = groups.scratch_folder(cfg, SHEETS)
    series, entries = open_sweep(cfg, conn, series_id, file_ids, SweepOptions(sheets=sheets))
    if not series.files:
        entries.close()
        return [f"files 0, with junk 0, busy 0, adopted 0, unreadable 0; {NOT_SWEPT}"]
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
    total = (
        f"files {len(series.files)}, with junk {with_junk}, busy {busy}, adopted {adopted},"
        f" unreadable {unreadable}; {NOT_SWEPT}"
    )
    return [*out, total]


def _read(
    cfg: config.Config,
    conn: db.Connection,
    series_id: int,
    requested: Sequence[int],
    *,
    require_kavita: bool = False,
) -> SeriesInfo:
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
    if require_kavita and row["kavita_series_id"] is None:
        msg = f"series {series_id} ({row['name']}) is not in Kavita"
        raise workflow.Refused(msg)
    aspects = None if row["page_aspect"] is None else plan.read_page_aspect(series_id, row["page_aspect"])
    files = _read_files(conn, series_id, requested)
    return SeriesInfo(
        series_id, row["name"], row["kavita_series_id"], row["layout"], store.series_key(row), aspects, files
    )


def _read_files(conn: db.Connection, series_id: int, requested: Sequence[int]) -> list[SweepFile]:
    """Read all confirmed files of `series_id`, or validate and return the requested `--file` subset."""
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
        return [SweepFile(r["id"], r["library_path"], r["origin"], bool(r["busy"]), r) for r in rows]
    rows = conn.execute(
        sql.SQL("SELECT {cols}, {busy} AS busy FROM published_file f WHERE f.id = ANY(%s)").format(
            cols=cols_sql, busy=busy_sql
        ),
        (list(requested),),
    ).fetchall()
    by_id = {r["id"]: r for r in rows}
    files: list[SweepFile] = []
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
        files.append(SweepFile(r["id"], r["library_path"], r["origin"], bool(r["busy"]), r))
    return files


def _sweep_file(
    cfg: config.Config,
    series: SeriesInfo,
    file: SweepFile,
    judges: tuple[store.DecideUnit, BadgeRows],
    folders: tuple[Path, Path | None],
) -> SweepEntry:
    """Dispatch 1 readable file by series layout, cleaning its scratch folder when done.

    folders: its scratch folder, and where its matches sheet goes (None for none).
    """
    decide_unit, badge_rows = judges
    file_work, _ = folders
    try:
        if series.layout == "strip":
            return _sweep_strip(cfg, file, (decide_unit, badge_rows), folders)
        return _sweep_pages(cfg, file, series.aspects, judges, folders)
    finally:
        shutil.rmtree(file_work, ignore_errors=True)


def _sweep_pages(
    cfg: config.Config,
    file: SweepFile,
    stored_aspects: list[float] | None,
    judges: tuple[store.DecideUnit, BadgeRows],
    folders: tuple[Path, Path | None],
) -> SweepEntry:
    """Extract, scan, decide and attribute 1 page-layout file without OCR or word lists."""
    decide_unit, badge_rows = judges
    file_work, sheets = folders
    try:
        cbz = config.to_local(cfg, file.library_path)
        with workflow.share_errors():
            if not errors.exists(cbz):
                return SweepEntry(file, unreadable=f"missing ({file.library_path})")
        names, content, decoded = _read_page_cbz(cbz)
    except band_cut.DECODE_ERRORS as e:
        return SweepEntry(file, unreadable=str(e))
    if not content:
        return SweepEntry(file, unreadable="no content pages")
    extracted, uniform = _write_extracted(names, decoded, file_work)
    aspects = (
        stored_aspects
        if stored_aspects is not None
        else (strip.page_aspect([[extracted.sizes[i] for i in content]]) or [])
    )
    sc = chapter_scan.scan_pages(extracted, uniform, aspects, {i: b for i, (_, b) in badge_rows.items()})
    decided = page_units.decide(sc, decide_unit, words=None)
    if decided["kept_problem"] is not None:
        return SweepEntry(file, problem=decided["kept_problem"])
    if sc["split"] is True:
        hits, skipped = sc["badges"], sc["badge_skipped"]
        blank_items, skip_items, blanks = _blank_items(hits, skipped, badge_rows)
        sheet = _matches_sheet(sheets, file, extracted.paths, (hits, skipped))
        return SweepEntry(file, items=blank_items, blanks=blanks, skipped=skip_items, sheet=sheet)
    survives = logo_units.page_survives(decided["edit"])
    hits = [h for h in sc["badges"] if survives(h)]
    skipped = [h for h in sc["badge_skipped"] if survives(h)]
    blank_items, skip_items, blanks = _blank_items(hits, skipped, badge_rows)
    sheet = _matches_sheet(sheets, file, extracted.paths, (hits, skipped))
    items, drop_pages, band_crops = _page_items(sc, decided["edit"], decide_unit)
    return SweepEntry(
        file,
        items=(*items, *blank_items),
        drop_pages=drop_pages,
        band_crops=band_crops,
        blanks=blanks,
        skipped=skip_items,
        sheet=sheet,
    )


def _blank_items(
    hits: Sequence[badges.Found], skipped: Sequence[badges.Found], badge_rows: BadgeRows
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[legacy_types.Blank, ...]]:
    """Return each badge match's line, naming its decision, each skipped match's, and the blanks."""
    items = tuple(
        f"page {h['page']} badge blank box {','.join(map(str, h['box']))}"
        f" ({_describe('badge', badge_rows[h['id']][0])})"
        for h in hits
    )
    skip_items = tuple(
        f"page {h['page']} {'shape' if h['shape'] else 'box'} skipped on art, ring {round(100 * h['ring_frac'])}%"
        f" ({_describe('badge', badge_rows[h['id']][0])})"
        for h in skipped
    )
    return items, skip_items, tuple(chapter_scan.badge_blanks(hits))


def _matches_sheet(
    sheets: Path | None,
    file: SweepFile,
    paths: Sequence[Path],
    found: tuple[Sequence[badges.Found], Sequence[badges.Found]],
) -> Path | None:
    """Write a file's badge matches sheet (blank.matches_sheet) into `sheets` from its extracted pages; return it.

    None when no sheet was asked for or the file has no match.
    """
    hits, skipped = found
    if sheets is None or not (hits or skipped):
        return None
    tiles: list[tuple[str, Image.Image]] = []
    for page in sorted({h["page"] for h in (*hits, *skipped)}):
        rgb = np.asarray(strip.open_page(paths[page]))  # a local scratch page
        tiles.extend(
            blank.page_tiles(
                f"page {page}",
                rgb,
                [h for h in hits if h["page"] == page],
                [h for h in skipped if h["page"] == page],
            )
        )
    path = sheets / f"file-{file.id}-matches.png"
    blank.matches_sheet(tiles).save(path)
    return path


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
    edit: legacy_types.PageLayoutEdit,
    decide_unit: store.DecideUnit,
) -> tuple[tuple[str, ...], tuple[int, ...], tuple[tuple[int, images.Box], ...]]:
    """Attribute each dropped page and each cropped band in `edit` to its deciding junk row; return edit payloads."""
    edges = {u["page"]: u for u in sc["edges"]}
    found: list[tuple[int, int, str]] = []
    drop_pages: list[int] = []
    for p in edit["drop_pages"]:
        unit = edges.get(p)
        if unit is None:
            continue
        row = page_units.page_decision(unit, decide_unit)
        if row is not None and row["verdict"] == "junk":
            drop_pages.append(p)
            found.append((p, 0, f"page {p} ({_describe(row['kind'], row)})"))
    band_crops: list[tuple[int, images.Box]] = []
    for crop in edit["bands"]:
        p = crop["page"]
        page_bands: list[tuple[int, str]] = []
        for order, b in enumerate(sc["bands"].get(str(p), ()), start=1):
            if store.unsignable("band", b["sig"]):
                continue
            row = decide_unit("band", b["sig"])
            if row is not None and row["verdict"] == "junk":
                y0, y1 = b["box"][1], b["box"][3]
                page_bands.append((order, f"page {p} {b['where']} band rows {y0}:{y1} ({_describe('band', row)})"))
        if page_bands:
            band_crops.append((p, images.as_box(crop["box"])))
            for order, text in page_bands:
                found.append((p, order, text))
    found.sort()
    return tuple(text for _, _, text in found), tuple(drop_pages), tuple(band_crops)


def _enclosing_block(
    m: strip_units.Matched[tuple[str, db.Row]],
    blocks: Sequence[strip_units.EdgeBlock],
) -> strip.Rows:
    """Return the enclosing edge block's `(start, end)` for `m`, or `(m['start'], m['end'])` for a short block."""
    s, e = m["start"], m["end"]
    for b in blocks:
        if b["start"] <= s and e <= b["end"]:
            return b["start"], b["end"]
    return s, e


def _strip_badges(cbz: Path, badge_rows: BadgeRows, work: Path) -> tuple[badges.StripSearch, list[Path]]:
    """Search a strip file's content pages, extracted to `work`, for the series' badges; return it and the pages.

    No badge to search: nothing is extracted and nothing found.
    """
    if not badge_rows:
        return badges.StripSearch([], []), []
    names, _, decoded = _read_page_cbz(cbz)
    extracted, _ = _write_extracted(names, decoded, work)
    found = badges.search_strip(
        extracted.paths, extracted.names, extracted.sizes, {i: b for i, (_, b) in badge_rows.items()}
    )
    return found, extracted.paths


def _sweep_strip(
    cfg: config.Config,
    file: SweepFile,
    judges: tuple[store.DecideUnit, BadgeRows],
    folders: tuple[Path, Path | None],
) -> SweepEntry:
    """Scan a strip-layout file's edge slices in memory, match edge/short blocks and probes, and find its badges."""
    decide_unit, badge_rows = judges
    work, sheets = folders
    try:
        cbz = config.to_local(cfg, file.library_path)
        with workflow.share_errors():
            laid = strip_cut.read_strip(cbz, require_comicinfo=False)
            sc = strip_cut.scan_edges(cbz, laid)
        searched, paths = _strip_badges(cbz, badge_rows, work)
    except (errors.CommandError, config.PathError, *band_cut.DECODE_ERRORS) as e:
        return SweepEntry(file, unreadable=str(e))

    def approve(kind: str, sig: str) -> tuple[str, db.Row] | None:
        row = decide_unit(kind, sig)
        return (kind, row) if row is not None and row["verdict"] == "junk" else None

    found, _ = strip_units.match_blocks(sc["blocks"], approve, sc["short"])
    if not found:
        hits, skipped = searched
        blank_items, skip_items, blanks = _blank_items(hits, skipped, badge_rows)
        sheet = _matches_sheet(sheets, file, paths, (hits, skipped))
        return SweepEntry(file, items=blank_items, blanks=blanks, skipped=skip_items, sheet=sheet)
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
        return SweepEntry(file, problem=problem)
    cut_ranges = tuple(an.merged([(r["start"], r["end"]) for r in final]))
    ordered = sorted(found, key=lambda m: (m["start"], m["end"]))
    matched_units = tuple(
        MatchedUnit(m["start"], m["end"], *_enclosing_block(m, sc["blocks"])) for m in ordered if m["why"] == "match"
    )
    survives = logo_units.strip_survives(final)
    hits = [h for h in searched.found if survives(h)]
    skipped = [h for h in searched.skipped if survives(h)]
    blank_items, skip_items, blanks = _blank_items(hits, skipped, badge_rows)
    return SweepEntry(
        file,
        items=(*_strip_items(found), *blank_items),
        cut_ranges=cut_ranges,
        matched_units=matched_units,
        blanks=blanks,
        skipped=skip_items,
        sheet=_matches_sheet(sheets, file, paths, (hits, skipped)),
    )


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


def _format_line(file: SweepFile, body: str, *, unusable: bool = False) -> str:
    """Format 1 output line with optional status markers (`busy`, `adopted`, `unusable`)."""
    marks = [
        *(["busy"] if file.busy else []),
        *(["adopted"] if file.origin == "library" else []),
        *(["unusable"] if unusable else []),
    ]
    tag = f" [{', '.join(marks)}]" if marks else ""
    return f"file {file.id} {file.library_path}{tag}: {body}"
