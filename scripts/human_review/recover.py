"""Recovery of a unit's images from a chapter file (plan human-review, Plan B, step 1b).

A unit whose decision kept no images is found again in a chapter that shows it: the edits citing it (the download and
its published original, with the rows the edit removed) first, then the unit's sample chapters (refresh.Stats) through
their published files (a keep: the library file, then the original; a junk: the original only, the library file had
it removed), at most MAX_SOURCES files that exist. A strip chapter's unit is the edit's rows when their render matches
the unit's key (a cut, which has no key: the rows alone), else the edge scan's block, join or short block matching it;
a page chapter's is the edge page, frame or band matching it, else any content page matching it. On request, when no
file holds it, Suwayomi's reader serves sample chapters of the sample series' manga (nothing downloaded).

Written to <paths.review>/recovered/<unit id>/ whole (built beside it, then swapped in): unit.png and context.png
(candidates.fit), info.json (candidates.decided_info: OCR text read on the cpu and the unit's position) and
meta.json (where it came from; eligible_for_decided: a kind backfill may copy into decided/, a decider not ml).
Reads the database in 1 short snapshot, closed before any share read; 1 recovery per unit at a time.
"""

import json
import os
import shutil
import tempfile
import threading
import zipfile
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import NamedTuple, TypedDict

from PIL import Image

from manga_pipeline import archive, config, db, errors, images, strip, strip_cut
from manga_pipeline.clients import http, suwayomi
from manga_pipeline.convert import plan
from manga_pipeline.junk import candidates, chapter_scan, frames, ocr, page_units, store, strip_units
from manga_pipeline.stages import junk as junk_stage
from scripts.human_review import refresh

MAX_SOURCES = 5  # chapter files tried per unit
CITED_MAX = 12  # edit citations read per unit
HINT_SERIES = 3  # sample series whose manga Suwayomi's reader is asked for
DEVICE = "cpu"  # never the LXC's GPU, which process uses (plan B, Opus m7)
STRIP_KINDS = ("block", "probe", "piece", "cut")
ELIGIBLE = ("block", "probe", "band", "page", "piece")  # the kinds backfill may copy into decided/
FOLDER = "recovered"
# The rows each chapter edit removed for a decision of the unit (history rows too), its download and series.
CITED = """SELECT s.id AS series_id, s.rules_key, c.identity, c.download_path,
        (e.item ->> 'start')::int AS start, (e.item ->> 'end')::int AS "end"
    FROM chapter_edit ce
    JOIN chapter c ON c.id = ce.chapter_id
    JOIN series s ON s.id = c.series_id
    CROSS JOIN LATERAL jsonb_array_elements(coalesce(ce.edit::jsonb -> 'strip_removed', '[]'::jsonb)) AS e (item)
    JOIN junk_decision d ON d.id = (e.item ->> 'decision')::bigint
    WHERE jsonb_typeof(e.item -> 'decision') = 'number' AND s.rules_key IS NOT NULL
        AND d.series_key = %s AND d.kind = %s AND md5(d.key) = %s
    ORDER BY ce.chapter_id LIMIT %s"""
FILES = """SELECT s.id AS series_id, s.rules_key, pf.identity, pf.library_path, pf.original
    FROM published_file pf JOIN series s ON s.id = pf.series_id
    JOIN unnest(%s::text[], %s::text[]) AS w (rules_key, identity) ON w.rules_key = s.rules_key
        AND w.identity = pf.identity
    ORDER BY pf.id DESC"""
SERIES = "SELECT id, rules_key FROM series WHERE rules_key = ANY(%s)"
MANGA = "SELECT manga_id FROM suwayomi_manga WHERE series_id = %s ORDER BY manga_id"
SHARE_ERRORS = (OSError, errors.CommandError, *archive.UNREADABLE)
SUWAYOMI_ERRORS = (
    errors.Unreachable,
    http.HttpError,
    http.HttpTimeoutError,
    suwayomi.GraphQLError,
    suwayomi.SourceUnavailableError,
)


class Unit(NamedTuple):
    """The unit to recover: its active decision's id, series key, kind, key text, verdict and decider."""

    id: int
    series_key: str
    kind: str
    key: str
    verdict: str
    decider: str


class Source(NamedTuple):
    """A chapter file that may show the unit: its chapter, what file it is, its path here, the edit's rows."""

    series_key: str
    identity: str
    kind: str  # download, original, library or suwayomi
    path: Path
    rows: tuple[int, int] | None
    layout: str | None
    aspects: list[float] | None


class Found(NamedTuple):
    """The unit found in a file: its image, its context image, its position and how it was found."""

    unit: Image.Image
    context: Image.Image
    position: candidates.Position
    note: str


class Meta(TypedDict):
    """A recovered folder's meta.json."""

    source_type: str
    cbz: str
    series_key: str
    identity: str
    layout: str
    note: str
    decision_id: int
    eligible_for_decided: bool


class Outcome(NamedTuple):
    """A recovery's result: whether the unit's images are there, and how they were found or why not."""

    ok: bool
    note: str


def _layouts(conn: db.Connection, series_keys: Sequence[str]) -> dict[str, plan.SeriesLayout]:
    """Return each series key's layout (a series with none left out)."""
    out: dict[str, plan.SeriesLayout] = {}
    for series_id, rules_key in conn.execute(SERIES, (list(series_keys),)):
        try:
            out[rules_key] = plan.series_layout(conn, series_id)
        except RuntimeError:  # no layout stored yet
            continue
    return out


def sources(cfg: config.Config, conn: db.Connection, unit: Unit, samples: Sequence[refresh.Chapter]) -> list[Source]:
    """Return the files that may show the unit, in the order they are tried (none checked on the share)."""
    digest = refresh.md5(unit.key)
    cited = conn.execute(CITED, (unit.series_key, unit.kind, digest, CITED_MAX)).fetchall()
    chapters = [(r["rules_key"], r["identity"]) for r in cited] + list(samples)
    files: dict[refresh.Chapter, list[db.Row]] = {}
    for r in conn.execute(FILES, ([c[0] for c in chapters], [c[1] for c in chapters])):
        files.setdefault((r["rules_key"], r["identity"]), []).append(r)
    layouts = _layouts(conn, sorted({c[0] for c in chapters}))
    found: list[tuple[refresh.Chapter, str, str | None, tuple[int, int] | None]] = []
    for r in cited:
        chapter = (r["rules_key"], r["identity"])
        rows = (r["start"], r["end"])
        found.append((chapter, "download", r["download_path"], rows))
        found += [(chapter, "original", f["original"], rows) for f in files.get(chapter, [])]
    for chapter in samples:
        for f in files.get(chapter, []):
            if unit.verdict == "keep":
                found.append((chapter, "library", f["library_path"], None))
            found.append((chapter, "original", f["original"], None))
    out: list[Source] = []
    seen: set[Path] = set()
    for (series_key, identity), kind, stored, rows in found:
        if not stored:
            continue
        try:
            path = config.to_local(cfg, stored)
        except config.PathError:
            continue
        if path in seen:
            continue
        seen.add(path)
        layout = layouts.get(series_key)
        out.append(
            Source(
                series_key,
                identity,
                kind,
                path,
                rows,
                None if layout is None else layout.kind,
                None if layout is None else layout.page_aspect,
            )
        )
    return out


def _matches(im: Image.Image, parsed: store.ParsedKey) -> bool:
    """Whether an image's signature matches a parsed key (a uniform image matches nothing)."""
    rgb = im.convert("RGB")
    return not images.is_uniform(rgb) and bool(store.matches(parsed, images.signature(rgb)))


def _strip_hit(scan: strip_units.StripScan, kind: str, parsed: store.ParsedKey) -> tuple[int, int, str] | None:
    """Return the rows and edge of the strip scan's unit matching the key: an edge block or its join, a short block."""
    for b in scan["blocks"]:
        if kind in ("block", "probe") and store.matches(parsed, store.parse_key("block", b["sig"])):
            return b["start"], b["end"], b["where"]
        for j in b["joins"]:
            if store.matches(parsed, store.parse_key("probe", j["sig"])):
                return j["start"], j["end"], b["where"]
    for s in scan["short"]:
        if store.matches(parsed, store.parse_key("block", s["sig"])):
            return s["start"], s["end"], s["where"]
    return None


def from_strip(source: Source, kind: str, parsed: store.ParsedKey | None) -> Found | None:
    """Return the unit found in a strip chapter file, None when it does not show it."""
    laid = strip_cut.read_strip(source.path, require_comicinfo=False)
    height = laid.height
    hit: tuple[int, int, str] | None = None
    if source.rows is not None:
        a = max(0, min(source.rows[0], height))
        b = max(a, min(source.rows[1], height))
        # the edit's rows count only when their render matches the key (a chain's card rows, another download's)
        if b > a and (parsed is None or _matches(strip_cut.render_window(source.path, laid, a, b), parsed)):
            hit = (a, b, "head" if a + b <= height else "tail")
    if hit is None and parsed is not None:
        hit = _strip_hit(strip_cut.scan_edges(source.path, laid), kind, parsed)
    if hit is None or hit[1] <= hit[0]:
        return None
    start, end, where = hit
    lo, hi = max(0, start - candidates.CONTEXT_PX), min(height, end + candidates.CONTEXT_PX)
    unit_im = strip_cut.render_window(source.path, laid, start, end)
    context = junk_stage.strip_context(strip_cut.render_window(source.path, laid, lo, hi), (lo, hi), (start, end), [])
    position: candidates.Position = {"where": where, "rows": [start, end], "height": height}
    return Found(unit_im, context, position, f"strip {where} rows {start}:{end} of {height}")


def _page_found(paths: Sequence[Path], index: int, box: list[int] | None, note: str) -> Found:
    """Return a page unit found: the page (or the band's crop) and its page among its neighbours."""
    page = images.open_flat(paths[index])[0].convert("RGB")
    unit_im = page if box is None else page.crop(images.as_box(box))
    position: candidates.Position = {"page": index}
    return Found(unit_im, junk_stage.page_context(paths, index, box, page=page), position, note)


class Pages(NamedTuple):
    """A page chapter's pages written to a folder: their paths, archive names, sizes, which are uniform, the content."""

    paths: list[Path]
    names: list[str]
    sizes: list[strip.Size]
    uniform: list[bool]
    content: list[int]


def _extract(z: zipfile.ZipFile, work: Path) -> Pages:
    """Write a chapter's content pages to work (a cover is left out: uniform, size 0)."""
    names = archive.archive_pages(z.namelist())
    content = strip.content_indexes(names)
    pages = Pages([], names, [], [], content)
    for i, name in enumerate(names):
        path = work / f"{i:04d}{Path(name).suffix.lower() or '.bin'}"
        pages.paths.append(path)
        if i not in content:
            pages.sizes.append((0, 0))
            pages.uniform.append(True)
            continue
        data = z.read(name)
        rgb = images.open_flat(data)[0].convert("RGB")
        path.write_bytes(data)
        pages.sizes.append(rgb.size)
        pages.uniform.append(images.is_uniform(rgb))
    return pages


def _in_scan(scan: page_units.PageScan, paths: Sequence[Path], kind: str, parsed: store.ParsedKey) -> Found | None:
    """Return the scan's edge page, frame or band matching the key."""
    for u in scan["edges"]:
        text = u["sig"] if kind == "page" else u["frame"] if kind == "frame" else None
        if text and store.matches(parsed, store.parse_key(kind, text)):
            return _page_found(paths, u["page"], None, f"{kind} page {u['page']}")
    for page, bands in scan["bands"].items() if kind == "band" else ():
        for b in bands:
            if store.matches(parsed, store.parse_key("band", b["sig"])):
                found = _page_found(paths, int(page), b["box"], f"band page {page} {b['where']} box {b['box']}")
                found.position.update(where=b["where"], box=b["box"])
                return found
    return None


def _in_every_page(pages: Pages, kind: str, parsed: store.ParsedKey) -> Found | None:
    """Return any content page matching a page or frame key (one no edge holds)."""
    for i in pages.content if kind in ("page", "frame") else []:
        if pages.uniform[i]:
            continue
        page = images.open_flat(pages.paths[i])[0].convert("RGB")
        if kind == "page" and _matches(page, parsed):
            return _page_found(pages.paths, i, None, f"page {i} (every page)")
        frame = frames.frame(page) if kind == "frame" else None
        if frame is not None and frames.has_content(frame) and store.matches(parsed, frame):
            return _page_found(pages.paths, i, None, f"frame page {i} (every page)")
    return None


def from_pages(source: Source, kind: str, parsed: store.ParsedKey) -> Found | None:
    """Return the unit found in a page chapter file, None when it does not show it (or the chapter is split)."""
    with tempfile.TemporaryDirectory(prefix="human-review-") as work, zipfile.ZipFile(source.path) as z:
        pages = _extract(z, Path(work))
        aspects = source.aspects or strip.page_aspect([[pages.sizes[i] for i in pages.content]]) or []
        extracted = chapter_scan.Extracted(pages.paths, pages.names, pages.sizes)
        scan = chapter_scan.scan_pages(extracted, pages.uniform, aspects, {})  # no badge is a unit
        if scan["split"] is True:
            return None
        return _in_scan(scan, pages.paths, kind, parsed) or _in_every_page(pages, kind, parsed)


def find(source: Source, unit: Unit) -> Found | None:
    """Return the unit found in 1 file, None when it does not show it (a badge: junk blank keeps its images)."""
    if unit.kind == "badge":
        return None
    parsed = None if unit.kind == "cut" else store.parse_key(unit.kind, unit.key)
    if source.layout == "strip" or unit.kind in STRIP_KINDS:
        return from_strip(source, unit.kind, parsed)
    return None if parsed is None else from_pages(source, unit.kind, parsed)


def _from_suwayomi(cfg: config.Config, unit: Unit, samples: Sequence[refresh.Chapter]) -> tuple[Found, Source] | None:
    """Return the unit found in a sample series' manga through Suwayomi's reader, None when not found.

    Per series (the first HINT_SERIES of the samples): each of its manga's chapters whose name holds a sample
    identity, else its first and last chapter, written page by page to a temporary file and searched.
    """
    hints: dict[str, str] = {}
    for series_key, identity in samples:
        hints.setdefault(series_key, identity)
    keys = list(hints)[:HINT_SERIES]
    with db.read_only_snapshot(cfg) as conn:
        layouts = _layouts(conn, keys)
        ids = dict(conn.execute(SERIES, (keys,)).fetchall())
        mangas = {rk: [m for (m,) in conn.execute(MANGA, (sid,))] for sid, rk in ids.items()}
    client = suwayomi.from_config(cfg)
    for series_key in keys:
        layout = layouts.get(series_key)
        for manga_id in mangas.get(series_key, []):
            listed = client.chapters(manga_id)
            identity = hints[series_key]
            picked = [c for c in listed if identity.lower() in str(c.get("name", "")).lower()][:2]
            for chapter in picked or (listed[:1] + listed[-1:]):
                with tempfile.TemporaryDirectory(prefix="human-review-") as work:
                    cbz = Path(work) / "sample.cbz"
                    with zipfile.ZipFile(cbz, "w", compression=zipfile.ZIP_STORED) as z:
                        for i, url in enumerate(client.chapter_pages(chapter["id"])):
                            z.writestr(f"{i:04d}.jpg", client.page(url))
                    source = Source(
                        series_key,
                        identity,
                        "suwayomi",
                        cbz,
                        None,
                        None if layout is None else layout.kind,
                        None if layout is None else layout.page_aspect,
                    )
                    found = find(source, unit)
                    if found is not None:
                        return found._replace(note=f"suwayomi {chapter.get('name')}: {found.note}"), source
    return None


class Recoverer:
    """Recovers units into <paths.review>/recovered/, 1 recovery per unit at a time."""

    def __init__(self, cfg: config.Config, review: Path) -> None:
        """Recover into review."""
        self.cfg = cfg
        self.folder = review / FOLDER
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, uid: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(uid, threading.Lock())

    def recover(self, unit: Unit, samples: Sequence[refresh.Chapter], *, use_suwayomi: bool, force: bool) -> Outcome:
        """Recover a unit's images (kept ones unless force); Outcome.error says why none were found."""
        uid = refresh.unit_id((unit.series_key, unit.kind, refresh.md5(unit.key)))
        dest = self.folder / uid
        with self._lock(uid):
            if not force and (dest / "unit.png").is_file():
                return Outcome(ok=True, note="recovered before")
            with closing(db.read_only(self.cfg)) as conn, conn.transaction():
                tried = sources(self.cfg, conn, unit, samples)
            failures: list[str] = []
            hit: tuple[Found, Source] | None = None
            for source in [s for s in tried if s.path.is_file()][:MAX_SOURCES]:
                try:
                    found = find(source, unit)
                except SHARE_ERRORS as e:
                    failures.append(f"{source.path.name}: {type(e).__name__}: {e}")
                    continue
                if found is not None:
                    hit = (found, source)
                    break
                failures.append(f"{source.path.name}: not found in it")
            if hit is None and use_suwayomi:
                try:
                    hit = _from_suwayomi(self.cfg, unit, samples)
                except (*SUWAYOMI_ERRORS, *SHARE_ERRORS) as e:
                    failures.append(f"suwayomi: {type(e).__name__}: {e}")
            if hit is None:
                return Outcome(ok=False, note="; ".join(failures) or "no chapter file of the unit was found")
            return Outcome(ok=True, note=self.write(unit, dest, *hit)["note"])

    def write(self, unit: Unit, dest: Path, found: Found, source: Source) -> Meta:
        """Write the recovered folder whole: built beside dest, then swapped in."""
        fitted = candidates.fit(found.unit)
        info = candidates.decided_info(
            series_key=unit.series_key,
            kind=unit.kind,
            reason=f"recovered for review ({source.kind})",
            text=ocr.text(fitted.convert("RGB"), DEVICE),
            position=found.position,
        )
        meta = Meta(
            source_type=source.kind,
            cbz=str(source.path),
            series_key=source.series_key,
            identity=source.identity,
            layout=source.layout or "",
            note=found.note,
            decision_id=unit.id,
            eligible_for_decided=unit.kind in ELIGIBLE and unit.decider != store.ML,
        )
        part = dest.with_name(f".part-{dest.name}-{os.getpid()}")
        old = dest.with_name(f".old-{dest.name}-{os.getpid()}")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        try:
            images.save_png(fitted, part / "unit.png")
            images.save_png(candidates.fit(found.context), part / "context.png")
            (part / "info.json").write_bytes(json.dumps(info, ensure_ascii=False, indent=1).encode())
            (part / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            if dest.exists():  # Windows renames no folder over another: the old one aside first
                dest.replace(old)
            part.replace(dest)
        except BaseException:
            shutil.rmtree(part, ignore_errors=True)
            if old.exists() and not dest.exists():
                old.replace(dest)
            raise
        shutil.rmtree(old, ignore_errors=True)
        return meta
