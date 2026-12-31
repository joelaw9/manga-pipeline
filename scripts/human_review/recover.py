"""Recovery of a unit's images from a chapter file over the junk tables (`decision`, `sighting`, `segment`).

Written to `<paths.review>/recovered/<unit id>/` whole (built beside it, then swapped in): `unit.png`, `context.png`,
`info.json` (`question_store.QuestionInfo`), and `meta.json`.
"""

import json
import os
import shutil
import tempfile
import threading
import zipfile
from collections.abc import Sequence
from contextlib import closing, suppress
from pathlib import Path
from typing import NamedTuple, TypedDict

from PIL import Image

from manga_pipeline import archive, config, db, errors, images, strip
from manga_pipeline.clients import http, suwayomi
from manga_pipeline.convert import plan
from manga_pipeline.junk import canvas, decision_store, ocr, question_store, segment
from scripts.human_review import refresh

MAX_SOURCES = 5
HINT_SERIES = 3
DEVICE = "cpu"
FOLDER = "recovered"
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
    """The unit to recover: its active decision id, series key, key kind, key value, nature, and determiner."""

    id: int
    series_key: str
    key_kind: str
    key_value: str
    nature: str
    determiner: str


class Source(NamedTuple):
    """A chapter file that may show the unit."""

    series_key: str
    identity: str
    kind: str  # original, library, or suwayomi
    path: Path
    layout: str | None
    aspects: list[float] | None


class Found(NamedTuple):
    """The unit found in a chapter file."""

    unit: Image.Image
    context: Image.Image
    position: question_store.QuestionPosition
    unit_kind: str
    note: str
    page_end: str | None = None


class Meta(TypedDict):
    """A recovered folder's `meta.json`."""

    source_type: str
    cbz: str
    series_key: str
    identity: str
    layout: str
    note: str
    decision_id: int
    eligible_for_decided: bool


class Outcome(NamedTuple):
    """A recovery's result."""

    ok: bool
    note: str


def _layouts(conn: db.Connection, series_keys: Sequence[str]) -> dict[str, plan.SeriesLayout]:
    out: dict[str, plan.SeriesLayout] = {}
    for series_id, rules_key in conn.execute(SERIES, (list(series_keys),)):
        try:
            out[str(rules_key)] = plan.series_layout(conn, int(series_id))
        except RuntimeError:
            continue
    return out


def _candidate_entries(
    samples: Sequence[refresh.Chapter],
    files: dict[refresh.Chapter, list[db.Row]],
    nature: str,
) -> list[tuple[refresh.Chapter, str, str | None]]:
    found: list[tuple[refresh.Chapter, str, str | None]] = []
    for chapter in samples:
        for f in files.get(chapter, []):
            if nature == "content":
                found.append((chapter, "library", f["library_path"]))
            found.append((chapter, "original", f["original"]))
    if nature == "contains junk":
        found.extend((chapter, "library", f["library_path"]) for chapter in samples for f in files.get(chapter, []))
    return found


def sources(cfg: config.Config, conn: db.Connection, unit: Unit, samples: Sequence[refresh.Chapter]) -> list[Source]:
    """Return candidate chapter files in try order without touching the share."""
    chapters = list(samples)
    if not chapters:
        return []
    files: dict[refresh.Chapter, list[db.Row]] = {}
    for r in conn.execute(FILES, ([c[0] for c in chapters], [c[1] for c in chapters])):
        files.setdefault((str(r["rules_key"]), str(r["identity"])), []).append(r)
    layouts = _layouts(conn, sorted({c[0] for c in chapters}))
    out: list[Source] = []
    seen: set[Path] = set()
    for (series_key, identity), kind, stored in _candidate_entries(samples, files, unit.nature):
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
                None if layout is None else layout.kind,
                None if layout is None else layout.page_aspect,
            )
        )
    return out


def _extract(z: zipfile.ZipFile, work: Path) -> tuple[list[Path], list[str], list[strip.Size], list[int]]:
    names = archive.archive_pages(z.namelist())
    content = strip.content_indexes(names)
    paths: list[Path] = []
    sizes: list[strip.Size] = []
    for i, name in enumerate(names):
        path = work / f"{i:04d}{Path(name).suffix.lower() or '.bin'}"
        paths.append(path)
        if i not in content:
            sizes.append((0, 0))
            continue
        data = z.read(name)
        path.write_bytes(data)
        with Image.open(path) as im:
            sizes.append(im.size)
    return paths, names, sizes, content


def _match_unit_in_seg(
    seg: segment.SegmentResult,
    paths: Sequence[Path],
    layout: str,
    want: images.Signature,
) -> Found | None:
    pages_by_idx = {p["page"]: p for p in seg.cv.pages}
    for u in seg.units:
        r0, r1 = u["rows"]
        raw_sig = u["signature"]
        if r1 <= r0 or not u["pages"] or not raw_sig:
            continue
        try:
            u_sig = images.sig_from_str(raw_sig)
        except ValueError:
            continue
        if images.unsignable(u_sig) or not images.matches(u_sig, want):
            continue
        sp = u["pages"][0]
        page = sp["page"]
        if page >= len(paths) or not paths[page].exists() or page not in pages_by_idx:
            continue
        if layout == "strip" or len(u["pages"]) > 1:
            lo = max(0, r0 - question_store.CONTEXT_PX)
            hi = min(seg.cv.height, r1 + question_store.CONTEXT_PX)
            ctx_strip = canvas.render_rows(seg.cv, lo, hi)
            u_top = max(0, r0 - lo)
            u_bot = min(ctx_strip.height, max(u_top + 1, r1 - lo))
            unit_im = ctx_strip.crop((0, u_top, ctx_strip.width, u_bot))
            context = question_store.render_strip_context(ctx_strip, (lo, hi), (r0, r1), ())
        else:
            page_im = images.open_flat(Path(pages_by_idx[page]["path"]))[0].convert("RGB")
            if u["kind"] == "leaf":
                unit_im = page_im
                context = question_store.render_page_context(seg.cv, page, page_im=page_im)
            else:
                y0 = max(0, sp["y0"])
                y1 = min(page_im.height, max(y0 + 1, sp["y1"]))
                unit_im = page_im.crop((0, y0, page_im.width, y1))
                context = question_store.render_page_context(seg.cv, page, (0, y0, page_im.width, y1), page_im=page_im)
        unit_kind = "page_end" if u["page_end"] is not None else u["kind"]
        pos: question_store.QuestionPosition = {
            "chapter": 0,
            "page": page,
            "rows": [r0, r1],
            "box": None,
            "height": seg.cv.height,
        }
        return Found(unit_im, context, pos, unit_kind, f"{layout} page {page} rows {r0}:{r1}", u["page_end"])
    return None


def find(source: Source, unit: Unit) -> Found | None:
    """Find `unit` in `source` using `segment.segment_chapter` signature matching."""
    if unit.key_kind != "signature":
        return None
    try:
        want = images.sig_from_str(unit.key_value)
    except ValueError:
        return None
    if images.unsignable(want):
        return None
    layout: str = "strip" if source.layout == "strip" else "pages"
    with tempfile.TemporaryDirectory(prefix="human-review-") as work, zipfile.ZipFile(source.path) as z:
        paths, names, sizes, content = _extract(z, Path(work))
        if not content:
            return None
        seg = segment.segment_chapter(
            paths,
            names,
            sizes,
            layout="strip" if layout == "strip" else "pages",
            aspects=source.aspects,
        )
        return _match_unit_in_seg(seg, paths, layout, want)


def _from_suwayomi(cfg: config.Config, unit: Unit, samples: Sequence[refresh.Chapter]) -> tuple[Found, Source] | None:
    hints: dict[str, str] = {}
    for series_key, identity in samples:
        hints.setdefault(series_key, identity)
    keys = list(hints)[:HINT_SERIES]
    with db.read_only_snapshot(cfg) as conn:
        layouts = _layouts(conn, keys)
        ids = dict(conn.execute(SERIES, (keys,)).fetchall())
        mangas = {str(rk): [int(m) for (m,) in conn.execute(MANGA, (sid,))] for sid, rk in ids.items()}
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
                        None if layout is None else layout.kind,
                        None if layout is None else layout.page_aspect,
                    )
                    found = find(source, unit)
                    if found is not None:
                        return found._replace(note=f"suwayomi {chapter.get('name')}: {found.note}"), source
    return None


class Recoverer:
    """Recovers units into `<paths.review>/recovered/`, 1 recovery per unit at a time."""

    def __init__(self, cfg: config.Config, review: Path) -> None:
        """Recover into `review`."""
        self.cfg = cfg
        self.folder = review / FOLDER
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, uid: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(uid, threading.Lock())

    def recover(self, unit: Unit, samples: Sequence[refresh.Chapter], *, use_suwayomi: bool, force: bool) -> Outcome:
        """Recover a unit's images (keeping existing unless `force=True`)."""
        uid = refresh.unit_id((unit.series_key, unit.key_kind, refresh.md5(unit.key_value)))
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
        """Write recovered folder atomically beside `dest`, then swap in."""
        fitted = question_store.fit_unit(found.unit)
        info: question_store.QuestionInfo = {
            "series": unit.series_key,
            "unit_kind": found.unit_kind,
            "ground": "own",
            "zone": "body",
            "reasons": [f"recovered for review ({source.kind})"],
            "text": ocr.text(fitted.convert("RGB"), DEVICE, ocr.models_dir(self.cfg)),
            "wording": None,
            "unit_height": None,
            "chapters": 1,
            "position": found.position,
            "removed": [],
            "cited": [],
            "page_end": found.page_end,
            "semantic_own_series": False,
        }
        meta = Meta(
            source_type=source.kind,
            cbz=str(source.path),
            series_key=source.series_key,
            identity=source.identity,
            layout=source.layout or "",
            note=found.note,
            decision_id=unit.id,
            eligible_for_decided=unit.determiner != decision_store.ML,
        )
        part = dest.with_name(f".part-{dest.name}-{os.getpid()}")
        old = dest.with_name(f".old-{dest.name}-{os.getpid()}")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        moved_old = False
        try:
            images.save_png(fitted, part / "unit.png")
            images.save_png(question_store.fit_unit(found.context), part / "context.png")
            (part / "info.json").write_bytes(json.dumps(info, ensure_ascii=False, indent=1).encode("utf-8"))
            (part / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            if dest.exists():
                shutil.rmtree(old, ignore_errors=True)
                dest.rename(old)
                moved_old = True
            part.rename(dest)
            moved_old = False
            shutil.rmtree(old, ignore_errors=True)
        except BaseException:
            if moved_old and not dest.exists() and old.exists():
                with suppress(OSError):
                    old.rename(dest)
            shutil.rmtree(part, ignore_errors=True)
            raise
        return meta
