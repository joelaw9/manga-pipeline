"""Shared target, CBZ, cache, sheet, and write helpers for `junk cut` and `junk blank` (SPEC "Junk decisions")."""

import contextlib
import json
import math
import shutil
import time
import uuid
import zipfile
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Literal, NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from manga_pipeline import archive, config, db, errors, images, library_copy, retention, strip, workflow
from manga_pipeline.junk import decision_store, groups, question_store, reach, resolver_store
from manga_pipeline.replies import Json

DIGEST_HEX = 16  # hex digits of a digest
SCRATCH = "junk-cut"  # <paths.scratch>/junk-cut/<pid>/: a call's sheets (outside a review) and its pages (x/)
PROPOSALS_DIR = "proposals"  # <paths.scratch>/junk-cut/proposals/<digest>.json: cached matched published_file_ids
PROPOSAL_TTL_S = 86400  # prune proposal cache files older than 24h when writing a new entry
TILE_W = 960  # px: preview sheets keep 1:1 native scale up to this width
LABEL_H = 18  # px above each tile for its label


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


def decode_page(label: str, raw: bytes) -> np.ndarray:
    """Return a page decoded as the scan decodes it (RGB, composited onto white); Refused when it cannot be."""
    try:
        return images.open_rgb(raw)
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"{label}: cannot decode a page ({e})"
        raise workflow.Refused(msg) from None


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


def published_file_for_chapter(conn: db.Connection, chapter: db.Row) -> db.Row | None:
    """Return the confirmed `published_file` for `chapter` (prefer `published_file_id`, else newest dossier link)."""
    pf_id = chapter["published_file_id"]
    if pf_id is not None:
        row = conn.execute(
            "SELECT * FROM published_file WHERE id = %s AND state = 'confirmed'",
            (pf_id,),
        ).fetchone()
        if row is not None:
            return row
    return conn.execute(
        """SELECT pf.*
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
) -> tuple[db.Row, db.Row, Literal["strip", "pages"], db.Row | None]:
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
    layout: Literal["strip", "pages"] = "strip" if series["layout"] == "strip" else "pages"
    return target, series, layout, pub_fallback


def resolve_target_cbz(
    cfg: config.Config,
    target: db.Row,
    pub_fallback: db.Row | None,
    *,
    is_file: bool,
) -> Path | None:
    """Resolve local CBZ path for a chapter (download/retention, else pub fallback) or published file."""
    found = _target_cbz(cfg, target, pub_fallback, is_file=is_file)
    return None if found is None else found[0]


def _target_cbz(
    cfg: config.Config, target: db.Row, pub_fallback: db.Row | None, *, is_file: bool
) -> tuple[Path, db.Row | None] | None:
    """Return a target's CBZ here and the published file it was read from, None for the chapter's own download."""
    if not is_file and (own := _chapter_cbz(cfg, target)) is not None:
        return own, None
    file = target if is_file else pub_fallback
    cbz = None if file is None else published_cbz(cfg, file)
    return None if cbz is None else (cbz, file)


class TargetArchive(NamedTuple):
    """A target's CBZ here, the copy it holds and the only copy whose templates apply to it (None: all do)."""

    cbz: Path
    copy: str
    limit: str | None


def target_archive(
    cfg: config.Config,
    target: db.Row,
    pub_fallback: db.Row | None,
    files: Sequence[db.Row],
    *,
    is_file: bool,
) -> TargetArchive | None:
    """Resolve a target's CBZ as `resolve_target_cbz` does, with its copy; files: the series' confirmed files."""
    found = _target_cbz(cfg, target, pub_fallback, is_file=is_file)
    if found is None:
        return None
    cbz, file = found
    if file is not None:
        return TargetArchive(cbz, library_copy.copy_of(file), library_copy.file_copy_limit(file))
    with workflow.share_errors():
        return TargetArchive(cbz, library_copy.copy_of(target), library_copy.copy_limit(cfg, target, files))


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


def check_resolves_active(
    conn: db.Connection,
    series_key: str,
    resolves: int | None,
    *,
    label: str = "",
    stale: bool = False,
) -> None:
    """Verify `--resolves` names an active decision of `series_key`, else raise `workflow.Refused`."""
    if resolves is None:
        return
    resolved = decision_store.get(conn, resolves)
    if resolved is None or not resolved.active or resolved.series_key != series_key:
        if stale:
            msg = f"stale: --resolves {resolves} is no longer an active decision of series {series_key}"
        else:
            msg = f"{label}: --resolves {resolves} is not an active decision of series {series_key}"
        raise workflow.Refused(msg)


class ProposalMeta(NamedTuple):
    """Shared series, target, digest, and `--resolves` metadata for a cut or blank proposal."""

    series_id: int
    series_key: str
    db_state: Json
    target_id: int
    is_file: bool
    expected_row: db.Row
    digest: str
    resolves: int | None
    learned_on: str  # the copy the opened archive holds
    limit: str | None  # the only copy whose templates apply to it (None: all do)


def check_proposal_state(
    conn: db.Connection,
    meta: ProposalMeta,
    current_state: Callable[[db.Connection, str], Json],
    noun: str,
) -> None:
    """Verify series templates, target row, and `--resolves` target match proposal state."""
    if current_state(conn, meta.series_key) != meta.db_state:
        msg = f"stale: the inputs of digest {meta.digest} changed (a {noun} decision of the series changed since)"
        raise workflow.Refused(msg)
    check_target_state(conn, meta.target_id, meta.expected_row, meta.digest, is_file=meta.is_file)
    check_resolves_active(conn, meta.series_key, meta.resolves, stale=True)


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


class SeriesFiles(NamedTuple):
    """The open chapters and confirmed published files a series check reads, by id.

    limits: by `scan_label`, the only copy whose templates apply to each (None: all do).
    """

    open_rows: list[db.Row]
    pub_rows: list[db.Row]
    limits: dict[str, str | None]


def load_series_chapters(cfg: config.Config, series_id: int, learned_on: str) -> SeriesFiles:
    """Return the series' open chapters and confirmed published files a template learned on a copy applies to.

    The replacement copies of any other copy are left out (SPEC "Junk decisions", Decisions). Read from 1 snapshot,
    closed before the library is looked at.
    """
    with db.read_only_snapshot(cfg) as ro:
        open_rows = ro.execute(
            "SELECT * FROM chapter WHERE series_id = %s AND status <> 'done' ORDER BY id", (series_id,)
        ).fetchall()
        files = library_copy.confirmed_files(ro, series_id)
    with workflow.share_errors():
        limits = {
            scan_label(int(r["id"]), is_file=False): library_copy.copy_limit(cfg, r, files) for r in open_rows
        } | {scan_label(int(r["id"]), is_file=True): library_copy.file_copy_limit(r) for r in files}

    def applies(row: db.Row, *, is_file: bool) -> bool:
        return limits[scan_label(int(row["id"]), is_file=is_file)] in (None, learned_on)

    return SeriesFiles(
        [r for r in open_rows if applies(r, is_file=False)], [r for r in files if applies(r, is_file=True)], limits
    )


def delta_series_rows(
    cfg: config.Config,
    series_id: int,
    learned_on: str,
    cached: ProposalCache,
) -> tuple[SeriesFiles, set[int]] | None:
    """Return the files not checked yet and the current published file ids when `cached` has checked-id sets."""
    if cached.checked_open_ids is None or cached.checked_pub_ids is None:
        return None
    files = load_series_chapters(cfg, series_id, learned_on)
    checked_open = set(cached.checked_open_ids)
    checked_pub = set(cached.checked_pub_ids)
    delta = files._replace(
        open_rows=[r for r in files.open_rows if int(r["id"]) not in checked_open],
        pub_rows=[r for r in files.pub_rows if int(r["id"]) not in checked_pub],
    )
    return delta, {int(r["id"]) for r in files.pub_rows}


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


def in_threads[T, R](
    cfg: config.Config,
    fn: Callable[[T], R],
    items: Sequence[T],
    *,
    on_progress: Callable[[], object] | None = None,
) -> list[R]:
    """Return `fn` of each item, in input order, run on `convert.workers` threads at once.

    Once a call fails (or the wait is interrupted), the calls not started are cancelled; the first failed item's error
    is raised. `on_progress`, when given, runs on the calling thread after each completed batch. OpenCV's own threads
    are off meanwhile: each worker's core is its own.
    """
    own_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(cfg["convert"]["workers"]) as pool:
            futures = [pool.submit(fn, item) for item in items]
            pending = set(futures)
            try:
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    if any(f.exception() is not None for f in done):
                        break
                    if on_progress is not None:
                        on_progress()
            finally:
                for f in futures:
                    f.cancel()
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
    *,
    on_progress: Callable[[], object] | None = None,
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
        on_progress=on_progress,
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


def clear_resolve_markers(*paths: Path) -> None:
    """Remove resolve preview marker and cache files if present."""
    for path in paths:
        path.unlink(missing_ok=True)


class SearchDecisionWrite(NamedTuple):
    """Data required to persist a `found_by='search'` decision, its decided images, and its reach rows."""

    meta: ProposalMeta
    kind: Literal["cut", "paint"]
    command: str
    template_key: str
    geometry: str
    page: int
    box: images.Box
    rows: tuple[int, int] | None
    unit_im: Image.Image
    context_im: Image.Image
    matched_pub_ids: Sequence[int]
    current_state: Callable[[db.Connection, str], Json]
    state_noun: str
    check_write: Callable[[db.Connection], str] | None = None


def _require_written(conn: db.Connection, spec: SearchDecisionWrite, res: decision_store.UpsertResult) -> int:
    """Return the written decision id, or raise `workflow.Refused` if an existing owner kept the exact template key."""
    if res.decision_id is not None:
        return res.decision_id
    meta = spec.meta
    kept = ", ".join(map(str, res.kept_decision_ids))
    msg = f"{target_label(meta.target_id, is_file=meta.is_file)}: decision {kept} already owns this exact template key"
    owners = decision_store.get_many(conn, res.kept_decision_ids).values()
    if not any(decision_store.applies(row, meta.limit) for row in owners):
        # Blank rows round a cut's mark, and plain ground round a painted one, are no part of their template.
        works = (
            "a slightly different --box works"
            if spec.kind == "cut"
            else "a slightly different box works, or --shape where the mark stands on plain ground"
        )
        msg += f", but was learned on another copy, or on one not recorded, and does not apply here: {works}"
    raise workflow.Refused(msg)


def write_search_decision(
    cfg: config.Config,
    conn: db.Connection,
    spec: SearchDecisionWrite,
) -> tuple[int, list[str]]:
    """Persist decided images, upsert a `found_by='search'` decision, record reach, and clear held chapters' scans."""
    meta = spec.meta
    ch_field, file_field = target_info_fields(meta.target_id, is_file=meta.is_file)
    info: question_store.DecidedInfo = {
        "series": meta.series_key,
        "kind": spec.kind,
        "command": spec.command,
        "chapter": ch_field,
        "page": spec.page,
        "box": list(spec.box),
        "rows": None if spec.rows is None else list(spec.rows),
    }
    if file_field is not None:
        info["file"] = file_field
    prefix = "f" if meta.is_file else "c"
    suffix = f"{prefix}{meta.target_id}-{uuid.uuid4().hex[:8]}"
    name = question_store.decided_folder_name(meta.series_key, spec.kind, spec.template_key, suffix)
    with workflow.share_errors():
        written = question_store.write_decided_images(cfg, name, spec.unit_im, spec.context_im, info)
    try:
        with db.transaction(conn):
            check_proposal_state(conn, meta, spec.current_state, spec.state_noun)
            determiner = resolve_determiner(conn, meta.resolves) if spec.check_write is None else spec.check_write(conn)
            at = db.now(conn)
            act = decision_store.new_act(conn, spec.command, at)
            res = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=meta.series_key,
                    nature="junk",
                    determiner=determiner,
                    decided_at=at,
                    keys=(decision_store.KeySpec("template", spec.template_key),),
                    command=spec.command,
                    found_by="search",
                    resolves=meta.resolves,
                    images=name,
                    geometry=spec.geometry,
                    learned_on=meta.learned_on,
                ),
                act_id=act,
            )
            decision_id = _require_written(conn, spec, res)
            reached = reach.record_for_files(conn, spec.matched_pub_ids, decision_id)
            # A held chapter's scan names the questions it is held for: a new scan drops those the template settles.
            conn.execute(
                """DELETE FROM scan WHERE chapter_id IN (
                    SELECT id FROM chapter WHERE series_id = %s AND stage = 'junk'
                        AND (status = 'needs_human' OR (status = 'waiting' AND waiting_on = 'junk_decision')))""",
                (meta.series_id,),
            )
    except BaseException:
        shutil.rmtree(written, ignore_errors=True)
        raise
    label = target_label(meta.target_id, is_file=meta.is_file)
    return act, [
        f"{label} page {spec.page}: {spec.kind} decision {decision_id} recorded",
        f"junk act {act}: undo it with junk undo {act}",
        (
            f"the series' chapters held at junk are scanned again; published files: "
            f"{reached} added to reach (junk reach --series {meta.series_id})"
        ),
    ]


def ensure_record_allowed() -> None:
    """Refuse manual `--record` overrides inside `junk resolve`."""
    if resolver_store.active_resolve() is not None:
        msg = "manual --record override is refused inside junk resolve: use --apply-if-clean"
        raise workflow.Refused(msg)


def matched_for_record(
    cfg: config.Config,
    meta: ProposalMeta,
    given: str,
    run_check: Callable[[SeriesFiles], CheckSummary],
) -> list[int]:
    """Verify `meta.digest == given` and return cached published hits, else scan the series."""
    if meta.digest != given:
        msg = f"stale: the inputs digest is {meta.digest} now, not {given}"
        raise workflow.Refused(msg)
    cached = load_proposal_cache(cfg, meta.digest, meta.series_key, meta.db_state)
    if cached is not None:
        return cached.matched_pub_ids
    return run_check(load_series_chapters(cfg, meta.series_id, meta.learned_on)).matched_pub_ids
