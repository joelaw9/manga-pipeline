"""`rewrite remove-pages` (SPEC "Retroactive updates", page removal): named pages taken out of a published file.

A person names pages of a pipeline or bulk file of a page-layout series (from 0, the library file's archive order).
The database checks first; then the library file is read (the pages, its ComicInfo.xml) and Kavita's entry for it;
then the copy without those pages is written to staging (`rewrite.copy_replacing`: every other member byte for byte,
its Page entries renumbered, PageCount set) and queued on the file's row in 1 transaction that checks the file again,
as a restore is queued (`restore`). `rewrite.finish` swaps it in and `rewrite._settle` records it as a replace, so
`rewrite restore` puts the pages back. With `--decide`, each named page is judged as the junk stage judges an edge
page (`_judge`) and new series-scoped `page` junk decisions are written under 1 junk act in the queuing transaction.
`--dry-run` (`preview`) writes the named pages and their neighbours as PNG (with `--decide`, also prints judgements).
"""

import contextlib
import json
import logging
import math
import shutil
import struct
import uuid
import zipfile
import zlib
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

from PIL import Image

from manga_pipeline import archive, comicinfo, config, db, errors, images, rewrite, rewrite_covers, strip, workflow
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.convert import image
from manga_pipeline.db import sql
from manga_pipeline.junk import candidates, frames, ocr, page_units, store
from manga_pipeline.stages import junk as junk_stage

NEW_ADDED = "9999-12-31T23:59:59+00:00"

log = logging.getLogger(__name__)

ORIGINS = ("pipeline", "bulk")  # an adopted file (origin library) is replaced by its conversion
SOURCE = "rewrite remove-pages"  # junk_decision.source written by --decide
_COPY_READ_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError, struct.error)


def stage_copy(
    source: Path,
    staged: Path,
    xml: bytes,
    *,
    omit: Collection[str] = (),
    replace: Mapping[str, bytes] | None = None,
) -> int:
    """Copy `source` to `staged` via `rewrite.copy_replacing`, turning unreadable-archive errors into CommandError."""
    try:
        with workflow.share_errors():
            return rewrite.copy_replacing(source, staged, xml, omit=omit, replace=replace)
    except _COPY_READ_ERRORS as e:
        msg = f"its library file {source} cannot be read: {e}"
        raise errors.CommandError(msg) from e


# What a replace or rewrite settled between the command's reads changes (a store-mode rewrite may keep the size)
UNCHANGED = (
    "library_path",
    "size",
    "comicinfo_volume",
    "comicinfo_title",
    "cover_state",
    "unedited",
    "previous",
)

type VerdictKind = Literal["new", "decided", "same_key", "no_key", "refused"]


class PageKeys(NamedTuple):
    """A named library page's keys as the junk stage reads them: index, member name, page key and frame key."""

    page: int
    name: str
    sig: str | None
    frame: str | None


class JudgedUnit[U](NamedTuple):
    """Outcome of judging 1 unit against today's decisions (`judge_units`).

    kind: "new" (writes a human junk row; `retire_ml` names any exact-key own-series ml row to retire), "decided"
    (already decided by own-series non-ml junk row `deciding`), "same_key" (covered by an earlier unit's proposed row
    in the same run), "no_key" (uniform or unsignable), or "refused" (kept by `deciding`).
    """

    unit: U
    kind: VerdictKind
    key: str | None
    deciding: db.Row | None
    retire_ml: int | None


@dataclass(frozen=True)
class JudgeSpec[U]:
    """What `judge_units` and `write_decisions` need for 1 unit kind: kind, source, key extractor and lookup."""

    kind: str
    source: str
    key_of: Callable[[U], str | None]
    lookup: Callable[[U, store.DecideUnit], db.Row | None]


class Verdict(NamedTuple):
    """How `--decide` judges 1 named library page (`_judge`)."""

    page: int
    name: str
    kind: VerdictKind
    key: str | None
    deciding: db.Row | None
    retire_ml: int | None


class _Plan(NamedTuple):
    """What the library file says of a removal: pages, removed names, new ComicInfo.xml, keys, and optional media."""

    pages: list[str]
    removed: list[str]
    xml: bytes
    keys: list[PageKeys]
    decoded: dict[int, Image.Image]
    raw_by_page: dict[int, bytes]


class DecidedMedia(NamedTuple):
    """Prepared media for 1 newly decided unit: its unit image, context image, and `info.json` payload."""

    unit: Image.Image
    context: Image.Image
    info: candidates.CandidateInfo


@dataclass(frozen=True)
class DecisionAct[U]:
    """Inputs to `write_decisions`: series key, judge spec, act command text, and pre-staged decided folders."""

    series_key: str
    spec: JudgeSpec[U]
    command: str
    images_by_key: Mapping[str, str]


@dataclass(frozen=True)
class _QueueInputs:
    first: db.Row
    plan: _Plan
    seen: kavita_client.SeriesFile
    staged: Path
    size: int
    removed: list[int]
    decide: bool
    cmd_text: str
    images_by_key: Mapping[str, str]


@dataclass(frozen=True)
class _QueueOutcome:
    key: str
    act: int | None
    verdicts: list[Verdict]
    written_ids: dict[int, int]
    edges: set[int]
    used_folders: set[str]


@dataclass(frozen=True)
class PendingEdit:
    """Inputs to `build_pending` for a page removal or strip cut."""

    staged: Path
    size: int
    all_pages: Sequence[str]
    removed: Sequence[int]
    rebuilt_idx: Collection[int] = ()
    junk: float | None = None


@dataclass(frozen=True)
class SweepBatch:
    """Per-sweep shared context passed by `rewrite sweep` to `queue_from_sweep` / `run_boxes`."""

    swept_row: db.Row
    listing: Mapping[Path, kavita_client.SeriesFile] | None
    cap: int
    get_encoder: Callable[[], image.Encoder] | None = None


def build_pending(
    cfg: config.Config,
    now: db.Row,
    seen: kavita_client.SeriesFile,
    edit: PendingEdit,
) -> rewrite.Pending:
    """Build a `rewrite.Pending` for a page removal or strip cut (shared by `page_removal` and `strip_cut`)."""
    removed = sorted(edit.removed)
    rebuilt = set(edit.rebuilt_idx)
    new_cover = 0 in removed or 0 in rebuilt or any(archive.is_cover_name(edit.all_pages[i]) for i in removed)
    read = seen["pages_read"]
    return rewrite.Pending(
        path=now["library_path"],
        staged=config.to_stored(cfg, edit.staged),
        size=edit.size,
        volume=now["comicinfo_volume"],
        volume_source=now["volume_source"],
        cover=None,
        pages_read=read,
        old_pages=seen["pages"],
        new_pages=len(edit.all_pages) - len(removed),
        page_shift=-sum(1 for p in removed if p < read),
        kavita_modified=seen["modified"],
        carry_cover=new_cover,
        copy=None,
        title=now["comicinfo_title"],
        unedited=None if now["unedited"] is None else json.dumps(now["unedited"]),
        removed=removed,
        junk=edit.junk,
    )


def _queue_removal(cfg: config.Config, conn: db.Connection, inp: _QueueInputs) -> _QueueOutcome:
    with db.transaction(conn):
        now = rechecked(cfg, conn, inp.first)
        key = ""
        judged: list[JudgedUnit[PageKeys]] = []
        verdicts: list[Verdict] = []
        edges: set[int] = set()
        if inp.decide:
            key = series_key(now)
            judged = judge_units(store.index(conn), key, inp.plan.keys, _PAGE_SPEC)
            verdicts = [_to_verdict(j) for j in judged]
            _check_refused(verdicts, key)
            edges = edge_pages(inp.plan.pages, now)
        decided = sum(1 for v in verdicts if v.kind in ("new", "decided", "same_key") and v.page in edges)
        pending = build_pending(
            cfg,
            now,
            inp.seen,
            PendingEdit(
                staged=inp.staged,
                size=inp.size,
                all_pages=inp.plan.pages,
                removed=inp.removed,
                junk=float(decided) if decided else None,
            ),
        )
        rewrite.queue_pending(conn, now["id"], pending)
        act: int | None = None
        written_ids: dict[int, int] = {}
        used_folders: set[str] = set()
        if inp.decide:
            act_info = DecisionAct(key, _PAGE_SPEC, inp.cmd_text, inp.images_by_key)
            act, written_pairs, used_folders = write_decisions(conn, judged, act_info)
            written_ids = {u.page: did for u, did in written_pairs}
    return _QueueOutcome(key, act, verdicts, written_ids, edges, used_folders)


def _build_media(
    cfg: config.Config, plan: _Plan, series_key_: str, verdicts: Sequence[Verdict]
) -> dict[str, DecidedMedia]:
    """Build in-memory unit/context images and `CandidateInfo` (with RapidOCR text) for every `"new"` page verdict."""
    new_items = [(v.key, v) for v in verdicts if v.kind == "new" and v.key is not None]
    if not new_items:
        return {}
    unit_ims = [plan.decoded[v.page] for _, v in new_items]
    try:
        texts = ocr.texts(unit_ims, cfg["junk"]["ocr_device"], cfg["junk"]["ocr_workers"])
    except ocr.OcrError as e:
        _, v = new_items[e.index]
        msg = f"OCR of page {v.page} failed: {type(e.cause).__name__}: {e.cause}"
        raise errors.CommandError(msg) from e
    media: dict[str, DecidedMedia] = {}
    for (key, v), page_rgb, txt in zip(new_items, unit_ims, texts, strict=True):
        context_im = page_context_image(plan.raw_by_page, len(plan.pages), v.page, page_rgb)
        info = candidates.decided_info(series_key_, "page", SOURCE, txt, {"page": v.page})
        media[key] = DecidedMedia(page_rgb, context_im, info)
    return media


def run(ctx: workflow.Context, file_id: int, pages: Sequence[int], *, decide: bool = False) -> list[str]:
    """Queue the removal of pages from a published file; return the output lines.

    With `decide=True`, judges the named pages as the junk stage judges edge pages (`_judge`), pre-checks before Kavita
    and staging copy, re-judges inside the queuing transaction, and writes new series-scoped `page` junk decisions with
    kept images under `<paths.candidates>/decided/` in 1 junk act (retiring any exact-key own-series `ml` row).
    workflow.Refused at export.retention_days 0; errors.CommandError with why when not queued; Unreachable from the
    share or Kavita stops it with nothing queued.
    """
    if ctx.cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: the version a removal replaces would not be kept"
        raise workflow.Refused(msg)
    cfg, conn = ctx.cfg, ctx.conn
    first = checked(cfg, conn, file_id)
    key = series_key(first) if decide else ""
    source = config.to_local(cfg, first["library_path"])
    with workflow.share_errors():
        plan = _plan(source, pages, read_keys=decide, read_media=decide)
    pre_verdicts = _judge(store.index(conn), key, plan.keys) if decide else []
    if decide:
        _check_refused(pre_verdicts, key)
    seen = listed(ctx, first, source)
    if seen["pages"] != len(plan.pages):
        msg = f"Kavita lists {seen['pages']} pages, the library file holds {len(plan.pages)}: let Kavita read it first"
        raise errors.CommandError(msg)
    media_by_key = _build_media(cfg, plan, key, pre_verdicts) if decide else {}
    staged = config.abs_path(cfg["paths"]["staging"]) / f"remove-{file_id}-{uuid.uuid4().hex}.cbz"
    removed = sorted(pages)
    staged_images: dict[str, str] = {}
    try:
        if media_by_key:
            staged_images = stage_decision_images(cfg, key, file_id, "page", media_by_key)
        size = stage_copy(source, staged, plan.xml, omit=set(plan.removed))
        outcome = _queue_removal(
            cfg,
            conn,
            _QueueInputs(
                first=first,
                plan=plan,
                seen=seen,
                staged=staged,
                size=size,
                removed=removed,
                decide=decide,
                cmd_text=_command_text(file_id, pages),
                images_by_key=staged_images,
            ),
        )
    except BaseException:
        with contextlib.suppress(OSError):  # a share that dropped: the orphan goes at clean_staging's 24 h
            staged.unlink(missing_ok=True)
        cleanup_decision_images(cfg, staged_images.values())
        raise
    cleanup_decision_images(cfg, set(staged_images.values()) - outcome.used_folders)
    log.info("remove-pages: %s: pages %s queued for removal", first["library_path"], removed)
    lines = [f"file {file_id}: removing {len(removed)} page(s): {', '.join(plan.removed)}"]
    if decide:
        lines.extend(
            _format_verdict(v, outcome.key, written_id=outcome.written_ids.get(v.page), edge=v.page in outcome.edges)
            for v in outcome.verdicts
        )
        if outcome.act is not None:
            lines.append(f"junk act {outcome.act}: undo it with junk undo {outcome.act}")
    return lines


def queue_from_sweep(
    ctx: workflow.Context,
    file_id: int,
    pages: Sequence[int],
    batch: SweepBatch,
) -> list[str]:
    """Queue removal of decided junk pages from a swept file without writing new junk decisions.

    Verifies `UNCHANGED` against `batch.swept_row`, reuses `batch.listing` when provided, enforces `batch.cap` inside
    the queuing transaction (`rewrite.CapReachedError`, unlinking the staged copy), and records `pending_junk` over
    guaranteed download edge pages (`edge_pages`).
    """
    if ctx.cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: the version a removal replaces would not be kept"
        raise workflow.Refused(msg)
    if batch.swept_row["id"] != file_id:
        msg = f"swept_row id {batch.swept_row['id']} does not match file_id {file_id}"
        raise ValueError(msg)
    cfg, conn = ctx.cfg, ctx.conn
    first = checked_swept(cfg, conn, batch.swept_row, layout="pages")
    source = config.to_local(cfg, first["library_path"])
    with workflow.share_errors():
        plan = _plan(source, pages, read_keys=False)
    seen = listed(ctx, first, source, listing=batch.listing)
    if seen["pages"] != len(plan.pages):
        msg = f"Kavita lists {seen['pages']} pages, the library file holds {len(plan.pages)}: let Kavita read it first"
        raise errors.CommandError(msg)
    staged = config.abs_path(cfg["paths"]["staging"]) / f"remove-{file_id}-{uuid.uuid4().hex}.cbz"
    removed = sorted(pages)
    try:
        size = stage_copy(source, staged, plan.xml, omit=set(plan.removed))
        with db.transaction(conn):
            now = rechecked(cfg, conn, first)
            rewrite.check_cap(conn, batch.cap)
            edges = edge_pages(plan.pages, now)
            decided = sum(1 for p in removed if p in edges)
            pending = build_pending(
                cfg,
                now,
                seen,
                PendingEdit(
                    staged=staged,
                    size=size,
                    all_pages=plan.pages,
                    removed=removed,
                    junk=float(decided) if decided else None,
                ),
            )
            rewrite.queue_pending(conn, now["id"], pending)
    except BaseException:
        with contextlib.suppress(OSError):
            staged.unlink(missing_ok=True)
        raise
    log.info("remove-pages (sweep): %s: pages %s queued for removal", first["library_path"], removed)
    return [f"file {file_id}: removing {len(removed)} page(s): {', '.join(plan.removed)}"]


def preview(
    cfg: config.Config, conn: db.Connection, file_id: int, pages: Sequence[int], *, decide: bool = False
) -> list[str]:
    """Write each named page and its neighbours as PNG under <paths.scratch>/remove-pages/<file id>/; return the lines.

    1 line per page written: its index, member name and PNG path, a named page marked `*`. With `decide=True`, appends
    1 judgement line per named page, keeps that would refuse it included. Queues nothing and writes no decision.
    """
    file = checked(cfg, conn, file_id)
    key = series_key(file) if decide else ""
    source = config.to_local(cfg, file["library_path"])
    out = config.abs_path(cfg["paths"]["scratch"]) / "remove-pages" / str(file_id)
    with workflow.share_errors():  # the share's reads; the PNGs go to the local scratch folder
        plan = _plan(source, pages, read_keys=decide)
        shown = sorted({i for p in pages for i in (p - 1, p, p + 1) if 0 <= i < len(plan.pages)})
        with zipfile.ZipFile(source) as z:
            data = {i: z.read(plan.pages[i]) for i in shown}
    shutil.rmtree(out, ignore_errors=True)  # an earlier preview's pages go once these are known good
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i in shown:
        png = out / f"{i:04d}.png"
        images.save_png(images.open_image(data[i])[0], png)
        lines.append(f"{'*' if i in pages else ' '} {i} {plan.pages[i]} {png}")
    if decide:
        edges = edge_pages(plan.pages, file)
        verdicts = _judge(store.index(conn), key, plan.keys)
        lines.extend(_format_verdict(v, key, edge=v.page in edges) for v in verdicts)
    return lines


def edge_pages(pages: Sequence[str], file: db.Row) -> set[int]:
    """Return archive indexes guaranteed to be edge pages of `file`'s original download.

    Reshaped files have no edge units in `page_units.scan`, and a file without `pages_in` that already has a
    `previous` version may have lost pages to an earlier removal not reflected in `junk`; both return an empty set.
    Otherwise, non-cover pages (`content_indexes`) narrowed by `shift` prior drops (`pages_in - len(content)`, else
    `ceil(junk)` when known): first `END_HEAD - shift` and last `END_TAIL - shift` content pages.
    """
    if file["reshaped"] or (file["pages_in"] is None and file["previous"] is not None):
        return set()
    content = strip.content_indexes(pages)
    n = len(content)
    if file["pages_in"] is not None:
        shift = max(0, file["pages_in"] - n)
    else:
        shift = max(0, math.ceil(file["junk"])) if file["junk"] is not None else 0
    head = max(0, strip.END_HEAD - shift)
    tail = max(0, strip.END_TAIL - shift)
    return {content[i] for i in (*range(min(head, n)), *range(max(0, n - tail), n))}


def page_keys(page: int, name: str, data: bytes, *, image: Image.Image | None = None) -> PageKeys:
    """Return a library page's whole-page key and frame key as the junk stage reads them."""
    im = images.open_flat(data)[0].convert("RGB") if image is None else image
    sig = images.junk_key(im)
    if sig is None:
        return PageKeys(page, name, None, None)
    f = frames.frame(im)
    return PageKeys(page, name, sig, frames.key_text(f) if frames.has_content(f) else None)


def _decide_unit(decisions: store.Decisions) -> store.DecideUnit:
    """Adapt a series' Decisions to a (kind, key text) -> deciding row callback."""

    def decide(kind: str, text: str) -> db.Row | None:
        return decisions.decide(kind, store.parse_key(kind, text))

    return decide


def _proposed_row(series_key_: str, kind: str, key: str, source: str, row_id: int) -> store.Keyed:
    """Return a synthetic active human junk row for layering in judge_units (negative id: never a stored id)."""
    row = db.row(
        id=row_id,
        series_key=series_key_,
        kind=kind,
        key=key,
        verdict="junk",
        decider="human",
        decided_at=NEW_ADDED,
        source=source,
        images=None,
        chain=None,
        credit=False,
        bundle=False,
        superseded_by=None,
        retired_by=None,
        written_by=None,
    )
    return row, store.parse_key(kind, key)


def _ml_on_key(idx: store.Index, series_key_: str, kind: str, key: str) -> int | None:
    """Return the id of an active own-series `ml` decision of `kind` on the exact key text, or None."""
    return next(
        (
            r["id"]
            for r, _ in idx.ordered(series_key_)
            if r["kind"] == kind and r["decider"] == store.ML and r["key"] == key
        ),
        None,
    )


def judge_units[U](idx: store.Index, series_key_: str, units: Sequence[U], spec: JudgeSpec[U]) -> list[JudgedUnit[U]]:
    """Judge units against today's decisions for `series_key_` (pure over `idx`, shared by remove-pages & cut-strip).

    Pre-layering lookup runs first on each unit:
      - uniform or unsignable key -> no_key (removed/cut, no decision)
      - keep (series, global, or agreement) -> refused
      - own-series `ml` row shadowing a global or agreement keep -> refused (retiring `ml` must not bypass a keep)
      - own-series non-`ml` junk -> decided
      - otherwise, checked against earlier units' proposed rows layered on `idx`:
        - covered by an earlier proposed row -> same_key (1 decision for both)
        - else -> new (layered for later units; any active own-series `ml` row of `spec.kind` on exact key retired)
    """
    base_decide = _decide_unit(store.Decisions.of_rows(idx, series_key_, []))
    no_ml_decide: store.DecideUnit | None = None
    proposed: list[store.Keyed] = []
    out: list[JudgedUnit[U]] = []
    for u in units:
        sig = spec.key_of(u)
        if sig is None or store.unsignable(spec.kind, sig):
            out.append(JudgedUnit(u, "no_key", None, None, None))
            continue
        hit = spec.lookup(u, base_decide)
        if hit is not None and hit["verdict"] == "keep":
            out.append(JudgedUnit(u, "refused", sig, hit, None))
            continue
        if hit is not None and hit["series_key"] == series_key_ and hit["decider"] == store.ML:
            if no_ml_decide is None:
                no_ml_decide = _decide_unit(store.Decisions.of_rows(idx, series_key_, [], include_ml=False))
            under = spec.lookup(u, no_ml_decide)
            if under is not None and under["verdict"] == "keep":
                out.append(JudgedUnit(u, "refused", sig, under, None))
                continue
        if hit is not None and hit["series_key"] == series_key_ and hit["decider"] not in (store.ML, store.AGREEMENT):
            out.append(JudgedUnit(u, "decided", sig, hit, None))
            continue
        if proposed:
            prev_hit = spec.lookup(u, _decide_unit(store.Decisions.of_rows(idx, series_key_, proposed)))
            if prev_hit is not None and prev_hit["id"] < 0:
                out.append(JudgedUnit(u, "same_key", sig, hit, None))
                continue
        proposed.append(_proposed_row(series_key_, spec.kind, sig, spec.source, -1 - len(proposed)))
        out.append(JudgedUnit(u, "new", sig, hit, _ml_on_key(idx, series_key_, spec.kind, sig)))
    return out


_PAGE_SPEC: JudgeSpec[PageKeys] = JudgeSpec(
    kind="page",
    source=SOURCE,
    key_of=lambda p: p.sig,
    lookup=lambda p, d: page_units.page_decision({"page": p.page, "sig": p.sig, "frame": p.frame}, d),
)


def _to_verdict(j: JudgedUnit[PageKeys]) -> Verdict:
    return Verdict(j.unit.page, j.unit.name, j.kind, j.key, j.deciding, j.retire_ml)


def _judge(idx: store.Index, series_key_: str, pages: Sequence[PageKeys]) -> list[Verdict]:
    """Judge each named library page against today's decisions for `series_key_` (pure over `idx`)."""
    return [_to_verdict(j) for j in judge_units(idx, series_key_, pages, _PAGE_SPEC)]


def _format_verdict(v: Verdict, series_key: str, *, written_id: int | None = None, edge: bool = True) -> str:
    """Format 1 per-page `--decide` verdict line (for `run`, refusal errors, and `--dry-run --decide`)."""
    prefix = f"page {v.page} ({v.name})"
    note = (
        " (not counted in this file's junk: not a guaranteed download edge page)"
        if not edge and v.kind in ("new", "decided", "same_key")
        else ""
    )
    if v.kind == "no_key":
        return f"{prefix}: uniform or unsignable (no key): removed with no decision"
    if v.kind == "same_key":
        return f"{prefix}: matches an earlier named page's decision in this run: no second decision{note}"
    if v.kind == "decided" and v.deciding is not None:
        return f"{prefix}: already decided by decision {v.deciding['id']} (junk): no new decision{note}"
    if v.kind == "refused" and v.deciding is not None:
        return f"{prefix}: kept: {store.covered_text(v.deciding, series_key)}"
    if written_id is not None:
        retired = f" (retired ml decision {v.retire_ml})" if v.retire_ml is not None else ""
        return f"{prefix}: recorded page junk decision {written_id}{retired}{note}"
    retiring = f" (retiring ml decision {v.retire_ml})" if v.retire_ml is not None else ""
    return f"{prefix}: would record a page junk decision{retiring}{note}"


def _check_refused(verdicts: Sequence[Verdict], series_key: str) -> None:
    """Raise errors.CommandError naming every keep-refused page when any verdict is refused."""
    refused = [v for v in verdicts if v.kind == "refused"]
    if refused:
        msg = "\n".join(_format_verdict(v, series_key) for v in refused)
        raise errors.CommandError(msg)


def _command_text(file_id: int, pages: Sequence[int]) -> str:
    """Return the junk_act.command text for a `rewrite remove-pages --decide` act."""
    return " ".join(["rewrite remove-pages", str(file_id), *map(str, pages), "--decide"])


def page_context_image(
    raw_by_page: Mapping[int, bytes],
    total_pages: int,
    page: int,
    page_rgb: Image.Image,
    box: Sequence[int] | None = None,
) -> Image.Image:
    """Render `page` among its neighbours (`page - 1`, `page`, `page + 1`) boxed red; CommandError on bad neighbour."""
    lo, hi = max(0, page - 1), min(total_pages, page + 2)
    near_raw = [raw_by_page[j] for j in range(lo, hi)]
    try:
        return junk_stage.page_context(near_raw, page - lo, box, page=page_rgb)
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"page {page} neighbour cannot be decoded: {e}"
        raise errors.CommandError(msg) from e


def cleanup_decision_images(cfg: config.Config, folders: Iterable[str]) -> None:
    """Remove pre-staged `paths.candidates/decided/<name>` folders, suppressing share OSError."""
    decided = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED
    for name in folders:
        with contextlib.suppress(OSError):
            shutil.rmtree(decided / name, ignore_errors=True)


def stage_decision_images(
    cfg: config.Config,
    series_key_: str,
    file_id: int,
    kind: str,
    media_by_key: Mapping[str, DecidedMedia],
) -> dict[str, str]:
    """Write pre-staged `decided/` folders for each `(key, media)` pair; roll back all written folders on failure."""
    written: dict[str, str] = {}
    try:
        with workflow.share_errors():
            for key, media in media_by_key.items():
                tag = f"f{file_id}-{uuid.uuid4().hex[:8]}"
                name = candidates.decided_folder_name(series_key_, kind, key, tag)
                candidates.write_decided_images(cfg, name, media.unit, media.context, media.info)
                written[key] = name
    except BaseException:
        cleanup_decision_images(cfg, written.values())
        raise
    return written


def write_decisions[U](
    conn: db.Connection,
    verdicts: Sequence[JudgedUnit[U]],
    act_info: DecisionAct[U],
) -> tuple[int | None, list[tuple[U, int]], set[str]]:
    """Write new human junk decisions with kept images and retire exact-key `ml` rows in 1 act.

    Returns (act or None, [(unit, id)], used decided folder names). Raises `errors.CommandError` if a concurrent change
    caused a unit with no pre-staged folder to become `"new"`.
    """
    new_verdicts = [v for v in verdicts if v.kind == "new" and v.key is not None]
    if not new_verdicts:
        return None, [], set()
    if any(v.key not in act_info.images_by_key for v in new_verdicts if v.key is not None):
        msg = "junk decisions changed since read: run the command again"
        raise errors.CommandError(msg)
    at = db.now(conn)
    act = store.new_act(conn, act_info.command, at)
    retire_ids = [v.retire_ml for v in new_verdicts if v.retire_ml is not None]
    store.retire(conn, retire_ids, act)
    used: set[str] = set()
    rows: list[store.Decision] = []
    for v in new_verdicts:
        if v.key is None:
            continue
        folder = act_info.images_by_key[v.key]
        used.add(folder)
        rows.append(
            {
                "series_key": act_info.series_key,
                "kind": act_info.spec.kind,
                "key": v.key,
                "verdict": "junk",
                "decider": "human",
                "decided_at": at,
                "source": act_info.spec.source,
                "images": folder,
            }
        )
    ids = store.write(conn, rows, act)
    return act, [(v.unit, did) for v, did in zip(new_verdicts, ids, strict=True)], used


def series_key(file: db.Row) -> str:
    """Return the file's series key, else raise errors.CommandError."""
    if not file["rules_key"]:
        msg = f"series {file['series_id_']} has no folder yet: it has no series key"
        raise errors.CommandError(msg)
    return store.series_key(db.row(id=file["series_id_"], rules_key=file["rules_key"]))


def checked(cfg: config.Config, conn: db.Connection, file_id: int, *, layout: str = "pages") -> db.Row:
    """Return the file's row with its series' fields once the database checks pass, else raise errors.CommandError."""
    file = conn.execute(
        sql.SQL("""SELECT f.*, s.id AS series_id_, s.rules_key, s.status AS series_status,
            s.kavita_series_id AS kid, {scope} AS in_scope, c.layout, {busy} AS busy
        FROM published_file f JOIN series s ON s.id = f.series_id
            LEFT JOIN series_conversion c ON c.series_id = f.series_id
        WHERE f.id = %(file)s""").format(scope=workflow.SCOPE, busy=rewrite.BUSY.format(p=sql.Identifier("f"))),
        {**workflow.scope_params(cfg), "file": file_id},
    ).fetchone()
    if file is None:
        msg = "no such published file"
        raise errors.CommandError(msg)
    why = _why(file, layout=layout)
    if why is not None:
        raise errors.CommandError(why)
    return file


def checked_swept(cfg: config.Config, conn: db.Connection, swept_row: db.Row, *, layout: str = "pages") -> db.Row:
    """Return the checked file row after verifying `UNCHANGED` still matches `swept_row` from `open_sweep`."""
    return rechecked(cfg, conn, swept_row, layout=layout)


def rechecked(cfg: config.Config, conn: db.Connection, first: db.Row, *, layout: str = "pages") -> db.Row:
    """Return the file's row read again inside the queuing transaction, checked as at first and unchanged since.

    A replace settled meanwhile leaves the file busy (its Kavita wait, rewrite.BUSY); the size is a backstop. The idle
    lock keeps series rename and state reset out meanwhile.
    """
    now = checked(cfg, conn, first["id"], layout=layout)
    if any(now[c] != first[c] for c in UNCHANGED):
        msg = "changed since it was read (a rewrite settled meanwhile): name it again"
        raise errors.CommandError(msg)
    return now


def _why(file: db.Row, *, layout: str = "pages") -> str | None:
    """Return why the file cannot be edited now, from the database alone; None when it can."""
    return _file_why(file) or _series_why(file, layout=layout)


def _file_why(file: db.Row) -> str | None:
    """Return why the file itself stops an edit now, else None."""
    if file["state"] != "confirmed":
        return "not confirmed yet"
    if file["origin"] not in ORIGINS:
        return f"origin {file['origin']}: an adopted file is replaced by its conversion"
    if file["busy"]:
        return "busy with a change (an open chapter, a rewrite, join or copy, a Kavita wait or a cover refresh)"
    return None


def _series_why(file: db.Row, *, layout: str = "pages") -> str | None:
    """Return why the file's series stops an edit now, else None."""
    if file["series_status"] != "ok" or not file["in_scope"]:
        return f"its series is {file['series_status']}" if file["in_scope"] else "its series is out of scope"
    if file["kid"] is None:
        return "its series is not in Kavita"
    if file["layout"] != layout:
        hint = "rewrite cut-strip cuts strips" if layout == "pages" else "rewrite remove-pages removes pages"
        return f"its series' layout is {file['layout']}, not {layout}: {hint}"
    return None


def _plan(source: Path, pages: Sequence[int], *, read_keys: bool = False, read_media: bool = False) -> _Plan:
    """Read the library file: page names, removed names, rebuilt ComicInfo.xml, and (when asked) keys and media."""
    if not errors.exists(source):
        msg = f"its library file {source} is missing"
        raise errors.CommandError(msg)
    try:
        with zipfile.ZipFile(source) as z:
            names = archive.archive_pages(z.namelist())
            old = archive.read_comicinfo_zip(z)
            bad = _bad_pages(names, pages)
            if bad is not None:
                raise errors.CommandError(bad)
            if old is None:
                msg = f"its library file {source} holds no ComicInfo.xml"
                raise errors.CommandError(msg)
            ordered = sorted(pages)
            keys, decoded, raw_by_page = (
                _read_keys(z, names, ordered, keep_media=read_media) if read_keys else ([], {}, {})
            )
            if read_media:
                neighbours = {
                    j for i in ordered for j in (i - 1, i + 1) if 0 <= j < len(names) and j not in raw_by_page
                }
                for j in sorted(neighbours):
                    raw_by_page[j] = z.read(names[j])
    except archive.UNREADABLE as e:
        msg = f"its library file {source} cannot be read: {e}"
        raise errors.CommandError(msg) from e
    gone = set(ordered)
    try:
        fields = comicinfo.valid_fields(old)
        entries = renumbered(comicinfo.read_pages(old), gone)
        xml = comicinfo.build(fields | {"PageCount": str(len(names) - len(gone))}, entries)
    except comicinfo.UNPARSEABLE as e:
        msg = f"its ComicInfo.xml cannot be rebuilt: {e}"
        raise errors.CommandError(msg) from e
    return _Plan(names, [names[i] for i in ordered], xml, keys, decoded, raw_by_page)


def _read_keys(
    z: zipfile.ZipFile, names: Sequence[str], ordered: Sequence[int], *, keep_media: bool = False
) -> tuple[list[PageKeys], dict[int, Image.Image], dict[int, bytes]]:
    """Decode each named page in `ordered` and return (keys, decoded RGB map, raw bytes map); CommandError on error."""
    keys: list[PageKeys] = []
    decoded: dict[int, Image.Image] = {}
    raw_by_page: dict[int, bytes] = {}
    for i in ordered:
        try:
            raw = z.read(names[i])
            im = images.open_flat(raw)[0].convert("RGB")
            keys.append(page_keys(i, names[i], raw, image=im))
            if keep_media:
                decoded[i] = im
                raw_by_page[i] = raw
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            msg = f"page {i} ({names[i]}) cannot be decoded: {e}"
            raise errors.CommandError(msg) from e
    return keys, decoded, raw_by_page


def _bad_pages(names: list[str], pages: Sequence[int]) -> str | None:
    """Return why the named pages cannot be removed from a file holding these page names; None when they can."""
    if not pages:
        return "no page named"
    if len(set(pages)) != len(pages):
        return f"a page named twice: {list(pages)}"
    outside = [p for p in pages if not 0 <= p < len(names)]
    if outside:
        return f"page(s) {outside} outside 0..{len(names) - 1}"
    covers = [p for p in pages if rewrite_covers.is_cover(names[p])]
    if covers:
        named = ", ".join(names[p] for p in covers)
        return f"page(s) {covers} are volume covers ({named}): covers are the cover rewrite's"
    if all(i in pages or rewrite_covers.is_cover(n) for i, n in enumerate(names)):
        return "no content page would remain"
    return None


def renumbered(entries: list[dict[str, str]], gone: set[int]) -> list[dict[str, str]]:
    """Return a file's Page entries without the removed pages' (gone), each later index less those removed before it.

    ValueError for an entry whose Image is not a page index.
    """
    out: list[dict[str, str]] = []
    for e in entries:
        index = int(e["Image"])
        if index in gone:
            continue
        out.append(e | {"Image": str(index - sum(1 for g in gone if g < index))})
    return out


def listed(
    ctx: workflow.Context,
    file: db.Row,
    source: Path,
    *,
    listing: Mapping[Path, kavita_client.SeriesFile] | None = None,
) -> kavita_client.SeriesFile:
    """Return Kavita's entry of the file (reusing `listing` when given), else raise errors.CommandError."""
    if listing is not None:
        seen = listing.get(source)
    else:
        try:
            files = ctx.kavita.series_files(file["kid"])
        except http.HttpError as e:
            msg = f"Kavita refused its series {file['kid']}: {e}"
            raise errors.CommandError(msg) from e
        seen = next((f for f in files if f["path"] == source), None)
    if seen is None:
        msg = "Kavita does not list it"
        raise errors.CommandError(msg)
    return seen
