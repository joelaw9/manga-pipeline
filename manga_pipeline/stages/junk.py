"""Stage junk (SPEC "Chapter stages", "State", "Junk decisions"): 2-pass scan or decide.

Non-junk checks (renamed, put-aside, open-copy, library-copy and notice checks) run around this stage via
`chapter_checks` in `process.py`; when deciding produces no open proposals, `run` returns `Finished` so `process.py`
can run `chapter_checks.after_junk` in the same transaction as Done.

Pass 1 (no current `scan` row): extracts the download, segments it with `segment.segment_chapter`, runs
`runner.scan_chapter` (search templates fresh, evidence/OCR/sightings cached in `scan.document`), persists `scan`,
`sighting`, and `repeating_key`, and returns `Ready` so every ready chapter of a series is scanned before any is
decided.

Pass 2 (current `scan` row): re-segments deterministically, searches active `search` templates fresh, runs
`runner.run_chapter` using the cached base-unit evidence, and returns:
- `Finished` (`edit.Edit`, `workflow.Done` with `after_commit` moving surviving `infill-audit/` PNGs from scratch to
  `<paths.candidates>/infill-audit/...`, and `closed` hook for `Dropped`/`NeedsHuman`),
- `Waiting("junk_decision", {"proposals": n})` updating `scan.document["waiting_keys"]` and
  `scan.document["waiting_units"]`, or
- `NeedsHuman(reason)` clearing open `scan` rows.

The `# LEGACY (drop in Phase 5)` section keeps only the non-`chapter_edit` helpers still referenced by Phase 5/7
modules (`junk/band_cut.py`, `junk/check.py`, `junk/cut.py`, `junk/inspect_pages.py`, `junk/review.py`, `junk/show.py`,
`page_removal.py`, `strip_cut.py`, `scripts/human_review/{junk_queue,recover}.py`).
"""

import dataclasses
import json
import logging
import math
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from manga_pipeline import (
    archive,
    config,
    db,
    edit,
    errors,
    images,
    page_store,
    strip,
    volumes,
    workflow,
)
from manga_pipeline.convert import plan
from manga_pipeline.db import sql
from manga_pipeline.junk import (
    anchored,
    auto_rules,
    candidates,
    canvas,
    chapter_scan,
    decision_store,
    dossier_store,
    groups,
    legacy_types,
    marks,
    ml_scorer,
    ocr,
    offer,
    propose,
    propose_lookup,
    question_store,
    runner,
    scan_store,
    segment,
    sheet_draw,
    store,
    strip_units,
)
from manga_pipeline.metadata import merge
from manga_pipeline.replies import Json

log = logging.getLogger(__name__)
_KEY_PAIR_LEN = 2
_WAITING_UNIT_LEN = 5
_ROW_PAIR_LEN = 2


@dataclasses.dataclass(frozen=True)
class Finished:
    """A finishing junk decide handed to `chapter_checks.after_junk` before returning a workflow outcome."""

    edit: edit.Edit
    done: workflow.Done
    closed: Callable[[db.Connection], None]
    claim_dir: Path | None = None


def run(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES | Finished:
    """Scan the chapter (Pass 1), or decide it from its current `scan` row (Pass 2).

    Non-junk checks live in `chapter_checks`. A chapter with no content digest fails fast before scanning or deciding.
    """
    if not chapter["content_digest"]:
        msg = f"chapter {chapter['id']} has no content digest"
        raise ValueError(msg)
    series = db.one_row(ctx.conn, "SELECT * FROM series WHERE id = %s", (chapter["series_id"],))
    key = decision_store.series_key(series)
    try:
        synced_layout = _sync_override_layout(ctx, series["id"], series["rules_key"])
    except volumes.VolumeError as e:
        return workflow.NeedsHuman(str(e))
    emb_ver = want_clip_sha(ctx.cfg) or None
    is_current = scan_store.is_current(
        ctx.conn,
        chapter["id"],
        segment_version=segment.SEGMENT_VERSION,
        ocr_version=ocr.OCR_VERSION,
        embedding_version=emb_ver,
    )
    if is_current:
        scan_row = scan_store.load_scan(ctx.conn, chapter["id"])
        if scan_row is not None:
            return _decide_pass(ctx, chapter, series, _DecideInput(key, scan_row, emb_ver, synced_layout))
    return _scan_pass(ctx, chapter, series, _ScanInput(key, emb_ver, synced_layout))


def want_clip_sha(cfg: config.Config) -> str:
    """Return the configured ML bundle's CLIP sha256 (manifest-only), or '' when `junk.ml_model` is empty."""
    spec = ml_scorer.read_semantic_spec(cfg)
    return "" if spec is None else spec.clip_sha


def fit_unit_rgb(im: Image.Image) -> NDArray[np.uint8]:
    """Return the unit as `question_store.write_images` stores it (`decided/unit.png`), as RGB."""
    return np.asarray(question_store.fit_unit(im).convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------- pages on local disk


def _scratch(ctx: workflow.Context, chapter: db.Row) -> Path:
    return config.abs_path(ctx.cfg["paths"]["scratch"]) / workflow.claim_name(chapter) / "junk"


class Pages:
    """A download's pages for 1 decide: extracted into the claim's scratch folder on first use, at most once.

    The caller removes the claim's folder when the decide ends. render(a, b) draws strip rows [a, b) over the content
    pages as the scan laid them (the matcher's pixels, SPEC "Junk decisions": chains and cuts).
    """

    def __init__(
        self,
        cfg: config.Config,
        chapter: db.Row,
        known: Callable[[], Mapping[int, images.KnownPage]],
        work: Path,
    ) -> None:
        """Hold the chapter whose download is extracted into `work` on first use; known: its page rows' loader."""
        self._cfg, self._chapter, self._known, self._work = cfg, chapter, known, work
        self._files: tuple[list[Path], list[str], list[strip.Size]] | None = None
        self._render: Callable[[int, int], Image.Image] | None = None

    def files(self) -> tuple[list[Path], list[str], list[strip.Size]]:
        """Return the extracted pages' (paths, names, sizes), in archive order, extracting them the first time."""
        if self._files is None:
            paths, names, sizes, _ = extract(
                config.to_local(self._cfg, self._chapter["download_path"]), self._known(), self._work
            )
            self._files = (paths, names, sizes)
        return self._files

    def render(self, start: int, end: int) -> Image.Image:
        """Return the image of strip rows [start, end) over the download's content pages."""
        if self._render is None:
            self._render = chapter_scan.renderer(chapter_scan.Extracted(*self.files()))
        return self._render(start, end)


def extract(
    cbz: Path, known: Mapping[int, images.KnownPage], work: Path
) -> tuple[list[Path], list[str], list[strip.Size], list[images.MeasuredPage]]:
    """Write a CBZ's pages to `work` in archive order; return (paths, names, sizes, measurements).

    known: its page rows (page_store.load), so a page is measured only for what they lack.
    """
    members = archive.pages(cbz)
    measured = images.measure_pages(cbz, known, members=members)
    return write_pages(members, measured, work)


def write_pages(
    pages: Sequence[tuple[str, bytes]], measured: list[images.MeasuredPage], work: Path
) -> tuple[list[Path], list[str], list[strip.Size], list[images.MeasuredPage]]:
    """Write pages read from a CBZ (archive.pages) to `work`, emptied first; return extract's 4 lists."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    paths: list[Path]
    names: list[str]
    paths, names = [], []
    for i, (name, data) in enumerate(pages):
        path = work / f"{i:04d}{Path(name).suffix.lower()}"
        path.write_bytes(data)
        paths.append(path)
        names.append(name)
    sizes = [(m["width"], m["height"]) for m in measured]
    return paths, names, sizes, measured


# ---------------------------------------------------------------- series layout & aspects


def _sync_override_layout(ctx: workflow.Context, series_id: int, rules_key: str | None) -> str | None:
    """Apply `<rules_key>.yaml`'s `layout` override if set, calling workflow.layout_changed when it differs."""
    if not rules_key:
        return None
    wanted = volumes.override_layout(config.abs_path(ctx.cfg["paths"]["naming_overrides"]), rules_key)
    if not wanted:
        return None
    now = ctx.conn.execute("SELECT layout, origin FROM series_conversion WHERE series_id = %s", (series_id,)).fetchone()
    if now is not None and (now["layout"], now["origin"]) == (wanted, "override"):
        return wanted  # already applied: no write lock
    with db.transaction(ctx.conn):
        before = ctx.conn.execute("SELECT layout FROM series_conversion WHERE series_id = %s", (series_id,)).fetchone()
        if before is not None and before[0] != wanted:
            workflow.layout_changed(ctx.conn, series_id)
        ctx.conn.execute(
            """INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, %s, 'override')
            ON CONFLICT (series_id) DO UPDATE SET layout = excluded.layout, origin = excluded.origin
            WHERE series_conversion.layout <> excluded.layout OR series_conversion.origin <> excluded.origin""",
            (series_id, wanted),
        )
    return wanted


def _layout(
    ctx: workflow.Context,
    chapter: db.Row,
    series: db.Row,
    content_paths: list[Path],
    *,
    override_layout: str | None = None,
) -> str:
    """Return the series' layout (SPEC "State").

    Its override file's `layout`, stored as the series' layout; else the stored one; else measured, for a new series
    over up to strip.SAMPLE_CHAPTERS of its chapters (this one among them), for any other over this chapter.
    OverrideError for a malformed override file. An override that changes a stored layout rescans the series' open
    downloads (workflow.layout_changed).
    """
    if override_layout:
        return override_layout
    stored = ctx.conn.execute("SELECT layout FROM series_conversion WHERE series_id = %s", (series["id"],)).fetchone()
    if stored is not None:
        return stored[0]
    chapters = [content_paths]
    if series["origin"] == "new":
        chapters += _sample(ctx, chapter, series)
    return strip.ensure_series_layout(ctx.conn, series["id"], chapters, merge.stored_genres(ctx.conn, series["id"]))


def _sample(ctx: workflow.Context, chapter: db.Row, series: db.Row) -> list[list[Path]]:
    """Return the content pages of up to SAMPLE_CHAPTERS - 1 more of a new series' chapters past validate."""
    rows = ctx.conn.execute(
        """SELECT id, download_path FROM chapter
        WHERE series_id = %s AND kind = 'download' AND status <> 'done' AND stage NOT IN ('discover', 'validate')
        ORDER BY id""",
        (series["id"],),
    ).fetchall()
    usable = [
        r
        for r in rows
        if r["download_path"]
        and not workflow.unusable_here(r["download_path"])
        and (r["id"] == chapter["id"] or errors.exists(config.to_local(ctx.cfg, r["download_path"])))
    ]
    n, last = len(usable), strip.SAMPLE_CHAPTERS - 1
    spread = [0, n - 1, *(k * n // last for k in range(1, last))]
    picked = list(dict.fromkeys(usable[i]["id"] for i in spread)) if usable else []
    others = [i for i in picked if i != chapter["id"]][: strip.SAMPLE_CHAPTERS - 1]
    out: list[list[Path]] = []
    for r in usable:
        if r["id"] not in others:
            continue
        work = _scratch(ctx, chapter).parent / "sample" / str(r["id"])
        work.mkdir(parents=True, exist_ok=True)
        pages = archive.pages(config.to_local(ctx.cfg, r["download_path"]))
        content = strip.content_indexes([name for name, _ in pages])
        paths: list[Path] = []
        for i in content:
            name, data = pages[i]
            path = work / f"{i:04d}{Path(name).suffix.lower()}"
            path.write_bytes(data)
            paths.append(path)
        out.append(paths)
    return out


def _aspects(ctx: workflow.Context, series: db.Row, sizes: Sequence[strip.Size]) -> list[float]:
    """Return the series' page aspect candidates, computed again from every live chapter (SPEC "State", Layout)."""
    aspects, stored = chapter_scan.page_aspects(ctx.conn, series["id"], sizes)
    row = db.one_row(ctx.conn, "SELECT aspect_origin FROM series_conversion WHERE series_id = %s", (series["id"],))
    whole = None
    if not (stored and row["aspect_origin"] == "record"):
        whole = strip.page_aspect([workflow.live_page_sizes(ctx.conn, series["id"])])
    if whole is not None and not (stored and strip.same_aspects(aspects, whole)):
        aspects, stored = whole, False
    if aspects and not stored:
        with db.transaction(ctx.conn):
            ctx.conn.execute(
                """UPDATE series_conversion SET page_aspect = %s, aspect_origin = 'computed'
                WHERE series_id = %s AND aspect_origin IS DISTINCT FROM 'record'""",
                (json.dumps(aspects), series["id"]),
            )
    return aspects


# ---------------------------------------------------------------- scan.document codecs


def _evidence_to_json(ev: propose.UnitEvidence) -> dict[str, Json]:
    bm: dict[str, Json] | None = (
        None
        if ev.band_metrics is None
        else {
            "plain_frac": ev.band_metrics["plain_frac"],
            "seam_ink": ev.band_metrics["seam_ink"],
            "max_seam_ink": ev.band_metrics["max_seam_ink"],
        }
    )
    return {
        "ocr_text": ev.ocr_text,
        "wording": ev.wording,
        "unit_height": ev.unit_height,
        "text_hits": list(ev.text_hits),
        "domain_hit": ev.domain_hit,
        "qr_urls": list(ev.qr_urls),
        "qr_junk": ev.qr_junk,
        "clip_b64": ev.clip_b64,
        "semantic_hit": ev.semantic_hit,
        "semantic_reasons": list(ev.semantic_reasons),
        "band_metrics": bm,
        "masked_ids": sorted(ev.masked_ids),
    }


def _as_str_tuple(raw: Json | None) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(v for v in raw if isinstance(v, str))


def _as_int_frozenset(raw: Json | None) -> frozenset[int]:
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(v for v in raw if type(v) is int)


def _as_band_metrics(raw: Json | None) -> auto_rules.BandMetrics | None:
    if not isinstance(raw, dict):
        return None
    pf, si, msi = raw.get("plain_frac"), raw.get("seam_ink"), raw.get("max_seam_ink")
    if isinstance(pf, (int, float)) and isinstance(si, (int, float)) and isinstance(msi, (int, float)):
        return {"plain_frac": float(pf), "seam_ink": float(si), "max_seam_ink": float(msi)}
    return None


def _unit_rows_from_doc(raw: Json | None) -> dict[int, tuple[str, list[int]]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[int, tuple[str, list[int]]] = {}
    for k, v in raw.items():
        if (
            not isinstance(v, list)
            or len(v) != _ROW_PAIR_LEN
            or not isinstance(v[0], str)
            or not isinstance(v[1], list)
        ):
            continue
        if len(v[1]) != _ROW_PAIR_LEN or type(v[1][0]) is not int or type(v[1][1]) is not int:
            continue
        try:
            uid = int(k)
        except ValueError:
            continue
        out[uid] = (v[0], [v[1][0], v[1][1]])
    return out


def _evidence_from_json(
    raw: Json | None,
    *,
    units: Sequence[segment.Unit],
    stored_unit_rows: Json | None,
) -> dict[int, propose.UnitEvidence]:
    if not isinstance(raw, dict):
        return {}
    expected = _unit_rows_from_doc(stored_unit_rows)
    current = {u["id"]: (u["kind"], [u["rows"][0], u["rows"][1]]) for u in units}
    out: dict[int, propose.UnitEvidence] = {}
    for k, v in raw.items():
        if not isinstance(v, dict):
            continue
        try:
            uid = int(k)
        except ValueError:
            continue
        # Only reuse cached evidence when unit kind and canvas row span match the re-segmented unit.
        if expected.get(uid) != current.get(uid) or uid not in current:
            continue
        ocr_raw = v.get("ocr_text")
        wording_raw = v.get("wording")
        height_raw = v.get("unit_height")
        clip_raw = v.get("clip_b64")
        out[uid] = propose.UnitEvidence(
            ocr_text=ocr_raw if isinstance(ocr_raw, str) else "",
            wording=wording_raw if isinstance(wording_raw, str) else None,
            unit_height=height_raw if type(height_raw) is int else 0,
            text_hits=_as_str_tuple(v.get("text_hits")),
            domain_hit=v.get("domain_hit") is True,
            qr_urls=_as_str_tuple(v.get("qr_urls")),
            qr_junk=v.get("qr_junk") is True,
            clip_b64=clip_raw if isinstance(clip_raw, str) else None,
            semantic_hit=v.get("semantic_hit") is True,
            semantic_reasons=_as_str_tuple(v.get("semantic_reasons")),
            band_metrics=_as_band_metrics(v.get("band_metrics")),
            masked_ids=_as_int_frozenset(v.get("masked_ids")),
        )
    return out


def _key_pairs_from_doc(raw: Json | None) -> tuple[scan_store.Sighting, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(
        scan_store.Sighting(item[0], item[1])
        for item in raw
        if isinstance(item, list)
        and len(item) == _KEY_PAIR_LEN
        and isinstance(item[0], str)
        and isinstance(item[1], str)
    )


def _waiting_units_to_doc(units: Sequence[runner.WaitingUnit]) -> list[Json]:
    return [[w.unit_kind, w.signature, w.wording, w.unit_height, w.spot_template] for w in units]


def _waiting_units_from_doc(raw: Json | None) -> tuple[runner.WaitingUnit, ...]:
    if not isinstance(raw, list):
        return ()
    out: list[runner.WaitingUnit] = []
    for item in raw:
        if not isinstance(item, list) or len(item) != _WAITING_UNIT_LEN:
            continue
        ukind, sig, wording, height, spot_tpl = item
        if not isinstance(ukind, str):
            continue
        out.append(
            runner.WaitingUnit(
                unit_kind=ukind,
                signature=sig if isinstance(sig, str) else None,
                wording=wording if isinstance(wording, str) else None,
                unit_height=height if type(height) is int else None,
                spot_template=spot_tpl if isinstance(spot_tpl, str) else None,
            )
        )
    return tuple(out)


# ---------------------------------------------------------------- redesigned 2-pass runner


def _delete_open_scans(conn: db.Connection, chapter_id: int) -> None:
    conn.execute("DELETE FROM junk_scan WHERE chapter_id = %s", (chapter_id,))
    scan_store.delete_scan(conn, chapter_id)


def _refill(conn: db.Connection, chapter: db.Row, key: str, waited_on: int) -> None:
    """Record the junk refill with the outcome of the first decide after a scan (SPEC "Junk decisions", review)."""
    conn.execute(
        sql.SQL("""UPDATE chapter SET junk_decided_at = %s, junk_candidates = %s,
            junk_new_series = NOT EXISTS (SELECT 1 FROM decision WHERE series_key = %s AND {active})
        WHERE id = %s AND junk_candidates IS NULL""").format(active=decision_store.ACTIVE),
        (db.now(conn), waited_on, key, chapter["id"]),
    )


class _RunConfig(NamedTuple):
    aspects: list[float] | None
    emb_ver: str | None
    audit_scratch_dir: Path | None


def _run_options(ctx: workflow.Context, chapter: db.Row, key: str, rcfg: _RunConfig) -> runner.RunOptions:
    junk_cfg = ctx.cfg["junk"]

    def ocr_fn(im: Image.Image) -> str:
        try:
            return ocr.texts([im], junk_cfg["ocr_device"], junk_cfg["ocr_workers"])[0]
        except ocr.OcrError as e:
            msg = f"OCR failed: {type(e.cause).__name__}: {e.cause}"
            raise RuntimeError(msg) from e

    embed_fn: Callable[[Image.Image], NDArray[np.float32]] | None = None
    semantic_fn: Callable[[NDArray[np.float32], str], ml_scorer.SemanticHit | None] | None = None
    if rcfg.emb_ver is not None:

        def embed_fn_impl(im: Image.Image) -> NDArray[np.float32]:
            raw = ml_scorer.embed_rgbs(ctx.cfg, [fit_unit_rgb(im)])[0]
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32)

        embed_fn = embed_fn_impl
        sem = ml_scorer.make_semantic_lookup(ctx.cfg, ctx.conn, key)
        if sem is not None:
            sem_lookup = sem[1]

            def semantic_fn_impl(emb: NDArray[np.float32], kind: str) -> ml_scorer.SemanticHit | None:
                return sem_lookup(ml_scorer.encode_embedding(emb.astype(np.float16).tobytes()), kind)

            semantic_fn = semantic_fn_impl

    return runner.RunOptions(
        series_key=key,
        chapter_id=chapter["id"],
        content_digest=chapter["content_digest"],
        decided_at=db.now(ctx.conn),
        words=ocr.word_lists(junk_cfg),
        sightings=scan_store.SightingIndex.from_db(ctx.conn, key),
        current_identity=chapter["identity"],
        known_repeating=scan_store.load_repeating_keys(ctx.conn, key),
        series_aspects=rcfg.aspects,
        ocr_fn=ocr_fn,
        embed_fn=embed_fn,
        semantic_fn=semantic_fn,
        ocr_version=ocr.OCR_VERSION,
        audit_scratch_dir=rcfg.audit_scratch_dir,
        audit_folder_prefix=f"ch-{chapter['id']}-{chapter['claim_count']}"
        if rcfg.audit_scratch_dir is not None
        else None,
        offers=offer.chapter_offers(ctx.conn, chapter["id"], chapter["content_digest"]),
    )


class _ScanInput(NamedTuple):
    key: str
    emb_ver: str | None
    override_layout: str | None


def _scan_pass(ctx: workflow.Context, chapter: db.Row, series: db.Row, inp: _ScanInput) -> workflow.OUTCOMES:
    """Pass 1 (scan-only): segment, run `runner.scan_chapter`, cache base-unit evidence in `scan`, return `Ready`."""
    key, emb_ver, override_layout = inp
    work = _scratch(ctx, chapter)
    pages_dir = work / "pages"
    try:
        cbz = config.to_local(ctx.cfg, chapter["download_path"])
        paths, names, sizes, _ = extract(cbz, page_store.load(ctx.conn, chapter["id"]), pages_dir)
        content = strip.content_indexes(names)
        try:
            layout = _layout(ctx, chapter, series, [paths[i] for i in content], override_layout=override_layout)
        except volumes.VolumeError as e:
            return workflow.NeedsHuman(str(e), record=lambda conn: _delete_open_scans(conn, chapter["id"]))
        aspects = (_aspects(ctx, series, sizes) or None) if layout == "pages" else None
        seg = segment.segment_chapter(
            paths,
            names,
            sizes,
            layout="strip" if layout == "strip" else "pages",
            aspects=aspects,
        )
        decisions = decision_store.Decisions(ctx.conn, key)
        opts = _run_options(ctx, chapter, key, _RunConfig(aspects=aspects, emb_ver=emb_ver, audit_scratch_dir=None))
        try:
            scan_res = runner.scan_chapter(seg, decisions, opts)
        except (propose.NonConvergenceError, propose.NeedsHumanError) as exc:
            return workflow.NeedsHuman(str(exc), record=lambda conn: _delete_open_scans(conn, chapter["id"]))
    finally:
        shutil.rmtree(work.parent, ignore_errors=True)

    base_ids = {u["id"] for u in seg.units}
    ev_doc: dict[str, Json] = {
        str(uid): _evidence_to_json(ev) for uid, ev in scan_res.evidence.items() if uid in base_ids
    }
    unit_rows_doc: dict[str, Json] = {str(u["id"]): [u["kind"], list(u["rows"])] for u in seg.units}
    aspects_doc: Json = list(aspects) if aspects else None
    doc: dict[str, Json] = {
        "aspects": aspects_doc,
        "unit_rows": unit_rows_doc,
        "waiting_keys": [],
        "waiting_units": [],
        "evidence": ev_doc,
        "repeating_keys": [[s.key_kind, s.key_value] for s in scan_res.repeating.repeating_keys],
    }
    scan_row = scan_store.ScanRow(
        chapter_id=chapter["id"],
        series_id=chapter["series_id"],
        series_key=key,
        layout=layout,
        content_digest=chapter["content_digest"],
        segment_version=segment.SEGMENT_VERSION,
        ocr_version=ocr.OCR_VERSION,
        embedding_version=emb_ver,
        scanned_at=opts.decided_at,
        questions=(),
        document=doc,
    )

    def record(conn: db.Connection) -> None:
        scan_store.save_scan(conn, scan_row)
        scan_store.write_sightings(conn, key, chapter["identity"], scan_res.sightings)
        scan_store.write_repeating_keys(conn, key, scan_res.repeating.repeating_keys)
        conn.execute(  # a new scan: its first decide records the refill anew
            """UPDATE chapter SET junk_decided_at = NULL, junk_candidates = NULL, junk_new_series = NULL
            WHERE id = %s""",
            (chapter["id"],),
        )

    return workflow.Ready(record=record)


def _move_audit_files(
    cfg: config.Config,
    audit_files: Sequence[tuple[Path, str]],
    claim_dir: Path,
) -> None:
    """Move rendered `infill-audit/` PNG folders from scratch to `<paths.candidates>/...` after commit."""
    cand_root = config.abs_path(cfg["paths"]["candidates"]).resolve()
    try:
        with workflow.share_errors():
            for src, rel in audit_files:
                dst = (cand_root / rel).resolve()
                if not dst.is_relative_to(cand_root) or dst == cand_root:
                    log.warning("junk: refusing to move infill-audit path outside candidates root: %r", rel)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.move(str(src), str(dst))
    finally:
        shutil.rmtree(claim_dir, ignore_errors=True)


class _DecideTarget(NamedTuple):
    key: str
    scan_row: scan_store.ScanRow
    claim_dir: Path
    seg: segment.SegmentResult


def _render_question_images(
    cfg: config.Config,
    chapter_id: int,
    seg: segment.SegmentResult,
    key: str,
    target: tuple[runner.WaitingQuestion, str],
) -> None:
    """Render and write `unit.png`, `context.png`, and `info.json` on the edited-so-far canvas."""
    q, q_folder = target
    cv = seg.cv
    if q.box is not None:
        lp = next((p for p in cv.pages if p["page"] == q.page), None)
        if lp is None:
            msg = f"chapter {chapter_id}: page {q.page} not in canvas"
            raise ValueError(msg)
        page_im = images.open_flat(Path(lp["path"]))[0].convert("RGB")
        x0, y0, x1, y1 = q.box
        unit_im = page_im.crop((x0, y0, x1, y1))
        context_im = question_store.render_page_context(cv, q.page, q.box, page_im=page_im, removed=q.removed_ranges)
    elif cv.layout == "pages" and q.unit_kind == "leaf":
        lp = next((p for p in cv.pages if p["page"] == q.page), None)
        if lp is None:
            msg = f"chapter {chapter_id}: page {q.page} not in canvas"
            raise ValueError(msg)
        page_im = images.open_flat(Path(lp["path"]))[0].convert("RGB")
        unit_im = question_store.wash_canvas_ranges(page_im, lp, q.removed_ranges)
        context_im = question_store.render_page_context(cv, q.page, page_im=page_im, removed=q.removed_ranges)
    else:
        r0, r1 = q.rows
        lo = max(0, r0 - question_store.CONTEXT_PX)
        hi = min(cv.height, r1 + question_store.CONTEXT_PX)
        if hi <= lo:
            unit_im = Image.new("RGB", (max(1, cv.width), 1), "white")
            context_im = unit_im
        else:
            ctx_strip = _render_canvas_rows(cv, lo, hi)
            u_top = max(0, r0 - lo)
            u_bot = max(u_top + 1, min(ctx_strip.height, r1 - lo))
            unit_im = ctx_strip.crop((0, u_top, ctx_strip.width, u_bot))
            context_im = question_store.render_strip_context(ctx_strip, (lo, hi), (r0, r1), q.removed_ranges)
    info: question_store.QuestionInfo = {
        "series": key,
        "unit_kind": q.unit_kind,
        "ground": q.ground,
        "zone": q.zone,
        "reasons": list(q.reasons),
        "text": q.ocr_text,
        "wording": q.wording,
        "unit_height": q.unit_height,
        "chapters": 1,
        "position": {
            "chapter": chapter_id,
            "page": q.page,
            "rows": list(q.rows),
            "box": list(q.box) if q.box is not None else None,
        },
        "removed": list(q.removed_ranges),
        "cited": list(q.cited),
    }
    question_store.write_images(cfg, q_folder, unit_im, context_im, info)


def _render_canvas_rows(cv: canvas.Canvas, lo: int, hi: int) -> Image.Image:
    """Render canvas rows `[lo, hi)` at `cv.width` onto a white RGB image."""
    out = Image.new("RGB", (max(1, cv.width), max(1, hi - lo)), "white")
    for lp in cv.pages:
        ptop = lp["top"]
        pbot = ptop + lp["th"]
        if pbot <= lo or ptop >= hi or lp["th"] <= 0:
            continue
        im = images.open_flat(Path(lp["path"]))[0].convert("RGB")
        if im.width != cv.width or im.height != lp["th"]:
            im = im.resize((cv.width, lp["th"]))
        y0 = max(lo, ptop) - ptop
        y1 = min(hi, pbot) - ptop
        if y1 > y0:
            out.paste(im.crop((0, y0, cv.width, y1)), (0, max(lo, ptop) - lo))
    return out


def _question_outcome(
    ctx: workflow.Context,
    chapter: db.Row,
    target: _DecideTarget,
    res: runner.RunResult,
) -> workflow.OUTCOMES:
    key, scan_row, _, seg = target
    q_drafts = [
        question_store.QuestionDraft(
            series_key=key,
            key_kind=q.key_kind,
            key_value=q.key_value,
            reasons=q.reasons,
            folder=question_store.folder_name(int(chapter["id"]), int(chapter["claim_count"]), q.unit_id),
            meta=question_store.QuestionMeta(
                unit_kind=q.unit_kind,
                found_by=q.found_by,
                extra_keys=q.extra_keys,
                spot_reps=q.spot_reps,
            ),
            offered=q.offered,
            unsure=q.unsure,
        )
        for q in res.questions
    ]
    limit = int(ctx.cfg["junk"]["review_limit"])
    held_reasons: list[str] = [res.reason] if (res.status == "needs_human" and res.reason) else []
    rendered: set[str] = set()
    for q, qd in zip(res.questions, q_drafts, strict=True):
        existing = question_store.find_open(ctx.conn, qd.series_key, qd.key_kind, qd.key_value)
        if existing is None:
            _render_question_images(ctx.cfg, int(chapter["id"]), seg, key, (q, qd.folder))
            rendered.add(qd.folder)
        elif not qd.unsure and (existing.unsure or existing.reviews >= limit):
            held_reasons.append(f"junk question {existing.id} held for human review")
    doc: dict[str, Json] = {
        **scan_row.document,
        "waiting_keys": [[k, v] for k, v in res.waiting_keys],
        "waiting_units": _waiting_units_to_doc(res.waiting_units),
    }

    def record_questions(conn: db.Connection) -> None:
        for qd in q_drafts:
            if (
                qd.folder not in rendered
                and question_store.find_open(conn, qd.series_key, qd.key_kind, qd.key_value) is None
            ):
                msg = "its questions changed, ready again"
                raise errors.RecordRetryError(msg)
        q_ids = tuple(dict.fromkeys(question_store.open_or_join(conn, qd, db.now(conn))[0].id for qd in q_drafts))
        scan_store.save_scan(conn, scan_row._replace(questions=q_ids, document=doc))
        scan_store.write_sightings(conn, key, chapter["identity"], res.sightings)
        scan_store.write_repeating_keys(conn, key, res.repeating_keys)
        _refill(conn, chapter, key, res.proposal_count)

    if held_reasons:
        return workflow.NeedsHuman(held_reasons[0], record=record_questions)
    return workflow.Waiting("junk_decision", {"proposals": res.proposal_count}, record=record_questions)


def _decide_outcome(
    ctx: workflow.Context,
    chapter: db.Row,
    target: _DecideTarget,
    res: runner.RunResult,
) -> workflow.OUTCOMES | Finished:
    key, _, claim_dir, _ = target
    if res.status == "needs_human" and not res.questions:
        reason = res.reason or "junk stage failed"

        def hold(conn: db.Connection) -> None:
            scan_store.write_sightings(conn, key, chapter["identity"], res.sightings)
            scan_store.write_repeating_keys(conn, key, res.repeating_keys)
            _refill(conn, chapter, key, 0)
            _delete_open_scans(conn, chapter["id"])

        return workflow.NeedsHuman(reason, record=hold)

    if res.status == "waiting" or (res.status == "needs_human" and res.questions):
        return _question_outcome(ctx, chapter, target, res)

    if res.edit is None or res.dossier is None:
        msg = f"chapter {chapter['id']}: runner returned done without edit or dossier"
        raise RuntimeError(msg)
    dossier, kept_notes, audit_files = res.dossier, res.kept_notes, res.audit_files

    def done_record(conn: db.Connection) -> None:
        dossier_store.save_dossier(conn, dossier)
        scan_store.write_sightings(conn, key, chapter["identity"], res.sightings)
        scan_store.write_repeating_keys(conn, key, res.repeating_keys)
        _delete_open_scans(conn, chapter["id"])
        workflow.replace_notes(conn, chapter["id"], "junk:", kept_notes)
        _refill(conn, chapter, key, 0)

    def after_commit() -> None:
        _move_audit_files(ctx.cfg, audit_files, claim_dir)

    def closed(conn: db.Connection) -> None:
        scan_store.write_sightings(conn, key, chapter["identity"], res.sightings)
        scan_store.write_repeating_keys(conn, key, res.repeating_keys)
        _refill(conn, chapter, key, 0)
        _delete_open_scans(conn, chapter["id"])

    done = workflow.Done(record=done_record, after_commit=after_commit if audit_files else None)
    return Finished(res.edit, done, closed, claim_dir=claim_dir if audit_files else None)


class _DecideInput(NamedTuple):
    key: str
    scan_row: scan_store.ScanRow
    emb_ver: str | None
    override_layout: str | None


def _decide_pass(
    ctx: workflow.Context, chapter: db.Row, series: db.Row, inp: _DecideInput
) -> workflow.OUTCOMES | Finished:
    """Pass 2: re-segment, search active templates fresh, run `runner.run_chapter` from cached base-unit evidence."""
    key, scan_row, emb_ver, override_layout = inp
    layout = scan_row.layout
    aspects = (plan.series_layout(ctx.conn, series["id"]).page_aspect or None) if layout == "pages" else None
    stored_aspects = scan_row.document.get("aspects") or None
    if layout == "pages" and aspects != stored_aspects:
        # Series page_aspect changed since Pass 1 (e.g. a sibling's Pass 1 updated it): rescan so unit IDs align.
        return _scan_pass(ctx, chapter, series, _ScanInput(key, emb_ver, override_layout))
    work = _scratch(ctx, chapter)
    pages_dir = work / "pages"
    audit_scratch_dir = work / "audit"
    keep_claim_dir = False
    try:
        cbz = config.to_local(ctx.cfg, chapter["download_path"])
        paths, names, sizes, _ = extract(cbz, page_store.load(ctx.conn, chapter["id"]), pages_dir)
        seg = segment.segment_chapter(
            paths,
            names,
            sizes,
            layout="strip" if layout == "strip" else "pages",
            aspects=aspects,
        )
        decisions = decision_store.Decisions(ctx.conn, key)
        opts = _run_options(
            ctx, chapter, key, _RunConfig(aspects=aspects, emb_ver=emb_ver, audit_scratch_dir=audit_scratch_dir)
        )
        extras = propose_lookup.scan_page_extras(
            seg.cv,
            seg.units,
            list(decisions.search_templates().values()),
            next_id=runner.overlay_start_id(seg),
            modal_width=opts.modal_width,
        )
        scan_obj = runner.ScanChapterResult(
            seg=seg,
            extras=extras,
            evidence=_evidence_from_json(
                scan_row.document.get("evidence"),
                units=seg.units,
                stored_unit_rows=scan_row.document.get("unit_rows"),
            ),
            sightings=(),
            repeating=propose_lookup.RepeatingResult(
                _key_pairs_from_doc(scan_row.document.get("repeating_keys")), None, frozenset()
            ),
            skipped_ocr_ids=frozenset(),
        )
        res = runner.run_chapter(seg, decisions, opts, scan=scan_obj)
        keep_claim_dir = res.status == "done" and bool(res.audit_files)
        return _decide_outcome(ctx, chapter, _DecideTarget(key, scan_row, work.parent, seg), res)
    finally:
        shutil.rmtree(pages_dir, ignore_errors=True)
        if not keep_claim_dir:
            shutil.rmtree(work.parent, ignore_errors=True)


def _unit_decided(decisions: decision_store.Decisions, wu: runner.WaitingUnit) -> bool:
    try:
        sig = images.sig_from_str(wu.signature) if wu.signature is not None else None
        spot = marks.Template.from_key(wu.spot_template) if wu.spot_template is not None else None
        return (
            decisions.decide_unit(
                wu.unit_kind,
                sig=sig,
                wording=wu.wording,
                unit_height=wu.unit_height,
                spot=spot,
            )
            is not None
        )
    except (ValueError, OSError):
        return True


def _questions_wait_state(
    ctx: workflow.Context,
    scan_row: scan_store.ScanRow,
    decisions: decision_store.Decisions,
) -> bool | workflow.NeedsHuman:
    """Return NeedsHuman if any waited open question is unsure/at review limit, True if any closed/answered."""
    if not scan_row.questions:
        return False
    limit = int(ctx.cfg["junk"]["review_limit"])
    q_rows = question_store.open_by_ids(ctx.conn, scan_row.questions)
    if len(q_rows) < len(set(scan_row.questions)):
        return True
    offer_states = question_store.active_d18_offers(ctx.conn, [qr.id for qr in q_rows if qr.offered and qr.unsure])
    if any(
        qr.closed_at is not None or not question_store.is_open(qr, decisions, offer_state=offer_states.get(qr.id))
        for qr in q_rows
    ):
        return True
    for qr in q_rows:
        if qr.unsure or qr.reviews >= limit:
            why = "marked unsure" if qr.unsure else f"reached review limit ({limit})"
            return workflow.NeedsHuman(f"junk question {qr.id} {why}")
    return False


def junk_decision_over(ctx: workflow.Context, chapter: db.Row) -> bool | workflow.NeedsHuman:
    """Return whether the junk_decision wait is over (SPEC "Junk decisions"): True, NeedsHuman or False.

    Over (True) when the chapter's `scan` row is missing or stale (it rescans), its stored `page_aspect` changed,
    both `waiting_units` and `questions` are empty, any waited question is answered/closed, or any waiting unit now
    matches `decision_store.Decisions.decide_unit`. Returns `NeedsHuman` (keeping `scan`) when any waited open
    question is `unsure` or at `junk.review_limit`.
    """
    series = db.one_row(ctx.conn, "SELECT id, rules_key FROM series WHERE id = %s", (chapter["series_id"],))
    try:
        _sync_override_layout(ctx, series["id"], series["rules_key"])
    except volumes.VolumeError as e:
        return workflow.NeedsHuman(str(e))
    emb_ver = want_clip_sha(ctx.cfg) or None
    current = scan_store.is_current(
        ctx.conn,
        chapter["id"],
        segment_version=segment.SEGMENT_VERSION,
        ocr_version=ocr.OCR_VERSION,
        embedding_version=emb_ver,
    )
    scan_row = scan_store.load_scan(ctx.conn, chapter["id"]) if current else None
    if scan_row is None:
        return True
    if scan_row.layout == "pages" and (
        (plan.series_layout(ctx.conn, series["id"]).page_aspect or None) != (scan_row.document.get("aspects") or None)
    ):
        return True
    waiting = _waiting_units_from_doc(scan_row.document.get("waiting_units"))
    if not waiting and not scan_row.questions:
        return True
    decisions = decision_store.Decisions(ctx.conn, scan_row.series_key)
    q_state = _questions_wait_state(ctx, scan_row, decisions)
    if q_state is not False:
        return q_state
    return any(_unit_decided(decisions, wu) for wu in waiting)


# ================================================================ LEGACY (drop in Phase 5)
# Only the non-chapter_edit helpers still called by Phase 5/7 modules live below this line.


def read_scan(text: str) -> chapter_scan.Scan:
    """LEGACY (drop in Phase 5): return a chapter's stored legacy scan (`junk_scan.scan`, JSON text). Unchecked."""
    return json.loads(text)


def _candidate_ids(text: str) -> list[int]:
    """LEGACY (drop in Phase 5): return candidate ids from `junk_scan.candidates` JSON text. Unchecked."""
    return json.loads(text)


def current_scan(conn: db.Connection, chapter: db.Row, *, clip_sha: str = "") -> db.Row | None:
    """LEGACY (drop in Phase 5): return the chapter's legacy `junk_scan` row when current (`workflow.scanned_sql`)."""
    current = workflow.scanned_sql(sql.Identifier("c"), clip_sha)
    query = sql.SQL("SELECT s.* FROM chapter c JOIN junk_scan s ON s.chapter_id = c.id WHERE c.id = %s AND {}")
    return conn.execute(query.format(current), (chapter["id"],)).fetchone()


type Memo = dict[tuple[str, str], db.Row | None]  # a legacy decide's lookups: (unit kind, key text) -> deciding row


class DecideInputs(NamedTuple):
    """LEGACY (drop in Phase 5): a legacy decide's inputs minus its scan."""

    decide_unit: store.DecideUnit
    memo: Memo
    watermarks: list[str]
    cuts: list[db.Row]
    decisions: store.Decisions
    semantic: tuple[str, ml_scorer.SemanticLookup] | None = None


def decide_inputs(
    conn: db.Connection,
    decisions: store.Decisions,
    *,
    semantic: tuple[str, ml_scorer.SemanticLookup] | None = None,
) -> DecideInputs:
    """LEGACY (drop in Phase 5): return a legacy decide's inputs over a series' legacy decisions."""
    memo: Memo = {}

    def decide_unit(kind: str, text: str) -> db.Row | None:
        if (kind, text) not in memo:
            memo[kind, text] = decisions.decide(kind, store.parse_key(kind, text))
        return memo[kind, text]

    known = conn.execute(
        "SELECT key FROM junk_watermark WHERE series_key = %s ORDER BY key", (decisions.series_key,)
    ).fetchall()
    return DecideInputs(decide_unit, memo, [r["key"] for r in known], decisions.cuts(), decisions, semantic)


class Verdict(NamedTuple):
    """LEGACY (drop in Phase 5): what a legacy decide makes of a stored `junk_scan`."""

    applied: chapter_scan.Applied
    members: list[strip_units.RestPiece]
    picks: list[candidates.Candidate]
    rows: list[db.Row | None]
    held: list[db.Row]


def verdict(
    conn: db.Connection,
    cfg: config.Config,
    sc: chapter_scan.Scan,
    inputs: DecideInputs,
    render: Callable[[int, int], Image.Image] | None,
) -> Verdict:
    """LEGACY (drop in Phase 5): compute a legacy verdict over a stored `junk_scan`; writes nothing."""
    decisions = inputs.decisions
    words = ocr.word_lists(cfg["junk"])
    opts = chapter_scan.ApplyOptions(inputs.watermarks, inputs.cuts, render, words)
    applied = chapter_scan.apply(sc, inputs.decide_unit, opts)
    applied = applied._replace(
        watermarks=own_watermarks(applied.watermarks, applied.edit["strip_removed"], inputs.memo)
    )
    members = strip_units.rest_members(applied.rest, lambda sig: decisions.judged_keep(images.sig_from_str(sig)))
    if applied.problem:
        return Verdict(applied, members, [], [], [])
    lookup = inputs.semantic[1] if inputs.semantic is not None and sc.get("clip_sha") == inputs.semantic[0] else None
    picks = candidates.select(conn, decisions.series_key, applied.undecided, words, semantic=lookup)
    limit = cfg["junk"]["review_limit"]
    rows = [candidates.find(conn, decisions, p["kind"], p["key"]) for p in picks]
    held = [r for r in rows if r is not None and (r["verdict"] == "unsure" or candidates.stuck(r, limit))]
    return Verdict(applied, members, picks, rows, held)


def own_watermarks(found: Sequence[str], removed: Sequence[legacy_types.RemovedRange], memo: Memo) -> list[str]:
    """LEGACY (drop in Phase 5): return watermark keys found without agreement-only or ML-only rows."""
    rows = _removing(removed, memo)
    excluded = {r["key"] for _, r in rows if store.agreeing(r) or r["decider"] == store.ML} - {
        r["key"] for _, r in rows if not store.agreeing(r) and r["decider"] != store.ML
    }
    return [k for k in found if k not in excluded]


def _removing(removed: Sequence[legacy_types.RemovedRange], memo: Memo) -> list[tuple[str, db.Row]]:
    out: list[tuple[str, db.Row]] = []
    for r in removed:
        for kind in ("block", "probe"):
            row = memo.get((kind, r["hash"])) if "hash" in r else None
            if row is not None and row["id"] == r.get("decision"):
                out.append((kind, row))
                break
    return out


def bundle_record(
    picks: Sequence[candidates.Candidate], ids: Sequence[int | None], members: Sequence[strip_units.RestPiece]
) -> list[candidates.Bundle]:
    """LEGACY (drop in Phase 5): return a chapter's rest-of-card bundle as `junk_scan.bundles` records it."""
    rows = {(m["start"], m["end"]) for m in members}
    found: set[int] = set()
    for p, i in zip(picks, ids, strict=True):
        unit = p["unit"]
        if i is not None and p["kind"] == "piece" and "start" in unit and (unit["start"], unit["end"]) in rows:
            found.add(i)
    return [{"ids": sorted(found), "size": len(members)}] if found else []


HELD_CANDIDATE = "junk candidate "


def held_reason(rows: Sequence[db.Row], limit: int, bundles: Iterable[candidates.Bundle]) -> str:
    """LEGACY (drop in Phase 5): return needs_human reason naming held legacy candidates."""
    parts = [
        HELD_CANDIDATE
        + "; candidate ".join(
            f"{r['id']} ({r['kind']}): "
            + ("Claude was unsure" if r["verdict"] == "unsure" else f"undecided after {limit} reviews")
            for r in rows
        )
    ]
    held = {r["id"] for r in rows}
    for b in bundles:
        if b["size"] > 1 and held & set(b["ids"]):
            ids = " ".join(map(str, b["ids"]))
            parts.append(
                f"rest of card {ids}: judge them together (junk decide {ids} junk|keep), or for junk among content"
                " junk cut CHAPTER:A:B --record DIGEST and keep the content members"
            )
    return "; ".join(parts) + " -> junk decide ID junk|keep, then retry"


def wait_state(conn: db.Connection, row: db.Row, limit: int) -> bool | workflow.NeedsHuman:
    """LEGACY (drop in Phase 5): return whether a legacy `junk_scan` wait is over; reads only."""
    ids = _candidate_ids(row["candidates"])
    held: list[db.Row] = []
    decisions = store.by_series(conn)
    by_id = {c["id"]: c for c in conn.execute("SELECT * FROM junk_candidate WHERE id = ANY(%s)", (ids,)).fetchall()}
    for cid in ids:
        c = by_id.get(cid)
        if c is None:
            return True
        if store.unsignable(c["kind"], c["key"]):
            return True
        if decisions(c["series_key"]).decide(c["kind"], store.parse_key(c["kind"], c["key"])) is not None:
            return True
        if c["verdict"] == "unsure" or candidates.stuck(c, limit):
            held.append(c)
    if held:
        return workflow.NeedsHuman(held_reason(held, limit, candidates.read_bundles(row["bundles"])))
    return not ids


BAR_W, BAR_LANE = 6, 14  # px: the red bar beside a strip unit's rows in its context image, and its lane
BOX_W = 4  # px: the red box round a page unit (its page, or a band) in its context image
PAGE_CONTEXT_H, PAGE_GAP = 800, 8  # px: a page unit's context pages' height (at most) and the gap between them


def removed_label(r: candidates.Removed) -> str:
    """Return a removed range's label on a candidate's context: its rows and its decision, or its rule."""
    return f"removed {r['start']}:{r['end']} " + (f"decision {r['decision']}" if "decision" in r else r["why"])


def strip_context(
    im: Image.Image, window: strip.Rows, unit: strip.Rows, removed: Sequence[candidates.Removed]
) -> Image.Image:
    """Return a strip unit's context image: rows `window` (im), the unit marked by a red bar on the left."""
    labelled = [((r["start"], r["end"]), removed_label(r)) for r in removed]
    right = sheet_draw.lane_width([t for _, t in labelled]) if labelled else 0
    w, h = im.size
    lanes = BAR_LANE + right
    by_area = (math.sqrt((lanes * h) ** 2 + 4 * w * h * groups.SHEET_PIXELS) - lanes * h) / (2 * w * h)
    scale = min(1.0, (candidates.UNIT_WIDTH - lanes) / w, groups.SHEET_LONG_EDGE / h, by_area)
    pg = sheet_draw.SheetPage(window[0], window[1], scale, _px(h * scale))
    strip_im = im.convert("RGB").resize((_px(w * scale), pg.height))
    strip_im = sheet_draw.washed(strip_im, pg, anchored.merged(r for r, _ in labelled))
    out = Image.new("RGB", (BAR_LANE + strip_im.width + right, pg.height), "white")
    out.paste(strip_im, (BAR_LANE, 0))
    draw = ImageDraw.Draw(out)
    x0 = (BAR_LANE - BAR_W) // 2
    draw.rectangle((x0, pg.y(unit[0]), x0 + BAR_W - 1, max(pg.y(unit[0]), pg.bottom(unit[1]))), fill=sheet_draw.RED)
    sheet_draw.removed_labels(draw, pg, labelled, BAR_LANE + strip_im.width)
    return out


def _px(size: float) -> int:
    """Return a scaled size in whole pixels, rounded down (so a bound it was scaled to holds), at least 1."""
    return max(1, int(size + 1e-6))


def page_context(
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
    h = _px(min(PAGE_CONTEXT_H, (candidates.UNIT_WIDTH - gaps) / sum(im.width / im.height for _, im in near)))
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
