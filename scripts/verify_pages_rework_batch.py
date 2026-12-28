"""Read-only verification gate for a `pages`-layout glued-card rework batch.

Check A (removed-content sheets): for every confirmed target file whose current dossier has `decided_at >= --since`,
renders every `remove_rows` / `remove_page` op out of the retained pre-edit CBZ (`published_file.previous` or
`published_file.original`, selected strictly by `archive.digest_or_none(...) == dossier.content_digest`). Fails with a
non-zero exit code if any dossier with removed ops lacks a readable archive matching its `content_digest`.

Check B (remaining glued cards): runs `ocr.primary_lines` + `subsplit.find_subsplit` (with `keys.wording_key`,
`auto_rules.matches_junk_domain`, and `staff_credits.runs_over`) on the first and last pages of each confirmed batch
file's finished library CBZ and writes `--out/summary.json`. Missing or unreadable library CBZs are recorded as errors.
"""

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image

from manga_pipeline import archive, config, db, images, settings, workflow
from manga_pipeline.convert import plan
from manga_pipeline.db import sql
from manga_pipeline.junk import (
    auto_rules,
    canvas,
    decision_store,
    junk_domains,
    keys,
    ocr,
    propose,
    segment,
    staff_credits,
    subsplit,
)
from scripts import queue_pages_rework

REMOVED_CONTEXT_PX = 24
ROWS_PAIR_LEN = 2


class RemovedOp(NamedTuple):
    """1 `remove_rows` or `remove_page` op parsed from a dossier's `document['edit']['ops']`."""

    op: str
    page: int
    rows: tuple[int, int] | None


def parse_removed_ops(document: object) -> list[RemovedOp]:
    """Extract `remove_rows` and `remove_page` ops from a decoded dossier `document` dict."""
    if not queue_pages_rework.is_str_dict(document):
        return []
    edit_obj = document.get("edit")
    if not queue_pages_rework.is_str_dict(edit_obj):
        return []
    ops_obj = edit_obj.get("ops")
    if not queue_pages_rework.is_obj_list(ops_obj):
        return []
    out: list[RemovedOp] = []
    for item in ops_obj:
        if not queue_pages_rework.is_str_dict(item):
            continue
        op = item.get("op")
        page = item.get("page")
        if isinstance(page, bool) or not isinstance(page, int):
            continue
        if op == "remove_page":
            out.append(RemovedOp("remove_page", page, None))
        elif op == "remove_rows":
            rows = item.get("rows")
            if (
                queue_pages_rework.is_obj_list(rows)
                and len(rows) == ROWS_PAIR_LEN
                and isinstance(rows[0], int)
                and not isinstance(rows[0], bool)
                and isinstance(rows[1], int)
                and not isinstance(rows[1], bool)
            ):
                out.append(RemovedOp("remove_rows", page, (rows[0], rows[1])))
    return out


def select_pre_edit_archive(
    cfg: config.Config,
    row: db.Row,
    expected_digest: str,
) -> tuple[Path, str] | None:
    """Return `(local_path, label)` for `previous` or `original` whose `pages_digest` matches `expected_digest`."""
    for col in ("previous", "original"):
        stored = row[col]
        if not stored or not isinstance(stored, str):
            continue
        try:
            local = config.to_local(cfg, stored)
        except config.PathError:
            continue
        if not local.is_file():
            continue
        digest = archive.digest_or_none(local)
        if digest == expected_digest:
            return local, col
    return None


def _render_removed_ops(
    archive_path: Path,
    file_id: int,
    dossier_id: int,
    ops: Sequence[RemovedOp],
    out_dir: Path,
) -> list[str]:
    rendered: list[str] = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        names = archive.archive_pages(zf.namelist())
        for idx, rop in enumerate(ops):
            if not (0 <= rop.page < len(names)):
                msg = f"file {file_id} dossier {dossier_id}: removed op page {rop.page} out of range (0..{len(names)})"
                raise ValueError(msg)
            im, _ = images.open_image(zf.read(names[rop.page]))
            rgb = im.convert("RGB")
            if rop.rows is None:
                crop = rgb
            else:
                y0 = max(0, rop.rows[0] - REMOVED_CONTEXT_PX)
                y1 = min(rgb.height, rop.rows[1] + REMOVED_CONTEXT_PX)
                crop = rgb.crop((0, y0, rgb.width, max(y0 + 1, y1)))
            dest = out_dir / f"fid_{file_id}_d_{dossier_id}_p_{rop.page}_{idx}.png"
            crop.save(dest, "PNG")
            rendered.append(str(dest))
    return rendered


def load_batch_rows(
    conn: db.Connection,
    cfg: config.Config,
    spec: queue_pages_rework.TargetSpec,
    since: str,
) -> tuple[list[db.Row], list[db.Row]]:
    """Load `(batch_rows, new_dossier_rows)` for confirmed, in-scope, `pages`-layout files matching `spec`."""
    since_utc = queue_pages_rework.parse_since(since)
    params: dict[str, object] = dict(workflow.scope_params(cfg))
    target_clause = queue_pages_rework.target_where_sql(spec, params)
    if target_clause is None:
        return [], []
    where_parts: list[sql.Composable] = [
        sql.SQL("p.state = 'confirmed'"),
        sql.SQL("p.origin <> 'library'"),
        sql.SQL("sc.layout = 'pages'"),
        workflow.SCOPE,
        target_clause,
    ]
    query = sql.SQL(
        """SELECT p.id, p.series_id, p.library_path, p.previous, p.original, p.median_page_width,
                  p.junk_dossier, s.rules_key, sc.page_aspect,
                  d.id AS dossier_id, d.content_digest, d.decided_at, d.document,
                  EXISTS (
                      SELECT 1 FROM judged_unit ju
                      WHERE ju.dossier_id = p.junk_dossier
                        AND ju.nature = 'contains junk'
                        AND ju.resolution = 'kept'
                  ) AS has_cj_kept
           FROM published_file p
           JOIN series s ON s.id = p.series_id
           JOIN series_conversion sc ON sc.series_id = s.id
           LEFT JOIN dossier d ON d.id = p.junk_dossier
           WHERE {where}
           ORDER BY s.id, p.id"""
    ).format(where=sql.SQL(" AND ").join(where_parts))
    all_rows = conn.execute(query, params).fetchall()
    filtered: list[db.Row] = []
    for r in all_rows:
        is_new = r["dossier_id"] is not None and str(r["decided_at"]) >= since_utc
        if spec.series_widths is not None and not is_new and not bool(r["has_cj_kept"]):
            wanted = spec.series_widths.get(int(r["series_id"]), frozenset())
            mw = r["median_page_width"]
            if mw is not None and queue_pages_rework.width_bucket(int(mw)) not in wanted:
                continue
        filtered.append(r)
    new_dossiers = [r for r in filtered if r["dossier_id"] is not None and str(r["decided_at"]) >= since_utc]
    return filtered, new_dossiers


def check_a_removed_sheets(
    cfg: config.Config,
    new_dossier_rows: Sequence[db.Row],
    sheets_dir: Path,
) -> tuple[list[str], list[str]]:
    """Render every removed op from its digest-matched pre-edit CBZ; return `(rendered_paths, errors)`."""
    sheets_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[str] = []
    errs: list[str] = []
    for row in new_dossier_rows:
        fid = int(row["id"])
        did = int(row["dossier_id"])
        doc_obj: object = json.loads(row["document"]) if isinstance(row["document"], str) else row["document"]
        ops = parse_removed_ops(doc_obj)
        if not ops:
            continue
        expected = str(row["content_digest"])
        picked = select_pre_edit_archive(cfg, row, expected)
        if picked is None:
            errs.append(f"file {fid} dossier {did}: no readable previous/original matches digest {expected}")
            continue
        archive_path, _label = picked
        try:
            rendered.extend(_render_removed_ops(archive_path, fid, did, ops, sheets_dir))
        except (*images.DECODE_ERRORS, OSError, ValueError, zipfile.BadZipFile) as exc:
            errs.append(f"file {fid} dossier {did}: failed rendering removed ops: {exc}")
    return rendered, errs


class _ScanEnv(NamedTuple):
    dec_index: decision_store.Index
    words: ocr.WordLists
    domains: tuple[str, ...]
    device: str
    model_dir: Path


def _scan_one_cbz_edges(local: Path, row: db.Row, env: _ScanEnv) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    aspects = plan.read_page_aspect(int(row["series_id"]), row["page_aspect"]) if row["page_aspect"] else None
    decs = decision_store.Decisions.of_index(env.dec_index, str(row["rules_key"]))
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        page_paths: list[str] = []
        with zipfile.ZipFile(local, "r") as zf:
            names = archive.archive_pages(zf.namelist())
            for k, name in enumerate(names):
                outp = tdp / f"{k:04d}{Path(name).suffix or '.img'}"
                outp.write_bytes(zf.read(name))
                page_paths.append(str(outp))
        if not page_paths:
            return []
        sizes = [images.page_size(p) for p in page_paths]
        seg = segment.segment_chapter(page_paths, names, sizes, layout="pages", aspects=aspects)
        cv = seg.cv
        if not cv.pages:
            return []
        render_cache: dict[str, Image.Image] = {}
        ocr_cache: dict[tuple[int, int, bytes], list[ocr.Line]] = {}

        def ocr_lines_fn(im: Image.Image) -> list[ocr.Line]:
            digest = hashlib.blake2b(im.tobytes(), digest_size=16).digest()
            key = (im.width, im.height, digest)
            cached = ocr_cache.get(key)
            if cached is None:
                cached = ocr.primary_lines(im, env.device, env.model_dir)
                ocr_cache[key] = cached
            return cached

        def credits_fn(
            c: canvas.Canvas,
            banner_rows: tuple[int, int],
            cache: dict[str, Image.Image],
        ) -> list[staff_credits.CreditRun]:
            return staff_credits.runs_over(
                lambda a, b: canvas.render_rows(c, a, b, cache),
                (c.width, c.height),
                [banner_rows],
                env.device,
            )

        sub_ctx = subsplit.SubsplitContext(
            cv=cv,
            canvas_seams=seg.canvas_seams,
            decisions=decs,
            words=env.words,
            domains=env.domains,
            ocr_lines_fn=ocr_lines_fn,
            staff_credits_fn=credits_fn,
            render_cache=render_cache,
        )
        seen_idx: set[int] = set()
        for pos, pidx in (("first", 0), ("last", len(cv.pages) - 1)):
            if pidx in seen_idx:
                continue
            seen_idx.add(pidx)
            p = cv.pages[pidx]
            u0, u1 = p["top"], p["top"] + p["th"]
            im = canvas.render_rows(cv, u0, u1, render_cache)
            text = "\n".join(txt for _, _, txt in ocr_lines_fn(im))
            ev = propose.UnitEvidence(
                ocr_text=text,
                wording=keys.wording_key(text),
                unit_height=propose.norm_height(u1 - u0, cv.width),
                text_hits=(),
                domain_hit=auto_rules.matches_junk_domain(text, env.domains),
                qr_urls=(),
                qr_junk=False,
                clip_b64=None,
                semantic_hit=False,
                semantic_reasons=(),
                band_metrics=None,
            )
            cand = subsplit.find_subsplit(sub_ctx, (u0, u1), ev)
            if cand is not None:
                findings.append(
                    {
                        "file_id": int(row["id"]),
                        "series_id": int(row["series_id"]),
                        "edge": pos,
                        "split_row": cand.split_row,
                        "seam_kind": cand.seam_kind,
                        "reason": cand.reason,
                    }
                )
    return findings


def check_b_remaining_cards(
    cfg: config.Config,
    rows: Sequence[db.Row],
    dec_index: decision_store.Index,
) -> tuple[list[dict[str, object]], list[str]]:
    """Scan `first` and `last` pages of confirmed batch CBZs; return `(findings, errors)`."""
    env = _ScanEnv(
        dec_index=dec_index,
        words=ocr.word_lists(cfg["junk"]),
        domains=tuple(junk_domains.PURE_JUNK_DOMAINS),
        device=str(cfg["junk"]["ocr_device"]),
        model_dir=ocr.models_dir(cfg),
    )
    findings: list[dict[str, object]] = []
    errs: list[str] = []
    for row in rows:
        fid = int(row["id"])
        try:
            local = config.to_local(cfg, str(row["library_path"]))
        except config.PathError as exc:
            errs.append(f"file {fid}: unusable library_path: {exc}")
            continue
        if not local.is_file():
            errs.append(f"file {fid}: missing library CBZ {local}")
            continue
        try:
            findings.extend(_scan_one_cbz_edges(local, row, env))
        except (*images.DECODE_ERRORS, OSError, ValueError, zipfile.BadZipFile) as exc:
            errs.append(f"file {fid}: failed scanning {local}: {exc}")
    return findings, errs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `scripts.verify_pages_rework_batch`."""
    parser = argparse.ArgumentParser(description="Verify a finished pages glued-card rework batch.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml (default: project config).")
    parser.add_argument("--since", required=True, help="ISO timestamp with timezone matching the rework batch.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--series", nargs="+", type=int, help="Series ids in the batch.")
    group.add_argument("--files-json", type=Path, help="JSON list of {file_id} or {series_widths: {sid: [w...]}}.")
    parser.add_argument("--out", type=Path, required=True, help="Output folder for removed_sheets/ and summary.json.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `python -m scripts.verify_pages_rework_batch`."""
    args = parse_args(argv)
    try:
        spec = queue_pages_rework.load_target_spec(series_ids=args.series, files_json=args.files_json)
        since_utc = queue_pages_rework.parse_since(str(args.since))
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    cfg = settings.load(config.load_machine(args.config))
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    with db.read_only_snapshot(cfg) as conn:
        batch_rows, new_dossier_rows = load_batch_rows(conn, cfg, spec, since_utc)
        dec_index = decision_store.index(conn)
    rendered, check_a_errs = check_a_removed_sheets(cfg, new_dossier_rows, out_dir / "removed_sheets")
    remaining, check_b_errs = check_b_remaining_cards(cfg, batch_rows, dec_index)
    all_errs = [*check_a_errs, *check_b_errs]
    if not new_dossier_rows:
        all_errs.append(f"0 new dossiers found since {since_utc}")
    summary: dict[str, object] = {
        "since": since_utc,
        "batch_files": len(batch_rows),
        "new_dossiers": len(new_dossier_rows),
        "removed_sheets": len(rendered),
        "check_a_errors": check_a_errs,
        "check_b_errors": check_b_errs,
        "check_b_remaining": remaining,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"verified: {len(batch_rows)} file(s), {len(new_dossier_rows)} new dossier(s), "
        f"{len(rendered)} removed sheet(s), {len(all_errs)} error(s), {len(remaining)} remaining glued card(s)\n"
    )
    for err in all_errs:
        sys.stderr.write(f"ERROR: {err}\n")
    return 1 if all_errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
