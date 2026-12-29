"""End-to-end checks of reach, rework, restores, the resolver and the infill audit (8 checks, offline).

Covers:
1. Decision change (`redecide.redecide`) populates `reach` for matching confirmed published files.
2. `export.drain_reach` rebuilds a file with an on-disk `original` and reworks a file without one under dual caps of
   `export.rewrites_open`.
3. Reworked file carries cumulative `junk`, lowered `pages_out`, and byte-identical untouched pages.
4. `restore.run` + `rewrite.finish_all` restores the previous `junk_dossier` and bytes.
5. `export.clean_dossiers` deletes an unnamed dossier and its `infill-audit/` folder while keeping current,
   `previous_values`, and `pending_copy` dossiers.
6. Resolver (`resolve_run.run` with mocked Claude CLI invoking real `manga_pipeline.cli junk cut --file ...`) cuts a
   `kept` `contains junk` unit on a post-retention library file -> `reach` -> rework removes rows & clears `kept`.
7. `reach.answer_infill_audit(..., 'bad')` disables infill via an undoable act and reaches retained-original files only.
8. Resolver attempting a `staff_credits` cut is blocked (`--apply-if-clean` warning, `--record` refused exit 2), records
   `resolver_attempt`, and never sets `needs_human`.
"""

import copy
import dataclasses
import io
import json
import os
import secrets
import sys
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import (
    archive,
    comicinfo,
    config,
    db,
    edit,
    export,
    images,
    names,
    process,
    restore,
    rework,
    rewrite,
    workflow,
)
from manga_pipeline.junk import (
    badges,
    decision_store,
    dossier_store,
    ocr,
    reach,
    redecide,
    resolve_run,
    resolver_store,
)

from tests.builders import add_series
from tests.fakes.kavita import FakeKavita
from tests.test_junk_stage import Site
from tests.timing import budget


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Site:
    """Provide an isolated share, scratch folder, and test database."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    monkeypatch.setattr(ocr, "lines", lambda _im, _device: [])
    return Site(tmp_path, monkeypatch)


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _banner_page(height: int = 1200, width: int = 400, *, y: int = 100, banner_h: int = 80) -> np.ndarray:
    page = np.full((height, width, 3), 255, np.uint8)
    by0, by1 = y + 10, y + banner_h - 10
    page[by0 : by0 + 14, 100:300] = 15
    page[by1 - 14 : by1, 120:280] = 50
    page[by0:by1, 100:114] = 15
    page[by0:by1, 286:300] = 30
    page[by0:by1, 175:195] = 65
    return page


def _noise_page(seed: int, width: int = 400, height: int = 600) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(30, 225, size=(height, width, 3), dtype=np.uint8)


def _write_cbz(path: Path, pages: list[tuple[str, bytes]], *, series: str = "Alpha", number: str = "1") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: dict[str, str | int | None] = {
        "Series": series,
        "Volume": "1",
        "Number": number,
        "Title": f"Chapter {number}",
        "PageCount": len(pages),
    }
    page_els: list[dict[str, str]] = []
    for idx, (_name, raw) in enumerate(pages):
        w, h = Image.open(io.BytesIO(raw)).size
        page_els.append({"Image": str(idx), "ImageSize": str(len(raw)), "ImageWidth": str(w), "ImageHeight": str(h)})
    archive.write(path, [*pages, (archive.COMICINFO, comicinfo.build(fields, page_els))])
    digest = archive.pages_digest(path)
    assert digest is not None
    return digest


def _member_bytes(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path, "r") as zf:
        return {name: zf.read(name) for name in zf.namelist()}


def _ident(num: str) -> str:
    return names.identity(names.parse(f"Ch.{num}", num))


def _seed_series(
    conn: db.Connection,
    cfg: config.Config,
    name: str = "Alpha",
    layout: str = "pages",
    *,
    page_aspect: str | None = None,
) -> int:
    sid = add_series(conn, name)
    folder = f"library/{name}"
    (config.abs_path(cfg["paths"]["library"]) / name).mkdir(parents=True, exist_ok=True)
    with db.transaction(conn):
        conn.execute(
            "UPDATE series SET rules_key = %s, folder = %s, kavita_series_id = %s, status = 'ok', "
            "comicinfo_series = %s WHERE id = %s",
            (name, folder, sid, name, sid),
        )
        aspect_origin = "record" if page_aspect is not None else None
        conn.execute(
            "INSERT INTO series_conversion (series_id, layout, origin, page_aspect, aspect_origin)"
            " VALUES (%s, %s, 'computed', %s, %s)",
            (sid, layout, page_aspect, aspect_origin),
        )
    return sid


class _PubSpec(NamedTuple):
    sid: int
    series: str
    number: str
    pages: list[tuple[str, bytes]]
    with_original: bool = False
    junk_val: float | None = 1.0


def _seed_pub_file(conn: db.Connection, cfg: config.Config, spec: _PubSpec) -> tuple[int, Path, str]:
    lib_path = config.abs_path(cfg["paths"]["library"]) / spec.series / f"Vol.1 Ch.{spec.number}.cbz"
    digest = _write_cbz(lib_path, spec.pages, series=spec.series, number=spec.number)
    orig_stored: str | None = None
    source_name: str | None = None
    if spec.with_original:
        source_name = f"Ch.{spec.number}"
        orig_path = config.abs_path(cfg["paths"]["retention"]) / "Src" / spec.series / f"{source_name}.cbz"
        _write_cbz(orig_path, spec.pages, series=spec.series, number=spec.number)
        orig_stored = config.to_stored(cfg, orig_path)
    with db.transaction(conn):
        pf_id = int(
            db.one_row(
                conn,
                """INSERT INTO published_file (
                    series_id, identity, library_path, size, state, origin, original, source,
                    source_name, comicinfo_series, comicinfo_volume, comicinfo_number, comicinfo_title,
                    pages_out, junk, kind, volume_source
                ) VALUES (
                    %s, %s, %s, %s, 'confirmed', 'pipeline', %s, %s,
                    %s, %s, 1, %s, %s, %s, %s, 'main', 'filename'
                ) RETURNING id""",
                (
                    spec.sid,
                    _ident(spec.number),
                    config.to_stored(cfg, lib_path),
                    lib_path.stat().st_size,
                    orig_stored,
                    "Src" if spec.with_original else None,
                    source_name,
                    spec.series,
                    spec.number,
                    f"Chapter {spec.number}",
                    len(spec.pages),
                    spec.junk_val,
                ),
            )[0]
        )
    return pf_id, lib_path, digest


def _insert_decision(conn: db.Connection, write: decision_store.DecisionWrite) -> int:
    act = decision_store.new_act(conn, write.command or "seed", write.decided_at)
    res = decision_store.upsert(conn, write, act_id=act)
    assert res.decision_id is not None
    return res.decision_id


def _seed_dossier(
    conn: db.Connection,
    series_key: str,
    digest: str,
    *,
    judged_units: tuple[dossier_store.JudgedUnitDraft, ...] = (),
    infill_audits: tuple[dossier_store.InfillAuditDraft, ...] = (),
) -> int:
    resolutions = {"kept": sum(1 for u in judged_units if u.resolution == "kept")} if judged_units else {}
    natures = dict(Counter(u.nature for u in judged_units))
    with db.transaction(conn):
        return dossier_store.save_dossier(
            conn,
            dossier_store.DossierDraft(
                series_key=series_key,
                chapter_id=None,
                content_digest=digest,
                decided_at=db.now(conn),
                rounds=1,
                units=len(judged_units),
                proposals=len(judged_units),
                natures=natures,
                resolutions=resolutions,
                segment_version=3,
                ocr_version="v1",
                document={"edit": {"version": edit.EDIT_VERSION, "ops": []}},
                judged_units=judged_units,
                infill_audits=infill_audits,
            ),
        )


def _write_exe(tmp_path: Path, name: str, script: Path) -> Path:
    if os.name == "nt":
        exe = tmp_path / f"{name}.cmd"
        exe.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        return exe
    exe = tmp_path / name
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
    exe.chmod(0o755)
    return exe


def _kavita_for(cfg: config.Config, conn: db.Connection, sid: int, series_name: str) -> FakeKavita:
    lib_root = config.abs_path(cfg["paths"]["library"]).as_posix()
    kav = FakeKavita({cfg["kavita"]["library_id"]: lib_root}, {lib_root: lib_root})
    kid = kav.add_series(series_name, series_name)
    with db.transaction(conn):
        conn.execute("UPDATE series SET kavita_series_id = %s WHERE id = %s", (kid, sid))
    return kav


def _run_rework_chapter(export_ctx: workflow.Context, ch_id: int) -> None:
    proc_ctx = workflow.context(export_ctx.cfg, export_ctx.conn, "process")
    workflow.drain(proc_ctx, process.STAGES)
    workflow.drain(export_ctx, {"comicinfo": rework.comicinfo_run})
    workflow.drain(export_ctx, {"publish": rework.publish_run})
    rewrite.finish_all(export_ctx)
    ch = db.one_row(
        export_ctx.conn, "SELECT stage, status, waiting_on, last_error FROM chapter WHERE id = %s", (ch_id,)
    )
    assert ch["status"] == "done", dict(ch)


def _check_gc_and_restore(
    ctx: workflow.Context,
    targets: tuple[int, int, Path, bytes],
    dossiers: tuple[int, int, int, str],
) -> None:
    pf_orig, pf_noorig, lib_noorig, orig_p1_bytes = targets
    old_dossier, new_dossier, unnamed_dossier, d_orig = dossiers
    cfg, conn = ctx.cfg, ctx.conn
    dead_audit_dir = config.abs_path(cfg["paths"]["candidates"]) / "infill-audit" / "dead"
    dead_audit_dir.mkdir(parents=True, exist_ok=True)
    (dead_audit_dir / "before.png").write_bytes(b"b")
    (dead_audit_dir / "after.png").write_bytes(b"a")
    pending_only_dossier = _seed_dossier(conn, "Alpha", d_orig)
    with db.transaction(conn):
        conn.execute(
            "UPDATE published_file SET pending_path = library_path, pending_staged = 'staging/pending.cbz',"
            " pending_step = 0, pending_copy = %s WHERE id = %s",
            (json.dumps({"rework": True, "values": {"junk_dossier": pending_only_dossier}}), pf_orig),
        )
    export.clean_dossiers(ctx)
    kept_ids = {int(r[0]) for r in conn.execute("SELECT id FROM dossier").fetchall()}
    assert unnamed_dossier not in kept_ids
    assert not dead_audit_dir.exists()
    assert {old_dossier, new_dossier, pending_only_dossier} <= kept_ids

    with db.transaction(conn):
        conn.execute(
            "UPDATE published_file SET pending_path = NULL, pending_staged = NULL,"
            " pending_step = NULL, pending_copy = NULL WHERE id = %s",
            (pf_orig,),
        )
    ctx.kavita.scan_library(cfg["kavita"]["library_id"])
    assert isinstance(ctx.kavita, FakeKavita)
    ctx.kavita.run_scans()
    rewrite.restore_all(ctx)
    assert restore.run(ctx, [pf_noorig]) == (1, [])
    rewrite.finish_all(ctx)
    restored = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (pf_noorig,))
    assert restored["junk_dossier"] == old_dossier
    assert restored["pages_out"] == 2
    assert float(restored["junk"]) == 2.0
    assert _member_bytes(lib_noorig)["001.png"] == orig_p1_bytes


@budget(load="db", seconds=3)
def test_checks_1_to_5_reach_drain_rework_restore_and_dossier_gc(site: Site) -> None:
    """Checks 1-5: decision change -> reach, drain_reach dual caps, rework metrics/bytes, restore, clean_dossiers."""
    cfg = copy.deepcopy(site.cfg)
    cfg["export"]["rewrites_open"] = 1
    p0, p1 = _noise_page(1, height=600), _noise_page(2, height=600)
    p0[-20:, :] = 255
    p1[:20, :] = 255
    pages = [("000.png", _png_bytes(p0)), ("001.png", _png_bytes(p1))]
    sig_p1 = images.sig_to_str(images.signature(Image.fromarray(p1)))

    with closing(db.connect(cfg)) as conn:
        sid = _seed_series(conn, cfg, "Alpha", "pages", page_aspect=json.dumps([1.5]))
        pf_orig, _lib_orig, d_orig = _seed_pub_file(conn, cfg, _PubSpec(sid, "Alpha", "1", pages, with_original=True))
        pf_noorig, lib_noorig, d_noorig = _seed_pub_file(
            conn, cfg, _PubSpec(sid, "Alpha", "2", pages, with_original=False, junk_val=2.0)
        )
        pf_noorig2, _lib_noorig2, _d_noorig2 = _seed_pub_file(
            conn, cfg, _PubSpec(sid, "Alpha", "3", pages, with_original=False, junk_val=0.0)
        )
        old_dossier = _seed_dossier(conn, "Alpha", d_noorig)
        with db.transaction(conn):
            dec_content = _insert_decision(
                conn,
                decision_store.DecisionWrite(
                    series_key="Alpha",
                    nature="content",
                    determiner="human",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("signature", sig_p1),),
                    command="seed",
                ),
            )
            conn.execute(
                "INSERT INTO sighting (series_key, identity, key_kind, key_value) "
                "VALUES ('Alpha', %s, 'signature', %s), ('Alpha', %s, 'signature', %s),"
                " ('Alpha', %s, 'signature', %s)",
                (_ident("1"), sig_p1, _ident("2"), sig_p1, _ident("3"), sig_p1),
            )
        unnamed_dossier = _seed_dossier(
            conn,
            "Alpha",
            d_noorig,
            judged_units=(
                dossier_store.JudgedUnitDraft(
                    unit_no=0,
                    key_kind="signature",
                    key_value=sig_p1,
                    nature="junk",
                    determiner="human",
                    decision_id=dec_content,
                    resolution="infilled",
                ),
            ),
            infill_audits=(
                dossier_store.InfillAuditDraft(unit_no=0, decision_id=dec_content, images="infill-audit/dead"),
            ),
        )
        with db.transaction(conn):
            conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (old_dossier, pf_noorig))

        # Check 1: decision change populates reach for all 3 confirmed published files.
        redecide.redecide(conn, [dec_content], "junk", db.now(conn))
        reached = reach.list_open(conn)
        assert {e.published_file_id: e.has_original for e in reached} == {
            pf_orig: True,
            pf_noorig: False,
            pf_noorig2: False,
        }

        # Check 2: drain_reach dispatches 1 rebuild + 1 rework under dual caps of 1, leaving 2nd rework in reach.
        ctx = dataclasses.replace(workflow.context(cfg, conn, "export"), kavita=_kavita_for(cfg, conn, sid, "Alpha"))
        export.drain_reach(ctx)
        assert [e.published_file_id for e in reach.list_open(conn)] == [pf_noorig2]
        open_ch = conn.execute(
            "SELECT id, published_file_id, kind, content_digest FROM chapter WHERE status <> 'done'"
            " ORDER BY published_file_id"
        ).fetchall()
        assert len(open_ch) == 2
        rework_ch_id = int(next(r["id"] for r in open_ch if int(r["published_file_id"]) == pf_noorig))
        rebuild_row = next(r for r in open_ch if int(r["published_file_id"]) == pf_orig)
        assert rebuild_row["kind"] == "download"
        assert rebuild_row["content_digest"] is None

        # Check 3: rework removes page 1, keeps page 0 byte-identical, lowers pages_out, accumulates junk.
        _run_rework_chapter(ctx, rework_ch_id)
        after_row = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (pf_noorig,))
        assert after_row["pages_out"] == 1
        assert float(after_row["junk"]) == 3.0
        assert after_row["junk_dossier"] != old_dossier
        new_dossier = int(after_row["junk_dossier"])
        reworked_members = _member_bytes(lib_noorig)
        assert reworked_members["000.png"] == pages[0][1]
        assert "001.png" not in reworked_members
        assert after_row["previous_values"]["before"]["junk_dossier"] == old_dossier

        # Checks 4 & 5: clean_dossiers GC + restore previous junk_dossier.
        _check_gc_and_restore(
            ctx,
            (pf_orig, pf_noorig, lib_noorig, pages[1][1]),
            (old_dossier, new_dossier, unnamed_dossier, d_orig),
        )


@budget(load="subprocess", seconds=30)
def test_check_6_resolver_cuts_kept_unit_and_rework_clears_worklist(site: Site, tmp_path: Path) -> None:
    """Check 6: resolve_run cuts kept contains-junk unit on post-retention file -> reach -> rework clears kept."""
    banner = _banner_page()
    banner[300:, :] = _noise_page(99, width=400, height=900)
    story = _noise_page(7, width=400, height=1200)
    pages = [("000.png", _png_bytes(banner)), ("001.png", _png_bytes(story))]
    sig_str = images.sig_to_str(images.signature(Image.fromarray(banner)))

    with closing(db.connect(site.cfg)) as conn:
        sid = _seed_series(conn, site.cfg, "Alpha", "pages")
        pf_id, lib_path, digest = _seed_pub_file(
            conn, site.cfg, _PubSpec(sid, "Alpha", "1", pages, with_original=False, junk_val=0.0)
        )
        with db.transaction(conn):
            dec_id = _insert_decision(
                conn,
                decision_store.DecisionWrite(
                    series_key="Alpha",
                    nature="contains junk",
                    determiner="claude",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("signature", sig_str),),
                    command="seed",
                ),
            )
        old_dossier = _seed_dossier(
            conn,
            "Alpha",
            digest,
            judged_units=(
                dossier_store.JudgedUnitDraft(
                    unit_no=0,
                    key_kind="signature",
                    key_value=sig_str,
                    nature="contains junk",
                    determiner="claude",
                    decision_id=dec_id,
                    resolution="kept",
                    note="needs cut",
                ),
            ),
        )
        with db.transaction(conn):
            conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (old_dossier, pf_id))
        assert len(resolver_store.worklist(conn)) == 1

    token = secrets.token_hex(16)
    script = tmp_path / "mock_claude_cut.py"
    script.write_text(
        "\n".join(
            [
                "import json, os, shlex, subprocess, sys",
                "args = sys.argv[1:]",
                "allowed = args[args.index('--allowedTools') + 1 : args.index('--add-dir')]",
                "cut_rule = next(a for a in allowed if a.startswith('Bash(') and ' cut *)' in a)",
                "prefix = cut_rule[len('Bash(') : -len(' cut *)')]",
                "base = shlex.split(prefix)",
                "boot = (",
                "    'import runpy, sys; from tests.fakes import convert; '",
                "    'convert.install(setattr); sys.argv[0]=\"manga_pipeline.cli\"; '",
                '    \'runpy.run_module("manga_pipeline.cli", run_name="__main__")\'',
                ")",
                "cli_base = [base[0], '-c', boot, *base[3:]]",
                "for _ in ('preview', 'record'):",
                f"    c1 = subprocess.run([*cli_base, 'cut', '--file', '{pf_id}:0', '90:190',",
                f"                         '--resolves', '{dec_id}', '--apply-if-clean'],",
                "                        env=dict(os.environ), capture_output=True, text=True, encoding='utf-8')",
                "    assert c1.returncode == 0, c1.stderr + c1.stdout",
                "c2 = subprocess.run([*cli_base, 'resolve-record', '1', 'resolved'],",
                "                    env=dict(os.environ), capture_output=True, text=True, encoding='utf-8')",
                "assert c2.returncode == 0, c2.stderr + c2.stdout",
                "print(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False,",
                "                  'num_turns': 2, 'duration_ms': 50,",
                "                  'usage': {'input_tokens': 1, 'output_tokens': 1}, 'result': 'ok'}))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = copy.deepcopy(site.cfg)
    cfg["junk"]["claude_path"] = str(_write_exe(tmp_path, "claude-cut", script))
    cfg["junk"]["claude_token"] = token
    with closing(db.connect(cfg)) as conn:
        resolve_run.run(cfg, conn)
        assert db.one_row(conn, "SELECT count(*) FROM decision WHERE resolves = %s", (dec_id,))[0] == 1
        assert db.one_row(conn, "SELECT result FROM resolver_attempt WHERE series_key = 'Alpha'")[0] == "resolved"
        assert {e.published_file_id for e in reach.list_open(conn)} == {pf_id}
        assert db.one_row(conn, "SELECT count(*) FROM chapter WHERE status = 'needs_human'")[0] == 0

        ctx = workflow.context(cfg, conn, "export")
        ctx = dataclasses.replace(ctx, kavita=_kavita_for(cfg, conn, sid, "Alpha"))
        export.drain_reach(ctx)
        ch_id = int(db.one_row(conn, "SELECT id FROM chapter WHERE published_file_id = %s", (pf_id,))[0])
        _run_rework_chapter(ctx, ch_id)

        ch_after = db.one_row(
            conn, "SELECT stage, status, waiting_on, last_error, notes FROM chapter WHERE id = %s", (ch_id,)
        )
        qs = [dict(r) for r in conn.execute("SELECT id, series_key, reasons, meta FROM question").fetchall()]
        assert ch_after["status"] == "done", (dict(ch_after), qs)
        after = db.one_row(conn, "SELECT junk_dossier, pages_out FROM published_file WHERE id = %s", (pf_id,))
        assert after["junk_dossier"] != old_dossier
        assert after["pages_out"] == 2
        with zipfile.ZipFile(lib_path, "r") as zf:
            im0 = Image.open(io.BytesIO(zf.read("000.png")))
            assert im0.height < banner.shape[0]
        assert resolver_store.worklist(conn) == []


@budget(load="db")
def test_check_7_infill_audit_bad_disables_infill_and_reaches_retained_originals(site: Site) -> None:
    """Check 7: answer_infill_audit('bad') sets infill=False via act and reaches only files with on-disk originals."""
    pages = [("000.png", _png_bytes(_noise_page(11)))]
    arr = np.full((60, 60, 3), 255, dtype=np.uint8)
    arr[10:50, 10:50] = 30
    tpl_key = badges.search_key(badges.make(arr, (0, 0, 60, 60), 800, None))
    with closing(db.connect(site.cfg)) as conn:
        sid = _seed_series(conn, site.cfg, "Alpha", "pages")
        pf_orig, _lib_orig, d_orig = _seed_pub_file(
            conn, site.cfg, _PubSpec(sid, "Alpha", "1", pages, with_original=True)
        )
        pf_noorig, _lib_noorig, d_noorig = _seed_pub_file(
            conn, site.cfg, _PubSpec(sid, "Alpha", "2", pages, with_original=False)
        )
        with db.transaction(conn):
            dec_id = _insert_decision(
                conn,
                decision_store.DecisionWrite(
                    series_key="Alpha",
                    nature="junk",
                    determiner="human",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("template", tpl_key),),
                    found_by="search",
                    geometry=json.dumps({"kind": "paint", "fill": [255, 255, 255], "shape": False, "infill": True}),
                    command="junk blank --infill",
                ),
            )
        audit_rel = "infill-audit/d-test"
        audit_dir = config.abs_path(site.cfg["paths"]["candidates"]) / audit_rel
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / "before.png").write_bytes(b"before")
        (audit_dir / "after.png").write_bytes(b"after")
        d1 = _seed_dossier(
            conn,
            "Alpha",
            d_orig,
            judged_units=(
                dossier_store.JudgedUnitDraft(
                    unit_no=0,
                    key_kind="template",
                    key_value=tpl_key,
                    nature="junk",
                    determiner="human",
                    decision_id=dec_id,
                    resolution="infilled",
                ),
            ),
            infill_audits=(dossier_store.InfillAuditDraft(unit_no=0, decision_id=dec_id, images=audit_rel),),
        )
        d2 = _seed_dossier(
            conn,
            "Alpha",
            d_noorig,
            judged_units=(
                dossier_store.JudgedUnitDraft(
                    unit_no=0,
                    key_kind="template",
                    key_value=tpl_key,
                    nature="junk",
                    determiner="human",
                    decision_id=dec_id,
                    resolution="infilled",
                ),
            ),
        )
        with db.transaction(conn):
            conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (d1, pf_orig))
            conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (d2, pf_noorig))

        outcome = reach.answer_infill_audit(site.cfg, conn, d1, 0, "bad")
        assert outcome.audit.answer == "bad"
        assert outcome.act_id is not None
        assert outcome.new_decision_id is not None
        assert outcome.reached_files == 1
        new_dec = decision_store.get(conn, outcome.new_decision_id)
        assert new_dec is not None
        assert new_dec.geometry is not None
        assert json.loads(new_dec.geometry)["infill"] is False
        assert {e.published_file_id for e in reach.list_open(conn)} == {pf_orig}
        assert pf_noorig not in {e.published_file_id for e in reach.list_open(conn)}
        assert not audit_dir.exists()


@budget(load="subprocess", seconds=30)
def test_check_8_resolver_staff_credits_cut_refused_without_needs_human(site: Site, tmp_path: Path) -> None:
    """Check 8: staff_credits hit blocks --apply-if-clean and --record is refused inside junk resolve."""
    banner = _banner_page(height=1800, width=400, y=100, banner_h=80)
    pages = [("000.png", _png_bytes(banner))]
    sig_str = images.sig_to_str(images.signature(Image.fromarray(banner)))
    with closing(db.connect(site.cfg)) as conn:
        sid = _seed_series(conn, site.cfg, "Long", "strip")
        pf_id, _lib_path, digest = _seed_pub_file(
            conn, site.cfg, _PubSpec(sid, "Long", "1", pages, with_original=False)
        )
        with db.transaction(conn):
            dec_id = _insert_decision(
                conn,
                decision_store.DecisionWrite(
                    series_key="Long",
                    nature="contains junk",
                    determiner="claude",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("signature", sig_str),),
                    command="seed",
                ),
            )
        dossier_id = _seed_dossier(
            conn,
            "Long",
            digest,
            judged_units=(
                dossier_store.JudgedUnitDraft(
                    unit_no=0,
                    key_kind="signature",
                    key_value=sig_str,
                    nature="contains junk",
                    determiner="claude",
                    decision_id=dec_id,
                    resolution="kept",
                ),
            ),
        )
        with db.transaction(conn):
            conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (dossier_id, pf_id))

    token = secrets.token_hex(16)
    script = tmp_path / "mock_claude_credit.py"
    script.write_text(
        "\n".join(
            [
                "import json, os, re, shlex, subprocess, sys",
                "args = sys.argv[1:]",
                "allowed = args[args.index('--allowedTools') + 1 : args.index('--add-dir')]",
                "cut_rule = next(a for a in allowed if a.startswith('Bash(') and ' cut *)' in a)",
                "prefix = cut_rule[len('Bash(') : -len(' cut *)')]",
                "base = shlex.split(prefix)",
                "boot = (",
                "    'import runpy, sys; from tests.fakes import convert; '",
                "    'from manga_pipeline.junk import ocr; '",
                "    'convert.install(setattr); '",
                "    'ocr.lines = lambda *_a, **_kw: [(110, 140, \"원작 홍길동 / 작화 김철수\")]; '",
                "    'sys.argv[0]=\"manga_pipeline.cli\"; '",
                '    \'runpy.run_module("manga_pipeline.cli", run_name="__main__")\'',
                ")",
                "cli_base = [base[0], '-c', boot, *base[3:]]",
                f"c1 = subprocess.run([*cli_base, 'cut', '--file', '{pf_id}:0', '90:190',",
                f"                     '--resolves', '{dec_id}', '--apply-if-clean'],",
                "                    env=dict(os.environ), capture_output=True, text=True, encoding='utf-8')",
                "assert c1.returncode == 0, c1.stderr + c1.stdout",
                "assert 'official staff credit' in c1.stdout, c1.stdout",
                "assert 'junk act ' not in c1.stdout, c1.stdout",
                "m = re.search(r'digest: ([0-9a-f]+)', c1.stdout)",
                "assert m is not None, c1.stdout",
                "digest = m.group(1)",
                f"c2 = subprocess.run([*cli_base, 'cut', '--file', '{pf_id}:0', '90:190',",
                f"                     '--resolves', '{dec_id}', '--record', digest],",
                "                    env=dict(os.environ), capture_output=True, text=True, encoding='utf-8')",
                "assert c2.returncode == 2, f'{c2.returncode}: {c2.stderr} {c2.stdout}'",
                "assert 'refused inside junk resolve' in c2.stderr, c2.stderr",
                "c3 = subprocess.run([*cli_base, 'resolve-record', '1', 'no_safe_geometry'],",
                "                    env=dict(os.environ), capture_output=True, text=True, encoding='utf-8')",
                "assert c3.returncode == 0, c3.stderr + c3.stdout",
                "print(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False,",
                "                  'num_turns': 3, 'duration_ms': 50,",
                "                  'usage': {'input_tokens': 1, 'output_tokens': 1}, 'result': 'refused'}))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = copy.deepcopy(site.cfg)
    cfg["junk"]["claude_path"] = str(_write_exe(tmp_path, "claude-credit", script))
    cfg["junk"]["claude_token"] = token
    with closing(db.connect(cfg)) as conn:
        resolve_run.run(cfg, conn)
        assert db.one_row(conn, "SELECT count(*) FROM decision WHERE resolves = %s", (dec_id,))[0] == 0
        assert (
            db.one_row(conn, "SELECT result FROM resolver_attempt WHERE series_key = 'Long'")[0] == "no_safe_geometry"
        )
        assert db.one_row(conn, "SELECT count(*) FROM chapter WHERE status = 'needs_human'")[0] == 0
