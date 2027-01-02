"""`resolver_store`, `resolve_run`, `--file` geometry fallback, and resolver guards."""

import copy
import errno
import io
import json
import os
import secrets
import sys
import zipfile
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import cli, config, db, edit, images, pause, settings, status, workflow
from manga_pipeline.junk import (
    badges,
    blank,
    cut,
    decision_store,
    dossier_store,
    geometry_cmd,
    inspect_pages,
    locate,
    marks,
    ocr,
    question_store,
    redecide,
    resolve_run,
    resolver_store,
    review_run,
    segment,
    staff_credits,
)
from scripts.human_review import dashboard

from tests.builders import config_file
from tests.test_junk_stage import Site
from tests.timing import budget

NOWHERE = locate.Found((), 0, is_strip=False, reason="no text")


def _cbz_bytes(arrays):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i, arr in enumerate(arrays):
            img = io.BytesIO()
            Image.fromarray(arr).save(img, format="PNG")
            z.writestr(f"{i:03d}.png", img.getvalue())
    return buf.getvalue()


def _banner_page(height=1200, width=400, *, y=100, banner_h=80):
    page = np.full((height, width, 3), 255, np.uint8)
    by0, by1 = y + 10, y + banner_h - 10
    page[by0 : by0 + 14, 100:300] = 15
    page[by1 - 14 : by1, 120:280] = 50
    page[by0:by1, 100:114] = 15
    page[by0:by1, 286:300] = 30
    page[by0:by1, 175:195] = 65
    return page


def _badge_page(height=600, width=400, *, box=(20, 20, 60, 60)):
    page = np.full((height, width, 3), 255, np.uint8)
    x0, y0, x1, y1 = box
    page[y0:y1, x0:x1] = (200, 30, 30)
    page[y0 + 8 : y1 - 8, x0 + 8 : x1 - 8] = (240, 220, 40)
    page[y0 + 15 : y1 - 15, x0 + 15 : x1 - 15] = (30, 30, 180)
    return page


def _sig_with_flip(base_sig, bits=1):
    tiles, aspect = base_sig
    flipped = tiles[0] ^ ((1 << bits) - 1)
    return images.sig_to_str(((flipped, *tiles[1:]), aspect))


def _spot_template(rgb_val, *, size=(20, 20)):
    h, w = size
    rgb = np.full((h, w, 3), rgb_val, np.uint8)
    mask = np.ones((h, w), dtype=bool)
    return marks.Template(rgb, mask)


def _seed_series_and_file(conn, cfg, series_key="Alpha", *, cbz_data=None, joined_parts=None):
    conn.execute(
        "INSERT INTO series (name, rules_key, folder, origin, status) VALUES (%s, %s, %s, 'kavita', 'ok')",
        (series_key, series_key, series_key),
    )
    sid = int(db.one_row(conn, "SELECT id FROM series WHERE rules_key = %s", (series_key,))[0])
    conn.execute("INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'computed')", (sid,))
    lib_root = config.abs_path(cfg["paths"]["library"]) / series_key
    lib_root.mkdir(parents=True, exist_ok=True)
    lib_path = lib_root / "ch001.cbz"
    if cbz_data is not None:
        lib_path.write_bytes(cbz_data)
    stored = config.to_stored(cfg, lib_path)
    identity = json.dumps(["", None, None, "1", ""])
    row = db.one_row(
        conn,
        """INSERT INTO published_file (series_id, identity, library_path, state, origin, original, joined_parts)
           VALUES (%s, %s, %s, 'confirmed', 'pipeline', NULL, %s) RETURNING id""",
        (sid, identity, stored, joined_parts),
    )
    return sid, int(row[0]), lib_path


def _seed_dossier_with_kept(conn, series_key, pf_id, key_kind, key_value, **opts: Any):
    nature = str(opts.get("nature", "contains junk"))
    draft = dossier_store.DossierDraft(
        series_key=series_key,
        chapter_id=opts.get("chapter_id"),
        content_digest="abc123",
        decided_at=db.now(conn),
        rounds=1,
        units=1,
        proposals=1,
        natures={nature: 1},
        resolutions={"kept": 1},
        segment_version=3,
        ocr_version="v1",
        document={"edit": {"version": edit.EDIT_VERSION, "ops": []}},
        judged_units=(
            dossier_store.JudgedUnitDraft(
                unit_no=0,
                key_kind=key_kind,
                key_value=key_value,
                nature=nature,
                determiner=str(opts.get("determiner", "claude")),
                decision_id=opts.get("decision_id"),
                resolution="kept",
                note=str(opts.get("note", "kept for resolver")),
            ),
        ),
    )
    did = dossier_store.save_dossier(conn, draft)
    conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (did, pf_id))
    return did


def _seed_decision(conn, series_key, key_value, *, nature="contains junk", determiner="claude"):
    at = db.now(conn)
    act = decision_store.new_act(conn, "seed", at)
    res = decision_store.upsert(
        conn,
        decision_store.DecisionWrite(
            series_key=series_key,
            nature=nature,
            determiner=determiner,
            decided_at=at,
            keys=(decision_store.KeySpec("signature", key_value),),
            command="seed",
        ),
        act_id=act,
    )
    assert res.decision_id is not None
    return res.decision_id


def _write_exe(folder: Path, name: str, script: Path) -> Path:
    if os.name == "nt":
        exe = folder / f"{name}.cmd"
        exe.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        return exe
    exe = folder / name
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
    exe.chmod(0o755)
    return exe


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    monkeypatch.setattr(ocr, "lines", lambda _im, _device: [])
    return Site(tmp_path, monkeypatch)


@budget(load="db")
def test_worklist_near_key_grouping_and_python_attempt_matching(site, monkeypatch):
    base_sig = images.signature(Image.fromarray(_banner_page()))
    sig_a = images.sig_to_str(base_sig)
    sig_b = _sig_with_flip(base_sig, bits=2)  # Hamming distance 2 <= PHASH_THRESHOLD
    w_a = "subscribe to our discord server for updates"
    w_b = "subscribe to our discord server for updatess"  # ratio >= 0.8
    tpl_a = _spot_template((200, 30, 30)).key_text()
    tpl_b = _spot_template((205, 32, 28)).key_text()

    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        sid, pf1, _ = _seed_series_and_file(conn, site.cfg, series_key="Alpha")
        _, pf2, _ = _seed_series_and_file(conn, site.cfg, series_key="Beta")
        conn.execute("UPDATE published_file SET series_id = %s WHERE id = %s", (sid, pf2))
        ident2 = json.dumps(["", None, None, "2", ""])
        conn.execute("UPDATE published_file SET identity = %s WHERE id = %s", (ident2, pf2))
        _seed_series_and_file(conn, site.cfg, series_key="Joined", joined_parts=2)  # junk_dossier NULL: excluded

        _seed_dossier_with_kept(conn, "Alpha", pf1, "signature", sig_a)
        _seed_dossier_with_kept(conn, "Alpha", pf2, "signature", sig_b)
        assert len(resolver_store.worklist(conn)) == 1, "near signatures cluster into 1 item"

        # Recording an attempt on sig_b must hide sig_a too (Python near-match, NOT md5 SQL join).
        resolver_store.record_attempt(conn, "Alpha", "signature", sig_b, "no_safe_geometry")
        assert resolver_store.worklist(conn) == []
        all_items = resolver_store.worklist(conn, include_attempted=True)
        assert len(all_items) == 1
        assert all_items[0].attempted_current
        assert all_items[0].last_attempt is not None
        assert all_items[0].last_attempt.result == "no_safe_geometry"

        # METHOD_VERSION bump re-exposes previously attempted key.
        monkeypatch.setattr(resolver_store, "METHOD_VERSION", 2)
        reopened = resolver_store.worklist(conn)
        assert len(reopened) == 1
        assert not reopened[0].attempted_current
        monkeypatch.setattr(resolver_store, "METHOD_VERSION", 1)

        # Wording and spot template near-key matching.
        conn.execute("DELETE FROM resolver_attempt")
        _seed_dossier_with_kept(conn, "Alpha", pf1, "wording", w_a)
        _seed_dossier_with_kept(conn, "Alpha", pf2, "wording", w_b)
        w_items = resolver_store.worklist(conn)
        assert len(w_items) == 1
        assert w_items[0].key_kind == "wording"
        resolver_store.record_attempt(conn, "Alpha", "wording", w_b, "failed")
        assert resolver_store.worklist(conn) == []

        conn.execute("DELETE FROM resolver_attempt")
        _seed_dossier_with_kept(conn, "Alpha", pf1, "template", tpl_a)
        _seed_dossier_with_kept(conn, "Alpha", pf2, "template", tpl_b)
        t_items = resolver_store.worklist(conn)
        assert len(t_items) == 1
        assert t_items[0].key_kind == "template"
        resolver_store.record_attempt(conn, "Alpha", "template", tpl_b, "resolved")
        assert resolver_store.worklist(conn) == []

        # clear_attempt matches near keys too.
        assert resolver_store.clear_attempt(conn, "Alpha", key_value=tpl_a) == 1
        assert len(resolver_store.worklist(conn)) == 1


@budget(load="db")
def test_file_fallback_resolver_sheets_guards_and_determiner(site, tmp_path, monkeypatch):
    banner = _banner_page()
    badge = _badge_page()
    data = _cbz_bytes([banner, badge])
    base_sig = images.signature(Image.fromarray(banner))
    sig_str = images.sig_to_str(base_sig)

    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _, pf_id, _ = _seed_series_and_file(conn, site.cfg, series_key="Alpha", cbz_data=data)
        dec_ml = _seed_decision(conn, "Alpha", sig_str, nature="junk", determiner="ml")
        dec_claude = _seed_decision(conn, "Alpha", _sig_with_flip(base_sig, 4), nature="contains junk")
        _seed_dossier_with_kept(conn, "Alpha", pf_id, "signature", sig_str, chapter_id=None, decision_id=dec_claude)

    resolve_dir = tmp_path / "resolve-session"
    resolve_id = "res-123"
    resolver_store.write_scope(
        resolve_dir,
        resolve_id,
        ["Alpha"],
        [resolver_store.ScopeItem(1, "Alpha", "signature", sig_str, dec_claude, 1)],
    )
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, resolve_id)
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(resolve_dir))

    # inspect --file writes sheet directly inside MANGA_JUNK_RESOLVE_DIR.
    ins_lines = inspect_pages.inspect_file(site.cfg, pf_id, 0)
    ins_sheet = next(line.split("sheet: ", 1)[1] for line in ins_lines if line.startswith("sheet: "))
    assert Path(ins_sheet).parent == resolve_dir

    # junk seams --file renders both-sides candidates and writes into MANGA_JUNK_RESOLVE_DIR.
    seam_lines = cut.seams_sheet(site.cfg, [str(pf_id), "0"], is_file=True)
    seam_sheet = next(line.split("sheet: ", 1)[1] for line in seam_lines if line.startswith("sheet: "))
    assert Path(seam_sheet).parent == resolve_dir
    assert any("candidate top 0:" in line and "| bottom " in line for line in seam_lines)

    # Scope refusal for out-of-scope series.
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _, other_pf, _ = _seed_series_and_file(conn, site.cfg, series_key="Other", cbz_data=data)
    with pytest.raises(workflow.Refused, match="outside resolver session"):
        inspect_pages.inspect_file(site.cfg, other_pf, None)

    with closing(db.connect(site.cfg)) as conn:
        # Manual --record refused inside junk resolve for both cut and blank.
        with pytest.raises(workflow.Refused, match="--record override is refused"):
            cut.record(site.cfg, conn, cut.parse(f"{pf_id}:0", "90:190", is_file=True), "deadbeefdeadbeef")
        with pytest.raises(workflow.Refused, match="--record override is refused"):
            blank.record(
                site.cfg,
                conn,
                blank.parse(f"{pf_id}:1", "20,20,60,60", None, None, blank.BlankOptions(is_file=True)),
                "deadbeefdeadbeef",
            )

        # --infill refused for ML decision inside junk resolve.
        with pytest.raises(workflow.Refused, match="infill is refused for ML"):
            blank.apply_if_clean(
                site.cfg,
                conn,
                blank.parse(
                    f"{pf_id}:1",
                    "20,20,60,60",
                    None,
                    None,
                    blank.BlankOptions(infill=True, resolves=dec_ml, is_file=True),
                ),
            )

        # cut --file --apply-if-clean previews first, then records with determiner='claude' and
        # DecidedInfo(chapter=None, file=pf_id).
        cut_args = cut.parse(f"{pf_id}:0", "90:190", resolves=dec_claude, is_file=True)
        first, preview = cut.apply_if_clean(site.cfg, conn, cut_args)
        assert first is None
        assert any(line.startswith("matches: ") for line in preview)
        act_id, out_lines = cut.apply_if_clean(site.cfg, conn, cut_args)
        assert act_id is not None
        assert any("cut decision" in line for line in out_lines)
        dec_row = db.one_row(
            conn, "SELECT determiner, resolves, images FROM decision WHERE resolves = %s", (dec_claude,)
        )
        assert dec_row["determiner"] == "claude"
        info = question_store.read_info(
            config.abs_path(site.cfg["paths"]["candidates"]) / question_store.DECIDED / dec_row["images"]
        )
        assert "chapter" in info
        assert info["chapter"] is None
        assert info.get("file") == pf_id

        # blank --file --apply-if-clean without --infill records immediately in 1 call.
        b_act, _ = blank.apply_if_clean(
            site.cfg,
            conn,
            blank.parse(f"{pf_id}:1", "20,20,60,60", None, None, blank.BlankOptions(is_file=True)),
        )
        assert b_act is not None


def _textured_badge_page(height=600, width=400, *, box=(20, 20, 60, 60)):
    page = np.full((height, width, 3), 240, np.uint8)
    for y in range(0, height, 10):
        if (y // 10) % 2 == 0:
            page[y : y + 10, :] = 120
    x0, y0, x1, y1 = box
    page[y0:y1, x0:x1] = (200, 30, 30)
    page[y0 + 8 : y1 - 8, x0 + 8 : x1 - 8] = (240, 220, 40)
    page[y0 + 15 : y1 - 15, x0 + 15 : x1 - 15] = (30, 30, 180)
    return page


def _setup_preview_gate(site, monkeypatch, tmp_path):
    banner = _textured_badge_page()
    data = _cbz_bytes([banner])
    sig_str = images.sig_to_str(images.signature(Image.fromarray(banner)))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _, pf_id, _ = _seed_series_and_file(conn, site.cfg, series_key="PrevGate", cbz_data=data)
        dec_claude = _seed_decision(conn, "PrevGate", sig_str, nature="contains junk", determiner="claude")
        _seed_dossier_with_kept(conn, "PrevGate", pf_id, "signature", sig_str, chapter_id=None, decision_id=dec_claude)
    resolve_id = "res-prev-gate"
    resolve_dir = tmp_path / "resolve_pg"
    resolve_dir.mkdir()
    resolver_store.write_scope(
        resolve_dir,
        resolve_id,
        ["PrevGate"],
        [resolver_store.ScopeItem(1, "PrevGate", "signature", sig_str, dec_claude, 1)],
    )
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, resolve_id)
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(resolve_dir))
    scan_calls: list[int] = []
    inp_calls: list[int] = []
    real_scan = geometry_cmd.read_cbz

    def _spy_scan(cbz):
        scan_calls.append(1)
        return real_scan(cbz)

    def _stub_inp(patch_rgb, _mask):
        inp_calls.append(1)
        return patch_rgb.copy()

    monkeypatch.setattr(geometry_cmd, "read_cbz", _spy_scan)
    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: _stub_inp)
    return pf_id, dec_claude, resolve_dir, scan_calls, inp_calls


@budget(load="db", seconds=20)
def test_resolver_infill_preview_first_gate(site, monkeypatch, tmp_path):
    """Inside junk resolve, blank --infill --apply-if-clean previews on call 1 and records on call 2."""
    pf_id, dec_claude, resolve_dir, scan_calls, inp_calls = _setup_preview_gate(site, monkeypatch, tmp_path)
    args = blank.parse(
        f"{pf_id}:0",
        "20,20,60,60",
        None,
        None,
        blank.BlankOptions(infill=True, resolves=dec_claude, is_file=True),
    )

    with closing(db.connect(site.cfg)) as conn:
        # Call 1: writes vertical LaMa preview sheet + marker, records 0 decisions, never mentions --record.
        act1, out1 = blank.apply_if_clean(site.cfg, conn, args)
        assert act1 is None
        assert inp_calls, "call 1 must run the inpainter on the art-ground preview tile"
        matches_line = next(line for line in out1 if line.startswith("matches: "))
        matches_path = Path(matches_line.split("matches: ", 1)[1])
        assert matches_path.is_file()
        assert matches_path.parent == resolve_dir
        with Image.open(matches_path) as m_im:
            assert m_im.height > m_im.width
        assert all("--record" not in line for line in out1)
        assert db.one_row(conn, "SELECT count(*) FROM decision WHERE found_by = 'search'")[0] == 0
        digest = next(line.split()[1] for line in out1 if line.startswith("digest: "))
        marker = resolve_dir / f"preview-{digest}.ok"
        assert marker.is_file()
        assert scan_calls == [], "call 1 looks at the own file only"

        # State change between calls invalidates digest and forces a fresh preview.
        real_state = blank.state
        monkeypatch.setattr(blank, "state", lambda _c, _k: [-1])
        act_stale, out_stale = blank.apply_if_clean(site.cfg, conn, args)
        assert act_stale is None
        assert next(line.split()[1] for line in out_stale if line.startswith("digest: ")) != digest
        monkeypatch.setattr(blank, "state", real_state)

        # `blank` without --apply-if-clean leaves no marker.
        marker.unlink()
        blank.propose(site.cfg, args)
        assert not marker.exists()
        marker.write_text("ok\n", encoding="utf-8")

        # Call 2 with the original state: scans the series, records, and unlinks the marker.
        scan_calls.clear()
        inp_calls.clear()
        act2, out2 = blank.apply_if_clean(site.cfg, conn, args)
        assert act2 is not None
        assert scan_calls, "call 2 checks the series"
        assert any("published files: checked 1" in line for line in out2)
        assert len(inp_calls) == 1, "call 2 renders unit.png with inpainter and builds 0 matches-sheet tiles"
        assert not marker.exists()
        assert any("paint decision" in line and "recorded" in line for line in out2)
        row = db.one_row(conn, "SELECT id, geometry FROM decision WHERE found_by = 'search'")
        assert json.loads(row["geometry"]) == {
            "kind": "paint",
            "fill": None,
            "shape": True,
            "infill": True,
            "solid": True,
        }


def _cut_session(site, monkeypatch, tmp_path, pages):
    """Seed a series whose own file has `pages`, inside a `junk resolve` session."""
    data = _cbz_bytes(pages)
    sig = images.sig_to_str(images.signature(Image.fromarray(pages[0])))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _, pf_id, _ = _seed_series_and_file(conn, site.cfg, series_key="CutPrev", cbz_data=data)
        dec = _seed_decision(conn, "CutPrev", sig, nature="junk", determiner="claude")
        _seed_dossier_with_kept(conn, "CutPrev", pf_id, "signature", sig, chapter_id=None, decision_id=dec)
    folder = tmp_path / "resolve_cut"
    item = resolver_store.ScopeItem(1, "CutPrev", "signature", sig, dec, 1)
    resolver_store.write_scope(folder, "res-cut", ["CutPrev"], [item])
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, "res-cut")
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(folder))
    return pf_id, folder


def _cuts(conn):
    return db.one_row(conn, "SELECT count(*) FROM decision WHERE found_by = 'search'")[0]


@budget(load="db", seconds=20)
def test_resolver_cut_previews_every_own_place_before_the_scan(site, monkeypatch, tmp_path):
    """Inside junk resolve, a cut is shown at each place of its own file, unscanned, and recorded when given again."""
    page = _banner_page()
    pf_id, folder = _cut_session(site, monkeypatch, tmp_path, [page, page])
    checks = []
    real = geometry_cmd.scan_series_cbzs
    monkeypatch.setattr(geometry_cmd, "scan_series_cbzs", lambda *a, **kw: checks.append(1) or real(*a, **kw))
    args = cut.parse(f"{pf_id}:0", "90:190", is_file=True)
    with closing(db.connect(site.cfg)) as conn:
        act, out = cut.apply_if_clean(site.cfg, conn, args)
        assert (act, checks, _cuts(conn)) == (None, [], 0)
        assert all("--record" not in line for line in out)
        sheets = [Path(line.removeprefix("matches: ")) for line in out if line.startswith("matches: ")]
        assert [p.parent for p in sheets] == [folder]
        with Image.open(sheets[0]) as im:
            assert im.height > 2 * (100 + 90 + cut.PREVIEW_CONTEXT), "both pages' places are on the sheet"
        act, _ = cut.apply_if_clean(site.cfg, conn, args)
        assert act is not None
        assert (checks, _cuts(conn)) == ([1], 1)
        assert not list(folder.glob("*.ok"))


@budget(load="db", seconds=20)
def test_resolver_cut_is_shown_in_the_files_where_it_differs_before_it_is_recorded(site, monkeypatch, tmp_path):
    """A file whose cut rows are over 5 % unlike stops the 2nd call once; the own file is no such file."""
    page, other = _banner_page(), _banner_page()
    other[124:156, 115:182] = 205  # the same banner with something else inside it
    pf_id, folder = _cut_session(site, monkeypatch, tmp_path, [page, page])
    seen = []
    summary_lines = geometry_cmd.summary_lines
    monkeypatch.setattr(geometry_cmd, "summary_lines", lambda s: seen.append(s) or summary_lines(s))
    args = cut.parse(f"{pf_id}:0", "90:190", is_file=True)
    path = config.abs_path(site.cfg["paths"]["library"]) / "CutPrev" / "ch002.cbz"
    path.write_bytes(_cbz_bytes([page, other]))
    with closing(db.connect(site.cfg)) as conn:
        with db.transaction(conn):
            second = db.one_row(
                conn,
                """INSERT INTO published_file (series_id, identity, library_path, state, origin)
                   SELECT series_id, 'two', %s, 'confirmed', 'pipeline'
                   FROM published_file WHERE id = %s RETURNING id""",
                (config.to_stored(site.cfg, path), pf_id),
            )[0]
        cut.apply_if_clean(site.cfg, conn, args)
        act, out = cut.apply_if_clean(site.cfg, conn, args)
        assert (act, _cuts(conn)) == (None, 0)
        assert any(f"most unlike the template's own rows: published file {second} page 1 (" in line for line in out)
        assert len([line for line in out if line.startswith("matches: ")]) == 1
        assert {look.label for look in seen[-1].looks} == {f"published file {second}"}
        act, out = cut.apply_if_clean(site.cfg, conn, args)
        assert act is not None
        assert any("series check reused from previous call; 0 new file(s) checked" in line for line in out), out
        assert not any("published files: checked" in line for line in out), out
        assert _cuts(conn) == 1
        reached = {r[0] for r in conn.execute("SELECT published_file_id FROM reach").fetchall()}
        assert reached == {pf_id, second}
    assert not list(folder.glob("*.ok"))


@budget(load="db", seconds=20)
def test_resolver_cut_whose_template_misses_its_own_rows_is_refused(site, monkeypatch, tmp_path):
    """A cut that would not be on its own preview is refused at the first call, and leaves no marker."""
    pf_id, folder = _cut_session(site, monkeypatch, tmp_path, [_banner_page()])
    monkeypatch.setattr(cut, "_page_places", lambda *_a: ([], 1))
    with closing(db.connect(site.cfg)) as conn, pytest.raises(workflow.Refused, match="does not cut its own rows"):
        cut.apply_if_clean(site.cfg, conn, cut.parse(f"{pf_id}:0", "90:190", is_file=True))
    assert not list(folder.glob("*.ok"))


@budget(load="db", seconds=20)
def test_resolver_cut_that_is_not_clean_is_recorded_at_no_call(site, monkeypatch, tmp_path):
    """A series check refusal and official staff credits hold however often the same command is given."""
    pf_id, folder = _cut_session(site, monkeypatch, tmp_path, [_banner_page(height=100, y=0, banner_h=100)])
    args = cut.parse(f"{pf_id}:0", "0:100", is_file=True)
    with closing(db.connect(site.cfg)) as conn:
        outs = [cut.apply_if_clean(site.cfg, conn, args) for _ in range(3)]
        assert [act for act, _ in outs] == [None] * 3
        assert all(any("would drop all" in line for line in out) for _, out in outs[1:])
        for marker in folder.glob("*.ok"):
            marker.unlink()
        run = staff_credits.CreditRun(0, 50, ("원작", "작화"))
        monkeypatch.setattr(staff_credits, "runs_over", lambda *_a: [run])
        outs = [cut.apply_if_clean(site.cfg, conn, args) for _ in range(2)]
        assert all(act is None and any("staff credits" in line for line in out) for act, out in outs)
        assert _cuts(conn) == 0
    assert not list(folder.glob("*.ok"))


@budget(load="db")
def test_resolve_run_idle_writes_last_success(site):
    stale = config.abs_path(site.cfg["paths"]["scratch"]) / resolve_run.SCRATCH
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "leftover.tmp").write_bytes(b"old")
    with closing(db.connect(site.cfg)) as conn:
        resolve_run.run(site.cfg, conn)
        assert not stale.exists(), "idle run clears leftover scratch from a hard-killed run"
        assert db.meta_get(conn, "junk-resolve.last_start") is not None
        assert db.meta_get(conn, "junk-resolve.last_end") is not None
        assert db.meta_get(conn, "junk-resolve.first_start") is None
        assert db.meta_get(conn, "junk-resolve.last_result") == "ok: nothing to resolve"
        assert db.meta_get(conn, "junk-resolve.last_success") is not None


@budget(load="db")
def test_junk_resolve_series_drains_only_those_series(site, monkeypatch):
    with closing(db.connect(site.cfg)) as conn:
        ids = {}
        with db.transaction(conn):
            for n, key in enumerate(("Alpha", "Beta", "Gamma")):
                ids[key], pf_id, _ = _seed_series_and_file(conn, site.cfg, series_key=key)
                sig = images.sig_to_str(images.signature(Image.fromarray(_banner_page(y=20 + 60 * n))))
                dec = _seed_decision(conn, key, sig)
                _seed_dossier_with_kept(conn, key, pf_id, "signature", sig, decision_id=dec)
        batches: list[list[str]] = []

        def batch(_cfg, _conn, _folder, items, _hb):
            batches.append([it.series_key for it in items])
            return (False, True)

        monkeypatch.setattr(resolve_run, "_run_one_batch", batch)
        resolve_run.run(site.cfg, conn)
        resolve_run.run(site.cfg, conn, series_keys={"Alpha", "Gamma"})
        resolve_run.run(site.cfg, conn, series_keys={"Delta"})
    assert batches == [["Alpha", "Beta", "Gamma"], ["Alpha", "Gamma"]]

    seen: list[object] = []
    monkeypatch.setattr(resolve_run, "run", lambda *_a, **kw: seen.append(kw["series_keys"]))
    with closing(db.connect(site.cfg)) as conn:
        for argv in (["resolve"], ["resolve", "--series", str(ids["Alpha"]), str(ids["Beta"])]):
            cli.junk_resolve(site.cfg, cli.parser().parse_args(["junk", *argv]), conn)
        assert seen == [None, {"Alpha", "Beta"}]
        with pytest.raises(workflow.Refused, match="series 999 not found"):
            cli.junk_resolve(site.cfg, cli.parser().parse_args(["junk", "resolve", "--series", "999"]), conn)


@budget(load="pure")
def test_resolve_command_allows_only_resolver_tools(tmp_path):
    cfg_data: Any = {
        "junk": {"claude_path": sys.executable, "claude_model": "", "resolve_model": ""},
        "paths": {"candidates": str(tmp_path / "candidates")},
    }
    resolve_dir = tmp_path / "resolve"
    cmd = resolve_run.command(cfg_data, "junk", resolve_dir)
    joined = " ".join(cmd)
    assert "Bash(junk seams *)" in joined
    assert "Bash(junk cut *)" in joined
    assert "Bash(junk blank *)" in joined
    assert "Bash(junk inspect *)" in joined
    assert "Bash(junk resolve-record *)" in joined
    assert "Bash(junk decide" not in joined
    assert "Bash(junk show" not in joined
    assert "Bash(junk list" not in joined
    assert f"Read({review_run.rule_path(resolve_dir)}/**)" in joined
    assert f"Read({review_run.rule_path(tmp_path / 'candidates' / 'decided')}/**)" in joined


@budget(load="db")
def test_the_config_of_claudes_commands_carries_the_runs_workers_and_ocr_device(site, tmp_path):
    """Its `junk cut` and `junk blank` calls read the run's `--set` values from the child config."""
    sets = ("convert.workers=3", "junk.ocr_device=cpu")
    child = review_run.child_config(settings.load(config.load_machine(config_file(tmp_path, site.cfg), sets=sets)))
    assert child["convert"]["workers"] == 3
    assert child["junk"]["ocr_device"] == "cpu"


@budget(load="subprocess", seconds=20)
def test_resolve_run_end_to_end_and_failure_never_sets_needs_human(site, tmp_path, caplog):
    banner = _banner_page()
    data = _cbz_bytes([banner])
    sig_str = images.sig_to_str(images.signature(Image.fromarray(banner)))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        sid, pf_id, _ = _seed_series_and_file(conn, site.cfg, series_key="Alpha", cbz_data=data)
        dec_id = _seed_decision(conn, "Alpha", sig_str, nature="contains junk", determiner="claude")
        _seed_dossier_with_kept(conn, "Alpha", pf_id, "signature", sig_str, decision_id=dec_id)

    token = secrets.token_hex(16)
    script = tmp_path / "mock_claude.py"
    mock_body = "\n".join(
        [
            "import json, os, shlex, subprocess, sys",
            "args = sys.argv[1:]",
            "allowed = args[args.index('--allowedTools') + 1 : args.index('--add-dir')]",
            "cut_rule = next(a for a in allowed if a.startswith('Bash(') and ' cut *)' in a)",
            "prefix = cut_rule[len('Bash(') : -len(' cut *)')]",
            "env = dict(os.environ)",
            "assert env.get('MANGA_JUNK_RESOLVE_ID') and env.get('MANGA_JUNK_RESOLVE_DIR')",
            "assert env.get('MANGA_JUNK_CHILD_CONFIG')",
            "assert 'MANGA_JUNK_REVIEW_ID' not in env",
            "assert '--config' not in prefix",
            "base = shlex.split(prefix)",
            "boot = (",
            "    'import runpy, sys; from tests.fakes import convert; '",
            "    'convert.install(setattr); sys.argv[0]=\"manga_pipeline.cli\"; '",
            '    \'runpy.run_module("manga_pipeline.cli", run_name="__main__")\'',
            ")",
            "cli_base = [base[0], '-c', boot, *base[3:]]",
            f"cut_cmd = [*cli_base, 'cut', '--file', '{pf_id}:0', '90:190',",
            f"           '--resolves', '{dec_id}', '--apply-if-clean']",
            "for _ in range(2):  # the preview, then the record",
            "    c1 = subprocess.run(cut_cmd, env=env, capture_output=True, text=True)",
            "    assert c1.returncode == 0, c1.stderr + c1.stdout",
            "rec_cmd = [*cli_base, 'resolve-record', '1', 'resolved']",
            "c2 = subprocess.run(rec_cmd, env=env, capture_output=True, text=True)",
            "assert c2.returncode == 0, c2.stderr + c2.stdout",
            "reply = {'type': 'result', 'subtype': 'success', 'is_error': False, 'num_turns': 2,",
            "         'duration_ms': 100, 'usage': {'input_tokens': 1, 'output_tokens': 1},",
            f"         'result': 'done {token}'}}",
            "print(json.dumps(reply))",
        ]
    )
    script.write_text(mock_body + "\n", encoding="utf-8")
    exe = _write_exe(tmp_path, "claude", script)

    cfg = copy.deepcopy(site.cfg)
    cfg["junk"]["claude_path"] = str(exe)
    cfg["junk"]["claude_token"] = token
    cfg_path = config_file(tmp_path, cfg)
    with caplog.at_level("INFO", logger="manga_pipeline.transcript"), closing(db.connect(cfg)) as conn:
        resolve_run.run(cfg, conn)
        assert not (config.abs_path(cfg["paths"]["scratch"]) / resolve_run.SCRATCH).exists()
        assert db.one_row(conn, "SELECT count(*) FROM decision WHERE resolves = %s", (dec_id,))[0] == 1
        assert db.one_row(conn, "SELECT result FROM resolver_attempt WHERE series_key = 'Alpha'")[0] == "resolved"
        assert db.one_row(conn, "SELECT count(*) FROM chapter WHERE status = 'needs_human'")[0] == 0
    transcript_text = "\n".join(r.getMessage() for r in caplog.records if r.name == "manga_pipeline.transcript")
    assert "[REDACTED]" in transcript_text
    assert token not in transcript_text

    # Verify junk resolve-retry clears the attempt via CLI.
    assert cli.main(["--config", str(cfg_path), "junk", "resolve-retry", str(sid)]) == 0
    with closing(db.connect(cfg)) as conn:
        assert db.one_row(conn, "SELECT count(*) FROM resolver_attempt")[0] == 0

    # Clean exit without resolve-record automatically records 'failed' without setting needs_human.
    noop_script = tmp_path / "noop_claude.py"
    noop_body = (
        "import json\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False, 'num_turns': 1,"
        " 'duration_ms': 10, 'usage': {'input_tokens': 1, 'output_tokens': 1}, 'result': 'ok'}))\n"
    )
    noop_script.write_text(noop_body, encoding="utf-8")
    noop_exe = _write_exe(tmp_path, "claude-noop", noop_script)
    noop_cfg = copy.deepcopy(cfg)
    noop_cfg["junk"]["claude_path"] = str(noop_exe)
    with closing(db.connect(noop_cfg)) as conn:
        resolve_run.run(noop_cfg, conn)
        assert db.one_row(conn, "SELECT result FROM resolver_attempt WHERE series_key = 'Alpha'")[0] == "failed"
        assert db.one_row(conn, "SELECT count(*) FROM chapter WHERE status = 'needs_human'")[0] == 0

    # Non-zero exit records error meta, raises ReviewError, and never sets needs_human.
    assert cli.main(["--config", str(cfg_path), "junk", "resolve-retry", str(sid)]) == 0
    fail_script = tmp_path / "fail_claude.py"
    fail_script.write_text("import sys; sys.exit(2)\n", encoding="utf-8")
    fail_exe = _write_exe(tmp_path, "claude-fail", fail_script)
    fail_cfg = copy.deepcopy(cfg)
    fail_cfg["junk"]["claude_path"] = str(fail_exe)
    with closing(db.connect(fail_cfg)) as conn:
        with pytest.raises(review_run.ReviewError):
            resolve_run.run(fail_cfg, conn)
        assert (db.meta_get(conn, "junk-resolve.last_result") or "").startswith("error:")
        assert db.one_row(conn, "SELECT count(*) FROM chapter WHERE status = 'needs_human'")[0] == 0


@budget(load="db")
def test_worklist_prefers_active_decision_and_refuses_unadmitted_scope(site, tmp_path, monkeypatch):
    base_sig = images.signature(Image.fromarray(_banner_page()))
    sig_a = images.sig_to_str(base_sig)
    sig_b = _sig_with_flip(base_sig, bits=1)
    sig_c = _sig_with_flip(base_sig, bits=2)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        sid, pf_old, _ = _seed_series_and_file(conn, site.cfg, series_key="Alpha")
        _, pf_new, _ = _seed_series_and_file(conn, site.cfg, series_key="Beta")
        conn.execute("UPDATE published_file SET series_id = %s WHERE id = %s", (sid, pf_new))
        ident2 = json.dumps(["", None, None, "2", ""])
        conn.execute("UPDATE published_file SET identity = %s WHERE id = %s", (ident2, pf_new))
        pf_none = _add_file_in_series(conn, site.cfg, sid, "Alpha", 3)

        dec_retired = _seed_decision(conn, "Alpha", sig_a, nature="contains junk", determiner="claude")
        ret_act = decision_store.new_act(conn, "retire", db.now(conn))
        conn.execute("UPDATE decision SET retired_by = %s, active = FALSE WHERE id = %s", (ret_act, dec_retired))
        conn.execute("UPDATE decision_key SET active = FALSE WHERE decision_id = %s", (dec_retired,))
        dec_active = _seed_decision(conn, "Alpha", sig_b, nature="contains junk", determiner="claude")
        _seed_dossier_with_kept(conn, "Alpha", pf_old, "signature", sig_a, decision_id=dec_retired)
        _seed_dossier_with_kept(conn, "Alpha", pf_new, "signature", sig_b, decision_id=dec_active)
        _seed_dossier_with_kept(conn, "Alpha", pf_none, "signature", sig_c, decision_id=None)
        items = resolver_store.worklist(conn)
        assert len(items) == 1
        assert items[0].decision_id == dec_active
        assert items[0].sample_file_id == pf_new
        assert set(items[0].file_ids) == {pf_old, pf_new, pf_none}

        conn.execute(
            "INSERT INTO series (name, rules_key, folder, origin, status) VALUES ('Unadm', NULL, 'u', 'new', 'ok')"
        )
        unadm_sid = int(db.one_row(conn, "SELECT id FROM series WHERE name = 'Unadm'")[0])
        now = db.now(conn)
        ch_id = int(
            db.one_row(
                conn,
                "INSERT INTO chapter (series_id, kind, identity, stage, status, attempts, discovered_at, updated_at)"
                " VALUES (%s, 'download', '[]', 'discover', 'ready', 0, %s, %s) RETURNING id",
                (unadm_sid, now, now),
            )[0]
        )

    resolve_dir = tmp_path / "resolve-r1"
    resolver_store.write_scope(resolve_dir, "r1", ["Alpha"], [])
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, "r1")
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(resolve_dir))
    with pytest.raises(workflow.Refused, match="outside resolver session"):
        inspect_pages.inspect_chapter(site.cfg, ch_id, None)


@budget(load="db")
def test_resolve_run_timeout_batch_slice_outside_decided_and_unreachable(site, monkeypatch):
    base_sig = images.signature(Image.fromarray(_banner_page()))
    sig_a = images.sig_to_str(base_sig)
    cand_root = config.abs_path(site.cfg["paths"]["candidates"])
    outside = cand_root / "q-outside"
    outside.mkdir(parents=True, exist_ok=True)
    (outside / "unit.png").write_bytes(b"png")

    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _, pf_a, _ = _seed_series_and_file(conn, site.cfg, series_key="Alpha")
        dec_a = _seed_decision(conn, "Alpha", sig_a, nature="contains junk", determiner="claude")
        conn.execute("UPDATE decision SET images = 'q-outside' WHERE id = %s", (dec_a,))
        _seed_dossier_with_kept(conn, "Alpha", pf_a, "signature", sig_a, decision_id=dec_a)
        _, pf_g1, _ = _seed_series_and_file(conn, site.cfg, series_key="Gamma")
        tiles, aspect = base_sig
        distinct_sigs = [images.sig_to_str(((tiles[0] ^ (0xFF << (8 * k)), *tiles[1:]), aspect)) for k in range(1, 4)]
        _seed_dossier_with_kept(conn, "Gamma", pf_g1, "signature", distinct_sigs[0])
        for k, esig in enumerate(distinct_sigs[1:], 2):
            pf_cur = db.one_row(
                conn,
                """INSERT INTO published_file (series_id, identity, library_path, state, origin)
                   VALUES ((SELECT id FROM series WHERE rules_key = 'Gamma'), %s, %s, 'confirmed', 'pipeline')
                   RETURNING id""",
                (json.dumps(["", None, None, str(k), ""]), f"library/Gamma/ch{k}.cbz"),
            )[0]
            _seed_dossier_with_kept(conn, "Gamma", int(pf_cur), "signature", esig)

    seen_calls: list[review_run.Call] = []
    monkeypatch.setattr(
        review_run,
        "launch",
        lambda call: (seen_calls.append(call), review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok"))[1],
    )
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    run_cfg["junk"]["resolve_batch"] = 3
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)
        assert (
            len(seen_calls),
            seen_calls[0].timeout_s,
            "q-outside" in seen_calls[0].manifest,
            seen_calls[0].manifest.count("series=Alpha"),
            seen_calls[0].manifest.count("series=Gamma"),
            seen_calls[0].manifest.count("  place: not found (its file is not on this machine)"),
            seen_calls[1].manifest.count("series=Gamma"),
            seen_calls[1].manifest.count("series=Alpha"),
            seen_calls[1].manifest.count("  place: not found (its file is not on this machine)"),
            resolver_store.worklist(conn, include_attempted=False),
        ) == (2, run_cfg["junk"]["resolve_timeout_minutes"] * 60, False, 1, 2, 3, 1, 0, 1, [])
        assert run_cfg["junk"]["resolve_timeout_minutes"] > run_cfg["junk"]["review_timeout_minutes"]

    with closing(db.connect(run_cfg)) as conn, db.transaction(conn):
        conn.execute("DELETE FROM resolver_attempt")

    def _boom(_cfg, _name):
        svc = "share"
        raise workflow.Unreachable(svc, "down")

    def _ocr_down(*_args):
        msg = "OCR engine failed"
        raise RuntimeError(msg)

    with monkeypatch.context() as patch, closing(db.connect(run_cfg)) as conn:
        patch.setattr(locate, "locate", _ocr_down)
        with pytest.raises(RuntimeError):
            resolve_run.run(run_cfg, conn)
        assert db.meta_get(conn, "junk-resolve.last_result") == "error: RuntimeError: OCR engine failed"
        assert db.one_row(conn, "SELECT count(*) FROM resolver_attempt")[0] == 0, "no attempt is used up"

    monkeypatch.setattr(question_store, "kept_images", _boom)
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)  # must NOT raise ReviewError
        assert db.meta_get(conn, "junk-resolve.last_result") == "unreachable: share"


@budget(load="db")
def test_resolve_run_uses_resolve_batch_independently_of_review_batch(site, monkeypatch):
    base_sig = images.signature(Image.fromarray(_banner_page()))
    tiles, aspect = base_sig
    distinct_sigs = [images.sig_to_str(((tiles[0] ^ (0xFF << (8 * k)), *tiles[1:]), aspect)) for k in range(1, 8)]

    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        sid, pf_first, _ = _seed_series_and_file(conn, site.cfg, series_key="Alpha")
        _seed_dossier_with_kept(conn, "Alpha", pf_first, "signature", distinct_sigs[0])
        for k, esig in enumerate(distinct_sigs[1:], 2):
            pf_cur = db.one_row(
                conn,
                """INSERT INTO published_file (series_id, identity, library_path, state, origin)
                   VALUES (%s, %s, %s, 'confirmed', 'pipeline')
                   RETURNING id""",
                (sid, json.dumps(["", None, None, str(k), ""]), f"library/Alpha/ch{k}.cbz"),
            )[0]
            _seed_dossier_with_kept(conn, "Alpha", int(pf_cur), "signature", esig)

    seen_calls: list[review_run.Call] = []
    monkeypatch.setattr(
        review_run,
        "launch",
        lambda call: (seen_calls.append(call), review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok"))[1],
    )
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    run_cfg["junk"]["review_batch"] = 2
    run_cfg["junk"]["resolve_batch"] = 5
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)
        assert len(seen_calls) == 2
        assert seen_calls[0].manifest.count("series=Alpha") == 5
        assert seen_calls[1].manifest.count("series=Alpha") == 2
        attempts = conn.execute(
            "SELECT result FROM resolver_attempt WHERE series_key = 'Alpha' AND method_version = %s",
            (resolver_store.METHOD_VERSION,),
        ).fetchall()
        assert [str(r[0]) for r in attempts] == ["failed"] * 7
        remaining = resolver_store.worklist(conn, include_attempted=False)
        assert remaining == []


@budget(load="pure")
@pytest.mark.parametrize(
    ("claude_model", "resolve_model", "want"),
    [
        ("", "", None),
        ("sonnet", "", "sonnet"),
        ("sonnet", "opus", "opus"),
        ("", "opus", "opus"),
    ],
)
def test_resolve_command_model_override_and_inheritance(tmp_path, claude_model, resolve_model, want):
    cfg: Any = {
        "junk": {"claude_path": sys.executable, "claude_model": claude_model, "resolve_model": resolve_model},
        "paths": {"candidates": str(tmp_path / "candidates")},
    }
    argv = resolve_run.command(cfg, "mp junk", tmp_path)
    if want is None:
        assert "--model" not in argv
    else:
        assert argv[argv.index("--model") + 1] == want


@budget(load="subprocess", seconds=10)
def test_review_run_call_timeout_kills_and_cleans_prompt(tmp_path):
    script = tmp_path / "sleep.py"
    script.write_text("import time; time.sleep(10)\n", encoding="utf-8")
    prompt = tmp_path / "prompt.md"
    prompt.write_text("hi", encoding="utf-8")
    call = review_run.Call(
        [sys.executable, str(script)], {}, prompt, "junk", "s1", "", tmp_path / "out", tmp_path / "cwd", timeout_s=1
    )
    outcome = review_run.launch(call)
    assert "killed after 1 s" in outcome.status
    assert not (tmp_path / "out" / "s1.system.md").exists(), "temp system prompt unlinked even on timeout"


@budget(load="db")
def test_resolve_manifest_includes_target_hint_and_handles_legacy_decided_missing_and_share_errors(site, monkeypatch):
    """Manifest emits `target:` hints for QuestionInfo/DecidedInfo/legacy info.json and propagates share errors."""
    base_sig = images.signature(Image.fromarray(_banner_page()))
    tiles, aspect = base_sig
    sigs = [images.sig_to_str(((tiles[0] ^ (0xFF << (8 * k)), *tiles[1:]), aspect)) for k in range(1, 9)]
    decided_root = config.abs_path(site.cfg["paths"]["candidates"]) / question_store.DECIDED

    def _make_decided(name: str, payload: str | None) -> None:
        d = decided_root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "unit.png").write_bytes(b"png")
        (d / "context.png").write_bytes(b"png")
        if payload is not None:
            (d / "info.json").write_text(payload, encoding="utf-8")

    # 1: QuestionInfo same-chapter
    _make_decided(
        "d-q-same",
        json.dumps(
            {
                "unit_kind": "block",
                "zone": "first",
                "position": {"chapter": 10, "page": 0, "rows": [100, 420], "box": None, "height": 320},
            }
        ),
    )
    # 2: QuestionInfo cross-chapter
    _make_decided(
        "d-q-cross",
        json.dumps(
            {
                "unit_kind": "leaf",
                "zone": "last",
                "position": {"chapter": 10, "page": 5, "rows": [0, 1200], "box": None, "height": 1200},
            }
        ),
    )
    # 3: DecidedInfo same-chapter
    _make_decided("d-decided", json.dumps({"kind": "cut", "chapter": 10, "page": 2, "rows": [50, 200]}))
    # 4: legacy info.json
    _make_decided("d-legacy", json.dumps({"kind": "block", "position": {"where": "head", "rows": [0, 300]}}))
    # 5: missing info.json
    _make_decided("d-missing", None)
    # 6: corrupt info.json
    _make_decided("d-corrupt", "{not json")
    # 7: malformed rows (length != 2) must omit rows=
    _make_decided("d-bad-rows", json.dumps({"kind": "block", "page": 1, "rows": [1, 2, 3]}))
    # 8: DecidedInfo cross-chapter (must mark approximate and use page_rows=)
    _make_decided("d-decided-cross", json.dumps({"kind": "cut", "chapter": 10, "page": 2, "rows": [50, 200]}))

    cases = [
        ("d-q-same", 10),
        ("d-q-cross", 20),
        ("d-decided", 10),
        ("d-legacy", 10),
        ("d-missing", 10),
        ("d-corrupt", 10),
        ("d-bad-rows", 10),
        ("d-decided-cross", 20),
    ]
    items: list[resolver_store.WorklistItem] = []
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        sid, pf_first, _ = _seed_series_and_file(conn, site.cfg, series_key="Alpha")
        for idx, (folder_name, sample_ch) in enumerate(cases):
            pf_id = pf_first
            if idx > 0:
                pf_id = int(
                    db.one_row(
                        conn,
                        """INSERT INTO published_file (series_id, identity, library_path, state, origin)
                           VALUES (%s, %s, %s, 'confirmed', 'pipeline') RETURNING id""",
                        (sid, json.dumps(["", None, None, str(idx + 1), ""]), f"library/Alpha/ch{idx + 1}.cbz"),
                    )[0]
                )
            did = _seed_decision(conn, "Alpha", sigs[idx], nature="contains junk", determiner="claude")
            items.append(
                resolver_store.WorklistItem(
                    series_id=sid,
                    series_key="Alpha",
                    series_name="Alpha",
                    key_kind="signature",
                    key_value=sigs[idx],
                    member_keys=(sigs[idx],),
                    nature="contains junk",
                    determiner="claude",
                    decision_id=did,
                    rule=None,
                    note=None,
                    decision_images=folder_name,
                    file_ids=(pf_id,),
                    sample_file_id=pf_id,
                    sample_chapter_id=sample_ch,
                    sample_dossier_id=1,
                    sample_unit_no=0,
                    unit_count=1,
                    last_attempt=None,
                    attempted_current=False,
                )
            )

    manifest = resolve_run.build_manifest(site.cfg, items, [NOWHERE] * len(items))
    blocks = manifest.split("item ")[1:]
    assert len(blocks) == 8
    assert "  target: unit=block zone=first page=0 rows=100:420 canvas_height=320" in blocks[0]
    assert "approximate" not in blocks[0]
    assert (
        "  target: unit=leaf zone=last page=5 rows=0:1200 canvas_height=1200 (origin chapter; approximate)" in blocks[1]
    )
    assert "  target: cut page=2 page_rows=50:200" in blocks[2]
    assert "approximate" not in blocks[2]
    assert "  target: block head rows=0:300" in blocks[3]
    assert "  target:" not in blocks[4]
    assert "  target:" not in blocks[5]
    assert "  target: block page=1" in blocks[6]
    assert "rows=" not in blocks[6]
    assert "  target: cut page=2 page_rows=50:200 (origin chapter; approximate)" in blocks[7]

    orig_read_bytes = Path.read_bytes

    def _boom_read(self: Path) -> bytes:
        if self.name == "info.json":
            raise OSError(errno.EIO, "share dropped")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _boom_read)
    with pytest.raises(workflow.Unreachable, match="share"):
        resolve_run.build_manifest(site.cfg, [items[0]], [NOWHERE])


@budget(load="db")
def test_resolver_refuses_fill_omits_fill_hint_sets_timeout_env_and_skips_templates(site, tmp_path, monkeypatch):
    """Resolver refuses --fill before scanning, omits --fill from hint, sets 30m env, skips template items."""
    resolve_dir = tmp_path / "r1"
    child_cfg = tmp_path / "r1.yaml"
    env = resolve_run.child_env("tok", "r1", resolve_dir, child_cfg, {})
    assert env[review_run.CHILD_CONFIG_VARIABLE] == str(child_cfg)
    assert env["BASH_DEFAULT_TIMEOUT_MS"] == "1800000"
    assert env["BASH_MAX_TIMEOUT_MS"] == "1800000"
    assert env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"

    badge = _badge_page()
    art_badge = _textured_badge_page()
    data = _cbz_bytes([badge, art_badge])
    sig_str = images.sig_to_str(images.signature(Image.fromarray(badge)))
    tpl_key = _spot_template((200, 30, 30)).key_text()
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        sid, pf_id, _ = _seed_series_and_file(conn, site.cfg, series_key="ResGuard", cbz_data=data)
        dec_id = _seed_decision(conn, "ResGuard", sig_str, nature="contains junk", determiner="claude")
        _seed_dossier_with_kept(conn, "ResGuard", pf_id, "signature", sig_str, decision_id=dec_id)
        pf2 = int(
            db.one_row(
                conn,
                """INSERT INTO published_file (series_id, identity, library_path, state, origin)
                   VALUES (%s, '["",null,null,"2",""]', 'library/ResGuard/ch2.cbz', 'confirmed', 'pipeline')
                   RETURNING id""",
                (sid,),
            )[0]
        )
        _seed_dossier_with_kept(conn, "ResGuard", pf2, "template", tpl_key)
        all_wl = resolver_store.worklist(conn, include_attempted=False)
        assert {it.key_kind for it in all_wl} == {"signature", "template"}

    seen_calls: list[review_run.Call] = []
    monkeypatch.setattr(
        review_run,
        "launch",
        lambda call: (seen_calls.append(call), review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok"))[1],
    )
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)
    assert len(seen_calls) == 1
    assert "key_kind=signature" in seen_calls[0].manifest
    assert "key_kind=template" not in seen_calls[0].manifest

    # --fill refused inside junk resolve before opening CBZ; art-ground hint omits --fill.
    resolver_store.write_scope(resolve_dir, "r1", ["ResGuard"], [])
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, "r1")
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(resolve_dir))
    real_read_cbz = geometry_cmd.read_cbz
    monkeypatch.setattr(geometry_cmd, "read_cbz", lambda *_a, **_kw: pytest.fail("must refuse --fill before CBZ scan"))
    with (
        closing(db.connect(site.cfg)) as conn,
        pytest.raises(workflow.Refused, match="blank --fill is refused inside junk resolve"),
    ):
        blank.apply_if_clean(
            site.cfg,
            conn,
            blank.parse(
                f"{pf_id}:0",
                "20,20,60,60",
                None,
                "255,255,255",
                blank.BlankOptions(is_file=True),
            ),
        )
    monkeypatch.setattr(geometry_cmd, "read_cbz", real_read_cbz)
    with closing(db.connect(site.cfg)) as conn, pytest.raises(workflow.Refused) as exc:
        blank.apply_if_clean(
            site.cfg,
            conn,
            blank.parse(f"{pf_id}:1", "20,20,60,60", None, None, blank.BlankOptions(is_file=True)),
        )
    assert "--fill" not in str(exc.value)
    assert "--infill" in str(exc.value)


@budget(load="pure")
def test_resolve_prompt_contract():
    text = resolve_run.PROMPT.read_text(encoding="utf-8")
    flat = " ".join(text.split())
    for required in (
        "inspect --file FILE_ID PAGE --rulers [--rows START:END]",
        "run_in_background",
        "2>/dev/null",
        "blank --infill --apply-if-clean",
        "Read",
        "matches:",
        "--shape",
        "already blanks this mark",
        "already cuts this anchor",
        "are already removed",
        "overlaps this mark only partially",
        "matches this mark but skips it on art",
        "skipped on art",
        "non-blank skipped",
        "cross page boundary",
        "no_safe_geometry",
        "[edge ink!]",
        "grad < 0.32",
        "*-others*.png",
        "in the user message",
        "batching ALL `Read` calls",
        "resolve-record ITEM_ID",
        "page_size=WxH",
        "non-plain OCR ring; plain blank refuses <98%",
        "box_size=WxH",
        "exceeds single-box --infill",
        "max_infill_box=MWxMH",
        "strip_unit_rows=A:B",
        "all site lines are already removed",
        "decided_unit",
        "multi-line watermarks",
        "flagged hits",
        "Prefer `--shape X,Y ...` over a rectangular box",
        "move the vertices outward",
        "Never cut or blank a title card, official creator/staff credits",
        "Never cut or blank anti-piracy lines bundled in the same unit or card",
        "standalone anti-piracy line (not bundled in the same unit or card",
    ):
        assert required in flat, f"resolve_prompt.md missing {required!r}"
    assert flat.count("Localization Produced by Kakao Ent.") == 2
    assert "at the bottom of this prompt" not in flat
    assert "reader-etiquette lines ARE cuttable" not in flat
    assert "--fill" not in text
    assert "--solid" not in text


def _seed_two_kept(conn, cfg, series_key="Alpha"):
    base_sig = images.signature(Image.fromarray(_banner_page()))
    sig1 = images.sig_to_str(base_sig)
    sig2 = _sig_with_flip(base_sig, bits=8)
    sid, pf1, _ = _seed_series_and_file(conn, cfg, series_key=series_key)
    pf2 = int(
        db.one_row(
            conn,
            """INSERT INTO published_file (series_id, identity, library_path, state, origin)
               VALUES (%s, %s, %s, 'confirmed', 'pipeline') RETURNING id""",
            (sid, json.dumps(["", None, None, "2", ""]), f"library/{series_key}/ch002.cbz"),
        )[0]
    )
    dec1 = _seed_decision(conn, series_key, sig1, nature="contains junk")
    dec2 = _seed_decision(conn, series_key, sig2, nature="contains junk")
    d1 = _seed_dossier_with_kept(conn, series_key, pf1, "signature", sig1, decision_id=dec1)
    d2 = _seed_dossier_with_kept(conn, series_key, pf2, "signature", sig2, decision_id=dec2)
    return (pf1, d1, dec1, sig1), (pf2, d2, dec2, sig2)


@budget(load="db")
def test_resolve_run_skips_claude_when_all_items_covered(site, monkeypatch):
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        (pf1, _, dec1, sig1), (pf2, _, dec2, sig2) = _seed_two_kept(conn, site.cfg)
    by_sig = {sig1: dec1, sig2: dec2}
    monkeypatch.setattr(
        locate,
        "locate",
        lambda _cfg, _conn, items, _w, _d: [
            locate.Found((), 0, is_strip=False, reason=None, covered_by=(by_sig[it.key_value],), from_original=True)
            for it in items
        ],
    )
    monkeypatch.setattr(review_run, "launch", lambda *_a, **_kw: pytest.fail("Claude must not launch when all covered"))
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)
        assert (db.meta_get(conn, "junk-resolve.last_result") or "").startswith("ok:")
        assert db.meta_get(conn, "junk-resolve.last_success") is not None
        rows = conn.execute("SELECT result FROM resolver_attempt ORDER BY key_value").fetchall()
        assert [str(r[0]) for r in rows] == ["resolved", "resolved"]
        reached = {
            (int(r[0]), int(r[1])) for r in conn.execute("SELECT published_file_id, decision_id FROM reach").fetchall()
        }
        assert reached == {(pf1, dec1), (pf2, dec2)}


@budget(load="db")
@pytest.mark.parametrize(
    ("from_original", "applied_in_dossier", "expect_reach"),
    [(True, True, False), (True, False, True), (False, True, True)],
    ids=["orig-applied", "orig-unapplied", "lib-even-if-applied"],
)
def test_resolve_run_reach_safeguard_branches(site, monkeypatch, from_original, applied_in_dossier, expect_reach):
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _, pf1, _ = _seed_series_and_file(conn, site.cfg, series_key="Safeguard")
        sig = images.sig_to_str(images.signature(Image.fromarray(_banner_page())))
        dec = _seed_decision(conn, "Safeguard", sig, nature="junk")
        dos = _seed_dossier_with_kept(conn, "Safeguard", pf1, "signature", sig, decision_id=dec)
        if applied_in_dossier:
            conn.execute(
                """INSERT INTO judged_unit (dossier_id, unit_no, series_key, key_kind, key_value,
                                            nature, determiner, decision_id, resolution)
                   VALUES (%s, 1, 'Safeguard', 'template', 'tpl-1', 'junk', 'human', %s, 'blanked')""",
                (dos, dec),
            )
    monkeypatch.setattr(
        locate,
        "locate",
        lambda *_a: [locate.Found((), 0, is_strip=False, reason=None, covered_by=(dec,), from_original=from_original)],
    )
    monkeypatch.setattr(review_run, "launch", lambda *_a, **_kw: pytest.fail("Claude must not launch"))
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)
        reached = conn.execute("SELECT published_file_id, decision_id FROM reach").fetchall()
        assert bool(reached) is expect_reach
        if expect_reach:
            assert [(int(r[0]), int(r[1])) for r in reached] == [(pf1, dec)]


@budget(load="db")
def test_resolve_run_skips_covered_item_when_decision_retired_meanwhile(site, monkeypatch):
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _, pf1, _ = _seed_series_and_file(conn, site.cfg, series_key="StaleRace")
        sig = images.sig_to_str(images.signature(Image.fromarray(_banner_page())))
        dec = _seed_decision(conn, "StaleRace", sig, nature="junk")
        _seed_dossier_with_kept(conn, "StaleRace", pf1, "signature", sig, decision_id=dec)

    locate_calls = 0

    def _retire_then_return(_cfg, conn, *_a):
        nonlocal locate_calls
        locate_calls += 1
        assert locate_calls == 1, "stale-skipped item must stop the drain after 1 session"
        with db.transaction(conn):
            act = decision_store.new_act(conn, "retire", db.now(conn))
            decision_store.retire(conn, [dec], act)
        return [locate.Found((), 0, is_strip=False, reason=None, covered_by=(dec,), from_original=True)]

    monkeypatch.setattr(locate, "locate", _retire_then_return)
    monkeypatch.setattr(review_run, "launch", lambda *_a, **_kw: pytest.fail("Claude must not launch"))
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)
        assert locate_calls == 1
        assert db.one_row(conn, "SELECT count(*) FROM resolver_attempt")[0] == 0
        assert db.one_row(conn, "SELECT count(*) FROM reach")[0] == 0
        assert "stale skipped" in (db.meta_get(conn, "junk-resolve.last_result") or "")


@budget(load="db")
def test_resolve_run_mixed_batch_clean_exit_and_failing_claude(site, monkeypatch):
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        (_, _, dec1, sig1), (_, _, _, sig2) = _seed_two_kept(conn, site.cfg, series_key="Mixed")
    # Locate returns item order; match by key_value so test does not depend on query sort order.
    monkeypatch.setattr(
        locate,
        "locate",
        lambda _cfg, _conn, items, _w, _d: [
            locate.Found((), 0, is_strip=False, reason=None, covered_by=(dec1,), from_original=True)
            if it.key_value == sig1
            else NOWHERE
            for it in items
        ],
    )
    seen_scopes: list[resolver_store.Scope] = []
    seen_manifests: list[str] = []

    def _clean_claude(call: review_run.Call) -> review_run.Outcome:
        seen_scopes.append(resolver_store.read_scope(call.cwd))
        seen_manifests.append(call.manifest)
        return review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok")

    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with monkeypatch.context() as mp, closing(db.connect(run_cfg)) as conn:
        mp.setattr(review_run, "launch", _clean_claude)
        resolve_run.run(run_cfg, conn)
        assert len(seen_scopes) == 1
        assert [(it.id, it.key_value) for it in seen_scopes[0].items] == [(1, sig2)]
        assert seen_manifests[0].count("item 1\t") == 1
        assert "item 2\t" not in seen_manifests[0]
        got = {str(r[0]): str(r[1]) for r in conn.execute("SELECT key_value, result FROM resolver_attempt").fetchall()}
        assert got == {sig1: "resolved", sig2: "failed"}

    # Failing Claude outcome leaves item 1 resolved and records 0 attempts for item 2.
    with closing(db.connect(run_cfg)) as conn, db.transaction(conn):
        conn.execute("DELETE FROM resolver_attempt")
    with monkeypatch.context() as mp, closing(db.connect(run_cfg)) as conn:
        mp.setattr(
            review_run,
            "launch",
            lambda _call: review_run.Outcome("error: exit 1", ran=True, text="boom"),
        )
        with pytest.raises(review_run.ReviewError):
            resolve_run.run(run_cfg, conn)
        got = {str(r[0]): str(r[1]) for r in conn.execute("SELECT key_value, result FROM resolver_attempt").fetchall()}
        assert got == {sig1: "resolved"}


@budget(load="db")
def test_resolve_run_build_manifest_unreachable_preserves_covered(site, monkeypatch):
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        (_, _, dec1, sig1), _ = _seed_two_kept(conn, site.cfg, series_key="Unreach")
    monkeypatch.setattr(
        locate,
        "locate",
        lambda _cfg, _conn, items, _w, _d: [
            locate.Found((), 0, is_strip=False, reason=None, covered_by=(dec1,), from_original=True)
            if it.key_value == sig1
            else NOWHERE
            for it in items
        ],
    )

    def _down(*_a, **_kw):
        svc = "share"
        raise workflow.Unreachable(svc, "down")

    monkeypatch.setattr(resolve_run, "build_manifest", _down)
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)  # must NOT raise ReviewError
        assert db.meta_get(conn, "junk-resolve.last_result") == "unreachable: share"
        got = {str(r[0]): str(r[1]) for r in conn.execute("SELECT key_value, result FROM resolver_attempt").fetchall()}
        assert got == {sig1: "resolved"}


@budget(load="db")
def test_resolve_run_missing_token_fails_before_locate_even_when_all_covered(site, monkeypatch):
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _seed_two_kept(conn, site.cfg, series_key="NoTok")
    monkeypatch.setattr(locate, "locate", lambda *_a: pytest.fail("locate must not run without claude_token"))
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    run_cfg["junk"]["claude_token"] = None
    with closing(db.connect(run_cfg)) as conn:
        with pytest.raises(review_run.ReviewError, match="claude_token"):
            resolve_run.run(run_cfg, conn)
        assert db.one_row(conn, "SELECT count(*) FROM resolver_attempt")[0] == 0


@budget(load="db")
def test_resolve_run_mixed_stale_and_active_does_not_fail_stale(site, monkeypatch):
    """In a mixed batch, a stale-skipped covered item is not marked failed when Claude finishes cleanly."""
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        (_, _, dec1, sig1), (_, _, _, sig2) = _seed_two_kept(conn, site.cfg, series_key="StaleMix")

    locate_calls = 0

    def _retire_and_locate(_cfg, conn, items, *_a):
        nonlocal locate_calls
        locate_calls += 1
        assert locate_calls == 1, "stale-skipped item must stop the drain after 1 session"
        with db.transaction(conn):
            act = decision_store.new_act(conn, "retire", db.now(conn))
            decision_store.retire(conn, [dec1], act)
        return [
            locate.Found((), 0, is_strip=False, reason=None, covered_by=(dec1,), from_original=True)
            if it.key_value == sig1
            else NOWHERE
            for it in items
        ]

    monkeypatch.setattr(locate, "locate", _retire_and_locate)
    monkeypatch.setattr(review_run, "launch", lambda _call: review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok"))
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)
        assert locate_calls == 1
        got = {str(r[0]): str(r[1]) for r in conn.execute("SELECT key_value, result FROM resolver_attempt").fetchall()}
        assert got == {sig2: "failed"}


@budget(load="db")
def test_resolve_run_multifile_cluster_real_locate_reaches_unapplied_sibling(site, tmp_path, monkeypatch):
    """Real locate + 2-file cluster: applied original sample is skipped, unapplied sibling enters reach."""
    page = np.full((1200, 400, 3), 255, np.uint8)
    stamp = np.full((44, 200, 3), 30, np.uint8)
    for x in range(0, 200, 14):
        stamp[:, x : x + 7] = 200
    stamp[10:26, 20:180] = (255, 0, 0)
    page[300:344, 100:300] = stamp
    cbz_bytes = _cbz_bytes([page])
    badge = badges.make(page, (90, 290, 310, 354), 400, (255, 255, 255))
    sample_png = tmp_path / "p0.png"
    Image.fromarray(page).save(sample_png)
    sig = segment.segment_chapter([str(sample_png)], ["000.png"], [(400, 1200)], layout="pages").units[0]["signature"]

    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        # Insert sibling first (lower id) and sample second (higher id) so `worklist` (pf.id DESC) picks pf_sample.
        sid, pf_sib, lib1 = _seed_series_and_file(conn, site.cfg, series_key="ClusterReal", cbz_data=cbz_bytes)
        orig1 = lib1.with_name("orig1.cbz")
        orig1.write_bytes(cbz_bytes)
        conn.execute(
            "UPDATE published_file SET original = %s WHERE id = %s",
            (config.to_stored(site.cfg, orig1), pf_sib),
        )
        lib2 = lib1.with_name("ch002.cbz")
        lib2.write_bytes(cbz_bytes)
        orig2 = lib1.with_name("orig2.cbz")
        orig2.write_bytes(cbz_bytes)
        pf_sample = int(
            db.one_row(
                conn,
                """INSERT INTO published_file (series_id, identity, library_path, state, origin, original)
                   VALUES (%s, %s, %s, 'confirmed', 'pipeline', %s) RETURNING id""",
                (
                    sid,
                    json.dumps(["", None, None, "2", ""]),
                    config.to_stored(site.cfg, lib2),
                    config.to_stored(site.cfg, orig2),
                ),
            )[0]
        )
        at = db.now(conn)
        act = decision_store.new_act(conn, "seed-search", at)
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="ClusterReal",
                nature="junk",
                determiner="human",
                decided_at=at,
                keys=(decision_store.KeySpec("template", badges.search_key(badge)),),
                command="seed-search",
                found_by="search",
                geometry=json.dumps({"kind": "paint", "fill": [255, 255, 255], "shape": False}),
            ),
            act_id=act,
        )
        assert res.decision_id is not None
        dec = res.decision_id
        d_sample = _seed_dossier_with_kept(conn, "ClusterReal", pf_sample, "signature", sig, decision_id=dec)
        # Sample file's dossier already applied `dec`; sibling file's dossier has NOT applied `dec`.
        conn.execute(
            """INSERT INTO judged_unit (dossier_id, unit_no, series_key, key_kind, key_value,
                                        nature, determiner, decision_id, resolution)
               VALUES (%s, 1, 'ClusterReal', 'template', %s, 'junk', 'human', %s, 'blanked')""",
            (d_sample, badges.search_key(badge), dec),
        )
        _seed_dossier_with_kept(conn, "ClusterReal", pf_sib, "signature", sig, decision_id=dec)

    def _red_boxes(arr, *_a, **_kw):
        im = np.asarray(arr)
        red = (im[..., 0] > 200) & (im[..., 1] < 60) & (im[..., 2] < 60)
        ys, xs = np.nonzero(red)
        if not len(xs):
            return []
        return [((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), "READ AT EXAMPLE.COM")]

    monkeypatch.setattr(ocr, "boxes", _red_boxes)
    monkeypatch.setattr(review_run, "launch", lambda *_a, **_kw: pytest.fail("Claude must not launch"))
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        items = resolver_store.worklist(conn, include_attempted=False)
        assert len(items) == 1
        assert items[0].sample_file_id == pf_sample
        assert set(items[0].file_ids) == {pf_sample, pf_sib}
        resolve_run.run(run_cfg, conn)
        reached = {
            (int(r[0]), int(r[1])) for r in conn.execute("SELECT published_file_id, decision_id FROM reach").fetchall()
        }
        assert reached == {(pf_sib, dec)}
        attempts = conn.execute("SELECT result FROM resolver_attempt").fetchall()
        assert [str(r[0]) for r in attempts] == ["resolved"]


@budget(load="db")
def test_resolve_run_picture_found_covered_settles_without_claude(site, monkeypatch):
    """Real locate finds a non-matching item by its kept picture; covering template settles it with reach."""
    rng = np.random.default_rng(7)
    page = np.full((1200, 400, 3), 255, np.uint8)
    for top, bot in ((500, 660), (780, 900)):
        small = rng.integers(60, 200, ((bot - top) // 8, 50), np.uint8)
        page[top:bot] = np.stack([np.asarray(Image.fromarray(small).resize((400, bot - top)))] * 3, axis=-1)
    stamp = np.full((44, 200, 3), 30, np.uint8)
    for x in range(0, 200, 14):
        stamp[:, x : x + 7] = 200
    stamp[10:26, 20:180] = (255, 0, 0)
    page[700:744, 100:300] = stamp
    cbz_bytes = _cbz_bytes([page])
    badge = badges.make(page, (90, 690, 310, 754), 400, (255, 255, 255))

    dec_dir = config.abs_path(site.cfg["paths"]["candidates"]) / question_store.DECIDED / "pic-cov"
    dec_dir.mkdir(parents=True)
    Image.fromarray(page[500:900]).save(dec_dir / "unit.png")

    other_small = np.random.default_rng(99).integers(60, 200, (12, 50), np.uint8)
    other_img = Image.fromarray(np.stack([np.asarray(Image.fromarray(other_small).resize((400, 90)))] * 3, axis=-1))
    no_unit_key = images.sig_to_str(images.signature(other_img))

    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _, pf_id, _ = _seed_series_and_file(conn, site.cfg, series_key="PicResolve", cbz_data=cbz_bytes)
        at = db.now(conn)
        act = decision_store.new_act(conn, "seed-pic-resolve", at)
        kept_res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="PicResolve",
                nature="contains junk",
                determiner="claude",
                decided_at=at,
                keys=(decision_store.KeySpec("signature", no_unit_key),),
                command="seed-kept",
                images="pic-cov",
            ),
            act_id=act,
        )
        assert kept_res.decision_id is not None
        search_res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="PicResolve",
                nature="junk",
                determiner="human",
                decided_at=at,
                keys=(decision_store.KeySpec("template", badges.search_key(badge)),),
                command="seed-search",
                found_by="search",
                geometry=json.dumps({"kind": "paint", "fill": [255, 255, 255], "shape": False}),
            ),
            act_id=act,
        )
        assert search_res.decision_id is not None
        cov_dec = search_res.decision_id
        _seed_dossier_with_kept(conn, "PicResolve", pf_id, "signature", no_unit_key, decision_id=kept_res.decision_id)

    def _red_boxes(arr, *_a, **_kw):
        im = np.asarray(arr)
        red = (im[..., 0] > 200) & (im[..., 1] < 60) & (im[..., 2] < 60)
        ys, xs = np.nonzero(red)
        if not len(xs):
            return []
        return [((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), "READ AT EXAMPLE.COM")]

    monkeypatch.setattr(ocr, "boxes", _red_boxes)
    monkeypatch.setattr(review_run, "launch", lambda *_a, **_kw: pytest.fail("Claude must not launch"))
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)
        assert (db.meta_get(conn, "junk-resolve.last_result") or "").startswith("ok:")
        attempts = conn.execute("SELECT result FROM resolver_attempt").fetchall()
        assert [str(r[0]) for r in attempts] == ["resolved"]
        reached = {
            (int(r[0]), int(r[1])) for r in conn.execute("SELECT published_file_id, decision_id FROM reach").fetchall()
        }
        assert reached == {(pf_id, cov_dec)}


def _seed_distinct_alpha(conn, cfg, count: int) -> None:
    """Seed `count` distinct Alpha signature kept units across confirmed published files."""
    tiles, aspect = images.signature(Image.fromarray(_banner_page()))
    sid, pf_first, _ = _seed_series_and_file(conn, cfg, series_key="Alpha")
    _seed_dossier_with_kept(
        conn, "Alpha", pf_first, "signature", images.sig_to_str(((tiles[0] ^ 0xFF, *tiles[1:]), aspect))
    )
    for k in range(2, count + 1):
        esig = images.sig_to_str(((tiles[0] ^ (0xFF << (4 * (k - 1))), *tiles[1:]), aspect))
        pf_cur = int(
            db.one_row(
                conn,
                """INSERT INTO published_file (series_id, identity, library_path, state, origin)
                   VALUES (%s, %s, %s, 'confirmed', 'pipeline') RETURNING id""",
                (sid, json.dumps(["", None, None, str(k), ""]), f"library/Alpha/ch{k}.cbz"),
            )[0]
        )
        _seed_dossier_with_kept(conn, "Alpha", pf_cur, "signature", esig)


@budget(load="db")
def test_resolve_run_scheduled_stops_between_sessions_on_pause(site, monkeypatch, caplog):
    """A scheduled drain stops before session 2 when paused during session 1, keeping session 1 meta."""
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _seed_distinct_alpha(conn, site.cfg, 6)
    seen_calls: list[review_run.Call] = []
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:

        def _launch_and_pause(call: review_run.Call) -> review_run.Outcome:
            seen_calls.append(call)
            pause.set_pause(conn)
            return review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok")

        monkeypatch.setattr(review_run, "launch", _launch_and_pause)
        with caplog.at_level("INFO", logger="manga_pipeline.junk.resolve_run"):
            resolve_run.run(run_cfg, conn, scheduled=True)
        assert len(seen_calls) == 1
        assert len(resolver_store.worklist(conn, include_attempted=False)) == 1
        assert db.meta_get(conn, "junk-resolve.last_result") == "ok: 1 turn(s)"
        assert db.meta_get(conn, "junk-resolve.last_success") is not None
        assert "automation paused since" in caplog.text


@budget(load="db")
def test_resolve_run_scheduled_already_paused_runs_nothing(site, monkeypatch):
    """A scheduled run started while paused touches neither meta nor scratch and launches 0 sessions."""
    stale = config.abs_path(site.cfg["paths"]["scratch"]) / resolve_run.SCRATCH
    stale.mkdir(parents=True, exist_ok=True)
    leftover = stale / "leftover.tmp"
    leftover.write_bytes(b"keep")
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _seed_distinct_alpha(conn, site.cfg, 1)
    monkeypatch.setattr(review_run, "launch", lambda *_a, **_kw: pytest.fail("must not launch while paused"))
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        pause.set_pause(conn)
        resolve_run.run(run_cfg, conn, scheduled=True)
        assert db.meta_get(conn, "junk-resolve.last_start") is None
        assert db.meta_get(conn, "junk-resolve.last_result") is None
        assert db.meta_get(conn, "junk-resolve.last_success") is None
        assert leftover.exists(), "already-paused run leaves scratch untouched"


@budget(load="db")
def test_resolve_run_unscheduled_ignores_pause(site, monkeypatch):
    """A manual (unscheduled) run drains every batch even while automation is paused."""
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _seed_distinct_alpha(conn, site.cfg, 6)
    seen_calls: list[review_run.Call] = []
    monkeypatch.setattr(
        review_run,
        "launch",
        lambda call: (seen_calls.append(call), review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok"))[1],
    )
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        pause.set_pause(conn)
        resolve_run.run(run_cfg, conn, scheduled=False)
        assert len(seen_calls) == 2
        assert resolver_store.worklist(conn, include_attempted=False) == []


@budget(load="db")
@pytest.mark.parametrize(
    ("delta_s", "want_calls"),
    [(0, 1), (-1, 2)],
    ids=["budget-spent", "under-budget"],
)
def test_resolve_run_stops_after_run_budget_and_ends_ok(site, monkeypatch, caplog, delta_s, want_calls):
    """Drain stops before starting another session once junk.resolve_budget_minutes elapses, leaving last_result ok."""
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _seed_distinct_alpha(conn, site.cfg, 6)
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    spent = run_cfg["junk"]["resolve_budget_minutes"] * 60 + delta_s
    clock = [0.0]
    seen_calls: list[review_run.Call] = []

    def _launch(call: review_run.Call) -> review_run.Outcome:
        seen_calls.append(call)
        clock[0] = float(spent)
        return review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok")

    monkeypatch.setattr(resolve_run, "_clock", lambda: clock[0])
    monkeypatch.setattr(review_run, "launch", _launch)
    with caplog.at_level("INFO", logger="manga_pipeline.junk.resolve_run"), closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)
        assert len(seen_calls) == want_calls
        assert db.meta_get(conn, "junk-resolve.last_result") == "ok: 1 turn(s)"
        assert db.meta_get(conn, "junk-resolve.last_success") is not None
    if want_calls == 1:
        assert "run budget" in caplog.text
    else:
        assert "run budget" not in caplog.text


@budget(load="db")
def test_resolve_run_all_covered_batch_continues_to_next_batch(site, monkeypatch):
    """An all-covered session with 0 stale items records resolved and drains into batch 2."""
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _seed_distinct_alpha(conn, site.cfg, 6)
        cov_sig = images.sig_to_str(images.signature(Image.fromarray(_banner_page())))
        cov_dec = _seed_decision(conn, "Alpha", cov_sig, nature="junk")
    locate_calls = 0

    def _locate(_cfg, _conn, items, *_a):
        nonlocal locate_calls
        locate_calls += 1
        if locate_calls == 1:
            return [
                locate.Found((), 0, is_strip=False, reason=None, covered_by=(cov_dec,), from_original=True)
                for _ in items
            ]
        return [NOWHERE for _ in items]

    launched: list[review_run.Call] = []
    monkeypatch.setattr(locate, "locate", _locate)
    monkeypatch.setattr(
        review_run,
        "launch",
        lambda call: (launched.append(call), review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok"))[1],
    )
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    with closing(db.connect(run_cfg)) as conn:
        resolve_run.run(run_cfg, conn)
        assert locate_calls == 2
        assert len(launched) == 1
        assert db.meta_get(conn, "junk-resolve.last_result") == "ok: 1 turn(s)"
        assert resolver_store.worklist(conn, include_attempted=False) == []


@budget(load="db")
@pytest.mark.parametrize("kind", ["error", "unreachable"])
def test_resolve_run_stops_drain_immediately_on_error_or_unreachable(site, monkeypatch, kind):
    """A failing or unreachable session 2 stops the drain while keeping session 1's last_success."""
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        _seed_distinct_alpha(conn, site.cfg, 7)
    calls = 0
    run_cfg = copy.deepcopy(site.cfg)
    run_cfg["junk"]["claude_path"] = sys.executable
    if kind == "error":

        def _launch_ok_then_fail(_call: review_run.Call) -> review_run.Outcome:
            nonlocal calls
            calls += 1
            if calls == 1:
                return review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok")
            return review_run.Outcome("error: rate limit", ran=True, text="limit")

        monkeypatch.setattr(review_run, "launch", _launch_ok_then_fail)
        with closing(db.connect(run_cfg)) as conn:
            with pytest.raises(review_run.ReviewError, match="rate limit"):
                resolve_run.run(run_cfg, conn)
            assert calls == 2
            assert db.meta_get(conn, "junk-resolve.last_result") == "error: rate limit"
            assert db.meta_get(conn, "junk-resolve.last_success") is not None
            assert len(resolver_store.worklist(conn, include_attempted=False)) == 2
    else:
        real_locate = locate.locate

        def _ok_then_down(*args):
            nonlocal calls
            calls += 1
            if calls == 1:
                return real_locate(*args)
            svc = "share"
            raise workflow.Unreachable(svc, "down")

        monkeypatch.setattr(locate, "locate", _ok_then_down)
        monkeypatch.setattr(
            review_run, "launch", lambda _call: review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok")
        )
        with closing(db.connect(run_cfg)) as conn:
            resolve_run.run(run_cfg, conn)
            assert calls == 2
            assert db.meta_get(conn, "junk-resolve.last_result") == "unreachable: share"
            assert db.meta_get(conn, "junk-resolve.last_success") is not None
            assert len(resolver_store.worklist(conn, include_attempted=False)) == 2


def _add_file_in_series(conn, cfg, series_id: int, series_key: str, num: int) -> int:
    lib_path = config.abs_path(cfg["paths"]["library"]) / series_key / f"ch{num:03d}.cbz"
    ident = json.dumps(["", None, None, str(num), ""])
    row = db.one_row(
        conn,
        """INSERT INTO published_file (series_id, identity, library_path, state, origin, original)
           VALUES (%s, %s, %s, 'confirmed', 'pipeline', NULL) RETURNING id""",
        (series_id, ident, config.to_stored(cfg, lib_path)),
    )
    return int(row[0])


def _distinct_sigs(count: int) -> list[str]:
    tiles, aspect = images.signature(Image.fromarray(_banner_page()))
    return [images.sig_to_str(((tiles[0] ^ (0xFFFF << (i * 4)), *tiles[1:]), aspect)) for i in range(count)]


@budget(load="db")
def test_worklist_excludes_retired_and_superseded_decisions(site):
    """Retired or superseded decision_ids without an active contains junk match leave the worklist."""
    sig_null, sig_content, sig_junk, sig_retired, sig_sup_content = _distinct_sigs(5)
    badge = badges.Badge(
        np.full((20, 20), 120, np.uint8), np.ones((20, 20), dtype=bool), 20, (255, 255, 255), shape=False
    )
    tpl_key = badges.search_key(badge)

    with closing(db.connect(site.cfg)) as conn:
        with db.transaction(conn):
            sid, pf_null, _ = _seed_series_and_file(conn, site.cfg, series_key="Alpha")
            pf_content = _add_file_in_series(conn, site.cfg, sid, "Alpha", 2)
            pf_junk = _add_file_in_series(conn, site.cfg, sid, "Alpha", 3)
            pf_retired = _add_file_in_series(conn, site.cfg, sid, "Alpha", 4)
            pf_tpl = _add_file_in_series(conn, site.cfg, sid, "Alpha", 5)
            pf_sup = _add_file_in_series(conn, site.cfg, sid, "Alpha", 6)

            dec_content = _seed_decision(conn, "Alpha", sig_content)
            dec_junk = _seed_decision(conn, "Alpha", sig_junk)
            dec_retired = _seed_decision(conn, "Alpha", sig_retired)
            dec_sup_old = _seed_decision(conn, "Alpha", sig_sup_content)
            dec_sup_new = _seed_decision(
                conn, "Alpha", _sig_with_flip(images.sig_from_str(sig_sup_content), 1), nature="content"
            )
            conn.execute(
                "UPDATE decision SET superseded_by = %s, active = FALSE WHERE id = %s", (dec_sup_new, dec_sup_old)
            )
            conn.execute("UPDATE decision_key SET active = FALSE WHERE decision_id = %s", (dec_sup_old,))

            at = db.now(conn)
            tpl_act = decision_store.new_act(conn, "seed tpl", at)
            tpl_res = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="Alpha",
                    nature="junk",
                    determiner="claude",
                    decided_at=at,
                    keys=(decision_store.KeySpec("template", tpl_key),),
                    command="seed tpl",
                    found_by="search",
                    geometry=json.dumps({"kind": "paint", "fill": [255, 255, 255], "shape": False}),
                ),
                act_id=tpl_act,
            )
            assert tpl_res.decision_id is not None
            dec_tpl = tpl_res.decision_id
            decision_store.retire(conn, [dec_tpl], decision_store.new_act(conn, "undo tpl", at, undoes=tpl_act))

            _seed_dossier_with_kept(conn, "Alpha", pf_null, "signature", sig_null, decision_id=None)
            _seed_dossier_with_kept(conn, "Alpha", pf_content, "signature", sig_content, decision_id=dec_content)
            _seed_dossier_with_kept(conn, "Alpha", pf_junk, "signature", sig_junk, decision_id=dec_junk)
            _seed_dossier_with_kept(conn, "Alpha", pf_retired, "signature", sig_retired, decision_id=dec_retired)
            _seed_dossier_with_kept(conn, "Alpha", pf_tpl, "template", tpl_key, nature="junk", decision_id=dec_tpl)
            _seed_dossier_with_kept(conn, "Alpha", pf_sup, "signature", sig_sup_content, decision_id=dec_sup_old)

        at = db.now(conn)
        redecide.redecide(conn, [dec_content], "content", at)
        redecide.redecide(conn, [dec_junk], "junk", at)
        redecide.retire(conn, [dec_retired], at)

        for include_attempted in (False, True):
            items = resolver_store.worklist(conn, include_attempted=include_attempted)
            assert [it.key_value for it in items] == [sig_null]
            assert items[0].decision_id is None


@budget(load="db")
def test_worklist_rebinds_active_contains_junk_replacements(site):
    """Retired signature rows rebind via exact or near match to active contains junk decisions."""
    sig_notrain, sig_kept_junk, sig_sup_cj = _distinct_sigs(3)
    sig_notrain_near = _sig_with_flip(images.sig_from_str(sig_notrain), 1)

    with closing(db.connect(site.cfg)) as conn:
        with db.transaction(conn):
            sid, pf_notrain, _ = _seed_series_and_file(conn, site.cfg, series_key="Alpha")
            pf_notrain_near = _add_file_in_series(conn, site.cfg, sid, "Alpha", 2)
            pf_kept_junk = _add_file_in_series(conn, site.cfg, sid, "Alpha", 3)
            pf_sup_cj = _add_file_in_series(conn, site.cfg, sid, "Alpha", 4)

            dec_notrain = _seed_decision(conn, "Alpha", sig_notrain)
            conn.execute("UPDATE decision SET images = 'q-notrain-1-0' WHERE id = %s", (dec_notrain,))
            dec_kept_junk = _seed_decision(conn, "Alpha", sig_kept_junk, nature="junk", determiner="claude")
            dec_sup_old = _seed_decision(conn, "Alpha", sig_sup_cj, nature="contains junk", determiner="claude")
            dec_sup_new = _seed_decision(
                conn, "Alpha", _sig_with_flip(images.sig_from_str(sig_sup_cj), 1), determiner="human"
            )
            conn.execute("UPDATE decision SET images = 'q-sup-cj-1-0' WHERE id = %s", (dec_sup_new,))
            conn.execute(
                "UPDATE decision SET superseded_by = %s, active = FALSE WHERE id = %s", (dec_sup_new, dec_sup_old)
            )
            conn.execute("UPDATE decision_key SET active = FALSE WHERE decision_id = %s", (dec_sup_old,))

            _seed_dossier_with_kept(conn, "Alpha", pf_notrain, "signature", sig_notrain, decision_id=dec_notrain)
            _seed_dossier_with_kept(
                conn, "Alpha", pf_notrain_near, "signature", sig_notrain_near, decision_id=dec_notrain
            )
            _seed_dossier_with_kept(
                conn,
                "Alpha",
                pf_kept_junk,
                "signature",
                sig_kept_junk,
                nature="junk",
                determiner="claude",
                decision_id=dec_kept_junk,
            )
            _seed_dossier_with_kept(
                conn, "Alpha", pf_sup_cj, "signature", sig_sup_cj, determiner="claude", decision_id=dec_sup_old
            )

        at = db.now(conn)
        nt_1 = decision_store.act_rows(conn, redecide.no_train(conn, [dec_notrain], at), "wrote")[0]
        nt_2 = decision_store.act_rows(conn, redecide.no_train(conn, [nt_1], at, clear=True), "wrote")[0]
        kj_new = decision_store.act_rows(conn, redecide.redecide(conn, [dec_kept_junk], "contains-junk", at), "wrote")[
            0
        ]

        for include_attempted in (False, True):
            by_key = {it.key_value: it for it in resolver_store.worklist(conn, include_attempted=include_attempted)}
            assert set(by_key) == {sig_notrain_near, sig_kept_junk, sig_sup_cj}

            nt_item = by_key[sig_notrain_near]
            assert set(nt_item.file_ids) == {pf_notrain, pf_notrain_near}
            assert (nt_item.decision_id, nt_item.decision_images, nt_item.nature) == (
                nt_2,
                "q-notrain-1-0",
                "contains junk",
            )
            kj_item = by_key[sig_kept_junk]
            assert (kj_item.decision_id, kj_item.nature, kj_item.determiner) == (kj_new, "contains junk", "human")
            sup_item = by_key[sig_sup_cj]
            assert (sup_item.decision_id, sup_item.decision_images, sup_item.nature, sup_item.determiner) == (
                dec_sup_new,
                "q-sup-cj-1-0",
                "contains junk",
                "human",
            )


@budget(load="db", seconds=20)
def test_resolve_run_keeps_last_start_fixed_and_writes_last_end_only_on_exit(site, monkeypatch):
    """Multi-session `resolve_run.run` stamps `last_start` once, leaves `last_end` unset between batches, ends once."""
    site.cfg["junk"]["resolve_batch"] = 1
    with closing(db.connect(site.cfg)) as conn:
        with db.transaction(conn):
            for n, key in enumerate(("Alpha", "Beta")):
                _, pf_id, _ = _seed_series_and_file(conn, site.cfg, series_key=key)
                sig = images.sig_to_str(images.signature(Image.fromarray(_banner_page(y=20 + 60 * n))))
                dec = _seed_decision(conn, key, sig)
                _seed_dossier_with_kept(conn, key, pf_id, "signature", sig, decision_id=dec)
        seen: list[tuple[str | None, str | None, str | None, str | None]] = []

        def fake_session(_cfg, c, session, hb):
            seen.append(
                (
                    db.meta_get(c, "junk-resolve.last_start"),
                    db.meta_get(c, "junk-resolve.last_end"),
                    db.meta_get(c, "junk-resolve.last_heartbeat"),
                    session.items[0].series_key,
                )
            )
            hb.beat()
            for it in session.items:
                resolver_store.record_attempt(c, it.series_key, it.key_kind, it.key_value, "resolved")
            return ("ok: 1 turn(s)", False, (), False)

        monkeypatch.setattr(resolve_run, "_run_session", fake_session)
        real_now = db.now
        calls = [0]

        def ticking_now(c):
            calls[0] += 1
            base = datetime.fromisoformat(real_now(c))
            # Advance clock between the final batch end and run()'s exit stamp.
            return (base + timedelta(seconds=2 * calls[0])).isoformat()

        monkeypatch.setattr(db, "now", ticking_now)
        resolve_run.run(site.cfg, conn)
        assert len(seen) == 2
        assert seen[0][0] is not None
        assert seen[0][0] == seen[1][0], "last_start stays fixed across back-to-back sessions"
        assert seen[0][1] is None, "last_end is not stamped between batches"
        assert seen[1][1] is None, "last_end is not stamped between batches"
        assert seen[0][2] is not None
        assert seen[1][2] is not None
        last_end = db.meta_get(conn, "junk-resolve.last_end")
        last_success = db.meta_get(conn, "junk-resolve.last_success")
        assert last_end is not None
        assert last_success == last_end, "successful drain stamps last_success at last_end"
        assert db.meta_get(conn, "junk-resolve.last_heartbeat") == last_end
        assert db.meta_get(conn, "junk-resolve.first_start") is None
        run_row = dict(status.runs(conn)["junk-resolve"])
        now_dt = datetime.fromisoformat(last_end) + timedelta(seconds=10)
        assert dashboard.worker_colour(run_row, paused=False, running=False, now=now_dt) == ("green", "ok")


@budget(load="db")
def test_resolve_run_records_unexpected_exception_and_suppresses_secondary_db_error(site, monkeypatch):
    """Unexpected `run()` errors record `error: ...` in `last_result`; secondary `db.Error` on exit does not mask."""
    with closing(db.connect(site.cfg)) as conn:

        def boom(_conn, _cfg, _series_keys):
            msg = "worklist broke"
            raise RuntimeError(msg)

        monkeypatch.setattr(resolve_run, "_select_batch", boom)
        with pytest.raises(RuntimeError, match="worklist broke"):
            resolve_run.run(site.cfg, conn)
        assert (db.meta_get(conn, "junk-resolve.last_result") or "").startswith("error: RuntimeError: worklist broke")
        assert db.meta_get(conn, "junk-resolve.last_end") is not None

        def dead_select(_conn, _cfg, _series_keys):
            msg = "connection terminated"
            raise db.OperationalError(msg)

        def dead_end(*_args, **_kwargs):
            msg = "server closed"
            raise db.OperationalError(msg)

        monkeypatch.setattr(resolve_run, "_select_batch", dead_select)
        monkeypatch.setattr(resolve_run, "_record_run_end", dead_end)
        with pytest.raises(db.OperationalError, match="connection terminated"):
            resolve_run.run(site.cfg, conn)

        # A db.OperationalError inside _run_session is not masked when record_session_end fails on exit.
        with db.transaction(conn):
            _, pf_id, _ = _seed_series_and_file(conn, site.cfg, series_key="DeadSess")
            sig = images.sig_to_str(images.signature(Image.fromarray(_banner_page())))
            dec = _seed_decision(conn, "DeadSess", sig)
            _seed_dossier_with_kept(conn, "DeadSess", pf_id, "signature", sig, decision_id=dec)

        def dead_session(*_args, **_kwargs):
            msg = "session killed"
            raise db.OperationalError(msg)

        def dead_session_end(*_args, **_kwargs):
            msg = "cannot write session end"
            raise db.OperationalError(msg)

        monkeypatch.setattr(resolve_run, "_select_batch", lambda *_a, **_kw: [object()])
        monkeypatch.setattr(resolve_run, "_run_session", dead_session)
        monkeypatch.setattr(review_run, "record_session_end", dead_session_end)
        with pytest.raises(db.OperationalError, match="session killed"):
            resolve_run.run(site.cfg, conn)


@budget(load="db", seconds=20)
def test_cut_and_blank_beat_resolver_heartbeat_only_inside_resolve(site, monkeypatch, tmp_path):
    """`cut` and flat `blank` beat `junk-resolve.last_heartbeat` inside `junk resolve`, and not outside."""
    page_cut = _banner_page()
    page_blank = _badge_page()
    pf_id, folder = _cut_session(site, monkeypatch, tmp_path, [page_cut, page_blank])
    with closing(db.connect(site.cfg)) as conn:
        # 1. Outside junk resolve: flat blank and cut do not touch junk-resolve.last_heartbeat.
        monkeypatch.delenv(resolver_store.RESOLVE_ID_VARIABLE)
        monkeypatch.delenv(resolver_store.RESOLVE_DIR_VARIABLE)
        with db.transaction(conn):
            db.meta_delete(conn, "junk-resolve.last_heartbeat")
        blank_args = blank.parse(f"{pf_id}:1", "20,20,60,60", None, None, blank.BlankOptions(is_file=True))
        cut_args = cut.parse(f"{pf_id}:0", "90:190", is_file=True)
        b_out_act, _ = blank.apply_if_clean(site.cfg, conn, blank_args)
        c_act, _ = cut.apply_if_clean(site.cfg, conn, cut_args)
        assert b_out_act is not None
        assert c_act is not None
        assert db.meta_get(conn, "junk-resolve.last_heartbeat") is None

        # Undo the decisions recorded outside resolve so the same file can be tested inside resolve.
        redecide.undo(site.cfg, conn, b_out_act, db.now(conn))
        redecide.undo(site.cfg, conn, c_act, db.now(conn))

        # 2. Inside junk resolve: cut and flat blank --apply-if-clean both stamp junk-resolve.last_heartbeat.
        monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, "res-cut")
        monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(folder))
        b_act, _ = blank.apply_if_clean(site.cfg, conn, blank_args)
        assert b_act is not None
        assert db.meta_get(conn, "junk-resolve.last_heartbeat") is not None

        with db.transaction(conn):
            db.meta_delete(conn, "junk-resolve.last_heartbeat")
        cut.apply_if_clean(site.cfg, conn, cut_args)
        assert db.meta_get(conn, "junk-resolve.last_heartbeat") is not None
