"""Tests for `scripts.convert_decisions` (Phase 2.3)."""

import json
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import db, images
from manga_pipeline.junk import badges, marks
from scripts import convert_decisions

from tests.builders import WinFileNotFoundError, one, site_cfg
from tests.timing import budget

AT = "2026-12-20T00:00:00+00:00"
SIG_A = images.sig_to_str(((0x0F0F0F0F0F0F0F0F,), 0.7))
SIG_B = images.sig_to_str(((0xF0F0F0F0F0F0F0F0,), 0.5))
SIG_C = images.sig_to_str(((0x3333333333333333,), 0.8))
SIG_D = images.sig_to_str(((0x5555555555555555,), 0.4))
SIG_E = images.sig_to_str(((0x00FF00FF00FF00FF,), 0.9))
SIG_F = images.sig_to_str(((0x1234567890ABCDEF,), 0.6))
SIG_UNSIG = images.sig_to_str(((0x0000000000000000,), 1.0))


def _textured_image(width=200, height=140, seed=1):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def _write_decided(root, folder, im=None, text=""):
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    if im is not None:
        im.save(d / "unit.png", "PNG")
    (d / "info.json").write_text(json.dumps({"text": text}), encoding="utf-8")


def _make_logo_key(seed=1):
    rng = np.random.default_rng(seed)
    rgb = rng.integers(120, 255, size=(12, 16, 3), dtype=np.uint8)
    rgb[..., 0] = 250
    rgb[..., 1] = 20
    mask = np.ones((12, 16), dtype=bool)
    return marks.Template(rgb, mask).key_text()


def _make_badge_key(width=800, fill=None, *, shape=False, seed=1):
    rng = np.random.default_rng(seed)
    luma = rng.integers(0, 255, size=(12, 20), dtype=np.uint8)
    mask = np.ones((12, 20), dtype=bool)
    return badges.Badge(luma, mask, width, fill, shape).key_text()


_LEGACY_DEFAULTS = {
    "series_key": "S",
    "kind": "block",
    "key": SIG_A,
    "verdict": "junk",
    "decider": "claude",
    "decided_at": AT,
    "source": "candidate 1",
    "superseded_by": None,
    "written_by": None,
    "retired_by": None,
    "images_folder": None,
    "tags": (),
    "mixed_note": None,
}


def _insert_legacy(conn, **fields):
    unknown = set(fields) - set(_LEGACY_DEFAULTS)
    assert not unknown, f"unknown legacy fields: {sorted(unknown)}"
    row = {**_LEGACY_DEFAULTS, **fields}
    return one(
        conn,
        """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, source,
            superseded_by, written_by, retired_by, images, tags, mixed_note)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (
            row["series_key"],
            row["kind"],
            row["key"],
            row["verdict"],
            row["decider"],
            row["decided_at"],
            row["source"],
            row["superseded_by"],
            row["written_by"],
            row["retired_by"],
            row["images_folder"],
            list(row["tags"]),
            row["mixed_note"],
        ),
    )


def _seed_full_legacy(conn, logo_key, badge_box, badge_shape):
    with db.transaction(conn):
        a_cut = one(conn, "INSERT INTO junk_act (command, at) VALUES ('junk cut', %s) RETURNING id", (AT,))
        a_keep = one(conn, "INSERT INTO junk_act (command, at) VALUES ('junk redecide', %s) RETURNING id", (AT,))
        a_undo = one(
            conn,
            "INSERT INTO junk_act (command, at, undoes) VALUES ('junk undo', %s, %s) RETURNING id",
            (AT, a_keep),
        )
        _insert_legacy(conn, series_key="", kind="block", key=SIG_A)  # global drop
        _insert_legacy(conn, kind="frame", key="frame-vec")  # frame drop
        _insert_legacy(conn, kind="cut", key=SIG_B, written_by=a_cut)  # legacy_cut drop
        _insert_legacy(conn, kind="probe", key=SIG_C)  # probe drop
        _insert_legacy(conn, kind="band", key=SIG_D, images_folder=None)  # band_no_image
        _insert_legacy(conn, kind="band", key=SIG_E, images_folder="f-missing")  # band_missing_image
        _insert_legacy(conn, kind="band", key=SIG_F, images_folder="f-band-flat")  # band_unsignable
        _insert_legacy(conn, kind="block", key=SIG_UNSIG)  # unsignable

        d_block = _insert_legacy(
            conn,
            kind="block",
            key=SIG_A,
            verdict="junk",
            images_folder="f-block",
            tags=["reviewed"],
            written_by=a_keep,
        )
        d_nul = _insert_legacy(
            conn,
            kind="piece",
            key=SIG_B,
            verdict="keep",
            images_folder="f-nul",
            tags=["blanked"],  # blanked tag dropped
        )
        d_band = _insert_legacy(conn, kind="band", key=SIG_UNSIG, verdict="junk", images_folder="f-band")
        d_mixed = _insert_legacy(
            conn,
            kind="block",
            key=SIG_C,
            verdict="keep",
            decider="human",
            images_folder="f-mixed",
            tags=["no-train"],
            mixed_note="cut bottom strip",
        )
        d_logo = _insert_legacy(conn, kind="logo", key=logo_key, verdict="junk")
        d_box = _insert_legacy(conn, kind="badge", key=badge_box, verdict="junk", decider="human")
        d_shape = _insert_legacy(conn, kind="badge", key=badge_shape, verdict="junk", decider="human")
        conn.execute(
            "INSERT INTO junk_act_row (act, decision, change) VALUES (%s, %s, 'wrote'), (%s, %s, 'restored')",
            (a_keep, d_block, a_undo, d_block),
        )
        conn.execute(
            """INSERT INTO junk_seen (series_key, kind, key, identity, first_seen, origin)
            VALUES ('S', 'block', %s, 'c1', %s, 'pipeline'),
                   ('S', 'page', %s, 'c1', %s, 'pipeline'),
                   ('S', 'frame', 'fv', 'c1', %s, 'pipeline'),
                   ('S', 'band', %s, 'c1', %s, 'pipeline')""",
            (SIG_A, AT, SIG_A, AT, AT, SIG_B, AT),
        )
        conn.execute(
            "INSERT INTO junk_watermark (series_key, key) VALUES ('S', %s), ('S', %s), ('', %s)",
            (SIG_A, SIG_UNSIG, SIG_B),
        )
        conn.execute(
            """INSERT INTO junk_decision_embedding (images, clip_sha256, embedding)
            VALUES ('f-block', 'sha1', %s), ('unused', 'sha1', %s)""",
            (b"\x01" * 16, b"\x02" * 16),
        )
    return {
        "a_keep": a_keep,
        "a_undo": a_undo,
        "d_block": d_block,
        "d_nul": d_nul,
        "d_band": d_band,
        "d_mixed": d_mixed,
        "d_logo": d_logo,
        "d_box": d_box,
        "d_shape": d_shape,
    }


def _assert_templates(conn, d_logo, d_box, badge_box, d_shape):
    logo_row = conn.execute("SELECT found_by, geometry FROM decision WHERE id = %s", (d_logo,)).fetchone()
    assert logo_row is not None
    assert tuple(logo_row) == ("spot", None)
    box_row = conn.execute("SELECT found_by, geometry FROM decision WHERE id = %s", (d_box,)).fetchone()
    assert box_row is not None
    box_fb, box_geom = box_row
    assert box_fb == "search"
    assert json.loads(box_geom) == {"kind": "paint", "fill": [10, 20, 30], "shape": False, "infill": False}
    box_kv = one(conn, "SELECT key_value FROM decision_key WHERE decision_id = %s", (d_box,))
    assert box_kv == f"{badge_box.split('|', 1)[0]}|800"
    shape_geom = json.loads(one(conn, "SELECT geometry FROM decision WHERE id = %s", (d_shape,)))
    assert shape_geom == {"kind": "paint", "fill": None, "shape": True, "infill": False}


def _seed_decided_files(decided, band_img):
    decided.mkdir()
    _write_decided(decided, "f-block", _textured_image(500, 200, seed=2), text="Read at Example Scans Now")
    _write_decided(decided, "f-nul", _textured_image(500, 200, seed=3), text="Bad\x00OCR text long enough")
    _write_decided(decided, "f-band", band_img, text="Band Header Promo Text")
    _write_decided(decided, "f-band-flat", Image.new("RGB", (200, 100), (255, 255, 255)), text="")
    _write_decided(decided, "f-mixed", _textured_image(500, 200, seed=4), text="Mixed card text long enough")


@budget(load="db")
def test_convert_handles_all_kinds_drops_tags_wordings_and_rerun_idempotency(tmp_path):
    cfg = site_cfg(tmp_path)
    decided = tmp_path / "decided"
    band_img = _textured_image(200, 100, seed=7)
    _seed_decided_files(decided, band_img)
    logo_key = _make_logo_key(seed=5)
    badge_box = _make_badge_key(width=800, fill=(10, 20, 30), shape=False, seed=6)
    badge_shape = _make_badge_key(width=720, fill=None, shape=True, seed=7)

    with closing(db.connect(cfg)) as conn:
        ids = _seed_full_legacy(conn, logo_key, badge_box, badge_shape)
        a_keep, a_undo = ids["a_keep"], ids["a_undo"]
        d_block, d_nul, d_band = ids["d_block"], ids["d_nul"], ids["d_band"]
        d_mixed, d_logo, d_box, d_shape = ids["d_mixed"], ids["d_logo"], ids["d_box"], ids["d_shape"]

        r1 = convert_decisions.convert(conn, decided, io_workers=2)
        assert r1.converted_decisions == 7
        assert r1.converted_decisions + sum(r1.dropped.values()) == 15
        assert r1.dropped == {
            "global": 1,
            "frame": 1,
            "legacy_cut": 1,
            "probe": 1,
            "band_no_image": 1,
            "band_missing_image": 1,
            "band_unsignable": 1,
            "unsignable": 1,
        }
        assert r1.band_resigned == 1
        assert r1.wordings_added == 2
        assert r1.wordings_nul_skipped == 1
        assert r1.watermarks_dropped == 2
        assert r1.inserted["sighting"] == 1
        assert r1.inserted["repeating_key"] == 1
        assert r1.inserted["embedding"] == 1
        assert r1.inserted["act"] == 2
        assert one(conn, "SELECT undoes FROM act WHERE id = %s", (a_undo,)) == a_keep
        # Legacy table untouched
        assert one(conn, "SELECT count(*) FROM junk_decision") == 15
        # Blanked tag dropped, mixed -> contains junk with NO wording key
        assert one(conn, "SELECT tags FROM decision WHERE id = %s", (d_nul,)) == []
        mixed_row = conn.execute("SELECT nature, tags FROM decision WHERE id = %s", (d_mixed,)).fetchone()
        assert mixed_row is not None
        assert tuple(mixed_row) == ("contains junk", ["no-train"])
        assert (
            one(conn, "SELECT count(*) FROM decision_key WHERE decision_id = %s AND key_kind = 'wording'", (d_mixed,))
            == 0
        )
        # Wording height normalized to INTEGER at ocr.WIDTH
        wh = one(
            conn, "SELECT unit_height FROM decision_key WHERE decision_id = %s AND key_kind = 'wording'", (d_block,)
        )
        assert wh == convert_decisions.normalize_height(200, 500)
        assert isinstance(wh, int)
        # Re-signed band matches images.signature(band_img)
        assert one(
            conn, "SELECT key_value FROM decision_key WHERE decision_id = %s AND key_kind = 'signature'", (d_band,)
        ) == images.sig_to_str(images.signature(band_img))
        # Logo -> spot, badges -> search with infill=False and stripped key
        _assert_templates(conn, d_logo, d_box, badge_box, d_shape)
        # Sequence advanced past max(id)
        nxt = one(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, decided_at)
            VALUES ('S', 'junk', 'human', %s) RETURNING id""",
            (AT,),
        )
        assert nxt > d_shape
        conn.execute("DELETE FROM decision WHERE id = %s", (nxt,))
        # Full recompute run 2 changes 0 rows across all 7 tables and never moves sequence backwards
        r2 = convert_decisions.convert(conn, decided, io_workers=2)
        assert r2.changed == 0
        assert all(v == 0 for v in r2.inserted.values())
        nxt2 = one(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, decided_at)
            VALUES ('S', 'junk', 'human', %s) RETURNING id""",
            (AT,),
        )
        assert nxt2 > nxt


@budget(load="db")
def test_convert_resolves_final_key_collisions_and_superseded_closure(tmp_path):
    cfg = site_cfg(tmp_path)
    decided = tmp_path / "decided"
    decided.mkdir()
    band_img = _textured_image(200, 140, seed=11)
    band_sig = images.sig_to_str(images.signature(band_img))
    _write_decided(decided, "f-band-col", band_img, text="")
    badge_a = _make_badge_key(width=800, fill=None, shape=False, seed=21)
    badge_b = _make_badge_key(width=800, fill=(255, 255, 255), shape=False, seed=21)

    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            a1 = one(conn, "INSERT INTO junk_act (command, at) VALUES ('redecide', %s) RETURNING id", (AT,))
            # Human junk beats claude keep on SIG_A; loser keeps act_row FK
            d_claude_keep = _insert_legacy(
                conn, kind="block", key=SIG_A, verdict="keep", decider="claude", tags=["reviewed"]
            )
            d_human_junk = _insert_legacy(
                conn, kind="piece", key=SIG_A, verdict="junk", decider="human", tags=["no-train"], written_by=a1
            )
            conn.execute(
                "INSERT INTO junk_act_row (act, decision, change) VALUES (%s, %s, 'retired')", (a1, d_claude_keep)
            )
            # Non-human conflict on SIG_B: content beats junk
            d_c_junk = _insert_legacy(
                conn, kind="block", key=SIG_B, verdict="junk", decider="claude", tags=["no-train"]
            )
            d_c_keep = _insert_legacy(
                conn, kind="piece", key=SIG_B, verdict="keep", decider="claude", tags=["reviewed"]
            )
            # Re-signed band collides with block on band_sig
            d_blk_same = _insert_legacy(conn, kind="block", key=band_sig, verdict="junk", decider="claude")
            d_bnd_same = _insert_legacy(
                conn, kind="band", key=SIG_C, verdict="keep", decider="claude", images_folder="f-band-col"
            )
            # Stripped badge collision (same LA PNG + width, different fill)
            d_bdg1 = _insert_legacy(
                conn, kind="badge", key=badge_a, verdict="junk", decider="human", decided_at="2026-12-01T00:00:00+00:00"
            )
            d_bdg2 = _insert_legacy(
                conn, kind="badge", key=badge_b, verdict="junk", decider="human", decided_at="2026-12-02T00:00:00+00:00"
            )
            # Superseded chain targeting dropped probe -> dropped_superseder
            d_probe = _insert_legacy(conn, kind="probe", key=SIG_D, verdict="junk", decider="claude")
            _insert_legacy(conn, kind="block", key=SIG_D, verdict="junk", decider="claude", superseded_by=d_probe)
            # Superseded chain walking past dropped probe to kept block
            d_mid = _insert_legacy(
                conn, kind="probe", key=SIG_E, verdict="junk", decider="claude", superseded_by=d_c_keep
            )
            d_old = _insert_legacy(conn, kind="block", key=SIG_E, verdict="junk", decider="claude", superseded_by=d_mid)

        rep = convert_decisions.convert(conn, decided, io_workers=1)
        assert rep.collisions == 4
        assert len(rep.conflicts) == 3
        assert rep.dropped["dropped_superseder"] == 1
        # SIG_A: human junk won and inherited no-train (not reviewed, since nature differs)
        row_human = conn.execute(
            "SELECT active, superseded_by, tags FROM decision WHERE id = %s", (d_human_junk,)
        ).fetchone()
        assert row_human is not None
        assert tuple(row_human) == (True, None, ["no-train"])
        row_claude = conn.execute(
            "SELECT active, superseded_by FROM decision WHERE id = %s", (d_claude_keep,)
        ).fetchone()
        assert row_claude is not None
        assert tuple(row_claude) == (False, d_human_junk)
        # SIG_B: content won and inherited no-train + kept reviewed
        row_c_keep = conn.execute("SELECT active, tags FROM decision WHERE id = %s", (d_c_keep,)).fetchone()
        assert row_c_keep is not None
        assert tuple(row_c_keep) == (True, ["no-train", "reviewed"])
        assert one(conn, "SELECT superseded_by FROM decision WHERE id = %s", (d_c_junk,)) == d_c_keep
        # Re-signed band collision resolved cleanly
        assert one(conn, "SELECT active FROM decision WHERE id = %s", (d_bnd_same,)) is True
        assert one(conn, "SELECT superseded_by FROM decision WHERE id = %s", (d_blk_same,)) == d_bnd_same
        # Badge collision resolved cleanly
        assert one(conn, "SELECT active FROM decision WHERE id = %s", (d_bdg2,)) is True
        assert one(conn, "SELECT superseded_by FROM decision WHERE id = %s", (d_bdg1,)) == d_bdg2
        # Walked past dropped probe to kept block
        assert one(conn, "SELECT superseded_by FROM decision WHERE id = %s", (d_old,)) == d_c_keep
        # act_row FK preserved on loser
        assert one(conn, "SELECT count(*) FROM act_row WHERE decision = %s", (d_claude_keep,)) == 1


@budget(load="db")
def test_convert_reraises_share_errors(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    decided = tmp_path / "decided"
    (decided / "f-band").mkdir(parents=True)
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            _insert_legacy(conn, kind="band", key=SIG_A, images_folder="f-band")

        def dropped(_path):
            err = WinFileNotFoundError(2, "network name gone")
            err.winerror = 64
            raise err

        monkeypatch.setattr(convert_decisions.Image, "open", dropped)
        with pytest.raises(FileNotFoundError):
            convert_decisions.convert(conn, decided, io_workers=1)
        assert one(conn, "SELECT count(*) FROM decision") == 0


@budget(load="db")
def test_convert_rejects_bad_or_unmounted_decided_root(tmp_path):
    cfg = site_cfg(tmp_path)
    missing = tmp_path / "missing"
    not_dir = tmp_path / "file.txt"
    not_dir.write_text("x", encoding="utf-8")
    empty_dir = tmp_path / "empty-decided"
    empty_dir.mkdir()
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            _insert_legacy(conn, kind="band", key=SIG_A, images_folder="f-band")
        with pytest.raises(FileNotFoundError):
            convert_decisions.convert(conn, missing, io_workers=1)
        with pytest.raises(NotADirectoryError):
            convert_decisions.convert(conn, not_dir, io_workers=1)
        with pytest.raises(FileNotFoundError, match="none of 1 needed folders"):
            convert_decisions.convert(conn, empty_dir, io_workers=1)
        assert one(conn, "SELECT count(*) FROM decision") == 0


@budget(load="db")
def test_convert_detects_rerun_drift_and_rolls_back(tmp_path):
    cfg = site_cfg(tmp_path)
    decided = tmp_path / "decided"
    _write_decided(decided, "f-blk", _textured_image(500, 200, seed=31), text="First promo text long enough")
    _write_decided(decided, "f-bnd", _textured_image(200, 140, seed=32), text="")
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            d_blk = _insert_legacy(conn, kind="block", key=SIG_A, images_folder="f-blk")
            _insert_legacy(conn, kind="band", key=SIG_B, images_folder="f-bnd")
        r1 = convert_decisions.convert(conn, decided, io_workers=1)
        assert r1.converted_decisions == 2

        # (a) Legacy retire + new act_row between runs fails and rolls back act_row.
        with db.transaction(conn):
            a2 = one(conn, "INSERT INTO junk_act (command, at) VALUES ('retire', %s) RETURNING id", (AT,))
            conn.execute("UPDATE junk_decision SET retired_by = %s WHERE id = %s", (a2, d_blk))
            conn.execute("INSERT INTO junk_act_row (act, decision, change) VALUES (%s, %s, 'retired')", (a2, d_blk))
        with pytest.raises(RuntimeError, match="decision"):
            convert_decisions.convert(conn, decided, io_workers=1)
        assert one(conn, "SELECT count(*) FROM act_row WHERE act = %s", (a2,)) == 0
        with db.transaction(conn):
            conn.execute("DELETE FROM junk_act_row WHERE act = %s", (a2,))
            conn.execute("UPDATE junk_decision SET retired_by = NULL WHERE id = %s", (d_blk,))
            conn.execute("DELETE FROM junk_act WHERE id = %s", (a2,))

        # (b) Changed band unit.png between runs fails and rolls back.
        _textured_image(200, 140, seed=99).save(decided / "f-bnd" / "unit.png", "PNG")
        with pytest.raises(RuntimeError, match="decision_key"):
            convert_decisions.convert(conn, decided, io_workers=1)
        _textured_image(200, 140, seed=32).save(decided / "f-bnd" / "unit.png", "PNG")

        # (c) Changed info.json wording between runs fails and rolls back.
        (decided / "f-blk" / "info.json").write_text(
            json.dumps({"text": "Different promo text here"}), encoding="utf-8"
        )
        with pytest.raises((RuntimeError, db.Error), match="decision_key"):
            convert_decisions.convert(conn, decided, io_workers=1)


@budget(load="db")
def test_convert_fail_fast_and_info_unreadable_and_shared_band_wording(tmp_path):
    cfg = site_cfg(tmp_path)
    decided = tmp_path / "decided"
    _write_decided(decided, "f-bad", _textured_image(500, 200, seed=41), text="")
    (decided / "f-bad" / "info.json").write_text("{broken json", encoding="utf-8")
    _write_decided(
        decided, "f-shared", Image.new("RGB", (200, 100), (255, 255, 255)), text="Shared Folder Wording Text"
    )
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            d_bad = _insert_legacy(conn, kind="block", key=SIG_A, images_folder="f-bad")
            _insert_legacy(conn, kind="band", key=SIG_B, images_folder="f-shared")
            d_shared = _insert_legacy(conn, kind="block", key=SIG_C, images_folder="f-shared")
        rep = convert_decisions.convert(conn, decided, io_workers=1)
        assert rep.info_unreadable == 1
        assert rep.dropped["band_unsignable"] == 1
        assert (
            one(conn, "SELECT count(*) FROM decision_key WHERE decision_id = %s AND key_kind = 'wording'", (d_shared,))
            == 1
        )
        assert (
            one(conn, "SELECT count(*) FROM decision_key WHERE decision_id = %s AND key_kind = 'wording'", (d_bad,))
            == 0
        )

        with db.transaction(conn):
            d_ml = _insert_legacy(conn, kind="block", key=SIG_D, decider="ml", mixed_note="oops")
        with pytest.raises(ValueError, match="ml decisions must be 'junk'"):
            convert_decisions.convert(conn, decided, io_workers=1)
        with db.transaction(conn):
            conn.execute("DELETE FROM junk_decision WHERE id = %s", (d_ml,))
            conn.execute("ALTER TABLE junk_decision DROP CONSTRAINT junk_decision_kind_check")
            _insert_legacy(conn, kind="mystery", key=SIG_E)
        with pytest.raises(ValueError, match="unknown legacy"):
            convert_decisions.convert(conn, decided, io_workers=1)


@budget(load="pure")
def test_normalize_height_scales_and_validates():
    assert convert_decisions.normalize_height(300, 1000) == 300, "1000 px canvas width is identity"
    assert convert_decisions.normalize_height(150, 500) == 300, "500 px canvas scales up 2x to 1000 px width"
    assert convert_decisions.normalize_height(1, 5000) == 1, "positive height clamps at minimum 1 row"
    with pytest.raises(ValueError, match="rows"):
        convert_decisions.normalize_height(0, 1000)
    bool_rows = True
    with pytest.raises(ValueError, match="rows"):
        convert_decisions.normalize_height(bool_rows, 1000)
    with pytest.raises(ValueError, match="canvas_width"):
        convert_decisions.normalize_height(100, 0)


@budget(load="db")
def test_convert_folders_missing_ml_guard_wording_conflict_and_on_commit(tmp_path):
    cfg = site_cfg(tmp_path)
    decided = tmp_path / "decided"
    _write_decided(decided, "f-present", _textured_image(500, 200, seed=51), text="First Valid Wording Text")
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            d_present = _insert_legacy(conn, kind="block", key=SIG_A, images_folder="f-present")
            _insert_legacy(conn, kind="block", key=SIG_B, images_folder="f-missing")

        # on_commit exception rolls back the entire conversion transaction atomically.
        def _boom(_c):
            msg = "simulated on_commit crash"
            raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match="simulated on_commit crash"):
            convert_decisions.convert(conn, decided, io_workers=1, on_commit=_boom)
        assert one(conn, "SELECT count(*) FROM decision") == 0

        # Clean rerun commits and invokes on_commit inside the tx; tracks missing folder count.
        seen = []
        rep = convert_decisions.convert(
            conn, decided, io_workers=1, on_commit=lambda c: seen.append(one(c, "SELECT count(*) FROM decision"))
        )
        assert rep.folders_missing == 1
        assert seen == [2]

        # Pre-insert wording conflict raises RuntimeError instead of UniqueViolation.
        with db.transaction(conn):
            conn.execute(
                "UPDATE decision_key SET key_value = 'completely different wording text' "
                "WHERE decision_id = %s AND key_kind = 'wording'",
                (d_present,),
            )
        with pytest.raises(RuntimeError, match="wording key conflict"):
            convert_decisions.convert(conn, decided, io_workers=1)

        # ML content decision guard refuses non-junk ML rows.
        with db.transaction(conn):
            conn.execute("DELETE FROM junk_decision")
            conn.execute("DELETE FROM decision_key")
            conn.execute("DELETE FROM decision")
            _insert_legacy(conn, kind="block", key=SIG_C, decider="ml", verdict="keep")
        with pytest.raises(ValueError, match="ml decisions must be 'junk'"):
            convert_decisions.convert(conn, decided, io_workers=1)
