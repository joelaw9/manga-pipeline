"""Tests for `manga_pipeline/junk/reach.py`, `review`/`redecide` wiring, `answer_infill_audit`, and CLI."""

import io
import json
import uuid
import zipfile
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import archive, cli, config, conversions, db, edit, export, images, names, workflow
from manga_pipeline.junk import (
    badges,
    decision_store,
    dossier_store,
    keys,
    marks,
    question_store,
    reach,
    redecide,
    review,
)

from tests.builders import add_chapter, add_series, adopted, config_file
from tests.test_junk_stage import Site
from tests.timing import budget


def _sig(bits: int, *, aspect: float = 0.7) -> str:
    return images.sig_to_str(((bits,), aspect))


def _flip_bits(bits: int, count: int) -> int:
    return bits ^ ((1 << count) - 1)


def _spot_key(seed: int) -> str:
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[2:8, 2:8, 0] = (seed * 30) % 255
    rgb[2:8, 2:8, 2] = 200
    mask = np.zeros((10, 10), dtype=bool)
    mask[1:9, 2:8] = True
    return marks.Template(rgb, mask).key_text()


def _series(conn: db.Connection, name: str) -> int:
    sid = add_series(conn, name)
    with db.transaction(conn):
        conn.execute("UPDATE series SET rules_key = %s WHERE id = %s", (name, sid))
    return sid


def _badge_key(seed: int) -> str:
    arr = np.full((60, 60, 3), 255, dtype=np.uint8)
    arr[10:50, 10:50] = (seed * 17) % 120
    return badges.search_key(badges.make(arr, (0, 0, 60, 60), 800, None))


def _ident(num: str, *, season: str | None = None, side: str = "") -> str:
    return json.dumps(["grp", season, side, num, "title"])


def _pub_file(conn: db.Connection, cfg: config.Config, sid: int, ident: str, **opts: object) -> int:
    original = opts.get("original")
    joined_parts = opts.get("joined_parts")
    state = opts.get("state", "confirmed")
    lib = config.abs_path(cfg["paths"]["library"]) / f"s{sid}"
    lib.mkdir(parents=True, exist_ok=True)
    num = names.read_identity(ident)[3]
    lib_path = lib / f"ch{num}-{uuid.uuid4().hex[:8]}.cbz"
    lib_path.write_bytes(b"cbz")
    orig_stored = None
    if isinstance(original, str):
        orig_path = config.abs_path(cfg["paths"]["retention"]) / original
        orig_path.parent.mkdir(parents=True, exist_ok=True)
        orig_path.write_bytes(b"orig")
        orig_stored = config.to_stored(cfg, orig_path)
    return int(
        db.one_row(
            conn,
            """INSERT INTO published_file
                (series_id, library_path, identity, state, origin, original, joined_parts)
            VALUES (%s, %s, %s, %s, 'pipeline', %s, %s) RETURNING id""",
            (sid, config.to_stored(cfg, lib_path), ident, state, orig_stored, joined_parts),
        )[0]
    )


def _sighting(conn: db.Connection, series_key: str, ident: str, key_kind: str, key_value: str) -> None:
    conn.execute(
        """INSERT INTO sighting (series_key, identity, key_kind, key_value)
        VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
        (series_key, ident, key_kind, key_value),
    )


def _question(conn: db.Connection, series_key: str, key_kind: str, key_value: str) -> int:
    return int(
        db.one_row(
            conn,
            """INSERT INTO question (series_key, key_kind, key_value, reasons, folder, created_at, meta)
            VALUES (%s, %s, %s, '["keyword"]', 'q-test', %s, '{"unit_kind":"block"}') RETURNING id""",
            (series_key, key_kind, key_value, db.now(conn)),
        )[0]
    )


def _link_scan_question(conn: db.Connection, ch_id: int, sid: int, series_key: str, qid: int) -> None:
    conn.execute(
        """INSERT INTO scan
            (chapter_id, series_id, series_key, layout, content_digest, segment_version, scanned_at,
             questions, document)
        VALUES (%s, %s, %s, 'pages', %s, 1, %s, %s, '{}')""",
        (ch_id, sid, series_key, f"d-{qid}", db.now(conn), json.dumps([qid])),
    )


def _seed_infill_dossier(
    conn: db.Connection,
    cand_root,
    dec_id: int,
    search_md5: str,
    idx: int,
) -> int:
    rel = f"infill-audit/d-{idx}-0"
    folder = cand_root / rel
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "before.png").write_bytes(b"b")
    (folder / "after.png").write_bytes(b"a")
    return dossier_store.save_dossier(
        conn,
        dossier_store.DossierDraft(
            series_key="Alpha",
            chapter_id=None,
            content_digest=f"dig-{idx}",
            decided_at=db.now(conn),
            rounds=1,
            units=1,
            proposals=1,
            natures={"junk": 1},
            resolutions={"infilled": 1},
            segment_version=1,
            ocr_version=None,
            document={"edit": {"version": edit.EDIT_VERSION, "ops": []}},
            judged_units=(
                dossier_store.JudgedUnitDraft(
                    0, "template", search_md5, "junk", "human", dec_id, resolution="infilled"
                ),
            ),
            infill_audits=(dossier_store.InfillAuditDraft(0, dec_id, rel),),
        ),
    )


@budget(load="db")
def test_record_for_decision_all_key_kinds_joined_files_inactive_and_idempotent(tmp_path):
    cfg = adopted(tmp_path)
    base = 0x1234_5678_9ABC_DEF0
    sig_d = _sig(base)
    sig_near = _sig(_flip_bits(base, 4))
    word = keys.normalize_wording("follow our scanlation discord server today")
    spot = _spot_key(2)
    search_kv = _badge_key(3)
    search_md5 = decision_store.search_template_id(search_kv)

    with closing(db.connect(cfg)) as conn:
        sid = _series(conn, "Alpha")
        with db.transaction(conn):
            pf_sig = _pub_file(conn, cfg, sid, _ident("1"))
            pf_word = _pub_file(conn, cfg, sid, _ident("2"))
            pf_spot = _pub_file(conn, cfg, sid, _ident("3"))
            pf_search = _pub_file(conn, cfg, sid, _ident("4"))
            pf_joined = _pub_file(conn, cfg, sid, _ident("12"), joined_parts=2)
            _pub_file(conn, cfg, sid, _ident("13"), state="unconfirmed")
            pf_other_season = _pub_file(conn, cfg, sid, _ident("12", season="2"), joined_parts=2)
            pf_other_side = _pub_file(conn, cfg, sid, _ident("12", side="extra"), joined_parts=2)

            _sighting(conn, "Alpha", _ident("1"), "signature", sig_near)
            _sighting(conn, "Alpha", _ident("2"), "wording", word)
            _sighting(conn, "Alpha", _ident("3"), "template", spot)
            _sighting(conn, "Alpha", _ident("4"), "template", search_md5)
            _sighting(conn, "Alpha", _ident("12.2"), "signature", sig_d)
            _sighting(conn, "Alpha", _ident("12.3"), "signature", sig_d)
            _sighting(conn, "Alpha", _ident("13"), "signature", sig_d)

            at = db.now(conn)
            act = decision_store.new_act(conn, "seed", at)
            d_sig = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    "Alpha", "junk", "human", at, (decision_store.KeySpec("signature", sig_d),)
                ),
                act_id=act,
            ).decision_id
            d_word = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    "Alpha",
                    "junk",
                    "human",
                    at,
                    (
                        decision_store.KeySpec("signature", _sig(0xF0A5_3C69_55AA_1234)),
                        decision_store.KeySpec("wording", word, 300),
                    ),
                ),
                act_id=act,
            ).decision_id
            d_spot = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    "Alpha", "junk", "human", at, (decision_store.KeySpec("template", spot),), found_by="spot"
                ),
                act_id=act,
            ).decision_id
            d_search = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    "Alpha",
                    "junk",
                    "human",
                    at,
                    (decision_store.KeySpec("template", search_kv),),
                    found_by="search",
                    geometry='{"kind":"paint","fill":null,"shape":false,"infill":false}',
                ),
                act_id=act,
            ).decision_id
            assert d_sig is not None
            assert d_word is not None
            assert d_spot is not None
            assert d_search is not None

            # Retire d_sig so decision_key.active is FALSE; reach must still read its keys.
            decision_store.retire(conn, [d_sig], act)
            assert reach.record_for_decision(conn, [d_sig, d_word, d_spot, d_search]) == 5
            assert reach.record_for_decision(conn, [d_sig, d_word, d_spot, d_search]) == 0
            pairs = {(int(r[0]), int(r[1])) for r in conn.execute("SELECT published_file_id, decision_id FROM reach")}
            assert pairs == {
                (pf_sig, d_sig),
                (pf_joined, d_sig),
                (pf_word, d_word),
                (pf_spot, d_spot),
                (pf_search, d_search),
            }
            assert all(pf not in {p for p, _ in pairs} for pf in (pf_other_season, pf_other_side))
            assert db.one_row(conn, "SELECT count(*) FROM reach")[0] == 5

        entries = reach.list_open(conn, series_id=sid)
        assert [e.published_file_id for e in entries] == sorted([pf_sig, pf_word, pf_spot, pf_search, pf_joined])


@budget(load="db")
def test_review_decide_triggers_reach_rules(tmp_path, monkeypatch):
    cfg = adopted(tmp_path)
    sig_junk = _sig(0x1234_5678_9ABC_DEF0)
    sig_content = _sig(0xFEDC_BA98_7654_3210)
    sig_ml = _sig(0x0F0F_3333_5555_AAAA)
    sig_agree = _sig(0xA55A_C33C_9669_6996)

    with closing(db.connect(cfg)) as conn:
        sid = _series(conn, "Alpha")
        _series(conn, "Beta")
        _series(conn, "Gamma")
        with db.transaction(conn):
            pf_j = _pub_file(conn, cfg, sid, _ident("1"))
            pf_c = _pub_file(conn, cfg, sid, _ident("2"))
            pf_m = _pub_file(conn, cfg, sid, _ident("3"))
            pf_a = _pub_file(conn, cfg, sid, _ident("4"))
            _sighting(conn, "Alpha", _ident("1"), "signature", sig_junk)
            _sighting(conn, "Alpha", _ident("2"), "signature", sig_content)
            _sighting(conn, "Alpha", _ident("3"), "signature", sig_ml)
            _sighting(conn, "Alpha", _ident("4"), "signature", sig_agree)
            at = db.now(conn)
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite("Alpha", "junk", "ml", at, (decision_store.KeySpec("signature", sig_ml),)),
            )
            for other in ("Beta", "Gamma"):
                decision_store.upsert(
                    conn,
                    decision_store.DecisionWrite(
                        other, "junk", "human", at, (decision_store.KeySpec("signature", sig_agree),)
                    ),
                )
            qj = _question(conn, "Alpha", "signature", sig_junk)
            qc = _question(conn, "Alpha", "signature", sig_content)
            qm = _question(conn, "Alpha", "signature", sig_ml)
            qa = _question(conn, "Alpha", "signature", sig_agree)
        for q in (qj, qc, qm, qa):
            ch = add_chapter(
                conn,
                sid,
                _ident(str(100 + q)),
                stage="junk",
                status="waiting",
                waiting_on="junk_decision",
                wait_data=str(q),
                content_digest=f"d-{q}",
            )
            with db.transaction(conn):
                _link_scan_question(conn, ch, sid, "Alpha", q)

        review.decide(conn, [qj], "junk", None, db.now(conn))
        review.decide(conn, [qc], "content", None, db.now(conn))
        # Simulate questions that opened before an ML decision / cross-series agreement existed.
        monkeypatch.setattr(question_store, "is_open", lambda *_a, **_kw: True)
        review.decide(conn, [qm], "content", None, db.now(conn))
        review.decide(conn, [qa], "content", None, db.now(conn))

        reached = {int(r[0]) for r in conn.execute("SELECT published_file_id FROM reach")}
        assert reached == {pf_j, pf_m, pf_a}
        assert pf_c not in reached, "brand-new content superseding nothing must not enter reach"


@budget(load="db")
def test_redecide_wording_strip_retire_no_train_and_undo(tmp_path):
    cfg = adopted(tmp_path)
    sig = _sig(0x5555_0000_0000_0001)
    word = keys.normalize_wording("scanlator credits join our discord server")

    with closing(db.connect(cfg)) as conn:
        sid = _series(conn, "Alpha")
        with db.transaction(conn):
            pf_sig = _pub_file(conn, cfg, sid, _ident("1"))
            pf_word = _pub_file(conn, cfg, sid, _ident("2"))
            _sighting(conn, "Alpha", _ident("1"), "signature", sig)
            _sighting(conn, "Alpha", _ident("2"), "wording", word)
            at = db.now(conn)
            act0 = decision_store.new_act(conn, "seed", at)
            d_id = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    "Alpha",
                    "junk",
                    "human",
                    at,
                    (decision_store.KeySpec("signature", sig), decision_store.KeySpec("wording", word, 300)),
                ),
                act_id=act0,
            ).decision_id
            assert d_id is not None

        # no-train and undo of no-train must not touch reach.
        nt_act = redecide.no_train(conn, [d_id], db.now(conn))
        assert db.one_row(conn, "SELECT count(*) FROM reach")[0] == 0
        redecide.undo(cfg, conn, nt_act, db.now(conn))
        assert db.one_row(conn, "SELECT count(*) FROM reach")[0] == 0

        # Redecide to contains junk strips wording key, but extra_keys must still reach pf_word.
        rd_act = redecide.redecide(conn, [d_id], "contains junk", db.now(conn))
        assert {int(r[0]) for r in conn.execute("SELECT published_file_id FROM reach")} == {pf_sig, pf_word}

        # Undo while undrained clears stale reach rows (0 left).
        redecide.undo(cfg, conn, rd_act, db.now(conn))
        assert db.one_row(conn, "SELECT count(*) FROM reach")[0] == 0

        # Redecide again, simulate export draining reach, then undo -> reverted reach rows inserted.
        rd_act2 = redecide.redecide(conn, [d_id], "content", db.now(conn))
        assert db.one_row(conn, "SELECT count(*) FROM reach")[0] == 2
        conn.execute("DELETE FROM reach")
        redecide.undo(cfg, conn, rd_act2, db.now(conn))
        assert {int(r[0]) for r in conn.execute("SELECT published_file_id FROM reach")} == {pf_sig, pf_word}

        # Retire also populates reach.
        conn.execute("DELETE FROM reach")
        redecide.retire(conn, [d_id], db.now(conn))
        assert {int(r[0]) for r in conn.execute("SELECT published_file_id FROM reach")} == {pf_sig, pf_word}


@budget(load="db")
def test_answer_infill_audit_ok_bad_purged_and_second_bad_plus_cli(tmp_path, capsys):
    cfg = adopted(tmp_path)
    search_kv = _badge_key(9)
    search_md5 = decision_store.search_template_id(search_kv)
    cand_root = config.abs_path(cfg["paths"]["candidates"])

    with closing(db.connect(cfg)) as conn:
        sid = _series(conn, "Alpha")
        with db.transaction(conn):
            at = db.now(conn)
            act0 = decision_store.new_act(conn, "seed", at)
            dec_id = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    "Alpha",
                    "junk",
                    "human",
                    at,
                    (decision_store.KeySpec("template", search_kv),),
                    found_by="search",
                    geometry='{"kind":"paint","fill":null,"shape":false,"infill":true}',
                ),
                act_id=act0,
            ).decision_id
            assert dec_id is not None

            pf_kept = _pub_file(conn, cfg, sid, _ident("1"), original="Alpha/ch1.cbz")
            pf_purged = _pub_file(conn, cfg, sid, _ident("2"), original="Alpha/ch2.cbz")
            pf_no_orig = _pub_file(conn, cfg, sid, _ident("3"))
            (config.abs_path(cfg["paths"]["retention"]) / "Alpha/ch2.cbz").unlink()
            d_ids = []
            for idx, (num, pf_id) in enumerate((("1", pf_kept), ("2", pf_purged), ("3", pf_no_orig))):
                _sighting(conn, "Alpha", _ident(num), "template", search_md5)
                did = _seed_infill_dossier(conn, cand_root, dec_id, search_md5, idx)
                conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (did, pf_id))
                d_ids.append(did)

        cfg_path = str(config_file(tmp_path, cfg))
        assert cli.main(["--config", cfg_path, "junk", "audit"]) == 0
        out_list = capsys.readouterr().out
        assert all(str(d) in out_list for d in d_ids)

        assert cli.main(["--config", cfg_path, "junk", "audit", "--answer", str(d_ids[2]), "0", "ok"]) == 0
        capsys.readouterr()
        assert not (cand_root / "infill-audit/d-2-0").exists()
        dec_row = decision_store.get(conn, dec_id)
        assert dec_row is not None
        assert decision_store.infill_enabled(dec_row)
        assert db.one_row(conn, "SELECT count(*) FROM reach")[0] == 0

        out1 = reach.answer_infill_audit(cfg, conn, d_ids[0], 0, "bad")
        assert out1.act_id is not None
        assert out1.new_decision_id is not None
        assert out1.reached_files == 1
        assert not (cand_root / "infill-audit/d-0-0").exists()
        new_dec = decision_store.get(conn, out1.new_decision_id)
        assert new_dec is not None
        assert not decision_store.infill_enabled(new_dec)
        assert [int(r[0]) for r in conn.execute("SELECT published_file_id FROM reach")] == [pf_kept]

        out2 = reach.answer_infill_audit(cfg, conn, d_ids[1], 0, "bad")
        assert out2.act_id is None
        assert out2.new_decision_id is None
        assert out2.reached_files == 0
        assert out2.audit.answer == "bad"
        assert not (cand_root / "infill-audit/d-1-0").exists()

        assert cli.main(["--config", cfg_path, "junk", "reach", "--series", str(sid)]) == 0
        assert f"{pf_kept}\t{sid}\tAlpha\toriginal" in capsys.readouterr().out


@budget(load="db")
def test_undo_mixed_batch_and_agreement_override(tmp_path, monkeypatch):
    cfg = adopted(tmp_path)
    sig_new_junk = _sig(0x1357_2468_ACE0_BDF1)
    sig_ml = _sig(0xFDB9_7531_ECA8_6420)
    sig_agree = _sig(0x6996_9669_3CC3_C33C)

    with closing(db.connect(cfg)) as conn:
        sid = _series(conn, "Alpha")
        _series(conn, "Beta")
        _series(conn, "Gamma")
        with db.transaction(conn):
            pf_j = _pub_file(conn, cfg, sid, _ident("1"))
            pf_m = _pub_file(conn, cfg, sid, _ident("2"))
            pf_a = _pub_file(conn, cfg, sid, _ident("3"))
            _sighting(conn, "Alpha", _ident("1"), "signature", sig_new_junk)
            _sighting(conn, "Alpha", _ident("2"), "signature", sig_ml)
            _sighting(conn, "Alpha", _ident("3"), "signature", sig_agree)
            at = db.now(conn)
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite("Alpha", "junk", "ml", at, (decision_store.KeySpec("signature", sig_ml),)),
            )
            for other in ("Beta", "Gamma"):
                decision_store.upsert(
                    conn,
                    decision_store.DecisionWrite(
                        other, "junk", "human", at, (decision_store.KeySpec("signature", sig_agree),)
                    ),
                )
            qj = _question(conn, "Alpha", "signature", sig_new_junk)
            qm = _question(conn, "Alpha", "signature", sig_ml)
            qa = _question(conn, "Alpha", "signature", sig_agree)
        for q in (qj, qm, qa):
            ch = add_chapter(
                conn,
                sid,
                _ident(str(200 + q)),
                stage="junk",
                status="waiting",
                waiting_on="junk_decision",
                wait_data=str(q),
                content_digest=f"d-{q}",
            )
            with db.transaction(conn):
                _link_scan_question(conn, ch, sid, "Alpha", q)

        monkeypatch.setattr(question_store, "is_open", lambda *_a, **_kw: True)
        # Mixed batch: qj is brand-new junk, qm is content superseding ML (1 act).
        review.decide_batch(
            conn,
            [review.BatchItem(qj, "junk"), review.BatchItem(qm, "content")],
            None,
            db.now(conn),
        )
        batch_act = int(db.one_row(conn, "SELECT max(id) FROM act")[0])
        assert {int(r[0]) for r in conn.execute("SELECT published_file_id FROM reach")} == {pf_j, pf_m}
        # Simulate export draining reach, then undo -> BOTH pf_j (unreplaced junk) and pf_m (restored ML) re-enter!
        conn.execute("DELETE FROM reach")
        redecide.undo(cfg, conn, batch_act, db.now(conn))
        assert {int(r[0]) for r in conn.execute("SELECT published_file_id FROM reach")} == {pf_j, pf_m}

        # Agreement override: content decision overriding Beta+Gamma junk agreement, drained, then undone -> pf_a!
        conn.execute("DELETE FROM reach")
        review.decide(conn, [qa], "content", None, db.now(conn))
        agree_act = int(db.one_row(conn, "SELECT max(id) FROM act")[0])
        assert {int(r[0]) for r in conn.execute("SELECT published_file_id FROM reach")} == {pf_a}
        conn.execute("DELETE FROM reach")
        redecide.undo(cfg, conn, agree_act, db.now(conn))
        assert {int(r[0]) for r in conn.execute("SELECT published_file_id FROM reach")} == {pf_a}


def _valid_cbz(path, number: str = "1") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img_buf = io.BytesIO()
    Image.new("RGB", (60, 80), (120, 130, 140)).save(img_buf, "JPEG")
    ci = (
        f'<ComicInfo xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f"<Series>Alpha</Series><Number>{number}</Number></ComicInfo>"
    ).encode()
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("001.jpg", img_buf.getvalue())
        z.writestr(archive.COMICINFO, ci)
    return archive.pages_digest(path) or ""


def _seed_drain_reach_files(conn: db.Connection, cfg: config.Config, sid: int) -> tuple[int, int, int, int, int]:
    lib_dir = config.abs_path(cfg["paths"]["library"]) / "Alpha"
    ret_dir = config.abs_path(cfg["paths"]["retention"]) / "src" / "Alpha"

    def add_pf(num: str, origin: str, orig_name: str | None, source_name: str | None, *, exists: bool = True) -> int:
        lp = lib_dir / f"Ch.{num}.cbz"
        _valid_cbz(lp, num)
        orig_stored = None
        if orig_name is not None:
            op = ret_dir / orig_name
            if exists:
                _valid_cbz(op, num)
            orig_stored = config.to_stored(cfg, op)
        ident = names.identity(names.parse(f"Ch.{num}", num))
        return int(
            db.one_row(
                conn,
                """INSERT INTO published_file (
                    series_id, library_path, identity, state, origin, original, source_name,
                    comicinfo_series, comicinfo_number, source
                ) VALUES (%s, %s, %s, 'confirmed', %s, %s, %s, 'Alpha', %s, 'src') RETURNING id""",
                (sid, config.to_stored(cfg, lp), ident, origin, orig_stored, source_name, num),
            )[0]
        )

    pfs = (
        add_pf("1", "pipeline", "Ch.1.cbz", "Ch.1", exists=True),
        add_pf("2", "pipeline", "Ch.2.cbz", "Ch.2", exists=False),
        add_pf("3", "pipeline", "Ch.3.cbz", "WrongName", exists=True),
        add_pf("4", "library", None, None),
        add_pf("5", "pipeline", None, None),
    )
    for idx, pf in enumerate(pfs, start=1):
        conn.execute(
            "INSERT INTO reach (published_file_id, decision_id, listed_at) VALUES (%s, %s, %s)",
            (pf, idx, f"2026-01-0{idx}T00:00:00"),
        )
    return pfs


@budget(load="db", seconds=10)
def test_a_bulk_file_with_an_original_on_disk_is_reworked_never_rebuilt_by_export(tmp_path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    with closing(db.connect(site.cfg)) as conn:
        sid = _series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET comicinfo_series = 'Alpha' WHERE id = %s", (sid,))
            bulk, *others = _seed_drain_reach_files(conn, site.cfg, sid)
            conn.execute("UPDATE published_file SET origin = 'bulk' WHERE id = %s", (bulk,))
            conn.execute("DELETE FROM reach WHERE published_file_id = ANY(%s)", (others,))
        export.drain_reach(workflow.context(site.cfg, conn, "export"))
        rows = conn.execute("SELECT kind, stage FROM chapter WHERE published_file_id = %s", (bulk,)).fetchall()
        assert [tuple(r) for r in rows] == [("rewrite", "junk")], "a rebuild of a bulk file is a person's choice"


@budget(load="db", seconds=10)
def test_drain_reach_dual_caps_fallbacks_library_skip_and_atomicity(tmp_path, monkeypatch, caplog):
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    cfg["export"]["rewrites_open"] = 2
    with closing(db.connect(cfg)) as conn:
        sid = _series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET comicinfo_series = 'Alpha' WHERE id = %s", (sid,))
            pf_rebuild, pf_purged, pf_unrebuild, pf_lib, pf_cap = _seed_drain_reach_files(conn, cfg, sid)
            assert reach.clear_files(conn, []) == 0

        def boom(_c, _fid):
            msg = "abort tx"
            raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match="abort tx"):
            conversions.rebuild_for_reach(cfg, conn, pf_rebuild, conversions.ReachRebuildOpts(2, boom))
        ch_count = conn.execute("SELECT count(*) FROM chapter WHERE published_file_id = %s", (pf_rebuild,)).fetchone()
        assert ch_count is not None
        assert ch_count[0] == 0
        assert pf_rebuild in {e.published_file_id for e in reach.list_open(conn)}

        caplog.clear()
        ctx = workflow.context(cfg, conn, "export")
        with caplog.at_level("INFO"):
            export.drain_reach(ctx)
        assert not [r for r in caplog.records if "rework:" in r.getMessage() and "chapter(s) queued" in r.getMessage()]
        assert [r for r in caplog.records if "drained reach:" in r.getMessage()]
        ch_r = conn.execute("SELECT kind, stage FROM chapter WHERE published_file_id = %s", (pf_rebuild,)).fetchone()
        assert ch_r is not None
        assert tuple(ch_r) == ("download", "discover")
        for fid in (pf_purged, pf_unrebuild):
            row = conn.execute(
                "SELECT kind, stage, content_digest FROM chapter WHERE published_file_id = %s", (fid,)
            ).fetchone()
            assert row is not None
            assert row[0] == "rewrite"
            assert row[1] == "junk"
            assert row[2] is not None
        remaining = {e.published_file_id for e in reach.list_open(conn)}
        assert remaining == {pf_lib, pf_cap}

        # Once both caps are full, drain_reach stops before touching originals or querying reach
        cfg["export"]["rewrites_open"] = 1
        called: list[int] = []
        orig_exists = export.rework.has_on_disk_original
        monkeypatch.setattr(
            export.rework, "has_on_disk_original", lambda c, r: (called.append(r["id"]), orig_exists(c, r))[1]
        )
        queries: list[str] = []
        real_execute = conn.execute

        def spy_execute(query, *args, **kwargs):
            queries.append(str(query))
            return real_execute(query, *args, **kwargs)

        monkeypatch.setattr(conn, "execute", spy_execute)
        export.drain_reach(ctx)
        assert called == []
        assert not [q for q in queries if "FROM reach" in q]


@budget(load="db", seconds=10)
def test_drain_reach_batch_skips_scope_needs_human_and_busy(tmp_path, monkeypatch):
    """drain_reach's batch query skips out-of-scope, needs_human-series, and busy files."""
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    cfg["export"]["rewrites_open"] = 10
    with closing(db.connect(cfg)) as conn:
        sid = _series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET comicinfo_series = 'Alpha' WHERE id = %s", (sid,))
            _, _, _, _, pf_cap = _seed_drain_reach_files(conn, cfg, sid)
            conn.execute("DELETE FROM reach WHERE published_file_id <> %s", (pf_cap,))
        ctx = workflow.context(cfg, conn, "export")
        cfg["series"]["only"] = ["Other Series"]
        export.drain_reach(ctx)
        assert {e.published_file_id for e in reach.list_open(conn)} == {pf_cap}

        cfg["series"]["only"] = []
        with db.transaction(conn):
            conn.execute("UPDATE series SET status = 'needs_human' WHERE id = %s", (sid,))
        export.drain_reach(ctx)
        assert {e.published_file_id for e in reach.list_open(conn)} == {pf_cap}

        with db.transaction(conn):
            conn.execute("UPDATE series SET status = 'ok' WHERE id = %s", (sid,))
            conn.execute("UPDATE published_file SET pending_error = 'stuck' WHERE id = %s", (pf_cap,))
        export.drain_reach(ctx)
        assert {e.published_file_id for e in reach.list_open(conn)} == {pf_cap}


@budget(load="db")
@pytest.mark.parametrize("answer", ["ok", "bad"])
def test_answer_infill_audit_rule_infill_records_and_removes_pngs(tmp_path, capsys, answer):
    """Answering ok or bad on a rule infill (decision_id=None) records the answer, removes PNGs, and reaches 0 files."""
    cfg = adopted(tmp_path)
    cand_root = config.abs_path(cfg["paths"]["candidates"])
    with closing(db.connect(cfg)) as conn:
        sid = _series(conn, "Alpha")
        with db.transaction(conn):
            pf_id = _pub_file(conn, cfg, sid, _ident("1"), original="Alpha/ch1.cbz")
            rel = "infill-audit/rule-0"
            folder = cand_root / rel
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "before.png").write_bytes(b"b")
            (folder / "after.png").write_bytes(b"a")
            did = dossier_store.save_dossier(
                conn,
                dossier_store.DossierDraft(
                    series_key="Alpha",
                    chapter_id=None,
                    content_digest="d",
                    decided_at=db.now(conn),
                    rounds=1,
                    units=1,
                    proposals=0,
                    natures={"junk": 1},
                    resolutions={"infilled": 1},
                    segment_version=1,
                    ocr_version="v1",
                    document={"edit": {"version": 1, "ops": []}},
                    judged_units=(
                        dossier_store.JudgedUnitDraft(
                            0,
                            "signature",
                            "k",
                            "junk",
                            "rule",
                            decision_id=None,
                            rule="ocr_stamp:asura",
                            resolution="infilled",
                        ),
                    ),
                    infill_audits=(dossier_store.InfillAuditDraft(0, None, rel),),
                ),
            )
            conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (did, pf_id))

        cfg_path = str(config_file(tmp_path, cfg))
        assert cli.main(["--config", cfg_path, "junk", "audit"]) == 0
        out_list = capsys.readouterr().out
        assert f"file {pf_id}\trule\t" in out_list

        res = reach.answer_infill_audit(cfg, conn, did, 0, answer)
        assert (res.audit.decision_id, res.audit.answer, res.act_id, res.new_decision_id, res.reached_files) == (
            None,
            answer,
            None,
            None,
            0,
        )
        assert not folder.exists()
        assert db.one_row(conn, "SELECT count(*) FROM reach")[0] == 0


# ---------------------------------------------------------------- the look back at confirm


BEFORE, RUN, AFTER = "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00", "2026-01-03T00:00:00+00:00"
SEEN = _sig(0x1234_5678_9ABC_DEF0)


def _decide(conn: db.Connection, nature: str, determiner: str, at: str, *, supersede: bool = False) -> int:
    """Store a decision on `SEEN`; no act unless it may supersede, as a review's plain answer has none."""
    write = decision_store.DecisionWrite("Alpha", nature, determiner, at, (decision_store.KeySpec("signature", SEEN),))
    with db.transaction(conn):
        act = decision_store.new_act(conn, "junk decide", at) if supersede else None
        did = decision_store.upsert(conn, write, act_id=act, supersede=supersede).decision_id
    assert did is not None
    return did


def _dossier(conn: db.Connection, unit: dossier_store.JudgedUnitDraft | None = None) -> int:
    draft = dossier_store.DossierDraft(
        series_key="Alpha",
        chapter_id=None,
        content_digest="dig",
        decided_at=RUN,
        rounds=1,
        units=1,
        proposals=0,
        natures={},
        resolutions={},
        segment_version=1,
        ocr_version=None,
        document={"edit": {"version": edit.EDIT_VERSION, "ops": []}},
        judged_units=() if unit is None else (unit,),
        infill_audits=(),
    )
    return dossier_store.save_dossier(conn, draft)


AGREED = dossier_store.JudgedUnitDraft(0, "signature", SEEN, "junk", "agreement", None, resolution="removed")


def _claude_junk(conn):
    _decide(conn, "junk", "claude", AFTER)


def _junk_at_the_runs_start(conn):
    _decide(conn, "junk", "human", RUN)


def _ml_redecided(conn):
    redecide.redecide(conn, [_decide(conn, "junk", "ml", BEFORE)], "content", AFTER)


def _ml_retired(conn):
    redecide.retire(conn, [_decide(conn, "junk", "ml", BEFORE)], AFTER)


def _undo_restores(cfg, conn):
    did = _decide(conn, "junk", "human", BEFORE)
    redecide.undo(cfg, conn, redecide.retire(conn, [did], BEFORE), AFTER)


def _review_superseded(conn):
    _decide(conn, "junk", "ml", BEFORE)
    _decide(conn, "content", "human", AFTER, supersede=True)


def _content_over_nothing(conn):
    _decide(conn, "content", "claude", AFTER)


def _new_ml(conn):
    _decide(conn, "junk", "ml", AFTER)


def _junk_before_the_run(conn):
    _decide(conn, "junk", "human", BEFORE)


@budget(load="db")
@pytest.mark.parametrize(
    ("change", "unit", "listed"),
    [
        (_claude_junk, None, True),
        (_junk_at_the_runs_start, None, True),
        (_ml_redecided, None, True),
        (_ml_retired, None, True),
        (_undo_restores, None, True),
        (_review_superseded, None, True),
        (_content_over_nothing, AGREED, True),
        (_content_over_nothing, None, False),
        (_content_over_nothing, AGREED._replace(resolution="kept"), False),
        (_new_ml, None, False),
        (_junk_before_the_run, None, False),
    ],
)
def test_a_confirmed_file_is_listed_for_the_decisions_changed_since_its_junk_run(tmp_path, change, unit, listed):
    """The file was unconfirmed while they changed, so only its confirm can list it; another file is left alone."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = _series(conn, "Alpha")
        with db.transaction(conn):
            pf = _pub_file(conn, cfg, sid, _ident("1"), state="unconfirmed")
            other = _pub_file(conn, cfg, sid, _ident("2"), state="unconfirmed")
            conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (_dossier(conn, unit), pf))
            for num in ("1", "2"):
                _sighting(conn, "Alpha", _ident(num), "signature", SEEN)
        if change is _undo_restores:
            change(cfg, conn)
        else:
            change(conn)
        assert reach.list_open(conn) == [], "fixture: nothing lists an unconfirmed file"
        with db.transaction(conn):
            conn.execute("UPDATE published_file SET state = 'confirmed'")
            reach.record_since_dossier(conn, pf)
            assert reach.record_since_dossier(conn, other) == 0, "no dossier: skipped"
        assert {e.published_file_id for e in reach.list_open(conn)} == ({pf} if listed else set())


@budget(load="db")
def test_collect_decision_keys_batches_queries_for_many_decisions(tmp_path, monkeypatch):
    """`reach.record_for_decision` uses batched `get_many`/`keys_of_many` instead of per-decision queries."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        _series(conn, "Alpha")
        dids: list[int] = []
        for i in range(12):
            key = f"{0x0F0F0F0F0F0F0F0F ^ (0x101 << i):016x}|0.7"
            write = decision_store.DecisionWrite(
                "Alpha", "junk", "human", AFTER, (decision_store.KeySpec("signature", key),)
            )
            with db.transaction(conn):
                did = decision_store.upsert(conn, write).decision_id
            assert did is not None
            dids.append(did)
        calls: list[str] = []
        real_get_many = decision_store.get_many
        real_keys_of_many = decision_store.keys_of_many

        def fail_get(_conn, _did):
            calls.append("get")
            msg = "must use get_many"
            raise AssertionError(msg)

        def fail_keys_of(_conn, _did):
            calls.append("keys_of")
            msg = "must use keys_of_many"
            raise AssertionError(msg)

        def spy_get_many(c, ids):
            calls.append(f"get_many:{len(ids)}")
            return real_get_many(c, ids)

        def spy_keys_of_many(c, ids):
            calls.append(f"keys_of_many:{len(ids)}")
            return real_keys_of_many(c, ids)

        monkeypatch.setattr(decision_store, "get", fail_get)
        monkeypatch.setattr(decision_store, "keys_of", fail_keys_of)
        monkeypatch.setattr(decision_store, "get_many", spy_get_many)
        monkeypatch.setattr(decision_store, "keys_of_many", spy_keys_of_many)
        with db.transaction(conn):
            reach.record_for_decision(conn, [*dids, dids[0]])
        assert calls == ["get_many:12", "keys_of_many:12"]
