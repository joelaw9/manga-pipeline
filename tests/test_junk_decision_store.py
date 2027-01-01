"""Tests for `manga_pipeline.junk.decision_store`."""

import json
import weakref
from contextlib import closing

import numpy as np
import pytest

from manga_pipeline import db, edit, images
from manga_pipeline.junk import badges, decision_store, dossier_store, keys, marks, ml_scorer, redecide
from manga_pipeline.junk.decision_store import (
    DecisionWrite,
    KeySpec,
)

from tests.builders import present, site_cfg
from tests.timing import budget


def _sig(word: int, *, aspect: float = 1.0) -> str:
    return images.sig_to_str(((word,), aspect))


def _flip_bits(word: int, count: int) -> int:
    return word ^ ((1 << count) - 1)


def _badge_key_and_geom(fill: tuple[int, int, int] | None = (255, 255, 255), *, shape: bool = False) -> tuple[str, str]:
    luma = np.full((12, 12), 200, dtype=np.uint8)
    luma[3:9, 3:9] = 40
    mask = np.zeros((12, 12), dtype=bool)
    mask[3:9, 3:9] = True
    badge = badges.Badge(luma, mask, 800, fill, shape)
    png_b64 = badge.key_text().split("|", 1)[0]
    geom = json.dumps(
        {"kind": "paint", "fill": list(fill) if fill is not None else None, "shape": shape, "infill": False}
    )
    return f"{png_b64}|{badge.width}", geom


def _spot_key(seed: int = 1) -> str:
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[2:8, 2:8, 0] = 200 if seed == 1 else 20
    rgb[2:8, 2:8, 2] = 20 if seed == 1 else 200
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True
    return marks.Template(rgb, mask).key_text()


def _seed_import_row(
    conn: db.Connection,
    nature: str,
    sig: str,
    *,
    tags: tuple[str, ...] = (),
    wording: str | None = None,
) -> int:
    did = int(
        db.one_row(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, tags, decided_at)
            VALUES ('s1', %s, 'import', %s, '2026-12-20T00:00:00Z') RETURNING id""",
            (nature, list(tags)),
        )[0]
    )
    key_rows: list[tuple[int, str, str, int | None]] = [(did, "signature", sig, None)]
    if wording is not None:
        key_rows.append((did, "wording", wording, 420))
    db.executemany(
        conn,
        "INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value, unit_height)"
        " VALUES (%s, 's1', TRUE, %s, %s, %s)",
        key_rows,
    )
    return did


SIG_A = _sig(0xAAAA_5555_1234_5678, aspect=0.7)
SIG_B = _sig(0x0F0F_F0F0_8765_4321, aspect=0.7)
SIG_C = _sig(0x3333_CCCC_1122_3344, aspect=0.7)
SIG_D = _sig(0x6666_9999_4433_2211, aspect=0.7)
SIG_UNSIGNABLE = images.sig_to_str(((0,), 1.0))


@budget(load="db")
def test_upsert_option_a_free_leaf_kept_block_and_supersede(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        with pytest.raises(ValueError, match="import"):
            decision_store.upsert(
                conn,
                DecisionWrite("s1", "junk", "import", "2026-12-20T00:00:00Z", (KeySpec("signature", SIG_A),)),
            )

        with pytest.raises(ValueError, match="contains junk"):
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "contains junk",
                    "claude",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", SIG_A), KeySpec("wording", "join our discord server today", 400)),
                ),
            )

        with pytest.raises(ValueError, match="unsignable"):
            decision_store.upsert(
                conn,
                DecisionWrite("s1", "junk", "claude", "2026-12-20T00:00:00Z", (KeySpec("signature", SIG_UNSIGNABLE),)),
            )

        # Standalone block kept by claude.
        r1 = decision_store.upsert(
            conn,
            DecisionWrite("s1", "junk", "claude", "2026-12-20T00:00:00Z", (KeySpec("signature", SIG_B),)),
        )
        assert r1.decision_id is not None

        # Multi-key leaf write: SIG_A (free leaf) + SIG_B (hits kept block) + wording.
        # Must NOT drop SIG_A!
        r2 = decision_store.upsert(
            conn,
            DecisionWrite(
                "s1",
                "junk",
                "claude",
                "2026-12-20T00:01:00Z",
                (
                    KeySpec("signature", SIG_A),
                    KeySpec("signature", SIG_B),
                    KeySpec("wording", "read more chapters at example", 500),
                ),
            ),
        )
        assert r2.decision_id is not None
        assert r2.kept_decision_ids == (r1.decision_id,)
        assert [k.key_value for k in r2.kept_keys] == [SIG_B]
        r2_keys = decision_store.keys_of(conn, r2.decision_id)
        assert {k.key_kind for k in r2_keys} == {"signature", "wording"}
        assert SIG_A in {k.key_value for k in r2_keys}
        assert SIG_B not in {k.key_value for k in r2_keys}

        # ML write holding SIG_C + extra SIG_X superseded by human writing only SIG_C -> extra key NOT copied.
        sig_x = _sig(0x5555_AAAA_9988_7766, aspect=0.7)
        ml_res = decision_store.upsert(
            conn,
            DecisionWrite(
                "s1",
                "junk",
                "ml",
                "2026-12-20T00:02:00Z",
                (KeySpec("signature", SIG_C), KeySpec("signature", sig_x)),
            ),
        )
        assert ml_res.decision_id is not None
        act_sup = decision_store.new_act(conn, "junk decide", "2026-12-20T00:03:00Z")
        sup_res = decision_store.upsert(
            conn,
            DecisionWrite("s1", "content", "human", "2026-12-20T00:03:00Z", (KeySpec("signature", SIG_C),)),
            act_id=act_sup,
        )
        assert sup_res.decision_id is not None
        assert sup_res.superseded_ids == (ml_res.decision_id,)
        assert [k.key_value for k in decision_store.keys_of(conn, sup_res.decision_id)] == [SIG_C]
        assert decision_store.active_on(conn, "s1", "signature", sig_x) is None
        ml_old = decision_store.get(conn, ml_res.decision_id)
        assert ml_old is not None
        assert not ml_old.active
        assert ml_old.superseded_by == sup_res.decision_id
        # Superseded row is NOT logged as "retired" in act_row; only the new row is "wrote".
        act_entries = conn.execute(
            "SELECT decision, change FROM act_row WHERE act = %s ORDER BY decision, change", (act_sup,)
        ).fetchall()
        assert [tuple(r) for r in act_entries] == [(sup_res.decision_id, "wrote")]


@budget(load="db")
def test_upsert_supersede_requires_act_and_inherits_tags(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        r1 = decision_store.upsert(
            conn, DecisionWrite("s1", "junk", "claude", "2026-12-20T00:00:00Z", (KeySpec("signature", SIG_B),))
        )
        assert r1.decision_id is not None
        act_sup = decision_store.new_act(conn, "junk decide", "2026-12-20T00:03:00Z")
        # Supersede import row: requires act_id; inherits no-train; reviewed carried only on same nature.
        imp_same = _seed_import_row(conn, "junk", SIG_D, tags=("no-train", "reviewed"))
        with pytest.raises(ValueError, match="requires act_id"):
            decision_store.upsert(
                conn,
                DecisionWrite("s1", "junk", "claude", "2026-12-20T00:04:00Z", (KeySpec("signature", SIG_D),)),
            )
        res_same = decision_store.upsert(
            conn,
            DecisionWrite("s1", "junk", "claude", "2026-12-20T00:04:00Z", (KeySpec("signature", SIG_D),)),
            act_id=act_sup,
        )
        assert res_same.decision_id is not None
        assert res_same.superseded_ids == (imp_same,)
        same_row = decision_store.get(conn, res_same.decision_id)
        assert same_row is not None
        assert same_row.tags == ("no-train", "reviewed")

        sig_e = _sig(0x7777_8888_1234_ABCD, aspect=0.7)
        imp_diff = _seed_import_row(conn, "junk", sig_e, tags=("no-train", "reviewed"))
        res_diff = decision_store.upsert(
            conn,
            DecisionWrite("s1", "content", "claude", "2026-12-20T00:05:00Z", (KeySpec("signature", sig_e),)),
            act_id=act_sup,
        )
        assert res_diff.decision_id is not None
        assert res_diff.superseded_ids == (imp_diff,)
        diff_row = decision_store.get(conn, res_diff.decision_id)
        assert diff_row is not None
        assert diff_row.tags == ("no-train",)

        # All-kept no-op; supersede=True requires act_id and can flip a claude decision.
        noop = decision_store.upsert(
            conn,
            DecisionWrite("s1", "content", "human", "2026-12-20T00:06:00Z", (KeySpec("signature", SIG_B),)),
        )
        assert noop.decision_id is None
        assert [k.key_value for k in noop.kept_keys] == [SIG_B]
        with pytest.raises(ValueError, match="requires act_id"):
            decision_store.upsert(
                conn,
                DecisionWrite("s1", "content", "human", "2026-12-20T00:06:00Z", (KeySpec("signature", SIG_B),)),
                supersede=True,
            )
        flipped = decision_store.upsert(
            conn,
            DecisionWrite("s1", "content", "human", "2026-12-20T00:06:00Z", (KeySpec("signature", SIG_B),)),
            act_id=act_sup,
            supersede=True,
        )
        assert flipped.decision_id is not None
        assert flipped.superseded_ids == (r1.decision_id,)


@budget(load="db")
def test_active_on_rejects_wording_set_no_train_and_template_validation(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        with pytest.raises(ValueError, match="wording"):
            decision_store.active_on(conn, "s1", "wording", "join our discord server")

        # Seed a converted 'import' decision directly (upsert refuses 'import').
        did = _seed_import_row(conn, "junk", SIG_A, tags=("reviewed",), wording="imported wording sample text")
        act_id = decision_store.new_act(conn, "junk no-train", "2026-12-20T00:05:00Z")
        new_id = decision_store.set_no_train(conn, did, on=True, act_id=act_id)
        new_row = decision_store.get(conn, new_id)
        assert new_row is not None
        assert new_row.determiner == "import"
        assert decision_store.NO_TRAIN in new_row.tags
        assert decision_store.REVIEWED in new_row.tags
        assert len(decision_store.keys_of(conn, new_id)) == 2
        old_row = decision_store.get(conn, did)
        assert old_row is not None
        assert not old_row.active
        assert old_row.retired_by == act_id

        with pytest.raises(ValueError, match="no-train"):
            decision_store.set_tags(conn, new_id, ("reviewed",))

        decision_store.set_tags(conn, new_id, (decision_store.NO_TRAIN,))
        after = decision_store.get(conn, new_id)
        assert after is not None
        assert after.tags == (decision_store.NO_TRAIN,)

        # Refuse set_no_train on ml and search templates.
        ml_id = decision_store.upsert(
            conn, DecisionWrite("s1", "junk", "ml", "2026-12-20T00:06:00Z", (KeySpec("signature", SIG_B),))
        ).decision_id
        assert ml_id is not None
        with pytest.raises(ValueError, match="ml"):
            decision_store.set_no_train(conn, ml_id, on=True, act_id=act_id)

        # Fail-fast template validation.
        with pytest.raises(ValueError, match="found_by"):
            decision_store.upsert(
                conn,
                DecisionWrite("s1", "junk", "human", "2026-12-20T00:07:00Z", (KeySpec("template", "bad"),)),
            )
        with pytest.raises(ValueError, match="invalid spot template"):
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "junk",
                    "human",
                    "2026-12-20T00:07:00Z",
                    (KeySpec("template", "not-base64!!!"),),
                    found_by="spot",
                ),
            )
        with pytest.raises(ValueError, match="mix signature and template"):
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "junk",
                    "human",
                    "2026-12-20T00:07:00Z",
                    (KeySpec("signature", SIG_C), KeySpec("template", _spot_key(1))),
                    found_by="spot",
                ),
            )
        with pytest.raises(ValueError, match="non-template"):
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "junk",
                    "human",
                    "2026-12-20T00:07:00Z",
                    (KeySpec("signature", SIG_C),),
                    found_by="spot",
                ),
            )

        with pytest.raises(ValueError, match="search template"):
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "content",
                    "human",
                    "2026-12-20T00:07:00Z",
                    (KeySpec("template", _badge_key_and_geom()[0]),),
                    found_by="search",
                    geometry=_badge_key_and_geom()[1],
                ),
            )
        with pytest.raises(ValueError, match="search template"):
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "junk",
                    "human",
                    "2026-12-20T00:07:00Z",
                    (KeySpec("template", _badge_key_and_geom()[0]),),
                    found_by="search",
                    geometry=_badge_key_and_geom()[1],
                    tags=("no-train",),
                ),
            )
        b_key, b_geom = _badge_key_and_geom()
        b_id = decision_store.upsert(
            conn,
            DecisionWrite(
                "s1",
                "junk",
                "human",
                "2026-12-20T00:07:00Z",
                (KeySpec("template", b_key),),
                found_by="search",
                geometry=b_geom,
            ),
        ).decision_id
        assert b_id is not None
        with pytest.raises(ValueError, match="search"):
            decision_store.set_no_train(conn, b_id, on=True, act_id=act_id)


def _seed_agreement_rows(conn: db.Connection, base: int, wording: str, own_wording: str, spot: str) -> dict[str, int]:
    sig_exact = _sig(base, aspect=0.7)
    sig_h4 = _sig(_flip_bits(base, 4), aspect=0.7)
    sig_own_junk = _sig(_flip_bits(base, 16), aspect=0.7)
    with db.transaction(conn):
        d_s2 = decision_store.upsert(
            conn,
            DecisionWrite(
                "s2",
                "junk",
                "claude",
                "2026-12-20T00:00:00Z",
                (KeySpec("signature", sig_exact), KeySpec("wording", wording, 500)),
                images="img_s2_junk",
            ),
        ).decision_id
        decision_store.upsert(
            conn,
            DecisionWrite(
                "s2",
                "contains junk",
                "human",
                "2026-12-20T00:01:00Z",
                (KeySpec("signature", _sig(_flip_bits(base, 20), aspect=0.7)),),
                images="img_s2_mixed",
            ),
        )
        decision_store.upsert(
            conn,
            DecisionWrite(
                "s2",
                "junk",
                "claude",
                "2026-12-20T00:02:00Z",
                (KeySpec("template", spot),),
                found_by="spot",
                images="img_s2_spot",
            ),
        )
        d_s3 = decision_store.upsert(
            conn,
            DecisionWrite(
                "s3",
                "junk",
                "claude",
                "2026-12-20T00:03:00Z",
                (KeySpec("signature", sig_h4), KeySpec("wording", wording, 500)),
                images="img_s3_junk",
            ),
        ).decision_id
        decision_store.upsert(
            conn,
            DecisionWrite("s1", "junk", "claude", "2026-12-20T00:04:00Z", (KeySpec("signature", sig_own_junk),)),
        )
        d_content_word = decision_store.upsert(
            conn,
            DecisionWrite(
                "s1",
                "content",
                "claude",
                "2026-12-20T00:03:00Z",
                (KeySpec("signature", _sig(_flip_bits(base, 18), aspect=0.7)), KeySpec("wording", own_wording, 400)),
            ),
        ).decision_id
    assert d_s2 is not None
    assert d_s3 is not None
    assert d_content_word is not None
    return {"s2": d_s2, "s3": d_s3, "content_word": d_content_word}


@budget(load="db")
def test_agreement_precedence_and_near(tmp_path):
    cfg = site_cfg(tmp_path)
    base = 0xAAAA_5555_1234_5678
    sig_exact = _sig(base, aspect=0.7)
    sig_h4 = _sig(_flip_bits(base, 4), aspect=0.7)
    sig_h6 = _sig(_flip_bits(base, 6), aspect=0.7)
    sig_h11 = _sig(_flip_bits(base, 11), aspect=0.7)
    sig_own_junk = _sig(_flip_bits(base, 16), aspect=0.7)
    wording = "support the scanlation team on discord"
    own_wording = "official copyright notice story page"
    spot = _spot_key(1)

    with closing(db.connect(cfg)) as conn:
        ids = _seed_agreement_rows(conn, base, wording, own_wording, spot)
        dec_s1 = decision_store.Decisions(conn, "s1")
        prec = dec_s1.decide_unit("block", sig=images.sig_from_str(sig_own_junk), wording=own_wording, unit_height=400)
        assert prec is not None
        assert prec.row.id == ids["content_word"]
        assert prec.row.nature == "content"
        leaf_hit = dec_s1.decide_unit("leaf", sig=images.sig_from_str(sig_h4))
        assert leaf_hit is not None
        assert leaf_hit.matched_by == "agreement"
        assert leaf_hit.row.nature == "junk"
        pe_hit = dec_s1.decide_unit("page_end", sig=images.sig_from_str(sig_exact))
        assert pe_hit is not None
        assert pe_hit.matched_by == "agreement"
        assert dec_s1.decide_unit("spot", spot=marks.Template.from_key(spot)) is None
        w_hit = dec_s1.decide_unit("block", wording=keys.normalize_wording(wording), unit_height=500)
        assert w_hit is not None
        assert w_hit.matched_by == "agreement"
        assert w_hit.key_kind == "wording"
        assert dec_s1.decide_unit("block", wording="short junk txt", unit_height=500) is None
        assert dec_s1.near(images.sig_from_str(sig_h6)) is not None
        assert dec_s1.near(images.sig_from_str(sig_h11)) is None

        assert dec_s1.has_wording_any_height(keys.normalize_wording(wording)) is True
        assert dec_s1.has_wording_any_height("short junk txt") is False

        # Unit-level unsure question on sig blocks wording agreement too.
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO question (series_key, key_kind, key_value, unsure, reasons, folder, created_at)
                VALUES ('s1', 'signature', %s, TRUE, '[]', 'f1', '2026-12-20T00:10:00Z')""",
                (sig_exact,),
            )
            conn.execute(
                """INSERT INTO question (series_key, key_kind, key_value, unsure, reasons, folder, created_at)
                VALUES ('s1', 'wording', %s, TRUE, '[]', 'f1', '2026-12-20T00:10:00Z')""",
                (keys.normalize_wording(wording),),
            )
        dec_s1_blocked = decision_store.Decisions(conn, "s1")
        assert dec_s1_blocked.has_wording_any_height(keys.normalize_wording(wording)) is False
        assert (
            dec_s1_blocked.decide_unit(
                "page_end",
                sig=images.sig_from_str(sig_exact),
                wording=keys.normalize_wording(wording),
                unit_height=500,
            )
            is None
        )


@budget(load="db")
def test_embeddings_cache_and_ml_retired(tmp_path):
    cfg = site_cfg(tmp_path)
    base = 0xAAAA_5555_1234_5678
    sig_own_junk = _sig(_flip_bits(base, 16), aspect=0.7)
    sig_retired_ml = _sig(_flip_bits(base, 24), aspect=0.7)
    model_sha = "sha-test"

    with closing(db.connect(cfg)) as conn:
        ids = _seed_agreement_rows(
            conn, base, "support the scanlation team on discord", "official copyright notice story page", _spot_key(1)
        )
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s4",
                    "junk",
                    "claude",
                    "2026-12-20T00:03:00Z",
                    (KeySpec("signature", _sig(_flip_bits(base, 30), aspect=0.7)),),
                    images="img_shared_nt",
                ),
            )
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s4",
                    "junk",
                    "human",
                    "2026-12-20T00:03:00Z",
                    (KeySpec("signature", _sig(_flip_bits(base, 32), aspect=0.7)),),
                    images="img_shared_nt",
                    tags=("no-train",),
                ),
            )
            ml_ret_id = decision_store.upsert(
                conn,
                DecisionWrite("s1", "junk", "ml", "2026-12-20T00:04:00Z", (KeySpec("signature", sig_retired_ml),)),
            ).decision_id
            assert ml_ret_id is not None
            act_undo = decision_store.new_act(conn, "junk undo", "2026-12-20T00:05:00Z")
            conn.execute("UPDATE decision SET retired_by = %s, active = FALSE WHERE id = %s", (act_undo, ml_ret_id))
            vec = np.ones(4, dtype=np.float16).tobytes()
            for img in ("img_s2_junk", "img_s2_mixed", "img_s2_spot", "img_s3_junk", "img_shared_nt"):
                conn.execute(
                    "INSERT INTO embedding (images, model_sha, embedding) VALUES (%s, %s, %s)",
                    (img, model_sha, vec),
                )

        bank1 = decision_store.embeddings(conn, model_sha)
        assert sorted(bank1.ids.tolist()) == sorted([ids["s2"], ids["s3"]])
        assert decision_store.embeddings(conn, model_sha) is bank1

        with db.transaction(conn):
            act_nt = decision_store.new_act(conn, "junk no-train", "2026-12-20T00:06:00Z")
            decision_store.set_no_train(conn, ids["s2"], on=True, act_id=act_nt)
        bank3 = decision_store.embeddings(conn, model_sha)
        assert bank3 is not bank1
        assert bank3.ids.tolist() == [ids["s3"]]
        assert decision_store.ml_retired_matching(conn, "s1", images.sig_from_str(sig_retired_ml)) is True
        assert decision_store.ml_retired_matching(conn, "s1", images.sig_from_str(sig_own_junk)) is False


@budget(load="db")
def test_ml_retired_matching_ignores_retired_unsignable_sliver(tmp_path):
    cfg = site_cfg(tmp_path)
    with db.connect(cfg) as conn:
        with db.transaction(conn):
            act = decision_store.new_act(conn, "historical-ml", "2026-12-20T00:00:00Z")
            ret_act = decision_store.new_act(conn, "retire-ml", "2026-12-20T00:01:00Z")
            sliver_id = int(
                db.one_row(
                    conn,
                    """INSERT INTO decision
                        (series_key, nature, determiner, tags, decided_at, written_by, retired_by, active)
                    VALUES ('s1', 'junk', 'ml', '{}', '2026-12-20T00:00:00Z', %s, %s, FALSE)
                    RETURNING id""",
                    (act, ret_act),
                )[0]
            )
            conn.execute(
                """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value, unit_height)
                VALUES (%s, 's1', FALSE, 'signature', '0f0f0f0f0f0f0f0f|0.01', NULL)""",
                (sliver_id,),
            )
        near_signable = images.sig_from_str("0f0f0f0f0f0f0f0f|0.0102")
        assert not images.unsignable(near_signable)
        assert decision_store.ml_retired_matching(conn, "s1", near_signable) is False


@budget(load="db")
def test_search_templates_reads_what_the_index_holds_for_the_series_alone(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    ring, ring_geom = _badge_key_and_geom(fill=None)
    cut_geom = json.dumps({"kind": "cut", "pad_top": 3, "pad_bottom": 4})

    def write(series, key, *, found_by="search", geometry: str | None = ring_geom):
        spec = DecisionWrite(
            series,
            "junk",
            "human",
            "2026-12-20T00:00:00Z",
            (KeySpec("template", key),),
            found_by=found_by,
            geometry=geometry,
        )
        return present(decision_store.upsert(conn, spec).decision_id)

    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            paint = write("s1", ring)
            cut = write("s1", ring.replace("|800", "|900"), geometry=cut_geom)
            retired = write("s1", ring.replace("|800", "|700"))
            write("s1", _spot_key(), found_by="spot", geometry=None)
            write("s2", ring)
            decision_store.retire(conn, [retired], decision_store.new_act(conn, "junk undo", "2026-12-20T00:00:00Z"))
        expected = {
            k: (t.decision, t.key_value, t.kind, t.pad_top, t.pad_bottom, t.infill)
            for k, t in decision_store.index(conn).search_templates("s1").items()
        }

        def no_index(_conn):
            pytest.fail("search_templates must not load every series' decisions")

        monkeypatch.setattr(decision_store, "index", no_index)
        found = decision_store.search_templates(conn, "s1")
        assert [t.decision.id for t in found.values()] == [paint, cut], "active junk search templates, in order"
        assert {
            k: (t.decision, t.key_value, t.kind, t.pad_top, t.pad_bottom, t.infill) for k, t in found.items()
        } == expected, "the same templates as the index holds"
        assert decision_store.search_templates(conn, "s3") == {}, "a series without templates has none"


def _template_row(did: int, series: str) -> decision_store.DecisionRow:
    """Return an active search decision whose geometry names it (`pad_top`)."""
    geometry = json.dumps({"kind": "cut", "pad_top": did})
    return decision_store.DecisionRow(
        *(did, series, "junk", "human", None, None, (), None, "search", None, None, "2026-12-20T00:00:00Z"),
        *(None, None, True, geometry),
    )


@budget(load="pure")
def test_an_index_parses_the_templates_of_an_asked_series_alone_and_once(monkeypatch):
    key, _ = _badge_key_and_geom()
    other = key.replace("|800", "|900")
    parse, parsed = decision_store.parse_search_template, []

    def counted(row, key_value):
        parsed.append(row.id)
        return parse(row, key_value)

    monkeypatch.setattr(decision_store, "parse_search_template", counted)
    rows = [_template_row(n, s) for n, s in ((1, "s1"), (2, "s1"), (3, "s1"), (4, "s2"))]
    idx = decision_store.index_of(
        rows, [(n, "template", k, None) for n, k in ((1, key), (2, other), (3, key), (4, key))]
    )
    assert parsed == [], "building an index parses no template"
    found = idx.search_templates("s1")
    assert parsed == [1, 2, 3], "only the asked series' templates are parsed"
    assert [(i, t.pad_top) for i, t in found.items()] == [
        (decision_store.search_template_id(key), 3),
        (decision_store.search_template_id(other), 2),
    ], "of 2 decisions with 1 key the later one stands, at the first one's place"
    expected = dict(found)
    found.clear()
    assert idx.search_templates("s1") == expected, "a caller's dict is its own"
    assert parsed == [1, 2, 3], "a series is parsed once"


@budget(load="db")
@pytest.mark.parametrize("inside", [False, True], ids=["snapshot", "transaction"])
def test_a_stale_index_is_gone_before_the_new_one_is_built(tmp_path, monkeypatch, inside):
    def write(conn, sig):
        decision_store.upsert(
            conn, DecisionWrite("s1", "junk", "human", "2026-12-20T00:00:00Z", (KeySpec("signature", sig),))
        )

    build, alive = decision_store.index_of, []

    with closing(db.connect(site_cfg(tmp_path))) as conn:
        with db.transaction(conn):
            write(conn, SIG_A)
        stale = weakref.ref(decision_store.index(conn))
        assert stale() is not None, "the index is kept for the next caller"

        def watched(*args):
            alive.append(stale() is not None)
            return build(*args)

        monkeypatch.setattr(decision_store, "index_of", watched)
        with db.transaction(conn):
            write(conn, SIG_B)
            if inside:
                assert len(decision_store.index(conn).by_id) == 2
        if not inside:
            assert len(decision_store.index(conn).by_id) == 2
        assert alive == [False], "2 indexes in memory at once"


@budget(load="db")
def test_an_index_another_thread_lets_go_mid_read_is_still_returned(tmp_path, monkeypatch):
    class Current:
        """The cached version, still current, whose comparison lets another thread empty the cache first."""

        __hash__ = object.__hash__

        def __eq__(self, _other):
            cache.clear()
            return True

    with closing(db.connect(site_cfg(tmp_path))) as conn:
        kept = decision_store.index(conn)
        cache = [(Current(), kept)]
        monkeypatch.setattr(decision_store, "_cached", cache)
        assert decision_store.index(conn) is kept


@budget(load="db")
def test_ml_scorer_accepts_leaf_kind_and_search_templates(tmp_path):
    cfg = site_cfg(tmp_path)
    b_key, b_geom = _badge_key_and_geom(fill=(10, 20, 30), shape=True)
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            did = decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "junk",
                    "human",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("template", b_key),),
                    found_by="search",
                    geometry=b_geom,
                ),
            ).decision_id
            assert did is not None
        found = decision_store.search_templates(conn, "s1")
        assert len(found) == 1
        tpl = next(iter(found.values()))
        assert tpl.badge.shape is True
        assert tpl.badge.fill == (10, 20, 30)
        assert tpl.infill is False

        # Verify ml_scorer.semantic_match evaluates the linear probe on kind="leaf".
        emb = np.array([1.0, 0.0], dtype=np.float32)
        bank = decision_store.embeddings(conn, "missing-sha")
        spec = ml_scorer.SemanticSpec(
            model_id="test-m",
            clip_sha="missing-sha",
            lin_w=np.array([10.0, 0.0], dtype=np.float32),
            lin_b=0.0,
        )
        hit = ml_scorer.semantic_match(emb, "s1", "leaf", bank, spec)
        assert hit is not None
        assert any("CLIP linear score" in r for r in hit.reasons)


@budget(load="db")
def test_agreement_boundaries_and_short_content_dissenter(tmp_path):
    cfg = site_cfg(tmp_path)
    base = 0x1234_5678_9ABC_DEF0
    sig0 = _sig(base, aspect=0.7)
    sig_h1 = _sig(_flip_bits(base, 1), aspect=0.7)
    sig_h8 = _sig(_flip_bits(base, 8), aspect=0.7)
    sig_h9 = _sig(_flip_bits(base, 9), aspect=0.7)
    sig_c1 = _sig(0x0F0F_0F0F_1111_2222, aspect=0.7)
    sig_cj = _sig(0x5555_5555_AAAA_BBBB, aspect=0.7)
    sig_own_n = _sig(0x9999_0000_FFFF_1111, aspect=0.7)
    w_query = "read at example1"  # 16 chars
    w_short_content = "read at example"  # 15 chars: matches w_query at ratio 0.968!
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s2",
                    "junk",
                    "claude",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", sig0), KeySpec("wording", w_query, 400)),
                ),
            )
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s3",
                    "junk",
                    "claude",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", _sig(0xAAAA_BBBB_CCCC_DDDD, aspect=0.7)), KeySpec("wording", w_query, 400)),
                ),
            )
            # ML decision on s4 must not satisfy 2-series agreement or near.
            decision_store.upsert(
                conn,
                DecisionWrite("s4", "junk", "ml", "2026-12-20T00:00:00Z", (KeySpec("signature", sig_h1),)),
            )
            # 1-series content signature must not agree; contains junk from 2 series must not agree.
            decision_store.upsert(
                conn, DecisionWrite("s2", "content", "claude", "2026-12-20T00:00:00Z", (KeySpec("signature", sig_c1),))
            )
            for s in ("s2", "s3"):
                decision_store.upsert(
                    conn,
                    DecisionWrite(s, "contains junk", "human", "2026-12-20T00:00:00Z", (KeySpec("signature", sig_cj),)),
                )
            # Own-series junk for near cap (8 vs 9) and live-match suppression (<=6).
            own_id = decision_store.upsert(
                conn,
                DecisionWrite("s1", "junk", "claude", "2026-12-20T00:00:00Z", (KeySpec("signature", sig_own_n),)),
            ).decision_id
            assert own_id is not None

        dec = decision_store.Decisions(conn, "s1")
        with pytest.raises(ValueError, match="unit_kind"):
            dec.decide_unit("page", sig=images.sig_from_str(sig0))
        # 1 non-ML other series: leaf agrees, page_end h0 agrees, page_end h1 rejected, block rejected.
        assert dec.decide_unit("leaf", sig=images.sig_from_str(sig_h1)) is not None
        assert dec.decide_unit("page_end", sig=images.sig_from_str(sig0)) is not None
        assert dec.decide_unit("page_end", sig=images.sig_from_str(sig_h1)) is None
        assert dec.decide_unit("block", sig=images.sig_from_str(sig0)) is None
        assert dec.decide_unit("block", sig=images.sig_from_str(sig_c1)) is None
        assert dec.decide_unit("block", sig=images.sig_from_str(sig_cj)) is None
        # Own-series near: cap 8 matches, cap 9 misses, live match suppresses near.
        assert dec.near(images.sig_from_str(_sig(_flip_bits(0x9999_0000_FFFF_1111, 8), aspect=0.7))) is not None
        assert dec.near(images.sig_from_str(_sig(_flip_bits(0x9999_0000_FFFF_1111, 9), aspect=0.7))) is None
        assert dec.near(images.sig_from_str(_sig(_flip_bits(0x9999_0000_FFFF_1111, 4), aspect=0.7))) is None
        assert dec.near(images.sig_from_str(sig_h8)) is None
        assert dec.near(images.sig_from_str(sig_h9)) is None

        # Wording agrees across 2 junk series before 15-char content dissenter is added.
        w_ok = dec.decide_unit("block", wording=w_query, unit_height=400)
        assert w_ok is not None
        assert w_ok.matched_by == "agreement"

        # A 15-char content wording in s4 MUST break unanimity on 16-char query!
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s4",
                    "content",
                    "claude",
                    "2026-12-20T00:01:00Z",
                    (
                        KeySpec("signature", _sig(0x2222_3333_4444_5555, aspect=0.7)),
                        KeySpec("wording", w_short_content, 400),
                    ),
                ),
            )
        dec2 = decision_store.Decisions(conn, "s1")
        assert dec2.decide_unit("block", wording=w_query, unit_height=400) is None

        # set_tags clears in-process index cache.
        with db.transaction(conn):
            decision_store.set_tags(conn, own_id, (decision_store.REVIEWED,))
        assert "reviewed" in decision_store.index(conn).by_id[own_id].tags


@budget(load="db")
def test_set_infill_toggles_via_undoable_act_and_refuses_invalid(tmp_path):
    cfg = site_cfg(tmp_path)
    arr = np.full((60, 60, 3), 255, np.uint8)
    arr[10:50, 10:50] = 20
    tpl = badges.make(arr, (0, 0, 60, 60), 800, None)
    tpl_key = badges.search_key(tpl)
    paint_geom = '{"kind":"paint","fill":null,"shape":false,"infill":true}'
    cut_geom = '{"kind":"cut","pad_top":0,"pad_bottom":0}'

    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            at = db.now(conn)
            act0 = decision_store.new_act(conn, "junk blank", at)
            paint_id = decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "junk",
                    "human",
                    at,
                    (KeySpec("template", tpl_key),),
                    found_by="search",
                    geometry=paint_geom,
                ),
                act_id=act0,
            ).decision_id
            cut_arr = np.full((60, 60, 3), 255, np.uint8)
            cut_arr[15:45, 15:45] = 40
            cut_tpl = badges.make(cut_arr, (0, 0, 60, 60), 800, None)
            cut_id = decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "junk",
                    "human",
                    at,
                    (KeySpec("template", badges.search_key(cut_tpl)),),
                    found_by="search",
                    geometry=cut_geom,
                ),
                act_id=act0,
            ).decision_id
            ml_id = decision_store.upsert(
                conn,
                DecisionWrite("s1", "junk", "ml", at, (KeySpec("signature", _sig(0x1111_2222_3333_4444, aspect=0.7)),)),
            ).decision_id
            spot_id = decision_store.upsert(
                conn,
                DecisionWrite("s1", "junk", "human", at, (KeySpec("template", _spot_key(5)),), found_by="spot"),
            ).decision_id
        assert paint_id is not None
        assert cut_id is not None
        assert ml_id is not None
        assert spot_id is not None

        with db.transaction(conn):
            act1 = decision_store.new_act(conn, "disable infill", db.now(conn))
            assert decision_store.set_infill(conn, paint_id, on=True, act_id=act1) == paint_id
            new_id = decision_store.set_infill(conn, paint_id, on=False, act_id=act1)
        assert new_id != paint_id
        old_row = decision_store.get(conn, paint_id)
        new_row = decision_store.get(conn, new_id)
        assert old_row is not None
        assert not old_row.active
        assert old_row.retired_by == act1
        assert new_row is not None
        assert new_row.active
        assert not decision_store.infill_enabled(new_row)
        assert decision_store.keys_of(conn, new_id) == [KeySpec("template", tpl_key)]
        assert (
            not decision_store.Decisions(conn, "s1")
            .search_templates()[decision_store.search_template_id(tpl_key)]
            .infill
        )

        # Refusals on inactive, cut, ml, spot.
        with db.transaction(conn):
            act_bad = decision_store.new_act(conn, "bad", db.now(conn))
            for bad_id, match in (
                (paint_id, "not active"),
                (cut_id, "cut template"),
                (ml_id, "ml decision"),
                (spot_id, "not a search"),
            ):
                with pytest.raises(ValueError, match=match):
                    decision_store.set_infill(conn, bad_id, on=False, act_id=act_bad)

        # Undo restores infill=True cleanly.
        undo_res = redecide.undo(cfg, conn, act1, db.now(conn))
        assert undo_res.act_id != act1
        restored = decision_store.get(conn, paint_id)
        assert restored is not None
        assert restored.active
        assert decision_store.infill_enabled(restored)


@pytest.mark.parametrize(
    "geometry",
    [
        '{"kind":"paint","shape":true,"solid":true,"exact":1}',
        '{"kind":"paint","shape":true,"solid":false,"exact":true}',
        '{"kind":"cut","pad_top":0,"pad_bottom":0,"exact":true}',
    ],
)
@budget(load="pure")
def test_an_exact_geometry_must_be_a_solid_paint(geometry):
    arr = np.full((80, 80, 3), 255, np.uint8)
    arr[20:60, 20:60] = 20
    key = badges.search_key(badges.make_shape(arr, [(18, 18), (62, 18), (62, 62), (18, 62)], 800, None, solid=True))
    row = decision_store.DecisionRow(
        id=1,
        series_key="s1",
        nature="junk",
        determiner="human",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by="search",
        resolves=None,
        images=None,
        decided_at="",
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=geometry,
    )
    with pytest.raises(ValueError, match="exact"):
        decision_store.parse_search_template(row, key)


@pytest.mark.parametrize("exact", [False, True])
@budget(load="db")
def test_solid_paint_geometry_round_trips_validates_and_survives_set_infill(tmp_path, exact):
    """Optional geometry.solid round-trips into Badge.solid, rejects invalid combos, and survives set_infill."""
    cfg = site_cfg(tmp_path)
    arr = np.full((80, 80, 3), 255, np.uint8)
    arr[20:60, 20:60] = 20
    tpl = badges.make_shape(arr, [(18, 18), (62, 18), (62, 62), (18, 62)], 800, None, solid=True)
    tpl_key = badges.search_key(tpl)
    extra = {"exact": True} if exact else {}
    solid_geom = json.dumps({"kind": "paint", "fill": None, "shape": True, "infill": True, "solid": True, **extra})
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            at = db.now(conn)
            act = decision_store.new_act(conn, "solid paint", at)
            res = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="s1",
                    nature="junk",
                    determiner="human",
                    decided_at=at,
                    keys=(KeySpec("template", tpl_key),),
                    found_by="search",
                    geometry=solid_geom,
                ),
                act_id=act,
            )
            solid_id = res.decision_id
            assert solid_id is not None
        parsed = decision_store.Decisions(conn, "s1").search_templates()[decision_store.search_template_id(tpl_key)]
        assert parsed.badge.solid is True

        with db.transaction(conn):
            act2 = decision_store.new_act(conn, "disable solid infill", db.now(conn))
            new_id = decision_store.set_infill(conn, solid_id, on=False, act_id=act2)
        new_row = decision_store.get(conn, new_id)
        assert new_row is not None
        assert new_row.geometry is not None
        assert json.loads(new_row.geometry) == {
            "kind": "paint",
            "fill": None,
            "shape": True,
            "infill": False,
            "solid": True,
            **extra,
        }
        badge = decision_store.parse_search_template(new_row, tpl_key).badge
        assert (badge.solid, badge.exact) == (True, exact)

    bad_cut = decision_store.DecisionRow(
        1,
        "s1",
        "junk",
        "human",
        None,
        None,
        (),
        None,
        "search",
        None,
        None,
        "t",
        None,
        None,
        active=True,
        geometry='{"kind":"cut","solid":true}',
    )
    bad_box = bad_cut._replace(geometry='{"kind":"paint","fill":null,"shape":false,"infill":true,"solid":true}')
    bad_type = bad_cut._replace(geometry='{"kind":"paint","fill":null,"shape":true,"infill":true,"solid":"yes"}')
    for bad_row, match in (
        (bad_cut, "cut geometry"),
        (bad_box, "without shape=True"),
        (bad_type, "must be bools"),
    ):
        with pytest.raises(ValueError, match=match):
            decision_store.parse_search_template(bad_row, tpl_key)


@budget(load="db")
def test_infilled_judged_unit_writes_infill_audit_row(tmp_path):
    cfg = site_cfg(tmp_path)
    arr = np.full((60, 60, 3), 255, np.uint8)
    arr[10:50, 10:50] = 20
    tpl_key = badges.search_key(badges.make(arr, (0, 0, 60, 60), 800, None))
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            at = db.now(conn)
            act0 = decision_store.new_act(conn, "junk blank", at)
            paint_id = decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "junk",
                    "human",
                    at,
                    (KeySpec("template", tpl_key),),
                    found_by="search",
                    geometry='{"kind":"paint","fill":null,"shape":false,"infill":true}',
                ),
                act_id=act0,
            ).decision_id
            assert paint_id is not None
            did = dossier_store.save_dossier(
                conn,
                dossier_store.DossierDraft(
                    series_key="s1",
                    chapter_id=None,
                    content_digest="abc",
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
                            unit_no=0,
                            key_kind="template",
                            key_value=decision_store.search_template_id(tpl_key),
                            nature="junk",
                            determiner="human",
                            decision_id=paint_id,
                            resolution="infilled",
                        ),
                    ),
                    infill_audits=(dossier_store.InfillAuditDraft(0, paint_id, "infill-audit/d1-0"),),
                ),
            )
        audits = dossier_store.load_infill_audits(conn, did)
        assert len(audits) == 1
        assert (audits[0].decision_id, audits[0].images, audits[0].answer) == (paint_id, "infill-audit/d1-0", None)


@budget(load="db")
def test_known_junk_wording_height(tmp_path):
    """`known_junk_wording_height` returns own height or unanimous cross-series int median, else None."""
    cfg = site_cfg(tmp_path)
    w_own = "read fastest only at example own junk"
    w_content = "official author note copyright line"
    w_cj = "contains junk wording should stay none"
    w_unsure = "open unsure question blocks agreement"
    w_agree = "join our discord for fastest updates"
    w_disagree = "disagreeing cross series wording line"
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "junk",
                    "human",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", _sig(0x1111_2222_3333_4444)), KeySpec("wording", w_own, 240)),
                ),
            )
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "content",
                    "human",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", _sig(0x2222_3333_4444_5555)), KeySpec("wording", w_content, 180)),
                ),
            )
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s1",
                    "contains junk",
                    "human",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", _sig(0x3333_4444_5555_6666)),),
                ),
            )
            # Even-length cross-series agreement (2 series: 200 and 201 -> heights[1] == 201, strict int).
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s2",
                    "junk",
                    "human",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", _sig(0x4444_5555_6666_7777)), KeySpec("wording", w_agree, 200)),
                ),
            )
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s3",
                    "junk",
                    "human",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", _sig(0x5555_6666_7777_8888)), KeySpec("wording", w_agree, 201)),
                ),
            )
            # Legacy/imported contains-junk wording row (nature != junk) -> None.
            cj_row_id = db.one_row(
                conn,
                """INSERT INTO decision (series_key, nature, determiner, decided_at)
                VALUES ('s1', 'contains junk', 'human', '2026-12-20T00:00:00Z') RETURNING id""",
            )[0]
            conn.execute(
                """INSERT INTO decision_key (decision_id, series_key, key_kind, key_value, unit_height, active)
                VALUES (%s, 's1', 'wording', %s, 300, TRUE)""",
                (cj_row_id, w_cj),
            )
            # Own-series ML junk wording row (determiner == ml) -> None.
            w_ml = "ml junk wording must be ignored"
            ml_row_id = db.one_row(
                conn,
                """INSERT INTO decision (series_key, nature, determiner, decided_at)
                VALUES ('s1', 'junk', 'ml', '2026-12-20T00:00:00Z') RETURNING id""",
            )[0]
            conn.execute(
                """INSERT INTO decision_key (decision_id, series_key, key_kind, key_value, unit_height, active)
                VALUES (%s, 's1', 'wording', %s, 250, TRUE)""",
                (ml_row_id, w_ml),
            )
            # Disagreeing cross-series wording -> None.
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s2",
                    "junk",
                    "human",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", _sig(0x6666_7777_8888_9999)), KeySpec("wording", w_disagree, 200)),
                ),
            )
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s3",
                    "content",
                    "human",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", _sig(0x7777_8888_9999_AAAA)), KeySpec("wording", w_disagree, 200)),
                ),
            )
            # Open unsure question in s1 suppresses cross-series agreement.
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s2",
                    "junk",
                    "human",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", _sig(0x8888_9999_AAAA_BBBB)), KeySpec("wording", w_unsure, 210)),
                ),
            )
            decision_store.upsert(
                conn,
                DecisionWrite(
                    "s3",
                    "junk",
                    "human",
                    "2026-12-20T00:00:00Z",
                    (KeySpec("signature", _sig(0x9999_AAAA_BBBB_CCCC)), KeySpec("wording", w_unsure, 220)),
                ),
            )
            conn.execute(
                """INSERT INTO question (series_key, key_kind, key_value, unsure, reasons, folder, created_at)
                VALUES ('s1', 'wording', %s, TRUE, '[]', 'q-unsure-1', '2026-12-20T00:00:00Z')""",
                (w_unsure,),
            )

        dec = decision_store.Decisions(conn, "s1")
        assert dec.known_junk_wording_height(w_own) == 240
        assert dec.known_junk_wording_height(w_content) is None
        assert dec.known_junk_wording_height(w_cj) is None
        assert dec.known_junk_wording_height(w_ml) is None
        assert dec.known_junk_wording_height(w_unsure) is None
        assert dec.known_junk_wording_height(w_disagree) is None
        agreed = dec.known_junk_wording_height(w_agree)
        assert agreed == 201
        assert type(agreed) is int
        assert dec.known_junk_wording_height("never seen anywhere before") is None


@budget(load="db")
def test_own_decisions_contract_and_scoping(tmp_path):
    """own_decisions requires a tx, handles empty input, KeyErrors on unloaded keys, and ignores other series."""
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        with pytest.raises(RuntimeError, match="transaction"):
            decision_store.own_decisions(conn, ["s1"])
        with db.transaction(conn):
            assert decision_store.own_decisions(conn, []) == {}
            s1_sig = _sig(0x1111_2222_3333_4444)
            s2_sig = _sig(0xAAAA_BBBB_CCCC_DDDD)
            decision_store.upsert(
                conn,
                DecisionWrite("s1", "junk", "human", "2026-12-20T00:00:00Z", (KeySpec("signature", s1_sig),)),
            )
            decision_store.upsert(
                conn,
                DecisionWrite("s2", "content", "human", "2026-12-20T00:00:00Z", (KeySpec("signature", s2_sig),)),
            )
            scoped = decision_store.own_decisions(conn, ["s1"])
            assert set(scoped) == {"s1"}
            with pytest.raises(KeyError):
                _ = scoped["s2"]
            assert scoped["s1"].own_sig(images.sig_from_str(s1_sig)) is not None
            assert scoped["s1"].own_sig(images.sig_from_str(s2_sig)) is None
