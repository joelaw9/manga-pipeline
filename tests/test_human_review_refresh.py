"""The review tool's refresh over redesigned tables (`decision`, `decision_key`, `act_row`, `sighting`, `question`)."""

from contextlib import closing

import pytest

from manga_pipeline import db
from manga_pipeline.junk import decision_store, redecide
from scripts.human_review import refresh

from tests.builders import add_series, adopted
from tests.timing import budget

AT = "2026-11-25T00:00:00+00:00"
FAR = (0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0, 0x00FF00FF00FF00FF)


def key(tile):
    return f"{tile:016x}|0.7"


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        for name in ("S", "T", "U"):
            series = add_series(conn, name)
            with db.transaction(conn):
                conn.execute("UPDATE series SET folder = %s WHERE id = %s", (f"/lib/{name}", series))
        yield cfg, conn


def decide(conn, series_key, tile, nature, determiner="claude"):
    with db.transaction(conn):
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature=nature,
                determiner=determiner,
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", key(tile)),),
            ),
        )
        assert res.decision_id is not None
        return res.decision_id


def seen(conn, series_key, tile, identity):
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO sighting (series_key, identity, key_kind, key_value)
            VALUES (%s, %s, 'signature', %s)""",
            (series_key, identity, key(tile)),
        )


def full(cfg):
    with db.read_only_snapshot(cfg) as conn:
        return refresh.full(refresh.read(conn, None))


def carried(cfg, state):
    with db.read_only_snapshot(cfg) as conn:
        read = refresh.read(conn, state)
    assert refresh.stale(state, read) is None
    refresh.tick(state, read)
    return state


@budget(load="db")
def test_full_and_tick_agree_across_new_sighting_decision_change_and_unsure_question(site):
    cfg, conn = site
    seen(conn, "S", FAR[0] ^ 1, "c1")
    seen(conn, "S", FAR[1] ^ 1, "c1")
    decide(conn, "T", FAR[1], "junk")
    decide(conn, "U", FAR[1], "junk")
    own = decide(conn, "S", FAR[0], "junk")

    state = full(cfg)
    assert refresh.differences(state, full(cfg)) == []
    assert state.answers[("S", "signature", refresh.md5(key(FAR[0] ^ 1)))] == refresh.Answer((own,), agreed=False)
    agreed = state.answers[("S", "signature", refresh.md5(key(FAR[1] ^ 1)))]
    assert agreed is not None
    assert agreed.agreed

    # 1. New sighting
    seen(conn, "S", FAR[2], "c2")
    state = carried(cfg, state)
    assert refresh.differences(state, full(cfg)) == []

    # 2. Unsure question blocks agreement
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO question (series_key, key_kind, key_value, unsure, reasons, folder, created_at)
            VALUES ('S', 'signature', %s, TRUE, '["r"]', 'f', %s)""",
            (key(FAR[1]), AT),
        )
    state = carried(cfg, state)
    assert refresh.differences(state, full(cfg)) == []
    assert state.answers[("S", "signature", refresh.md5(key(FAR[1] ^ 1)))] is None

    # 3. Redecide updates the map
    redecide.redecide(conn, [own], "content", AT)
    state = carried(cfg, state)
    assert refresh.differences(state, full(cfg)) == []


@budget(load="db")
def test_stats_and_twins_work_on_redesigned_tables(site):
    cfg, conn = site
    seen(conn, "S", FAR[0], "c1")
    with db.transaction(conn):
        d1 = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", key(FAR[0])),),
                images=None,
            ),
        ).decision_id
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="T",
                nature="junk",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", key(FAR[0])),),
                images="twin-folder",
            ),
        )
    with db.read_only_snapshot(cfg) as ro:
        rd = refresh.read(ro, None)
        st = refresh.full(rd)
        stats = refresh.stats(st, rd.active, rd.keys_by_decision)
        tw = refresh.twins(ro, rd.active)
    assert d1 is not None
    assert stats[d1].chapters == 1
    assert tw[d1] == "twin-folder"


@budget(load="db")
def test_stale_detects_active_set_change_without_new_ids(site):
    cfg, conn = site
    did = decide(conn, "S", FAR[0], "junk")
    state = full(cfg)
    with db.transaction(conn):
        conn.execute("DELETE FROM decision WHERE id = %s", (did,))
    with db.read_only_snapshot(cfg) as ro:
        rd = refresh.read(ro, state)
    assert refresh.stale(state, rd) is not None


@budget(load="db")
def test_wording_sightings_match_realistic_unit_height_for_own_and_agreement(site):
    """`refresh.full` matches wording sightings ignoring height (`unit_height=400`, not `1`)."""
    cfg, conn = site
    own_text = "join our scanlation discord server today"
    agree_text = "read more free chapters at example scans"
    with db.transaction(conn):
        own_id = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="human",
                decided_at=AT,
                keys=(
                    decision_store.KeySpec("signature", key(FAR[0])),
                    decision_store.KeySpec("wording", own_text, unit_height=400),
                ),
            ),
        ).decision_id
        for sk, tile in (("A", FAR[1]), ("B", FAR[2])):
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=sk,
                    nature="junk",
                    determiner="human",
                    decided_at=AT,
                    keys=(
                        decision_store.KeySpec("signature", key(tile)),
                        decision_store.KeySpec("wording", agree_text, unit_height=380),
                    ),
                ),
            )
        conn.execute(
            "INSERT INTO sighting (series_key, identity, key_kind, key_value) VALUES ('S', 'c1', 'wording', %s)",
            (own_text,),
        )
        conn.execute(
            "INSERT INTO sighting (series_key, identity, key_kind, key_value) VALUES ('S', 'c2', 'wording', %s)",
            (agree_text,),
        )
    st = full(cfg)
    assert own_id is not None
    own_ans = st.answers[("S", "wording", refresh.md5(own_text))]
    agree_ans = st.answers[("S", "wording", refresh.md5(agree_text))]
    assert own_ans == refresh.Answer((own_id,), agreed=False)
    assert agree_ans is not None
    assert agree_ans.agreed is True


@budget(load="db")
def test_twins_indexed_matches_exact_sig_wording_and_newest_tiebreak(site):
    """Indexed `twins` preserves exact precedence, newest `d.id` tie-breaks, guards, and split API parity."""
    _cfg, conn = site
    word_base = "support our translation team on discord today"
    word_fuzzy = "support our translation team on discord toda!"
    word_unnorm = "  Support Our Translation Team On Discord Today!  "
    raw_sql = (
        "INSERT INTO decision_key (decision_id, series_key, key_kind, key_value, unit_height)"
        " VALUES (%s, %s, 'wording', %s, 100)"
    )

    def write_dec(series_key, keys, images) -> int:
        did = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key, nature="junk", determiner="human", decided_at=AT, keys=keys, images=images
            ),
        ).decision_id
        assert did is not None
        return did

    def ks(kind, val, h=None):
        return decision_store.KeySpec(kind, val, unit_height=h)

    with db.transaction(conn):
        assert refresh.match_twins(refresh.TwinInputs([], {})) == {}
        for sk, keys, img in (
            ("S", (ks("signature", key(FAR[0])),), "exact-folder"),
            ("T", (ks("signature", key(FAR[0] ^ 1)),), "newer-fuzzy-folder"),
            ("S", (ks("signature", f"{FAR[1] ^ 1:016x}|0.69"),), "sig-older"),
            ("T", (ks("signature", f"{FAR[1] ^ 2:016x}|0.71"),), "sig-newest"),
            ("S", (ks("signature", f"{FAR[0]:016x}:{FAR[1]:016x}|0.7"),), "multi-tile-folder"),
            ("S", (ks("signature", key(0x1111_1111_1111_1111)), ks("wording", word_base, 300)), "word-oldest"),
            ("T", (ks("signature", key(0x2222_2222_2222_2222)), ks("wording", word_base, 300)), "word-middle"),
            ("U", (ks("signature", key(0x3333_3333_3333_3333)), ks("wording", word_base, 300)), "word-newest"),
        ):
            write_dec(sk, keys, img)
        needs = {
            name: write_dec(sk, keys, None)
            for name, sk, keys in (
                ("exact", "U", (ks("signature", key(FAR[0])),)),
                ("near", "U", (ks("signature", key(FAR[1])),)),
                ("multi", "U", (ks("signature", f"{FAR[0] ^ 1:016x}:{FAR[1]:016x}|0.7"),)),
                ("miss", "U", (ks("signature", key(FAR[2])),)),
                ("word_tie", "U", (ks("signature", key(0x4444_4444_4444_4444)), ks("wording", word_fuzzy, 100))),
                (
                    "word_miss",
                    "U",
                    (
                        ks("signature", key(0x5555_5555_5555_5555)),
                        ks("wording", "completely unrelated manga dialogue line here", 100),
                    ),
                ),
            )
        }
        kept_bad = write_dec("S", (ks("signature", key(0x6666_6666_6666_6666)),), "unnorm-exact")
        needs["unnorm"] = write_dec("T", (ks("signature", key(0x7777_7777_7777_7777)),), None)
        needs["short"] = write_dec("U", (ks("signature", key(0x8888_8888_8888_8888)),), None)
        for did, sk, text in (
            (kept_bad, "S", word_unnorm),
            (needs["unnorm"], "T", word_unnorm),
            (needs["short"], "U", "tiny"),
        ):
            conn.execute(raw_sql, (did, sk, text))

    with db.read_only_snapshot(_cfg) as ro:
        rd = refresh.read(ro, None)
        got_split = refresh.match_twins(refresh.read_twin_inputs(ro, rd.active))
        got_wrap = refresh.twins(ro, rd.active)
        assert refresh.twins(ro, []) == {}

    assert got_split == got_wrap
    expected = {
        "exact": "exact-folder",
        "near": "sig-newest",
        "multi": "multi-tile-folder",
        "word_tie": "word-newest",
        "unnorm": "unnorm-exact",
    }
    assert {k: got_split[needs[k]] for k in expected} == expected
    assert all(needs[k] not in got_split for k in ("miss", "word_miss", "short"))
