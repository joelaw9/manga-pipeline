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
