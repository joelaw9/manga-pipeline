"""The review tool's incremental refresh (plan human-review, Plan B, Design "Refresh (D8), incremental").

A tick carries the map forward from its baseline; after each kind of write it must equal a full pass over the same
snapshot. Decisions are block decisions on 1-tile keys; tiles 1 bit apart match, 2 of FAR do not.
"""

from contextlib import closing

import pytest

from manga_pipeline import db
from manga_pipeline.junk import redecide, store
from scripts.human_review import refresh

from tests.builders import add_series, adopted, one
from tests.timing import budget

AT = "2026-11-25T00:00:00+00:00"
FAR = (0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0, 0x00FF00FF00FF00FF)  # >= 32 bits apart
SERIES = ("S", "T", "U", "V")


def key(tile):
    return f"{tile:016x}|0.7"


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        for name in SERIES:
            series = add_series(conn, name)
            with db.transaction(conn):
                conn.execute("UPDATE series SET folder = %s WHERE id = %s", (f"/lib/{name}", series))  # rules key
        yield cfg, conn


def decide(conn, series_key, tile, verdict, decider="claude"):
    """Write 1 block decision; return its id."""
    with db.transaction(conn):
        store.upsert(
            conn,
            [
                {
                    "series_key": series_key,
                    "kind": "block",
                    "key": key(tile),
                    "verdict": verdict,
                    "decider": decider,
                    "decided_at": AT,
                    "source": None,
                }
            ],
        )
    return one(conn, "SELECT max(id) FROM junk_decision")


def seen(conn, series_key, tile, identity):
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO junk_seen (series_key, kind, key, identity, first_seen, origin)
            VALUES (%s, 'block', %s, %s, %s, 'pipeline')""",
            (series_key, key(tile), identity, AT),
        )


def unsure(conn, series_key, tile):
    """Open an unsure candidate on a block key; return its id."""
    with db.transaction(conn):
        return one(
            conn,
            """INSERT INTO junk_candidate (series_key, kind, key, reason, folder, verdict, created_at)
            VALUES (%s, 'block', %s, 'r', 'f', 'unsure', %s) RETURNING id""",
            (series_key, key(tile), AT),
        )


def full(cfg):
    with db.read_only_snapshot(cfg) as conn:
        return refresh.full(refresh.read(conn, None))


def carried(cfg, state):
    """Return state carried forward by 1 tick, which must find nothing that needs a full pass."""
    with db.read_only_snapshot(cfg) as conn:
        read = refresh.read(conn, state)
    assert refresh.stale(state, read) is None, "a write through the store's own paths never needs a full pass"
    refresh.tick(state, read)
    return state


def unit(series_key, tile):
    return (series_key, "block", refresh.md5(key(tile)))


def base(conn):
    """Sightings in S of 3 keys; T and U agree S's FAR[1] unit is junk; S's own FAR[0] decision."""
    for tile in FAR:
        seen(conn, "S", tile ^ 1, "c1")
    seen(conn, "T", FAR[0], "c1")
    decide(conn, "T", FAR[1], "junk")
    decide(conn, "U", FAR[1], "junk")
    return {"own": decide(conn, "S", FAR[0], "junk", "import")}


def candidate_sql(conn, statement, cand):
    with db.transaction(conn):
        conn.execute(statement, (cand,))


def closed(conn, ids):
    ids["cand"] = unsure(conn, "S", FAR[1])
    candidate_sql(conn, "UPDATE junk_candidate SET closed_at = 'x' WHERE id = %s", ids["cand"])


def nothing(conn, ids):
    del conn, ids


# each event: (setup before the map is taken, the write after it)
EVENTS = {
    "insert": (nothing, lambda conn, _: decide(conn, "", FAR[2], "junk")),  # a global row
    "ml insert": (nothing, lambda conn, _: decide(conn, "S", FAR[2], "junk", "ml")),
    # a claude decision on an imported one's key supersedes it
    "supersede": (nothing, lambda conn, _: decide(conn, "S", FAR[0], "keep", "claude")),
    "retire": (nothing, lambda conn, ids: redecide.retire(conn, [ids["own"]], "keep", AT)),
    "restore": (
        lambda conn, ids: ids.update(act=redecide.retire(conn, [ids["own"]], "keep", AT)),
        lambda conn, ids: redecide.undo(conn, ids["act"], AT),
    ),
    "undo": (
        lambda conn, ids: ids.update(act=redecide.redecide(conn, [ids["own"]], "keep", AT)),
        lambda conn, ids: redecide.undo(conn, ids["act"], AT),
    ),
    "breaks agreement": (nothing, lambda conn, _: decide(conn, "V", FAR[1], "keep")),
    "unsure added": (nothing, lambda conn, _: unsure(conn, "S", FAR[1])),
    "unsure closed": (
        lambda conn, ids: ids.update(cand=unsure(conn, "S", FAR[1])),
        lambda conn, ids: candidate_sql(conn, "UPDATE junk_candidate SET closed_at = 'x' WHERE id = %s", ids["cand"]),
    ),
    "unsure reopened": (
        closed,
        lambda conn, ids: candidate_sql(conn, "UPDATE junk_candidate SET closed_at = NULL WHERE id = %s", ids["cand"]),
    ),
    "unsure deleted": (
        lambda conn, ids: ids.update(cand=unsure(conn, "S", FAR[1])),
        lambda conn, ids: candidate_sql(conn, "DELETE FROM junk_candidate WHERE id = %s", ids["cand"]),
    ),
    "new sighting": (nothing, lambda conn, _: seen(conn, "U", FAR[2], "c9")),
    "new identity": (nothing, lambda conn, _: seen(conn, "S", FAR[1] ^ 1, "c2")),
}


@budget(load="db", seconds=5)
@pytest.mark.parametrize("name", EVENTS)
def test_a_tick_after_each_write_equals_a_full_pass(site, name):
    cfg, conn = site
    ids = base(conn)
    setup, write = EVENTS[name]
    setup(conn, ids)
    state = full(cfg)
    before = (dict(state.answers), dict(state.identities))
    write(conn, ids)
    fresh = full(cfg)
    assert (fresh.answers, fresh.identities) != before, "the event changes what a full pass finds"
    carried(cfg, state)
    assert refresh.differences(state, fresh) == [], "the tick's answers equal a full pass's"
    assert state.identities == fresh.identities, "the tick's sightings equal a full pass's"


@budget(load="db", seconds=5)
def test_agreement_answers_carry_the_agreeing_ids(site):
    cfg, conn = site
    base(conn)
    agreeing = conn.execute("SELECT id FROM junk_decision WHERE series_key IN ('T', 'U') ORDER BY id").fetchall()
    got = full(cfg).answers[unit("S", FAR[1] ^ 1)]
    assert got == refresh.Answer(tuple(r[0] for r in agreeing), agreed=True), "an agreement's answer names its rows"


@budget(load="db", seconds=5)
def test_a_change_outside_an_act_needs_a_full_pass(site):
    cfg, conn = site
    ids = base(conn)
    redecide.retire(conn, [ids["own"]], "keep", AT)
    state = full(cfg)
    with db.transaction(conn):  # as a junk restore does: a row made active again with no act logged
        conn.execute("UPDATE junk_decision SET retired_by = NULL WHERE id = %s", (ids["own"],))
    with db.read_only_snapshot(cfg) as c:
        read = refresh.read(c, state)
    assert refresh.stale(state, read) is not None, "an active set the changes read do not explain needs a full pass"


@budget(load="db", seconds=5)
def test_agreeing_decisions_share_a_cluster_and_its_chapters(site):
    cfg, conn = site
    base(conn)
    seen(conn, "U", FAR[1], "u1")  # U's own decision decides its own sighting too
    t, u = (r[0] for r in conn.execute("SELECT id FROM junk_decision WHERE series_key IN ('T', 'U') ORDER BY id"))
    state = full(cfg)
    with db.read_only_snapshot(cfg) as c:
        active = c.execute(refresh.ACTIVE).fetchall()
    stats = refresh.stats(state, active)
    got_t, got_u = stats[unit("T", FAR[1])], stats[unit("U", FAR[1])]
    assert got_t.cluster == got_u.cluster == min(t, u), "a cluster is named by its smallest id"
    assert (got_t.chapters, got_u.chapters) == (1, 2), "each counts its own chapters"
    assert got_t.cluster_chapters == got_u.cluster_chapters == 2, "a cluster counts its members' chapters once"
    assert got_t.cluster_series == 2, "and their series"


@budget(load="pure")
@pytest.mark.parametrize(("series_key", "decider"), [("", "claude"), ("T", "ml")])
def test_a_global_or_ml_decision_with_images_is_a_twin(series_key, decider):
    def row(id_, sk, images):
        return db.row(
            id=id_,
            series_key=sk,
            kind="block",
            key=key(FAR[0]),
            verdict="junk",
            decider=decider if images else "claude",
            decided_at=AT,
            images=images,
        )

    bare = row(1, "S", None)
    twins = refresh.twins([row(2, series_key, "d2")], [bare])
    assert twins == {refresh.unit_of(bare): "d2"}, "a twin is any matching row with images, global and ml included"
