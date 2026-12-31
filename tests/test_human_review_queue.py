"""The review tool's Queue tab over the `question`, `scan`, `decision` tables."""

import itertools
import json
from contextlib import closing

import pytest

from manga_pipeline import db
from manga_pipeline.junk import decision_store, question_store
from scripts.human_review import junk_queue, score, server

from tests.builders import AT, add_chapter, adopted, series_of
from tests.test_human_review_server import HOST, request
from tests.timing import budget

HOLD = junk_queue.HELD_QUESTION + "1 marked unsure"
NUMBERS = itertools.count(1)


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(server.Handler, "hosts", frozenset({HOST}), raising=False)
    monkeypatch.setattr(server.Handler, "token", None, raising=False)
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = series_of(conn, "S", "strip")
        refresher = server.Refresher(cfg, lambda: None)
        review_dir = server.check_folder(cfg)
        review_dir.mkdir()
        scorer = score.Scorer(cfg, review_dir, lambda: refresher.result.twins)
        app = server.App(cfg, refresher, scorer, review_dir, None)
        yield cfg, conn, app, sid


def _question(conn, series_key, tile, *, unit_kind="block", flags=(False, False, 0, 0)):
    unsure, offered, reviews, review_open = flags
    sig = f"{tile:016x}|0.7"
    meta = json.dumps({"unit_kind": unit_kind, "found_by": None, "extra_keys": [], "spot_reps": []})
    with db.transaction(conn):
        row = db.one_row(
            conn,
            """INSERT INTO question
                (series_key, key_kind, key_value, unsure, offered, reasons, folder, created_at, reviews, review_open,
                 review_id, meta)
            VALUES (%s, 'signature', %s, %s, %s, '["recurs"]', %s, %s, %s, %s, %s, %s)
            RETURNING id""",
            (
                series_key,
                sig,
                unsure,
                offered,
                f"q-{tile:x}",
                AT,
                reviews,
                review_open,
                "rev-1" if review_open else None,
                meta,
            ),
        )
        return int(row[0])


def _chapter(conn, sid, qids, reason=None):
    n = next(NUMBERS)
    cid = add_chapter(conn, sid, f"c{n}", "junk", number=n)
    status = "waiting" if reason is None else "needs_human"
    with db.transaction(conn):
        conn.execute(
            "UPDATE chapter SET status = %s, waiting_on = %s, last_error = %s WHERE id = %s",
            (status, "junk_decision" if reason is None else None, reason, cid),
        )
        conn.execute(
            """INSERT INTO scan
                (chapter_id, series_id, series_key, layout, content_digest, segment_version, scanned_at, questions,
                 document)
            VALUES (%s, %s, 'S', 'strip', 'd', 3, %s, %s, '{}')""",
            (cid, sid, AT, json.dumps(qids)),
        )
    return cid


def _get(app, path):
    status, payload = request(app, "GET", path)
    return status, json.loads(payload)


def _post(app, path, body):
    status, payload = request(app, "POST", path, body, Content_Type="application/json")
    return status, json.loads(payload)


@budget(load="db", seconds=10)
def test_queue_list_returns_open_rows_with_states_and_seams_hint(site):
    cfg, conn, app, sid = site
    limit = cfg["junk"]["review_limit"]
    held = _question(conn, "S", 1, flags=(True, False, 0, 0))
    stuck = _question(conn, "S", 2, flags=(False, False, limit, 0))
    offered = _question(conn, "S", 3, flags=(False, True, 0, 0))
    in_review = _question(conn, "S", 4, flags=(False, False, 0, 1))
    queued = _question(conn, "S", 5)
    closed = _question(conn, "S", 6)  # no chapter waits on it
    _chapter(conn, sid, [held, stuck, offered, in_review, queued])

    status, data = _get(app, "/api/queue")
    with db.read_only_snapshot(cfg) as snap:
        want = [r.id for r in question_store.open_rows(snap)]
    assert status == 200
    assert [c["id"] for c in data["items"]] == want
    assert closed not in want
    states = {c["id"]: c["state"] for c in data["items"]}
    assert states == {held: "held", stuck: "held", offered: "offered", in_review: "review", queued: "queued"}
    assert all(c["seams"] == f"junk seams {c['id']}" for c in data["items"])
    assert data["subjects"] == list(decision_store.SUBJECTS)
    assert data["origins"] == list(decision_store.ORIGINS)
    assert data["tags"] == list(decision_store.FEEDBACK_TAGS)


@budget(load="db", seconds=10)
def test_queue_decide_supports_natures_labels_tags_reviewed_and_readies_chapter(site):
    _cfg, conn, app, sid = site
    q1 = _question(conn, "S", 0x1111111111111111, flags=(True, False, 0, 0))
    q2 = _question(conn, "S", 0x2222222222222222, flags=(True, False, 0, 0))
    ch = _chapter(conn, sid, [q1, q2], reason=HOLD)

    status, out = _post(
        app,
        "/api/apply",
        {
            "queue": [
                {"id": q1, "verdict": "junk", "subject": "credit", "origin": "scanlator", "tags": ["hard", "bad-text"]},
                {"id": q2, "verdict": "contains junk", "subject": None, "origin": None, "tags": []},
            ]
        },
    )
    assert status == 200, out
    q_out = out["queue"]
    assert q_out["results"] == [{"id": q1, "ok": True}, {"id": q2, "ok": True}]
    assert q_out["ready"] == [ch]
    assert q_out["warning"] is None
    assert q_out["ready_error"] is None

    ids = [int(r[0]) for r in conn.execute("SELECT id FROM decision ORDER BY id").fetchall()]
    assert len(ids) == 2
    d1 = decision_store.get(conn, ids[0])
    d2 = decision_store.get(conn, ids[1])
    assert d1 is not None
    assert (d1.nature, d1.subject, d1.origin) == ("junk", "credit", "scanlator")
    assert d1.tags == ("bad-text", "hard", "reviewed")
    assert d2 is not None
    assert d2.nature == "contains junk"
    assert decision_store.REVIEWED in d2.tags

    st, att = conn.execute("SELECT status, attempts FROM chapter WHERE id = %s", (ch,)).fetchone()
    assert st == "ready"
    assert att == 0


@budget(load="db", seconds=10)
def test_apply_queue_filters_closed_and_refuses_intra_batch_conflict(site):
    _cfg, conn, app, sid = site
    q_closed = _question(conn, "S", 0x5555555555555555, flags=(True, False, 0, 0))
    q_open = _question(conn, "S", 0x6666666666666666, flags=(True, False, 0, 0))
    _chapter(conn, sid, [q_closed, q_open], reason=HOLD)
    with db.transaction(conn):
        conn.execute("UPDATE question SET closed_at = %s WHERE id = %s", (AT, q_closed))

    status, out = _post(
        app,
        "/api/apply",
        {
            "queue": [
                {"id": q_closed, "verdict": "content"},
                {"id": q_open, "verdict": "junk", "tags": ["hard"]},
            ]
        },
    )
    assert status == 200
    by_id = {r["id"]: r for r in out["queue"]["results"]}
    assert by_id[q_closed]["ok"] is False
    assert "not open" in by_id[q_closed]["error"]
    assert by_id[q_open]["ok"] is True

    # Conflicting verdicts on matching questions in the same batch fail both without writing.
    q_a = _question(conn, "S", 0x7777777777777770, flags=(True, False, 0, 0))
    q_b = _question(conn, "S", 0x7777777777777771, flags=(True, False, 0, 0))
    _chapter(conn, sid, [q_a, q_b], reason=HOLD)
    status, out = _post(
        app,
        "/api/apply",
        {"queue": [{"id": q_a, "verdict": "junk"}, {"id": q_b, "verdict": "content"}]},
    )
    assert status == 200
    assert all(not r["ok"] and "conflicts" in r["error"] for r in out["queue"]["results"])
    assert conn.execute("SELECT count(*) FROM decision").fetchone()[0] == 1


@budget(load="db", seconds=10)
def test_queue_ready_refuses_when_held_question_still_open_and_succeeds_after_decide(site):
    _cfg, conn, app, sid = site
    q1 = _question(conn, "S", 0x3333333333333333, flags=(True, False, 0, 0))
    ch = _chapter(conn, sid, [q1], reason=HOLD)

    status, _ = _post(app, "/api/queue/ready", {"chapter": ch})
    assert status == 409

    status, _ = _post(app, "/api/apply", {"queue": [{"id": q1, "verdict": "content"}]})
    assert status == 200
    assert conn.execute("SELECT status FROM chapter WHERE id = %s", (ch,)).fetchone()[0] == "ready"


@budget(load="db", seconds=10)
def test_queue_recognizes_and_readies_d18_offer_conflict_holds(site):
    _cfg, conn, app, sid = site
    q1 = _question(conn, "S", 0x4444444444444444, flags=(True, True, 0, 0))
    ch = _chapter(conn, sid, [q1], reason="offer 1 (page 0) conflicts with content decision 2 (D18)")
    status, data = _get(app, "/api/queue")
    assert status == 200
    (hc,) = [c for c in data["chapters"] if c["id"] == ch]
    assert hc["candidate_hold"] is True
    assert hc["open"] == [q1]
    assert hc["ready"] is False

    status, _ = _post(app, "/api/queue/ready", {"chapter": ch})
    assert status == 409

    status, out = _post(app, "/api/apply", {"queue": [{"id": q1, "verdict": "junk"}]})
    assert status == 200
    assert out["queue"]["ready"] == [ch]
    assert conn.execute("SELECT status FROM chapter WHERE id = %s", (ch,)).fetchone()[0] == "ready"


@budget(load="db", seconds=10)
def test_queue_list_joins_stored_ml_prediction_for_configured_model(site):
    cfg, conn, app, sid = site
    q1 = _question(conn, "S", 0x1234567890ABCDEF)
    q2 = _question(conn, "S", 0x1234567890ABCDE0)
    _chapter(conn, sid, [q1, q2])
    sig1 = f"{0x1234567890ABCDEF:016x}|0.7"
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO ml_prediction
                (series_key, key_kind, key_value, model_id, prob, nature, outcome, chapter, predicted_at)
            VALUES ('S', 'signature', %s, 'clip_q', 0.992, 'junk', 'shadow', 1, %s),
                   ('S', 'signature', %s, 'other_model', 0.01, 'content', 'audit', 1, %s)""",
            (sig1, AT, f"{0x1234567890ABCDE0:016x}|0.7", AT),
        )
    # Disabled ml_model -> ml is None.
    status, data = _get(app, "/api/queue")
    assert status == 200
    assert all(c["ml"] is None for c in data["items"])

    # Configured ml_model -> joins matching model only.
    cfg["junk"]["ml_model"] = "clip_q"
    status, data = _get(app, "/api/queue")
    assert status == 200
    by_id = {c["id"]: c["ml"] for c in data["items"]}
    assert by_id[q1] == {"prob": 0.992, "verdict": "junk", "outcome": "shadow"}
    assert by_id[q2] is None


@budget(load="db", seconds=10)
def test_queue_listing_ready_matches_freed_when_only_non_held_question_open(site):
    """`listing()` marks a held chapter `ready: True` when only non-held open questions remain."""
    _cfg, conn, app, sid = site
    q_queued = _question(conn, "S", 0x9999999999999999, flags=(False, False, 0, 0))
    ch = _chapter(conn, sid, [q_queued], reason=HOLD)
    status, data = _get(app, "/api/queue")
    assert status == 200
    (hc,) = [c for c in data["chapters"] if c["id"] == ch]
    assert hc["open"] == [q_queued]
    assert hc["ready"] is True
    r_st, r_out = _post(app, "/api/queue/ready", {"chapter": ch})
    assert (r_st, r_out["ready"]) == (200, [ch])
