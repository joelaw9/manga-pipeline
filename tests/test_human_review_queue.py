"""The review tool's Queue tab (plan queue-review, Plan D): the list, the needs_human view, decisions and readying.

Requests go through the handler in memory (tests/test_human_review_server.py's exchange): tests open no socket.
"""

import itertools
import json
from contextlib import closing

import pytest

from manga_pipeline import config, db
from manga_pipeline.junk import candidates, review
from manga_pipeline.stages import junk as junk_stage
from scripts.human_review import junk_queue, mixed, mixed_tab, score, server

from tests.builders import AT, add_chapter, adopted, candidate, series_of
from tests.test_human_review_server import HOST, request
from tests.timing import budget

HOLD = junk_stage.HELD_CANDIDATE + "1 (block): Claude was unsure -> junk decide ID junk|keep, then retry"
TOO_LITTLE = "junk removal would leave 0 px of the 981 px strip"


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
        tab = mixed_tab.Tab(cfg, None, mixed.Runner(cfg, review_dir, refresher.current))
        app = server.App(cfg, refresher, scorer, review_dir, tab)
        yield cfg, conn, app, sid


NUMBERS = itertools.count(1)


def chapter(conn, sid, ids, reason=None):
    """Add a junk-stage chapter listing candidates ids: needs_human for reason, else waiting on them; return its id."""
    n = next(NUMBERS)
    cid = add_chapter(conn, sid, f"c{n}", "junk", number=n)
    status = "waiting" if reason is None else "needs_human"
    with db.transaction(conn):
        conn.execute(
            "UPDATE chapter SET status = %s, waiting_on = %s, last_error = %s WHERE id = %s",
            (status, "junk_decision" if reason is None else None, reason, cid),
        )
        conn.execute(
            """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at, candidates, bundles)
            VALUES (%s, %s, 'd', '{}', %s, %s, '[]')""",
            (cid, sid, AT, json.dumps(ids)),
        )
    return cid


def bundle(conn, chapter_id, ids):
    """Record 1 bundle of ids in a chapter's scan."""
    with db.transaction(conn):
        conn.execute(
            "UPDATE junk_scan SET bundles = %s WHERE chapter_id = %s",
            (json.dumps([{"ids": ids, "size": len(ids)}]), chapter_id),
        )


def unsure(conn, *ids):
    with db.transaction(conn):
        conn.execute("UPDATE junk_candidate SET verdict = 'unsure' WHERE id = ANY(%s)", (list(ids),))


def get(app, path):
    status, payload = request(app, "GET", path)
    return status, json.loads(payload)


def post(app, path, body):
    status, payload = request(app, "POST", path, body, Content_Type="application/json")
    return status, json.loads(payload)


def decide(app, items):
    return post(app, "/api/queue/decide", {"items": items})


def decisions(conn):
    """Return every decision row, by id."""
    return conn.execute("SELECT * FROM junk_decision ORDER BY id").fetchall()


def status_of(conn, chapter_id):
    return conn.execute("SELECT status, attempts FROM chapter WHERE id = %s", (chapter_id,)).fetchone()


@budget(load="db", seconds=10)
def test_the_list_is_open_rows_with_each_state_and_bundle(site):
    cfg, conn, app, sid = site
    held, stuck, offered, in_review, queued = (candidate(conn, "S", "block", n) for n in range(5))
    page = candidate(conn, "S", "page", 5)
    closed = candidate(conn, "S", "block", 6)  # no chapter waits on it: not open
    limit = cfg["junk"]["review_limit"]
    unsure(conn, held)
    with db.transaction(conn):
        conn.execute("UPDATE junk_candidate SET reviews = %s WHERE id = %s", (limit, stuck))
        conn.execute("UPDATE junk_candidate SET offered = TRUE WHERE id = %s", (offered,))
        conn.execute("UPDATE junk_candidate SET review_id = 'r', review_open = 1 WHERE id = %s", (in_review,))
    ids = [held, stuck, offered, in_review, queued, page]
    ch = chapter(conn, sid, ids)
    bundle(conn, ch, [in_review, queued])
    status, data = get(app, "/api/queue")
    with db.read_only_snapshot(cfg) as snap:
        want = [r["id"] for r in candidates.open_rows(snap)]
    assert status == 200, "the queue is served"
    assert [c["id"] for c in data["items"]] == want, "the list is open_rows, in its order"
    assert closed not in want, "a candidate no chapter waits on is not listed"
    states = {c["id"]: c["state"] for c in data["items"]}
    assert states == {
        held: "held",
        stuck: "held",
        offered: "offered",
        in_review: "review",
        queued: "queued",
        page: "queued",
    }, "held (unsure or stuck), offered, in Claude's review, else queued"
    by_id = {c["id"]: c for c in data["items"]}
    assert by_id[queued]["bundle"] == sorted([in_review, queued]), "a bundled candidate carries its bundle"
    assert by_id[held]["bundle"] == [], "an unbundled candidate has none"
    assert by_id[held]["chapters"] == [ch], "the chapters waiting on it"
    assert by_id[held]["spans"] == f"junk cut --spans {held}", "a block shows the span command"
    assert by_id[page]["spans"] is None, "a page has no span command"
    assert by_id[held]["ml"] is None, "no stored prediction: none shown"


@budget(load="db", seconds=10)
def test_the_needs_human_view_lists_held_chapters_with_candidates_and_others_with_their_reason(site):
    _, conn, app, sid = site
    a, b, stale = (candidate(conn, "S", "block", n) for n in range(3))
    unsure(conn, a)
    held = chapter(conn, sid, [a, b], HOLD)
    other = chapter(conn, sid, [stale], TOO_LITTLE)
    _, data = get(app, "/api/queue")
    by_id = {c["id"]: c for c in data["chapters"]}
    assert set(by_id) == {held, other}, "every junk-stage needs_human chapter"
    got = (by_id[held]["candidate_hold"], by_id[held]["open"])
    assert got == (True, [a, b]), "a candidate hold lists its open ones"
    assert by_id[held]["ready"] is False, "a candidate hold with open candidates shows no Ready"
    assert TOO_LITTLE in by_id[other]["what"], "another hold shows its reason"
    assert (by_id[other]["candidate_hold"], by_id[other]["open"]) == (False, []), "its stale candidates are not shown"
    assert by_id[other]["fix"].startswith(f"retry {other}"), "and its fix"


@budget(load="db", seconds=10)
def test_a_decision_is_junk_decide_s_as_a_person_with_the_bundle_mark_and_the_reviewed_tag(site):
    _, conn, app, sid = site
    a, b = candidate(conn, "S", "block", 0), candidate(conn, "S", "block", 1)
    bundle(conn, chapter(conn, sid, [a, b]), [a, b])
    status, out = decide(app, [[a, "junk"]])
    (row,) = decisions(conn)
    assert (status, out["decided"]) == (200, [a]), "decided"
    got = (row["verdict"], row["decider"], row["source"], row["images"], row["bundle"], row["series_key"])
    assert got == ("junk", "human", f"candidate {a}", "f0", True, "S"), "a human decision as junk decide writes it"
    assert row["tags"] == ["reviewed"], "the row written is tagged reviewed"
    assert out["warning"] is None, "no tagging failure"


@budget(load="db", seconds=10)
def test_mixed_verdicts_go_through_decide_batch(site):
    _, conn, app, sid = site
    a, b = candidate(conn, "S", "block", 0), candidate(conn, "S", "block", 1)
    chapter(conn, sid, [a, b])
    status, _ = decide(app, [[a, "junk"], [b, "keep"]])
    got = {r["source"]: (r["verdict"], r["tags"]) for r in decisions(conn)}
    assert status == 200, "decided"
    assert got == {
        f"candidate {a}": ("junk", ["reviewed"]),
        f"candidate {b}": ("keep", ["reviewed"]),
    }, "each its verdict, tagged"


@budget(load="db", seconds=10)
def test_a_decision_frees_only_the_chapters_it_frees(site):
    _, conn, app, sid = site
    a, b = candidate(conn, "S", "block", 0), candidate(conn, "S", "block", 1)
    unsure(conn, a, b)
    alone = chapter(conn, sid, [a], HOLD)
    still = chapter(conn, sid, [a, b], HOLD)
    too_little = chapter(conn, sid, [a], TOO_LITTLE)
    with db.transaction(conn):
        conn.execute("UPDATE chapter SET attempts = 2 WHERE id = %s", (alone,))
    status, out = decide(app, [[a, "keep"]])
    assert (status, out["ready"]) == (200, [alone]), "only the chapter held by that 1 candidate"
    assert tuple(status_of(conn, alone)) == ("ready", 0), "ready again, attempts 0"
    assert status_of(conn, still)["status"] == "needs_human", "another open held candidate still holds it"
    assert status_of(conn, too_little)["status"] == "needs_human", "a chapter held for another reason is never readied"
    _, out = decide(app, [[b, "junk"]])
    assert out["ready"] == [still], "freed once its last held candidate is decided"
    assert status_of(conn, too_little)["status"] == "needs_human", "still not, though its stale list holds them"


@budget(load="db", seconds=10)
def test_a_candidate_closed_since_the_list_is_refused_and_nothing_written(site):
    _, conn, app, sid = site
    a, b = candidate(conn, "S", "block", 0), candidate(conn, "S", "block", 1)
    chapter(conn, sid, [a, b])
    get(app, "/api/queue")
    review.decide(conn, [a], "keep", None, AT)  # decided from the CLI meanwhile
    before = len(decisions(conn))
    status, out = decide(app, [[a, "junk"]])
    assert status == 409, "refused"
    assert f"junk candidate {a} is not open" in out["error"], "naming why"
    status, _ = decide(app, [[b, "junk"], [a, "keep"]])
    assert status == 409, "a batch with 1 refused id is refused"
    assert len(decisions(conn)) == before, "nothing written"


@budget(load="db", seconds=10)
def test_a_candidate_in_claude_s_open_review_is_decided(site):
    _, conn, app, sid = site
    a = candidate(conn, "S", "block", 0)
    with db.transaction(conn):
        conn.execute("UPDATE junk_candidate SET review_id = 'r', review_open = 1 WHERE id = %s", (a,))
    chapter(conn, sid, [a])
    status, _ = decide(app, [[a, "junk"]])
    assert status == 200, "decidable (D1)"
    assert decisions(conn)[0]["decider"] == "human", "as a person"


@budget(load="db", seconds=10)
@pytest.mark.parametrize(
    "items", [[], [[1, "unsure"]], [["1", "junk"]], [[1]], "x"], ids=["empty", "unsure", "str id", "short", "no list"]
)
def test_a_bad_decision_body_is_refused(site, items):
    _, conn, app, _ = site
    status, _ = decide(app, items)
    assert status == 400, "a bad body"
    assert decisions(conn) == [], "nothing written"


@budget(load="db", seconds=10)
def test_ready_readies_a_freed_candidate_hold_only(site):
    _, conn, app, sid = site
    a, b = candidate(conn, "S", "block", 0), candidate(conn, "S", "block", 1)
    unsure(conn, a)
    held = chapter(conn, sid, [a], HOLD)
    other = chapter(conn, sid, [b], TOO_LITTLE)
    assert post(app, "/api/queue/ready", {"chapter": held})[0] == 409, "its held candidate is still open"
    review.decide(conn, [a], "keep", None, AT)  # decided from the CLI: the chapter stays needs_human
    _, data = get(app, "/api/queue")
    assert {c["id"]: c["ready"] for c in data["chapters"]}[held] is True, "no listed candidate open: Ready shown"
    status, out = post(app, "/api/queue/ready", {"chapter": held})
    assert (status, out["ready"]) == (200, [held]), "readied"
    assert status_of(conn, held)["status"] == "ready", "ready again"
    status, out = post(app, "/api/queue/ready", {"chapter": other})
    assert status == 409, "a chapter held for another reason is refused"
    assert "not freed" in out["error"], "saying so"


@budget(load="db", seconds=10)
def test_stale_code_refuses_a_decision(site, monkeypatch):
    _, conn, app, sid = site
    a = candidate(conn, "S", "block", 0)
    chapter(conn, sid, [a])
    monkeypatch.setattr(app.refresher, "current", lambda _conn: False)
    assert decide(app, [[a, "junk"]])[0] == 503, "the server stops for new code"
    assert decisions(conn) == [], "nothing written"


@budget(load="db", seconds=10)
def test_images_are_served_by_candidate_id_and_a_missing_folder_is_404(site):
    cfg, conn, app, sid = site
    a, b = candidate(conn, "S", "block", 0), candidate(conn, "S", "block", 1)
    chapter(conn, sid, [a, b])
    folder = config.abs_path(cfg["paths"]["candidates"]) / "f0"
    folder.mkdir()
    (folder / "unit.png").write_bytes(b"png")
    assert request(app, "GET", f"/api/queue/image/{a}/unit") == (200, b"png"), "its row's folder"
    assert request(app, "GET", f"/api/queue/image/{a}/context")[0] == 404, "a missing image"
    assert request(app, "GET", f"/api/queue/image/{b}/unit")[0] == 404, "a missing folder"
    assert request(app, "GET", "/api/queue/image/999999/unit")[0] == 404, "no such candidate"
    assert request(app, "GET", "/api/queue/image/x/unit")[0] == 404, "no candidate id"


@budget(load="db", seconds=10)
def test_freed_judges_the_rule_in_the_caller_s_transaction(site):
    cfg, conn, _, sid = site
    a = candidate(conn, "S", "block", 0)
    with db.transaction(conn):
        conn.execute("UPDATE junk_candidate SET reviews = %s WHERE id = %s", (cfg["junk"]["review_limit"], a))
    held = chapter(conn, sid, [a], HOLD)
    with db.transaction(conn):
        assert junk_queue.freed(conn, [held], cfg["junk"]["review_limit"]) == [], "a stuck candidate holds it"
    review.decide(conn, [a], "junk", None, AT)
    with db.transaction(conn):
        assert junk_queue.freed(conn, [held], cfg["junk"]["review_limit"]) == [held], "freed once it is decided"


@budget(load="db", seconds=10)
def test_ready_is_shown_once_none_it_lists_is_open_and_runs_the_held_only_rule(site):
    _, conn, app, sid = site
    a, b = candidate(conn, "S", "block", 0), candidate(conn, "S", "block", 1)
    unsure(conn, a)
    held = chapter(conn, sid, [a, b], HOLD)
    review.decide(conn, [a], "keep", None, AT)  # its held candidate decided from the CLI; b stays queued
    _, data = get(app, "/api/queue")
    (shown,) = data["chapters"]
    assert (shown["open"], shown["ready"]) == ([b], False), "an open candidate it lists: no Ready shown (the plan's)"
    assert post(app, "/api/queue/ready", {"chapter": held})[0] == 200, "Ready's rule: no held candidate open (D2)"


@budget(load="db", seconds=10)
def test_a_stored_prediction_for_the_configured_model_is_shown(site):
    cfg, conn, _, sid = site
    a, b = candidate(conn, "S", "block", 0), candidate(conn, "S", "block", 1)
    chapter(conn, sid, [a, b])
    with db.transaction(conn):
        for model, prob in (("m1", 0.91), ("m0", 0.2)):
            conn.execute(
                """INSERT INTO junk_ml_prediction (series_key, kind, key, model_id, prob, verdict, outcome, chapter,
                    predicted_at) SELECT series_key, kind, key, %s, %s, 'junk', 'shadow', 1, %s
                FROM junk_candidate WHERE id = %s""",
                (model, prob, AT, a),
            )
    with db.read_only_snapshot(cfg) as snap:
        got = {
            c["id"]: c["ml"]
            for c in junk_queue.listing(cfg | {"junk": cfg["junk"] | {"ml_model": "m1"}}, snap)["items"]
        }
    assert got == {a: {"prob": 0.91, "verdict": "junk", "outcome": "shadow"}, b: None}, "junk.ml_model's row only"
