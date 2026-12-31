"""The review tool's server over the junk tables (`decision`, `decision_key`, `act`, `act_row`, `sighting`).

Requests go through the handler in memory: tests open no socket.
"""

import concurrent.futures
import io
import ipaddress
import json
import threading
from contextlib import closing
from http.client import parse_headers
from typing import cast

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import config, db, fleet, settings
from manga_pipeline.junk import badges, decision_store, ocr, question_store, redecide
from scripts.human_review import batch_apply, marks, recover, reviewed, score, server, translate

from tests.builders import add_series, adopted, one
from tests.timing import budget

AT = "2026-11-25T00:00:00+00:00"
KEY = "0f0f0f0f0f0f0f0f|0.7"
TWIN = "0f0f0f0f0f0f0f0e|0.7"
PORT = 8765
HOST = f"127.0.0.1:{PORT}"
TOKEN = "t" * server.TOKEN_MIN
LAN = ipaddress.IPv4Address("192.0.2.1")
LOOPBACK = ipaddress.IPv4Address(server.HOST)


def decide(conn, series_key, key, nature, *, images=None):
    with db.transaction(conn):
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature=nature,
                determiner="claude",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", key),),
                images=images,
            ),
        )
        assert res.decision_id is not None
        return res.decision_id


def decide_ml(conn, series_key, key, nature):
    with db.transaction(conn):
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature=nature,
                determiner="ml",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", key),),
            ),
        )
        assert res.decision_id is not None
        return res.decision_id


def _qinfo(text="scan by x", reasons=("credit",)):
    return {
        "series": "S",
        "unit_kind": "block",
        "ground": "own",
        "zone": "tail",
        "reasons": list(reasons),
        "text": text,
        "wording": None,
        "unit_height": None,
        "chapters": 1,
        "position": {"chapter": 1, "page": 0, "rows": [0, 100], "box": None},
        "removed": [],
        "cited": [],
    }


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(server.Handler, "hosts", frozenset({HOST}), raising=False)
    monkeypatch.setattr(server.Handler, "token", None, raising=False)
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        for name in ("S", "T", "U"):
            series = add_series(conn, name)
            with db.transaction(conn):
                conn.execute("UPDATE series SET folder = %s WHERE id = %s", (f"/lib/{name}", series))
        decide(conn, "S", KEY, "junk", images="d1")
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO sighting (series_key, identity, key_kind, key_value)
                VALUES ('S', 'c1', 'signature', %s)""",
                (KEY,),
            )
        folder = config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED / "d1"
        folder.mkdir(parents=True)
        (folder / "unit.png").write_bytes(b"png")
        (folder / "info.json").write_text(json.dumps(_qinfo()), encoding="utf-8")
        stopped: list[bool] = []
        refresher = server.Refresher(cfg, lambda: stopped.append(True))
        review_dir = server.check_folder(cfg)
        review_dir.mkdir()
        scorer = score.Scorer(cfg, review_dir, lambda: refresher.result.twins)
        app = server.App(cfg, refresher, scorer, review_dir, None)
        yield cfg, conn, app, stopped


def request(app, method, path, body=None, **headers):
    """Send 1 request through the handler; return (status, body bytes)."""
    status, _, payload = exchange(app, method, path, body, **headers)
    return status, payload


def exchange(app, method, path, body=None, **headers):
    """Send 1 request through the handler; return (status, response headers, body bytes)."""
    handler = server.Handler.__new__(server.Handler)
    server.Handler.app = app
    raw = b"" if body is None else json.dumps(body).encode()
    lines = {"Host": HOST, "Content-Length": str(len(raw))} | {k.replace("_", "-"): v for k, v in headers.items()}
    handler.headers = parse_headers(io.BytesIO("".join(f"{k}: {v}\r\n" for k, v in lines.items()).encode() + b"\r\n"))
    handler.path, handler.command, handler.request_version = path, method, "HTTP/1.1"
    handler.requestline, handler.client_address = f"{method} {path} HTTP/1.1", ("127.0.0.1", 1)
    handler.rfile, handler.wfile = io.BytesIO(raw), io.BytesIO()
    getattr(handler, f"do_{method}")()
    head, _, payload = handler.wfile.getvalue().partition(b"\r\n\r\n")
    status_line, _, fields = head.partition(b"\r\n")
    return int(status_line.split(b" ")[1]), parse_headers(io.BytesIO(fields + b"\r\n\r\n")), payload


def api(app, path):
    status, payload = request(app, "GET", path)
    return status, json.loads(payload)


def post_to(app, path, body):
    status, payload = request(app, "POST", path, body, Content_Type="application/json")
    return status, json.loads(payload)


def apply(app, body):
    return post_to(app, "/api/apply", body)


def tags(conn):
    return dict(conn.execute("SELECT series_key, tags FROM decision WHERE active").fetchall())


@budget(load="db", seconds=10)
def test_dataset_and_refresh_fill_counts_text_and_metadata(site):
    _, conn, app, _ = site
    status, data = api(app, "/api/dataset")
    (item,) = data["items"]
    assert status == 200
    assert data["database_id"] == db.database_id(conn)
    assert item["p"] is True
    assert "tc" not in item
    assert item["img"] == "own"
    assert item["ml"]["status"] == "pending"
    assert data["ml_meta"]["off"] is True
    assert data["subjects"] == list(decision_store.SUBJECTS)
    assert data["origins"] == list(decision_store.ORIGINS)
    assert data["tags"] == list(decision_store.TAGS)
    app.refresher.once()
    _, data = api(app, "/api/dataset")
    (item,) = data["items"]
    assert (item["p"], item["tc"], item["t"]) == (False, 1, "scan by x")


@budget(load="db", seconds=10)
def test_item_and_image_served_by_unit(site):
    _, _, app, _ = site
    _, data = api(app, "/api/dataset")
    uid = data["items"][0]["u"]
    status, item = api(app, f"/api/item/{uid}")
    assert status == 200
    assert [r["nature"] for r in item["rows"]] == ["junk"]
    assert item["info"]["reason"] == "credit"
    assert request(app, "GET", f"/api/image/{uid}/unit") == (200, b"png")
    assert request(app, "GET", f"/api/image/{uid}/context")[0] == 404
    assert request(app, "GET", "/api/item/nope")[0] == 404


@budget(load="db", seconds=10)
def test_ok_later_clear_marks_and_stale_refusal(site):
    cfg, conn, app, _ = site
    _, data = api(app, "/api/dataset")
    uid, did = data["items"][0]["u"], data["items"][0]["id"]
    status, got = apply(app, {"marks": [{"unit": uid, "decision_id": did, "mark": "ok", "note": "n"}]})
    assert (status, got["marks"]["results"]) == (200, [{"unit": uid, "decision_id": did, "ok": True}])
    assert tags(conn) == {"S": ["reviewed"]}
    status, got = apply(app, {"marks": [{"unit": uid, "decision_id": did, "mark": "later", "note": "look again"}]})
    assert (status, got["marks"]["results"][0]["ok"]) == (200, True)
    mark = marks.read(server.check_folder(cfg) / marks.FILE)[uid]
    assert (mark["mark"], mark["verdict"], mark["decider"], mark["note"]) == ("later", "junk", "claude", "look again")
    status, got = apply(app, {"marks": [{"unit": uid, "decision_id": did, "mark": "clear", "note": ""}]})
    assert (status, got["marks"]["results"][0]["ok"]) == (200, True)
    assert marks.read(server.check_folder(cfg) / marks.FILE) == {}
    assert tags(conn) == {"S": []}

    status, got = apply(app, {"marks": [{"unit": "x", "decision_id": did, "mark": "ok", "note": ""}]})
    assert status == 200
    assert got["marks"]["results"][0]["ok"] is False
    assert "changed since" in got["marks"]["results"][0]["error"]

    redecide.redecide(conn, [did], "content", AT)
    status, got = apply(app, {"marks": [{"unit": uid, "decision_id": did, "mark": "ok", "note": ""}]})
    assert status == 200
    assert got["marks"]["results"][0]["ok"] is False
    assert "changed since" in got["marks"]["results"][0]["error"]


@budget(load="db", seconds=10)
def test_acts_flip_retire_no_train_labels_tags_and_undo(site):
    _, conn, app, _ = site
    _, data = api(app, "/api/dataset")
    did = data["items"][0]["id"]

    # labels + tags in 1 apply
    status, got = apply(
        app,
        {
            "acts": [
                {
                    "id": did,
                    "labels": {"subject": "story", "origin": "publisher"},
                    "tags": ["hard"],
                }
            ]
        },
    )
    assert (status, got["acts"]["results"]) == (200, [{"id": did, "ok": True}])
    (item,) = api(app, "/api/dataset")[1]["items"]
    assert (item["sb"], item["or"], item["sd"]) == ("story", "publisher", True)
    row = decision_store.get(conn, did)
    assert row is not None
    assert row.tags == ("hard",)

    # no-train & undo via /api/undo
    status, nt = apply(app, {"acts": [{"id": did, "no_train": True}]})
    assert status == 200
    nt_act = nt["acts"]["created"][0]["act"]
    new_id = decision_store.act_rows(conn, nt_act, "wrote")[0]
    nt_row = decision_store.get(conn, new_id)
    assert nt_row is not None
    assert decision_store.NO_TRAIN in nt_row.tags
    assert decision_store.REVIEWED in nt_row.tags

    status, undid = post_to(app, "/api/undo", {"act": nt_act})
    assert status == 200
    assert undid["did"] == f"undid act {nt_act}"
    restored = decision_store.get(conn, did)
    assert restored is not None
    assert restored.active

    # flip -> contains junk
    status, fl = apply(app, {"acts": [{"id": did, "flip": "contains junk"}]})
    assert status == 200
    fl_id = decision_store.act_rows(conn, fl["acts"]["created"][0]["act"], "wrote")[0]
    fl_row = decision_store.get(conn, fl_id)
    assert fl_row is not None
    assert fl_row.nature == "contains junk"

    # retire
    status, rt = apply(app, {"acts": [{"id": fl_id, "retire": True}]})
    assert status == 200
    rt_row = decision_store.get(conn, fl_id)
    assert rt_row is not None
    assert rt_row.retired_by == rt["acts"]["created"][0]["act"]


@budget(load="db", seconds=10)
def test_cross_site_access_and_stale_fleet_guard(site):
    cfg, conn, app, stopped = site
    assert request(app, "GET", "/api/dataset", Sec_Fetch_Site="cross-site")[0] == 403
    assert request(app, "GET", "/api/dataset", Host="evil.example:8765")[0] == 403
    assert request(app, "POST", "/api/apply", {"marks": []}, Content_Type="text/plain")[0] == 403
    cfg_bad = cast(
        "config.Config",
        {**cfg, "paths": {**cfg["paths"], "review": str(config.abs_path(cfg["paths"]["candidates"]) / "r")}},
    )
    with pytest.raises(server.RefusedError, match=r"paths\.candidates"):
        server.check_folder(cfg_bad)
    with db.transaction(conn):
        fleet.store(conn, cfg, built={"program": "newer"})
    app.refresher.once()
    assert (app.refresher.stale, stopped) == (True, [True])


@budget(load="db", seconds=10)
def test_a_setting_changed_during_the_start_refuses_it(site):
    cfg, conn, _, _ = site
    settings.change(conn, cfg, {"export.rewrites_open": 1})
    with pytest.raises(server.RefusedError, match="setting changed"):
        server.Refresher(cfg, lambda: None)


@budget(load="db", seconds=10)
@pytest.mark.parametrize("by", ["refresh", "act"])
def test_a_changed_shared_setting_stops_the_tool(site, by):
    cfg, conn, app, stopped = site
    app.refresher.once()
    assert app.refresher.current(conn), "nothing changed"
    settings.change(conn, cfg, {"export.rewrites_open": 1})
    if by == "refresh":
        app.refresher.once()
    else:
        _, data = api(app, "/api/dataset")
        uid, did = data["items"][0]["u"], data["items"][0]["id"]
        status, _ = apply(app, {"marks": [{"unit": uid, "decision_id": did, "mark": "ok", "note": ""}]})
        assert status == 503
    assert (app.refresher.stale, stopped) == (True, [True]), "systemd starts it again with the new settings"


@budget(load="db", seconds=10)
def test_translations_and_twin_images_and_units_endpoint(site, monkeypatch):
    cfg, conn, app, _ = site
    unit_png = config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED / "d1" / "unit.png"
    Image.new("RGB", (8, 8), "white").save(unit_png)
    monkeypatch.setattr(ocr, "lines", lambda _im, _device: [])
    monkeypatch.setattr(translate, "to_english", lambda _text: ("EN", "ko"))

    twin_id = decide(conn, "T", TWIN, "junk")
    app.refresher.once()
    _, data = api(app, "/api/dataset")
    twin = next(i for i in data["items"] if i["id"] == twin_id)
    assert (twin["img"], twin["t"]) == ("twin", "scan by x")
    assert request(app, "GET", f"/api/image/{twin['u']}/unit")[0] == 200

    status, resolved = post_to(app, "/api/units", {"ids": [twin_id, 999999]})
    assert status == 200
    assert resolved["units"][str(twin_id)] == twin["u"]
    assert resolved["missing"] == [999999]

    uid = data["items"][0]["u"]
    status, tr = post_to(app, "/api/translate", {"unit": uid})
    assert (status, tr["korean"], tr["text_source"]) == (200, "scan by x", "ocr_notes")
    assert post_to(app, "/api/translate", {"unit": "nope"})[0] == 404


@budget(load="db", seconds=10)
def test_ok_tags_rest_without_schema_step(site, monkeypatch):
    _, conn, app, _ = site
    decide(conn, "T", TWIN, "junk")
    _, data = api(app, "/api/dataset")
    units = {i["u"]: i["id"] for i in data["items"]}
    with db.transaction(conn):
        reviewed.set_reviewed(conn, [units[data["items"][0]["u"]]], on=True)

    def refused(_conn):
        msg = "the server applies no schema step"
        raise AssertionError(msg)

    monkeypatch.setattr(db, "apply_steps", refused)
    status, got = apply(
        app, {"marks": [{"unit": u, "decision_id": d, "mark": "ok", "note": ""} for u, d in units.items()]}
    )
    assert status == 200
    assert all(r["ok"] for r in got["marks"]["results"])


@budget(load="db", seconds=10)
def test_old_ok_marks_refused_in_marks_json(site):
    cfg, _, _, _ = site
    review_dir = server.check_folder(cfg)
    mark = {"mark": "ok", "verdict": "junk", "decider": "claude", "at": AT, "note": ""}
    (review_dir / marks.FILE).write_text(json.dumps({"u1": mark}), encoding="utf-8")
    with pytest.raises(marks.MarksError):
        marks.read(review_dir / marks.FILE)


@budget(load="db", seconds=10)
def test_check_access_rules(site):
    cfg, _, _, _ = site
    assert server.check_access(cfg, LOOPBACK, []) == (None, frozenset())
    with pytest.raises(server.RefusedError):
        server.check_access(cfg, LAN, [])
    ok_cfg = cast("config.Config", {**cfg, "review": {**cfg["review"], "token": TOKEN}})
    assert server.check_access(ok_cfg, LAN, ["Review.Local:8765"]) == (TOKEN, frozenset({"review.local:8765"}))


@budget(load="db", seconds=10)
def test_set_tags_preserves_no_train_and_reviewed_and_rejects_disallowed_tags(site):
    _, conn, app, _ = site
    d_plain = decide(conn, "S", TWIN, "junk")
    _, data = api(app, "/api/dataset")
    d_nt_orig = next(i["id"] for i in data["items"] if i["id"] != d_plain)

    status, nt = apply(app, {"acts": [{"id": d_nt_orig, "no_train": True}]})
    assert status == 200
    d_nt = decision_store.act_rows(conn, nt["acts"]["created"][0]["act"], "wrote")[0]

    # Single decision carrying both no-train and reviewed keeps both when setting feedback tags.
    status, _ = apply(app, {"acts": [{"id": d_nt, "tags": ["hard"]}]})
    assert status == 200
    row_nt = decision_store.get(conn, d_nt)
    assert row_nt is not None
    assert row_nt.tags == ("hard", "no-train", "reviewed")

    # Replacing feedback tags removes unchecked ones while preserving no-train and reviewed independently.
    status, _ = apply(app, {"acts": [{"id": d_nt, "tags": ["bad-text"]}, {"id": d_plain, "tags": ["bad-text"]}]})
    assert status == 200
    row_nt_after = decision_store.get(conn, d_nt)
    row_plain_after = decision_store.get(conn, d_plain)
    assert row_nt_after is not None
    assert row_nt_after.tags == ("bad-text", "no-train", "reviewed")
    assert row_plain_after is not None
    assert row_plain_after.tags == ("bad-text",)

    # Passing no-train or reviewed explicitly in tags is refused (400).
    assert apply(app, {"acts": [{"id": d_plain, "tags": ["no-train"]}]})[0] == 400
    assert apply(app, {"acts": [{"id": d_plain, "tags": ["reviewed"]}]})[0] == 400


@budget(load="db", seconds=10)
def test_apply_validation_and_stale_code_503(site):
    cfg, conn, app, _ = site
    _, data = api(app, "/api/dataset")
    uid, did = data["items"][0]["u"], data["items"][0]["id"]

    # Validation errors return 400.
    bad_bodies = [
        {},
        {"queue": [], "acts": [], "marks": []},
        {"marks": [{"unit": f"u{i}", "decision_id": did, "mark": "ok"} for i in range(batch_apply.APPLY_MAX + 1)]},
        {"queue": [{"id": True, "verdict": "junk"}]},
        {"queue": [{"id": 0, "verdict": "junk"}]},
        {"queue": [{"id": batch_apply.ID_MAX + 1, "verdict": "junk"}]},
        {"queue": [{"id": 1, "verdict": "junk"}, {"id": 1, "verdict": "content"}]},
        {"queue": [{"id": 1, "verdict": "bogus"}]},
        {"acts": [{"id": did}]},
        {"acts": [{"id": did, "retire": True, "flip": "content"}]},
        {"acts": [{"id": did, "labels": {"subject": "story"}}]},
        {"acts": [{"id": did, "tags": ["bad-tag"]}]},
        {"marks": [{"unit": uid, "decision_id": did, "mark": "bad"}]},
        {
            "marks": [
                {"unit": uid, "decision_id": did, "mark": "ok"},
                {"unit": uid, "decision_id": did, "mark": "later"},
            ]
        },
        {"queue": None},
    ]
    for bad in bad_bodies:
        assert apply(app, bad)[0] == 400, bad

    # Stale fleet version refuses with 503 and writes nothing to DB or marks.json.
    with db.transaction(conn):
        fleet.store(conn, cfg, built={"program": "newer"})
    status, _ = apply(app, {"marks": [{"unit": uid, "decision_id": did, "mark": "later", "note": "x"}]})
    assert status == 503
    assert marks.read(server.check_folder(cfg) / marks.FILE) == {}
    row = decision_store.get(conn, did)
    assert row is not None
    assert row.tags == ()


@budget(load="db", seconds=10)
def test_apply_chain_flip_meta_no_train_and_mark_and_ml_remaining(site):
    cfg, conn, app, _ = site
    d_ml = decide_ml(conn, "T", TWIN, "junk")
    _, data = api(app, "/api/dataset")
    by_id = {i["id"]: i for i in data["items"]}
    d_s = next(i for i in by_id if i != d_ml)
    u_s = by_id[d_s]["u"]
    u_ml = by_id[d_ml]["u"]

    # Flip + labels + tags + no_train chained on d_s; labels + failing no_train on ml; mark chained on ml.
    status, got = apply(
        app,
        {
            "acts": [
                {
                    "id": d_s,
                    "flip": "content",
                    "labels": {"subject": "story", "origin": "publisher"},
                    "tags": ["hard"],
                    "no_train": True,
                },
                {
                    "id": d_ml,
                    "labels": {"subject": "credit", "origin": "scanlator"},
                    "no_train": True,
                },
            ],
            "marks": [{"unit": u_ml, "decision_id": d_ml, "mark": "later", "note": "check"}],
        },
    )
    assert status == 200, got
    a_res = {r["id"]: r for r in got["acts"]["results"]}
    assert a_res[d_s]["ok"] is True
    assert a_res[d_ml]["ok"] is False
    assert a_res[d_ml]["remaining"] == {"no_train": True}
    # Committed labels on d_ml persisted despite no_train refusal.
    ml_row = decision_store.get(conn, d_ml)
    assert ml_row is not None
    assert (ml_row.subject, ml_row.origin) == ("credit", "scanlator")
    # Chained flip -> labels -> tags -> no_train landed on the newest decision row.
    nt_act = next(c["act"] for c in got["acts"]["created"] if "no-train" in c["did"])
    final_id = decision_store.act_rows(conn, nt_act, "wrote")[0]
    final = decision_store.get(conn, final_id)
    assert final is not None
    assert (final.nature, final.subject, final.origin) == ("content", "story", "publisher")
    assert final.tags == ("hard", "no-train", "reviewed")
    # Mark on d_ml succeeded.
    assert got["marks"]["results"] == [{"unit": u_ml, "decision_id": d_ml, "ok": True}]
    assert marks.read(server.check_folder(cfg) / marks.FILE)[u_ml]["mark"] == "later"

    # no_train + mark checked against the NEW id, and conflicting mark vs flip fails per mark.
    status, got2 = apply(
        app,
        {
            "acts": [{"id": final_id, "no_train": False}],
            "marks": [
                {"unit": u_s, "decision_id": final_id, "mark": "later", "note": "post-nt"},
            ],
        },
    )
    assert status == 200, got2
    assert got2["acts"]["results"] == [{"id": final_id, "ok": True}]
    assert got2["marks"]["results"] == [{"unit": u_s, "decision_id": final_id, "ok": True}]
    clear_nt_act = got2["acts"]["created"][0]["act"]
    after_clear_id = decision_store.act_rows(conn, clear_nt_act, "wrote")[0]
    after_clear = decision_store.get(conn, after_clear_id)
    assert after_clear is not None
    assert decision_store.NO_TRAIN not in after_clear.tags
    # Later preserves an already-carried reviewed tag; clear removes it.
    assert decision_store.REVIEWED in after_clear.tags
    assert marks.read(server.check_folder(cfg) / marks.FILE)[u_s].get("decision") == after_clear_id

    # Clear removes reviewed and marks.json entry.
    status, got_clr = apply(app, {"marks": [{"unit": u_s, "decision_id": after_clear_id, "mark": "clear", "note": ""}]})
    assert status == 200
    assert got_clr["marks"]["results"] == [{"unit": u_s, "decision_id": after_clear_id, "ok": True}]
    clr_row = decision_store.get(conn, after_clear_id)
    assert clr_row is not None
    assert clr_row.tags == ("hard",), "clearing the OK keeps the other tags"

    # Mark conflicting with staged flip fails only that mark (HTTP 200).
    status, got3 = apply(
        app,
        {
            "acts": [{"id": after_clear_id, "flip": "junk"}],
            "marks": [{"unit": u_s, "decision_id": after_clear_id, "mark": "ok", "note": ""}],
        },
    )
    assert status == 200
    assert got3["acts"]["results"][0]["ok"] is True
    assert got3["marks"]["results"][0]["ok"] is False
    assert "conflicts" in got3["marks"]["results"][0]["error"]


@budget(load="db", seconds=10)
def test_apply_series_scoped_blocked_retry_and_opposite_direction_flips(site):
    _, conn, app, _ = site
    # S has KEY (junk) from fixture. Add a matching content decision on S (TWIN) so flipping KEY -> content works,
    # while flipping TWIN -> junk is blocked by KEY? Wait: KEY is junk, add S content on TWIN so flipping a new junk
    # matching TWIN is blocked only in S; U has an unrelated junk flip that must still commit.
    s_content = decide(conn, "S", TWIN, "content")
    s_junk_match = decide(conn, "S", "0f0f0f0f0f0f0f0c|0.7", "content")
    u_junk = decide(conn, "U", "1111111111111111|0.7", "content")
    # Also test opposite-direction flip in S (content last so it does not self-block):
    t_content = decide(conn, "T", KEY, "content")
    t_junk = decide(conn, "T", TWIN, "junk")

    # Block s_junk_match -> junk by leaving s_content (hamming 2 from ...0c) as content; U must still commit.
    status, got = apply(
        app,
        {
            "acts": [
                {"id": s_junk_match, "flip": "junk"},
                {"id": u_junk, "flip": "junk"},
                {"id": t_junk, "flip": "content"},
                {"id": t_content, "flip": "junk"},
            ]
        },
    )
    assert status == 200, got
    res = {r["id"]: r for r in got["acts"]["results"]}
    assert res[s_junk_match]["ok"] is False
    assert s_content in res[s_junk_match]["blockers"]
    assert res[u_junk]["ok"] is True
    assert res[t_junk]["ok"] is True
    assert res[t_content]["ok"] is True


@budget(load="db", seconds=10)
def test_apply_partial_commit_concurrent_inactive_and_marks_oserror(site, monkeypatch):
    _, conn, app, _ = site
    d2 = decide(conn, "T", TWIN, "junk")
    _, data = api(app, "/api/dataset")
    by_id = {i["id"]: i for i in data["items"]}
    d1 = next(i for i in by_id if i != d2)
    u1 = by_id[d1]["u"]

    # Retire d2 as its own labels act reads it; d1's labels edit must still commit with HTTP 200.
    with db.transaction(conn):
        act_row_id = decision_store.new_act(conn, "concurrent retire", AT)
    orig_get = decision_store.get

    def retire_d2_on_meta(c, did):
        if did == d2:
            c.execute("UPDATE decision SET active = FALSE, retired_by = %s WHERE id = %s", (act_row_id, d2))
        return orig_get(c, did)

    monkeypatch.setattr(decision_store, "get", retire_d2_on_meta)
    status, got = apply(
        app,
        {
            "acts": [
                {"id": d1, "labels": {"subject": "ad", "origin": "aggregator"}},
                {"id": d2, "labels": {"subject": "credit", "origin": "scanlator"}},
            ]
        },
    )
    assert status == 200, got
    res = {r["id"]: r for r in got["acts"]["results"]}
    assert res[d1]["ok"] is True
    assert res[d2]["ok"] is False
    assert "no longer active" in res[d2]["error"]
    row1 = orig_get(conn, d1)
    assert row1 is not None
    assert (row1.subject, row1.origin) == ("ad", "aggregator")

    # OSError writing marks.json returns HTTP 200 with marks.error and keeps the mark ok=False.
    def boom(_change):
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(app.marks, "apply", boom)
    status, got = apply(app, {"marks": [{"unit": u1, "decision_id": d1, "mark": "later", "note": "n"}]})
    assert status == 200
    assert got["marks"]["error"] is not None
    assert "disk full" in got["marks"]["error"]
    assert got["marks"]["results"][0]["ok"] is False


@budget(load="db", seconds=10)
def test_apply_corrupt_marks_json_returns_200_with_new_id(site):
    cfg, conn, app, _ = site
    _, data = api(app, "/api/dataset")
    u1, d1 = data["items"][0]["u"], data["items"][0]["id"]
    (server.check_folder(cfg) / marks.FILE).write_text("{not json", encoding="utf-8")

    status, got = apply(
        app,
        {
            "acts": [{"id": d1, "no_train": True}],
            "marks": [{"unit": u1, "decision_id": d1, "mark": "later", "note": "n"}],
        },
    )
    assert status == 200, got
    assert got["acts"]["results"] == [{"id": d1, "ok": True}]
    nt_act = got["acts"]["created"][0]["act"]
    new_id = decision_store.act_rows(conn, nt_act, "wrote")[0]
    assert got["marks"]["error"] is not None
    assert "marks.json write failed" in got["marks"]["error"]
    assert got["marks"]["results"][0]["ok"] is False
    assert got["marks"]["results"][0]["new_id"] == new_id


@budget(load="db", seconds=10)
def test_recover_calls_rescore_and_reports_rescore_error(site, monkeypatch):
    _, _, app, _ = site
    _, data = api(app, "/api/dataset")
    uid = data["items"][0]["u"]
    called: list[object] = []
    meta = score.Meta(model_id="clip_a", trained_at=AT, keep_threshold=0.1, junk_threshold=0.9)
    entry: score.Entry = {"source": "recovered", "prob": 0.99, "lin": 0.9, "gate": True}
    monkeypatch.setattr(app.recoverer, "recover", lambda *_a, **_kw: recover.Outcome(ok=True, note="ok"))
    monkeypatch.setattr(app.scorer, "state", lambda: score.State(meta, off=False, done=True, error=""))
    monkeypatch.setattr(app.scorer, "rescore", lambda unit: (called.append(unit), entry)[1])

    reply, status = app.recover(uid, use_suwayomi=False, force=False)
    assert status == 200
    assert len(called) == 1
    assert reply["ml"]["status"] == "agrees"
    assert reply["ml"]["ml_verdict"] == "junk"

    def fail_rescore(_unit):
        msg = "onnx boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(app.scorer, "rescore", fail_rescore)
    reply2, status2 = app.recover(uid, use_suwayomi=False, force=False)
    assert status2 == 200
    assert "onnx boom" in str(reply2["ml_error"])


@budget(load="db", seconds=10)
def test_legacy_info_json_read_by_dataset_item_and_translate(site, monkeypatch):
    cfg, conn, app, _ = site
    cand = config.abs_path(cfg["paths"]["candidates"])
    legacy_dir = cand / question_store.DECIDED / "legacy-ko"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "unit.png").write_bytes(b"png")
    (legacy_dir / "info.json").write_text(
        json.dumps({"kind": "block", "text": "원작 김작가", "reason": "near"}), encoding="utf-8"
    )
    decide(conn, "T", KEY, "junk", images="legacy-ko")

    cut_dir = cand / question_store.DECIDED / "d-cut-1"
    cut_dir.mkdir(parents=True)
    (cut_dir / "unit.png").write_bytes(b"png")
    (cut_dir / "info.json").write_text(
        json.dumps(
            {
                "kind": "cut",
                "series": "U",
                "command": "junk cut --file 1 0:100",
                "chapter": 1,
                "file": 1,
                "page": 0,
                "box": [0, 0, 100, 100],
                "rows": [0, 100],
            }
        ),
        encoding="utf-8",
    )
    decide(conn, "U", KEY, "junk", images="d-cut-1")

    app.refresher.once()
    _, data = api(app, "/api/dataset")
    by_sk = {it["s"]: it for it in data["items"]}
    assert by_sk["T"]["t"] == "원작 김작가"
    assert by_sk["U"]["t"] == ""

    _, item_t = api(app, f"/api/item/{by_sk['T']['u']}")
    assert item_t["info"] == {"text": "원작 김작가", "reason": "near"}
    _, item_u = api(app, f"/api/item/{by_sk['U']['u']}")
    assert item_u["info"] == {"text": "", "reason": "junk cut --file 1 0:100"}

    seen_stored: list[str] = []

    def fake_translate(_store, _uid, target, *, force):
        seen_stored.append(target.stored)
        assert force is False
        return {
            "v": translate.VERSION,
            "korean": target.stored,
            "english": "Author Kim",
            "lang": "ko",
            "text_source": "ocr_notes",
            "has_hangul": True,
        }

    monkeypatch.setattr(translate, "translate_unit", fake_translate)
    status, tr = post_to(app, "/api/translate", {"unit": by_sk["T"]["u"]})
    assert status == 200
    assert tr["korean"] == "원작 김작가"
    assert seen_stored == ["원작 김작가"]


@budget(load="db", seconds=10)
def test_bad_info_json_and_recovered_legacy_info(site):
    cfg, conn, app, _ = site
    cand = config.abs_path(cfg["paths"]["candidates"])
    bad_dir = cand / question_store.DECIDED / "bad-json"
    bad_dir.mkdir(parents=True)
    (bad_dir / "info.json").write_text("{broken", encoding="utf-8")
    bad_id = decide(conn, "T", TWIN, "content", images="bad-json")
    list_dir = cand / question_store.DECIDED / "list-json"
    list_dir.mkdir(parents=True)
    (list_dir / "info.json").write_text("[]", encoding="utf-8")
    list_id = decide(conn, "U", TWIN, "content", images="list-json")

    # Recovered folder info.json is shown by /api/item/<uid> when the decision has images=None.
    rec_did = decide(conn, "S", TWIN, "content", images=None)
    with db.transaction(conn):
        conn.execute(
            "INSERT INTO sighting (series_key, identity, key_kind, key_value) VALUES ('S', 'c2', 'signature', %s)",
            (TWIN,),
        )
    app.refresher.once()
    _, data = api(app, "/api/dataset")
    by_id = {it["id"]: it for it in data["items"]}
    assert by_id[bad_id]["t"] == ""
    assert by_id[list_id]["t"] == ""
    assert api(app, f"/api/item/{by_id[bad_id]['u']}")[1]["info"] == {}
    assert api(app, f"/api/item/{by_id[list_id]['u']}")[1]["info"] == {}

    twin_item = by_id[rec_did]
    rec_dir = server.check_folder(cfg) / recover.FOLDER / twin_item["u"]
    rec_dir.mkdir(parents=True)
    (rec_dir / "unit.png").write_bytes(b"png")
    (rec_dir / "info.json").write_text(
        json.dumps({"kind": "block", "text": "복구 텍스트", "reason": "recovered"}), encoding="utf-8"
    )
    _, item_rec = api(app, f"/api/item/{twin_item['u']}")
    assert item_rec["info"] == {"text": "복구 텍스트", "reason": "recovered"}


@budget(load="fs")
def test_read_texts_parallel_and_preserves_known_while_pruning_removed(tmp_path):
    """`read_texts` reads uncached folders in parallel, reuses `known`, prunes removed, and re-reads on `{}`."""
    cand = tmp_path / question_store.DECIDED
    expected = {}
    for i in range(6):
        name = f"f{i}"
        folder = cand / name
        folder.mkdir(parents=True)
        text = f"text-{i}"
        (folder / "info.json").write_text(json.dumps(_qinfo() | {"text": text}), encoding="utf-8")
        expected[name] = text
    # Missing folder returns "" without failing sibling threads.
    expected["missing"] = ""

    first, count = server.read_texts(tmp_path, [*expected, "f0"], {})
    assert first == expected
    assert count == len(expected)

    # Normal tick: cached folders are not re-read even if disk changes, removed folders are pruned, new folder is read.
    (cand / "f0" / "info.json").write_text(json.dumps(_qinfo() | {"text": "updated-0"}), encoding="utf-8")
    new_dir = cand / "f_new"
    new_dir.mkdir(parents=True)
    (new_dir / "info.json").write_text(json.dumps(_qinfo() | {"text": "text-new"}), encoding="utf-8")
    second, count2 = server.read_texts(tmp_path, ["f0", "f1", "f_new"], first)
    assert second == {"f0": "text-0", "f1": "text-1", "f_new": "text-new"}
    assert count2 == 1

    # full_pass passes known={} and re-reads updated disk contents cleanly.
    third, count3 = server.read_texts(tmp_path, ["f0", "f_new"], {})
    assert third == {"f0": "updated-0", "f_new": "text-new"}
    assert count3 == 2


@budget(load="db", seconds=10)
def test_cached_image_serve_uses_zero_db_snapshots(site, monkeypatch):
    """Serving cached unit/context PNGs after `/api/dataset` opens 0 Postgres snapshots."""
    _, _, app, _ = site
    _, data = api(app, "/api/dataset")
    uid = data["items"][0]["u"]

    snapshots = 0
    real_snapshot = db.read_only_snapshot

    def counting_snapshot(cfg):
        nonlocal snapshots
        snapshots += 1
        return real_snapshot(cfg)

    monkeypatch.setattr(db, "read_only_snapshot", counting_snapshot)
    assert request(app, "GET", f"/api/image/{uid}/unit") == (200, b"png")
    assert request(app, "GET", f"/api/image/{uid}/unit?v=1") == (200, b"png")
    assert request(app, "GET", f"/api/image/{uid}/context")[0] == 404
    assert snapshots == 0, "cached image lookups must not open a DB snapshot"


@budget(load="db", seconds=10)
def test_apply_and_undo_invalidate_image_cache_and_fall_back_to_db(site, monkeypatch):
    """`apply_batch` and `undo` invalidate cached images, falling back to DB once before re-caching."""
    _, conn, app, _ = site
    _, data = api(app, "/api/dataset")
    uid, did = data["items"][0]["u"], data["items"][0]["id"]

    snapshots = 0
    real_snapshot = db.read_only_snapshot

    def counting_snapshot(cfg):
        nonlocal snapshots
        snapshots += 1
        return real_snapshot(cfg)

    monkeypatch.setattr(db, "read_only_snapshot", counting_snapshot)

    # Apply a no-train act (supersedes `did`), invalidating the image cache.
    status, got = apply(app, {"acts": [{"id": did, "no_train": True}]})
    assert status == 200
    act_id = got["acts"]["created"][0]["act"]
    snapshots = 0

    # Cache miss falls back to DB (1 snapshot); superseded decision is inactive so image is 404.
    assert request(app, "GET", f"/api/image/{uid}/unit")[0] == 404
    assert snapshots == 1, "first image request after apply must fall back to DB"
    # Second request hits the cached miss result (0 DB snapshots).
    assert request(app, "GET", f"/api/image/{uid}/unit")[0] == 404
    assert snapshots == 1, "subsequent lookup reuses cached DB result"

    # Undo restores `did` as active and invalidates the cache again.
    status, _ = post_to(app, "/api/undo", {"act": act_id})
    assert status == 200
    snapshots = 0
    assert request(app, "GET", f"/api/image/{uid}/unit") == (200, b"png")
    assert snapshots == 1, "first image request after undo must fall back to DB"
    assert request(app, "GET", f"/api/image/{uid}/unit") == (200, b"png")
    assert snapshots == 1, "re-cached restored image serves without DB"

    # A dataset reload refreshes the cache for the live row.
    with db.transaction(conn):
        conn.execute("UPDATE decision SET images = NULL WHERE id = %s", (did,))
    api(app, "/api/dataset")
    snapshots = 0
    assert request(app, "GET", f"/api/image/{uid}/unit")[0] == 404
    assert snapshots == 0, "dataset reload refreshes cached image metadata"


@budget(load="db", seconds=10)
def test_recover_invalidates_image_cache_and_bumps_dataset_image_version(site, monkeypatch):
    """`recover()` invalidates the unit's cached path, serves fresh PNG bytes, and bumps `iv` in `/api/dataset`."""
    cfg, conn, app, _ = site
    rec_did = decide(conn, "T", TWIN, "junk", images=None)
    _, data = api(app, "/api/dataset")
    item = next(it for it in data["items"] if it["id"] == rec_did)
    uid = item["u"]
    epoch1 = data["img_epoch"]
    assert isinstance(epoch1, str)
    assert len(epoch1) == 8
    assert "iv" not in item
    assert request(app, "GET", f"/api/image/{uid}/unit")[0] == 404

    rec_dir = server.check_folder(cfg) / recover.FOLDER / uid
    payloads = iter([b"rec-v1", b"rec-v2"])

    def fake_recover(_active, _samples, *, use_suwayomi, force):
        del use_suwayomi, force
        rec_dir.mkdir(parents=True, exist_ok=True)
        (rec_dir / "unit.png").write_bytes(next(payloads))
        return recover.Outcome(ok=True, note="recovered")

    monkeypatch.setattr(app.recoverer, "recover", fake_recover)
    monkeypatch.setattr(app.scorer, "rescore", lambda _unit: None)

    reply1, st1 = app.recover(uid, use_suwayomi=False, force=False)
    assert (st1, reply1["ok"]) == (200, True)
    assert request(app, "GET", f"/api/image/{uid}/unit") == (200, b"rec-v1")
    _, data1 = api(app, "/api/dataset")
    item1 = next(it for it in data1["items"] if it["id"] == rec_did)
    assert data1["img_epoch"] == epoch1
    assert item1["iv"] == 1

    reply2, st2 = app.recover(uid, use_suwayomi=False, force=True)
    assert (st2, reply2["ok"]) == (200, True)
    assert request(app, "GET", f"/api/image/{uid}/unit?v={epoch1}-2") == (200, b"rec-v2")
    _, data2 = api(app, "/api/dataset")
    item2 = next(it for it in data2["items"] if it["id"] == rec_did)
    assert item2["iv"] == 2

    # A restarted App gets a fresh img_epoch so browser caches from an earlier process cannot collide.
    restarted = server.App(cfg, app.refresher, app.scorer, server.check_folder(cfg), None)
    _, data_restarted = api(restarted, "/api/dataset")
    assert data_restarted["img_epoch"] != epoch1


@budget(load="db", seconds=10)
def test_dataset_does_not_overwrite_cache_after_concurrent_apply(site, monkeypatch):
    """A stale `dataset()` snapshot finishing after a concurrent `apply_batch()` must not overwrite `_images`."""
    _, _, app, _ = site
    _, initial = api(app, "/api/dataset")
    uid, did = initial["items"][0]["u"], initial["items"][0]["id"]

    entered_build = threading.Event()
    release_build = threading.Event()
    real_scores = app.scorer.scores

    def pausing_scores():
        entered_build.set()
        assert release_build.wait(5), "timed out waiting to release concurrent dataset()"
        return real_scores()

    monkeypatch.setattr(app.scorer, "scores", pausing_scores)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(app.dataset)
        try:
            assert entered_build.wait(5), "dataset() did not reach post-snapshot build phase"
            # Supersede `did` while stale dataset() is mid-flight; apply_batch() bumps _db_gen and clears cache.
            status, _ = apply(app, {"acts": [{"id": did, "no_train": True}]})
            assert status == 200
        finally:
            release_build.set()
        future.result(timeout=5)

    # Because stale dataset() lost the _db_gen check, image lookup falls back to DB and sees `did` is inactive (404).
    snapshots = 0
    real_snapshot = db.read_only_snapshot

    def counting_snapshot(cfg):
        nonlocal snapshots
        snapshots += 1
        return real_snapshot(cfg)

    monkeypatch.setattr(db, "read_only_snapshot", counting_snapshot)
    assert request(app, "GET", f"/api/image/{uid}/unit")[0] == 404
    assert snapshots == 1, "stale dataset() must not repopulate cache over a concurrent apply_batch()"


@budget(load="db", seconds=10)
def test_apply_batch_invalidates_image_cache_even_on_partial_failure(site, monkeypatch):
    """If `batch_apply.apply()` raises after committing an earlier step, `apply_batch()` still invalidates the cache."""
    _, _, app, _ = site
    _, data = api(app, "/api/dataset")
    uid, did = data["items"][0]["u"], data["items"][0]["id"]

    def boom_marks(_change):
        msg = "marks step exploded"
        raise RuntimeError(msg)

    monkeypatch.setattr(app.marks, "apply", boom_marks)
    status, _ = apply(
        app,
        {
            "acts": [{"id": did, "no_train": True}],
            "marks": [{"unit": uid, "decision_id": did, "mark": "later", "note": ""}],
        },
    )
    assert status == 500

    # `did` was superseded before marks.apply raised; image lookup must fall back to DB and return 404.
    assert request(app, "GET", f"/api/image/{uid}/unit")[0] == 404


@budget(load="db", seconds=10)
def test_png_responses_send_private_cache_control_while_json_html_and_404_send_no_store(site):
    """PNG 200 responses send `private, max-age=3600`; JSON, HTML, and 404 image responses keep `no-store`."""
    _, _, app, _ = site
    status, headers, payload = exchange(app, "GET", "/api/dataset")
    assert status == 200
    assert headers["Cache-Control"] == "no-store"
    uid = json.loads(payload)["items"][0]["u"]

    img_st, img_headers, img_body = exchange(app, "GET", f"/api/image/{uid}/unit")
    assert (img_st, img_body) == (200, b"png")
    assert img_headers["Cache-Control"] == server.IMAGE_CACHE_CONTROL
    assert img_headers["Cache-Control"] == "private, max-age=3600"

    miss_st, miss_headers, _ = exchange(app, "GET", f"/api/image/{uid}/context")
    assert miss_st == 404
    assert miss_headers["Cache-Control"] == "no-store"

    html_st, html_headers, _ = exchange(app, "GET", "/")
    assert html_st == 200
    assert html_headers["Cache-Control"] == "no-store"

    item_st, item_headers, _ = exchange(app, "GET", f"/api/item/{uid}")
    assert item_st == 200
    assert item_headers["Cache-Control"] == "no-store"


@budget(load="db", seconds=10)
def test_apply_bulk_mixed_flip_to_contains_junk_and_guards(site):
    """Bulk `POST /api/apply` flips mixed content + junk to `contains junk` in 1 act and refuses already-same/search."""
    _, conn, app, _ = site
    d_content = decide(conn, "T", KEY, "content")
    d_cj = decide(conn, "U", KEY, "contains junk")
    arr = np.full((60, 60, 3), 255, dtype=np.uint8)
    arr[10:50, 10:50] = 85
    search_kv = badges.search_key(badges.make(arr, (0, 0, 60, 60), 800, None))
    with db.transaction(conn):
        search_res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="U",
                nature="junk",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("template", search_kv),),
                found_by="search",
                geometry='{"kind":"paint","fill":[255,255,255],"shape":false,"infill":false}',
            ),
        )
        assert search_res.decision_id is not None
        d_search = search_res.decision_id
    d_junk = api(app, "/api/dataset")[1]["items"][0]["id"]
    assert d_junk not in {d_content, d_cj, d_search}

    status, got = apply(
        app,
        {
            "acts": [
                {"id": d_content, "flip": "contains junk"},
                {"id": d_junk, "flip": "contains junk"},
                {"id": d_cj, "flip": "contains junk"},
                {"id": d_search, "flip": "contains junk"},
            ]
        },
    )
    assert status == 200, got
    by_id = {r["id"]: r for r in got["acts"]["results"]}
    assert by_id[d_content] == {"id": d_content, "ok": True}
    assert by_id[d_junk] == {"id": d_junk, "ok": True}
    assert by_id[d_cj]["ok"] is False
    assert "contains junk already" in by_id[d_cj]["error"]
    assert by_id[d_search]["ok"] is False
    assert "search template decision" in by_id[d_search]["error"]

    assert len(got["acts"]["created"]) == 1
    wrote = decision_store.act_rows(conn, got["acts"]["created"][0]["act"], "wrote")
    assert len(wrote) == 2
    rows = [decision_store.get(conn, new_id) for new_id in wrote]
    assert [r.nature for r in rows if r is not None] == ["contains junk", "contains junk"]
    assert [decision_store.REVIEWED in r.tags for r in rows if r is not None] == [True, True]


@budget(load="db", seconds=10)
def test_schema_error_stops_refresher_and_replies_503_before_stop(site, monkeypatch):
    _, _, app, _ = site
    events: list[str] = []
    monkeypatch.setattr(app.refresher, "_stop", lambda: events.append("stop"))

    # 1. Refresher.once() catches SchemaError on any snapshot (1st call or later snapshot).
    def boom_snapshot(_cfg):
        msg = "schema steps differ"
        raise db.SchemaError(msg)

    monkeypatch.setattr(db, "read_only_snapshot", boom_snapshot)
    app.refresher.once()
    assert (app.refresher.stale, events) == (True, ["stop"])

    # 2. HTTP GET sends 503 BEFORE calling stop_stale().
    app.refresher.stale = False
    events.clear()
    orig_send = server.Handler.send_response

    def tracking_send(self, code, message=None):
        events.append(f"status:{code}")
        return orig_send(self, code, message)

    monkeypatch.setattr(server.Handler, "send_response", tracking_send)
    st, payload = request(app, "GET", "/api/dataset")
    assert st == 503
    assert b"newer code" in payload
    assert events == ["status:503", "stop"]

    # 3. HTTP POST StaleCodeError also sends 503 BEFORE calling stop_stale().
    app.refresher.stale = False
    events.clear()

    def stale_apply(_self, _body):
        msg = "stale act"
        raise server.StaleCodeError(msg)

    monkeypatch.setattr(server.App, "apply_batch", stale_apply)
    st_post, _ = request(app, "POST", "/api/apply", {"marks": []}, Content_Type="application/json")
    assert st_post == 503
    assert events == ["status:503", "stop"]


@budget(load="db", seconds=10)
def test_origin_case_insensitive_max_body_and_missing_file_404(site, monkeypatch):
    _, _, app, _ = site
    # Mixed-case Origin matching Host is accepted (not 403).
    st, _ = request(
        app,
        "POST",
        "/api/units",
        {"ids": [1]},
        Content_Type="application/json",
        Origin=f"http://{HOST.upper()}",
    )
    assert st == 200

    # Oversized Content-Length returns 400 before reading the body.
    handler = server.Handler.__new__(server.Handler)
    server.Handler.app = app
    oversized = (
        f"Host: {HOST}\r\nContent-Type: application/json\r\nContent-Length: {server.MAX_BODY_BYTES + 1}\r\n\r\n"
    ).encode()
    handler.headers = parse_headers(io.BytesIO(oversized))
    handler.path, handler.command, handler.request_version = "/api/units", "POST", "HTTP/1.1"
    handler.requestline, handler.client_address = "POST /api/units HTTP/1.1", ("127.0.0.1", 1)
    handler.rfile, handler.wfile = io.BytesIO(b""), io.BytesIO()
    handler.do_POST()
    head, _, body = handler.wfile.getvalue().partition(b"\r\n\r\n")
    assert int(head.split(b" ")[1]) == 400
    assert b"exceeds" in body

    # Missing file race between is_file() and read_bytes() returns 404.
    monkeypatch.setattr(server.App, "image", lambda _self, _uid, _which: server.Path("/does/not/exist.png"))
    st_img, body_img = request(app, "GET", "/api/image/abc/unit")
    assert st_img == 404
    assert b"not found" in body_img


@budget(load="db", seconds=10)
def test_chapter_file_handles_direct_published_file_joined_split_and_series_isolation(site):
    """`CHAPTER_FILE` resolves direct files, prefers joined `chapter.published_file_id`, and isolates series."""
    _, conn, _, _ = site
    with db.transaction(conn):
        sid_s = one(conn, "SELECT id FROM series WHERE rules_key = 'S'")
        sid_t = one(conn, "SELECT id FROM series WHERE rules_key = 'T'")
        # Direct confirmed published_file with NO chapter row (bulk/adopted/post-reset).
        one(
            conn,
            """INSERT INTO published_file (series_id, library_path, identity, origin, state)
            VALUES (%s, 'library/S/Ch.5.cbz', 'c5', 'library', 'confirmed') RETURNING id""",
            (sid_s,),
        )
        # Higher-id file with same identity in another series must NOT leak into S.
        one(
            conn,
            """INSERT INTO published_file (series_id, library_path, identity, origin, state)
            VALUES (%s, 'library/T/Ch.5.cbz', 'c5', 'library', 'confirmed') RETURNING id""",
            (sid_t,),
        )
        # Joined split chapter in S: chapter identity 'c10.1' points to joined file whose identity is 'c10'.
        joined_pf = one(
            conn,
            """INSERT INTO published_file (series_id, library_path, identity, origin, state)
            VALUES (%s, 'library/S/Ch.10.cbz', 'c10', 'pipeline', 'confirmed') RETURNING id""",
            (sid_s,),
        )
        conn.execute(
            """INSERT INTO chapter
                (series_id, kind, identity, number, stage, status, discovered_at, updated_at, published_file_id)
            VALUES (%s, 'download', 'c10.1', '10.1', 'publish', 'done', %s, %s, %s)""",
            (sid_s, AT, AT, joined_pf),
        )
        # Another file in S with identity 'c10.1' and HIGHER id: chapter.published_file_id must still win.
        one(
            conn,
            """INSERT INTO published_file (series_id, library_path, identity, origin, state)
            VALUES (%s, 'library/S/Ch.10.1.cbz', 'c10.1', 'pipeline', 'confirmed') RETURNING id""",
            (sid_s,),
        )
    row_direct = conn.execute(server.CHAPTER_FILE, ("c5", "c5", "S")).fetchone()
    assert row_direct is not None
    assert row_direct["library_path"] == "library/S/Ch.5.cbz"
    row_joined = conn.execute(server.CHAPTER_FILE, ("c10.1", "c10.1", "S")).fetchone()
    assert row_joined is not None
    assert row_joined["library_path"] == "library/S/Ch.10.cbz"
