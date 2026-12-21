"""The review tool's server over the redesigned tables (`decision`, `decision_key`, `act`, `act_row`, `sighting`).

Requests go through the handler in memory: tests open no socket.
"""

import io
import ipaddress
import json
from contextlib import closing
from http.client import parse_headers
from typing import cast

import pytest
from PIL import Image

from manga_pipeline import config, db, fleet
from manga_pipeline.junk import decision_store, ocr, question_store, redecide
from scripts.human_review import marks, reviewed, score, server, translate

from tests.builders import add_series, adopted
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


def post(app, body):
    return post_to(app, "/api/mark", body)


def tags(conn):
    return dict(conn.execute("SELECT series_key, tags FROM decision WHERE active").fetchall())


@budget(load="db", seconds=10)
def test_dataset_and_refresh_fill_counts_text_and_metadata(site):
    _, _, app, _ = site
    status, data = api(app, "/api/dataset")
    (item,) = data["items"]
    assert status == 200
    assert item["p"] is True
    assert "tc" not in item
    assert item["img"] == "own"
    assert item["ml"]["status"] == "not_scorable"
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
    status, got = post(app, {"units": {uid: did}, "mark": "ok", "note": "n"})
    assert (status, got["reviewed"]) == (200, {str(did): True})
    assert tags(conn) == {"S": ["reviewed"]}
    status, got = post(app, {"units": {uid: did}, "mark": "later", "note": "look again"})
    mark = got["marks"][uid]
    assert (mark["mark"], mark["verdict"], mark["decider"], mark["note"]) == ("later", "junk", "claude", "look again")
    assert marks.read(server.check_folder(cfg) / marks.FILE)[uid]["mark"] == "later"
    status, got = post(app, {"units": {uid: did}, "mark": "clear", "note": ""})
    assert (status, got["marks"], got["reviewed"]) == (200, {}, {str(did): False})
    assert tags(conn) == {"S": []}
    assert post(app, {"units": {"x": did}, "mark": "ok", "note": ""})[0] == 409

    redecide.redecide(conn, [did], "content", AT)
    status, got = post(app, {"units": {uid: did}, "mark": "ok", "note": ""})
    assert status == 409
    assert "changed since" in got["error"]


@budget(load="db", seconds=10)
def test_acts_flip_retire_no_train_labels_tags_and_undo(site):
    _, conn, app, _ = site
    _, data = api(app, "/api/dataset")
    did = data["items"][0]["id"]

    # set-labels (with subject_disagrees check)
    status, _ = post_to(app, "/api/act", {"act": "set-labels", "ids": [did], "subject": "story", "origin": "publisher"})
    assert status == 200
    (item,) = api(app, "/api/dataset")[1]["items"]
    assert (item["sb"], item["or"], item["sd"]) == ("story", "publisher", True)

    status, _ = post_to(app, "/api/act", {"act": "set-tags", "ids": [did], "tags": ["hard"]})
    assert status == 200
    row = decision_store.get(conn, did)
    assert row is not None
    assert row.tags == ("hard",)

    # no-train & undo
    status, nt = post_to(app, "/api/act", {"act": "no-train", "ids": [did]})
    assert status == 200
    new_id = decision_store.act_rows(conn, nt["act"], "wrote")[0]
    nt_row = decision_store.get(conn, new_id)
    assert nt_row is not None
    assert decision_store.NO_TRAIN in nt_row.tags
    assert decision_store.REVIEWED in nt_row.tags

    status, undid = post_to(app, "/api/act", {"act": "undo", "undo": nt["act"]})
    assert status == 200
    assert undid["did"] == f"undid act {nt['act']}"
    restored = decision_store.get(conn, did)
    assert restored is not None
    assert restored.active

    # flip -> contains junk
    status, fl = post_to(app, "/api/act", {"act": "flip", "ids": [did], "verdict": "contains junk"})
    assert status == 200
    fl_id = decision_store.act_rows(conn, fl["act"], "wrote")[0]
    fl_row = decision_store.get(conn, fl_id)
    assert fl_row is not None
    assert fl_row.nature == "contains junk"

    # retire
    status, rt = post_to(app, "/api/act", {"act": "retire", "ids": [fl_id]})
    assert status == 200
    rt_row = decision_store.get(conn, fl_id)
    assert rt_row is not None
    assert rt_row.retired_by == rt["act"]


@budget(load="db", seconds=10)
def test_cross_site_access_and_stale_fleet_guard(site):
    cfg, conn, app, stopped = site
    assert request(app, "GET", "/api/dataset", Sec_Fetch_Site="cross-site")[0] == 403
    assert request(app, "GET", "/api/dataset", Host="evil.example:8765")[0] == 403
    assert request(app, "POST", "/api/mark", {"units": [], "mark": "clear"}, Content_Type="text/plain")[0] == 403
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
    status, got = post(app, {"units": units, "mark": "ok", "note": ""})
    assert status == 200
    assert set(got["reviewed"].values()) == {True}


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
def test_set_tags_preserves_no_train_across_mixed_cluster_and_rejects_no_train_in_payload(site):
    _, conn, app, _ = site
    d_plain = decide(conn, "S", TWIN, "junk")
    _, data = api(app, "/api/dataset")
    d_nt_orig = next(i["id"] for i in data["items"] if i["id"] != d_plain)

    status, nt = post_to(app, "/api/act", {"act": "no-train", "ids": [d_nt_orig]})
    assert status == 200
    d_nt = decision_store.act_rows(conn, nt["act"], "wrote")[0]

    # Single decision carrying both no-train and reviewed.
    status, _ = post_to(app, "/api/act", {"act": "set-tags", "ids": [d_nt], "tags": ["hard", "reviewed"]})
    assert status == 200
    row_nt = decision_store.get(conn, d_nt)
    assert row_nt is not None
    assert row_nt.tags == ("hard", "no-train", "reviewed")

    # Cluster with mixed no-train state preserves each row's own no-train bit.
    status, _ = post_to(app, "/api/act", {"act": "set-tags", "ids": [d_nt, d_plain], "tags": ["bad-text"]})
    assert status == 200
    row_nt_after = decision_store.get(conn, d_nt)
    row_plain_after = decision_store.get(conn, d_plain)
    assert row_nt_after is not None
    assert row_nt_after.tags == ("bad-text", "no-train")
    assert row_plain_after is not None
    assert row_plain_after.tags == ("bad-text",)

    # Passing no-train explicitly in set-tags payload is refused.
    status, _ = post_to(app, "/api/act", {"act": "set-tags", "ids": [d_plain], "tags": ["no-train"]})
    assert status == 400
