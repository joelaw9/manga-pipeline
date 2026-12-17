"""The review tool's server (plan human-review, Plan B, step 1a): endpoints, folder check, stale-code guard.

Requests go through the handler in memory: tests open no socket.
"""

import io
import json
import logging
from contextlib import closing
from http.client import parse_headers

import pytest
from PIL import Image

from manga_pipeline import config, db, fleet
from manga_pipeline.junk import candidates, ocr, redecide, store
from scripts.human_review import marks, reviewed, score, server, translate

from tests.builders import add_series, adopted
from tests.timing import budget

AT = "2026-11-25T00:00:00+00:00"
KEY = "0f0f0f0f0f0f0f0f|0.7"
TWIN = "0f0f0f0f0f0f0f0e|0.7"  # 1 bit from KEY: the store's rule matches them
PORT = 8765
HOST = f"127.0.0.1:{PORT}"


def decide(conn, series_key, key, verdict):
    with db.transaction(conn):
        store.upsert(
            conn,
            [
                {
                    "series_key": series_key,
                    "kind": "block",
                    "key": key,
                    "verdict": verdict,
                    "decider": "claude",
                    "decided_at": AT,
                    "source": None,
                }
            ],
        )


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        for name in ("S", "T"):
            series = add_series(conn, name)
            with db.transaction(conn):
                conn.execute("UPDATE series SET folder = %s WHERE id = %s", (f"/lib/{name}", series))
        decide(conn, "S", KEY, "junk")
        with db.transaction(conn):
            conn.execute("UPDATE junk_decision SET images = 'd1'")
            conn.execute(
                """INSERT INTO junk_seen (series_key, kind, key, identity, first_seen, origin)
                VALUES ('S', 'block', %s, 'c1', %s, 'pipeline')""",
                (KEY, AT),
            )
        folder = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED / "d1"
        folder.mkdir(parents=True)
        (folder / "unit.png").write_bytes(b"png")
        (folder / "info.json").write_text(json.dumps({"text": "scan by x", "reason": "credit"}), encoding="utf-8")
        stopped: list[bool] = []
        refresher = server.Refresher(cfg, lambda: stopped.append(True))
        review = server.check_folder(cfg)
        review.mkdir()  # as serve() makes it
        scorer = score.Scorer(cfg, review, lambda: refresher.result.twins)  # junk.ml_model empty: off
        app = server.App(cfg, refresher, scorer, review, PORT)
        yield cfg, conn, app, stopped


def request(app, method, path, body=None, **headers):
    """Send 1 request through the handler; return (status, body bytes)."""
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
    status = int(head.split(b" ")[1])
    return status, payload


def api(app, path):
    """GET a JSON endpoint; return (status, JSON)."""
    status, payload = request(app, "GET", path)
    return status, json.loads(payload)


def post(app, body):
    """Send a same-origin JSON mark; return (status, JSON)."""
    status, payload = request(app, "POST", "/api/mark", body, Content_Type="application/json")
    return status, json.loads(payload)


@budget(load="db", seconds=10)
def test_the_list_shows_counts_pending_until_the_first_refresh(site):
    _, _, app, _ = site
    status, data = api(app, "/api/dataset")
    (item,) = data["items"]
    assert status == 200, "the list is served"
    assert item["p"] is True, "before any refresh a decision's counts are pending"
    assert "tc" not in item, "no counts before a refresh"
    assert item["img"] == "own", "a decision with kept images shows its own"
    app.refresher.once()
    _, data = api(app, "/api/dataset")
    (item,) = data["items"]
    assert (item["p"], item["tc"], item["t"]) == (False, 1, "scan by x"), "a refresh fills counts and OCR text"


@budget(load="db", seconds=10)
def test_an_item_and_its_image_are_served_by_unit(site):
    _, _, app, _ = site
    _, data = api(app, "/api/dataset")
    uid = data["items"][0]["u"]
    status, item = api(app, f"/api/item/{uid}")
    assert status == 200, "a listed unit's details are served"
    assert [r["verdict"] for r in item["rows"]] == ["junk"], "its decision rows"
    assert item["info"]["reason"] == "credit", "its kept images' info"
    assert request(app, "GET", f"/api/image/{uid}/unit") == (200, b"png"), "its kept unit image"
    assert request(app, "GET", f"/api/image/{uid}/context")[0] == 404, "a missing image is not found"
    assert request(app, "GET", "/api/item/nope")[0] == 404, "an unlisted unit is not found"


def tags(conn):
    """Return the active decisions' tags by series."""
    return dict(conn.execute("SELECT series_key, tags FROM junk_decision WHERE retired_by IS NULL").fetchall())


@budget(load="db", seconds=10)
def test_ok_tags_the_decision_in_place_later_is_a_mark_and_clear_removes_both(site):
    cfg, conn, app, _ = site
    _, data = api(app, "/api/dataset")
    uid, did = data["items"][0]["u"], data["items"][0]["id"]
    status, got = post(app, {"units": {uid: did}, "mark": "ok", "note": "n"})
    assert (status, got["reviewed"]) == (200, {str(did): True}), "an OK is saved and returned as reviewed"
    assert tags(conn) == {"S": ["reviewed"]}, "an OK is the decision's reviewed tag, on the same row"
    assert got["marks"][uid]["mark"] is None, "the note stays in marks.json, as no mark"
    assert api(app, "/api/dataset")[1]["items"][0]["tg"] == ["reviewed"], "the list carries the tag"
    status, got = post(app, {"units": {uid: did}, "mark": "later", "note": "look again"})
    mark = got["marks"][uid]
    got_mark = (mark["mark"], mark["verdict"], mark["decider"], mark["note"])
    assert got_mark == ("later", "junk", "claude", "look again"), "a Later keeps the verdict and decider it was made on"
    assert marks.read(server.check_folder(cfg) / marks.FILE)[uid]["mark"] == "later", "kept in marks.json"
    status, got = post(app, {"units": {uid: did}, "mark": "later", "note": ""})
    assert got["marks"][uid]["note"] == "look again", "a Later sent with no note keeps the unit's note"
    status, got = post(app, {"units": {uid: did}, "mark": "ok", "note": ""})
    assert (status, got["marks"][uid]["mark"]) == (200, None), "an OK replaces the Later"
    assert got["marks"][uid]["note"] == "look again", "an OK sent with no note keeps the unit's note"
    status, got = post(app, {"units": {uid: did}, "mark": "clear", "note": ""})
    assert (status, got["marks"], got["reviewed"]) == (200, {}, {str(did): False}), "clear removes the tag"
    assert tags(conn) == {"S": []}, "and the row is untagged"
    status, _ = post(app, {"units": {uid: did}, "mark": "clear", "note": ""})
    assert status == 200, "clear on a unit without the tag succeeds"
    status, _ = post(app, {"units": {"x": did}, "mark": "ok", "note": ""})
    assert status == 409, "a unit that is not its decision's is refused"
    assert tags(conn) == {"S": []}, "a refused mark tags nothing"


@budget(load="db", seconds=10)
def test_ok_on_a_partly_reviewed_cluster_tags_the_rest_without_applying_a_schema_step(site, monkeypatch):
    _, conn, app, _ = site
    decide(conn, "T", TWIN, "junk")
    _, data = api(app, "/api/dataset")
    units = {i["u"]: i["id"] for i in data["items"]}
    with db.transaction(conn):
        reviewed.set_reviewed(conn, [units[data["items"][0]["u"]]], on=True)

    def refused(conn):
        del conn
        msg = "the server applies no schema step"
        raise AssertionError(msg)

    monkeypatch.setattr(db, "apply_steps", refused)
    status, got = post(app, {"units": units, "mark": "ok", "note": ""})
    assert status == 200, "an OK on a partly reviewed cluster is saved"
    assert set(got["reviewed"].values()) == {True}, "every member is reviewed"
    assert tags(conn) == {"S": ["reviewed"], "T": ["reviewed"]}, "the rest are tagged, the tagged one left"


@budget(load="db", seconds=10)
def test_the_server_refuses_to_start_on_migrate_s_ok_marks(site):
    cfg, _, _, _ = site
    review = server.check_folder(cfg)
    mark = {"mark": "ok", "verdict": "junk", "decider": "claude", "at": AT, "note": ""}
    (review / marks.FILE).write_text(json.dumps({"u1": mark}), encoding="utf-8")
    with pytest.raises(server.RefusedError, match="backfill_reviewed"):
        server.serve(cfg, PORT)
    assert marks.read(review / marks.FILE, old_ok=True)["u1"]["mark"] == "ok", "the backfill alone reads them"


@budget(load="db", seconds=10)
def test_a_mark_on_a_decision_changed_since_the_page_loaded_is_refused(site):
    _, conn, app, _ = site
    _, data = api(app, "/api/dataset")
    item = data["items"][0]
    redecide.redecide(conn, [item["id"]], "keep", AT)  # an act writes the unit's decision anew: another id
    status, got = post(app, {"units": {item["u"]: item["id"]}, "mark": "ok", "note": ""})
    assert status == 409, "a mark is made only on the decision the person saw"
    assert "changed since" in got["error"], "it says why"


@budget(load="db", seconds=10)
def test_a_tick_carries_new_sightings_and_an_idle_refresh_is_skipped(site):
    _, conn, app, _ = site
    app.refresher.once()
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO junk_seen (series_key, kind, key, identity, first_seen, origin)
            VALUES ('S', 'block', %s, 'c2', %s, 'pipeline')""",
            (KEY, AT),
        )
    app.refresher.once()
    _, data = api(app, "/api/dataset")
    assert data["items"][0]["tc"] == 2, "a tick counts a new chapter's sighting"
    before = app.refresher.result
    app.refresher.once()
    assert app.refresher.result is before, "a refresh with nothing moved since is skipped"


@budget(load="db", seconds=10)
def test_a_decision_with_no_images_shows_its_twins(site):
    _, conn, app, _ = site
    decide(conn, "T", TWIN, "junk")
    app.refresher.once()
    _, data = api(app, "/api/dataset")
    twin = next(i for i in data["items"] if i["s"] == "T")
    assert (twin["img"], twin["t"]) == ("twin", "scan by x"), "a matching decision's kept images stand in"
    assert request(app, "GET", f"/api/image/{twin['u']}/unit") == (200, b"png"), "and are served for it"


@budget(load="db", seconds=10)
@pytest.mark.parametrize(
    ("method", "headers"),
    [
        ("GET", {"Sec_Fetch_Site": "cross-site"}),
        ("GET", {"Host": "evil.example:8765"}),
        ("POST", {"Content_Type": "text/plain"}),
        ("POST", {"Content_Type": "application/json", "Origin": "http://evil.example"}),
    ],
)
def test_cross_site_requests_are_refused(site, method, headers):
    _, _, app, _ = site
    path = "/api/dataset" if method == "GET" else "/api/mark"
    body = None if method == "GET" else {"units": [], "mark": "clear"}
    assert request(app, method, path, body, **headers)[0] == 403, "only same-host, same-origin requests are served"


@budget(load="db", seconds=10)
def test_review_folder_in_a_swept_folder_is_refused(site):
    cfg, _, _, _ = site
    cfg["paths"]["review"] = str(config.abs_path(cfg["paths"]["candidates"]) / "review")
    with pytest.raises(server.RefusedError, match=r"paths\.candidates"):
        server.check_folder(cfg)


@budget(load="db", seconds=10)
def test_a_new_fleet_version_stops_the_server(site):
    cfg, conn, app, stopped = site
    with db.transaction(conn):
        fleet.store(conn, cfg, built={"program": "newer"})
    app.refresher.once()
    assert (app.refresher.stale, stopped) == (True, [True]), "new code in the database stops the server for it"
    with pytest.raises(server.RefusedError):
        server.Refresher(cfg, lambda: None)


@budget(load="db", seconds=10)
def test_a_twin_kept_later_is_found_on_a_tick(site):
    _, conn, app, _ = site
    decide(conn, "T", TWIN, "junk")
    with db.transaction(conn):
        conn.execute("UPDATE junk_decision SET images = NULL")  # no kept images anywhere at the first refresh
    app.refresher.once()
    _, data = api(app, "/api/dataset")
    assert {i["img"] for i in data["items"]} == {"none"}, "no twin without kept images"
    decide(conn, "U", KEY, "junk")
    with db.transaction(conn):
        conn.execute("UPDATE junk_decision SET images = 'd1' WHERE series_key = 'U'")
    app.refresher.once()
    _, data = api(app, "/api/dataset")
    twin = next(i for i in data["items"] if i["s"] == "T")
    assert twin["img"] == "twin", "kept images written later give an older decision its twin"


@budget(load="db", seconds=10)
def test_a_failed_tick_makes_the_next_refresh_a_full_pass(site, monkeypatch, caplog):
    _, conn, app, _ = site
    app.refresher.once()
    decide(conn, "T", TWIN, "junk")

    def broken(state, read):
        del state, read
        msg = "tick failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(server.refresh, "tick", broken)
    with pytest.raises(RuntimeError):
        app.refresher.once()
    monkeypatch.undo()
    caplog.set_level(logging.INFO, logger="manga_pipeline.human_review")
    app.refresher.once()
    assert "refresh full pass" in caplog.text, "a map a tick may have left part way is dropped for a full pass"


@budget(load="db", seconds=10)
def test_kavita_links_name_the_series_or_why_not(site):
    _, conn, app, _ = site
    app.refresher.once()
    _, data = api(app, "/api/dataset")
    uid = data["items"][0]["u"]
    assert api(app, f"/api/kavita/{uid}") == (200, {"error": "series not linked in Kavita"}), "an unlinked series"
    with db.transaction(conn):
        conn.execute("UPDATE series SET kavita_library_id = 2, kavita_series_id = 7 WHERE name = 'S'")
    status, links = api(app, f"/api/kavita/{uid}")
    assert status == 200, "a linked series' links are served"
    assert links["series_url"].endswith("/library/2/series/7"), "the series' page in Kavita"
    assert links["chapter_url"] is None, "no chapter link without a published file"


@budget(load="db", seconds=10)
def test_a_mark_sent_after_a_restart_is_kept(site):
    cfg, _, app, _ = site
    _, data = api(app, "/api/dataset")
    item = data["items"][0]
    restarted = server.App(cfg, app.refresher, app.scorer, server.check_folder(cfg), PORT)  # has served no list yet
    status, got = post(restarted, {"units": {item["u"]: item["id"]}, "mark": "later", "note": ""})
    assert (status, got["marks"][item["u"]]["mark"]) == (200, "later"), "a mark names its decision: no list needed"


@budget(load="db", seconds=10)
def test_a_newer_twin_replaces_an_older_one(site):
    cfg, conn, app, _ = site
    decide(conn, "T", TWIN, "junk")
    app.refresher.once()  # T's twin: S's kept images d1
    folder = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED / "d2"
    folder.mkdir()
    (folder / "info.json").write_text(json.dumps({"text": "newer"}), encoding="utf-8")
    decide(conn, "U", KEY, "junk")
    with db.transaction(conn):
        conn.execute("UPDATE junk_decision SET images = 'd2' WHERE series_key = 'U'")
    app.refresher.once()
    _, data = api(app, "/api/dataset")
    twin = next(i for i in data["items"] if i["s"] == "T")
    assert (twin["img"], twin["t"]) == ("twin", "newer"), "kept images written since are matched and the newest wins"


def post_to(app, path, body):
    """Send a same-origin JSON POST to path; return (status, JSON)."""
    status, payload = request(app, "POST", path, body, Content_Type="application/json")
    return status, json.loads(payload)


@budget(load="db", seconds=10)
def test_the_list_carries_each_units_ml_state_and_the_scorers(site):
    _, _, app, _ = site
    _, data = api(app, "/api/dataset")
    assert data["items"][0]["ml"]["status"] == "pending", "a scorable unit with an image and no score: pending"
    assert data["ml_meta"]["off"] is True, "junk.ml_model empty: the page is told scoring is off"
    assert data["recovered_eligible_count"] == 0, "no recovered images: none for backfill"


@budget(load="db", seconds=10)
def test_translations_are_made_kept_and_forced(site, monkeypatch):
    cfg, _, app, _ = site
    unit_png = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED / "d1" / "unit.png"
    Image.new("RGB", (8, 8), "white").save(unit_png)
    monkeypatch.setattr(ocr, "lines", lambda _im, _device: [])  # the image holds no Korean
    sent: list[str] = []
    monkeypatch.setattr(translate, "to_english", lambda text: (sent.append(text), ("EN", "ko"))[1])
    assert post_to(app, "/api/translate", {"text": "안녕"}) == (200, {"ok": True, "english": "EN", "lang": "ko"}), (
        "any text typed in is translated"
    )
    _, data = api(app, "/api/dataset")
    uid = data["items"][0]["u"]
    status, got = post_to(app, "/api/translate", {"unit": uid})
    assert (status, got["korean"], got["text_source"]) == (200, "scan by x", "ocr_notes"), (
        "a unit's text: its kept images' OCR text"
    )
    post_to(app, "/api/translate", {"unit": uid})
    assert sent == ["안녕", "scan by x"], "a unit's translation is kept: not sent again"
    assert api(app, f"/api/item/{uid}")[1]["translation"]["english"] == "EN", "the item's details carry it"
    post_to(app, "/api/translate", {"unit": uid, "force": True})
    assert len(sent) == 3, "force sends it again"
    assert post_to(app, "/api/translate", {"unit": "nope"})[0] == 404, "an unlisted unit is not found"
    assert post_to(app, "/api/translate", {})[0] == 404, "neither text nor unit: no such request"


@budget(load="db", seconds=10)
def test_recovery_requests_are_checked(site):
    _, _, app, _ = site
    assert post_to(app, "/api/recover/nope", {})[0] == 404, "an unlisted unit is not recovered"
    assert post_to(app, "/api/precache", {"units": "u1"})[0] == 400, "a precache names a list of units"
    status, got = post_to(app, "/api/precache", {"units": []})
    assert (status, got["ok"]) == (200, True), "an empty run starts and ends"
