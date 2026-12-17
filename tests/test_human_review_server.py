"""The review tool's server (plan human-review, Plan B, steps 1a and 3): endpoints, folder check, stale code, access.

Requests go through the handler in memory: tests open no socket.
"""

import io
import ipaddress
import json
import logging
from contextlib import closing
from http.client import parse_headers

import pytest
from PIL import Image

from manga_pipeline import config, db, fleet
from manga_pipeline.junk import candidates, ocr, redecide, store
from scripts.human_review import dashboard, marks, mixed, mixed_tab, reviewed, score, server, translate

from tests.builders import add_series, adopted
from tests.timing import budget

AT = "2026-11-25T00:00:00+00:00"
KEY = "0f0f0f0f0f0f0f0f|0.7"
TWIN = "0f0f0f0f0f0f0f0e|0.7"  # 1 bit from KEY: the store's rule matches them
PORT = 8765
HOST = f"127.0.0.1:{PORT}"
TOKEN = "t" * server.TOKEN_MIN  # a test value, URL-safe
LAN = ipaddress.IPv4Address("192.0.2.1")  # beyond loopback, as the LXC binds
LOOPBACK = ipaddress.IPv4Address(server.HOST)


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
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(server.Handler, "hosts", frozenset({HOST}), raising=False)
    monkeypatch.setattr(server.Handler, "token", None, raising=False)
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
        tab = mixed_tab.Tab(cfg, None, mixed.Runner(cfg, review, refresher.current))
        app = server.App(cfg, refresher, scorer, review, tab)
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
        server.serve(cfg, None, PORT, LOOPBACK, [])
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
    restarted = server.App(cfg, app.refresher, app.scorer, server.check_folder(cfg), app.tab)  # no list served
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


# ---------------------------------------------------------------- acts (plan human-review, Plan B step 2, D5)

FAR = "f0f0f0f0f0f0f0f0|0.7"  # far from KEY and TWIN: no store rule matches them


def rows(conn):
    """Return every decision row, all columns, by id."""
    return {r["id"]: dict(r) for r in conn.execute("SELECT * FROM junk_decision ORDER BY id").fetchall()}


def act(app, body):
    """POST an act; return (status, JSON)."""
    return post_to(app, "/api/act", body)


def did_of(conn, series_key):
    """Return a series' active decision id."""
    return conn.execute(
        "SELECT id FROM junk_decision WHERE series_key = %s AND superseded_by IS NULL AND retired_by IS NULL",
        (series_key,),
    ).fetchone()[0]


def undo_restores(conn, app, done, before):
    """Undo act done through the tool; assert every row it changed is as it was before, all columns."""
    status, got = act(app, {"act": "undo", "undo": done})
    assert (status, got["did"]) == (200, f"undid act {done}"), "the act's Undo runs"
    after = rows(conn)
    assert {i: after[i] for i in before} == before, "Undo restores every row exactly, all columns and tags included"
    wrote = store.act_rows(conn, done, "wrote")
    assert all(after[i]["retired_by"] == got["act"] for i in wrote), "what the act wrote is retired"


@budget(load="db", seconds=10)
def test_flip_redecides_tags_the_new_row_reviewed_and_undo_restores_exactly(site):
    _, conn, app, _ = site
    with db.transaction(conn):
        reviewed.set_reviewed(conn, [did_of(conn, "S")], on=True)
    before = rows(conn)
    old = did_of(conn, "S")
    status, got = act(app, {"act": "flip", "ids": [old], "verdict": "keep"})
    assert (status, got["did"]) == (200, "re-decided keep"), "a flip re-decides at once and says so"
    new = conn.execute("SELECT * FROM junk_decision WHERE written_by = %s", (got["act"],)).fetchone()
    assert (new["verdict"], new["decider"], new["tags"]) == ("keep", "human", ["reviewed"]), (
        "the row the act wrote is a person's keep, tagged reviewed by the tool"
    )
    assert rows(conn)[old]["retired_by"] == got["act"], "the old decision is retired by the act"
    undo_restores(conn, app, got["act"], before)


@budget(load="db", seconds=10)
def test_retire_writes_nothing_and_undo_restores_exactly(site):
    _, conn, app, _ = site
    before = rows(conn)
    old = did_of(conn, "S")
    status, got = act(app, {"act": "retire", "ids": [old], "verdict": "keep"})
    assert (status, got["did"]) == (200, "retired"), "a retire runs at once"
    assert store.act_rows(conn, got["act"], "wrote") == [], "a retire writes nothing"
    assert rows(conn)[old]["retired_by"] == got["act"], "and retires the decision"
    undo_restores(conn, app, got["act"], before)


@budget(load="db", seconds=10)
def test_no_train_and_its_clear_copy_the_row_tagged_and_undo_restores_exactly(site):
    _, conn, app, _ = site
    before = rows(conn)
    status, got = act(app, {"act": "no-train", "ids": [did_of(conn, "S")]})
    assert (status, got["did"]) == (200, "no-train tag set"), "No-train runs at once"
    copy = did_of(conn, "S")
    assert rows(conn)[copy]["tags"] == ["no-train", "reviewed"], "the copy carries the tag and the tool's reviewed tag"
    undo_restores(conn, app, got["act"], before)
    act(app, {"act": "no-train", "ids": [did_of(conn, "S")]})
    marked = rows(conn)
    status, got = act(app, {"act": "clear-no-train", "ids": [did_of(conn, "S")]})
    assert (status, got["did"]) == (200, "no-train tag cleared"), "Clear no-train runs at once"
    assert rows(conn)[did_of(conn, "S")]["tags"] == ["reviewed"], "the copy has no no-train tag, reviewed by the tool"
    undo_restores(conn, app, got["act"], marked)


@budget(load="db", seconds=10)
def test_a_global_junk_flip_keeps_where_it_is_seen_and_retires_one_seen_nowhere(site):
    _, conn, app, _ = site
    decide(conn, store.GLOBAL, FAR, "junk")
    seen = did_of(conn, store.GLOBAL)
    before = rows(conn)
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO junk_seen (series_key, kind, key, identity, first_seen, origin)
            VALUES ('T', 'block', %s, 't1', %s, 'pipeline')""",
            (FAR, AT),
        )
    status, got = act(app, {"act": "flip", "ids": [seen], "verdict": "keep"})
    assert (status, got["did"]) == (200, "re-decided keep"), "a global junk seen in a series is re-decided"
    assert did_of(conn, "T") in store.act_rows(conn, got["act"], "wrote"), "a keep is written where it is seen"
    keep_unit = next(i["u"] for i in api(app, "/api/dataset")[1]["items"] if i["id"] == did_of(conn, "T"))
    assert got["units"] == [keep_unit], "the reply names the series unit it wrote: a batch link keeps it in view"
    act(app, {"act": "undo", "undo": got["act"]})
    with db.transaction(conn):
        conn.execute("DELETE FROM junk_seen WHERE series_key = 'T'")
    status, got = act(app, {"act": "flip", "ids": [seen], "verdict": "keep"})
    assert (status, got["did"]) == (200, "retired: a global junk decision seen in no series"), (
        "a global junk seen in no series is retired, and the reply says so"
    )
    assert store.act_rows(conn, got["act"], "retired") == [seen], "it is retired, nothing written"
    undo_restores(conn, app, got["act"], before)


@budget(load="db", seconds=10)
def test_a_cut_is_undone_through_the_act_that_wrote_it(site):
    _, conn, app, _ = site
    before = rows(conn)
    cut: store.Decision = {
        "series_key": "S",
        "kind": "cut",
        "key": "c1d84387cf25a7a5|0.5",
        "verdict": "junk",
        "decider": "claude",
        "decided_at": AT,
        "source": None,
        "chain": '{"below":[{"ref":[["S","c",0]],"segments":[{"h":0.5,"kind":"cut","tiles":"c1d84387cf25a7a5"}],'
        '"src":{"file":"a.cbz","sha256":"' + "ab" * 32 + '"}}]}',
    }
    with db.transaction(conn):
        wrote = store.new_act(conn, "junk cut", AT)
        written = store.write(conn, [cut], wrote)[0]
    status, got = act(app, {"act": "flip", "ids": [written], "verdict": "keep"})
    assert (status, got["error"]) == (
        409,
        f"junk decision {written} is a cut decision: it changes only by junk undo of the act that wrote it",
    ), "a Refused is shown as the program words it"
    status, got = act(app, {"act": "undo", "undo": wrote})
    assert status == 200, "a cut's Undo undoes the act that wrote it"
    after = rows(conn)
    assert after[written]["retired_by"] == got["act"], "the cut is retired"
    assert {i: after[i] for i in before} == before, "nothing else changed"


@budget(load="db", seconds=10)
def test_a_flip_refused_for_a_near_keep_names_it_as_a_blocker_and_the_retry_with_it_is_1_act(site):
    _, conn, app, _ = site
    decide(conn, "T", KEY, "keep")
    first = conn.execute("SELECT max(id) FROM junk_decision").fetchone()[0]
    decide(conn, "T", TWIN, "keep")  # near: it decides KEY too, and a keep ranks first
    twin = conn.execute("SELECT max(id) FROM junk_decision").fetchone()[0]
    before = rows(conn)
    status, got = act(app, {"act": "flip", "ids": [first], "verdict": "junk"})
    assert (status, got["blockers"]) == (409, [twin]), "the refusal names the keep that still decides the key"
    assert rows(conn) == before, "nothing is written"
    status, got = act(app, {"act": "flip", "ids": [first, *got["blockers"]], "verdict": "junk"})
    assert status == 200, "flipped with its blocker: accepted"
    assert store.act_rows(conn, got["act"], "retired") == [first, twin], "both in 1 act"
    undo_restores(conn, app, got["act"], before)
    status, got = act(app, {"act": "no-train", "ids": [999999]})
    assert (status, "blockers" in got) == (409, False), "another refusal carries no blockers"


@budget(load="db", seconds=10)
def test_a_cluster_act_is_1_act_over_its_members_all_or_none(site):
    _, conn, app, _ = site
    decide(conn, "T", TWIN, "junk")
    redecide.no_train(conn, [did_of(conn, "T")], AT)  # a person marked 1 member from the command line
    members = [did_of(conn, "S"), did_of(conn, "T")]
    before = rows(conn)
    status, got = act(app, {"act": "no-train", "ids": members})
    assert (status, got["error"]) == (409, f"junk decision {members[1]} is marked no-train already"), "1 member refuses"
    assert rows(conn) == before, "so no member is changed and nothing is written"
    status, got = act(app, {"act": "flip", "ids": members, "verdict": "keep"})
    assert status == 200, "every member can flip: the cluster flips"
    assert store.act_rows(conn, got["act"], "retired") == members, "every member in 1 act"
    wrote = store.act_rows(conn, got["act"], "wrote")
    assert [rows(conn)[i]["tags"] for i in wrote] == [["reviewed"], ["no-train", "reviewed"]], (
        "each row it wrote is reviewed; no-train carries over"
    )
    undo_restores(conn, app, got["act"], before)


@budget(load="db", seconds=10)
def test_an_act_on_stale_code_runs_nothing_and_stops_the_server(site):
    cfg, conn, app, stopped = site
    with db.transaction(conn):
        fleet.store(conn, cfg, built={"program": "newer"})
    before = rows(conn)
    status, _ = act(app, {"act": "retire", "ids": [did_of(conn, "S")], "verdict": "keep"})
    assert (status, stopped) == (503, [True]), "new code in the database refuses the act and stops the server"
    assert rows(conn) == before, "nothing is written"


@pytest.mark.parametrize(
    "body",
    [
        {"act": "nope", "ids": [1]},
        {"act": "flip", "ids": [1]},
        {"act": "flip", "ids": [], "verdict": "keep"},
        {"act": "retire", "ids": ["1"], "verdict": "keep"},
        {"act": "undo", "undo": "1"},
    ],
)
@budget(load="db", seconds=10)
def test_a_malformed_act_is_refused(site, body):
    _, conn, app, _ = site
    before = rows(conn)
    assert act(app, body)[0] == 400, "a malformed act is a bad request"
    assert rows(conn) == before, "nothing is written"


@pytest.mark.parametrize("failure", [ValueError("decision(s) [9] not active"), db.OperationalError("connection lost")])
@budget(load="db", seconds=10)
def test_an_act_whose_tag_write_fails_still_returns_its_id(site, monkeypatch, failure):
    _, conn, app, _ = site

    def fails(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(reviewed, "set_reviewed", fails)
    old = did_of(conn, "S")
    status, got = act(app, {"act": "retire", "ids": [old], "verdict": "keep"})
    assert (status, got["act"]) == (200, rows(conn)[old]["retired_by"]), "the committed act's id comes back"
    assert got["warning"].startswith("its rows are not tagged reviewed"), "with what failed"


@budget(load="db", seconds=10)
@pytest.mark.parametrize(("method", "path"), [("GET", "/"), ("GET", "/api/dataset"), ("POST", "/api/mark")])
def test_with_a_token_a_request_without_its_cookie_gets_401(site, monkeypatch, method, path):
    _, _, app, _ = site
    monkeypatch.setattr(server.Handler, "token", TOKEN)
    body = None if method == "GET" else {"units": {"u": 1}, "mark": "clear", "note": ""}
    for cookie in ({}, {"Cookie": f"{server.COOKIE}={'u' * server.TOKEN_MIN}"}, {"Cookie": "not a cookie;;="}):
        status = request(app, method, path, body, Content_Type="application/json", **cookie)[0]
        assert status == 401, f"no cookie, a wrong one or a broken header is refused: {cookie}"


@budget(load="db", seconds=10)
def test_the_token_link_sets_the_cookie_and_redirects(site, monkeypatch):
    _, _, app, _ = site
    monkeypatch.setattr(server.Handler, "token", TOKEN)
    status, head, _ = exchange(app, "GET", f"/?token={TOKEN}")
    assert (status, head["Location"]) == (303, "/"), "the link redirects to the page, the token off the address bar"
    cookie = head["Set-Cookie"]
    assert cookie.startswith(f"{server.COOKIE}={TOKEN};"), "the cookie holds the token"
    assert {"HttpOnly", "SameSite=Strict", "Path=/"} <= {p.strip() for p in cookie.split(";")}, (
        "a strict, HttpOnly cookie"
    )
    assert api(app, "/api/dataset")[0] == 401, "without the cookie still refused"
    sent = {"Cookie": f"{server.COOKIE}={TOKEN}"}
    assert request(app, "GET", "/api/dataset", **sent)[0] == 200, "with it, served"
    body = {"units": {"u": 1}, "mark": "bogus", "note": ""}
    assert request(app, "POST", "/api/mark", body, Content_Type="application/json", **sent)[0] == 400, (
        "POST passes auth"
    )
    status, head, _ = exchange(app, "GET", "/?token=" + "x" * server.TOKEN_MIN)
    assert (status, head["Set-Cookie"]) == (401, None), "a wrong token link sets nothing"


@budget(load="db", seconds=10)
def test_no_token_on_loopback_serves_without_a_cookie(site):
    _, _, app, _ = site
    assert api(app, "/api/dataset")[0] == 200, "a loopback bind with no token needs no cookie (Celestia today)"
    assert request(app, "GET", "/?token=anything")[0] == 200, "a token link then is just the page"


@budget(load="db", seconds=10)
@pytest.mark.parametrize(
    ("token", "bind", "allow", "refused"),
    [
        (None, LAN, [], "beyond loopback"),
        (10**40, LAN, [], "no text"),
        ("t" * (server.TOKEN_MIN - 1), LAN, [], "beyond loopback"),
        ("t" * server.TOKEN_MIN + "/", LAN, [], "token_urlsafe"),
        (TOKEN, LAN, ["lxc"], "no host:port"),
        (TOKEN, LAN, ["lxc:port"], "no host:port"),
        (TOKEN, LAN, [""], "no host:port"),
        (TOKEN, LAN, ["http://lxc:8765"], "no host:port"),
        (None, LOOPBACK, [], None),
        (TOKEN, LAN, ["lxc:8765", "192.0.2.1:8765"], None),
    ],
)
def test_a_start_beyond_loopback_needs_a_long_url_safe_token(site, token, bind, allow, refused):
    cfg, _, _, _ = site
    cfg["review"]["token"] = token
    if refused is None:
        assert server.check_access(cfg, bind, allow) == (token, frozenset(allow)), "a safe access starts"
        return
    with pytest.raises(server.RefusedError, match=refused):
        server.serve(cfg, None, PORT, bind, allow)


@budget(load="db", seconds=10)
def test_an_allowed_host_is_served_and_other_hosts_and_origins_are_refused(site, monkeypatch):
    _, _, app, _ = site
    monkeypatch.setattr(server.Handler, "hosts", frozenset({HOST, "lxc:8765"}))
    monkeypatch.setattr(server.Handler, "token", TOKEN)
    sent = {"Cookie": f"{server.COOKIE}={TOKEN}"}
    assert request(app, "GET", "/api/dataset", Host="lxc:8765", **sent)[0] == 200, "an --allow-host value is served"
    assert request(app, "GET", "/api/dataset", Host="evil.example:8765", **sent)[0] == 403, "another Host is refused"
    body = {"units": {"u": 1}, "mark": "bogus", "note": ""}
    status = request(
        app,
        "POST",
        "/api/mark",
        body,
        Host="lxc:8765",
        Origin="http://evil.example",
        Content_Type="application/json",
        **sent,
    )[0]
    assert status == 403, "a cross-origin POST is refused, cookie or not"


@budget(load="db", seconds=10)
def test_a_query_string_is_never_logged(site, monkeypatch, caplog):
    _, _, app, _ = site
    monkeypatch.setattr(server.Handler, "token", TOKEN)
    secret = "s" * server.TOKEN_MIN
    with caplog.at_level(logging.DEBUG):
        request(app, "GET", f"/?token={secret}")
        request(app, "GET", f"/api/dataset?token={secret}")
        request(app, "GET", f"/api/nothing?token={secret}", Cookie=f"{server.COOKIE}={TOKEN}")
        handler = server.Handler.__new__(server.Handler)
        handler.log_error("code %d, message %s", 400, f"Bad request syntax ('GET /?token={secret} HTTP/1.1')")
    assert caplog.records, "the refusals are logged"
    assert all(secret not in r.getMessage() for r in caplog.records), "no line holds the query string"


@budget(load="db", seconds=10)
def test_a_neighbour_s_cookie_the_parser_refuses_does_not_hide_the_token(site, monkeypatch):
    _, _, app, _ = site
    monkeypatch.setattr(server.Handler, "token", TOKEN)
    for neighbour in ('x={"a":1}', "a=b c", 'a="un', "a=é"):
        cookie = f"{neighbour}; {server.COOKIE}={TOKEN}"
        assert request(app, "GET", "/api/dataset", Cookie=cookie)[0] == 200, f"served beside {neighbour!r}"


@budget(load="db", seconds=10)
def test_only_1_token_on_the_page_s_address_signs_in(site, monkeypatch):
    _, _, app, _ = site
    monkeypatch.setattr(server.Handler, "token", TOKEN)
    status, head, _ = exchange(app, "GET", f"/?token={TOKEN}&token={TOKEN}")
    assert (status, head["Set-Cookie"]) == (401, None), "a repeated token is refused"
    status, head, _ = exchange(app, "GET", f"/api/dataset?token={TOKEN}")
    assert (status, head["Set-Cookie"]) == (401, None), "a token on another path signs nothing in"


@budget(load="db", seconds=10)
def test_a_host_is_matched_case_blind(site, monkeypatch):
    cfg, _, app, _ = site
    cfg["review"]["token"] = TOKEN
    _, allowed = server.check_access(cfg, LAN, ["LXC:8765"])
    monkeypatch.setattr(server.Handler, "hosts", allowed | {HOST})
    assert request(app, "GET", "/api/dataset", Host="Lxc:8765")[0] == 200, "a Host's case does not matter"


@budget(load="db", seconds=10)
def test_a_malformed_request_line_is_refused_and_logged_without_its_query(site, caplog):
    _, _, app, _ = site
    secret = "s" * server.TOKEN_MIN
    server.Handler.app = app
    handler = server.Handler.__new__(server.Handler)
    handler.rfile = io.BytesIO(f"GET /?token={secret} HTTP/1.1 extra\r\n\r\n".encode())
    handler.wfile, handler.client_address = io.BytesIO(), ("127.0.0.1", 1)
    with caplog.at_level(logging.DEBUG):
        handler.handle_one_request()
    assert handler.wfile.getvalue().split(b" ")[1] == b"400", "a bad request line gets a 400 reply"
    assert caplog.records, "and is logged"
    assert all(secret not in r.getMessage() for r in caplog.records), "without its query string"


@budget(load="db", seconds=10)
def test_the_mark_button_sets_the_mixed_mark_tagged_reviewed_and_undo_restores_exactly(site):
    _, conn, app, _ = site
    before = rows(conn)
    old = did_of(conn, "S")
    status, got = act(app, {"act": "mixed", "ids": [old], "note": "credit over the title"})
    assert (status, got["did"]) == (200, "mixed mark set"), "the Mark button runs redecide.mixed at once"
    new = conn.execute("SELECT * FROM junk_decision WHERE written_by = %s", (got["act"],)).fetchone()
    assert (new["verdict"], new["mixed_note"]) == ("keep", "credit over the title"), "a keep with the note"
    assert sorted(new["tags"]) == ["no-train", "reviewed"], "no-train, and tagged reviewed by the tool"
    _, listed = api(app, "/api/dataset")
    assert [i["mx"] for i in listed["items"] if i["id"] == new["id"]] == ["credit over the title"], "the list shows it"
    undo_restores(conn, app, got["act"], before)


@budget(load="db", seconds=10)
def test_a_mark_with_no_note_is_refused_as_the_program_words_it(site):
    _, conn, app, _ = site
    status, got = act(app, {"act": "mixed", "ids": [did_of(conn, "S")], "note": " "})
    assert status == 409, "refused"
    assert "note" in got["error"], "with the program's words"


@budget(load="db", seconds=10)
def test_the_mixed_tab_lists_open_marks_and_its_buttons_answer(site):
    _, conn, app, _ = site
    act(app, {"act": "mixed", "ids": [did_of(conn, "S")], "note": "credit over the title"})
    status, listed = api(app, "/api/mixed")
    assert status == 200, "the tab's list is served"
    (mark,) = listed["marks"]
    assert (mark["note"], mark["files"]) == ("credit over the title", []), "the open mark, no file found"
    assert listed["retention_days"] == app.cfg["export"]["retention_days"], "the retention window shown"
    status, reply = post_to(app, "/api/mixed/apply", {"unit": mark["unit"], "file": 1})
    assert (status, reply["error"]) == (409, "only a proposed cut is applied: reload"), "a button's refusal shown"
    status, _ = post_to(app, "/api/mixed/apply", {"unit": mark["unit"]})
    assert status == 400, "a body with no file is refused"
    status, _ = request(app, "GET", f"/api/mixed/preview/{mark['unit']}/1/cut.png")
    assert status == 404, "a preview no pair lists is not served"


@budget(load="db")
def test_status_routes_serve_the_tab_and_refuse_an_unknown_range(site):
    _, _, app, _ = site
    status, body = request(app, "GET", "/api/status")
    assert status == 200, "the Now panel, workers and stages"
    assert {"at", "now", "workers", "stages"} <= set(json.loads(body)), "the snapshot's parts"
    status, body = request(app, "GET", "/api/status/charts/30d")
    assert status == 200, "the charts of a range"
    assert set(json.loads(body)["charts"]) == set(dashboard.CHARTS), "every chart"
    status, _ = request(app, "GET", "/api/status/charts/1y")
    assert status == 404, "a range the tab does not offer"


@budget(load="db", seconds=10)
def test_a_batch_link_s_ids_resolve_to_their_units_active_or_not_and_the_missing_are_listed(site):
    _, conn, app, _ = site
    decide(conn, "T", TWIN, "keep")
    old = did_of(conn, "S")
    act(app, {"act": "flip", "ids": [old], "verdict": "keep"})
    new, other = did_of(conn, "S"), did_of(conn, "T")
    units = {i["id"]: i["u"] for i in api(app, "/api/dataset")[1]["items"]}
    status, got = post_to(app, "/api/units", {"ids": [old, new, other, 999999, old]})
    assert status == 200, "a list of decision ids is resolved"
    assert got["units"] == {str(old): units[new], str(new): units[new], str(other): units[other]}, (
        "each id's unit, an inactive decision's too: a unit never changes"
    )
    assert got["missing"] == [999999], "an id with no decision is listed as not found"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"ids": []},
        {"ids": "1,2"},
        {"ids": [0]},
        {"ids": [-1]},
        {"ids": ["1"]},
        {"ids": [1.0]},
        {"ids": [True]},
        {"ids": [2**63]},
    ],
)
@budget(load="db", seconds=10)
def test_a_batch_link_s_ids_that_are_not_positive_whole_numbers_are_refused(site, body):
    _, _, app, _ = site
    status, got = post_to(app, "/api/units", body)
    assert (status, got["error"]) == (400, "ids: a list of positive decision ids"), "a bad body is a bad request"


@budget(load="db", seconds=10)
def test_a_batch_link_over_units_max_ids_is_refused_and_a_get_is_not_served(site, monkeypatch):
    _, _, app, _ = site
    monkeypatch.setattr(server, "UNITS_MAX", 2)
    status, got = post_to(app, "/api/units", {"ids": [1, 2, 3]})
    assert (status, got["error"]) == (400, "3 ids: a link takes at most 2; split the list"), "too many ids: refused"
    assert post_to(app, "/api/units", {"ids": [1, 2]})[0] == 200, "UNITS_MAX ids are resolved"
    assert request(app, "GET", "/api/units")[0] == 404, "the route takes a POST only"
