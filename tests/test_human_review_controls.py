"""The Status tab's controls (plan status-controls, E2): Pause, Stop runs, Resume and Rebuild.

Requests go through the handler in memory (test_human_review_server's exchange); a Rebuild's command is a fake.
"""

import json
import re
import sys
import threading
from contextlib import closing

import numpy as np
import pytest

from manga_pipeline import cli, config, db, errors, lock, pause, workflow
from manga_pipeline.junk import badges, decision_store, dossier_store, resolver_store
from scripts.human_review import dashboard, refresh, score, server

from tests.builders import add_chapter, add_series, adopted, one
from tests.test_human_review_server import HOST, request
from tests.timing import budget

CONFIG = "site.yaml"  # the --config the server was started with


class Fake:
    """A command run: records each argv, runs `effect` (may block or write), returns `reply`."""

    def __init__(self, reply=(0, "")):
        """Reply exit 0 with no output unless told otherwise."""
        self.argv: list[list[str]] = []
        self.reply = reply
        self.effect = lambda _argv: None

    def __call__(self, argv):
        """Run argv as the runner does: (exit, output)."""
        self.argv.append(argv)
        self.effect(argv)
        return self.reply


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(server.Handler, "hosts", frozenset({HOST}), raising=False)
    monkeypatch.setattr(server.Handler, "token", None, raising=False)
    cfg = adopted(tmp_path)
    refresher = server.Refresher(cfg, lambda: None)
    review = server.check_folder(cfg)
    review.mkdir()
    scorer = score.Scorer(cfg, review, lambda: refresher.result.twins)
    app = server.App(cfg, refresher, scorer, review, CONFIG)
    fake = Fake()
    app.controls = dashboard.Controls(cfg, CONFIG, lambda: db.open_database(cfg, builds=False), fake)
    with closing(db.connect(cfg)) as conn:
        yield cfg, conn, app, fake


def control(app, action, body=None):
    """POST 1 control; return (status, JSON)."""
    status, payload = request(app, "POST", f"/api/status/{action}", body or {}, Content_Type="application/json")
    return status, json.loads(payload)


# ---------------------------------------------------------------- Pause, Stop runs, Resume


@budget(load="db", seconds=10)
def test_pause_writes_the_pause_row_as_state_pause_and_a_second_keeps_the_first(site):
    _, conn, app, _ = site
    status, reply = control(app, "pause")
    assert status == 200, reply
    assert reply["paused"] == pause.paused(conn), "the meta row state pause writes"
    assert reply["stopped"] == [], "Pause stops nothing"
    status, again = control(app, "pause")
    assert (status, again["paused"]) == (200, reply["paused"]), "a pause already set is kept as it is"


@budget(load="db", seconds=10)
def test_stop_runs_terminates_a_held_part_lock_and_records_it_stopped(site):
    cfg, conn, app, _ = site
    with db.transaction(conn):
        workflow.set_meta(conn, "intake.last_start", "2026-01-01T00:00:00+00:00")
    other = db.open_database(cfg, builds=False)  # a stand-in intake run on its own session
    try:
        with lock.held(other, cfg, ("intake",), lock.SHARED, automation=True):
            assert pause.waiting(conn) == 1, "set up: 1 scheduled run holds automation"
            status, reply = control(app, "stop")
            assert status == 200, reply
            assert reply["stopped"] == ["intake"], "the run holding intake's lock is stopped"
            assert reply["waiting"] == 0, "its session ended: no scheduled run left"
            assert pause.paused(conn) is not None, "Stop runs pauses first"
            assert workflow.get_meta(conn, "intake.last_result") == "stopped", "recorded as state pause records it"
    finally:
        other.close()


@budget(load="db", seconds=10)
def test_stop_runs_with_no_run_only_pauses(site):
    _, conn, app, _ = site
    status, reply = control(app, "stop")
    assert (status, reply["stopped"]) == (200, []), "no run to stop"
    assert pause.paused(conn) is not None


@budget(load="db", seconds=10)
def test_resume_ends_the_pause_and_is_refused_as_state_resume_without_one(site):
    _, conn, app, _ = site
    control(app, "pause")
    assert control(app, "resume") == (200, {"did": "automation resumed"})
    assert pause.paused(conn) is None, "the pause row is gone"
    status, reply = control(app, "resume")
    assert (status, reply["error"]) == (409, "the automation is not paused"), "refused as state resume refuses"


@budget(load="db", seconds=10)
@pytest.mark.parametrize("action", ["pause", "stop"])
def test_with_locks_off_pause_and_stop_are_refused_as_state_pause(site, action):
    cfg, conn, app, _ = site
    cfg["lock"]["enabled"] = False
    status, reply = control(app, action)
    assert status == 409, reply
    assert reply["error"].startswith("lock.enabled is false"), "state pause's refusal"
    assert pause.paused(conn) is None, "nothing written"


@budget(load="db", seconds=10)
def test_the_cli_and_the_tab_share_the_refusals(site, capsys):
    cfg, _, _, _ = site
    with pytest.raises(errors.Refused, match=r"^the automation is not paused$"):
        cli.state_resume(cfg, cli.argparse.Namespace())
    cfg["lock"]["enabled"] = False
    refusal = "lock.enabled is false: with no locks, state pause cannot tell when the scheduled runs have ended"
    with pytest.raises(errors.Refused, match=f"^{re.escape(refusal)}$"):
        cli.state_pause(cfg, cli.argparse.Namespace(stop_runs=False))
    assert capsys.readouterr().out == "", "refused before anything is printed"


@budget(load="db", seconds=10)
def test_the_now_panel_counts_the_scheduled_runs_still_running(site):
    cfg, _, _, _ = site
    other = db.open_database(cfg, builds=False)
    try:
        with lock.held(other, cfg, ("intake",), lock.SHARED, automation=True):
            assert dashboard.snapshot(cfg)["now"]["waiting"] == 1, "pause.waiting: the scheduled run holding automation"
    finally:
        other.close()
    assert dashboard.snapshot(cfg)["now"]["waiting"] == 0


# ---------------------------------------------------------------- Rebuild


def rebuilt_by(cfg, file_id):
    """Return a fake command's effect: a rebuild chapter of file_id inserted, as `rewrite rebuild` would."""

    def effect(_argv):
        with closing(db.connect(cfg)) as conn:
            series = one(conn, "SELECT series_id FROM published_file WHERE id = %s", (file_id,))
            add_chapter(conn, series, "c9", published_file_id=file_id, download_path="staging/adopted/1/c9.cbz")

    return effect


def files(conn, n):
    """Add a series and n confirmed pipeline files; return their ids."""
    series = add_series(conn, "Alpha")
    with db.transaction(conn):
        return [
            one(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin, original)
                VALUES (%s, %s, %s, 'confirmed', 'pipeline', 'retention/x.cbz') RETURNING id""",
                (f"library/Alpha/Ch.{i}.cbz", series, f'["",null,null,{i},""]'),
            )
            for i in range(1, n + 1)
        ]


@budget(load="db", seconds=10)
def test_rebuild_runs_exactly_the_cli_line_and_marks_from_the_database(site):
    cfg, conn, app, fake = site
    first, second = files(conn, 2)
    fake.effect = rebuilt_by(cfg, first)  # prints nothing: the mark comes from the chapter it wrote
    status, reply = control(app, "rebuild", {"ids": [first, second]})
    assert status == 200, reply
    assert fake.argv == [
        [sys.executable, "-m", "manga_pipeline.cli", "--config", CONFIG, "rewrite", "rebuild", str(first), str(second)]
    ], "rewrite rebuild ID... on the server's config"
    assert reply["rebuilt"] == [first], "the file with an open rebuild chapter now"
    assert reply["opened"] == {"open": 1, "cap": cfg["export"]["rewrites_open"]}, "conversions.OPEN counts it"
    assert (reply["exit"], reply["output"]) == (0, "")


@budget(load="db", seconds=10)
def test_a_chunk_over_rebuild_max_or_not_ids_is_refused_and_runs_nothing(site, monkeypatch):
    _, _, app, fake = site
    monkeypatch.setattr(dashboard, "REBUILD_MAX", 2)
    status, reply = control(app, "rebuild", {"ids": [1, 2, 3]})
    assert (status, reply["error"]) == (409, "a chunk is 1 to 2 file ids, not 3")
    assert control(app, "rebuild", {"ids": [1, 1]}) == (409, {"error": "a chunk names a file twice"})
    assert control(app, "rebuild", {"ids": ["1"]})[0] == 400, "ids are integers"
    assert control(app, "rebuild", {"ids": []})[0] == 409, "an empty chunk"
    assert fake.argv == [], "nothing ran"


@budget(load="db", seconds=10)
def test_a_second_rebuild_while_one_runs_gets_409(site):
    _, _, app, fake = site
    entered, release = threading.Event(), threading.Event()

    def block(_argv):
        entered.set()
        release.wait(5)

    fake.effect = block
    thread = threading.Thread(target=lambda: control(app, "rebuild", {"ids": [1]}))
    thread.start()
    try:
        assert entered.wait(5), "set up: the first chunk runs"
        status, reply = control(app, "rebuild", {"ids": [2]})
        assert (status, reply["error"]) == (409, "a rebuild runs now: wait for it")
    finally:
        release.set()
        thread.join(5)
    assert len(fake.argv) == 1, "the 2nd chunk ran nothing"


@budget(load="db", seconds=10)
def test_a_timed_out_chunk_says_so(site):
    _, _, app, fake = site
    fake.reply = (None, "\ntimed out after 900 s")
    status, reply = control(app, "rebuild", {"ids": [1]})
    assert (status, reply["exit"], reply["rebuilt"]) == (200, None, [])


# ---------------------------------------------------------------- Worklist, Audit, Reach & Resolutions (PR 7.4)


def _get_json(app, path):
    status, payload = request(app, "GET", path)
    return status, json.loads(payload)


def _post_json(app, path, body):
    status, payload = request(app, "POST", path, body, Content_Type="application/json")
    return status, json.loads(payload)


def _seed_ui_file(cfg, conn, *, with_original=True):
    arr = np.full((60, 60, 3), 255, dtype=np.uint8)
    arr[10:50, 10:50] = 85
    search_kv = badges.search_key(badges.make(arr, (0, 0, 60, 60), 800, None))
    search_md5 = decision_store.search_template_id(search_kv)
    sid = add_series(conn, "Alpha")
    with db.transaction(conn):
        conn.execute("UPDATE series SET folder = '/lib/Alpha' WHERE id = %s", (sid,))
        act0 = decision_store.new_act(conn, "seed", "2026-12-01T00:00:00+00:00")
        dec = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Alpha",
                nature="junk",
                determiner="human",
                decided_at="2026-12-01T00:00:00+00:00",
                keys=(decision_store.KeySpec("template", search_kv),),
                found_by="search",
                geometry='{"kind":"paint","fill":null,"shape":false,"infill":true}',
            ),
            act_id=act0,
        )
        assert dec.decision_id is not None
        d_id = dossier_store.save_dossier(
            conn,
            dossier_store.DossierDraft(
                series_key="Alpha",
                chapter_id=None,
                content_digest="ui-dig",
                decided_at="2026-12-01T00:00:00+00:00",
                rounds=1,
                units=2,
                proposals=2,
                natures={"junk": 2},
                resolutions={"infilled": 1, "kept": 1},
                segment_version=1,
                ocr_version=None,
                document={"edit": {"version": 1, "ops": []}},
                judged_units=(
                    dossier_store.JudgedUnitDraft(
                        0, "template", search_md5, "junk", "human", dec.decision_id, None, "infilled"
                    ),
                    dossier_store.JudgedUnitDraft(
                        1, "wording", "kept ui text sample", "junk", "ml", None, None, "kept", "no_safe_seam"
                    ),
                ),
                infill_audits=(dossier_store.InfillAuditDraft(0, dec.decision_id, "infill-audit/ui-0"),),
            ),
        )
        orig = None
        if with_original:
            orig_path = config.abs_path(cfg["paths"]["retention"]) / "Alpha" / "c1.cbz"
            orig_path.parent.mkdir(parents=True, exist_ok=True)
            orig_path.write_bytes(b"orig")
            orig = config.to_stored(cfg, orig_path)
        pf_id = one(
            conn,
            """INSERT INTO published_file (series_id, library_path, identity, origin, state, original, junk_dossier)
            VALUES (%s, 'library/Alpha/c1.cbz', '["",null,null,"1",""]', 'pipeline', 'confirmed', %s, %s)
            RETURNING id""",
            (sid, orig, d_id),
        )
        conn.execute(
            """INSERT INTO sighting (series_key, identity, key_kind, key_value)
            VALUES ('Alpha', '["",null,null,"1",""]', 'template', %s)""",
            (search_md5,),
        )
    audit_dir = config.abs_path(cfg["paths"]["candidates"]) / "infill-audit" / "ui-0"
    audit_dir.mkdir(parents=True, exist_ok=True)
    png = b"\x89PNG\r\n\x1a\n"
    (audit_dir / "before.png").write_bytes(png)
    (audit_dir / "after.png").write_bytes(png)
    return dec.decision_id, d_id, pf_id, png


@budget(load="db", seconds=10)
def test_worklist_and_retry_endpoints(site):
    cfg, conn, app, _ = site
    _seed_ui_file(cfg, conn)
    resolver_store.record_attempt(conn, "Alpha", "wording", "kept ui text sample", "no_safe_geometry")
    st, data = _get_json(app, "/api/worklist")
    assert st == 200
    assert data["method_version"] == resolver_store.METHOD_VERSION
    assert len(data["items"]) == 1
    item = data["items"][0]
    assert item["attempted_current"] is True
    assert item["member_keys"] == ["kept ui text sample"]
    assert item["last_attempt"]["result"] == "no_safe_geometry"

    bad_st, _ = _post_json(
        app, "/api/worklist/retry", {"series_key": "Alpha", "key_kind": "bogus", "key_values": ["x"]}
    )
    assert bad_st == 400

    st, reply = _post_json(
        app,
        "/api/worklist/retry",
        {"series_key": "Alpha", "key_kind": "wording", "key_values": ["kept ui text sample"]},
    )
    assert (st, reply["cleared"]) == (200, 1)
    _, after = _get_json(app, "/api/worklist")
    assert after["items"][0]["attempted_current"] is False


@budget(load="db", seconds=10)
def test_audit_endpoints_and_reach_list(site):
    cfg, conn, app, _ = site
    dec_id, d_id, pf_id, png = _seed_ui_file(cfg, conn, with_original=True)
    with db.transaction(conn):
        sid = one(conn, "SELECT series_id FROM published_file WHERE id = %s", (pf_id,))
        pf_no_orig = one(
            conn,
            """INSERT INTO published_file (series_id, library_path, identity, origin, state, original)
            VALUES (%s, 'library/Alpha/c2.cbz', '["",null,null,"2",""]', 'pipeline', 'confirmed', NULL)
            RETURNING id""",
            (sid,),
        )
        conn.execute(
            "INSERT INTO reach (published_file_id, decision_id, listed_at)"
            " VALUES (%s, %s, '2026-12-01T00:00:00+00:00')",
            (pf_no_orig, dec_id),
        )

    st, data = _get_json(app, "/api/audit")
    assert st == 200
    assert [(it["dossier_id"], it["unit_no"], it["decision_id"]) for it in data["items"]] == [(d_id, 0, dec_id)]

    img_st, img_body = request(app, "GET", f"/api/audit/image/{d_id}/0/before")
    assert (img_st, img_body) == (200, png)
    miss_st, _ = request(app, "GET", f"/api/audit/image/{d_id}/99/before")
    assert miss_st == 404

    st, ans = _post_json(app, "/api/audit/answer", {"dossier_id": d_id, "unit_no": 0, "answer": "bad"})
    assert st == 200, ans
    assert ans["reached_files"] == 1
    assert ans["new_decision_id"] is not None

    dup_st, _ = _post_json(app, "/api/audit/answer", {"dossier_id": d_id, "unit_no": 0, "answer": "ok"})
    assert dup_st == 409

    gone_st, _ = request(app, "GET", f"/api/audit/image/{d_id}/0/before")
    assert gone_st == 404

    r_st, reach_data = _get_json(app, "/api/reach")
    assert r_st == 200
    assert (reach_data["count"], reach_data["with_original"], reach_data["without_original"]) == (2, 1, 1)


@budget(load="db", seconds=10)
def test_dataset_and_refresh_carry_per_decision_resolutions(site):
    cfg, conn, app, _ = site
    dec_id, _d_id, _pf_id, _png = _seed_ui_file(cfg, conn)
    app.refresher.once()
    with db.read_only_snapshot(cfg) as rconn:
        rd = refresh.read(rconn, None)
    assert rd.resolutions == {dec_id: {"infilled": 1}}
    st, data = _get_json(app, "/api/dataset")
    assert st == 200
    item = next(it for it in data["items"] if it["id"] == dec_id)
    assert item["res"] == {"infilled": 1}

    # Confirming a new dossier without touching decision/act/sighting must invalidate Refresher.once()'s WATCH.
    with db.transaction(conn):
        d2 = dossier_store.save_dossier(
            conn,
            dossier_store.DossierDraft(
                series_key="Alpha",
                chapter_id=None,
                content_digest="ui-dig-2",
                decided_at="2026-12-02T00:00:00+00:00",
                rounds=1,
                units=1,
                proposals=1,
                natures={"junk": 1},
                resolutions={"removed": 1},
                segment_version=1,
                ocr_version=None,
                document={"edit": {"version": 1, "ops": []}},
                judged_units=(
                    dossier_store.JudgedUnitDraft(
                        0, "wording", "removed wording", "junk", "claude", dec_id, None, "removed"
                    ),
                ),
            ),
        )
        conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (d2, _pf_id))
    app.refresher.once()
    _, data2 = _get_json(app, "/api/dataset")
    item2 = next(it for it in data2["items"] if it["id"] == dec_id)
    assert item2["res"] == {"removed": 1}


@budget(load="fs", seconds=5)
def test_index_html_has_pr74_controls_and_tabs():
    html = server.INDEX.read_text(encoding="utf-8")
    assert '<option value="not_scorable">ML: Not scorable (template/wording)</option>' in html
    assert 'id="scopeSel"' not in html
    assert 'data-vw="worklist"' in html
    assert 'data-vw="audit"' in html
    assert 'id="kindSel"' in html
    assert '<option value="signature">signature</option>' in html
    assert '<option value="page_end">page_end</option>' in html
