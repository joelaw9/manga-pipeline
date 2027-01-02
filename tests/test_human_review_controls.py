"""The Status tab's controls: Pause, Stop runs, Resume and Rebuild.

Requests go through the handler in memory (test_human_review_server's exchange); a Rebuild's command is a fake.
"""

import json
import shutil
import subprocess
import sys
import threading
from contextlib import closing
from html.parser import HTMLParser

import numpy as np
import pytest

from manga_pipeline import cli, config, db, errors, lock, pause, settings
from manga_pipeline.junk import badges, decision_store, dossier_store, resolver_store
from scripts.human_review import commands, dashboard, refresh, score, server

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
        db.meta_set(conn, "intake.last_start", "2026-01-01T00:00:00+00:00")
    other = db.open_database(cfg, builds=False)  # a stand-in intake run on its own session
    try:
        with lock.held(other, ("intake",), lock.SHARED, automation=True):
            assert pause.waiting(conn) == 1, "set up: 1 scheduled run holds automation"
            status, reply = control(app, "stop")
            assert status == 200, reply
            assert reply["stopped"] == ["intake"], "the run holding intake's lock is stopped"
            assert reply["waiting"] == 0, "its session ended: no scheduled run left"
            assert pause.paused(conn) is not None, "Stop runs pauses first"
            assert db.meta_get(conn, "intake.last_result") == "stopped", "recorded as state pause records it"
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
def test_the_cli_and_the_tab_share_the_refusals(site, capsys):
    cfg, _, _, _ = site
    with pytest.raises(errors.Refused, match=r"^the automation is not paused$"):
        cli.state_resume(cfg, cli.argparse.Namespace())
    assert capsys.readouterr().out == "", "refused before anything is printed"


@budget(load="db", seconds=10)
def test_the_now_panel_counts_the_scheduled_runs_still_running(site):
    cfg, _, _, _ = site
    other = db.open_database(cfg, builds=False)
    try:
        with lock.held(other, ("intake",), lock.SHARED, automation=True):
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


# ---------------------------------------------------------------- Worklist, Audit, Reach & Resolutions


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
def test_audit_api_lists_rule_infill_with_null_decision_and_answers_bad(site):
    """Rule infill audits serialize decision_id=null with judged_unit.rule and accept bad with no reach row."""
    cfg, conn, app, _ = site
    sid = add_series(conn, "Alpha")
    with db.transaction(conn):
        pf_id = one(
            conn,
            """INSERT INTO published_file (series_id, library_path, identity, origin, state, original)
            VALUES (%s, 'library/Alpha/c-rule.cbz', '["",null,null,"9",""]', 'pipeline', 'confirmed', NULL)
            RETURNING id""",
            (sid,),
        )
        rel = "infill-audit/rule-ui-0"
        folder = config.abs_path(cfg["paths"]["candidates"]) / rel
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "before.png").write_bytes(b"b")
        (folder / "after.png").write_bytes(b"a")
        d_id = dossier_store.save_dossier(
            conn,
            dossier_store.DossierDraft(
                series_key="Alpha",
                chapter_id=None,
                content_digest="rule-d",
                decided_at="2026-12-27T00:00:00+00:00",
                rounds=1,
                units=1,
                proposals=0,
                natures={"junk": 1},
                resolutions={"infilled": 1},
                segment_version=1,
                ocr_version="v1",
                document={"edit": {"version": 1, "ops": []}},
                judged_units=(
                    dossier_store.JudgedUnitDraft(
                        0,
                        "signature",
                        "k",
                        "junk",
                        "rule",
                        decision_id=None,
                        rule="ocr_stamp:asura",
                        resolution="infilled",
                    ),
                ),
                infill_audits=(dossier_store.InfillAuditDraft(0, None, rel),),
            ),
        )
        conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (d_id, pf_id))

    st, data = _get_json(app, "/api/audit")
    assert st == 200
    assert [(it["dossier_id"], it["unit_no"], it["decision_id"], it["rule"]) for it in data["items"]] == [
        (d_id, 0, None, "ocr_stamp:asura")
    ]
    st, ans = _post_json(app, "/api/audit/answer", {"dossier_id": d_id, "unit_no": 0, "answer": "bad"})
    assert st == 200, ans
    assert (ans["act_id"], ans["new_decision_id"], ans["reached_files"]) == (None, None, 0)


@budget(load="db", seconds=10)
def test_status_ml_endpoint_returns_null_when_off_and_object_when_on(site, monkeypatch):
    _, _, app, _ = site
    st_off, body_off = _get_json(app, "/api/status/ml")
    assert (st_off, body_off) == (200, None)

    sample = {
        "model_id": "clip_x",
        "auto_junk": True,
        "trained_at": "2026-12-10T00:00:00+00:00",
        "error": None,
        "decisions_since": 4,
        "missing_embeddings": 2,
        "audit": [],
    }
    monkeypatch.setattr(dashboard, "ml_status", lambda _cfg: sample)
    st_on, body_on = _get_json(app, "/api/status/ml")
    assert (st_on, body_on) == (200, sample)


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


class _ScriptExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_script = False
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script":
            self._in_script = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self.parts.append(data)


def _index_script() -> str:
    parser = _ScriptExtractor()
    parser.feed(server.INDEX.read_text(encoding="utf-8"))
    assert parser.parts, "scripts/human_review/index.html must contain an inline <script>"
    return "\n".join(parser.parts)


def _run_index_js(driver_js: str) -> dict[str, object]:
    """Execute the real inline script from `index.html` in a Node vm context and return JSON from `driver_js`."""
    script_src = _index_script()
    # Strip the auto-boot tail (`readHash();\nreloadDataset();`) so the test drives state cleanly.
    boot = "readHash();\nreloadDataset();"
    assert boot in script_src, "expected boot tail in index.html script"
    body_src = script_src.replace(boot, "")
    harness = (
        r"""
const vm = require("vm");
const fs = require("fs");
const src = fs.readFileSync(0, "utf8");
const elements = new Map();
function makeEl(id) {
  return {
    id,
    value: "",
    innerHTML: "",
    textContent: "",
    disabled: false,
    title: "",
    dataset: {},
    classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } },
    querySelectorAll() { return []; },
    querySelector() { return null; },
  };
}
const storage = new Map();
const confirms = [];
const sandbox = {
  console,
  JSON,
  Set,
  Map,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Math,
  Date,
  URLSearchParams,
  setTimeout: () => 0,
  clearTimeout: () => {},
  setInterval: () => 0,
  clearInterval: () => {},
  confirm: (msg) => { confirms.push(msg); return true; },
  alert: () => {},
  fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
  localStorage: {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  },
  location: { hash: "" },
  history: { pushState() {}, replaceState() {} },
  window: { addEventListener() {}, scrollTo() {} },
  document: {
    body: { classList: { toggle() {}, add() {}, remove() {} } },
    activeElement: null,
    getElementById: (id) => {
      if (!elements.has(id)) elements.set(id, makeEl(id));
      return elements.get(id);
    },
    querySelectorAll: () => [],
    querySelector: () => null,
    addEventListener() {},
  },
  Image: function () {},
  __confirms: confirms,
  __elements: elements,
};
vm.createContext(sandbox);
vm.runInContext(src, sandbox);
"""
        + driver_js
    )
    node = shutil.which("node")
    assert node is not None, "Node.js binary not found on PATH"
    proc = subprocess.run(
        [node, "-e", harness],
        input=body_src,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"node failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
    return json.loads(proc.stdout)


@budget(load="fs", seconds=5)
def test_index_html_wires_gallery_flip_contains_junk():
    """Verifies `index.html` uses shared `flipTargets`/`flipButtonsHtml` and holds no binary `flipTo`."""
    script = _index_script()
    assert 'const NATURES = ["content", "junk", "contains junk"];' in script
    assert "function flipTargets(" in script
    assert "function flipButtonsHtml(" in script
    assert "flipButtonsHtml(item, rep, ids)" in script
    assert "function selFlip(to)" in script
    assert "function flipTo(" not in script


@budget(load="subprocess", seconds=5)
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_gallery_cards_stage_flip_contains_junk_and_respect_guards():
    """Executes `index.html` Gallery card rendering and `actOn` staging for all 3 verdicts, search, and clusters."""
    driver = r"""
const out = vm.runInContext(`(() => {
  function dec(id, verdict, opts = {}) {
    return {
      id,
      unit: "u" + id,
      cluster_id: opts.cluster_id ?? id,
      verdict,
      kind: opts.kind ?? "signature",
      decider: "claude",
      series_key: "S" + id,
      decided_at: "2026-12-01",
      source: null,
      has_chain: false,
      credit: false,
      bundle: false,
      no_train: false,
      tags: [],
      written_by: null,
      direct_chapters: 1,
      agreed_chapters: 0,
      total_chapters: 1,
      total_series: 1,
      cluster_chapters: 1,
      cluster_series: 1,
      top_series: [],
      img_source: "own",
      ocr_text: "",
      pending: false,
      ml: { status: "no_image", prob: null },
      subject: null,
      origin: null,
      subject_disagrees: false,
      found_by: opts.found_by ?? null,
      resolutions: {},
    };
  }
  const d1 = dec(1, "content");
  const d2 = dec(2, "junk");
  const d3 = dec(3, "contains junk");
  const d4 = dec(4, "junk", { found_by: "search", kind: "template" });
  const d5 = dec(5, "junk", { cluster_id: 50 });
  const d6 = dec(6, "junk", { cluster_id: 50 });
  DATA = {
    database_id: "db1",
    decisions: { "1": d1, "2": d2, "3": d3, "4": d4, "5": d5, "6": d6 },
    clusters: [
      { cluster_id: 50, rep_id: 5, member_ids: [5, 6], verdict: "junk", kinds: ["signature"], deciders: ["claude"],
        series_key: "S5", total_chapters: 2, total_series: 2, direct_chapters: 2, agreed_chapters: 0,
        top_series: [], img_source: "own", ocr_text: "", ml: { status: "no_image", prob: null }, resolutions: {} },
    ],
    marks: {},
    refresh: { done: true, at: "now" },
    ml_meta: { off: true, done: true },
    subjects: [],
    origins: [],
    tags: ["hard"],
  };
  loadStaged("db1");
  UI.view = "gallery";
  UI.mode = "individual";
  UI.status = "all";
  FILTERED = [d1, d2, d3, d4];
  PAGE = 0;

  function cardActions(html) {
    const cards = html.split('<div class="g-card ').slice(1);
    return cards.map(c => c.split('<div class="g-actions"')[1].split('</div>')[0]);
  }

  renderGallery();
  const initialActions = cardActions(document.getElementById("app").innerHTML);

  // Stage an OK mark on #2, then flip #2 -> contains junk: must clear mark and set STAGED.acts["2"].flip.
  stageMark([2], "ok", "", false);
  const hadMarkBeforeFlip = !!STAGED.marks["u2"];
  actOn([2], "flip", "contains junk");
  const afterContainsJunk = {
    act: STAGED.acts["2"] ? { ...STAGED.acts["2"] } : null,
    mark: STAGED.marks["u2"] || null,
    html: document.getElementById("app").innerHTML,
  };
  const actionsAfterCj = cardActions(afterContainsJunk.html)[1];

  // Switching flip target #2 -> content moves staged-active and updates STAGED.acts["2"].flip.
  actOn([2], "flip", "content");
  const afterSwitchToContent = {
    act: STAGED.acts["2"] ? { ...STAGED.acts["2"] } : null,
    actions: cardActions(document.getElementById("app").innerHTML)[1],
  };

  // No-op flip to own verdict (#3 is already contains junk) is pruned cleanly.
  actOn([3], "flip", "contains junk");
  const noopAct = STAGED.acts["3"] || null;

  // Cluster mode: rendered card button passes [5,6], confirms once, stages both members, and highlights button.
  UI.mode = "clusters";
  FILTERED = DATA.clusters;
  renderGallery();
  const clusterActionsBefore = cardActions(document.getElementById("app").innerHTML)[0];
  const confirmsBefore = __confirms.length;
  actOn([5, 6], "flip", "contains junk");
  const clusterActionsAfter = cardActions(document.getElementById("app").innerHTML)[0];
  const clusterResult = {
    confirmed: __confirms.length - confirmsBefore,
    act5: STAGED.acts["5"] ? { ...STAGED.acts["5"] } : null,
    act6: STAGED.acts["6"] ? { ...STAGED.acts["6"] } : null,
    actionsBefore: clusterActionsBefore,
    actionsAfter: clusterActionsAfter,
  };

  // Focus view parity: actButtonsHtml uses the same flipTargets helper for all 3 verdicts.
  UI.mode = "individual";
  const focusBtns = {
    content: actButtonsHtml(d1, d1, [1]),
    junk: actButtonsHtml(d2, d2, [2]),
    cj: actButtonsHtml(d3, d3, [3]),
  };

  return {
    initialActions,
    hadMarkBeforeFlip,
    afterContainsJunkAct: afterContainsJunk.act,
    afterContainsJunkMark: afterContainsJunk.mark,
    actionsAfterCj,
    hasStagedBadge: afterContainsJunk.html.includes("staged: flip → contains junk"),
    afterSwitchToContent,
    noopAct,
    clusterResult,
    focusBtns,
  };
})()`, sandbox);
process.stdout.write(JSON.stringify(out));
"""
    got = _run_index_js(driver)
    initial = got["initialActions"]
    assert isinstance(initial, list)
    assert len(initial) == 4
    c_act, j_act, cj_act, search_act = initial

    # Content card: Flip -> junk and Flip -> contains junk (never Flip -> content).
    assert "Flip → junk" in c_act
    assert "Flip → contains junk" in c_act
    assert "Flip → content" not in c_act

    # Junk card: Flip -> content and Flip -> contains junk (never Flip -> junk).
    assert "Flip → content" in j_act
    assert "Flip → contains junk" in j_act
    assert "Flip → junk" not in j_act

    # Contains junk card: Flip -> content and Flip -> junk (never Flip -> contains junk).
    assert "Flip → content" in cj_act
    assert "Flip → junk" in cj_act
    assert "Flip → contains junk" not in cj_act

    # Search card: no flip buttons at all.
    assert "Flip →" not in search_act

    # Staging flip -> contains junk clears conflicting mark, sets STAGED.acts, highlights only that button.
    assert got["hadMarkBeforeFlip"] is True
    assert got["afterContainsJunkAct"] == {"flip": "contains junk"}
    assert got["afterContainsJunkMark"] is None
    assert got["hasStagedBadge"] is True
    assert "btn flip staged-active\" onclick=\"actOn([2], 'flip', 'contains junk')\"" in str(got["actionsAfterCj"])
    assert "btn flip\" onclick=\"actOn([2], 'flip', 'content')\"" in str(got["actionsAfterCj"])

    # Switching flip target updates STAGED.acts and moves staged-active.
    switched = got["afterSwitchToContent"]
    assert isinstance(switched, dict)
    assert switched["act"] == {"flip": "content"}
    assert "btn flip staged-active\" onclick=\"actOn([2], 'flip', 'content')\"" in str(switched["actions"])
    assert "btn flip\" onclick=\"actOn([2], 'flip', 'contains junk')\"" in str(switched["actions"])

    # Pruning no-op flip and cluster confirmation + rendered cluster card actions.
    assert got["noopAct"] is None
    cluster = got["clusterResult"]
    assert isinstance(cluster, dict)
    assert cluster["confirmed"] == 1
    assert cluster["act5"] == {"flip": "contains junk"}
    assert cluster["act6"] == {"flip": "contains junk"}
    assert "btn flip\" onclick=\"actOn([5,6], 'flip', 'contains junk')\"" in str(cluster["actionsBefore"])
    assert "btn flip staged-active\" onclick=\"actOn([5,6], 'flip', 'contains junk')\"" in str(cluster["actionsAfter"])

    # Focus view parity via shared flipTargets helper.
    focus = got["focusBtns"]
    assert isinstance(focus, dict)
    assert "Flip → junk" in focus["content"]
    assert "Flip → contains junk" in focus["content"]
    assert "Flip → content" not in focus["content"]
    assert "Flip → content" in focus["junk"]
    assert "Flip → contains junk" in focus["junk"]
    assert "Flip → junk" not in focus["junk"]
    assert "Flip → content" in focus["cj"]
    assert "Flip → junk" in focus["cj"]
    assert "Flip → contains junk" not in focus["cj"]


@budget(load="subprocess", seconds=5)
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_gallery_bulk_selection_bar_and_sel_flip_contains_junk():
    """Executes `selBarHtml` and `selFlip` across single, mixed, all-3, and search selections."""
    driver = r"""
const out = vm.runInContext(`(() => {
  function dec(id, verdict, found_by = null) {
    return {
      id, unit: "u" + id, cluster_id: id, verdict, kind: "signature", decider: "claude",
      series_key: "S" + id, decided_at: "2026-12-01", source: null, has_chain: false,
      credit: false, bundle: false, no_train: false, tags: [], written_by: null,
      direct_chapters: 1, agreed_chapters: 0, total_chapters: 1, total_series: 1,
      cluster_chapters: 1, cluster_series: 1, top_series: [], img_source: "own",
      ocr_text: "", pending: false, ml: { status: "no_image", prob: null },
      subject: null, origin: null, subject_disagrees: false, found_by, resolutions: {},
    };
  }
  const d1 = dec(1, "content");
  const d2 = dec(2, "junk");
  const d3 = dec(3, "contains junk");
  const d4 = dec(4, "junk", "search");
  DATA = {
    database_id: "db2",
    decisions: { "1": d1, "2": d2, "3": d3, "4": d4 },
    clusters: [],
    marks: {},
    refresh: { done: true, at: "now" },
    ml_meta: { off: true, done: true },
    subjects: [],
    origins: [],
    tags: [],
  };
  loadStaged("db2");
  UI.view = "gallery";
  UI.mode = "individual";
  UI.status = "all";
  FILTERED = [d1, d2, d3, d4];

  function barFor(ids) {
    SELECTED = new Set(ids);
    return selBarHtml();
  }

  const bars = {
    contentOnly: barFor([1]),
    junkOnly: barFor([2]),
    cjOnly: barFor([3]),
    mixedContentJunk: barFor([1, 2]),
    mixedContentCj: barFor([1, 3]),
    mixedJunkCj: barFor([2, 3]),
    mixedAllThree: barFor([1, 2, 3]),
    withSearch: barFor([2, 4]),
  };

  // Guard refuses invalid target, already-contains-junk, and search selections without prompting confirm.
  const c0 = __confirms.length;
  SELECTED = new Set([1]);
  selFlip("bogus");
  SELECTED = new Set([1, 3]);
  selFlip("contains junk");
  SELECTED = new Set([1, 4]);
  selFlip("contains junk");
  const guardConfirmed = __confirms.length - c0;
  const guardStaged = { ...STAGED.acts };

  // Bulk flip mixed [content, junk] -> contains junk clears marks, stages both, and clears selection.
  stageMark([1], "ok", "", false);
  SELECTED = new Set([1, 2]);
  selFlip("contains junk");
  const afterBulkActs = { ...STAGED.acts };
  const afterBulkMarks = { ...STAGED.marks };
  const afterBulkSelected = [...SELECTED];

  // Cluster mode bulk selection stages every cluster member decision id.
  const d5 = dec(5, "junk");
  const d6 = dec(6, "junk");
  d5.cluster_id = 50;
  d6.cluster_id = 50;
  DATA.decisions["5"] = d5;
  DATA.decisions["6"] = d6;
  DATA.clusters = [
    { cluster_id: 50, rep_id: 5, member_ids: [5, 6], verdict: "junk", kinds: ["signature"], deciders: ["claude"],
      series_key: "S5", total_chapters: 2, total_series: 2, direct_chapters: 2, agreed_chapters: 0,
      top_series: [], img_source: "own", ocr_text: "", ml: { status: "no_image", prob: null }, resolutions: {} },
  ];
  UI.mode = "clusters";
  FILTERED = DATA.clusters;
  SELECTED = new Set([50]);
  const clusterBar = selBarHtml();
  selFlip("contains junk");

  return {
    bars,
    guardConfirmed,
    guardStaged,
    afterBulkActs,
    afterBulkMarks,
    afterBulkSelected,
    clusterBar,
    clusterActs: { "5": STAGED.acts["5"] || null, "6": STAGED.acts["6"] || null },
    clusterSelectedAfter: [...SELECTED],
  };
})()`, sandbox);
process.stdout.write(JSON.stringify(out));
"""
    got = _run_index_js(driver)
    bars = got["bars"]
    assert isinstance(bars, dict)

    assert "selFlip('junk')" in bars["contentOnly"]
    assert "selFlip('contains junk')" in bars["contentOnly"]
    assert "selFlip('content')" not in bars["contentOnly"]

    assert "selFlip('content')" in bars["junkOnly"]
    assert "selFlip('contains junk')" in bars["junkOnly"]
    assert "selFlip('junk')" not in bars["junkOnly"]

    assert "selFlip('content')" in bars["cjOnly"]
    assert "selFlip('junk')" in bars["cjOnly"]
    assert "selFlip('contains junk')" not in bars["cjOnly"]

    assert "selFlip('contains junk')" in bars["mixedContentJunk"]
    assert "selFlip('content')" not in bars["mixedContentJunk"]
    assert "selFlip('junk')" not in bars["mixedContentJunk"]

    assert "selFlip('junk')" in bars["mixedContentCj"]
    assert "selFlip('contains junk')" not in bars["mixedContentCj"]

    assert "selFlip('content')" in bars["mixedJunkCj"]
    assert "selFlip('contains junk')" not in bars["mixedJunkCj"]

    assert "disabled" in bars["mixedAllThree"]
    assert "Flip (mixed verdicts)" in bars["mixedAllThree"]

    assert "disabled" in bars["withSearch"]
    assert "Flip (holds a search decision)" in bars["withSearch"]

    assert got["guardConfirmed"] == 0
    assert got["guardStaged"] == {}
    assert got["afterBulkActs"] == {"1": {"flip": "contains junk"}, "2": {"flip": "contains junk"}}
    assert got["afterBulkMarks"] == {}
    assert got["afterBulkSelected"] == []
    assert "selFlip('contains junk')" in str(got["clusterBar"])
    assert got["clusterActs"] == {"5": {"flip": "contains junk"}, "6": {"flip": "contains junk"}}
    assert got["clusterSelectedAfter"] == []


def _run_gallery_preload_js(driver_js: str):
    """Execute the real inline script from `index.html` with fake timers and `Image` in Node vm."""
    script_src = _index_script()
    boot = "readHash();\nreloadDataset();"
    assert boot in script_src, "expected boot tail in index.html script"
    body_src = script_src.replace(boot, "")
    harness = r"""
const vm = require("vm");
const fs = require("fs");
const src = fs.readFileSync(0, "utf8");
const elements = new Map();
function makeEl(id) {
  return {
    id,
    value: "",
    innerHTML: "",
    textContent: "",
    disabled: false,
    title: "",
    dataset: {},
    classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } },
    querySelectorAll() { return []; },
    querySelector() { return null; },
  };
}
let nextTimerId = 1;
const timers = new Map();
const clearedTimers = [];
const images = [];
let activeImages = 0;
let maxActiveImages = 0;
class FakeImage {
  constructor() {
    this._src = "";
    this._settled = false;
    this.aborted = false;
    this.onload = null;
    this.onerror = null;
  }
  get src() { return this._src; }
  set src(v) {
    const next = String(v);
    if (next.startsWith("data:")) {
      if (!this._settled) {
        this._settled = true;
        this.aborted = true;
        activeImages -= 1;
      }
      this._src = next;
      return;
    }
    this._src = next;
    activeImages += 1;
    if (activeImages > maxActiveImages) maxActiveImages = activeImages;
    images.push(this);
  }
  finish(ok = true) {
    if (this._settled) return;
    this._settled = true;
    activeImages -= 1;
    const cb = ok ? this.onload : this.onerror;
    if (typeof cb === "function") cb();
  }
}
const storage = new Map();
const sandbox = {
  console,
  JSON,
  Set,
  Map,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Math,
  Date,
  URLSearchParams,
  setTimeout: (fn, ms) => {
    const id = nextTimerId++;
    timers.set(id, { fn, ms });
    return id;
  },
  clearTimeout: (id) => {
    if (timers.delete(id)) clearedTimers.push(id);
  },
  setInterval: () => 0,
  clearInterval: () => {},
  confirm: () => true,
  alert: () => {},
  fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
  localStorage: {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  },
  location: { hash: "" },
  history: { pushState() {}, replaceState() {} },
  window: { addEventListener() {}, scrollTo() {} },
  document: {
    body: { classList: { toggle() {}, add() {}, remove() {} } },
    activeElement: null,
    getElementById: (id) => {
      if (!elements.has(id)) elements.set(id, makeEl(id));
      return elements.get(id);
    },
    querySelectorAll: () => [],
    querySelector: () => null,
    addEventListener() {},
  },
  Image: FakeImage,
  __timers: timers,
  __clearedTimers: clearedTimers,
  __images: images,
  __elements: elements,
  __stats: () => ({ activeImages, maxActiveImages }),
  __flushTimers: () => {
    const pending = [...timers.entries()];
    timers.clear();
    for (const [, entry] of pending) entry.fn();
  },
  __resetStats: () => {
    images.length = 0;
    activeImages = 0;
    maxActiveImages = 0;
  },
};
vm.createContext(sandbox);
vm.runInContext(src, sandbox);
"""
    node = shutil.which("node")
    assert node is not None, "Node.js binary not found on PATH"
    proc = subprocess.run(
        [node, "-e", harness],
        input=body_src + "\n(() => {\n" + driver_js + "\n})();\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"node failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
    return json.loads(proc.stdout)


@budget(load="subprocess", seconds=10)
def test_gallery_preload_defers_caps_concurrency_and_skips_imageless():
    """Gallery preloads only PAGE+1 unit thumbnails after a delay, capped at concurrency limit, skipping imageless."""
    driver = r"""
const items = [];
for (let i = 1; i <= 60; i++) {
  const img = (i === 27 || i === 30) ? "none" : "own";
  const it = {
    u: "u" + i, id: i, s: "S" + i, k: "signature", v: "junk", d: "claude",
    sb: null, or: null, sd: false, fb: null, at: "2026-12-01", src: null,
    tg: [], wb: null, img, t: "", p: false,
    ml: { status: "pending", ml_verdict: null, prob: null, lin_prob: null },
    res: {}, tc: 100 - i, ts: 1, dc: 1, ac: 0, cl: i, cc: 100 - i, cs: 1,
  };
  if (i === 1) it.iv = 3;
  if (i === 26) it.iv = 2;
  items.push(it);
}
DATA = adapt({
  database_id: "db1", img_epoch: "ep1", items, marks: {},
  refresh: { done: true, at: "", error: "" }, ml_meta: { off: true, done: true },
  recovered_eligible_count: 0, subjects: [], origins: [], tags: [],
});
STATE = statesOf(DATA);
UI.view = "gallery";
UI.mode = "individual";
applyFilters(false);

const beforeTimerCount = __images.length;
const pendingTimerMs = [...__timers.values()].map(t => t.ms);
const galleryHtml = __elements.get("app").innerHTML;

__flushTimers();
const afterTimerStarted = __images.map(im => im.src);
const afterTimerActive = __stats().activeImages;

let step = 0;
while (step < __images.length && step < 100) {
  const im = __images[step];
  // Alternate onload and onerror so both paths advance the queue.
  im.finish(step % 2 === 0);
  step += 1;
}

console.log(JSON.stringify({
  beforeTimerCount,
  pendingTimerMs,
  galleryHasEpochVer: galleryHtml.includes('/api/image/u1/unit?v=ep1-3'),
  galleryHasEpoch: galleryHtml.includes('/api/image/u2/unit?v=ep1'),
  afterTimerStarted,
  afterTimerActive,
  allStarted: __images.map(im => im.src),
  stats: __stats(),
  preloadAfterDrain: GALLERY_PRELOAD,
  concurrency: GALLERY_PRELOAD_CONCURRENCY,
}));
"""
    got = _run_gallery_preload_js(driver)
    assert got["beforeTimerCount"] == 0, "preload must be deferred so current page thumbnails start first"
    assert len(got["pendingTimerMs"]) == 1
    assert got["pendingTimerMs"][0] > 0
    assert got["galleryHasEpochVer"] is True, "gallery thumbnails must include epoch and recovery version"
    assert got["galleryHasEpoch"] is True, "gallery thumbnails must include server img_epoch"
    assert got["afterTimerActive"] == got["concurrency"]
    assert got["afterTimerStarted"] == ["/api/image/u25/unit?v=ep1", "/api/image/u26/unit?v=ep1-2"]

    expected_urls = [
        f"/api/image/u{i}/unit?v=ep1-2" if i == 26 else f"/api/image/u{i}/unit?v=ep1"
        for i in range(25, 49)
        if i not in (27, 30)
    ]
    assert got["allStarted"] == expected_urls, "must preload only PAGE+1 unit thumbnails with images"
    assert got["stats"]["maxActiveImages"] == got["concurrency"]
    assert got["stats"]["activeImages"] == 0
    assert got["preloadAfterDrain"] is None, "completed preload controller must drop references"


@budget(load="subprocess", seconds=10)
def test_gallery_preload_cancels_on_page_filter_and_view_switch():
    """Page change, filter change, view change, and last-page boundary cancel or skip gallery preloading."""
    driver = r"""
const items = [];
for (let i = 1; i <= 60; i++) {
  items.push({
    u: "u" + i, id: i, s: "S" + i, k: "signature", v: i <= 30 ? "junk" : "content", d: "claude",
    sb: null, or: null, sd: false, fb: null, at: "2026-12-01", src: null,
    tg: [], wb: null, img: "own", t: "", p: false,
    ml: { status: "pending", ml_verdict: null, prob: null, lin_prob: null },
    res: {}, tc: 100 - i, ts: 1, dc: 1, ac: 0, cl: i, cc: 100 - i, cs: 1,
  });
}
DATA = adapt({
  database_id: "db1", items, marks: {},
  refresh: { done: true, at: "", error: "" }, ml_meta: { off: true, done: true },
  recovered_eligible_count: 0, subjects: [], origins: [], tags: [],
});
STATE = statesOf(DATA);
UI.view = "gallery";
UI.mode = "individual";
applyFilters(false);

// Case 1: switch page before timer fires -> page 0's timer is cleared, only page 2 loads.
const firstTimerCount = __timers.size;
goPage(1);
const clearedAfterPageSwitch = __clearedTimers.length;
__flushTimers();
const page2Started = __images.map(im => im.src);

// Case 2: filter change while page 2 preload is in flight -> detach, abort, ignore stale.
const staleImg = __images[0];
const staleOnloadBefore = typeof staleImg.onload;
UI.verdict = "junk";
applyFilters(false);
const staleOnloadAfterFilter = staleImg.onload;
const staleAbortedAfterFilter = staleImg.aborted;
const countAfterFilterBeforeStale = __images.length;
staleImg.finish(true);
const countAfterStaleFinish = __images.length;

// Flush filter's preload (junk has 30 items -> page 1 has u25..u30), then switch to Focus view mid-flight.
__resetStats();
__flushTimers();
const midFlightBeforeFocus = __images.map(im => im.src);
const midImg = __images[0];
UI.view = "focus";
render();
const preloadInFocus = GALLERY_PRELOAD;
const midOnloadAfterFocus = midImg.onload;
const midAbortedAfterFocus = midImg.aborted;
const timersInFocus = __timers.size;
const countInFocusBeforeStale = __images.length;
midImg.finish(true);
const countInFocusAfterStale = __images.length;

// Case 3: last page in gallery schedules 0 timers.
UI.view = "gallery";
UI.verdict = "all";
applyFilters(false);
__timers.clear();
goPage(2);
const timersOnLastPage = __timers.size;

console.log(JSON.stringify({
  firstTimerCount,
  clearedAfterPageSwitch,
  page2Started,
  staleOnloadBefore,
  staleOnloadAfterFilter,
  staleAbortedAfterFilter,
  countAfterFilterBeforeStale,
  countAfterStaleFinish,
  midFlightBeforeFocus,
  preloadInFocus,
  midOnloadAfterFocus,
  midAbortedAfterFocus,
  timersInFocus,
  countInFocusBeforeStale,
  countInFocusAfterStale,
  timersOnLastPage,
}));
"""
    got = _run_gallery_preload_js(driver)
    assert got["firstTimerCount"] == 1
    assert got["clearedAfterPageSwitch"] >= 1
    assert got["page2Started"] == ["/api/image/u49/unit", "/api/image/u50/unit"]
    assert got["staleOnloadBefore"] == "function"
    assert got["staleOnloadAfterFilter"] is None, "cancelled in-flight images must detach onload"
    assert got["staleAbortedAfterFilter"] is True, "cancelled in-flight images must abort the network fetch"
    assert got["countAfterStaleFinish"] == got["countAfterFilterBeforeStale"]
    assert got["midFlightBeforeFocus"] == ["/api/image/u25/unit", "/api/image/u26/unit"]
    assert got["preloadInFocus"] is None
    assert got["midOnloadAfterFocus"] is None
    assert got["midAbortedAfterFocus"] is True
    assert got["timersInFocus"] == 0, "focus view must not schedule gallery preload"
    assert got["countInFocusAfterStale"] == got["countInFocusBeforeStale"]
    assert got["timersOnLastPage"] == 0, "last gallery page has no next page to preload"


@budget(load="subprocess", seconds=5)
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_sort_by_time_individual_clusters_missing_and_hash():
    class _SortOptionParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self._in_sort = False
            self.values: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_map = dict(attrs)
            if tag == "select" and attr_map.get("id") == "sortSel":
                self._in_sort = True
            elif self._in_sort and tag == "option" and attr_map.get("value") is not None:
                self.values.append(str(attr_map["value"]))

        def handle_endtag(self, tag: str) -> None:
            if tag == "select":
                self._in_sort = False

    html = server.INDEX.read_text(encoding="utf-8")
    assert '<option value="decided_desc">Sort: Time (Newest) ↓</option>' in html
    assert '<option value="decided_asc">Sort: Time (Oldest) ↑</option>' in html
    opt_parser = _SortOptionParser()
    opt_parser.feed(html)
    sort_values = opt_parser.values
    assert "decided_desc" in sort_values
    assert "decided_asc" in sort_values

    # Confirm the real inline script handles individual/cluster ordering, timezone offsets, ties, nulls, and hash.
    driver = (
        f"const validSortValues = new Set({json.dumps(sort_values)});\n"
        r"""
const origGetEl = sandbox.document.getElementById;
sandbox.document.getElementById = (id) => {
  const el = origGetEl(id);
  if (id === "sortSel" && !el.__validated) {
    el.__validated = true;
    let cur = "";
    Object.defineProperty(el, "value", {
      get: () => cur,
      set: (v) => { cur = validSortValues.has(v) ? v : ""; },
    });
  }
  return el;
};
const out = vm.runInContext(`(() => {
  const base = {
    s: "Alpha", k: "signature", v: "junk", d: "human", tg: [], wb: null, t: "", p: false,
    ml: { status: "pending", ml_verdict: null, prob: null, lin_prob: null },
    res: {}, tc: 1, ts: 1, dc: 1, ac: 0, cc: 1, cs: 1,
  };
  DATA = adapt({
    database_id: "db1",
    items: [
      // Cluster 10: rep is id=10 (own image, older), member id=11 (twin, newest overall).
      { ...base, id: 10, u: "u10", cl: 10, img: "own", tc: 50, cc: 50, at: "2026-12-01T10:00:00+00:00" },
      { ...base, id: 11, u: "u11", cl: 10, img: "twin", tc: 1, cc: 50, at: "2026-12-03T12:00:00+00:00" },
      // Same UTC instant via offset (+02:00 on lower id): string/offset-naive compare would invert the tie-break.
      { ...base, id: 20, u: "u20", cl: 20, img: "own", at: "2026-12-02T12:00:00+02:00" },
      { ...base, id: 21, u: "u21", cl: 21, img: "own", at: "2026-12-02T10:00:00+00:00" },
      // Missing/invalid timestamps must sink to the bottom in BOTH directions.
      { ...base, id: 30, u: "u30", cl: 30, img: "own", at: "" },
      { ...base, id: 31, u: "u31", cl: 31, img: "own", at: "not-a-date" },
    ],
    marks: {},
    refresh: { done: true, at: "", error: "" },
    ml_meta: { off: true, done: true },
    recovered_eligible_count: 0,
    subjects: [], origins: [], tags: [],
  });
  STATE = statesOf(DATA);

  UI.view = "gallery";
  UI.mode = "individual";
  UI.sort = "decided_desc";
  applyFilters(false);
  const indDesc = FILTERED.map(x => x.id);

  UI.sort = "decided_asc";
  applyFilters(false);
  const indAsc = FILTERED.map(x => x.id);

  UI.mode = "clusters";
  UI.sort = "decided_desc";
  applyFilters(false);
  const clDesc = FILTERED.map(x => x.cluster_id);

  UI.sort = "decided_asc";
  applyFilters(false);
  const clAsc = FILTERED.map(x => x.cluster_id);

  location.hash = "#sort=decided_desc";
  readHash();
  const hashDescUi = UI.sort;
  const hashDescOut = hashOf();

  location.hash = "#sort=decided_asc";
  readHash();
  const hashAscUi = UI.sort;
  const hashAscOut = hashOf();

  location.hash = "#sort=bogus";
  readHash();
  const hashBogusUi = UI.sort;

  return { indDesc, indAsc, clDesc, clAsc, hashDescUi, hashDescOut, hashAscUi, hashAscOut, hashBogusUi };
})()`, sandbox);
console.log(JSON.stringify(out));
"""
    )
    got = _run_index_js(driver)
    assert got["indDesc"] == [11, 21, 20, 10, 31, 30]
    assert got["indAsc"] == [10, 20, 21, 11, 30, 31]
    assert got["clDesc"] == [10, 21, 20, 31, 30]
    assert got["clAsc"] == [20, 21, 10, 30, 31]
    assert got["hashDescUi"] == "decided_desc"
    assert "sort=decided_desc" in str(got["hashDescOut"])
    assert got["hashAscUi"] == "decided_asc"
    assert "sort=decided_asc" in str(got["hashAscOut"])
    assert got["hashBogusUi"] == "total_chapters"


def _run_index_dom_js(driver_js: str) -> dict[str, object]:
    """Execute `index.html` inline script with richer DOM, timer, storage, and fetch hooks."""
    script_src = _index_script()
    boot = "readHash();\nreloadDataset();"
    assert boot in script_src, "expected boot tail in index.html script"
    body_src = script_src.replace(boot, "")
    harness = r"""
const vm = require("vm");
const fs = require("fs");
const src = fs.readFileSync(0, "utf8");
const elements = new Map();
function makeClassList(initial = []) {
  const s = new Set(initial);
  return {
    toggle(k, force) {
      if (force === undefined) { if (s.has(k)) { s.delete(k); return false; } s.add(k); return true; }
      if (force) s.add(k); else s.delete(k);
      return !!force;
    },
    add(...ks) { for (const k of ks) s.add(k); },
    remove(...ks) { for (const k of ks) s.delete(k); },
    contains(k) { return s.has(k); },
    toArray() { return [...s]; },
  };
}
function makeEl(id, extra = {}) {
  return {
    id,
    value: "",
    innerHTML: "",
    textContent: "",
    disabled: false,
    title: "",
    open: true,
    checked: false,
    dataset: {},
    classList: makeClassList(),
    querySelectorAll: () => [],
    querySelector: () => null,
    closest: () => null,
    scrollIntoView: () => {},
    ...extra,
  };
}
const storage = new Map();
let storageThrows = false;
let queryAllHook = () => [];
let queryHook = () => null;
let fetchHook = () => Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({}) });
const confirms = [];
const alerts = [];
const intervals = new Map();
let nextIntervalId = 1;
const clearedIntervals = [];
const sandbox = {
  console, JSON, Set, Map, Array, Object, Number, String, Boolean, Math, Date, Promise, Error,
  URLSearchParams,
  setTimeout: (fn) => { return 0; },
  clearTimeout: () => {},
  setInterval: (fn, ms) => { const id = nextIntervalId++; intervals.set(id, { fn, ms }); return id; },
  clearInterval: (id) => { if (intervals.delete(id)) clearedIntervals.push(id); },
  confirm: (msg) => { confirms.push(msg); return true; },
  alert: (msg) => { alerts.push(msg); },
  fetch: (...args) => fetchHook(...args),
  localStorage: {
    getItem: (k) => {
      if (storageThrows) throw new Error("storage blocked");
      return storage.has(k) ? storage.get(k) : null;
    },
    setItem: (k, v) => {
      if (storageThrows) throw new Error("storage blocked");
      storage.set(k, String(v));
    },
    removeItem: (k) => {
      if (storageThrows) throw new Error("storage blocked");
      storage.delete(k);
    },
  },
  location: { hash: "" },
  history: { pushState() {}, replaceState() {} },
  window: { addEventListener() {}, scrollTo() {} },
  document: {
    body: { classList: makeClassList() },
    activeElement: null,
    getElementById: (id) => {
      if (!elements.has(id)) elements.set(id, makeEl(id));
      return elements.get(id);
    },
    querySelectorAll: (sel) => queryAllHook(sel),
    querySelector: (sel) => queryHook(sel),
    addEventListener() {},
  },
  Image: function () {},
  __storage: storage,
  __setStorageThrows: (v) => { storageThrows = v; },
  __setQueryAll: (fn) => { queryAllHook = fn; },
  __setQuery: (fn) => { queryHook = fn; },
  __setFetch: (fn) => { fetchHook = fn; },
  __confirms: confirms,
  __alerts: alerts,
  __elements: elements,
  __intervals: intervals,
  __clearedIntervals: clearedIntervals,
  __makeEl: makeEl,
  __makeClassList: makeClassList,
};
vm.createContext(sandbox);
vm.runInContext(src, sandbox);
"""
    node = shutil.which("node")
    assert node is not None, "Node.js binary not found on PATH"
    proc = subprocess.run(
        [node, "-e", harness],
        input=body_src
        + "\n(async () => {\n"
        + driver_js
        + "\n})().catch(e => { console.error(e); process.exit(1); });\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"node failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
    return json.loads(proc.stdout)


@budget(load="subprocess", seconds=10)
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_modular_status_layout_collapse_move_resize_hide_restore_and_ml_card():
    driver = r"""
const sampleSnap = {
  at: "2026-12-30T12:00:00+00:00",
  now: { paused: null, waiting: 0, chapters: [["junk", "ready", 2]], runs: {}, claims: [], waits: [], needs_human: [] },
  workers: [{
    owner: "intake", running: false, last_start: null, last_end: null, last_heartbeat: null, heartbeat_age_min: null,
    last_result: null, last_success: null, success_age_min: null, claims: 0, oldest_claim_min: null,
    colour: "grey", label: "idle",
  }],
  stages: [{ stage: "junk", status: { ready: 2 }, waiting: {}, tried: 0, oldest: "2026-12-30" }],
};
const sampleCharts = {
  range: "7d", bucket: "day", buckets: ["2026-12-29", "2026-12-30"],
  charts: {
    downloads: { title: "Downloads", note: "n", dims: [], rows: [["2026-12-29", 3]] },
    broken: { title: "Broken", note: "n", dims: [], error: "db boom" },
  },
  active: [{ decider: "claude", verdict: "junk", n: 5, no_train: 1, reviewed: 2 }],
};
const sampleReach = { count: 1, with_original: 1, without_original: 0, rebuild_max: 400, items: [
  { published_file_id: 7, series_id: 1, series_key: "S", series_name: "Alpha", library_path: "a.cbz",
    has_original: true, decision_ids: [1], earliest_listed_at: "2026-12-30" },
] };
STATUS = { snap: sampleSnap, charts: sampleCharts, reach: sampleReach };
UI.view = "status";

// Corrupt storage + unknown id + invalid span self-heal to defaults with new ids appended.
__storage.set(ST_LAYOUT_KEY, "{not json");
ST_LAYOUT = null;
drawStatus();
const defaultHtml = document.getElementById("app").innerHTML;
const initialOrder = [...ST_LAYOUT.order];

// Normalization drops unknown ids, validates spans, appends missing ids.
const norm = normalizeStatusLayout(
  {
    v: 1,
    order: ["ghost", "workers", "workers"],
    spans: { workers: 2, ghost: 1, stages: 9 },
    collapsed: ["ghost", "stages"],
    hidden: ["ghost", "claims"],
  },
  stSectionDefs(sampleSnap, sampleCharts, sampleReach),
);

// stOnToggle no-op when state matches ST_LAYOUT.collapsed (does not write storage on initial draw).
__storage.delete(ST_LAYOUT_KEY);
const elOpen = __makeEl("x", { open: true, dataset: { stSec: "workers" } });
stOnToggle(elOpen);
const wroteOnNoop = __storage.has(ST_LAYOUT_KEY);
elOpen.open = false;
stOnToggle(elOpen);
const collapsedAfterToggle = [...ST_LAYOUT.collapsed];
const wroteOnRealToggle = __storage.has(ST_LAYOUT_KEY);

// Collapse all / Expand all drive visible <details> elements.
const detailsEls = ST_LAYOUT.order.map(id => __makeEl(id, { open: true, dataset: { stSec: id } }));
__setQueryAll((sel) => sel === "details.st-card[data-st-sec]" ? detailsEls : []);
stSetAllCollapsed(true);
const allClosed = detailsEls.every(e => !e.open);
stSetAllCollapsed(false);
const allOpen = detailsEls.every(e => e.open);

// stMoveSec skips hidden neighbors.
ST_LAYOUT.order = ["controls", "workers", "stages"];
ST_LAYOUT.hidden = ["workers"];
stMoveSec("stages", -1);
const orderAfterMoveOverHidden = [...ST_LAYOUT.order];

// stMoveSecTo downward drag moves first card to the very end (targetIdx captured BEFORE splice).
ST_LAYOUT.order = ["controls", "workers", "stages"];
ST_LAYOUT.hidden = [];
stMoveSecTo("controls", "stages");
const orderAfterDragDown = [...ST_LAYOUT.order];
stMoveSecTo("controls", "workers");
const orderAfterDragUp = [...ST_LAYOUT.order];

// Resize clamps to [1, 3].
stResizeSec("chapters", 1);
stResizeSec("chapters", 5);
const spanMax = ST_LAYOUT.spans["chapters"];
stResizeSec("chapters", -5);
const spanMin = ST_LAYOUT.spans["chapters"];

// Hide, Restore bar open state persists across single restore until empty, then auto-closes.
stHideSec("controls");
stHideSec("workers");
stToggleRestoreBar();
const restoreOpenWithTwo = ST_RESTORE_OPEN;
stRestoreSec("controls");
const restoreOpenWithOne = ST_RESTORE_OPEN;
// #stBar stays outside Controls and survives drawStatus(); cleared only on freshBar: true.
stSay("rebuild ok");
const barAfterLayoutRedraw = (drawStatus(), document.getElementById("stBar").innerHTML);
const barAfterFresh = (drawStatus({ freshBar: true }), document.getElementById("stBar").innerHTML);
stRestoreSec("workers");
const restoreOpenWhenEmpty = ST_RESTORE_OPEN;

// ML card states: loading, off, error, active + audit table.
STATUS_ML = { loading: true, data: null, error: null };
const mlLoading = stMlModel();
STATUS_ML = { loading: false, data: null, error: "nfs stalled" };
const mlError = stMlModel();
STATUS_ML = { loading: false, data: null, error: null };
const mlOff = stMlModel();
STATUS_ML = {
  loading: false,
  data: {
    model_id: "clip_v3", auto_junk: true, trained_at: "2026-12-10T00:00:00+00:00", error: null,
    decisions_since: 12, missing_embeddings: 3,
    audit: [{ outcome: "audit", nature: "junk", agreed: 2, decided: 3, undecided: 1, per_kind: { signature: [2, 3] },
              precision_low: 0.5, precision_high: 0.67, wilson_low: 0.21 }],
  },
  error: null,
};
const mlActive = stMlModel();
STATUS_ML = {
  loading: false,
  data: {
    model_id: "clip_v3", auto_junk: false, trained_at: null, error: null,
    decisions_since: 0, missing_embeddings: 0, audit: [],
  },
  error: null,
};
const mlUnknownTrained = stMlModel();

// Collapsed chart with error still shows error pill in summary.
const chartErr = stChartContent("broken", sampleCharts.charts.broken, sampleCharts.buckets);

// Independent ML fetch does not block renderStatus(), and patches only the ML card in place.
let rejectMl;
const mlSummaryEl = __makeEl("mlSum");
const mlBodyEl = __makeEl("mlBody");
const mlCardEl = __makeEl("mlCard", {
  querySelector: (sel) => sel === ".st-summary" ? mlSummaryEl : (sel === ".st-card-body" ? mlBodyEl : null),
});
__setQuery((sel) => sel === 'details.st-card[data-st-sec="ml_model"]' ? mlCardEl : null);
__setFetch((url) => {
  if (url === "/api/status/ml") return new Promise((_res, rej) => { rejectMl = rej; });
  if (url === "/api/status") return Promise.resolve({ ok: true, json: () => Promise.resolve(sampleSnap) });
  if (url.startsWith("/api/status/charts/")) {
    return Promise.resolve({ ok: true, json: () => Promise.resolve(sampleCharts) });
  }
  if (url === "/api/reach") return Promise.resolve({ ok: true, json: () => Promise.resolve(sampleReach) });
  return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
});
await renderStatus({ freshBar: true });
const htmlBeforeMlSettled = document.getElementById("app").innerHTML;
const appSentinel = "sentinel-no-redraw";
document.getElementById("app").innerHTML = appSentinel;
rejectMl(new Error("ml down"));
await Promise.resolve();
await Promise.resolve();
const appUnchangedByMl = document.getElementById("app").innerHTML === appSentinel;
const mlCardErrAfterReject = mlBodyEl.innerHTML;
__setQuery(() => null);

// Out-of-order range switches ignore stale replies via ST_SEQ.
const chartResolvers = [];
__setFetch((url) => {
  if (url === "/api/status/ml") return Promise.resolve({ ok: true, json: () => Promise.resolve(null) });
  if (url === "/api/status") return Promise.resolve({ ok: true, json: () => Promise.resolve(sampleSnap) });
  if (url === "/api/reach") return Promise.resolve({ ok: true, json: () => Promise.resolve(sampleReach) });
  if (url.startsWith("/api/status/charts/")) {
    return new Promise((res) => chartResolvers.push({ url, res }));
  }
  return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
});
UI.range = "all";
const stP1 = renderStatus();
UI.range = "24h";
const stP2 = renderStatus();
const charts24h = { ...sampleCharts, range: "24h", bucket: "hour" };
const chartsAll = { ...sampleCharts, range: "all", bucket: "week" };
chartResolvers[1].res({ ok: true, json: () => Promise.resolve(charts24h) });
await stP2;
chartResolvers[0].res({ ok: true, json: () => Promise.resolve(chartsAll) });
await stP1;
const rangeKeptAfterStale = STATUS.charts.range;

// Cached 7d -> all -> 7d through render() drops the abandoned 'all' reply and error.
const charts7d = { ...sampleCharts, range: "7d", bucket: "day" };
const cachedResolvers = [];
__setFetch((url) => {
  if (url === "/api/status/ml") return Promise.resolve({ ok: true, json: () => Promise.resolve(null) });
  if (url === "/api/status") return Promise.resolve({ ok: true, json: () => Promise.resolve(sampleSnap) });
  if (url === "/api/reach") return Promise.resolve({ ok: true, json: () => Promise.resolve(sampleReach) });
  if (url.startsWith("/api/status/charts/")) {
    return new Promise((res) => cachedResolvers.push({ url, res }));
  }
  return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
});
DATA = { decisions: {}, marks: {} };
STATUS = { snap: sampleSnap, charts: charts7d, reach: sampleReach };
UI.view = "status"; LAST_VIEW = "status"; UI.range = "all";
const allPromise = renderStatus();
UI.range = "7d";
render(); // cached branch: calls drawStatus() without bumping ST_SEQ
cachedResolvers[0].res({ ok: true, json: () => Promise.resolve(chartsAll) });
await allPromise;
const rangeKeptAfterCachedBack = STATUS.charts.range;
// Also drop an abandoned failure so valid 7d page is not replaced with an error.
UI.range = "all";
const allFailPromise = renderStatus();
UI.range = "7d";
render();
const sentinel7d = document.getElementById("app").innerHTML;
cachedResolvers[1].res({ ok: false, status: 500, json: () => Promise.resolve({ error: "abandoned fail" }) });
await allFailPromise;
const pageKeptAfterAbandonedErr = document.getElementById("app").innerHTML === sentinel7d;

// Detached <details> toggle is ignored; stDragLeave ignores child transitions.
stResetLayout();
stOnToggle(__makeEl("det", { isConnected: false, open: false, dataset: { stSec: "workers" } }));
const detachedIgnored = !ST_LAYOUT.collapsed.includes("workers");
const dragChild = { id: "child" };
const dragCard = __makeEl("card", { contains: (n) => n === dragChild });
dragCard.classList.add("st-drop-target");
stDragLeave({ relatedTarget: dragChild }, dragCard);
const keptOnChildLeave = dragCard.classList.contains("st-drop-target");
stDragLeave({ relatedTarget: { id: "outside" } }, dragCard);
const clearedOnOutsideLeave = !dragCard.classList.contains("st-drop-target");

// Storage throws -> in-memory still works cleanly.
__setStorageThrows(true);
stHideSec("claims");
const hidDespiteStorageErr = ST_LAYOUT.hidden.includes("claims");
__setStorageThrows(false);

// Reset layout clears key and restores defaults.
stResetLayout();
const resetCleared = !__storage.has(ST_LAYOUT_KEY) && JSON.stringify(ST_LAYOUT.order) === JSON.stringify(initialOrder);

console.log(JSON.stringify({
  hasBoard: defaultHtml.includes('class="st-board"'),
  hasDetails: defaultHtml.includes('<details class="st-card '),
  hasControls: defaultHtml.includes('data-st-sec="controls"'),
  hasMlCard: defaultHtml.includes('data-st-sec="ml_model"'),
  hasBarAboveBoard: defaultHtml.indexOf('id="stBar"') < defaultHtml.indexOf('class="st-board"'),
  normOrderHead: norm.order[0],
  normHasGhost: norm.order.includes("ghost"),
  normSpans: norm.spans,
  normCollapsed: norm.collapsed,
  normHidden: norm.hidden,
  wroteOnNoop,
  collapsedAfterToggle,
  wroteOnRealToggle,
  allClosed,
  allOpen,
  orderAfterMoveOverHidden: orderAfterMoveOverHidden.slice(0, 3),
  orderAfterDragDown: orderAfterDragDown.slice(0, 3),
  orderAfterDragUp: orderAfterDragUp.slice(0, 3),
  spanMax,
  spanMin,
  restoreOpenWithTwo,
  restoreOpenWithOne,
  restoreOpenWhenEmpty,
  barAfterLayoutRedraw,
  barAfterFresh,
  mlLoading: mlLoading.summary,
  mlError: mlError.body,
  mlOff: mlOff.body,
  mlActiveBody: mlActive.body,
  mlUnknownBody: mlUnknownTrained.body,
  chartErrSummary: chartErr.summary,
  htmlWithMlErrHasControls: htmlBeforeMlSettled.includes('data-st-sec="controls"'),
  appUnchangedByMl,
  htmlWithMlErrHasMsg: mlCardErrAfterReject.includes("ml down"),
  rangeKeptAfterStale,
  rangeKeptAfterCachedBack,
  pageKeptAfterAbandonedErr,
  detachedIgnored,
  keptOnChildLeave,
  clearedOnOutsideLeave,
  hidDespiteStorageErr,
  resetCleared,
}));
"""
    got = _run_index_dom_js(driver)
    assert got["hasBoard"] is True
    assert got["hasDetails"] is True
    assert got["hasControls"] is True
    assert got["hasMlCard"] is True
    assert got["hasBarAboveBoard"] is True
    assert got["normOrderHead"] == "workers"
    assert got["normHasGhost"] is False
    assert got["normSpans"] == {"workers": 2}
    assert got["normCollapsed"] == ["stages"]
    assert got["normHidden"] == ["claims"]
    assert got["wroteOnNoop"] is False
    assert got["collapsedAfterToggle"] == ["workers"]
    assert got["wroteOnRealToggle"] is True
    assert got["allClosed"] is True
    assert got["allOpen"] is True
    assert got["orderAfterMoveOverHidden"] == ["stages", "workers", "controls"]
    assert got["orderAfterDragDown"] == ["workers", "stages", "controls"]
    assert got["orderAfterDragUp"] == ["controls", "workers", "stages"]
    assert got["spanMax"] == 3
    assert got["spanMin"] == 1
    assert got["restoreOpenWithTwo"] is True
    assert got["restoreOpenWithOne"] is True
    assert got["restoreOpenWhenEmpty"] is False
    assert got["barAfterLayoutRedraw"] == "rebuild ok"
    assert got["barAfterFresh"] == ""
    assert "loading" in str(got["mlLoading"])
    assert "nfs stalled" in str(got["mlError"])
    assert "off" in str(got["mlOff"])
    assert "clip_v3" in str(got["mlActiveBody"])
    assert "0.50-0.67" in str(got["mlActiveBody"])
    assert "0.21" in str(got["mlActiveBody"])
    assert "trained unknown" in str(got["mlUnknownBody"])
    assert "trained trained" not in str(got["mlUnknownBody"])
    assert "error" in str(got["chartErrSummary"])
    assert got["htmlWithMlErrHasControls"] is True
    assert got["appUnchangedByMl"] is True
    assert got["htmlWithMlErrHasMsg"] is True
    assert got["rangeKeptAfterStale"] == "24h"
    assert got["rangeKeptAfterCachedBack"] == "7d"
    assert got["pageKeptAfterAbandonedErr"] is True
    assert got["detachedIgnored"] is True
    assert got["keptOnChildLeave"] is True
    assert got["clearedOnOutsideLeave"] is True
    assert got["hidDespiteStorageErr"] is True
    assert got["resetCleared"] is True


@budget(load="db", seconds=10)
def test_controls_rebuild_refuses_stale_code_before_running(tmp_path, monkeypatch):
    monkeypatch.setattr(server.Handler, "hosts", frozenset({HOST}), raising=False)
    monkeypatch.setattr(server.Handler, "token", None, raising=False)
    cfg = adopted(tmp_path)
    stopped: list[bool] = []
    fake = Fake()
    monkeypatch.setattr(commands, "run_command", fake)
    refresher = server.Refresher(cfg, lambda: stopped.append(True))
    review = server.check_folder(cfg)
    review.mkdir()
    scorer = score.Scorer(cfg, review, lambda: refresher.result.twins)
    app = server.App(cfg, refresher, scorer, review, CONFIG)
    with closing(db.connect(cfg)) as conn:
        settings.change(conn, cfg, {"export.rewrites_open": 1})
    status, reply = control(app, "rebuild", {"ids": [1]})
    assert status == 503
    assert "newer code" in reply["error"]
    assert fake.argv == []
    assert stopped == [True]


@budget(load="subprocess", seconds=10)
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_frontend_audit_fixes_badges_sort_band_chart_qpaint_precache_and_tabs():
    driver = r"""
// 1. Focus content badge uses keep class and escapes; disagreeStrength returns -1 for contains junk.
const dC = { id: 1, unit: "u1", verdict: "content", kind: "signature", decider: "claude", series_key: "S",
             decided_at: "2026-12-01", source: null, no_train: false, tags: [], written_by: null,
             direct_chapters: 1, agreed_chapters: 0, total_chapters: 1, total_series: 1,
             img_source: "own", ocr_text: "", pending: false, ml: { status: "disagrees", prob: 0.9 },
             subject: null, origin: null, subject_disagrees: false, found_by: null, resolutions: {} };
const dCJ = { ...dC, id: 2, unit: "u2", verdict: "contains junk", ml: { status: "undecided", prob: 0.01 } };
DATA = { database_id: "db1", decisions: { "1": dC, "2": dCJ }, clusters: [], marks: {},
         refresh: { done: true }, ml_meta: { junk_threshold: 0.955, keep_threshold: 0.088, done: true },
         subjects: [], origins: [], tags: [] };
UI.mode = "individual"; UI.view = "focus"; FILTERED = [dC]; IDX = 0;
renderFocus();
const focusHtml = document.getElementById("app").innerHTML;
const focusContentBadgeOk = focusHtml.includes('<span class="badge keep">content</span>');
const cjDisagree = disagreeStrength(dCJ);
const cDisagree = disagreeStrength(dC);

// 2. Dynamic bandSel strict label.
const strictOpt = __makeEl("strictOpt", { textContent: "old" });
__setQuery((sel) => sel === '#bandSel option[value="strict"]' ? strictOpt : null);
updateBandStrictLabel();
const strictLabel = strictOpt.textContent;

// 2b. updateBandStrictLabel resets label when ML thresholds are absent.
DATA = { ...DATA, ml_meta: { off: true } };
updateBandStrictLabel();
const strictLabelOff = strictOpt.textContent;

// 3. stChartContent anchors right label with text-anchor="end" even for 2 buckets.
const chart2 = stChartContent("c", { title: "T", note: "n", dims: [], rows: [["b1", 1], ["b2", 2]] }, ["b1", "b2"]);
const chart2EndAnchored = chart2.body.includes('x="600" y="156" text-anchor="end"');

// 4. qPaint preserves unstaged card's picks while resetting staged -> unstaged cards.
const unstagedSubj = __makeEl("us", { value: "credit" });
const unstagedOrig = __makeEl("uo", { value: "scanlator" });
const unstagedTag = __makeEl("ut", { checked: true, dataset: { qtag: "hard" } });
const unstagedCard = __makeEl("uc", {
  dataset: { q: "10" },
  classList: __makeClassList([]),
  querySelector: (sel) => sel === ".g-sel" ? __makeEl("gs") : sel === ".q-mark" ? __makeEl("qm")
    : sel === ".q-subj" ? unstagedSubj : sel === ".q-orig" ? unstagedOrig : sel === ".q-err" ? __makeEl("qe") : null,
  querySelectorAll: (sel) => sel === "input[data-qtag]" ? [unstagedTag] : [],
});
const clearedSubj = __makeEl("cs", { value: "ad" });
const clearedOrig = __makeEl("co", { value: "aggregator" });
const clearedTag = __makeEl("ct", { checked: true, dataset: { qtag: "hard" } });
const clearedCard = __makeEl("cc", {
  dataset: { q: "11" },
  classList: __makeClassList(["staged"]),
  querySelector: (sel) => sel === ".g-sel" ? __makeEl("gs") : sel === ".q-mark" ? __makeEl("qm")
    : sel === ".q-subj" ? clearedSubj : sel === ".q-orig" ? clearedOrig : sel === ".q-err" ? __makeEl("qe") : null,
  querySelectorAll: (sel) => sel === "input[data-qtag]" ? [clearedTag] : [],
});
STAGED = emptyStaged();
__setQueryAll((sel) => sel === ".g-card[data-q]" ? [unstagedCard, clearedCard] : []);
qPaint();

// 5. heldChapterHtml copy distinguishes non-held open questions from none open.
const heldWithOpen = heldChapterHtml(
  { id: 5, what: "ch 5", fix: "retry 5", candidate_hold: true, open: [1], ready: true },
  new Map(),
);
const heldNoOpen = heldChapterHtml(
  { id: 6, what: "ch 6", fix: "retry 6", candidate_hold: true, open: [], ready: true },
  new Map(),
);

// 6. precacheNext uses Gallery PAGE offset, disables button before fetch, and recovers on poll error.
UI.view = "gallery"; PAGE = 1; IDX = 0;
FILTERED = Array.from(
  { length: 26 },
  (_, i) => ({ ...dC, id: i + 1, unit: "gu" + (i + 1), img_source: i === 24 ? "none" : "own" }),
);
let precacheSent = null;
const pcBtn = document.getElementById("precacheBtn");
let disabledDuringPost = false;
__setFetch((url, opts) => {
  if (url === "/api/precache") {
    disabledDuringPost = pcBtn.disabled;
    precacheSent = JSON.parse(opts.body).units;
    const reply = { ok: true, status: { running: true, done: 0, total: 1, fail: 0 } };
    return Promise.resolve({ ok: true, json: () => Promise.resolve(reply) });
  }
  if (url === "/api/precache/status") {
    return Promise.resolve({ ok: false, status: 500, json: () => Promise.resolve({ error: "boom" }) });
  }
  return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
});
await precacheNext();
const pollEntry = [...__intervals.values()][0];
await pollEntry.fn();
const pcBtnAfterErr = {
  disabled: pcBtn.disabled,
  text: pcBtn.textContent,
  actBar: document.getElementById("actBar").textContent,
};

// 7. Tab re-entry refetches once when cached, ignores stale seq, skips unchanged JSON,
// preserves unstaged picks on change, clears JUMP_QID on error, and guards switch-away.
let qCalls = 0;
const qPayload = {
  items: [{
    id: 1, series_key: "S", series: "S", kind: "block", reason: "r",
    reviews: 0, unsure: false, state: "queued", chapters: [1], ml: null, seams: null,
  }],
  chapters: [], review_limit: 3, subjects: [], origins: [], tags: [],
};
const qPayloadChanged = {
  ...qPayload,
  items: [{ ...qPayload.items[0], reason: "updated" }],
};
const resolvers = [];
__setFetch((url) => {
  if (url === "/api/queue") {
    qCalls += 1;
    return new Promise((resolve) => resolvers.push(resolve));
  }
  return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
});
QDATA = qPayload; Q_RAW = JSON.stringify(qPayload);
UI.view = "queue"; LAST_VIEW = "focus";
let scrolled = [];
__setQuery((sel) => sel === '.g-card[data-q="1"]' ? { scrollIntoView: () => scrolled.push(1) } : null);
JUMP_QID = 1;
render(); // fires 1 background fetch (seq 1, resolvers[0])
const qCallsAfterEnter = qCalls;
// Start older load (seq 2, resolvers[1]) and newer load (seq 3, resolvers[2]).
const qSentinel = "queue-unchanged-sentinel";
document.getElementById("app").innerHTML = qSentinel;
const pStale = loadQueue({ background: true });
const pNew = loadQueue({ background: true });
resolvers[2]({ ok: true, json: () => Promise.resolve(qPayload) });
await pNew;
const unchangedSkipped = document.getElementById("app").innerHTML === qSentinel;
resolvers[1]({ ok: false, status: 500, json: () => Promise.resolve({ error: "stale err" }) });
await pStale;
resolvers[0]({ ok: false, status: 500, json: () => Promise.resolve({ error: "stale err" }) });
for (let i = 0; i < 6; i++) await Promise.resolve();
const actBarAfterStale = document.getElementById("actBar").textContent;

// Background failure clears JUMP_QID.
JUMP_QID = 1;
const pErr = loadQueue({ background: true });
resolvers[3]({ ok: false, status: 500, json: () => Promise.resolve({ error: "q down" }) });
await pErr;
const jumpClearedOnErr = JUMP_QID === null;

// Switch away before background queue reply resolves -> does not overwrite active view.
UI.view = "queue";
const otherSentinel = "other-tab-sentinel";
const pSwitch = loadQueue({ background: true });
UI.view = "gallery";
document.getElementById("app").innerHTML = otherSentinel;
resolvers[4]({ ok: true, json: () => Promise.resolve(qPayloadChanged) });
await pSwitch;
const switchAwayGuarded = document.getElementById("app").innerHTML === otherSentinel;

// Changed background queue payload preserves unstaged card subject/origin/tags across renderQueue().
UI.view = "queue";
const draftSubj = __makeEl("ds", { value: "credit" });
const draftOrig = __makeEl("do", { value: "scanlator" });
const draftTag = __makeEl("dt", { checked: true, dataset: { qtag: "blur" } });
const liveCardBefore = __makeEl("lc", {
  dataset: { q: "1" },
  classList: __makeClassList([]),
  querySelector: (sel) => sel === ".q-subj" ? draftSubj : (sel === ".q-orig" ? draftOrig : null),
  querySelectorAll: (sel) => sel === "input[data-qtag]" ? [draftTag] : [],
});
const freshSubj = __makeEl("fs", { value: "" });
const freshOrig = __makeEl("fo", { value: "" });
const freshTag = __makeEl("ft", { checked: false, dataset: { qtag: "blur" } });
const liveCardAfter = __makeEl("la", {
  dataset: { q: "1" },
  classList: __makeClassList([]),
  querySelector: (sel) => sel === ".q-subj" ? freshSubj : (sel === ".q-orig" ? freshOrig : null),
  querySelectorAll: (sel) => sel === "input[data-qtag]" ? [freshTag] : [],
});
let draftPhase = 0;
__setQueryAll((sel) => {
  if (sel === ".g-card[data-q]") {
    draftPhase += 1;
    return draftPhase === 1 ? [liveCardBefore] : [liveCardAfter];
  }
  return [];
});
const pDraft = loadQueue({ background: true });
const qPayloadDraft = { ...qPayloadChanged, items: [{ ...qPayloadChanged.items[0], reason: "updated2" }] };
resolvers[5]({ ok: true, json: () => Promise.resolve(qPayloadDraft) });
await pDraft;
const restoredDraft = [freshSubj.value, freshOrig.value, freshTag.checked];
__setQueryAll(() => []);

// 8. stRebuild refreshes status only when on Status tab and does not wait for pending /api/status/ml.
let statusFetches = 0;
STATUS = {
  snap: {
    at: "t",
    now: { paused: null, waiting: 0, chapters: [], runs: {}, claims: [], waits: [], needs_human: [] },
    workers: [],
    stages: [],
  },
  charts: { range: "7d", bucket: "day", buckets: [], charts: {}, active: [] },
  reach: { count: 0, with_original: 0, without_original: 0, rebuild_max: 400, items: [] },
};
document.getElementById("stRebuildIds").value = "12";
__setFetch((url) => {
  if (url === "/api/status/rebuild") {
    const rb = { exit: 0, output: "", rebuilt: [12], opened: { open: 1, cap: 5 } };
    return Promise.resolve({ ok: true, json: () => Promise.resolve(rb) });
  }
  if (url === "/api/status") {
    statusFetches += 1;
    return Promise.resolve({ ok: true, json: () => Promise.resolve(STATUS.snap) });
  }
  if (url.startsWith("/api/status/charts/")) {
    return Promise.resolve({ ok: true, json: () => Promise.resolve(STATUS.charts) });
  }
  if (url === "/api/reach") return Promise.resolve({ ok: true, json: () => Promise.resolve(STATUS.reach) });
  if (url === "/api/status/ml") return new Promise(() => {});
  return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
});
UI.view = "status";
await stRebuild();
const statusFetchesOnTab = statusFetches;
const rebuildBannerShownWhileMlPending = document.getElementById("stBar").innerHTML.includes("rewrite rebuild exit 0");

// 9. auditAnswer reloads /api/dataset when new_decision_id is returned.
UI.view = "audit";
let datasetReloads = 0;
const emptyDs = {
  items: [], marks: {}, refresh: { done: true }, ml_meta: { off: true, done: true },
  subjects: [], origins: [], tags: [],
};
__setFetch((url) => {
  if (url === "/api/audit/answer") {
    const ans = { ok: true, new_decision_id: 99, reached_files: 1 };
    return Promise.resolve({ ok: true, json: () => Promise.resolve(ans) });
  }
  if (url === "/api/audit") return Promise.resolve({ ok: true, json: () => Promise.resolve({ items: [] }) });
  if (url === "/api/dataset") {
    datasetReloads += 1;
    return Promise.resolve({ ok: true, json: () => Promise.resolve(emptyDs) });
  }
  return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
});
await auditAnswer(1, 0, "bad", false);

console.log(JSON.stringify({
  focusContentBadgeOk,
  cjDisagree,
  cDisagree,
  strictLabel,
  strictLabelOff,
  chart2EndAnchored,
  unstagedPreserved: [unstagedSubj.value, unstagedOrig.value, unstagedTag.checked],
  clearedReset: [clearedSubj.value, clearedOrig.value, clearedTag.checked],
  heldWithOpenHasText: heldWithOpen.includes("No held question it lists is open:"),
  heldNoOpenHasText: heldNoOpen.includes("No question it lists is open:"),
  disabledDuringPost,
  precacheSent,
  pcBtnAfterErr,
  qCallsAfterEnter,
  scrolled,
  unchangedSkipped,
  staleIgnored: !actBarAfterStale.includes("stale err"),
  jumpClearedOnErr,
  switchAwayGuarded,
  restoredDraft,
  statusFetchesOnTab,
  rebuildBannerShownWhileMlPending,
  datasetReloads,
}));
"""
    got = _run_index_dom_js(driver)
    assert got["focusContentBadgeOk"] is True
    assert got["cjDisagree"] == -1
    assert got["cDisagree"] == pytest.approx(0.9)
    assert got["strictLabel"] == "Band: Strict Gate (≥0.955 / ≤0.088)"
    assert got["strictLabelOff"] == "Band: Strict Gate"
    assert got["chart2EndAnchored"] is True
    assert got["unstagedPreserved"] == ["credit", "scanlator", True]
    assert got["clearedReset"] == ["", "", False]
    assert got["heldWithOpenHasText"] is True
    assert got["heldNoOpenHasText"] is True
    assert got["disabledDuringPost"] is True
    assert got["precacheSent"] == ["gu25"]
    pc_btn = got["pcBtnAfterErr"]
    assert isinstance(pc_btn, dict)
    assert pc_btn["disabled"] is False
    assert pc_btn["text"] == "Recover next 20"
    assert "boom" in str(pc_btn["actBar"])
    assert got["qCallsAfterEnter"] == 1
    assert got["scrolled"] == [1]
    assert got["unchangedSkipped"] is True
    assert got["staleIgnored"] is True
    assert got["jumpClearedOnErr"] is True
    assert got["switchAwayGuarded"] is True
    assert got["restoredDraft"] == ["credit", "scanlator", True]
    assert got["statusFetchesOnTab"] == 1
    assert got["rebuildBannerShownWhileMlPending"] is True
    assert got["datasetReloads"] == 1
