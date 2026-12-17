"""The Status tab's controls (plan status-controls, E2): Pause, Stop runs, Resume, Junk late and Rebuild.

Requests go through the handler in memory (test_human_review_server's exchange); a Rebuild's command is a fake.
"""

import json
import re
import sys
import threading
from contextlib import closing

import pytest

from manga_pipeline import cli, db, errors, lock, pause, workflow
from manga_pipeline.junk import late
from scripts.human_review import dashboard, mixed, mixed_tab, score, server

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
    tab = mixed_tab.Tab(cfg, CONFIG, mixed.Runner(cfg, review, refresher.current))
    app = server.App(cfg, refresher, scorer, review, tab)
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


# ---------------------------------------------------------------- Junk late


@budget(load="db", seconds=10)
def test_a_junk_late_failure_is_answered_500_with_its_text(site, monkeypatch):
    _, _, app, _ = site

    def fails(_cfg, _conn):
        msg = "file 7: its kept scan cannot be read: KeyError('edges')"
        raise errors.CommandError(msg)

    monkeypatch.setattr(late, "listed", fails)
    status, reply = control(app, "late")
    assert status == 500, reply
    assert reply["error"] == "CommandError: file 7: its kept scan cannot be read: KeyError('edges')"


@budget(load="db", seconds=10)
def test_a_second_junk_late_while_one_runs_gets_409(site, monkeypatch):
    _, _, app, _ = site
    entered, release = threading.Event(), threading.Event()

    def slow(_cfg, _conn):
        entered.set()
        release.wait(5)
        return late.Listing([], 0)

    monkeypatch.setattr(late, "listed", slow)
    first: list[tuple[int, dict]] = []
    thread = threading.Thread(target=lambda: first.append(control(app, "late")))
    thread.start()
    try:
        assert entered.wait(5), "set up: the first junk late runs"
        status, reply = control(app, "late")
        assert (status, reply["error"]) == (409, "junk late runs now: wait for its result")
    finally:
        release.set()
        thread.join(5)
    assert first[0][0] == 200, "the first finishes"
    assert first[0][1]["rebuild_max"] == dashboard.REBUILD_MAX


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
