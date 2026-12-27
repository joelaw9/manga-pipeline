"""The automation's pause (SPEC "Parts", "Run lock"): state pause / resume, and what a --scheduled run does."""

import configparser
import dataclasses
import shutil
import socket
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

from manga_pipeline import cli, db, export, intake, lock, pause, preflight, process, rewrite, status, workflow
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.junk import review
from manga_pipeline.metadata import kavita_write
from manga_pipeline.metadata import step as metadata_step
from manga_pipeline.stages import comicinfo, confirm, junk, publish

from tests import base_cfg, pg
from tests.builders import add_chapter, add_series, chapter, one, present, running
from tests.test_cli import adopt, log_files, make_site, site_cfg
from tests.timing import budget
from tests.world import LIBRARY_ID, World

UNITS = Path(__file__).parent.parent / "deploy" / "systemd"
AUTOMATED = {"intake", "process", "export", "junk review", "junk resolve", "watch"}
ARGV = {"intake": ["intake"], "process": ["process"], "watch": ["watch"]}


@pytest.fixture
def site(tmp_path):
    return make_site(tmp_path)


@pytest.fixture(autouse=True)
def checks(monkeypatch):
    """Record each preflight run in place of running it (watch's checks want a Discord webhook)."""
    runs = []
    monkeypatch.setattr(preflight, "run", lambda _cfg, checks: runs.append([c.name for c in checks]))
    return runs


def main(site, *argv):
    return cli.main([*(a for item in site for a in ("--set", item)), *argv])


def ran(monkeypatch, command):
    """Replace command's handler with one that records each call; return the list of calls."""
    calls = []
    monkeypatch.setitem(
        cli.COMMANDS, command, dataclasses.replace(cli.COMMANDS[command], handler=lambda *a: calls.append(a))
    )
    return calls


def pending_step(tmp_path, monkeypatch):
    """Provide the program's schema steps plus a step the database lacks; return its name."""
    folder = tmp_path / "schema"
    shutil.copytree(db.SCHEMA, folder)
    (folder / "9999_pending.sql").write_text("CREATE TABLE pending_probe (x int);", encoding="utf-8")
    monkeypatch.setattr(db, "SCHEMA", folder)
    return "9999_pending"


def steps(cfg):
    with closing(db.open_database(cfg, builds=False)) as conn:
        return {row[0] for row in conn.execute("SELECT name FROM schema_step")}


@pytest.fixture
def paused(site):
    adopt(site)
    assert main(site, "state", "pause") == 0, "set up: paused, nothing running"
    return site


# --- a scheduled run while paused


@budget(load="db")
@pytest.mark.parametrize("command", list(ARGV))
def test_a_paused_scheduled_run_does_nothing(paused, command, monkeypatch, capsys, checks):
    calls = ran(monkeypatch, command)
    checks.clear()
    capsys.readouterr()
    assert main(paused, "--scheduled", *ARGV[command]) == 0, "SPEC 'Parts': a paused scheduled run exits 0"
    assert "automation paused since" in capsys.readouterr().out, "it says the automation is paused"
    assert calls == [], "it does no work"
    assert checks == [], "it runs no preflight"
    assert log_files(paused) == [], "it opens no log file"


@budget(load="db")
@pytest.mark.parametrize("command", list(ARGV))
def test_a_paused_scheduled_run_applies_no_schema_step(paused, command, tmp_path, monkeypatch):
    pending = pending_step(tmp_path, monkeypatch)
    assert main(paused, "--scheduled", *ARGV[command]) == 0
    assert pending not in steps(site_cfg(paused)), "SPEC 'Parts': it applies no schema step"


@budget(load="db")
@pytest.mark.parametrize("command", ["process", "watch"])
def test_a_manual_run_works_while_paused(paused, command, monkeypatch):
    calls = ran(monkeypatch, command)
    assert main(paused, *ARGV[command]) == 0
    assert len(calls) == 1, "SPEC 'Parts': a command run without --scheduled works during a pause"


@budget(load="db")
def test_after_resume_the_scheduled_run_works(paused, monkeypatch):
    calls = ran(monkeypatch, "process")
    assert main(paused, "state", "resume") == 0
    assert main(paused, "--scheduled", "process") == 0
    assert len(calls) == 1, "resumed: the scheduled run works"


@budget(load="db")
def test_a_paused_run_takes_no_part_lock(paused, monkeypatch):
    calls = ran(monkeypatch, "process")
    with running(site_cfg(paused), "process"):  # a manual process of this machine holds its lock and IDLE
        assert main(paused, "--scheduled", "process") == 0, "it reads the pause before its locks: not exit 3"
    assert calls == []


@budget(load="db")
def test_an_unpaused_scheduled_run_meets_a_held_lock_as_today(site, monkeypatch):
    adopt(site)
    ran(monkeypatch, "process")
    with running(site_cfg(site), "process"):
        assert main(site, "--scheduled", "process") == 3


@budget(load="db")
@pytest.mark.parametrize("command", ["process", "watch"])
def test_a_scheduled_run_holds_automation_from_its_read_to_its_end(site, command, monkeypatch):
    adopt(site)
    cfg = site_cfg(site)
    seen = {}
    with closing(db.open_database(cfg, builds=False)) as other:
        read = pause.paused

        def spy(conn):
            seen["at read"] = pause.waiting(other)
            return read(conn)

        monkeypatch.setattr(pause, "paused", spy)
        monkeypatch.setitem(
            cli.COMMANDS,
            command,
            dataclasses.replace(
                cli.COMMANDS[command], handler=lambda *_a: seen.setdefault("at work", pause.waiting(other))
            ),
        )
        assert main(site, "--scheduled", *ARGV[command]) == 0
        assert seen == {"at read": 1, "at work": 1}, "SPEC 'Run lock': automation is held before the read, to the end"
        seen.clear()
        assert main(site, *ARGV[command]) == 0
        assert seen == {"at work": 0}, "a manual run holds no automation lock and reads no pause"


@budget(load="db")
def test_a_scheduled_watch_with_no_database_exits_4(tmp_path, capsys):
    sets = [f"database.name={pg.current().database(tmp_path.resolve(), built=False)}"]
    assert main(sets, "--scheduled", "watch") == 4, "SPEC 'CLI': as a command with locks"
    assert "error:" in capsys.readouterr().err


@budget(load="db")
def test_with_locks_off_the_pause_still_holds_and_state_pause_is_refused(paused, monkeypatch, capsys):
    calls = ran(monkeypatch, "process")
    off = [*paused, "lock.enabled=false"]
    assert main(off, "--scheduled", "process") == 0
    assert calls == [], "the pause is read with locks off too"
    assert main(off, "state", "pause") == 2, "with no locks state pause cannot tell when runs end"
    assert "lock.enabled is false" in capsys.readouterr().err


@budget(load="pure")
def test_only_the_automated_commands_take_scheduled():
    assert {name for name, c in cli.COMMANDS.items() if c.automated} == AUTOMATED
    with pytest.raises(SystemExit) as e:
        cli.main(["--scheduled", "status"])
    assert e.value.code == 2, "--scheduled on another command is a usage error"


# --- state pause and state resume


@budget(load="db")
def test_state_pause_waits_for_a_scheduled_run_only(site, monkeypatch, capsys):
    adopt(site)
    cfg = site_cfg(site)
    sleeps = []
    with ExitStack() as scheduled, running(cfg, "process"):  # a manual process holds IDLE: not waited for
        conn = scheduled.enter_context(closing(db.open_database(cfg, builds=False)))
        scheduled.enter_context(lock.held(conn, cfg, (), automation=True))

        def sleep(seconds):
            sleeps.append(seconds)
            assert len(sleeps) < 3, "state pause still waits once the scheduled run has ended"  # never hang
            scheduled.close()  # the scheduled run ends during the 1st wait

        monkeypatch.setattr(cli.time, "sleep", sleep)
        assert main(site, "state", "pause") == 0
    assert sleeps == [cli.PAUSE_POLL], "it waited while the scheduled run held automation, then returned"
    out = capsys.readouterr().out
    assert "waiting for 1 scheduled run(s) to end" in out
    assert "no scheduled run is running" in out


@budget(load="db")
def test_a_second_pause_keeps_the_first(paused):
    cfg = site_cfg(paused)
    with closing(db.open_database(cfg, builds=False)) as conn:
        first = pause.paused(conn)
        assert main(paused, "state", "pause") == 0
        assert pause.paused(conn) == first, "a pause already set keeps its time"
        assert first is not None
        assert first.endswith(f" {socket.gethostname()}"), "the pause names its host"


@budget(load="db")
def test_state_resume_ends_the_pause_and_is_refused_without_one(paused, capsys):
    assert main(paused, "state", "resume") == 0
    assert main(paused, "state", "resume") == 2, "no pause to end"
    assert "not paused" in capsys.readouterr().err


@budget(load="db")
def test_pause_and_resume_apply_no_step_and_work_beside_a_newer_database(site, tmp_path, monkeypatch):
    adopt(site)
    cfg = site_cfg(site)
    pending = pending_step(tmp_path, monkeypatch)
    with closing(db.open_database(cfg, builds=False)) as conn, db.transaction(conn):
        conn.execute("INSERT INTO schema_step (name, applied_at) VALUES ('9999_newer', 'x')")
    assert main(site, "state", "pause") == 0, "a step the program lacks refuses nothing"
    assert main(site, "state", "resume") == 0
    assert pending not in steps(cfg), "neither applies a step"


@budget(load="db")
@pytest.mark.parametrize("action", ["pause", "resume"])
def test_pause_and_resume_need_a_built_database(tmp_path, action):
    sets = [f"database.name={pg.current().database(tmp_path.resolve(), built=False)}"]
    assert main(sets, "state", action) == 2, "no database built: refused"


@budget(load="db")
def test_status_shows_the_pause(paused):
    with closing(db.open_database(site_cfg(paused), builds=False)) as conn:
        lines = status.report(conn, base_cfg()["workflow"]["attempt_limit"])
    assert lines[0].startswith("Automation paused since"), "SPEC 'CLI': status lists the pause first"


# --- the units


@budget(load="fs")
@pytest.mark.parametrize("command", sorted(c.replace(" ", "-") for c in AUTOMATED))
def test_every_unit_runs_its_command_scheduled(command):
    unit = configparser.ConfigParser(interpolation=None)
    unit.read(UNITS / f"manga-pipeline-{command}.service", encoding="utf-8")
    words = unit["Service"]["ExecStart"].split()
    # beside process, the resolver's OCR models do not fit the LXC's GPU (SPEC "Junk decisions", The resolver)
    sets = ["--set", "junk.ocr_device=cpu"] if command == "junk-resolve" else []
    assert words[1:] == ["-m", "manga_pipeline.cli", "--scheduled", *sets, *command.replace("-", " ").split()], (
        "SPEC 'Parts': the timers start each command with --scheduled"
    )
    args = cli.parser().parse_args(words[3:])
    assert args.scheduled, "the program takes the unit's command line"


# --- state pause --stop-runs


@budget(load="db", seconds=2)
def test_state_pause_stop_runs_ends_held_part_locks_and_records_stopped(site, capsys):
    """--stop-runs sets the pause, terminates sessions holding part run locks, and records them as stopped."""
    adopt(site)
    cfg = site_cfg(site)
    with closing(db.connect(cfg)) as setup, db.transaction(setup):
        workflow.set_meta(setup, "intake.last_start", "2026-01-01T00:00:00+00:00")
        workflow.set_meta(setup, "process@win.local.last_start", "2026-01-01T00:05:00+00:00")
    intake_conn = db.open_database(cfg, builds=False)
    proc_conn = db.open_database(cfg, builds=False)
    try:
        with (
            lock.held(intake_conn, cfg, ("intake",), lock.SHARED, automation=True),
            lock.held(proc_conn, cfg, ("process@win.local",), lock.SHARED, automation=True),
        ):
            assert main(site, "state", "pause", "--stop-runs") == 0, "--stop-runs exits 0 after stopping runs"
            out = capsys.readouterr().out
            assert "automation paused since" in out
            assert "no scheduled run is running" in out
            with closing(db.connect(cfg)) as check:
                assert pause.paused(check) is not None, "the pause is recorded"
                assert pause.waiting(check) == 0, "no scheduled run holds AUTOMATION after --stop-runs"
                for owner in ("intake", "process@win.local"):
                    assert not one(check, db.sql.SQL("SELECT {}").format(lock.held_sql(db.sql.Literal(owner)))), (
                        f"{owner}'s run lock is released once its session is terminated"
                    )
                    assert workflow.get_meta(check, f"{owner}.last_result") == "stopped", (
                        f"{owner} is recorded as stopped"
                    )
                    assert workflow.get_meta(check, f"{owner}.last_end") is not None, (
                        f"{owner} has a last_end timestamp"
                    )
    finally:
        intake_conn.close()
        proc_conn.close()


@budget(load="db", seconds=2)
def test_state_pause_stop_runs_stops_junk_resolve(site):
    """--stop-runs terminates a session holding the junk-resolve run lock and records it as stopped."""
    adopt(site)
    cfg = site_cfg(site)
    with closing(db.connect(cfg)) as setup, db.transaction(setup):
        workflow.set_meta(setup, "junk-resolve.last_start", "2026-01-01T00:00:00+00:00")
    res_conn = db.open_database(cfg, builds=False)
    try:
        with lock.held(res_conn, cfg, ("junk-resolve",), lock.SHARED, automation=True):
            assert main(site, "state", "pause", "--stop-runs") == 0
            with closing(db.connect(cfg)) as check:
                assert not one(check, db.sql.SQL("SELECT {}").format(lock.held_sql(db.sql.Literal("junk-resolve"))))
                assert workflow.get_meta(check, "junk-resolve.last_result") == "stopped"
    finally:
        res_conn.close()


@budget(load="db")
@pytest.mark.parametrize(
    ("locks", "idle"),
    [(("intake", "source"), lock.SHARED), ((), lock.EXCLUSIVE), (("custom-future-lock",), lock.SHARED)],
    ids=["source-switch", "exclusive-idle", "unknown-lock"],
)
def test_state_pause_stop_runs_does_not_terminate_non_part_commands(site, locks, idle):
    """Non-part locks (source, exclusive IDLE, unknown future locks) are left alone by --stop-runs."""
    adopt(site)
    cfg = site_cfg(site)
    with closing(db.open_database(cfg, builds=False)) as other, lock.held(other, cfg, locks, idle):
        assert main(site, "state", "pause", "--stop-runs") == 0
        assert one(other, "SELECT 1") == 1, "non-part session stays alive"


@budget(load="db")
def test_state_pause_stop_runs_twice_waits_like_plain_state_pause(site, monkeypatch, capsys):
    """A second --stop-runs finds no run lock held, keeps the pause, and waits on remaining scheduled runs."""
    adopt(site)
    cfg = site_cfg(site)
    with (
        closing(db.open_database(cfg, builds=False)) as intake_conn,
        lock.held(intake_conn, cfg, ("intake",), lock.SHARED, automation=True),
    ):
        assert main(site, "state", "pause", "--stop-runs") == 0
    with closing(db.open_database(cfg, builds=False)) as check:
        first_pause = pause.paused(check)
    sleeps = []
    with ExitStack() as watch_run:
        conn = watch_run.enter_context(closing(db.open_database(cfg, builds=False)))
        watch_run.enter_context(lock.held(conn, cfg, (), automation=True))

        def sleep(seconds):
            sleeps.append(seconds)
            assert len(sleeps) < 3, "never hang"
            watch_run.close()

        monkeypatch.setattr(cli.time, "sleep", sleep)
        capsys.readouterr()
        assert main(site, "state", "pause", "--stop-runs") == 0
    assert sleeps == [cli.PAUSE_POLL], "with no part run lock held, --stop-runs waits just like state pause"
    out = capsys.readouterr().out
    assert "stopped " not in out, "no part run was stopped on the second call"
    with closing(db.open_database(cfg, builds=False)) as check:
        assert pause.paused(check) == first_pause, "the existing pause timestamp is kept"


@budget(load="db")
def test_state_pause_without_stop_runs_leaves_part_session_alive(site, monkeypatch):
    """Plain `state pause` waits without terminating a session holding a part's run lock."""
    adopt(site)
    cfg = site_cfg(site)
    still_held = []
    with ExitStack() as run:
        conn = run.enter_context(closing(db.open_database(cfg, builds=False)))
        run.enter_context(lock.held(conn, cfg, ("intake",), lock.SHARED, automation=True))

        def sleep(_seconds):
            with closing(db.connect(cfg)) as check:
                still_held.append(one(check, db.sql.SQL("SELECT {}").format(lock.held_sql(db.sql.Literal("intake")))))
            run.close()

        monkeypatch.setattr(cli.time, "sleep", sleep)
        assert main(site, "state", "pause") == 0
    assert still_held == [True], "plain state pause does not terminate a held part run lock"


@budget(load="db", seconds=2)
def test_claim_held_by_stopped_run_is_freed_as_dead_claim_on_next_claim(site):
    """A chapter claimed by a run stopped via --stop-runs is freed as a dead owner's claim on the next claim."""
    adopt(site)
    cfg = site_cfg(site)
    with closing(db.connect(cfg)) as setup:
        sid = add_series(setup, "Alpha")
        cid = add_chapter(setup, sid, "c1", "convert", number=1)
        with db.transaction(setup):
            setup.execute(
                "UPDATE chapter SET status = 'claimed', claimed_by = 'process@remote', claim_count = 1 WHERE id = %s",
                (cid,),
            )
    remote = db.open_database(cfg, builds=False)
    try:
        with lock.held(remote, cfg, ("process@remote",), lock.SHARED, automation=True):
            assert main(site, "state", "pause", "--stop-runs") == 0
    finally:
        remote.close()
    with closing(db.connect(cfg)) as conn:
        ctx = workflow.context(cfg, conn, "process")
        reclaimed = present(workflow.claim(ctx, ("convert",)))
        assert reclaimed["id"] == cid, "dead claim from the stopped run is freed and claimed by the next run"
        assert chapter(conn, cid)["claimed_by"] == ctx.owner


@budget(load="db", seconds=2)
def test_state_pause_stop_runs_stops_run_acquiring_part_lock_during_wait(site, monkeypatch):
    """A scheduled run that takes its part lock after the initial stop_runs pass is caught inside the wait loop."""
    adopt(site)
    cfg = site_cfg(site)
    late = db.open_database(cfg, builds=False)
    real_stop = pause.stop_runs
    calls = 0

    def stop_with_late_arrival(conn):
        nonlocal calls
        calls += 1
        result = real_stop(conn)
        if calls == 1:
            # Simulate a scheduled run that already held AUTOMATION taking its part lock right after pass 1.
            late.execute("SELECT pg_try_advisory_lock(%s, hashtext(%s))", (lock.NAMESPACE, "export"))
        return result

    try:
        with lock.held(late, cfg, (), automation=True):
            monkeypatch.setattr(pause, "stop_runs", stop_with_late_arrival)
            assert main(site, "state", "pause", "--stop-runs") == 0
        assert calls == 2, "second stop_runs inside the wait loop catches and terminates the late lock holder"
        with closing(db.connect(cfg)) as check:
            assert workflow.get_meta(check, "export.last_result") == "stopped"
    finally:
        late.close()


@budget(load="db")
@pytest.mark.parametrize(
    ("still_alive", "want_stopped"),
    [(True, ["intake"]), (False, [])],
    ids=["slow-teardown-still-in-pg-stat-activity", "already-gone-before-signal"],
)
def test_stop_runs_records_stopped_only_when_false_terminate_backend_is_still_alive(
    site, monkeypatch, still_alive, want_stopped
):
    """When pg_terminate_backend returns False, stop_runs records stopped iff the pid is still in pg_stat_activity."""
    adopt(site)
    cfg = site_cfg(site)
    with closing(db.connect(cfg)) as conn:
        live_pid = one(conn, "SELECT pg_backend_pid()")
        pid = live_pid if still_alive else -1
        monkeypatch.setattr(lock, "run_lock_holders", lambda _conn, _owners: [(pid, "intake")])
        real_one_row = db.one_row

        def fake_one_row(c, query, params=()):
            if "pg_terminate_backend" in str(query):
                return db.row(pg_terminate_backend=False)
            return real_one_row(c, query, params)

        monkeypatch.setattr(db, "one_row", fake_one_row)
        stopped = pause.stop_runs(conn)
        assert stopped == want_stopped
        if want_stopped:
            assert workflow.get_meta(conn, "intake.last_result") == "stopped"
            assert workflow.get_meta(conn, "intake.last_end") is not None
        else:
            assert workflow.get_meta(conn, "intake.last_result") is None


@budget(load="db")
def test_state_pause_stop_runs_clears_review_open_when_stopping_junk_review(site):
    """Stopping a junk-review run also clears review_open so in-flight Claude junk commands are refused at once."""
    adopt(site)
    cfg = site_cfg(site)
    with closing(db.connect(cfg)) as setup, db.transaction(setup):
        setup.execute(
            """INSERT INTO question
                (series_key, key_kind, key_value, reasons, folder, created_at, review_id, review_open)
            VALUES ('alpha', 'signature', 'k1', '["ocr"]', 'f1', 't', 'rev1', 1)"""
        )
    review_conn = db.open_database(cfg, builds=False)
    try:
        with lock.held(review_conn, cfg, ("junk-review",), lock.SHARED, automation=True):
            assert main(site, "state", "pause", "--stop-runs") == 0
    finally:
        review_conn.close()
    with closing(db.connect(cfg)) as check:
        assert workflow.get_meta(check, "junk-review.last_result") == "stopped"
        assert one(check, "SELECT count(*) FROM question WHERE review_open = 1") == 0, (
            "stopping junk-review must clear review_open immediately"
        )
        with pytest.raises(workflow.Refused, match="this review has ended"):
            review.listing(check, cfg, "rev1")
        assert one(check, "SELECT count(*) FROM question WHERE review_open = 1") == 0, (
            "a stopped review_id must not re-open review_open on a later junk list"
        )


@budget(load="db")
def test_state_pause_stop_runs_sleeps_instead_of_spinning_on_slow_teardown(site, monkeypatch, capsys):
    """If an already-signalled run is still tearing down, state pause --stop-runs sleeps instead of busy-spinning."""
    adopt(site)
    sleeps = []
    waiting_calls = 0

    def fake_waiting(_conn):
        nonlocal waiting_calls
        waiting_calls += 1
        return 1 if waiting_calls <= 2 else 0

    monkeypatch.setattr(pause, "waiting", fake_waiting)
    monkeypatch.setattr(pause, "stop_runs", lambda _conn: ["intake"])
    monkeypatch.setattr(cli.time, "sleep", sleeps.append)
    assert main(site, "state", "pause", "--stop-runs") == 0
    assert sleeps == [cli.PAUSE_POLL, cli.PAUSE_POLL], "already-signalled owner falls through to PAUSE_POLL sleep"
    out = capsys.readouterr().out
    assert out.count("stopped 1 run(s): intake") == 1, "each signalled owner is printed once"
    assert "waiting for 1 scheduled run(s) to end" in out


# --- stopping scheduled parts cleanly between chapters


@budget(load="db")
@pytest.mark.parametrize(
    ("part", "mod"),
    [("intake", intake), ("process", process), ("export", export)],
)
@pytest.mark.parametrize("scheduled", [True, False], ids=["scheduled", "manual"])
def test_cli_passes_scheduled_flag_to_parts(site, monkeypatch, part, mod, scheduled):
    """cli.main passes --scheduled through as scheduled=True/False to intake, process, and export."""
    adopt(site)
    seen = []
    monkeypatch.setattr(mod, "run", lambda _cfg, _conn, *, scheduled=False: seen.append(scheduled))
    argv = ["--scheduled", part] if scheduled else [part]
    assert main(site, *argv) == 0
    assert seen == [scheduled]


@budget(load="db", seconds=2)
@pytest.mark.parametrize(
    ("scheduled", "want_done", "want_second"),
    [(True, 1, ("convert", "ready")), (False, 2, ("comicinfo", "ready"))],
    ids=["scheduled-stops-after-first", "manual-finishes-both"],
)
def test_process_run_respects_pause_only_when_scheduled(site, monkeypatch, scheduled, want_done, want_second):
    """process.run stops after finishing chapter 1 when scheduled and paused, recording last_result='ok'."""
    adopt(site)
    cfg = site_cfg(site)
    with closing(db.connect(cfg)) as setup:
        sid = add_series(setup, "Alpha")
        first = add_chapter(setup, sid, "c1", "convert", number=1)
        second = add_chapter(setup, sid, "c2", "convert", number=2)
    worked = []

    def fake_convert(ctx, row):
        worked.append(row["id"])
        pause.set_pause(ctx.conn)
        return workflow.Done()

    monkeypatch.setitem(process.STAGES, "convert", fake_convert)
    monkeypatch.setattr(junk, "want_clip_sha", lambda _cfg: "")
    with closing(db.connect(cfg)) as conn:
        process.run(cfg, conn, scheduled=scheduled)
        assert len(worked) == want_done
        assert worked[0] == first
        assert chapter(conn, first)["stage"] == "comicinfo"
        second_row = chapter(conn, second)
        assert (second_row["stage"], second_row["status"]) == want_second
        assert workflow.get_meta(conn, f"{workflow.owner('process')}.last_result") == "ok"


def _add_export_series(conn, name, *, kavita_series_id=None, folder=None):
    with db.transaction(conn):
        return one(
            conn,
            """INSERT INTO series (name, kavita_series_id, kavita_library_id, origin, folder, admitted_at)
            VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
            (
                name,
                kavita_series_id,
                LIBRARY_ID if kavita_series_id is not None else None,
                "kavita" if kavita_series_id is not None else "new",
                folder or f"library/{name}",
                "2026-01-01T00:00:00+00:00",
            ),
        )


def _run_export(world, monkeypatch, *, scheduled):
    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: world.kavita)
    with closing(db.connect(world.cfg)) as conn:
        export.run(world.cfg, conn, scheduled=scheduled)


@budget(load="db", seconds=3)
def test_export_scheduled_paused_during_comicinfo_skips_later_work(tmp_path, monkeypatch):
    """When paused during comicinfo, scheduled export skips publish/folder_moved, confirm, new_series, and writes."""
    world = World(tmp_path)
    with closing(db.connect(world.cfg)) as setup:
        ksid = _add_export_series(setup, "Known", kavita_series_id=10, folder="library/Known")
        nsid = _add_export_series(setup, "New One", kavita_series_id=None, folder="library/New One")
        c1 = add_chapter(setup, ksid, "c1", "comicinfo", number=1)
        c2 = add_chapter(setup, ksid, "c2", "comicinfo", number=2)
        n1 = add_chapter(setup, nsid, "n1", "publish", number=1)
    called = []

    def fake_comicinfo(ctx, row):
        called.append(("comicinfo", row["id"]))
        pause.set_pause(ctx.conn)
        return workflow.Done()

    monkeypatch.setattr(comicinfo, "run", fake_comicinfo)
    monkeypatch.setattr(export, "folder_moved", lambda *_a: called.append(("folder_moved",)) or False)
    monkeypatch.setattr(confirm, "run", lambda *_a: called.append(("confirm",)) or workflow.Done())
    monkeypatch.setattr(rewrite, "restore_all", lambda *_a, **_kw: called.append(("restore_all",)))
    monkeypatch.setattr(kavita_write, "run", lambda *_a: called.append(("kavita_write",)))
    _run_export(world, monkeypatch, scheduled=True)
    assert called == [("comicinfo", c1)], "pause during comicinfo stops before chapter 2 and all post-comicinfo steps"
    with closing(db.connect(world.cfg)) as check:
        assert chapter(check, c1)["stage"] == "publish"
        assert chapter(check, c2)["stage"] == "comicinfo"
        assert chapter(check, c2)["status"] == "ready"
        assert chapter(check, n1)["stage"] == "publish"
        assert chapter(check, n1)["status"] == "ready"
    assert not (world.library / "New One").exists()
    assert [w for w in world.kavita.writes if w[0] == "scan_library"] == []


@budget(load="db", seconds=3)
def test_export_scheduled_paused_during_publish_stops_and_requests_scan(tmp_path, monkeypatch):
    """When paused during publish of a Kavita series, scheduled export stops before chapter 2 and requests a scan."""
    world = World(tmp_path)
    with closing(db.connect(world.cfg)) as setup:
        ksid = _add_export_series(setup, "Known", kavita_series_id=10, folder="library/Known")
        c1 = add_chapter(setup, ksid, "c1", "publish", number=1)
        c2 = add_chapter(setup, ksid, "c2", "publish", number=2)
    called = []

    def fake_publish(ctx, row):
        called.append(("publish", row["id"]))
        pause.set_pause(ctx.conn)

        def mark_due(c):
            c.execute("UPDATE series SET scan_due = 1 WHERE id = %s", (row["series_id"],))

        return workflow.Done(record=mark_due)

    monkeypatch.setattr(publish, "run", fake_publish)
    monkeypatch.setattr(export, "folder_moved", lambda *_a: False)
    monkeypatch.setattr(confirm, "run", lambda *_a: called.append(("confirm",)) or workflow.Done())
    monkeypatch.setattr(rewrite, "restore_all", lambda *_a, **_kw: called.append(("restore_all",)))
    monkeypatch.setattr(kavita_write, "run", lambda *_a: called.append(("kavita_write",)))
    _run_export(world, monkeypatch, scheduled=True)
    assert called == [("publish", c1)], "pause during publish stops before chapter 2, confirm, restore, and writes"
    with closing(db.connect(world.cfg)) as check:
        assert chapter(check, c1)["stage"] == "confirm"
        assert chapter(check, c2)["stage"] == "publish"
        assert chapter(check, c2)["status"] == "ready"
    assert [w for w in world.kavita.writes if w[0] == "scan_library"] == [("scan_library", LIBRARY_ID)]


@budget(load="db", seconds=3)
def test_export_scheduled_paused_during_new_series_finishes_series_whole_and_skips_next(tmp_path, monkeypatch):
    """When paused during a new series' publish, export finishes that series whole, skips the next, and scans."""
    world = World(tmp_path)
    with closing(db.connect(world.cfg)) as setup:
        sid_a = _add_export_series(setup, "New A", kavita_series_id=None, folder="library/New A")
        sid_b = _add_export_series(setup, "New B", kavita_series_id=None, folder="library/New B")
        a1 = add_chapter(setup, sid_a, "a1", "publish", number=1)
        a2 = add_chapter(setup, sid_a, "a2", "publish", number=2)
        b1 = add_chapter(setup, sid_b, "b1", "publish", number=1)
    published = []

    def fake_publish(ctx, row):
        published.append(row["id"])
        pause.set_pause(ctx.conn)

        def mark_due(c):
            c.execute("UPDATE series SET scan_due = 1 WHERE id = %s", (row["series_id"],))

        return workflow.Done(record=mark_due)

    monkeypatch.setattr(publish, "run", fake_publish)
    monkeypatch.setattr(rewrite, "restore_all", lambda *_a, **_kw: pytest.fail("restore_all must not run while paused"))
    monkeypatch.setattr(kavita_write, "run", lambda *_a: pytest.fail("kavita_write must not run while paused"))
    _run_export(world, monkeypatch, scheduled=True)
    assert published == [a1, a2], "New A started landing before pause so both its chapters land whole"
    assert (world.library / "New A").is_dir()
    assert not (world.library / "New B").exists(), "New B must not start while paused"
    with closing(db.connect(world.cfg)) as check:
        assert chapter(check, b1)["stage"] == "publish"
        assert chapter(check, b1)["status"] == "ready"
    assert [w for w in world.kavita.writes if w[0] == "scan_library"] == [("scan_library", LIBRARY_ID)]


@budget(load="db", seconds=3)
@pytest.mark.parametrize("due", [False, True], ids=["not-due", "due-scan"])
def test_export_scheduled_paused_skips_charging_and_touching_unchecked_waits(tmp_path, monkeypatch, due):
    """Pausing before confirm/restore never touches or charges unchecked waits, even when a due scan fires."""
    world = World(tmp_path)
    old_stamp = "2000-01-01T00:00:00+00:00"
    with closing(db.connect(world.cfg)) as setup:
        ksid = _add_export_series(setup, "Known", kavita_series_id=10, folder="library/Known")
        add_chapter(setup, ksid, "c1", "comicinfo", number=1)
        wait_cid = add_chapter(setup, ksid, "w1", "confirm", number=2)
        with db.transaction(setup):
            workflow.set_meta(setup, export.REQUESTED_AT, old_stamp)
            if due:
                setup.execute("UPDATE series SET scan_due = 1 WHERE id = %s", (ksid,))
            setup.execute(
                """UPDATE chapter SET status = 'waiting', waiting_on = 'kavita_scan', updated_at = %s
                WHERE id = %s""",
                (old_stamp, wait_cid),
            )
            setup.execute(
                """INSERT INTO published_file (
                    series_id, library_path, origin, state, identity, indexed_since, wait_charges
                ) VALUES (%s, 'library/Known/Ch.3.cbz', 'pipeline', 'confirmed', '["",null,null,3,""]', %s, 0)""",
                (ksid, old_stamp),
            )
    called = []

    def fake_comicinfo(ctx, _row):
        pause.set_pause(ctx.conn)
        return workflow.Done()

    monkeypatch.setattr(comicinfo, "run", fake_comicinfo)
    monkeypatch.setattr(rewrite, "finish_all", lambda _ctx: called.append("finish_all") or set())
    monkeypatch.setattr(rewrite, "touch_waiting", lambda *_a: called.append("touch_waiting") or 0)
    monkeypatch.setattr(rewrite, "charge_waits", lambda *_a: called.append("rewrite_charge_waits") or 0)
    monkeypatch.setattr(workflow, "charge_waits", lambda *_a: called.append("workflow_charge_waits") or 0)
    _run_export(world, monkeypatch, scheduled=True)
    assert called == ["finish_all"], "finish_all still runs, while unchecked waits are never touched or charged"
    want_scans = [("scan_library", LIBRARY_ID)] if due else []
    assert [w for w in world.kavita.writes if w[0] == "scan_library"] == want_scans
    with closing(db.connect(world.cfg)) as check:
        assert chapter(check, wait_cid)["attempts"] == 0
        assert one(check, "SELECT wait_charges FROM published_file") == 0


@budget(load="db", seconds=3)
def test_export_scheduled_paused_finishes_previously_started_new_series(tmp_path, monkeypatch):
    """If an earlier run left a new series partially published (scan_due=1), paused export finishes it whole."""
    world = World(tmp_path)
    with closing(db.connect(world.cfg)) as setup:
        sid_a = _add_export_series(setup, "New A", kavita_series_id=None, folder="library/New A")
        sid_b = _add_export_series(setup, "New B", kavita_series_id=None, folder="library/New B")
        ksid = _add_export_series(setup, "Known", kavita_series_id=10, folder="library/Known")
        add_chapter(setup, ksid, "k1", "comicinfo", number=1)
        a2 = add_chapter(setup, sid_a, "a2", "publish", number=2)
        b1 = add_chapter(setup, sid_b, "b1", "publish", number=1)
        with db.transaction(setup):
            setup.execute("UPDATE series SET scan_due = 1 WHERE id = %s", (sid_a,))
            setup.execute(
                """INSERT INTO published_file (series_id, library_path, origin, state, identity)
                VALUES (%s, 'library/New A/Ch.1.cbz', 'pipeline', 'confirmed', '["",null,null,1,""]')""",
                (sid_a,),
            )
    published = []

    def fake_comicinfo(ctx, _row):
        pause.set_pause(ctx.conn)
        return workflow.Done()

    def fake_publish(_ctx, row):
        published.append(row["id"])
        return workflow.Done()

    monkeypatch.setattr(comicinfo, "run", fake_comicinfo)
    monkeypatch.setattr(publish, "run", fake_publish)
    monkeypatch.setattr(rewrite, "restore_all", lambda *_a, **_kw: pytest.fail("restore_all must not run while paused"))
    monkeypatch.setattr(kavita_write, "run", lambda *_a: pytest.fail("kavita_write must not run while paused"))
    _run_export(world, monkeypatch, scheduled=True)
    assert published == [a2], "previously started New A finishes landing before scan_due is cleared"
    assert not (world.library / "New B").exists(), "unstarted New B is skipped while paused"
    with closing(db.connect(world.cfg)) as check:
        assert chapter(check, b1)["stage"] == "publish"
        assert chapter(check, b1)["status"] == "ready"
        assert one(check, "SELECT scan_due FROM series WHERE id = %s", (sid_a,)) == 0
    assert [w for w in world.kavita.writes if w[0] == "scan_library"] == [("scan_library", LIBRARY_ID)]


@budget(load="db", seconds=3)
def test_export_unscheduled_ignores_pause_across_all_phases(tmp_path, monkeypatch):
    """A manual export run ignores pause in publish, confirm, new_series, restore_all, and kavita_write."""
    world = World(tmp_path)
    with closing(db.connect(world.cfg)) as setup:
        ksid = _add_export_series(setup, "Known", kavita_series_id=10, folder="library/Known")
        nsid = _add_export_series(setup, "New One", kavita_series_id=None, folder="library/New One")
        add_chapter(setup, ksid, "k1", "comicinfo", number=1)
        add_chapter(setup, ksid, "k2", "publish", number=2)
        add_chapter(setup, ksid, "k3", "confirm", number=3)
        add_chapter(setup, nsid, "n1", "publish", number=1)
    called = []

    def fake_comicinfo(ctx, _row):
        called.append("comicinfo")
        pause.set_pause(ctx.conn)
        return workflow.Done()

    monkeypatch.setattr(comicinfo, "run", fake_comicinfo)
    monkeypatch.setattr(export, "folder_moved", lambda *_a: False)
    monkeypatch.setattr(publish, "run", lambda *_a: called.append("publish") or workflow.Done())
    monkeypatch.setattr(confirm, "run", lambda *_a: called.append("confirm") or workflow.Done())
    monkeypatch.setattr(rewrite, "restore_all", lambda *_a, **_kw: called.append("restore_all"))
    monkeypatch.setattr(kavita_write, "run", lambda *_a: called.append("kavita_write"))
    _run_export(world, monkeypatch, scheduled=False)
    assert called == [
        "comicinfo",
        "publish",
        "publish",
        "confirm",
        "confirm",
        "confirm",
        "publish",
        "restore_all",
        "kavita_write",
    ]


@budget(load="db", seconds=2)
def test_intake_run_scheduled_stops_after_current_chapter_when_paused(tmp_path, monkeypatch):
    """intake.run stops after finishing chapter 1 when scheduled and paused, recording last_result='ok'."""
    world = World(tmp_path)
    with closing(db.connect(world.cfg)) as setup:
        sid = add_series(setup, "Alpha")
        first = add_chapter(setup, sid, "c1", "discover", number=1)
        second = add_chapter(setup, sid, "c2", "discover", number=2)
    worked = []

    def fake_discover(ctx, row):
        worked.append(row["id"])
        pause.set_pause(ctx.conn)
        return workflow.Done()

    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: world.kavita)
    monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: world.suwayomi)
    monkeypatch.setattr(metadata_step, "sync_and_sweep", lambda _ctx: False)
    monkeypatch.setattr(intake.discovery, "scan", lambda _ctx: [])
    monkeypatch.setattr(intake.conversions, "clean_links", lambda *_a: None)
    monkeypatch.setattr(intake.conversions, "queue", lambda *_a: None)
    monkeypatch.setitem(intake.STAGES, "discover", fake_discover)
    with closing(db.connect(world.cfg)) as conn:
        intake.run(world.cfg, conn, scheduled=True)
        assert worked == [first]
        assert chapter(conn, first)["stage"] == "validate"
        assert (chapter(conn, second)["stage"], chapter(conn, second)["status"]) == ("discover", "ready")
        assert workflow.get_meta(conn, "intake.last_result") == "ok"
