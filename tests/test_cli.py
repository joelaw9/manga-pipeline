"""The entry point runs each command in its row of the command table (SPEC "CLI", "Run lock", "Logging", "Preflight").

Config (with env and --set), its locks, its log file, its preflight checks, its handler; a bad config is a usage
error, a held lock exits 3, a hard preflight problem exits 4.
"""

import dataclasses
import errno
import io
import logging
import os
import signal
import subprocess
import sys
from contextlib import closing

import pytest
import yaml

from manga_pipeline import cli, config, db, discovery, errors, fleet, lock, preflight, status, workflow
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.errors import Unreachable
from manga_pipeline.metadata import sources

from tests import TEST_CONFIG, TEST_SETTINGS, base_cfg, pg
from tests.builders import add_chapter, add_series, config_file, one, running
from tests.fakes.kavita import FakeKavita
from tests.fakes.sources import fake_sources
from tests.fakes.suwayomi import FakeSuwayomi
from tests.test_junk_stage import Site
from tests.timing import budget
from tests.world import cbz

log = logging.getLogger("manga_pipeline.cli")
ARGV = {
    "intake": ["intake"],
    "process": ["process"],
    "export": ["export"],
    "status": ["status"],
    "report": ["report"],
    "retry": ["retry", "1"],
    "chapter use": ["chapter", "use", "1", "2"],
    "chapter take": ["chapter", "take", "1"],
    "chapter drop": ["chapter", "drop", "1"],
    "smoke": ["smoke"],
    "watch": ["watch"],
    "series link": ["series", "link", "1", "2"],
    "series set-id": ["series", "set-id", "1", "anilist", "2"],
    "series new": ["series", "new", "1"],
    "series refetch-covers": ["series", "refetch-covers", "1"],
    "series edit": ["series", "edit", "edits.json"],
    "series names": ["series", "names"],
    "series rename": ["series", "rename", "1", "--yes"],
    "series diff": ["series", "diff"],
    "rewrite drop": ["rewrite", "drop", "1"],
    "rewrite retry": ["rewrite", "retry", "1"],
    "rewrite rebuild": ["rewrite", "rebuild", "1"],
    "rewrite restore": ["rewrite", "restore", "1"],
    "junk list": ["junk", "list"],
    "junk show": ["junk", "show", "1"],
    "junk decide": ["junk", "decide", "1", "content"],
    "junk rows": ["junk", "rows"],
    "junk redecide": ["junk", "redecide", "1", "content"],
    "junk no-train": ["junk", "no-train", "1"],
    "junk undo": ["junk", "undo", "1"],
    "junk backup": ["junk", "backup", "bak"],
    "junk seams": ["junk", "seams", "1"],
    "junk cut": ["junk", "cut", "1:0", "0:10"],
    "junk blank": ["junk", "blank", "1:0", "0,0,10,10"],
    "file remove": ["file", "remove", "1", "--yes"],
    "junk inspect": ["junk", "inspect", "1"],
    "junk offer": ["junk", "offer", "1", "3"],
    "junk check": ["junk", "check", "1"],
    "junk sweep": ["junk", "sweep", "1"],
    "junk reach": ["junk", "reach"],
    "junk audit": ["junk", "audit"],
    "junk restore": ["junk", "restore", "bak"],
    "junk review": ["junk", "review"],
    "junk resolve": ["junk", "resolve"],
    "junk resolve-retry": ["junk", "resolve-retry", "1"],
    "junk resolve-record": ["junk", "resolve-record", "1", "resolved"],
    "junk worklist": ["junk", "worklist"],
    "source survey": ["source", "survey"],
    "source measure": ["source", "measure", "1"],
    "source candidates": ["source", "candidates", "1"],
    "source sample": ["source", "sample", "1", "2"],
    "source switch": ["source", "switch", "1", "2", "--yes"],
    "source new": ["source", "new", "2", "--name", "Alpha (Manhwa)", "--yes"],
    "source replace": ["source", "replace", "1", "2", "--all", "--yes"],
    "source retire": ["source", "retire", "1", "2", "--yes"],
    "source migrate": ["source", "migrate", "1", "2", "--retire", "3", "--yes"],
    "state reset": ["state", "reset", "--yes"],
    "state adopt": ["state", "adopt", "--yes"],
    "state version": ["state", "version", "--yes"],
    "settings list": ["settings", "list"],
    "settings set": ["settings", "set", "export.rewrites_open=1"],
    "state pause": ["state", "pause"],
    "state resume": ["state", "resume"],
    "state retire-owner": ["state", "retire-owner", "process@old", "--yes"],
    "state doctor": ["state", "doctor"],
}
PARTS = ("intake", "process", "export", "junk-review", "junk-resolve", "source")
LOCKED = ["runtime version", "free disk space", "folder layout", "share folders"]
PART_CHECKS = [*LOCKED, "share free space", "workflow settings", "share ownership", "fleet version"]
SOURCE_WRITE_CHECKS = [*PART_CHECKS, "service settings", "naming overrides"]
# SPEC "Run lock", "Logging", "Preflight": (locks held, log file, checks run) per command. "idle": the idle lock held
# (shared or exclusive); "idle exclusive": held exclusive.
SPEC = {
    "intake": ({"intake", "idle"}, "intake.log", [*PART_CHECKS, "service settings", "naming overrides"]),
    "process": (
        {"process", "idle"},
        "process.log",
        [
            *PART_CHECKS,
            "OCR device",
            "inpaint model",
            "ML model",
            "junk word lists",
            "image tools",
            "scorer",
            "scratch space",
            "long paths",
            "naming overrides",
        ],
    ),
    "export": (
        {"export", "idle"},
        "export.log",
        [*PART_CHECKS, "service settings", "naming overrides", "discord settings"],
    ),
    "status": (set(), None, []),
    "report": (set(), None, []),
    "retry": (set(), None, []),
    "chapter use": (set(), None, []),
    "chapter take": (set(), None, ["share folders"]),
    "chapter drop": (set(), None, ["share folders"]),
    "smoke": (set(), None, ["workflow settings", "service settings"]),
    "watch": (set(), None, ["runtime version", "incident settings", "discord settings", "discord webhook"]),
    "series link": (set(), None, ["workflow settings", "service settings"]),
    "series set-id": (set(), None, []),
    "series new": (set(), None, []),
    "series refetch-covers": (set(), None, []),
    "series edit": (set(), None, ["workflow settings", "share folders", "naming overrides"]),
    "series names": (set(), None, ["workflow settings", "share folders", "naming overrides", "service settings"]),
    "series rename": (
        {"idle", "idle exclusive"},
        "rename.log",
        [*LOCKED, "share ownership", "workflow settings", "naming overrides", "service settings"],
    ),
    "series diff": (set(), None, ["workflow settings", "share folders", "naming overrides"]),
    "rewrite drop": (set(), None, []),
    "rewrite retry": (set(), None, []),
    "rewrite rebuild": (set(), None, ["workflow settings", "share folders", "share free space"]),
    "rewrite restore": (set(), None, ["workflow settings", "share folders", "share free space", "service settings"]),
    "junk list": (set(), None, []),
    "junk show": (set(), None, []),
    "junk decide": (set(), None, []),
    "junk rows": (set(), None, []),
    "junk redecide": (set(), None, []),
    "junk no-train": (set(), None, []),
    "junk undo": (set(), None, []),
    "junk backup": (set(), None, []),
    "junk seams": (set(), None, [*LOCKED, "scratch space", "OCR device"]),
    "junk cut": ({"idle"}, None, [*LOCKED, "workflow settings", "fleet version", "scratch space", "OCR device"]),
    "junk blank": ({"idle"}, None, [*LOCKED, "workflow settings", "fleet version", "scratch space"]),
    "file remove": ({"idle"}, None, [*LOCKED, "workflow settings", "share ownership"]),
    "junk inspect": (set(), None, [*LOCKED, "scratch space"]),
    "junk offer": (set(), None, []),
    "junk check": (
        set(),
        None,
        ["workflow settings", "share folders", "scratch space", "OCR device", "junk word lists", "naming overrides"],
    ),
    "junk sweep": (set(), None, ["workflow settings", "share folders", "scratch space"]),
    "junk reach": (set(), None, []),
    "junk audit": (set(), None, []),
    "junk restore": ({"idle", "idle exclusive"}, None, []),
    "junk review": (
        {"junk-review", "idle"},
        "junk-review.log",
        [*LOCKED, "workflow settings", "share ownership", "fleet version", "Claude settings", "ML model (review)"],
    ),
    "junk resolve": (
        {"junk-resolve", "idle"},
        "junk-resolve.log",
        [
            *LOCKED,
            "workflow settings",
            "share ownership",
            "fleet version",
            "Claude settings",
            "scratch space",
            "OCR device",
            "inpaint model",
            "junk word lists",
        ],
    ),
    "junk resolve-retry": ({"junk-resolve"}, None, []),
    "junk resolve-record": (set(), None, []),
    "junk worklist": (set(), None, []),
    "source survey": (set(), None, ["workflow settings", "service settings", "share folders"]),
    "source measure": (set(), None, ["workflow settings", "service settings", "share folders"]),
    "source candidates": (set(), None, ["workflow settings", "service settings"]),
    "source sample": (
        {"source", "idle"},
        "source.log",
        [
            *LOCKED,
            "workflow settings",
            "fleet version",
            "service settings",
            "OCR device",
            "junk word lists",
            "scratch space",
        ],
    ),
    "source switch": ({"intake", "source", "idle"}, "source.log", SOURCE_WRITE_CHECKS),
    "source new": ({"intake", "source", "idle"}, "source.log", SOURCE_WRITE_CHECKS),
    "source replace": ({"intake", "source", "idle"}, "source.log", SOURCE_WRITE_CHECKS),
    "source retire": ({"intake", "source", "idle"}, "source.log", SOURCE_WRITE_CHECKS),
    "source migrate": ({"intake", "source", "idle"}, "source.log", SOURCE_WRITE_CHECKS),
    "state reset": ({"idle", "idle exclusive"}, None, [*LOCKED, "share ownership"]),
    "state adopt": ({"idle", "idle exclusive"}, None, [*LOCKED, "staging folder"]),
    "state version": (
        {"idle", "idle exclusive"},
        None,
        ["runtime version", "free disk space", "image tools", "scorer"],
    ),
    "settings list": (set(), None, []),
    "settings set": (set(), None, []),
    "state pause": (set(), None, []),
    "state resume": (set(), None, []),
    "state retire-owner": (set(), None, ["runtime version"]),
    "state doctor": (set(), None, ["workflow settings", "service settings", "share folders", "naming overrides"]),
}


@budget(load="pure")
def test_command_spec_covers_all_commands():
    """ARGV and SPEC cover every entry in cli.COMMANDS."""
    assert set(ARGV) == set(SPEC) == set(cli.COMMANDS)


@pytest.fixture
def site(tmp_path):
    """Provide --set items giving a run its own folders under tmp_path (make_site)."""
    return make_site(tmp_path)


def make_site(tmp_path):
    """Return --set items giving a run its own folders under tmp_path.

    The staging folder is present (the share is mounted) and there is no owner file yet.
    """
    (tmp_path / "share" / "staging").mkdir(parents=True)
    (tmp_path / "share" / "downloads" / "mangas").mkdir(parents=True)
    (tmp_path / "share" / "retention").mkdir()
    (tmp_path / "share" / "library").mkdir()
    (tmp_path / "share" / "candidates").mkdir()
    (tmp_path / "share" / "covers").mkdir()
    (tmp_path / "overrides").mkdir()
    return [
        f"logging.dir={tmp_path / 'logs'}",
        f"database.name={pg.current().database(tmp_path.resolve(), built=True)}",
        *(f"paths.{key}={tmp_path / 'share' / key}" for key in config.SHARE_ROOTS),
        f"paths.scratch={tmp_path / 'scratch'}",
        f"paths.naming_overrides={tmp_path / 'overrides'}",
    ]


def adopt(site):
    """Run state adopt and store this machine's digest as the fleet's (as state version --yes, with the fake tools)."""
    assert run(site, "state adopt") == 0
    cfg = site_cfg(site)
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        fleet.store(conn, cfg)


def run(site, command, *extra):
    return cli.main([*(a for item in site for a in ("--set", item)), *extra, *ARGV[command]])


def site_cfg(site):
    return config.with_shared(config.load_machine(sets=site), config.read_shared(TEST_SETTINGS), site)


def log_files(site):
    folder = config.abs_path(site_cfg(site)["logging"]["dir"])
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


@budget(load="pure")
def test_junk_blank_extra_checks_requires_inpaint_model_only_with_infill():
    """Junk blank requires INPAINT_MODEL only when --infill is passed; flat blanks skip it."""
    p = cli.parser()
    flat_args = p.parse_args(["junk", "blank", "1:0", "0,0,10,10"])
    infill_args = p.parse_args(["junk", "blank", "1:0", "0,0,10,10", "--infill"])
    extra = cli.COMMANDS["junk blank"].extra_checks
    assert extra is not None
    assert extra(flat_args) == ()
    assert extra(infill_args) == (preflight.INPAINT_MODEL,)


@budget(load="fs")
@pytest.mark.parametrize("command", list(ARGV))
def test_each_command_runs_in_its_table_row(site, command, monkeypatch):
    seen = {}

    def probe(cfg, _args, _conn):
        held = set()
        with closing(db.connect(cfg)) as other:  # another session asks for each lock
            tries = {name: ([workflow.owner(name)], None) for name in PARTS}
            tries |= {"idle": ([], lock.EXCLUSIVE), "idle exclusive": ([], lock.SHARED)}
            for what, (names, idle) in tries.items():
                try:
                    with lock.held(other, names, idle):
                        pass
                except lock.LockHeld:
                    held.add(what)
        seen["locks"] = held
        log.info("probe ran")

    monkeypatch.setattr(preflight, "run", lambda _cfg, checks: seen.setdefault("checks", [c.name for c in checks]))
    monkeypatch.setitem(cli.COMMANDS, command, dataclasses.replace(cli.COMMANDS[command], handler=probe))
    assert run(site, command) == 0
    locks, log_file, checks = SPEC[command]
    assert (seen["locks"], seen["checks"]) == (locks, checks), "the command takes its locks and runs its checks"
    assert log_files(site) == ([log_file] if log_file else []), "only a command with its own lock has a log file"


@budget(load="pure")
def test_a_locked_command_without_its_connection_is_refused():
    """A command that takes locks runs with the connection holding them; without one it fails before its handler."""
    with pytest.raises(RuntimeError, match="without its connection"):
        cli.locked_connection(None)


@budget(load="db")
def test_part_logs_that_it_ran(site, tmp_path, monkeypatch):
    adopt(site)
    # intake asks Kavita and Suwayomi for the library each run: empty fakes
    monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: FakeSuwayomi(tmp_path / "share" / "downloads"))
    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: FakeKavita({}, {"/kavita": str(tmp_path)}))
    monkeypatch.setattr(sources, "new_sources", fake_sources)
    assert run(site, "intake") == 0
    log_file = config.abs_path(site_cfg(site)["logging"]["dir"]) / "intake.log"
    assert "intake: run ended: ok" in log_file.read_text(encoding="utf-8")


@budget(load="subprocess")
def test_module_run_writes_the_log(site, tmp_path):
    # python -m runs cli.py as __main__, which the in-process tests above never do.
    adopt(site)
    path = config_file(tmp_path, site_cfg(site))
    # The fake tools' versions, as in this process (the fleet digest reads them), then cli.py run as __main__.
    main = (
        "import runpy, sys; from tests.fakes import convert; convert.install(setattr); "
        "sys.argv[0] = 'manga_pipeline.cli'; runpy.run_module('manga_pipeline.cli', run_name='__main__')"
    )
    done = subprocess.run(
        [sys.executable, "-c", main, "--config", str(path), "export"],
        cwd=config.ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "export: run ended: ok" in (tmp_path / "logs" / "export.log").read_text(encoding="utf-8")


@budget(load="fs")
@pytest.mark.parametrize(
    ("command", "holder"),
    [
        (["intake"], "intake"),
        (["export"], "export"),
        (["junk", "review"], "junk-review"),
        (["junk", "resolve"], "junk-resolve"),
        (ARGV["state reset"], "intake"),
        (ARGV["state adopt"], "intake"),
    ],
)
def test_held_lock_exits_3_without_opening_a_log_file(site, command, holder, capsys):
    with running(site_cfg(site), holder):
        assert cli.main([*(a for item in site for a in ("--set", item)), *command]) == 3, (
            "a run must stop at once while another holds a lock it takes"
        )
    err = capsys.readouterr().err
    assert "holds the lock" in err, "the error names the held lock"
    assert log_files(site) == [], "a refused run must not open the log file the holder writes"


@budget(load="db")
def test_adopt_lets_a_part_pass_preflight(site, capsys):
    assert run(site, "process") == 4, "a share no database adopted stops every part"
    assert "share ownership" in capsys.readouterr().err
    adopt(site)
    assert run(site, "process") == 0


@budget(load="db")
def test_share_owned_by_another_database_exits_4(site, capsys):
    adopt(site)
    preflight.owner_file(site_cfg(site)).write_text("another-database", encoding="utf-8")
    assert run(site, "export") == 4
    assert "holds database id 'another-database'" in capsys.readouterr().err


@budget(load="db")
def test_junk_review_on_an_unmounted_share_exits_4(site, capsys):
    adopt(site)
    preflight.owner_file(site_cfg(site)).unlink()  # the share is not mounted: its owner file is not there
    assert cli.main([*(a for item in site for a in ("--set", item)), "junk", "review"]) == 4
    assert "share ownership" in (err := capsys.readouterr().err), err
    assert "is missing" in err, err


@budget(load="db")
def test_adopt_without_the_staging_folder_exits_4_and_creates_it_not(site, tmp_path, capsys):
    (tmp_path / "share" / "staging").rmdir()
    assert run(site, "state adopt") == 4, "an unmounted share is never adopted"
    assert "staging folder: paths.staging" in capsys.readouterr().err
    assert not (tmp_path / "share" / "staging").exists()


@budget(load="pure")
@pytest.mark.parametrize("command", ["state reset", "state adopt"])
def test_state_commands_refuse_without_yes(command, capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(ARGV[command][:2])
    assert exit_.value.code == 2
    assert "--yes" in capsys.readouterr().err


@budget(load="fs")
def test_bad_logging_value_is_a_usage_error(site, capsys):
    with pytest.raises(SystemExit) as exit_:
        run(site, "status", "--set", "logging.level=LOUD")
    assert exit_.value.code == 2
    assert "logging.level" in capsys.readouterr().err


@budget(load="fs")
def test_set_and_env_reach_the_run(site, monkeypatch):
    monkeypatch.setenv(f"{config.ENV_PREFIX}_LOGGING_KEEP_DAYS", "3")
    seen = []
    real = cli.logs.setup
    monkeypatch.setattr(cli.logs, "setup", lambda cfg, command: seen.append(cfg) or real(cfg, command))
    assert run(site, "status", "--set", "logging.level=WARNING") == 0
    assert [(c["logging"]["level"], c["logging"]["keep_days"]) for c in seen] == [("WARNING", 3)], (
        "the run's config carries --set and the environment"
    )


@budget(load="fs")
def test_bad_set_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(["--set", "logging.keep_days=14days", "status"])
    assert exit_.value.code == 2
    assert "--set logging.keep_days: must be int" in capsys.readouterr().err


@budget(load="fs")
def test_hard_preflight_failure_exits_4(site, monkeypatch, capsys):
    stub = preflight.Check("stub", preflight.HARD, lambda _cfg: "missing")
    monkeypatch.setitem(cli.COMMANDS, "intake", dataclasses.replace(cli.COMMANDS["intake"], checks=(stub,)))
    assert run(site, "intake") == 4
    assert "preflight failed: stub: missing" in capsys.readouterr().err
    text = (config.abs_path(site_cfg(site)["logging"]["dir"]) / "intake.log").read_text(encoding="utf-8")
    assert "stub: missing" in text, "the work must not start after a hard failure"
    assert "run ended" not in text, "the work must not start after a hard failure"


@budget(load="db")
def test_crash_inside_a_part_exits_1_with_1_traceback_in_its_log(site, monkeypatch):
    def unreadable(_ctx):
        raise PermissionError(errno.EACCES, "Permission denied", "downloads")

    adopt(site)
    cfg = site_cfg(site)
    suw = FakeSuwayomi(config.abs_path(cfg["paths"]["downloads"]) / "mangas")
    kav = FakeKavita(
        {cfg["kavita"]["library_id"]: "/kavita"}, {"/kavita": str(config.abs_path(cfg["paths"]["library"]))}
    )
    monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: suw)
    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: kav)
    monkeypatch.setattr(sources, "new_sources", fake_sources)
    monkeypatch.setattr(discovery, "scan", unreadable)
    assert run(site, "intake") == 1, "SPEC 'CLI': an unexpected error exits 1"
    text = (config.abs_path(cfg["logging"]["dir"]) / "intake.log").read_text(encoding="utf-8")
    assert text.count("Traceback") == 1, "logged with its traceback, once"
    assert "PermissionError" in text, "logged with its traceback, once"
    with closing(db.connect(cfg)) as conn:
        result = one(conn, "SELECT value FROM meta WHERE key = 'intake.last_result'")
    assert result == "error"


@budget(load="fs")
def test_unexpected_error_of_a_command_without_a_log_file_exits_1_with_its_traceback(site, capsys, monkeypatch):
    def broken(*_args):
        msg = "an unexpected fault"
        raise RuntimeError(msg)

    monkeypatch.setattr(status, "report", broken)
    assert run(site, "status") == 1
    err = capsys.readouterr().err
    assert "status: failed" in err
    assert "Traceback" in err
    assert "an unexpected fault" in err
    assert log_files(site) == []


@budget(load="pure")
@pytest.mark.parametrize("argv", [["--help"], ["state", "--help"], ["retry", "--help"]])
def test_help_exits_cleanly(argv):
    with pytest.raises(SystemExit) as exit_:
        cli.main(argv)
    assert exit_.value.code == 0


@budget(load="pure")
def test_missing_command_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main([])
    assert exit_.value.code == 2
    assert "COMMAND" in capsys.readouterr().err


@budget(load="pure")
def test_junk_import_is_no_command(capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(["junk", "import", "junk.sqlite3"])
    assert exit_.value.code == 2, "the bulk converter's store was imported once; nothing imports it again"
    assert "invalid choice: 'import'" in capsys.readouterr().err


@budget(load="pure")
def test_metadata_is_no_command(capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(["metadata", "audit"])
    assert exit_.value.code == 2, "the old metadata tool's import and audit commands were removed after cutover"
    assert "invalid choice: 'metadata'" in capsys.readouterr().err


@budget(load="fs")
def test_bad_config_is_a_usage_error(tmp_path, capsys):
    bad = tmp_path / "config.yaml"
    bad.write_text(yaml.safe_dump({**config.only_machine(base_cfg()), "logging": 1}), encoding="utf-8")
    with pytest.raises(SystemExit) as exit_:
        cli.main(["--config", str(bad), "status"])
    assert exit_.value.code == 2
    assert "logging must be a mapping" in capsys.readouterr().err


@budget(load="db", seconds=10)
def test_stored_text_prints_on_a_console_of_another_encoding(tmp_path, monkeypatch):
    """The entry point makes stdout UTF-8: status of a needs_human chapter holding CJK text prints it on cp1252."""
    site = Site(tmp_path, monkeypatch)
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    ((cid,),) = site.rows("SELECT id FROM chapter")
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE chapter SET status = 'needs_human', waiting_on = NULL, wait_data = NULL, last_error = %s"
            " WHERE id = %s",
            ("text '丘': \"丘\"", cid),
        )
    out = io.BytesIO()
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(out, encoding="cp1252"))
    assert cli.main(["--config", str(config_file(tmp_path, site.cfg)), "status"]) == 0
    sys.stdout.flush()
    assert "丘" in out.getvalue().decode("utf-8"), "the reason is printed whole, as UTF-8"


@budget(load="pure")
def test_sigterm_handler_exits_143_and_restores_previous_handler(monkeypatch):
    prior = signal.getsignal(signal.SIGTERM)
    installed: list[object] = []

    def fake_handler(_cfg, _args, _conn):
        installed.append(signal.getsignal(signal.SIGTERM))
        fn = signal.getsignal(signal.SIGTERM)
        assert callable(fn)
        fn(signal.SIGTERM, None)

    monkeypatch.setitem(
        cli.COMMANDS,
        "state pause",
        dataclasses.replace(cli.COMMANDS["state pause"], handler=fake_handler),
    )
    with pytest.raises(SystemExit) as exit_:
        cli.main(["state", "pause"])
    assert exit_.value.code == 143
    assert installed
    assert installed[0] is not prior
    assert signal.getsignal(signal.SIGTERM) is prior, "previous SIGTERM handler is restored in finally"


@budget(load="db", seconds=5)
def test_state_doctor_reports_drift_ignores_purged_originals_and_skips_unreachable_services(
    tmp_path, monkeypatch, capsys
):
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    lib_root = config.abs_path(cfg["paths"]["library"])
    overrides = config.abs_path(cfg["paths"]["naming_overrides"])
    (overrides / "bad.yaml").write_text("volumes: [not, a, mapping]\n", encoding="utf-8")
    (overrides / "orphan.yaml").write_text("layout: strip\n", encoding="utf-8")
    suw = FakeSuwayomi(config.abs_path(cfg["paths"]["downloads"]) / "mangas")
    kav = FakeKavita({cfg["kavita"]["library_id"]: "/kavita"}, {"/kavita": str(lib_root)})
    monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: suw)
    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: kav)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = 999, rules_key = 'alpha' WHERE id = %s", (sid,))
            conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (777, '1', 'Alpha', %s)",
                (sid,),
            )
            # Missing library file + normally purged old original (not protected)
            conn.execute(
                """INSERT INTO published_file (library_path, series_id, identity, state, origin, original)
                VALUES ('library/Alpha/Ch.1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'pipeline',
                    'retention/Src/Alpha/old.cbz')""",
                (sid,),
            )
            # Present library file + missing protected rebuild original
            present_file = lib_root / "Alpha" / "Ch.2.cbz"
            present_file.parent.mkdir(parents=True, exist_ok=True)
            present_file.write_bytes(b"ok")
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin, original)
                VALUES ('library/Alpha/Ch.2.cbz', %s, '["",null,null,2,""]', 'confirmed', 'pipeline',
                    'retention/Src/Alpha/needed.cbz') RETURNING id""",
                (sid,),
            )[0]
        cid = add_chapter(conn, sid, "c2", "discover", number=2)
        with db.transaction(conn):
            conn.execute(
                "UPDATE chapter SET published_file_id = %s, download_path = 'staging/adopted/2/Ch.2.cbz' WHERE id = %s",
                (fid, cid),
            )
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 1
    out = capsys.readouterr().out
    assert "library/Alpha/Ch.1.cbz" in out
    assert "retention/Src/Alpha/old.cbz" not in out, "normally purged originals are ignored"
    assert "retention/Src/Alpha/needed.cbz" in out, "missing protected retention paths are reported"
    assert "bad.yaml" in out
    assert "orphan.yaml" in out
    assert "dead suwayomi_manga 777 " in out
    assert "missing Kavita series 999 " in out

    # Unreachable services print warning and skip cleanly (still exits 1 only for local problems)
    def down(*_args, **_kwargs):
        msg = "suwayomi"
        raise Unreachable(msg)

    monkeypatch.setattr(suw, "library_manga", down)
    monkeypatch.setattr(kav, "series_in_library", down)
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 1
    out2 = capsys.readouterr().out
    assert "warning: suwayomi unreachable" in out2
    assert "warning: kavita unreachable" in out2
    assert "dead suwayomi_manga" not in out2, "an unreachable Suwayomi skips the link check"
    assert "missing Kavita series" not in out2, "an unreachable Kavita skips the series check"


@budget(load="db", seconds=5)
def test_state_doctor_exits_0_when_clean_and_4_when_no_database(tmp_path, monkeypatch, capsys):
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    suw = FakeSuwayomi(config.abs_path(cfg["paths"]["downloads"]) / "mangas")
    non_lib = suw.add_manga("Alpha", suw.add_source("Src"), in_library=False)
    kav = FakeKavita(
        {cfg["kavita"]["library_id"]: "/kavita"}, {"/kavita": str(config.abs_path(cfg["paths"]["library"]))}
    )
    monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: suw)
    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: kav)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, '1', 'Alpha', %s)",
                (non_lib, sid),
            )
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 0
    assert "doctor: ok" in capsys.readouterr().out
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    unbuilt: config.Config = {
        **cfg,
        "database": {**cfg["database"], "name": pg.current().database(empty_dir, built=False)},
    }
    assert cli.main(["--config", str(config_file(empty_dir, unbuilt)), "state", "doctor"]) == 4


@budget(load="db", seconds=5)
def test_state_doctor_reports_an_unmappable_path_and_a_dropped_share_as_problems(tmp_path, monkeypatch, capsys):
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            for n, path in enumerate(("nowhere/Alpha/Ch.1.cbz", "library/Alpha/Ch.2.cbz"), start=1):
                conn.execute(
                    """INSERT INTO published_file (series_id, library_path, identity, origin, state)
                    VALUES (%s, %s, %s, 'pipeline', 'confirmed')""",
                    (sid, path, f'["",null,null,{n},""]'),
                )
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 1
    out = capsys.readouterr().out
    assert "problem: unmappable library file (published_file 1): nowhere/Alpha/Ch.1.cbz" in out, (
        "a path under no share root is a problem line, and the check goes on"
    )
    assert "problem: missing library file (published_file 2): library/Alpha/Ch.2.cbz" in out

    real_exists = errors.exists

    def dropped(path):
        if str(path).endswith(".cbz"):
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_exists(path)

    monkeypatch.setattr(errors, "exists", dropped)
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 1
    out = capsys.readouterr().out
    assert "problem: share unreachable: " in out, "a dropped share is a problem line, not a traceback"


@budget(load="db", seconds=5)
def test_state_doctor_checks_only_in_scope_series_files(tmp_path, monkeypatch, capsys):
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    library_id = cfg["kavita"]["library_id"]
    with closing(db.connect(cfg)) as conn:
        inside = add_series(conn, "Alpha", origin="kavita", kavita_library_id=library_id)
        other_library = add_series(conn, "Beta", origin="kavita", kavita_library_id=library_id + 1)
        new = add_series(conn, "Gamma")
        with db.transaction(conn):
            for sid, name in ((inside, "Alpha"), (other_library, "Beta"), (new, "Gamma")):
                conn.execute(
                    """INSERT INTO published_file (series_id, library_path, identity, origin, state)
                    VALUES (%s, %s, '["",null,null,1,""]', 'pipeline', 'confirmed')""",
                    (sid, f"library/{name}/Ch.1.cbz"),
                )
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 1
    out = capsys.readouterr().out
    assert "library/Alpha/Ch.1.cbz" in out, "a missing file of a series in the library is a problem"
    assert "library/Gamma/Ch.1.cbz" in out, "a missing file of a series Kavita does not hold yet is a problem"
    assert "library/Beta/Ch.1.cbz" not in out, "a series in another Kavita library is out of scope: not checked"

    present = config.abs_path(cfg["paths"]["library"]) / "Alpha" / "Ch.1.cbz"
    present.parent.mkdir(parents=True, exist_ok=True)
    present.write_bytes(b"ok")
    assert cli.main(["--config", cfg_path, "--set", 'series.only=["Alpha"]', "state", "doctor"]) == 0, (
        "a series series.only leaves out is out of scope: its missing file is no problem"
    )
    assert "doctor: ok" in capsys.readouterr().out


@budget(load="db", seconds=3)
def test_sigterm_during_run_part_skips_finally_db_writes(tmp_path):
    cfg: config.Config = {
        **base_cfg(),
        "database": {**base_cfg()["database"], "name": pg.current().database(tmp_path, built=True)},
    }
    with closing(db.connect(cfg)) as conn:
        ctx = workflow.context(cfg, conn, "intake")

        def die(_ctx):
            raise SystemExit(143)

        with pytest.raises(SystemExit) as exit_:
            workflow.run_part(ctx, die)
        assert exit_.value.code == 143
        assert conn.execute("SELECT value FROM meta WHERE key = 'intake.last_end'").fetchone() is None, (
            "SIGTERM skips finally DB writes so connection closes immediately"
        )


@budget(load="db", seconds=5)
@pytest.mark.skipif(os.name != "nt", reason="Windows: checking such a path there raises instead of answering")
def test_state_doctor_warns_and_skips_windows_unusable_paths(tmp_path, monkeypatch, capsys):
    """On Windows, state doctor warns on and skips workflow.unusable_here library and protected retention paths."""
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    lib_root = config.abs_path(cfg["paths"]["library"])
    suw = FakeSuwayomi(config.abs_path(cfg["paths"]["downloads"]) / "mangas")
    kav = FakeKavita({cfg["kavita"]["library_id"]: "/kavita"}, {"/kavita": str(lib_root)})
    monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: suw)
    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: kav)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES ('library/C: The Money/c1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'pipeline')""",
                (sid,),
            )
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin, original)
                VALUES ('library/Re:Zero/c1.cbz', %s, '["",null,null,2,""]', 'confirmed', 'pipeline',
                    'retention/library-files/C: The Money/c1.cbz') RETURNING id""",
                (sid,),
            )[0]
        cid = add_chapter(conn, sid, "c2", "discover", number=2)
        with db.transaction(conn):
            conn.execute(
                "UPDATE chapter SET published_file_id = %s, download_path = 'staging/adopted/2/c1.cbz' WHERE id = %s",
                (fid, cid),
            )
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert (
        f"warning: skipped Windows-unusable library path (published_file {fid - 1}): library/C: The Money/c1.cbz"
        in lines
    )
    assert f"warning: skipped Windows-unusable library path (published_file {fid}): library/Re:Zero/c1.cbz" in lines
    assert (
        "warning: skipped Windows-unusable protected retention path: retention/library-files/C: The Money/c1.cbz"
        in lines
    )
    assert "doctor: ok" in lines


@budget(load="db", seconds=5)
@pytest.mark.skipif(os.name == "nt", reason="POSIX accepts colons in filenames")
def test_state_doctor_checks_colon_paths_on_posix(tmp_path, monkeypatch, capsys):
    """On POSIX, state doctor checks colon paths instead of skipping them (exit 1 missing, exit 0 present)."""
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    lib_root = config.abs_path(cfg["paths"]["library"])
    suw = FakeSuwayomi(config.abs_path(cfg["paths"]["downloads"]) / "mangas")
    kav = FakeKavita({cfg["kavita"]["library_id"]: "/kavita"}, {"/kavita": str(lib_root)})
    monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: suw)
    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: kav)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES ('library/Re:Zero/c1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'pipeline')""",
                (sid,),
            )
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 1
    out_missing = capsys.readouterr().out
    assert "missing library file" in out_missing
    assert "library/Re:Zero/c1.cbz" in out_missing
    assert "warning:" not in out_missing

    target = lib_root / "Re:Zero" / "c1.cbz"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"ok")
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 0
    out_present = capsys.readouterr().out
    assert "warning:" not in out_present
    assert "doctor: ok" in out_present


@budget(load="db", seconds=5)
@pytest.mark.parametrize(
    "argv",
    [
        ["series", "names"],
        ["series", "diff"],
        ["source", "survey"],
        ["source", "measure", "1"],
        ["source", "candidates", "1"],
    ],
)
def test_unlocked_read_only_commands_exit_4_without_database(tmp_path, monkeypatch, capsys, argv):
    """All 5 unlocked read-only commands exit 4 when no database is built."""
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    cfg["database"]["name"] = f"{cfg['database']['name']}_missing"
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, *argv]) == 4
    assert "no database" in capsys.readouterr().err


@budget(load="db", seconds=5)
def test_state_doctor_exits_1_on_kavita_refused_key_and_preserves_suwayomi_problems_on_timeout(
    tmp_path, monkeypatch, capsys
):
    """`state doctor` exits 1 on Kavita 401 refused key and preserves Suwayomi problems found before timeout."""
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    lib_root = config.abs_path(cfg["paths"]["library"])
    suw = FakeSuwayomi(config.abs_path(cfg["paths"]["downloads"]) / "mangas")
    kav = FakeKavita({cfg["kavita"]["library_id"]: "/kavita"}, {"/kavita": str(lib_root)})
    monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: suw)
    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: kav)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = 77 WHERE id = %s", (sid,))
            conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) "
                "VALUES (101, '1', 'Alpha', %s), (102, '1', 'Alpha', %s)",
                (sid, sid),
            )

    # Kavita refuses API key (401 sets client.refused and raises Unreachable).
    def refuse_series(_lib_id):
        svc, why = "kavita", "HTTP 401 Unauthorized"
        kav.refused = why
        raise workflow.Unreachable(svc, why)

    monkeypatch.setattr(kav, "series_in_library", refuse_series)

    # Suwayomi: manga 101 is dead (None -> problem), manga 102 times out mid-loop.
    def flaky_manga(mid):
        if mid == 101:
            return
        msg = "timed out"
        raise http.HttpTimeoutError(msg)

    monkeypatch.setattr(suw, "manga", flaky_manga)
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 1
    out = capsys.readouterr().out
    assert "kavita refused API key: HTTP 401 Unauthorized" in out
    assert "dead suwayomi_manga 101 on series" in out
    assert "warning: suwayomi unreachable, skipped link check" in out


@budget(load="pure")
@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (["series", "set-id", "1", "anilist"], "is required"),
        (["series", "set-id", "1", "anilist", "2", "--none"], "not allowed"),
    ],
    ids=["neither", "both"],
)
def test_set_id_takes_exactly_one_of_an_id_and_none(argv, error, capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(argv)
    assert exit_.value.code == 2, "a usage error"
    assert error in capsys.readouterr().err, "argparse names the conflict"


@budget(load="db", seconds=5)
def test_state_doctor_rereads_reported_ids_in_fresh_snapshot_and_drops_deleted_rows(tmp_path, monkeypatch, capsys):
    """A library row and file deleted between the initial snapshot and print are dropped on re-read."""
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    lib_root = config.abs_path(cfg["paths"]["library"])
    cbz = lib_root / "Alpha" / "Ch.1.cbz"
    cbz.parent.mkdir(parents=True, exist_ok=True)
    cbz.write_bytes(b"ok")
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, origin, state)
                VALUES (%s, 'library/Alpha/Ch.1.cbz', '["",null,null,1,""]', 'pipeline', 'confirmed')
                RETURNING id""",
                (sid,),
            )[0]

    real_exists = errors.exists

    def delete_concurrently(path):
        if path == cbz and cbz.exists():
            cbz.unlink()
            with closing(db.connect(cfg)) as conn, db.transaction(conn):
                conn.execute("DELETE FROM published_file WHERE id = %s", (fid,))
        return real_exists(path)

    monkeypatch.setattr(errors, "exists", delete_concurrently)
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 0, (
        "a row deleted after the initial snapshot is dropped on re-read"
    )
    out = capsys.readouterr().out
    assert "doctor: ok" in out
    assert "Ch.1.cbz" not in out


@budget(load="db", seconds=5)
def test_state_doctor_reports_missing_staged_files_for_open_comicinfo_and_publish_chapters(
    tmp_path, monkeypatch, capsys
):
    """Open chapters at comicinfo or publish with missing staged files are reported; others are ignored."""
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    staging = config.abs_path(cfg["paths"]["staging"])
    (staging / "present.cbz").write_bytes(b"ok")
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        c_ci = add_chapter(conn, sid, "c1", "comicinfo", number=1, staged_path="staging/missing-ci.cbz")
        c_pub = add_chapter(conn, sid, "c2", "publish", number=2, staged_path="staging/missing-pub.cbz")
        add_chapter(conn, sid, "c3", "comicinfo", number=3, staged_path="staging/present.cbz")
        add_chapter(conn, sid, "c4", "comicinfo", number=4, kind="rewrite", staged_path=None)
        c_done = add_chapter(conn, sid, "c5", "publish", number=5, staged_path="staging/done-pub.cbz")
        add_chapter(conn, sid, "c6", "convert", number=6, staged_path="staging/at-conv.cbz")
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'done' WHERE id = %s", (c_done,))
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "state", "doctor"]) == 1
    out = capsys.readouterr().out
    assert f"missing staged file (chapter {c_ci}, at comicinfo): staging/missing-ci.cbz" in out
    assert f"missing staged file (chapter {c_pub}, at publish): staging/missing-pub.cbz" in out
    assert "present.cbz" not in out
    assert "done-pub.cbz" not in out
    assert "at-conv.cbz" not in out


@budget(load="db", seconds=5)
def test_junk_cut_with_stale_fleet_digest_exits_4(tmp_path, monkeypatch, capsys):
    """Junk cut requires FLEET_VERSION: a stale fleet digest stops at preflight with exit 4."""
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        fleet.store(conn, cfg, built={"program": "stale"})
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "junk", "cut", "1:0", "0:10"]) == 4, (
        "junk cut must stop with exit 4 when the fleet digest is stale"
    )
    assert "fleet version" in capsys.readouterr().err


@budget(load="db", seconds=5)
def test_junk_resolve_retry_holds_only_junk_resolve_lock_and_runs_no_preflight(tmp_path, monkeypatch, capsys):
    """`junk resolve-retry` clears attempts with no Claude/OCR/inpaint preflight, exits 3 on junk-resolve lock."""
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    cfg["junk"]["claude_path"] = "no-such-claude-bin"
    cfg["junk"]["claude_token"] = None
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = 'Alpha' WHERE id = %s", (sid,))
            conn.execute(
                "INSERT INTO resolver_attempt (series_key, key_kind, key_value, method_version, result, tried_at) "
                "VALUES ('Alpha', 'signature', 'k1', 1, 'failed', '2026-01-01T00:00:00+00:00')"
            )
    cfg_path = str(config_file(tmp_path, cfg))
    with running(cfg, "junk-resolve"):
        assert cli.main(["--config", cfg_path, "junk", "resolve-retry", str(sid)]) == 3
    with running(cfg, "process"):
        assert cli.main(["--config", cfg_path, "junk", "resolve-retry", str(sid)]) == 0
    assert "cleared 1 resolver attempt(s)" in capsys.readouterr().out


@budget(load="fs")
def test_ocr_device_skipped_only_when_both_resolver_env_vars_set(site, monkeypatch, capsys):
    """`junk cut` and `junk seams` skip OCR_DEVICE inside an active resolve; half-set env does not crash --set."""
    seen: list[list[str]] = []
    monkeypatch.setattr(preflight, "run", lambda _cfg, checks: seen.append([c.name for c in checks]))
    for name in ("junk cut", "junk seams"):
        monkeypatch.setitem(cli.COMMANDS, name, dataclasses.replace(cli.COMMANDS[name], handler=lambda *_a: None))
    prefix = [a for item in site for a in ("--set", item)]

    monkeypatch.delenv("MANGA_JUNK_RESOLVE_ID", raising=False)
    monkeypatch.delenv("MANGA_JUNK_RESOLVE_DIR", raising=False)
    assert cli.main([*prefix, "junk", "seams", "1"]) == 0
    assert "OCR device" in seen[-1]

    monkeypatch.setenv("MANGA_JUNK_RESOLVE_ID", "rid")
    monkeypatch.setenv("MANGA_JUNK_CHILD_CONFIG", str(TEST_CONFIG))
    monkeypatch.delenv("MANGA_JUNK_RESOLVE_DIR", raising=False)
    with pytest.raises(SystemExit) as exc:
        cli.main([*prefix, "--set", "export.rewrites_open=1", "junk", "cut", "1:0", "0:10"])
    assert exc.value.code == 2
    assert "MANGA_JUNK_CHILD_CONFIG" not in capsys.readouterr().err
    assert cli.main([*prefix, "junk", "seams", "1"]) == 0
    assert "OCR device" in seen[-1], "half-set resolver env keeps OCR device check and does not crash"

    monkeypatch.setenv("MANGA_JUNK_RESOLVE_DIR", "rdir")
    assert cli.main([*prefix, "junk", "seams", "1"]) == 0
    assert "OCR device" not in seen[-1]
    cut_args = cli.parser().parse_args(["junk", "cut", "1:0", "0:10"])
    assert "OCR device" not in [c.name for c in cli.COMMANDS["junk cut"].all_checks(cut_args)]


@budget(load="pure")
def test_junk_resolve_record_is_hidden_from_help_but_parseable(capsys):
    """`junk resolve-record` is omitted from `junk --help` while remaining parseable for `junk resolve`."""
    with pytest.raises(SystemExit) as exc:
        cli.parser().parse_args(["junk", "--help"])
    assert exc.value.code == 0
    assert "resolve-record" not in capsys.readouterr().out
    parsed = cli.parser().parse_args(["junk", "resolve-record", "1", "resolved"])
    assert (parsed.command, parsed.item, parsed.result) == ("junk resolve-record", 1, "resolved")


@budget(load="fs")
def test_junk_offer_adds_share_folders_check_only_with_file(site, monkeypatch):
    """`junk offer` adds `share folders` preflight check only when `--file` is passed."""
    seen: list[list[str]] = []
    monkeypatch.setattr(preflight, "run", lambda _cfg, checks: seen.append([c.name for c in checks]))
    monkeypatch.setitem(
        cli.COMMANDS,
        "junk offer",
        dataclasses.replace(cli.COMMANDS["junk offer"], handler=lambda *_a: None),
    )
    prefix = [a for item in site for a in ("--set", item)]
    assert cli.main([*prefix, "junk", "offer", "1", "3"]) == 0
    assert cli.main([*prefix, "junk", "offer", "--file", "1", "3"]) == 0
    assert seen == [[], ["share folders"]]


@budget(load="db", seconds=5)
def test_series_diff_without_naming_overrides_exits_4(tmp_path, monkeypatch, capsys):
    """`series diff` runs EDIT_CHECKS and exits 4 when paths.naming_overrides is missing."""
    site = Site(tmp_path, monkeypatch)
    cfg = site.cfg
    cfg["paths"]["naming_overrides"] = str(tmp_path / "missing-overrides")
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "series", "diff"]) == 4
    assert "naming overrides" in capsys.readouterr().err


@budget(load="pure")
@pytest.mark.parametrize(
    "argv",
    [
        ["naming", "diff"],
        ["series", "rename", "1"],
        ["series", "rename", "--all"],
        ["junk", "row", "1"],
        ["junk", "blank", "1:0", "0,0,10,10", "--solid"],
        ["source", "search", "1"],
    ],
)
def test_retired_and_yes_gated_phase_4_forms_exit_2(argv):
    with pytest.raises(SystemExit) as exc:
        cli.parser().parse_args(argv)
    assert exc.value.code == 2


@budget(load="pure")
def test_process_cli_repeated_target_flags_extend_list():
    parsed_s = cli.parser().parse_args(["process", "--series", "6", "--series", "8", "9"])
    assert (parsed_s.command, parsed_s.series, parsed_s.chapter) == ("process", [6, 8, 9], None)
    parsed_c = cli.parser().parse_args(["process", "--chapter", "10", "--chapter", "11"])
    assert (parsed_c.command, parsed_c.series, parsed_c.chapter) == ("process", None, [10, 11])


@budget(load="pure")
@pytest.mark.parametrize(
    "argv",
    [
        ["--scheduled", "process", "--series", "1"],
        ["--scheduled", "process", "--chapter", "1"],
        ["--scheduled", "junk", "resolve", "--series", "1"],
        ["process", "--series", "1", "--chapter", "2"],
    ],
)
def test_process_cli_rejects_scheduled_with_target_and_both_series_and_chapter(argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2


@budget(load="db")
@pytest.mark.parametrize("flag", ["--series", "--chapter"])
def test_process_cli_refuses_missing_target_exit_2(site, flag, capsys):
    adopt(site)
    assert cli.main([*(a for item in site for a in ("--set", item)), "process", flag, "99999"]) == 2
    assert "99999" in capsys.readouterr().err
