"""The shared settings (SPEC "Config"): the setting table, `settings list` and `settings set`, and who reads them."""

from contextlib import closing

import pytest
import yaml

from manga_pipeline import cli, config, db, fleet, pause, settings, state
from manga_pipeline.junk import backup

from tests import base_cfg, pg
from tests.builders import adopted, config_file, one, shared_values, site_cfg
from tests.timing import budget

SHIPPED = config.shared_schema()
# The commands that read no shared setting, with arguments a new database takes.
MACHINE_COMMANDS = {
    "state version": ["state", "version", "--yes"],
    "state adopt": ["state", "adopt", "--yes"],
    "junk restore": ["junk", "restore", "$BACKUP"],
    "state pause": ["state", "pause"],
    "state resume": ["state", "resume"],
    "settings list": ["settings", "list"],
    "settings set": ["settings", "set", "export.rewrites_open=3"],
}


@pytest.fixture
def cfg(tmp_path) -> config.Config:
    return site_cfg(tmp_path)


def main(tmp_path, cfg, *argv):
    """Run a command with cfg's own settings; the database keeps the shared ones it holds."""
    path = tmp_path / "machine.yaml"
    path.write_text(yaml.safe_dump(config.only_machine(cfg)), encoding="utf-8")
    return cli.main(["--config", str(path), *argv])


def stored(cfg):
    with closing(db.connect(cfg)) as conn:
        return settings.read(conn)


def rows(cfg, values):
    pg.store_settings(cfg["database"]["name"], values)


@budget(load="pure")
def test_the_commands_that_read_no_shared_setting():
    machine = {name for name, command in cli.COMMANDS.items() if isinstance(command, cli.MachineCommand)}
    assert machine == set(MACHINE_COMMANDS)


# ---------------------------------------------------------------- a run reads them


@budget(load="db")
def test_a_command_gets_the_stored_value(tmp_path, cfg):
    rows(cfg, {**shared_values(cfg), "export.rewrites_open": 7})
    assert settings.load(config.load_machine(config_file(tmp_path, cfg)))["export"]["rewrites_open"] == 50
    rows(cfg, {**shared_values(cfg), "export.rewrites_open": 7})
    assert settings.load(config.only_machine(cfg))["export"]["rewrites_open"] == 7


@budget(load="db")
@pytest.mark.parametrize(
    "argv", [["process"], ["status"], ["--set", "junk.review_limit=5", "status"]], ids=["locks", "none", "set"]
)
def test_a_setting_the_database_lacks_stops_the_command(tmp_path, cfg, capsys, argv):
    rows(cfg, {k: v for k, v in shared_values(cfg).items() if k != "junk.review_limit"})
    path = tmp_path / "machine.yaml"
    path.write_text(yaml.safe_dump(config.only_machine(cfg)), encoding="utf-8")
    assert cli.main(["--config", str(path), *argv]) == 4
    assert "junk.review_limit is not stored" in capsys.readouterr().err


@budget(load="db")
def test_a_missing_setting_stops_a_part_before_it_applies_a_step(tmp_path, cfg, monkeypatch):
    rows(cfg, {})
    monkeypatch.setattr(db, "apply_steps", lambda _conn: pytest.fail("no step is applied"))
    assert main(tmp_path, cfg, "export") == 4


@budget(load="db")
def test_a_stored_value_of_another_type_stops_the_command(tmp_path, cfg, capsys):
    rows(cfg, {**shared_values(cfg), "junk.ml_auto_junk": "yes"})
    assert main(tmp_path, cfg, "status") == 4
    assert "junk.ml_auto_junk must be bool, got str" in capsys.readouterr().err


@budget(load="db")
def test_a_stored_key_the_program_does_not_know_is_ignored(tmp_path, cfg):
    rows(cfg, {**shared_values(cfg), "old.key": 1})
    assert main(tmp_path, cfg, "status") == 0


@budget(load="db")
def test_set_overrides_both_kinds_for_1_run(tmp_path, cfg):
    path = config_file(tmp_path, cfg)
    sets = ["convert.workers=3", "export.rewrites_open=9"]
    got = settings.load(config.load_machine(path, env={}, sets=sets), sets)
    assert (got["convert"]["workers"], got["export"]["rewrites_open"]) == (3, 9)
    assert stored(cfg)["export.rewrites_open"] == base_cfg()["export"]["rewrites_open"], "nothing is stored"


@budget(load="db")
@pytest.mark.parametrize("argv", [["process"], ["settings", "list"]], ids=["fleet-version", "reads-none"])
def test_set_of_a_shared_setting_is_refused(tmp_path, cfg, capsys, argv):
    with pytest.raises(SystemExit) as exit_:
        main(tmp_path, cfg, "--set", "junk.review_limit=5", *argv)
    assert exit_.value.code == 2
    assert "junk.review_limit" in capsys.readouterr().err


@budget(load="fs")
@pytest.mark.parametrize(
    ("section", "values", "named"),
    [("junk", {"weak": []}, "junk.weak"), ("export", {"rewrites_open": 1}, "export")],
    ids=["key", "whole-section"],
)
def test_a_shared_setting_in_the_file_is_refused_by_name(tmp_path, section, values, named):
    machine = {**config.only_machine(base_cfg())}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({**machine, section: {**machine.get(section, {}), **values}}), encoding="utf-8")
    with pytest.raises(config.ConfigError, match=rf"{named}: shared settings are kept in the database"):
        config.load_machine(path, env={})


@budget(load="fs")
def test_a_shared_setting_in_a_variable_is_refused_by_name():
    with pytest.raises(config.ConfigError, match=r"export\.rewrites_open is a shared setting"):
        config.load_machine(env={f"{config.ENV_PREFIX}_EXPORT_REWRITES_OPEN": "1"})


@budget(load="db")
def test_a_paused_scheduled_run_needs_no_settings(tmp_path, cfg):
    rows(cfg, {})
    with closing(db.connect(cfg)) as conn:
        pause.set_pause(conn)
    assert main(tmp_path, cfg, "--scheduled", "process") == 0


# ---------------------------------------------------------------- the commands that need none


@pytest.fixture
def emptied(tmp_path, cfg):
    """Return the config of an adopted database that stores no setting, and each command's arguments."""
    folder = backup.backup(cfg, tmp_path / "backups")
    adopted_cfg = adopted(tmp_path)
    rows(adopted_cfg, {})
    return adopted_cfg, {
        name: [str(folder) if a == "$BACKUP" else a for a in argv] for name, argv in MACHINE_COMMANDS.items()
    }


@budget(load="db", seconds=8)
def test_the_commands_that_need_no_shared_setting_run_without_one(tmp_path, emptied):
    cfg, argv = emptied
    for name in MACHINE_COMMANDS:
        if name != "settings set":
            assert main(tmp_path, cfg, *argv[name]) == 0, name


@budget(load="db", seconds=8)
def test_the_commands_older_than_the_table_run_without_it(tmp_path, emptied):
    cfg, argv = emptied
    drop_table(cfg)
    for name in ("state pause", "state resume"):
        assert main(tmp_path, cfg, *argv[name]) == 0, name
    assert not has_table(cfg), "neither applies a step"
    for name in ("state version", "state adopt", "junk restore"):
        assert main(tmp_path, cfg, *argv[name]) == 0, name
        assert stored(cfg) == {}, f"{name} makes the table and stores no setting"
        drop_table(cfg)


def drop_table(cfg):
    with closing(db.open_connection(cfg)) as conn, db.transaction(conn):
        conn.execute("DROP TABLE setting")
        conn.execute("DELETE FROM schema_step WHERE name = '0115_setting'")


def has_table(cfg):
    with closing(db.open_connection(cfg)) as conn:
        return one(conn, "SELECT to_regclass('setting') IS NOT NULL")


@budget(load="db")
@pytest.mark.parametrize("argv", [["settings", "list"], ["settings", "set", "export.rewrites_open=1"], ["status"]])
def test_a_database_without_the_table_exits_4_naming_the_command_that_makes_it(tmp_path, cfg, capsys, argv):
    drop_table(cfg)
    assert main(tmp_path, cfg, *argv) == 4
    assert "state version --yes" in capsys.readouterr().err


@budget(load="db")
@pytest.mark.parametrize("name", ["state pause", "state resume", "settings list", "settings set"])
def test_a_missing_database_exits_4_and_is_not_created(tmp_path, capsys, name):
    cfg = site_cfg(tmp_path, database={**base_cfg()["database"], "name": f"{pg.PREFIX}never_built"})
    assert main(tmp_path, cfg, *MACHINE_COMMANDS[name]) == 4
    assert "no database" in capsys.readouterr().err
    assert not pg.built(cfg)


@budget(load="db")
def test_state_version_applies_no_step_when_a_check_fails(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(db, "apply_steps", lambda _conn: pytest.fail("no step is applied"))
    monkeypatch.setattr(cli.preflight, "run", refuse)
    assert main(tmp_path, cfg, "state", "version", "--yes") == 4


def refuse(_cfg, _checks):
    msg = "refused"
    raise cli.preflight.PreflightError(msg)


# ---------------------------------------------------------------- settings set, settings list


@budget(load="db", seconds=5)  # a build from no schema
def test_a_new_database_stores_no_setting_and_the_shipped_file_completes_it(tmp_path):
    cfg = site_cfg(tmp_path, built=False)
    assert main(tmp_path, cfg, "state", "adopt", "--yes") == 0
    assert stored(cfg) == {}
    assert main(tmp_path, cfg, "settings", "set", "--file", str(config.SHARED)) == 0
    assert stored(cfg) == SHIPPED
    assert main(tmp_path, cfg, "status") == 0


@budget(load="db")
def test_set_prints_the_old_and_new_value(tmp_path, cfg, capsys):
    rows(cfg, {k: v for k, v in shared_values(cfg).items() if k != "junk.ml_model"})
    assert main(tmp_path, cfg, "settings", "set", "export.rewrites_open=9", "junk.ml_model=clip") == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["export.rewrites_open: 50 -> 9", 'junk.ml_model: not set -> "clip"']
    assert (stored(cfg)["export.rewrites_open"], stored(cfg)["junk.ml_model"]) == (9, "clip")


@budget(load="db")
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"], ids=["utf-8", "windows-powershell"])
def test_the_list_is_ascii_and_reads_back_unchanged(tmp_path, cfg, capsys, encoding):
    before = {**shared_values(cfg), "junk.keywords": ["번역", "discord"], "junk.weak": [], "junk.paired": []}
    rows(cfg, before)
    assert main(tmp_path, cfg, "settings", "list") == 0
    out = capsys.readouterr().out
    assert out.isascii(), "any shell's redirect keeps it"
    file = tmp_path / "saved.yaml"
    file.write_text(out, encoding=encoding)
    assert main(tmp_path, cfg, "settings", "set", "--file", str(file)) == 0
    assert stored(cfg) == before


@budget(load="db")
def test_an_unknown_stored_key_is_neither_printed_nor_touched(tmp_path, cfg, capsys):
    rows(cfg, {**shared_values(cfg), "old.key": 1})
    assert main(tmp_path, cfg, "settings", "list") == 0
    assert "old" not in yaml.safe_load(capsys.readouterr().out)
    assert main(tmp_path, cfg, "settings", "set", "export.rewrites_open=1") == 0
    assert stored(cfg)["old.key"] == 1


@budget(load="db")
@pytest.mark.parametrize(
    ("items", "message"),
    [
        (["export.rewrites_open=x"], "must be int"),
        (["workflow.attempt_limit=0"], "workflow.attempt_limit must be at least 1"),
        (["preflight.min_share_free_mb=-1"], "preflight.min_share_free_mb must be at least 0"),
        (["series.only=[1]"], "series.only"),
        (["junk.weak=[stray]"], "stray"),
        (["convert.workers=2"], "no shared setting: convert.workers"),
        (["kavita.api_key=zq-secret"], "no shared setting: kavita.api_key"),
        (["export.rewrites_open"], "must be KEY=VALUE"),
        ([], "required"),
    ],
)
def test_a_refused_change_stores_nothing(tmp_path, cfg, capsys, items, message):
    before = stored(cfg)
    with pytest.raises(SystemExit) as exit_:
        main(tmp_path, cfg, "settings", "set", "export.retention_days=30", *items) if items else main(
            tmp_path, cfg, "settings", "set"
        )
    assert exit_.value.code == 2
    err = capsys.readouterr().err
    assert message in err
    assert "zq-secret" not in err
    assert stored(cfg) == before, "all or none"


@budget(load="db")
@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "not found"),
        ("export: 3", "export must be a section"),
        ("convert: {workers: 2}", "no shared setting: convert.workers"),
        ("export: {rewrites_open: x}", "must be int"),
    ],
    ids=["missing", "section", "stray", "type"],
)
def test_a_bad_file_is_refused(tmp_path, cfg, capsys, text, message):
    before = stored(cfg)
    file = tmp_path / "changes.yaml"
    if text is not None:
        file.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit) as exit_:
        main(tmp_path, cfg, "settings", "set", "--file", str(file))
    assert exit_.value.code == 2
    assert message in capsys.readouterr().err
    assert stored(cfg) == before


@budget(load="db")
def test_a_change_that_leaves_a_setting_unset_is_refused(tmp_path, cfg, capsys):
    rows(cfg, {})
    with pytest.raises(SystemExit) as exit_:
        main(tmp_path, cfg, "settings", "set", "export.rewrites_open=1")
    assert exit_.value.code == 2
    assert "workflow.attempt_limit" in capsys.readouterr().err
    assert stored(cfg) == {}


@budget(load="db")
def test_a_bad_setting_of_this_machine_refuses_no_change(tmp_path, cfg):
    cfg["convert"]["workers"] = 0
    assert main(tmp_path, cfg, "settings", "set", "export.rewrites_open=1") == 0


@budget(load="db")
def test_2_changes_that_clash_cannot_both_be_stored(cfg):
    months = {"metadata.recent_months": 6, "metadata.complete_months": 12}
    rows(cfg, {**shared_values(cfg), **months})
    with closing(db.connect(cfg)) as conn:
        settings.change(conn, cfg, {"metadata.recent_months": 10})
        with pytest.raises(config.ConfigError, match=r"metadata\.complete_months"):
            settings.change(conn, cfg, {"metadata.complete_months": 8})


@budget(load="db")
def test_a_changed_setting_leaves_the_fleet_version(tmp_path, cfg):
    with closing(db.connect(cfg)) as conn:
        state.version(cfg, conn)
        assert main(tmp_path, cfg, "settings", "set", "junk.ml_model=clip") == 0
        assert fleet.problem(conn, settings.load(config.only_machine(cfg))) is None


@budget(load="db")
def test_state_reset_keeps_the_settings(tmp_path):
    cfg = adopted(tmp_path)
    before = stored(cfg)
    assert main(tmp_path, cfg, "state", "reset", "--yes") == 0
    assert stored(cfg) == before


@budget(load="db")
@pytest.mark.parametrize(
    ("item", "match"),
    [
        ("incidents.stall_hours=0", "incidents.stall_hours"),
        ("notify.digest_over=0", "notify.digest_over"),
        ("notify.digest_over=21", "notify.digest_over"),
        ("junk.resolve_batch=0", "junk.resolve_batch"),
        ("junk.ml_audit_keep_every=-1", "junk.ml_audit_keep_every"),
        ("junk.ml_audit_junk_every=-1", "junk.ml_audit_junk_every"),
    ],
)
def test_settings_set_refuses_invalid_new_operational_keys(tmp_path, cfg, capsys, item, match):
    with pytest.raises(SystemExit) as exit_:
        main(tmp_path, cfg, "settings", "set", item)
    assert exit_.value.code == 2
    assert match in capsys.readouterr().err


@budget(load="db")
def test_settings_set_accepts_zero_ml_audit_rates(tmp_path, cfg):
    assert main(tmp_path, cfg, "settings", "set", "junk.ml_audit_keep_every=0", "junk.ml_audit_junk_every=0") == 0
    data = stored(cfg)
    assert (data["junk.ml_audit_keep_every"], data["junk.ml_audit_junk_every"]) == (0, 0)
