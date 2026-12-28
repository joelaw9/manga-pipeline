"""scripts/split_config.py: a whole config.yaml split into the machine's own file and the stored shared settings."""

import os
from contextlib import closing
from pathlib import Path

import pytest
import yaml

from manga_pipeline import config, db, lock, settings
from scripts import set_config, split_config

from tests import base_cfg, pg
from tests.builders import shared_values, site_cfg
from tests.timing import budget

HIDDEN = "zq-hidden-55120"  # the test Kavita key
MODEL = "zq-model-90417"  # a shared value that differs from the test settings'


@pytest.fixture
def cfg(tmp_path) -> config.Config:
    cfg = site_cfg(tmp_path)
    cfg["kavita"]["api_key"] = HIDDEN
    cfg["junk"]["ml_model"] = MODEL
    pg.store_settings(cfg["database"]["name"], {})
    return cfg


@pytest.fixture
def path(tmp_path, cfg, monkeypatch):
    """Write cfg as 1 whole file with comments and the lock section, as a machine holds before the split."""
    for var in list(os.environ):
        if var.upper().startswith(config.ENV_PREFIX):
            monkeypatch.delenv(var)
    lines = []
    for section, values in {"lock": {"enabled": True}, **cfg}.items():
        lines += ["", f"# about {section}", f"{section}:"]
        for key, value in values.items():
            text = yaml.safe_dump({key: value}, default_flow_style=isinstance(value, list), width=60)
            text = text.strip().removeprefix("{").removesuffix("}") if isinstance(value, list) else text.rstrip()
            lines += [f"  {line}" for line in text.split("\n")]
            if key == "claude_path":
                lines[-1] += "   # where it is"
    path = tmp_path / "machine" / "config.yaml"
    path.parent.mkdir()
    path.write_bytes(("\n".join(lines) + "\n").encode())
    assert yaml.safe_load(path.read_bytes()) == {"lock": {"enabled": True}, **cfg}, "the fixture is the whole config"
    return path


def split(path, *args):
    return split_config.main(["--config", str(path), *args])


def stored(cfg):
    with closing(db.connect(cfg)) as conn:
        return settings.read(conn)


def kept(path) -> Path:
    return path.parent / split_config.BACKUP


@budget(load="db")
def test_store_splits_the_file_and_stores_the_settings(path, cfg, capsys):
    before = path.read_bytes()
    assert split(path, "--store") == 0
    assert config.load_machine(path, env={}) == config.only_machine(cfg), "the machine's own settings, unchanged"
    assert "# where it is" in path.read_text(encoding="utf-8"), "a kept key keeps its comment"
    assert stored(cfg) == shared_values(cfg)
    assert kept(path).read_bytes() == before
    assert [p.name for p in kept(path).parent.iterdir()] == [split_config.BACKUP.name], "no other copy of the secrets"
    if os.name != "nt":
        assert kept(path).stat().st_mode & 0o777 == 0o600, "it holds secrets"
    out = "".join(capsys.readouterr())
    assert "stored junk.ml_model" in out
    assert "removed lock" in out
    assert HIDDEN not in out
    assert MODEL not in out
    refused(path, capsys, "split already", "--store")


@budget(load="db")
def test_store_applies_the_step_that_makes_the_table(path, cfg):
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute("DROP TABLE setting")
        conn.execute("DELETE FROM schema_step WHERE name = '0115_setting'")
    assert split(path, "--store") == 0
    assert stored(cfg) == shared_values(cfg)


@budget(load="db")
def test_another_machine_drops_its_values_and_names_those_that_differ(path, cfg, capsys):
    values = {**shared_values(cfg), "export.rewrites_open": 3}
    pg.store_settings(cfg["database"]["name"], values)
    assert split(path) == 0
    out = capsys.readouterr().out
    assert [line for line in out.splitlines() if "differs" in line] == [
        "differs from the stored value, dropped: export.rewrites_open"
    ]
    assert stored(cfg) == values, "it stores nothing"
    assert config.load_machine(path, env={}) == config.only_machine(cfg)


@budget(load="db")
def test_a_shared_variable_counts_and_is_named_for_deletion(path, cfg, monkeypatch, capsys):
    monkeypatch.setenv(f"{config.ENV_PREFIX}_EXPORT_REWRITES_OPEN", "7")
    monkeypatch.setenv(f"{config.ENV_PREFIX}_LOCK_ENABLED", "true")
    assert split(path, "--store") == 0
    assert stored(cfg)["export.rewrites_open"] == 7, "a variable beats the file"
    out = capsys.readouterr().out
    assert f"delete the variable {config.ENV_PREFIX}_EXPORT_REWRITES_OPEN" in out
    assert f"delete the variable {config.ENV_PREFIX}_LOCK_ENABLED" in out


@budget(load="db")
def test_a_run_after_a_stop_before_the_rewrite_completes(path, cfg, monkeypatch):
    def stop(*_):
        msg = "stopped"
        raise set_config.CheckError(msg)

    before = path.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(set_config, "write", stop)
        assert split(path, "--store") == 1
    assert path.read_bytes() == before
    assert split(path, "--store") == 0
    assert config.load_machine(path, env={}) == config.only_machine(cfg)


@budget(load="db")
def test_a_failed_backup_leaves_no_copy_of_the_secrets(path, monkeypatch, capsys):
    def fail(*_):
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(Path, "replace", fail)
    refused(path, capsys, "disk full", "--store")
    assert list(kept(path).parent.iterdir()) == []


def refused(path, capsys, message, *args):
    """Check that the run is refused with the message, no value shown and the file untouched."""
    before = path.read_bytes()
    assert split(path, *args) == 1
    err = "".join(capsys.readouterr())
    assert message in err
    assert HIDDEN not in err
    assert MODEL not in err
    assert path.read_bytes() == before
    assert not path.with_name("config.yaml.part").exists()


@budget(load="db")
def test_without_store_every_setting_must_be_stored(path, capsys):
    refused(path, capsys, "the database lacks preflight.min_share_free_mb")


@budget(load="db")
def test_store_refuses_a_database_holding_another_value(path, cfg, capsys):
    pg.store_settings(cfg["database"]["name"], {"junk.ml_model": "another"})
    refused(path, capsys, "another value of junk.ml_model", "--store")
    assert stored(cfg) == {"junk.ml_model": "another"}


@budget(load="db")
def test_store_refuses_while_a_command_runs(path, cfg, capsys):
    with closing(db.connect(cfg)) as conn, lock.held(conn, ["intake"], idle=lock.SHARED):
        refused(path, capsys, lock.IDLE, "--store")
    assert stored(cfg) == {}


@budget(load="db")
def test_a_missing_database_is_refused_and_not_created(path, cfg, monkeypatch, capsys):
    monkeypatch.setenv(f"{config.ENV_PREFIX}_DATABASE_NAME", f"{cfg['database']['name']}_never")
    refused(path, capsys, "no database", "--store")
    cfg["database"]["name"] += "_never"
    assert not pg.built(cfg)


@budget(load="db")
@pytest.mark.parametrize(
    ("export", "message"),
    [
        ({"retention_days": 7}, "lack export.rewrites_open"),
        ({"retention_days": 7, "rewrites_open": MODEL}, "export.rewrites_open must be int, got str"),
        ({"retention_days": 7, "rewrites_open": -1}, "export.rewrites_open must be"),
    ],
    ids=["missing", "type", "range"],
)
def test_a_bad_shared_setting_is_refused_by_name(path, cfg, capsys, export, message):
    whole = yaml.safe_load(path.read_bytes())
    whole["export"] = export
    path.write_text(yaml.safe_dump(whole), encoding="utf-8")
    refused(path, capsys, message, "--store")
    assert stored(cfg) == {}


@budget(load="db")
def test_a_variable_of_another_type_is_refused_by_name(path, monkeypatch, capsys):
    monkeypatch.setenv(f"{config.ENV_PREFIX}_EXPORT_REWRITES_OPEN", MODEL)
    refused(path, capsys, f"{config.ENV_PREFIX}_EXPORT_REWRITES_OPEN", "--store")


@budget(load="db")
def test_a_backup_of_another_file_is_never_overwritten(path, cfg, capsys):
    kept(path).parent.mkdir()
    kept(path).write_bytes(b"another")
    refused(path, capsys, "is no copy of", "--store")
    assert kept(path).read_bytes() == b"another"
    assert stored(cfg) == {}


@budget(load="db")
def test_a_split_file_is_refused(path, capsys):
    path.write_text(yaml.safe_dump(config.only_machine(base_cfg())), encoding="utf-8")
    refused(path, capsys, "split already", "--store")
