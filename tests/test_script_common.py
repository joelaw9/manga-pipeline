"""Unit tests for shared script helpers in scripts._common."""

from contextlib import closing

import pytest

from manga_pipeline import db, lock
from scripts import _common

from tests.builders import config_file, site_cfg
from tests.timing import budget


@budget(load="pure")
def test_parse_cutover_reads_dry_run_and_config_flags():
    """parse_cutover parses --dry-run and --config with expected defaults."""
    defaults = _common.parse_cutover("desc", [])
    assert (defaults.dry_run, defaults.config) == (False, None)
    parsed = _common.parse_cutover("desc", ["--dry-run", "--config", "custom.yaml"])
    assert (parsed.dry_run, parsed.config) == (True, "custom.yaml")


@budget(load="db")
def test_run_exclusive_returns_work_code_and_exits_3_when_locked(tmp_path, capsys):
    """run_exclusive runs work under lock.EXCLUSIVE and exits 3 with stderr when a lock is held."""
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)):
        pass

    def work(_conn: db.Connection) -> int:
        with (
            closing(db.open_database(cfg, builds=False)) as other,
            pytest.raises(lock.LockHeld, match="a running command holds"),
            lock.held(other, cfg, (), lock.SHARED),
        ):
            pass
        return 7

    assert _common.run_exclusive(cfg, work) == 7
    with closing(db.open_database(cfg, builds=False)) as holder, lock.held(holder, cfg, (), lock.SHARED):
        code = _common.run_exclusive(cfg, lambda _conn: 0)
    assert code == 3
    assert "error:" in capsys.readouterr().err


@budget(load="db")
def test_run_cutover_passes_keyword_dry_run_and_prints_lines(tmp_path, capsys):
    """run_cutover forwards dry_run as a keyword argument and prints returned lines."""
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)):
        pass
    cfg_path = str(config_file(tmp_path, cfg))
    seen: list[bool] = []

    def work(conn: db.Connection, *, dry_run: bool) -> list[str]:
        del conn
        seen.append(dry_run)
        return ["line 1", "line 2"]

    code = _common.run_cutover("desc", work, ["--dry-run", "--config", cfg_path])
    assert code == 0
    assert seen == [True]
    assert capsys.readouterr().out == "line 1\nline 2\n"
