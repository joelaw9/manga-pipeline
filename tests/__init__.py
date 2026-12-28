"""Tests never read the live config.yaml (SPEC "Tests").

Importing this package points config.load_machine at tests/test_config.yaml,
whose "$TMP/..." values land in one temp dir per test run, and removes every MANGA_PIPELINE_* and PG* variable from
the environment so the developer's shell cannot change a result. Asking for the live config.yaml raises
LiveConfigReadError. base_cfg() is that test config with the shared settings of tests/test_settings.yaml, read once
per process: a fresh copy each call.
"""

import atexit
import copy
import functools
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import cast

from manga_pipeline import config

TEST_CONFIG = Path(__file__).with_name("test_config.yaml")
TEST_SETTINGS = Path(__file__).with_name("test_settings.yaml")
LIVE_CONFIG = (config.ROOT / "config.yaml").resolve()
LIVE_CONFIG_PART = LIVE_CONFIG.with_name("config.yaml.part")
TMP = Path(tempfile.mkdtemp(prefix="manga_pipeline-tests-"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)
real_load_machine = config.load_machine


def link_ocr_models(ml_models_dir: Path) -> None:
    """Idempotently link `<ml_models_dir>/ocr` and `<ml_models_dir>/inpaint` to `<repo>/models`."""
    src = (config.ROOT / "models").resolve()
    if not src.is_dir():
        return
    ml_models_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("ocr", "inpaint"):
        link = ml_models_dir / subdir
        if link.exists() or link.is_symlink():
            continue
        if sys.platform == "win32":
            import _winapi  # noqa: PLC0415  # Windows-only stdlib module

            _winapi.CreateJunction(str(src), str(link))
        else:
            link.symlink_to(src, target_is_directory=True)


link_ocr_models(TMP / "ml-models")


class LiveConfigReadError(AssertionError):
    """A test asked config.load_machine for the live config.yaml."""


def _in_tmp(value):
    if isinstance(value, dict):
        return {k: _in_tmp(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_in_tmp(v) for v in value]
    if isinstance(value, str) and value.startswith("$TMP/"):
        return str(TMP / value.removeprefix("$TMP/"))
    return value


def _load_machine(path=None, env=None, sets=()):
    p = TEST_CONFIG if path is None or Path(path) == config.DEFAULT else Path(path)
    if p.resolve() in (LIVE_CONFIG, LIVE_CONFIG_PART):
        msg = f"a test read the live {p.resolve()}; use tests/test_config.yaml"
        raise LiveConfigReadError(msg)
    cfg = real_load_machine(p, env, sets)
    return _in_tmp(cfg) if p == TEST_CONFIG else cfg


# PG* too: libpq would read them (SPEC "Tests"); the CLI subprocesses a test starts inherit this environment.
for name in [n for n in os.environ if n.upper().startswith((f"{config.ENV_PREFIX}_", "PG"))]:
    del os.environ[name]
config.DEFAULT = TMP / "default-config.yaml"
config.load_machine = _load_machine


@functools.cache
def _base() -> config.Config:
    machine = cast("config.MachineConfig", _load_machine(env={}))  # _in_tmp keeps the shape the example checked
    return config.with_shared(machine, config.read_shared(TEST_SETTINGS))


def base_cfg() -> config.Config:
    """Return the test config with no environment variable applied: read once, a fresh deep copy each call."""
    return copy.deepcopy(_base())
