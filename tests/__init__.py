"""Tests never read the live config.yaml (SPEC "Tests").

Importing this package points config.load at tests/test_config.yaml,
whose "$TMP/..." values land in one temp dir per test run, and removes every MANGA_PIPELINE_* and PG* variable from
the environment so the developer's shell cannot change a result. Asking for the live config.yaml raises
LiveConfigReadError. base_cfg() is that test config, read once per process: a fresh copy each call.
"""

import atexit
import copy
import functools
import os
import shutil
import tempfile
from pathlib import Path
from typing import cast

from manga_pipeline import config

TEST_CONFIG = Path(__file__).with_name("test_config.yaml")
LIVE_CONFIG = (config.ROOT / "config.yaml").resolve()
LIVE_CONFIG_PART = LIVE_CONFIG.with_name("config.yaml.part")
TMP = Path(tempfile.mkdtemp(prefix="manga_pipeline-tests-"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)
real_load = config.load


class LiveConfigReadError(AssertionError):
    """A test asked config.load for the live config.yaml."""


def _in_tmp(value):
    if isinstance(value, dict):
        return {k: _in_tmp(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_in_tmp(v) for v in value]
    if isinstance(value, str) and value.startswith("$TMP/"):
        return str(TMP / value.removeprefix("$TMP/"))
    return value


def _load(path=None, example=None, env=None, sets=()):
    p = TEST_CONFIG if path is None or Path(path) == config.DEFAULT else Path(path)
    if p.resolve() in (LIVE_CONFIG, LIVE_CONFIG_PART):
        msg = f"a test read the live {p.resolve()}; use tests/test_config.yaml"
        raise LiveConfigReadError(msg)
    cfg = real_load(p, example, env, sets)
    return _in_tmp(cfg) if p == TEST_CONFIG else cfg


# PG* too: libpq would read them (SPEC "Tests"); the CLI subprocesses a test starts inherit this environment.
for name in [n for n in os.environ if n.upper().startswith((f"{config.ENV_PREFIX}_", "PG"))]:
    del os.environ[name]
config.DEFAULT = TMP / "default-config.yaml"
config.load = _load


@functools.cache
def _base() -> config.Config:
    return cast("config.Config", _load(env={}))  # _in_tmp keeps the shape the example checked


def base_cfg() -> config.Config:
    """Return the test config with no environment variable applied: read once, a fresh deep copy each call."""
    return copy.deepcopy(_base())
