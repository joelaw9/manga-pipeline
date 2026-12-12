"""The fleet's version (SPEC "State", "Config", "Preflight").

A part or junk review runs only when its program, shared settings, packages and tools are the fleet's; machine-local
keys may differ.
"""

import subprocess
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from manga_pipeline import config, db, fleet, preflight, workflow
from manga_pipeline.convert import tools

from tests.builders import WinOSError, add_chapter, add_series, adopted, loaded_cfg, present, problem_text
from tests.fakes import convert as fake_convert
from tests.timing import budget


@pytest.fixture
def cfg(tmp_path):
    return adopted(tmp_path)  # its digest is the fleet's


def problem(cfg):
    return preflight.fleet_version(cfg)


@budget(load="db")
def test_the_machine_that_set_the_version_passes(cfg):
    assert problem(cfg) is None


@budget(load="db")
@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("junk", "claude_path", "/elsewhere/claude"),
        ("convert", "workers", 3),
        ("junk", "ocr_device", "cuda"),
        ("junk", "ocr_workers", 1),
        ("paths", "scratch", "/elsewhere/scratch"),
        ("tools", "avifenc", "/elsewhere/avifenc"),
        ("kavita", "url", "http://x"),
    ],
)
def test_a_machine_local_key_may_differ(cfg, section, key, value):
    assert problem({**cfg, section: {**cfg[section], key: value}}) is None, f"{section}.{key} is machine-local"


@budget(load="fs")
def test_a_secret_in_a_shared_section_is_left_out(tmp_path, monkeypatch):
    example = yaml.safe_load(config.EXAMPLE.read_text(encoding="utf-8"))
    example["workflow"]["token"] = None  # a later secret: its example value is null
    path = tmp_path / "config.yaml.example"
    path.write_text(yaml.safe_dump(example), encoding="utf-8")
    monkeypatch.setattr(config, "EXAMPLE", path)
    workflow = config.cached()["workflow"]
    shared = [
        fleet.shared_settings(loaded_cfg(tmp_path, {**config.cached(), "workflow": {**workflow, "token": token}}))
        for token in ("a", "b")
    ]
    assert "workflow" in shared[0], "the secret's section is compared: the test reaches the secret's exclusion"
    assert shared[0] == shared[1], "a secret differs between machines and never enters the fleet digest"


# The settings every machine must agree on (SPEC "Config"): each is read by process or on both sides of a hand-off.
SHARED = {
    ("lock", "enabled"),
    ("workflow", "attempt_limit"),
    ("series", "only"),
    ("kavita", "library_id"),
    ("export", "retention_days"),
    ("validate", "non_chapter_names"),
    ("junk", "review_limit"),
    ("junk", "ml_model"),
    ("junk", "ml_auto_junk"),
    ("junk", "keywords"),
    ("junk", "weak"),
    ("junk", "paired"),
    ("junk", "suppress"),
}


@budget(load="pure")
def test_the_shared_settings_are_exactly_those_every_machine_must_agree_on():
    shared = {(s, k) for s, values in fleet.shared_settings(config.cached()).items() for k in values}
    assert shared == SHARED, "only settings read by process or on both sides of a hand-off are compared"


@budget(load="pure")
@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("intake", "settle_minutes"),
        *(("metadata", k) for k in ("checks_per_run", "recent_months", "complete_months")),
        *(("metadata", k) for k in ("recent_days", "quiet_days", "complete_days")),
        ("sources", "ranking"),
        ("sources", "download_timeout_hours"),
        ("kavita", "rescan_after_minutes"),
        ("export", "rewrites_open"),
        ("junk", "review_batch"),
        ("junk", "review_min"),
        ("junk", "review_max_wait_minutes"),
    ],
)
def test_a_setting_only_1_machine_reads_is_machine_local(section, key):
    assert (section, key) in fleet.MACHINE_LOCAL_KEYS, f"{section}.{key} is read only by commands on 1 machine"
    assert key in config.cached()[section], f"{section}.{key} is a config key"
    assert key not in fleet.shared_settings(config.cached()).get(section, {}), f"{section}.{key} is not compared"


@budget(load="db")
@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("workflow", "attempt_limit", 9),
        ("series", "only", ["X"]),
        ("lock", "enabled", False),
        ("export", "retention_days", 99),
        ("junk", "keywords", ["x"]),
    ],
)
def test_a_changed_shared_setting_stops_the_machine(cfg, section, key, value):
    assert "shared settings" in problem_text(problem({**cfg, section: {**cfg[section], key: value}}))


@budget(load="db")
def test_another_program_or_package_or_tool_version_stops_the_machine(cfg, monkeypatch):
    real = fleet.digest(cfg)
    with monkeypatch.context() as m:
        m.setattr(fleet, "_packages", lambda: {"pillow": "12.3.0"})
        assert "runtime packages" in problem_text(problem(cfg)), "an older Pillow changes junk scans"

    with monkeypatch.context() as m:
        m.setattr(fleet, "tool_versions", lambda _cfg: {**fake_convert.FAKE_TOOL_VERSIONS, "avifenc": "Version: 1.2.1"})
        assert "tools" in problem_text(problem(cfg)), "another avifenc version output"

    with monkeypatch.context() as m:
        m.setattr(fleet, "_program", lambda: {"manga_pipeline/x.py": "another"})
        assert "program" in problem_text(problem(cfg))
        assert fleet.digest(cfg) != real


@budget(load="db")
def test_a_database_with_no_version_stops_every_machine(cfg):
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute("DELETE FROM meta WHERE key = %s", (fleet.META_KEY,))
    assert "holds no fleet version" in problem_text(problem(cfg))


@budget(load="pure")
def test_jpegtran_s_build_date_is_left_out_and_package_names_are_read_from_requirements(monkeypatch):
    """T2: REAL_FLEET_TOOLS strips jpegtran's `(build ...)` suffix from stderr; package_name strips extras/pins."""
    cfg = config.cached()

    def fake_run(exe, *args, timeout=None):
        del timeout
        name = Path(exe).stem
        if name == "jpegtran":
            return subprocess.CompletedProcess(
                [str(exe), *args], 0, b"", b"libjpeg-turbo version 3.0.1 (build 20240510)\n"
            )
        return subprocess.CompletedProcess([str(exe), *args], 0, f"{name} 1.0\n".encode(), b"")

    fake_vship = SimpleNamespace(Vship_GetVersion=lambda: SimpleNamespace(major=1, minor=0, patch=0, backend=0))
    monkeypatch.setattr(tools, "run", fake_run)
    monkeypatch.setattr(fleet.ctypes, "CDLL", lambda _path: fake_vship)
    got = fake_convert.REAL_FLEET_TOOLS(cfg)
    assert got["jpegtran"] == "libjpeg-turbo version 3.0.1"
    assert got["vship"] == "1.0.0 backend 0"
    assert fleet.package_name("psycopg[binary]==3.3.9") == "psycopg"
    assert fleet.package_name("pillow==13.0.0") == "pillow"


@budget(load="db")
def test_a_winerror_59_share_drop_costs_no_attempt(cfg):
    with closing(db.connect(cfg)) as conn:
        series_id = add_series(conn, "S")
        chapter_id = add_chapter(conn, series_id, "c1", "junk", number=1)
        ctx = workflow.context(cfg, conn, "process")
        row = present(workflow.claim(ctx, ("junk",)))

        def stage(_ctx, _chapter):
            error = WinOSError(22, "An unexpected network error occurred")
            error.winerror = 59
            raise error

        assert isinstance(workflow.work(ctx, row, stage), workflow.Unreachable)
        after = conn.execute("SELECT status, attempts FROM chapter WHERE id = %s", (chapter_id,)).fetchone()
    assert tuple(present(after)) == ("ready", 0), "a Windows share drop is the share unreachable, not a failed attempt"


@budget(load="pure")
def test_fleet_tool_versions_probes_versions_with_short_timeout(monkeypatch):
    """fleet.tool_versions passes VERSION_TIMEOUT_S to tools.run for every image tool version probe."""
    timeouts = []

    def spy_run(*args, timeout=None):
        timeouts.append(timeout)
        return subprocess.CompletedProcess([str(a) for a in args], 0, b"tool 1.0\n", b"")

    fake_vship = SimpleNamespace(Vship_GetVersion=lambda: SimpleNamespace(major=1, minor=0, patch=0, backend=0))
    monkeypatch.setattr(tools, "run", spy_run)
    monkeypatch.setattr(fleet.ctypes, "CDLL", lambda _path: fake_vship)
    got = fake_convert.REAL_FLEET_TOOLS(config.cached())
    assert timeouts == [fleet.VERSION_TIMEOUT_S] * len(tools.NAMES)
    assert got["avifenc"] == "tool 1.0"


@budget(load="fs")
def test_program_digest_ignores_compiled_and_mutmut_meta_files(tmp_path, monkeypatch):
    pkg = tmp_path / "manga_pipeline"
    pkg.mkdir()
    (pkg / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        (config.ROOT / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setattr(config, "ROOT", tmp_path)
    before = fleet.digest(config.cached())["program"]
    (pkg / "mod.pyc").write_bytes(b"bytecode")
    (pkg / "mod.pyo").write_bytes(b"bytecode")
    (pkg / "mod.py.meta").write_text("{}", encoding="utf-8")
    cache = pkg / "__pycache__"
    cache.mkdir()
    (cache / "mod.cpython-313.pyc").write_bytes(b"bytecode")
    after = fleet.digest(config.cached())["program"]
    assert after == before, "compiled and .meta files never enter the program digest"
    (pkg / "mod.py").write_text("x = 2\n", encoding="utf-8")
    assert fleet.digest(config.cached())["program"] != before, "a real .py edit changes the program digest"
