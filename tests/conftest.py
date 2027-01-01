"""pytest wiring (SPEC "Tests"): the no-network guard, a fresh process config per test and the timing report.

The per-test timing report is tests/timing.py's. Under pytest-xdist each worker tags the reports of its budgeted
tests with their budgets (user_properties) and the controller, which receives every report, writes the 1 report.
"""

import logging
import socket
from pathlib import Path

import numpy as np
import pytest

from manga_pipeline import inpaint, library_copy, preflight
from manga_pipeline.junk import ocr
from manga_pipeline.stages import convert

from tests import base_cfg, pg, timing
from tests.fakes import convert as fake_convert
from tests.shard import in_shard, parse_shard

TIMINGS = Path(__file__).resolve().parent.parent / "state" / "test-timings.json"
_rows, _tags = {}, {}
TAG = "timing_budget"  # user_properties name carrying a test's budget tag from a worker to the controller


class NetworkBlockedError(BaseException):
    """A test attempted a network connection; tests are offline."""


_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _refuse(*_args, **_kwargs):
    msg = "tests are offline: a network connection was attempted"
    raise NetworkBlockedError(msg)


def _check_host(host: object) -> None:
    if host is None:
        return
    name = (host.decode() if isinstance(host, bytes) else str(host)).lower()
    if name in _LOCAL_HOSTS:
        return
    if name != base_cfg()["database"]["host"].lower():
        msg = f"tests are offline: DNS lookup for {name!r} was attempted"
        raise NetworkBlockedError(msg)


def block_network(patch) -> None:
    """Refuse every socket connect and non-loopback DNS lookup: tests are offline."""
    real_getaddrinfo = socket.getaddrinfo
    real_gethostbyname = socket.gethostbyname
    real_gethostbyname_ex = socket.gethostbyname_ex

    def guarded_getaddrinfo(host, port, *args, **kwargs):
        _check_host(host)
        return real_getaddrinfo(host, port, *args, **kwargs)

    def guarded_gethostbyname(hostname):
        _check_host(hostname)
        return real_gethostbyname(hostname)

    def guarded_gethostbyname_ex(hostname):
        _check_host(hostname)
        return real_gethostbyname_ex(hostname)

    patch(socket.socket, "connect", _refuse)
    patch(socket.socket, "connect_ex", _refuse)
    patch(socket, "getaddrinfo", guarded_getaddrinfo)
    patch(socket, "gethostbyname", guarded_gethostbyname)
    patch(socket, "gethostbyname_ex", guarded_gethostbyname_ex)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Refuse every socket connection and non-loopback DNS lookup in every test: tests are offline."""
    block_network(monkeypatch.setattr)


@pytest.fixture(autouse=True)
def reset_logging():
    """Close and remove the package and transcript loggers' handlers and reset their level after every test."""
    yield
    for name in ("manga_pipeline", "manga_pipeline.transcript"):
        logger = logging.getLogger(name)
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(logging.NOTSET)
        logger.propagate = True


def pytest_addoption(parser):
    """Add --vship PATH (the real Vship library, which runs the gpu tests) and --shard I/N (tests/shard.py)."""
    parser.addoption("--vship", default=None, help="path of the real Vship library: runs the gpu tests")
    parser.addoption("--shard", type=parse_shard, default=None, help="I/N: run only the I-th of N parts of the tests")


def _runs_tests(config):
    """Return whether this process runs tests: an xdist worker or a serial run.

    The xdist controller only hands out tests.
    """
    return hasattr(config, "workerinput") or not getattr(config.option, "numprocesses", None)


def pytest_configure(config):
    """Register the gpu marker; a process that runs tests takes its pool databases (tests/pg.py)."""
    config.addinivalue_line("markers", "gpu: needs the real Vship library and a GPU (run with --vship PATH)")
    config.addinivalue_line("markers", "real_ocr: runs real RapidOCR ONNX models on CPU instead of the instant fake")
    config.addinivalue_line("markers", "real_inpaint: runs real LaMa ONNX model on CPU instead of the instant fake")
    config.addinivalue_line("markers", "real_art: compares 2 copies' art instead of finding it the same")
    if _runs_tests(config):
        pg.process = pg.Process()  # takes its pool databases here, outside every test's timing


def pytest_sessionfinish(session):
    """Fail the run when a test built the unassigned database tests/test_config.yaml names (dropped now)."""
    if not hasattr(session.config, "workerinput") and pg.unassigned_built():
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        session.config.get_terminal_writer().line(
            f"error: a test built the database tests/test_config.yaml names ({pg.UNASSIGNED}, dropped now): "
            "take the database from site_cfg",
            red=True,
        )


def pytest_unconfigure():
    """Close this process's pool databases."""
    if pg.process is not None:
        pg.process.close()
        pg.process = None


@pytest.fixture(autouse=True)
def test_databases():
    """Every database the test used is emptied in its teardown (tests/pg.py)."""
    yield
    if pg.process is not None:
        pg.process.end_test()


@pytest.fixture(autouse=True)
def fake_image_tools(request, monkeypatch):
    """Install fakes of the convert stage's tools and scorer (tests/fakes/convert.py), except in a gpu test.

    A gpu test runs only with --vship and gets the real scorer. The page workers a test started end with it.
    """
    if request.node.get_closest_marker("gpu"):
        if request.config.getoption("--vship") is None:
            pytest.skip("gpu test: run with --vship PATH")
    else:
        fake_convert.install(monkeypatch.setattr)
    yield
    convert.close_pool()


@pytest.fixture(autouse=True)
def fake_ocr(request, monkeypatch):
    """Stub RapidOCR engine constructors with instant empty readers, except in real_ocr tests.

    Scaling, padding, tiling, Korean fallback, pooling and provider_problem all stay live while unrelated
    integration tests avoid loading 138.7 MB PP-OCRv6 medium ONNX sessions on synthetic pages.
    """
    if request.node.get_closest_marker("real_ocr"):
        return
    monkeypatch.setattr(ocr, "_new_reader", lambda _device, _model_dir: lambda _arr: [])
    monkeypatch.setattr(ocr, "_new_line_reader", lambda _device: lambda _arr: [])
    monkeypatch.setattr(ocr, "_engines", {})
    monkeypatch.setattr(ocr, "_line_engines", {})


@pytest.fixture(autouse=True)
def fake_inpaint(request, monkeypatch):
    """Stub LaMa ONNX loading with a fast deterministic mean-fill inpainter, except in real_inpaint tests."""
    if request.node.get_closest_marker("real_inpaint"):
        return

    def _mean_fill(patch_rgb, patch_mask):
        out = patch_rgb.copy()
        outside = patch_rgb[~patch_mask]
        fill = np.round(outside.mean(axis=0)).astype(np.uint8) if outside.size else np.zeros(3, dtype=np.uint8)
        out[patch_mask] = fill
        return out

    monkeypatch.setattr(inpaint, "for_config", lambda _cfg: _mean_fill)
    monkeypatch.setattr(inpaint, "check_model", lambda _cfg: None)


@pytest.fixture(autouse=True)
def same_art(request, monkeypatch):
    """Find every 2 copies' art the same, except in real_art tests: fake pages are too small to hold any."""
    if not request.node.get_closest_marker("real_art"):
        monkeypatch.setattr(library_copy, "other_art", lambda *_args: None)


REAL_LONG_PATHS_VALUE = preflight.long_paths_value


@pytest.fixture(autouse=True)
def long_paths_enabled(monkeypatch):
    """Make the machine's long-path setting read as on, so no test depends on it; its own tests set it."""
    monkeypatch.setattr(preflight, "long_paths_value", lambda: 1)


@pytest.fixture
def vship_path(request):
    """Provide the real Vship library's path, given with --vship."""
    return Path(request.config.getoption("--vship"))


def pytest_runtest_logreport(report):
    """Add a report's duration (setup, call and teardown) to its test's time, and keep its budget tag."""
    _rows[report.nodeid] = _rows.get(report.nodeid, 0.0) + report.duration  # setup + call + teardown
    for name, value in report.user_properties:
        if name == TAG:
            _tags[report.nodeid] = value


def pytest_collection_modifyitems(config, items):
    """Deselect the tests outside --shard's part, then record each test's time budget (tests/timing.py).

    An xdist worker also sends the budget with the reports. Only a worker adds it to user_properties, and only for a
    tagged test: a serial run's JUnit output stays clean.
    """
    shard = config.getoption("--shard")
    if shard is not None:
        kept, outside = [], []
        for item in items:
            (kept if in_shard(item.nodeid, *shard) else outside).append(item)
        if outside:
            config.hook.pytest_deselected(items=outside)
            items[:] = kept
    for item in items:
        tag = timing.budget_for(getattr(item, "obj", None), getattr(item, "cls", None))
        _tags[item.nodeid] = tag
        if tag and hasattr(config, "workerinput"):  # the controller cannot see a worker's _tags
            item.user_properties.append((TAG, tag))


def pytest_terminal_summary(terminalreporter, config):
    """Print the timing report and write it to TIMINGS, budgets checked for a serial run only; the controller's job."""
    if hasattr(config, "workerinput"):  # an xdist worker: the controller reports
        return
    TIMINGS.parent.mkdir(parents=True, exist_ok=True)
    rows = [timing.row(i, s, _tags.get(i)) for i, s in _rows.items()]
    parallel = bool(getattr(config.option, "numprocesses", None))  # budgets hold for a serial run only
    timing.report(rows, terminalreporter, TIMINGS, check_budgets=not parallel)
