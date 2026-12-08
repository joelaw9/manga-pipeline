"""logs.setup: console, plus a daily-rotated <command>.log for a command with its own lock (SPEC "Logging")."""

import logging
from logging.handlers import TimedRotatingFileHandler

import pytest

from manga_pipeline import config, logs

from tests.builders import present
from tests.timing import budget


@pytest.fixture
def logger():
    yield logging.getLogger("manga_pipeline")
    for handler in logging.getLogger("manga_pipeline").handlers[:]:
        logging.getLogger("manga_pipeline").removeHandler(handler)
        handler.close()


def in_dir(folder) -> config.Config:
    return {**config.cached(), "logging": {**config.cached()["logging"], "dir": str(folder)}}


@budget(load="fs")
@pytest.mark.usefixtures("logger")
def test_records_reach_the_commands_log_file(tmp_path):
    path = logs.setup(in_dir(tmp_path), "intake")
    logging.getLogger("manga_pipeline.cli").info("hello")
    assert path == tmp_path / "intake.log"
    assert "hello" in present(path).read_text(encoding="utf-8"), (
        "a package record must be written to the command's log file"
    )


@budget(load="fs")
def test_no_command_logs_to_the_console_only(logger, tmp_path):
    assert logs.setup(in_dir(tmp_path), None) is None
    assert [type(h) for h in logger.handlers] == [logging.StreamHandler]
    assert not list(tmp_path.iterdir()), "a command without its own lock opens no log file"


@budget(load="fs")
def test_file_rotates_at_midnight_keeping_keep_days(logger):
    logs.setup(config.cached(), "process")
    (handler,) = [h for h in logger.handlers if isinstance(h, TimedRotatingFileHandler)]
    assert (handler.when, handler.backupCount) == ("MIDNIGHT", config.cached()["logging"]["keep_days"])


@budget(load="fs")
def test_setup_twice_keeps_one_pair_of_handlers(logger):
    logs.setup(config.cached(), "export")
    logs.setup(config.cached(), "export")
    assert len(logger.handlers) == 2, "a second setup replaces the first one's handlers"


def transcript_handlers() -> list[logging.Handler]:
    return logging.getLogger(logs.TRANSCRIPT).handlers


@budget(load="fs")
@pytest.mark.usefixtures("logger")
def test_transcript_records_reach_the_transcript_file_only(tmp_path):
    logs.setup(in_dir(tmp_path), "junk-review")
    assert not (tmp_path / "junk-review.transcript.log").exists(), "the transcript file is created at its 1st record"
    logging.getLogger(logs.TRANSCRIPT).info('{"review": "r1"}')
    assert present(tmp_path / "junk-review.transcript.log").read_text(encoding="utf-8") == '{"review": "r1"}\n', (
        "a transcript record is written as its message alone"
    )
    assert "r1" not in (tmp_path / "junk-review.log").read_text(encoding="utf-8"), (
        "a transcript record never reaches the command's log file"
    )


@budget(load="fs")
@pytest.mark.usefixtures("logger")
def test_transcript_is_kept_whatever_logging_level(tmp_path):
    cfg = in_dir(tmp_path)
    logs.setup({**cfg, "logging": {**cfg["logging"], "level": "ERROR"}}, "junk-review")
    logging.getLogger(logs.TRANSCRIPT).info("kept")
    assert present(tmp_path / "junk-review.transcript.log").read_text(encoding="utf-8") == "kept\n", (
        "logging.level never drops a transcript record"
    )


@budget(load="fs")
def test_transcript_file_rotates_as_the_log_file(logger):
    logs.setup(config.cached(), "junk-review")
    (handler,) = transcript_handlers()
    assert isinstance(handler, TimedRotatingFileHandler)
    assert (handler.when, handler.backupCount) == ("MIDNIGHT", config.cached()["logging"]["keep_days"])
    assert len(logger.handlers) == 2, "the transcript handler is not on the package logger"


@budget(load="fs")
@pytest.mark.usefixtures("logger")
def test_no_command_has_no_transcript_file(tmp_path):
    logs.setup(in_dir(tmp_path), "junk-review")
    logs.setup(in_dir(tmp_path), "junk-review")
    assert len(transcript_handlers()) == 1, "a second setup replaces the transcript handler"
    logs.setup(in_dir(tmp_path), None)
    assert transcript_handlers() == [], "a command without a log file has no transcript file"
    assert not logging.getLogger(logs.TRANSCRIPT).propagate, "transcript records never reach the console"


@budget(load="fs")
@pytest.mark.parametrize(("key", "value"), [("level", "LOUD"), ("keep_days", 0)])
def test_bad_values_are_refused(key, value):
    cfg = config.load(sets=[f"logging.{key}={value}"])
    with pytest.raises(config.ConfigError, match=f"logging.{key}"):
        logs.setup(cfg, None)
