"""Logging setup (SPEC "Logging"): console, plus <logging.dir>/<command>.log for a command under its own lock.

The log file starts a new file each midnight. Such a command also has <command>.transcript.log, written by the
`manga_pipeline.transcript` logger: whole records, as their message alone, at any logging.level, rotated as the log
file is.
"""

import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from manga_pipeline import config

FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
TRANSCRIPT = "manga_pipeline.transcript"  # the logger whose INFO records go to <command>.transcript.log only


def setup(cfg: config.MachineConfig, command: str | None) -> Path | None:
    """Configure the package logger and the transcript logger from cfg["logging"], replacing any earlier setup.

    The console, plus the log file <command>.log and the transcript file <command>.transcript.log unless command is
    None. Returns the log file path, or None.
    """
    settings = cfg["logging"]
    if settings["level"] not in LEVELS:
        msg = f"logging.level must be one of {', '.join(LEVELS)}, got {settings['level']!r}"
        raise config.ConfigError(msg)
    if settings["keep_days"] < 1:
        msg = f"logging.keep_days must be at least 1, got {settings['keep_days']}"
        raise config.ConfigError(msg)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    kept: list[logging.Handler] = []
    path = None
    if command is not None:
        folder = config.abs_path(settings["dir"])
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{command}.log"
        handlers.append(
            TimedRotatingFileHandler(path, when="midnight", backupCount=settings["keep_days"], encoding="utf-8")
        )
        kept.append(
            TimedRotatingFileHandler(
                folder / f"{command}.transcript.log",
                when="midnight",
                backupCount=settings["keep_days"],
                encoding="utf-8",
                delay=True,  # created at its first record: most commands write none
            )
        )
    logger = logging.getLogger("manga_pipeline")
    _replace(logger, handlers, FORMAT)
    logger.setLevel(settings["level"])
    transcript = logging.getLogger(TRANSCRIPT)
    _replace(transcript, kept, "%(message)s")
    transcript.propagate = False  # neither the console nor <command>.log
    transcript.setLevel(logging.INFO)  # its own level: logging.level never drops a transcript record
    return path


def _replace(logger: logging.Logger, handlers: list[logging.Handler], fmt: str) -> None:
    """Close and remove logger's handlers, then attach handlers with the format fmt."""
    for old in logger.handlers[:]:
        logger.removeHandler(old)
        old.close()
    for handler in handlers:
        handler.setFormatter(logging.Formatter(fmt))
        logger.addHandler(handler)
