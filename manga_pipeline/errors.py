"""Errors the program raises below the command layer (SPEC "Parts", "Services").

A service unreachable and a machine fault (handled by the workflow), a record retry (leaves a chapter ready at no
attempt), a refusal (exit 2) and a command failure (exit 1, handled by the entry point).
"""

import errno
from pathlib import Path
from typing import ClassVar

# A share path failing with these is the share being unreachable, not the chapter failing; a full disk (ENOSPC) is
# classed with them: no chapter can be worked until space is freed, whichever disk it is.
SHARE_ERRNOS = {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.ENOSPC}
# On Windows an SMB share's failures carry their cause in winerror: the network path or name is gone or no longer
# answers (53 bad net path, 59 unexpected network error, 64 net name deleted, 67 bad net name, 121 semaphore timeout,
# 1231 network unreachable); 39 is a full disk (ERROR_HANDLE_DISK_FULL, whose errno is EINVAL, not ENOSPC; 112,
# ERROR_DISK_FULL, has errno ENOSPC).
SHARE_WINERRORS = {39, 53, 59, 64, 67, 121, 1231}


class Unreachable(Exception):  # noqa: N818  # a signal, not an error (PEP 8: the Error suffix is for errors)
    """A service the work needs cannot be reached.

    From a stage: the chapter stays ready at no attempt, and the part claims no chapter at that stage for the rest of
    the run; raised outside a stage, it ends the run.
    """

    def __init__(self, service: str, reason: str = "") -> None:
        """Store the service and the reason; the message is "<service>: <reason>", or the service alone."""
        super().__init__(f"{service}: {reason}" if reason else service)
        self.service = service
        self.reason = reason


class MachineFaultError(Exception):
    """The machine cannot do a stage's work, whichever chapter it is given.

    From a stage: the chapter fails 1 attempt, and the part claims no chapter at that stage for the rest of the run.
    """

    service: ClassVar[str]


class Refused(ValueError):  # noqa: N818  # a signal, not an error (PEP 8: the Error suffix is for errors)
    """A person's command that does not apply to the item it names; nothing was changed."""


class CommandError(Exception):
    """A command failed in a way it reports: exit 1 with its message."""


class RecordRetryError(RuntimeError):
    """An outcome's record callback could not commit because state changed meanwhile: leave the chapter ready.

    Subclasses override `reason` to name what changed in the workflow's log line (`"<reason>, ready again"`).
    """

    reason: ClassVar[str] = "its state changed"


def dropped_share(error: BaseException) -> bool:
    """Return whether a FileNotFoundError is a dropped SMB share, not a missing file.

    Windows reports both as ENOENT; a SHARE_WINERRORS winerror tells them apart (39, a full disk, never comes with
    ENOENT).
    """
    return getattr(error, "winerror", None) in SHARE_WINERRORS


def is_share_error(error: BaseException) -> bool:
    """Return whether an exception is an OSError from a dropped/unreachable share or full disk."""
    return isinstance(error, OSError) and (dropped_share(error) or error.errno in SHARE_ERRNOS)


def exists(path: str | Path) -> bool:
    """Return whether a file exists on the share.

    Path.exists answers False for an SMB share that dropped (WinError 53, 67 come back as ENOENT); this raises it, so
    share_errors makes it Unreachable("share").
    """
    try:
        Path(path).stat()
    except FileNotFoundError as e:
        if dropped_share(e):
            raise
        return False
    return True
