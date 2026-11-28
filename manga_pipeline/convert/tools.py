"""The external image tools (SPEC "Conversion"): run one, its stderr in the error.

Paths come from config `tools.*` through the caller; nothing is searched on PATH. Copied from the bulk converter's
optimizer/tools.py without its config read, WinGet search and version listing.
"""

import logging
import subprocess
import time
from pathlib import Path

log = logging.getLogger(__name__)

NAMES = ("avifenc", "avifdec", "jpegtran", "oxipng")  # the executables; tools.vship is a library (convert.vship)
DEFAULT_TIMEOUT_S = 300  # seconds per external tool invocation; prevents a wedged encoder from hanging a worker
TIMEOUT_EXIT = 124  # positive sentinel so CalledProcessError.__str__ never formats a fake POSIX signal


class ToolError(subprocess.CalledProcessError):
    """A tool's non-zero exit or timeout, with its stderr in the message."""

    def __str__(self) -> str:
        """Return the exit message followed by the tool's stderr, '(empty)' when it wrote none."""
        err = self.stderr.decode(errors="replace") if isinstance(self.stderr, bytes) else (self.stderr or "")
        return f"{super().__str__()} stderr: {err.strip() or '(empty)'}"


def run(*args: str | int | Path, timeout: float | None = DEFAULT_TIMEOUT_S) -> subprocess.CompletedProcess[bytes]:
    """Run a tool (output captured) and return its CompletedProcess; raises ToolError on a non-zero exit or timeout.

    Logs the command, exit and seconds at DEBUG.
    """
    argv = [str(a) for a in args]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(argv, capture_output=True, check=False, timeout=timeout)  # the exit is checked below
    except subprocess.TimeoutExpired as e:
        raw = e.stderr.decode(errors="replace").strip() if isinstance(e.stderr, bytes) else (e.stderr or "").strip()
        note = f"timed out after {timeout} s" + (f"; {raw}" if raw else "")
        raise ToolError(TIMEOUT_EXIT, argv, e.stdout, note.encode()) from None
    log.debug("%s -> exit %d %.3fs", subprocess.list2cmdline(argv), p.returncode, time.perf_counter() - t0)
    if p.returncode:
        raise ToolError(p.returncode, p.args, p.stdout, p.stderr)
    return p
