"""The review tool's command runner (plan status-controls, D3): the program's CLI as a child process.

The Mixed tab (mixed_tab.py) and the Status tab's Rebuild (dashboard.Controls) run commands through it. A command takes
its own locks and checks in the entry point (AGENTS: locks only there); its exit and output go back to the caller.
"""

import subprocess
import sys
from collections.abc import Callable

COMMAND_TIMEOUT_S = 15 * 60  # seconds a command may run

type Command = Callable[[list[str]], tuple[int | None, str]]  # argv -> (exit, None when timed out; output)


def cli(config_path: str | None, *args: str) -> list[str]:
    """Return the argv of a program command run with --config config_path (None: none)."""
    given = ["--config", config_path] if config_path else []
    return [sys.executable, "-m", "manga_pipeline.cli", *given, *args]


def run_command(argv: list[str]) -> tuple[int | None, str]:
    """Run argv; return its exit (None when it ran past COMMAND_TIMEOUT_S) and its output, stdout then stderr."""
    try:
        done = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=COMMAND_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired as e:  # its output is bytes on POSIX whatever text= says
        out = "".join(_text(part) for part in (e.stdout, e.stderr))
        return None, f"{out}\ntimed out after {COMMAND_TIMEOUT_S} s"
    return done.returncode, done.stdout + done.stderr


def _text(part: bytes | str | None) -> str:
    return part.decode("utf-8", errors="replace") if isinstance(part, bytes) else part or ""
