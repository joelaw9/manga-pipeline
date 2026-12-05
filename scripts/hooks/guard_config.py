"""Keep the live `config.yaml` out of a session (AGENTS.md, "Known gotchas": it may hold secrets).

Read is refused by the file it names (its basename, either separator, any case). A Grep that names the file in its
path or a glob piece is refused. Every other Grep runs with `LEAVE_OUT` added last to its glob, a negative glob that
matches the name in any case at every depth and wins over every earlier glob and any `type` (the Grep tool does not
skip gitignored files): inside the project the rewrite is allowed, as a Grep there is anyway; outside it the rewrite
asks, so it never approves a call the permission system would have asked about. A shell command is refused when its
text names `config.yaml` as a whole file name (`config.yaml.example` and `tests/test_config.yaml` pass), whatever the
command does with it: a direct read or copy is refused, and so is a mention (put such text in a file). A script that
opens the file, `python -c`, or an 8.3 short name passes; the rule in AGENTS.md still holds for those.
"""

import ntpath
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

from scripts.hooks import _hook

NAME = "config.yaml"
SHELLS = frozenset({"Bash", "PowerShell"})
IN_COMMAND = re.compile(r"(?<![\w.-])config\.yaml(?![\w.-])", re.IGNORECASE)
REASON = (
    "AGENTS.md, Known gotchas: config.yaml may hold secrets; never print, read, copy or commit it. "
    "Read config.yaml.example for its keys; change a value with `python -m scripts.set_config`."
)
GREP_NAMES = "AGENTS.md, Known gotchas: config.yaml may hold secrets; a Grep may not name it in its path or glob."
# no whitespace, comma or brace: the Grep tool keeps it as 1 glob piece
LEAVE_OUT = "!" + "".join(f"[{c.lower()}{c.upper()}]" if c.isalpha() else c for c in NAME)
LEFT_OUT = "AGENTS.md, Known gotchas: config.yaml (may hold secrets) is left out of this Grep."


def _names_config(path: str) -> bool:
    """Return whether a path names the file: its basename in any case, normalised as Windows reads it.

    Trailing dots and spaces, a trailing `/.` and an NTFS stream suffix (`::$DATA`) still name it.
    """
    return ntpath.basename(ntpath.normpath(path)).split(":")[0].rstrip(". ").lower() == NAME


def _folder(path: str, cwd: str) -> Path:
    """Return the path a Grep searches, resolved: from the session's folder, `~` expanded, Git Bash `/f/` as `F:/`."""
    if sys.platform == "win32" and path[:1] == "/" and path[1:2].isalpha() and path[2:3] in {"", "/"}:
        path = f"{path[1]}:/{path[3:]}"
    return (Path(cwd) / Path(path).expanduser()).resolve()


def _glob_pieces(glob: str) -> list[str]:
    """Return a Grep glob's patterns as the tool splits them: on whitespace, then on commas outside a brace group."""
    pieces: list[str] = []
    for part in glob.split():
        pieces.extend([part] if "{" in part and "}" in part else [p for p in part.split(",") if p])
    return pieces


def _grep(tool_input: Mapping[str, object], cwd: str) -> _hook.Decision:
    path = _hook.text_field(tool_input, "path") or cwd
    glob = _hook.text_field(tool_input, "glob")
    folder = _folder(path, cwd)  # resolved: a link to the file, or its 8.3 short name, names it too
    if _names_config(path) or _names_config(str(folder)) or any(_names_config(p) for p in _glob_pieces(glob)):
        return _hook.Deny(GREP_NAMES)
    project = os.environ["CLAUDE_PROJECT_DIR"]
    if not project:
        msg = "CLAUDE_PROJECT_DIR is empty"
        raise KeyError(msg)
    inside = folder.is_relative_to(Path(project).resolve())
    return _hook.Rewrite({**tool_input, "glob": f"{glob} {LEAVE_OUT}".strip()}, LEFT_OUT, ask=not inside)


def decide(tool: str, tool_input: Mapping[str, object], cwd: str) -> _hook.Decision:
    """Return the decision on a tool call: refuse it, rewrite it, or None to let it run."""
    if tool in SHELLS:
        return _hook.Deny(REASON) if IN_COMMAND.search(_hook.text_field(tool_input, "command")) else None
    if tool == "Read":
        return _hook.Deny(REASON) if _names_config(_hook.text_field(tool_input, "file_path")) else None
    if tool == "Grep":
        return _grep(tool_input, cwd)
    return None


if __name__ == "__main__":
    _hook.run(decide)
