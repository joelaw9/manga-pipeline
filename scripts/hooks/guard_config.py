"""Refuse a read of the live `config.yaml` (AGENTS.md, "Known gotchas": it may hold secrets).

Read is refused by the file it names (its basename, either separator, any case). Grep is refused when it names the
file, or searches a folder holding one at any depth (inside the project; above it, the project's own), unless its
`glob` (split as the tool splits it, brace groups expanded) or `type` keeps `.yaml` files out: the Grep tool does not
skip gitignored files. A shell command is refused when its text names `config.yaml` as a whole file name
(`config.yaml.example` and `tests/test_config.yaml` pass), whatever the command does with it: a direct read or copy is
refused, and so is a mention (put such text in a file). A script that opens the file, `python -c`, or an 8.3 short name
passes; the rule in AGENTS.md still holds for those.
"""

import fnmatch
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
GREP_REASON = (
    "AGENTS.md, Known gotchas: this Grep would search config.yaml, which may hold secrets (the Grep tool does not "
    "skip gitignored files). Narrow `path` to a folder without it, or set a `glob` or `type` that leaves out .yaml."
)


def _names_config(path: str) -> bool:
    """Return whether a path names the file: its basename, any case, Windows' dropped trailing dots and spaces too."""
    return ntpath.basename(path).rstrip(". ").lower() == NAME


def _folder(path: str, cwd: str) -> Path:
    """Return the folder a Grep searches: a relative path is the session's; a Git Bash `/f/...` path is `F:/...`."""
    if sys.platform == "win32" and path[:1] == "/" and path[1:2].isalpha() and path[2:3] in {"", "/"}:
        path = f"{path[1]}:/{path[3:]}"
    return (Path(cwd) / path).resolve()


def _glob_pieces(glob: str) -> list[str]:
    """Return a Grep glob's patterns as the tool splits them: on whitespace, then on commas outside a brace group."""
    pieces: list[str] = []
    for part in glob.split():
        pieces.extend([part] if "{" in part and "}" in part else [p for p in part.split(",") if p])
    return pieces


def _alternatives(piece: str) -> list[str]:
    """Return a pattern's alternatives, its first brace group expanded (`*.{py,md}`: `*.py`, `*.md`)."""
    head, brace, rest = piece.partition("{")
    body, close, tail = rest.partition("}")
    if not brace or not close:
        return [piece]
    return [head + alt + tail for alt in body.split(",")]


def _glob_takes_config(glob: str) -> bool:
    """Return whether a Grep glob can take config.yaml: no glob, only exclusions, or a pattern matching its name."""
    taking = [p for p in _glob_pieces(glob) if not p.startswith("!")]
    if not taking:
        return True
    return any(fnmatch.fnmatch(NAME, ntpath.basename(alt).lower()) for p in taking for alt in _alternatives(p))


def _holds_config(folder: Path) -> bool:
    """Return whether a search of the folder reaches a config.yaml: the project's from above, or one below it."""
    project = Path(os.environ.get("CLAUDE_PROJECT_DIR") or folder).resolve()
    if project != folder and project.is_relative_to(folder):
        return (project / NAME).is_file()
    if (folder / NAME).is_file():
        return True
    if not folder.is_relative_to(project):
        return False  # outside the project only the folder's own file is checked
    for _root, dirs, files in os.walk(folder):  # names only, ~0.1 s over the whole project
        dirs[:] = [d for d in dirs if d != ".git"]
        if any(f.lower() == NAME for f in files):
            return True
    return False


def _grep_reads_config(tool_input: Mapping[str, object], cwd: str) -> bool:
    path = _hook.text_field(tool_input, "path") or cwd
    glob = _hook.text_field(tool_input, "glob")
    if _names_config(path) or any(_names_config(p) for p in _glob_pieces(glob)):
        return True  # names the file: refused wherever it searches, whether or not a copy is there
    if not _glob_takes_config(glob):
        return False
    if _hook.text_field(tool_input, "type") not in {"", "yaml"}:
        return False
    folder = _folder(path, cwd)
    return folder.is_dir() and _holds_config(folder)


def decide(tool: str, tool_input: Mapping[str, object], cwd: str) -> str | None:
    """Return why a tool call is refused, else None."""
    if tool in SHELLS:
        return REASON if IN_COMMAND.search(_hook.text_field(tool_input, "command")) else None
    if tool == "Read":
        return REASON if _names_config(_hook.text_field(tool_input, "file_path")) else None
    if tool == "Grep":
        return GREP_REASON if _grep_reads_config(tool_input, cwd) else None
    return None


if __name__ == "__main__":
    _hook.run(decide)
