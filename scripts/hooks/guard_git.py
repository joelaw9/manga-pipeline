"""Refuse a git hook skip or a fast-forward merge (AGENTS.md, "Merging").

`--no-verify` skips the hooks that run the full suite; a fast-forward (`--ff`, `--ff-only`) runs no hook at all. Whole
words of a shell command's text are matched, case-insensitively: a direct act is refused wherever it stands in the
command, a text that only names the flag is refused too (put such text in a file), and an alias, a script or
`git commit -n` passes. `git pull` of another branch is not guarded: this repo's `merge.ff = false` makes its merge a
merge commit, which runs the hook.
"""

import re
from collections.abc import Mapping

from scripts.hooks import _hook

SHELLS = frozenset({"Bash", "PowerShell"})
NO_VERIFY = re.compile(r"(?<![\w-])--no-verify(?![\w-])", re.IGNORECASE)
FAST_FORWARD = re.compile(r"(?<![\w-])--ff(?:-only)?(?![\w-])", re.IGNORECASE)


def decide(tool: str, tool_input: Mapping[str, object], _cwd: str) -> _hook.Decision:
    """Return a refusal of a shell command, else None."""
    if tool not in SHELLS:
        return None
    command = _hook.text_field(tool_input, "command")
    if NO_VERIFY.search(command):
        return _hook.Deny("AGENTS.md, Merging: never skip the hooks with --no-verify; fix the failing check instead.")
    if FAST_FORWARD.search(command):
        return _hook.Deny("AGENTS.md, Merging: a fast-forward runs no hook; merge with a plain `git merge BRANCH`.")
    return None


if __name__ == "__main__":
    _hook.run(decide)
