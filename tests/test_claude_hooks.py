"""The Claude Code guard hook (AGENTS.md, "Merging"): `scripts/hooks/`.

The guard reads a tool call and names why it is refused, or nothing. It matches whole words in a command's text, not a
parse of it: a direct act is refused, an alias or a script is not (the rule in AGENTS.md still holds for those).
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.hooks import guard_git

from tests.timing import budget

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "command",
    [
        "git commit --no-verify -m x",
        "git push --no-verify",
        "echo ok\ngit commit --NO-VERIFY -m x",
        "git merge --ff-only main",
        "git merge --ff main",
        "git -C ../wt merge --ff-only main",
        "(git pull --ff-only)",
    ],
)
@budget(load="pure")
def test_the_git_guard_refuses_a_hook_skip_or_a_fast_forward(command):
    assert guard_git.decide("Bash", {"command": command}), f"{command!r} skips the hooks or fast-forwards: refused"


@pytest.mark.parametrize(
    "command",
    [
        "git merge feat/x",
        "git merge --no-ff feat/x",
        "git pull",
        "git commit -m 'skip no-verify talk'",
        "git log --diff-filter=A",
        "python -m pytest -q -n auto",
    ],
)
@budget(load="pure")
def test_the_git_guard_passes_a_plain_merge_and_other_commands(command):
    assert guard_git.decide("Bash", {"command": command}) is None, f"{command!r} is allowed"


@budget(load="pure")
def test_the_git_guard_reads_powershell_and_ignores_other_tools():
    assert guard_git.decide("PowerShell", {"command": "git merge --ff-only main"}), "PowerShell commands are guarded"
    assert guard_git.decide("Read", {"file_path": "--no-verify"}) is None, "only shell tools carry a git command"


def _run(module: str, stdin: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module], input=stdin, capture_output=True, text=True, cwd=ROOT, check=False
    )


@budget(load="subprocess")
def test_a_refusal_is_a_deny_decision_on_stdout_with_exit_0():
    call = {"tool_name": "Bash", "tool_input": {"command": "git commit --no-verify"}}
    done = _run("scripts.hooks.guard_git", json.dumps(call))
    out = json.loads(done.stdout)["hookSpecificOutput"]
    assert done.returncode == 0, "a refusal exits 0: exit 2 is also what a missing script gives"
    assert out["hookEventName"] == "PreToolUse", "the decision names its event"
    assert out["permissionDecision"] == "deny", "a refusal is a deny decision"
    assert "AGENTS.md" in out["permissionDecisionReason"], "the reason names the rule's home"


@budget(load="subprocess")
def test_an_allowed_call_prints_nothing_and_malformed_input_never_denies():
    allowed = _run(
        "scripts.hooks.guard_git", json.dumps({"tool_name": "Bash", "tool_input": {"command": "git status"}})
    )
    assert (allowed.returncode, allowed.stdout) == (0, ""), "an allowed call: exit 0, nothing printed"
    broken = _run("scripts.hooks.guard_git", "not json")
    assert broken.returncode not in {0, 2}, "malformed input fails loudly, with a code that blocks nothing"
    assert broken.stdout == "", "malformed input prints no decision"
