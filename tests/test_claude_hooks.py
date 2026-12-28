"""The Claude Code guard hook (AGENTS.md, "Merging"): `scripts/hooks/`.

The guard reads a tool call and names why it is refused, or nothing. It reads the words of each command in the text: a
direct act is refused, an alias or a script is not (the rule in AGENTS.md still holds for those).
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
        "git commit --no-verif -m x",
        "git merge --no-veri b",
        "git commit -n",
        "git commit -nm x",
        "git commit -anm 'a message'",
        "git commit -m x -n",
        "git commit -m 'a; b' \\\n  -n",
        "git -C ../wt -c user.name=x commit -n",
        "git am -n x.patch",
        "(cd x && git commit -n)",
        "git commit 2>&1 -n | tail -1",
        "'C:\\Program Files\\Git\\bin\\git.exe' commit -n",
    ],
)
@budget(load="pure")
def test_the_git_guard_refuses_a_hook_skip(command):
    assert guard_git.decide("Bash", {"command": command}) == guard_git.SKIP, f"{command!r} skips the hooks: refused"


@pytest.mark.parametrize(
    "command",
    [
        "git merge --ff-only main",
        "git merge --ff main",
        "git merge --ff-o main",
        "git -C ../wt merge --ff-only main",
        "(git pull --ff-only)",
    ],
)
@budget(load="pure")
def test_the_git_guard_refuses_a_fast_forward(command):
    assert guard_git.decide("Bash", {"command": command}) == guard_git.FAST_FORWARD, f"{command!r} runs no hook"


@pytest.mark.parametrize(
    "command",
    [
        "git -c merge.ff=true merge b",
        "git -c merge.ff=only merge b",
        "git -c merge.ff merge b",
        "git -c core.hooksPath=/dev/null commit -m x",
        "git -c CORE.HOOKSPATH= commit -m x",
        "git config core.hooksPath x",
        "git config --local core.hooksPath 'x y'",
        "git config set core.hooksPath x",
        "git config --unset core.hooksPath",
        "git config unset core.hooksPath",
        "git config merge.ff only",
    ],
)
@budget(load="pure")
def test_the_git_guard_refuses_a_setting_that_turns_the_hooks_off(command):
    assert guard_git.decide("Bash", {"command": command}) == guard_git.SETTING, f"{command!r} is refused"


@pytest.mark.parametrize("command", ["gh pr merge 5 --auto --merge", "gh pr merge --auto=true 5"])
@budget(load="pure")
def test_the_git_guard_refuses_an_automatic_merge(command):
    assert guard_git.decide("Bash", {"command": command}) == guard_git.AUTO, f"{command!r} waits for no check"


@pytest.mark.parametrize(
    "command",
    [
        "git merge feat/x",
        "git merge --no-ff feat/x",
        "git merge -n feat/x",
        "git push -n",
        "git pull",
        "git log -n 5",
        "git log --diff-filter=A",
        "git commit -m x && git log -n 5",
        "git commit -uno -m x",
        "git commit -mn",
        "git commit -m '-n is refused'",
        "git commit -m 'never use --no-verify or --ff' -m \"it's -n\"",
        "git commit -m x -- -n",
        "git commit --no-verbose -m x",
        'echo "never use git commit --no-verify"',
        "git grep -n -e --no-verify",
        "git -c core.hooksPath=.githooks commit -m x",
        "git -c merge.ff=false merge b",
        "git config core.hooksPath",
        "git config core.hooksPath 2>/dev/null",
        "git config --show-origin --get-all core.hooksPath",
        "git config get core.hooksPath",
        "git config core.hooksPath .githooks",
        "git config user.name x",
        "gh pr merge 5 --merge --match-head-commit abc",
        "gh pr merge 5 --disable-auto",
        "python -m pytest -q -n auto",
    ],
)
@budget(load="pure")
def test_the_git_guard_passes_other_commands(command):
    assert guard_git.decide("Bash", {"command": command}) is None, f"{command!r} is allowed"


@budget(load="pure")
def test_a_command_with_an_open_quote_is_read_without_quotes():
    text = "cat <<EOF\nit's\nEOF\ngit commit "
    assert guard_git.decide("Bash", {"command": text + "-n"}) == guard_git.SKIP, "a direct act is still refused"
    assert guard_git.decide("Bash", {"command": text + "-m x"}) is None, "a plain commit passes"


@pytest.mark.parametrize(
    "command",
    [
        "git merge --ff-only main",
        "& 'C:\\Git\\git.exe' commit `\n -n",
        "Set-Location C:\\x\\\ngit commit -n",
    ],
)
@budget(load="pure")
def test_the_git_guard_reads_powershell(command):
    assert guard_git.decide("PowerShell", {"command": command}), "PowerShell's escape is the backtick, not `\\`"


@budget(load="pure")
def test_the_git_guard_ignores_other_tools():
    call = {"file_path": "x", "command": "git commit --no-verify"}
    assert guard_git.decide("Read", call) is None, "only shell tools carry a git command"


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
