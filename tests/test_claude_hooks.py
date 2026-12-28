"""The Claude Code guard hook (AGENTS.md, "Merging"): `scripts/hooks/`.

The guard reads a tool call and names why it is refused, or nothing. A long flag is refused wherever it stands in the
text; `-n`, the settings and an automatic merge are read from the words of each command.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.hooks import guard_git

from tests.timing import budget

ROOT = Path(__file__).resolve().parent.parent


# Commands that hold a whole flag: the guard refuses each, whatever quotes, here-documents or shells surround it.
FLAG_IN_TEXT = [
    "git commit --no-verify -m x",
    "git push --no-verify",
    "echo ok\ngit commit --NO-VERIFY -m x",
    "git merge --ff-only main",
    "git merge --ff main",
    "git -C ../wt merge --ff-only main",
    "(git pull --ff-only)",
    "`git commit --no-verify -m x`",
    "x=`git merge --ff-only main`",
    'out="$(git merge --ff-only main 2>&1)"; echo "$out"',
    'bash -c "git commit --no-verify -m x"',
    "wsl bash -lc 'git pull --ff-only'",
    "eval 'git merge --ff-only main'",
    "FLAGS=--ff-only; git merge $FLAGS main",
    "git merge ${x:- --ff-only} main",
    "git merge {--ff-only,main}",
    "git config branch.main.mergeOptions --ff",
    'git config alias.m "merge --ff-only"',
    "# don't\ngit commit --no-verify -m x\n# isn't",
    "git commit -F - <<'EOF'\nDon't x\nEOF\ngit merge --ff-only main; echo 'it'",
    'git commit -m "$(cat <<\'EOF\'\nfix: 5" wide\nEOF\n)" --no-verify',
    "git commit -m \"$(cat <<'EOF'\nfix: don't\nEOF\n)\" --no-verify",
    "cat > n.txt <<'EOF'\nit's\nEOF\ngit commit -m \"a\nb\" --no-verify",
    "cat > n.txt <<'EOF'\nit's\nEOF\ngit commit -m \"fix; (a)\" --no-verify",
    "# main hasn't moved\ngit fetch\ngit merge --ff-only origin/main\n# so it's done",
    "git commit -m @'\nfix: x\n'@ --no-verify",
    "git commit -m @'\nfix: don't\n'@ --no-verify",
    "git commit -m 'C:\\x\\' ; git merge --ff-only b",
    "$o = git merge --ff-only main",
    "if ($true) { git merge --ff-only main }",
    "git commit -m 'never use --no-verify'",
    "git commit -m x -- --no-verify",
    "git tag -a v1 -m '--ff'",
    "git grep -n -e --no-verify",
    "git diff | grep --ff",
]


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
@pytest.mark.parametrize("command", FLAG_IN_TEXT)
@budget(load="pure")
def test_a_whole_flag_anywhere_in_the_text_is_refused(command, tool):
    assert guard_git.decide(tool, {"command": command}), f"{command!r} holds a refused flag as a whole word"


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        ("git commit --no-verif -m x", guard_git.SKIP),
        ("git merge --no-veri b", guard_git.SKIP),
        ("git am --no-v x.patch", guard_git.SKIP),
        ("git commit -n", guard_git.SKIP),
        ("git commit -nm x", guard_git.SKIP),
        ("git commit -anm 'a message'", guard_git.SKIP),
        ("git commit -m x -n", guard_git.SKIP),
        ("git commit -m 'x'-n -n", guard_git.SKIP),
        ("git commit --amend --no-edit -n", guard_git.SKIP),
        ("git commit -C HEAD -n", guard_git.SKIP),
        ("git commit -m 'a; b' \\\n  -n", guard_git.SKIP),
        ('git commit -m "it\'s" && git commit -m "it\'s" -n', guard_git.SKIP),
        ("git -C ../wt -c user.name=x commit -n", guard_git.SKIP),
        ("git am -n x.patch", guard_git.SKIP),
        ("git am -m -n x.patch", guard_git.SKIP),
        ("(cd x && git commit -n)", guard_git.SKIP),
        ("out=$(git commit -n)", guard_git.SKIP),
        ("'C:\\Program Files\\Git\\bin\\git.exe' commit -n", guard_git.SKIP),
        ("git merge --ff-o main", guard_git.NO_HOOK),
        ("git -c merge.ff=true merge b", guard_git.SETTING),
        ("git -c merge.ff merge b", guard_git.SETTING),
        ("git -c core.hooksPath=/dev/null commit -m x", guard_git.SETTING),
        ("git -c CORE.HOOKSPATH= commit -m x", guard_git.SETTING),
        ("git config core.hooksPath x", guard_git.SETTING),
        ("git config --local core.hooksPath 'x y'", guard_git.SETTING),
        ("git config --replace-all core.hooksPath x", guard_git.SETTING),
        ("git config set core.hooksPath x", guard_git.SETTING),
        ("git config set --all core.hooksPath x --comment --get", guard_git.SETTING),
        ('git config core.hooksPath "$(git rev-parse --show-toplevel)/.githooks"', guard_git.SETTING),
        ("git config core.hooksPath get", guard_git.SETTING),
        ("git config core.hooksPath list", guard_git.SETTING),
        ("git config core.hooksPath -- /dev/null", guard_git.SETTING),
        ("git config --unset core.hooksPath", guard_git.SETTING),
        ("git config unset core.hooksPath", guard_git.SETTING),
        ("git config --remove-section core", guard_git.SETTING),
        ("git config --local remove-section merge", guard_git.SETTING),
        ("git config merge.ff only", guard_git.SETTING),
        ("git --attr-source HEAD config merge.ff only", guard_git.SETTING),
        ("git --attr-source HEAD commit -n", guard_git.SKIP),
        ("gh pr merge 5 --auto --merge", guard_git.AUTO),
        ("gh -R o/r pr merge 5 --auto=true", guard_git.AUTO),
    ],
)
@budget(load="pure")
def test_the_git_guard_refuses_what_skips_the_hooks_or_the_checks(command, reason):
    assert guard_git.decide("Bash", {"command": command}) == reason, f"{command!r} is refused, for its own reason"


@pytest.mark.parametrize(
    "command",
    [
        "git merge feat/x",
        "git merge --no-ff feat/x",
        "git merge -n feat/x",
        "git push -n",
        "git revert -n HEAD",
        "git cherry-pick -n x",
        "git pull",
        "git log -n 5",
        "git log --diff-filter=A",
        "git show --stat -n 3",
        "git commit -m x && git log -n 5",
        'git commit -m "x" | tail -n 3',
        "git commit -m x 2>&1 | head -n3",
        "git commit -uno -m x",
        "git commit -mn",
        "git commit -m '-n is refused'",
        "git commit -qm 'skip -n and no-verify talk'",
        "git commit -m x -- -n",
        "git commit --no-verbose -m x",
        'git commit -m "$(cat <<\'EOF\'\nAdd "pytest -n auto" support\nEOF\n)"',
        'git commit -m "$(cat <<\'EOF\'\nCatch "git commit -n" in the guard\nEOF\n)"',
        'git commit -m "$(cat <<\'EOF\'\nCatch "a git commit -n here" in it\nEOF\n)"',
        'git commit -m "$(cat <<\'EOF\'\nfix: "head -n 5" and it\'s 5" wide\nEOF\n)"',
        'git commit -m "$(cat <<\'EOF\'\nfix: 5" wide\nEOF\n)" && git log -n 5',
        "git -c core.hooksPath=.githooks commit -m x",
        "git -c merge.ff=false merge b",
        "git config core.hooksPath",
        "git config merge.ff",
        "git config core.hooksPath 2>/dev/null",
        "git config --get core.hooksPath x",
        "git config --show-origin --get-all core.hooksPath",
        "git config --default x --get core.hooksPath",
        "git config --type=path core.hooksPath",
        "git config get core.hooksPath",
        "git config --get core.hooksPath || git config core.hooksPath .githooks",
        "git config --local --get core.hooksPath '^/'",
        "git config --null --get-regexp core.hooksPath x",
        "git config --get-urlmatch core.hooksPath x",
        'git commit -m "$(cat <<\'EOF\'\nRefuse "a gh pr merge 5 --auto call" too\nEOF\n)"',
        'git commit -m "$(cat <<\'EOF\'\nRefuse "the git config core.hooksPath x form"\nEOF\n)"',
        'gh pr create --body "$(cat <<\'EOF\'\nRefuse "a gh pr merge 5 --auto call" too\nEOF\n)"',
        "git config --unset user.name",
        "git config user.name x",
        "gh pr merge 5 --merge --match-head-commit abc",
        "gh pr merge 5 --disable-auto",
        "python -m pytest -q -n auto",
    ],
)
@budget(load="pure")
def test_the_git_guard_passes_other_commands(command):
    assert guard_git.decide("Bash", {"command": command}) is None, f"{command!r} is allowed"


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m x -n; echo it's",
        'bash -c "git commit -n"',
        "`git commit -n`",
        "git commit 2>&1 -n",
        "echo don't; git commit -n; echo isn't",
        "{git commit -n}",
        "git commit -m $(date) -n",
        'gh pr merge 5 --body "$(cat x)" --auto',
        'git commit -m "a\nb" -n',
        "git am -mn x.patch",
        "git commit --no-\\\nverify -m x",
        "git config --rename-section core x",
    ],
)
@budget(load="pure")
def test_what_the_docstring_says_passes_does(command):
    assert guard_git.decide("Bash", {"command": command}) is None, f"{command!r} is a stated limit"


@pytest.mark.parametrize(
    "command",
    [
        "& 'C:\\Git\\git.exe' commit `\n -n",
        "Set-Location C:\\x\\\ngit commit -n",
        "git commit -m 'it''s' -n",
        "if ($x) { git commit -n }",
    ],
)
@budget(load="pure")
def test_the_git_guard_reads_powershell(command):
    assert guard_git.decide("PowerShell", {"command": command}), "PowerShell's escape is the backtick, not `\\`"


@pytest.mark.parametrize(
    "command",
    [
        "git config core.hooksPath *>$null",
        "if ($x) { git config core.hooksPath }",
        "if ($x) { git config core.hooksPath } else { git log -n 5 }",
        "git diff HEAD@{1} -- x",
    ],
)
@budget(load="pure")
def test_the_git_guard_passes_a_powershell_read(command):
    assert guard_git.decide("PowerShell", {"command": command}) is None, f"{command!r} changes no setting"


@pytest.mark.parametrize("reason", [guard_git.SKIP, guard_git.NO_HOOK, guard_git.SETTING, guard_git.AUTO])
@budget(load="pure")
def test_every_reason_says_where_a_text_goes(reason):
    assert reason.endswith(guard_git.IN_FILE), "a text that only names the command has a way through"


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
