"""The Claude Code guard hooks (AGENTS.md, "Merging" and "Known gotchas"): `scripts/hooks/`.

Each guard reads a tool call and refuses it, rewrites it, or lets it run. They match whole words in a command's text,
not a parse of it: a direct act is refused, an alias or a script is not (the rule in AGENTS.md still holds for those).
"""

import fnmatch
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.hooks import _hook, guard_config, guard_git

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
    got = guard_git.decide("Bash", {"command": command}, ".")
    assert isinstance(got, _hook.Deny), f"{command!r} skips the hooks or fast-forwards: refused"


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
    assert guard_git.decide("Bash", {"command": command}, ".") is None, f"{command!r} is allowed"


@budget(load="pure")
def test_the_git_guard_reads_powershell_and_ignores_other_tools():
    got = guard_git.decide("PowerShell", {"command": "git merge --ff-only main"}, ".")
    assert isinstance(got, _hook.Deny), "PowerShell commands are guarded"
    assert guard_git.decide("Read", {"file_path": "--no-verify"}, ".") is None, "only shell tools carry a git command"


@pytest.mark.parametrize(
    ("tool", "tool_input"),
    [
        ("Read", {"file_path": "F:\\Programming\\vibeshit\\manga-pipeline\\config.yaml"}),
        ("Read", {"file_path": "/repo/CONFIG.YAML"}),
        ("Read", {"file_path": "C:\\repo\\config.yaml."}),
        ("Read", {"file_path": "C:\\repo\\config.yaml::$DATA"}),
        ("Read", {"file_path": "repo/config.yaml/."}),
        ("Grep", {"pattern": "token", "path": "config.yaml"}),
        ("Grep", {"pattern": "token", "glob": "config.yaml"}),
        ("Bash", {"command": "cat config.yaml"}),
        ("Bash", {"command": "diff config.yaml config.yaml.example"}),
        ("PowerShell", {"command": "Get-Content .\\config.yaml"}),
        ("PowerShell", {"command": "Copy-Item F:\\x\\Config.yaml bak.yaml"}),
        ("Bash", {"command": "cd /repo\ncat ./config.yaml"}),
    ],
)
@budget(load="pure")
def test_the_config_guard_refuses_a_read_of_the_live_config(tool, tool_input, monkeypatch):
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    got = guard_config.decide(tool, tool_input, ".")
    assert isinstance(got, _hook.Deny), f"{tool} {tool_input} reads config.yaml: refused"


@pytest.mark.parametrize(
    ("tool", "tool_input"),
    [
        ("Read", {"file_path": "config.yaml.example"}),
        ("Read", {"file_path": "tests/test_config.yaml"}),
        ("Bash", {"command": "python -m pytest -q tests/test_config.py"}),
        ("Bash", {"command": "cat config.yaml.example"}),
        ("Bash", {"command": "cat tests/test_config.yaml"}),
        ("Edit", {"file_path": "config.yaml"}),
    ],
)
@budget(load="pure")
def test_the_config_guard_passes_other_files(tool, tool_input, monkeypatch):
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    assert guard_config.decide(tool, tool_input, ".") is None, f"{tool} {tool_input} does not read config.yaml"


@pytest.mark.parametrize(
    "tool_input",
    [
        {"pattern": "token"},
        {"pattern": "token", "path": "."},
        {"pattern": "token", "path": "sub"},
        {"pattern": "token", "glob": "*.yaml"},
        {"pattern": "token", "glob": "*.py"},
        {"pattern": "token", "glob": "{config,settings}.{yaml,yml}"},
        {"pattern": "token", "glob": "!config.yaml"},
        {"pattern": "token", "type": "all"},
    ],
)
@budget(load="fs")
def test_a_grep_in_the_project_runs_allowed_with_the_config_left_out(tool_input, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    (tmp_path / "sub").mkdir()
    got = guard_config.decide("Grep", tool_input, str(tmp_path))
    glob = str(tool_input.get("glob", ""))
    want = {**tool_input, "glob": f"{glob} {guard_config.LEAVE_OUT}".strip()}
    assert isinstance(got, _hook.Rewrite), f"Grep {tool_input}: rewritten, whatever its glob or type"
    assert not got.ask, "a Grep in the project is allowed, as it is without the hook"
    assert got.tool_input == want, "the rewrite keeps every field and adds the exclusion last, where it wins"


@pytest.mark.parametrize("name", ["config.yaml", "Config.YAML", "CONFIG.yaml"])
@budget(load="pure")
def test_the_exclusion_matches_the_name_in_any_case_and_nothing_else(name):
    pattern = guard_config.LEAVE_OUT.removeprefix("!")
    assert guard_config.LEAVE_OUT.startswith("!"), "a negative glob"
    assert fnmatch.fnmatchcase(name, pattern), f"ripgrep's glob is case-sensitive: {name} must match"
    assert not fnmatch.fnmatchcase("config.yaml.example", pattern), "the example config stays searchable"
    assert not set(",{} \t\n") & set(guard_config.LEAVE_OUT), "1 glob piece: the Grep tool splits on these"


@pytest.mark.parametrize(
    "tool_input",
    [
        {"pattern": "x", "glob": "config.yaml"},
        {"pattern": "x", "glob": "*.py,**/CONFIG.yaml"},
        {"pattern": "x", "path": "sub/config.yaml"},
        {"pattern": "x", "path": "config.yaml/."},
        {"pattern": "x", "path": "config.yaml::$DATA"},
    ],
)
@budget(load="pure")
def test_a_grep_naming_the_config_is_refused(tool_input, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    got = guard_config.decide("Grep", tool_input, str(tmp_path))
    assert isinstance(got, _hook.Deny), f"Grep {tool_input} names config.yaml: refused"


@budget(load="fs")
def test_a_grep_of_a_home_path_is_outside_the_project(tmp_path, monkeypatch):
    project, home = tmp_path / "repo", tmp_path / "home"
    project.mkdir()
    home.mkdir()
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(project))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    got = guard_config.decide("Grep", {"pattern": "x", "path": "~"}, str(project))
    assert isinstance(got, _hook.Rewrite), "a rewrite"
    assert got.ask, "~ is the home folder, not a folder named ~ in the project: it asks"


@pytest.mark.parametrize("where", ["other", "."])
@budget(load="fs")
def test_a_grep_outside_the_project_asks_with_the_config_left_out(where, tmp_path, monkeypatch):
    project = tmp_path / "repo"
    (tmp_path / "other").mkdir()
    project.mkdir()
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(project))
    got = guard_config.decide("Grep", {"pattern": "x", "path": str(tmp_path / where)}, str(project))
    assert isinstance(got, _hook.Rewrite), "a Grep outside the project gets the exclusion too"
    assert got.ask, "a rewrite never approves a call the permission system would have asked about"


@pytest.mark.parametrize("value", [None, ""])
@budget(load="pure")
def test_a_grep_with_no_project_folder_set_fails_loudly(value, monkeypatch):
    if value is None:
        monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    else:
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", value)
    with pytest.raises(KeyError):
        guard_config.decide("Grep", {"pattern": "x"}, ".")


@pytest.mark.skipif(sys.platform != "win32", reason="Git Bash paths are a Windows form")
@budget(load="fs")
def test_a_git_bash_path_is_read_as_its_windows_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    drive, rest = tmp_path.as_posix().split(":", 1)
    got = guard_config.decide("Grep", {"pattern": "x", "path": f"/{drive.lower()}{rest}"}, str(tmp_path))
    assert isinstance(got, _hook.Rewrite), "a rewrite"
    assert not got.ask, "a /c/... path names the same folder as C:/...: inside the project"


def _run(module: str, stdin: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module], input=stdin, capture_output=True, text=True, cwd=ROOT, check=False
    )


@budget(load="subprocess")
def test_a_refusal_is_a_deny_decision_on_stdout_with_exit_0():
    call = {"tool_name": "Bash", "tool_input": {"command": "git commit --no-verify"}, "cwd": "."}
    done = _run("scripts.hooks.guard_git", json.dumps(call))
    out = json.loads(done.stdout)["hookSpecificOutput"]
    assert done.returncode == 0, "a refusal exits 0: exit 2 is also what a missing script gives"
    assert out["hookEventName"] == "PreToolUse", "the decision names its event"
    assert out["permissionDecision"] == "deny", "a refusal is a deny decision"
    assert "AGENTS.md" in out["permissionDecisionReason"], "the reason names the rule's home"


@budget(load="subprocess")
def test_an_allowed_call_prints_nothing_and_malformed_input_never_denies():
    allowed = _run(
        "scripts.hooks.guard_config", json.dumps({"tool_name": "Read", "tool_input": {"file_path": "x.py"}, "cwd": "."})
    )
    assert (allowed.returncode, allowed.stdout) == (0, ""), "an allowed call: exit 0, nothing printed"
    broken = _run("scripts.hooks.guard_config", "not json")
    assert broken.returncode not in {0, 2}, "malformed input fails loudly, with a code that blocks nothing"
    assert broken.stdout == "", "malformed input prints no decision"


@pytest.mark.parametrize(("ask", "permission"), [(False, "allow"), (True, "ask")])
@budget(load="pure")
def test_a_rewrite_is_an_allow_or_ask_decision_carrying_the_whole_new_input(ask, permission):
    decision = _hook.Rewrite({"pattern": "x", "glob": "!a"}, "AGENTS.md: why", ask=ask)
    out = json.loads(_hook.output(decision))["hookSpecificOutput"]
    assert out["hookEventName"] == "PreToolUse", "the decision names its event"
    assert out["permissionDecision"] == permission, "updatedInput takes effect with an allow or ask decision"
    assert out["updatedInput"] == {"pattern": "x", "glob": "!a"}, "updatedInput replaces the whole input"
    assert "AGENTS.md" in out["permissionDecisionReason"], "the reason names the rule's home"
