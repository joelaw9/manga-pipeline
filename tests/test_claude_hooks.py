"""The Claude Code guard hooks (AGENTS.md, "Merging" and "Known gotchas"): `scripts/hooks/`.

Each guard reads a tool call and names why it is refused, or nothing. They match whole words in a command's text, not a
parse of it: a direct act is refused, an alias or a script is not (the rule in AGENTS.md still holds for those).
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.hooks import guard_config, guard_git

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
    assert guard_git.decide("Bash", {"command": command}, "."), f"{command!r} skips the hooks or fast-forwards: refused"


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
    assert guard_git.decide("PowerShell", {"command": "git merge --ff-only main"}, "."), (
        "PowerShell commands are guarded"
    )
    assert guard_git.decide("Read", {"file_path": "--no-verify"}, ".") is None, "only shell tools carry a git command"


@pytest.mark.parametrize(
    ("tool", "tool_input"),
    [
        ("Read", {"file_path": "F:\\Programming\\vibeshit\\manga-pipeline\\config.yaml"}),
        ("Read", {"file_path": "/repo/CONFIG.YAML"}),
        ("Read", {"file_path": "C:\\repo\\config.yaml."}),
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
    assert guard_config.decide(tool, tool_input, "."), f"{tool} {tool_input} reads config.yaml: refused"


@pytest.mark.parametrize(
    ("tool", "tool_input"),
    [
        ("Read", {"file_path": "config.yaml.example"}),
        ("Read", {"file_path": "tests/test_config.yaml"}),
        ("Grep", {"pattern": "config.yaml", "path": "manga_pipeline"}),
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
    ("tool_input", "refused"),
    [
        ({"pattern": "token"}, True),
        ({"pattern": "token", "path": "."}, True),
        ({"pattern": "token", "glob": "*.yaml"}, True),
        ({"pattern": "token", "glob": "**/*.YAML"}, True),
        ({"pattern": "token", "type": "yaml"}, True),
        ({"pattern": "token", "glob": "*.py"}, False),
        ({"pattern": "token", "type": "py"}, False),
        ({"pattern": "token", "path": "sub"}, False),
        ({"pattern": "token", "glob": "*.py,*.yaml"}, True),
        ({"pattern": "token", "glob": "*.py *.yaml"}, True),
        ({"pattern": "token", "glob": "*.{py,yaml}"}, True),
        ({"pattern": "token", "glob": "!*.py"}, True),
        ({"pattern": "token", "glob": "*.{py,md}"}, False),
        ({"pattern": "token", "glob": "*.py,*.md"}, False),
        ({"pattern": "token", "path": "deep"}, True),
    ],
)
@budget(load="fs")
def test_a_grep_of_a_folder_holding_the_config_is_refused_unless_it_leaves_yaml_out(
    tool_input, refused, tmp_path, monkeypatch
):
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    (tmp_path / "config.yaml").write_text("key: secret\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "deep" / "import").mkdir(parents=True)
    (tmp_path / "deep" / "import" / "config.yaml").write_text("key: secret\n", encoding="utf-8")
    got = guard_config.decide("Grep", tool_input, str(tmp_path)) is not None
    assert got == refused, f"Grep {tool_input} in a folder holding config.yaml: refused={refused}"


@budget(load="fs")
def test_a_grep_of_an_ancestor_of_the_project_is_refused(tmp_path, monkeypatch):
    project = tmp_path / "repo"
    project.mkdir()
    (project / "config.yaml").write_text("key: secret\n", encoding="utf-8")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(project))
    assert guard_config.decide("Grep", {"pattern": "x", "path": str(tmp_path)}, str(project)), (
        "a search above the project folder reaches its config.yaml: refused"
    )


@pytest.mark.skipif(sys.platform != "win32", reason="Git Bash paths are a Windows form")
@budget(load="fs")
def test_a_git_bash_path_is_read_as_its_windows_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    (tmp_path / "config.yaml").write_text("key: secret\n", encoding="utf-8")
    drive, rest = tmp_path.as_posix().split(":", 1)
    assert guard_config.decide("Grep", {"pattern": "x", "path": f"/{drive.lower()}{rest}"}, str(tmp_path)), (
        "a /c/... path names the same folder as C:/...: refused"
    )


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
