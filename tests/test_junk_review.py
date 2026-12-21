"""`junk review` with a fake claude (SPEC "Junk decisions", review; "CLI" exit codes).

What Claude's process gets, when Claude is started at all, and how reviews are counted.
"""

import copy
import json
import os
import shlex
import shutil
import signal
import sys
import time
from contextlib import closing, suppress
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pytest
import yaml

from manga_pipeline import cli, config, db, fleet, intake, logs, preflight, process
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.junk import groups, ocr, review, review_run
from manga_pipeline.metadata import sources

from tests import base_cfg
from tests.builders import config_file, one, problem_text, run_part
from tests.test_junk_cut import PANELS, candidate_for, oracle, panel_strip, real_head, sheets_of
from tests.test_junk_stage import KEYWORD_TEXT, Site
from tests.timing import budget
from tests.world import World, cbz

FAKE = Path(__file__).with_name("fake_claude.py")


def fake_claude(folder, cfg, actions, exit_code=0, reply=None):
    """Write a claude executable in `folder` running fake_claude.py with this plan; return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(FAKE, folder / "fake_claude.py")
    plan = {
        "dump": str(folder / "dump"),
        "scratch": str(config.abs_path(cfg["paths"]["scratch"])),
        "actions": actions,
        "exit": exit_code,
        "reply": {"is_error": False, "num_turns": 3, "permission_denials": []} if reply is None else reply,
    }
    (folder / "plan.json").write_bytes(json.dumps(plan).encode())
    if os.name == "nt":
        exe = folder / "claude.cmd"
        exe.write_bytes(f'@"{sys.executable}" "{folder / "fake_claude.py"}" %*\r\n'.encode())
    else:
        exe = folder / "claude"
        exe.write_bytes(f'#!/bin/sh\nexec "{sys.executable}" "{folder / "fake_claude.py"}" "$@"\n'.encode())
        exe.chmod(0o755)
    return exe


def dumps(folder, what):
    return [json.loads(p.read_bytes()) for p in sorted((folder / "dump").glob(f"{what}-*.json"))]


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path)
    monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: w.suwayomi)
    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: w.kavita)
    monkeypatch.setattr(sources, "new_sources", lambda: w.sources)
    w.kavita_series("Alpha")
    manga = w.manga("Alpha")
    w.download(manga, "Chapter 2", data=cbz(credit=True))
    run_part(w.cfg, intake)
    run_part(w.cfg, process)
    return w


def review_cmd(tmp_path, cfg: config.Config, exe):
    cfg = {**cfg, "junk": {**cfg["junk"], "claude_path": str(exe)}}
    path = config_file(tmp_path, cfg)
    return cli.main(["--config", str(path), "junk", "review"]), cfg


def candidate_rows(cfg):
    with closing(db.connect(cfg)) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM junk_candidate")]


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_claude_gets_no_pipeline_variable_and_no_api_key_and_its_commands_work(world, tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PIPELINE_LOGGING_LEVEL", "INFO")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    exe = fake_claude(tmp_path / "claude", world.cfg, ["list", "decide:keep"])
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0
    (env,) = dumps(tmp_path / "claude", "env")
    assert not [k for k in env if k.upper().startswith("MANGA_PIPELINE_")], "no MANGA_PIPELINE_ variable reaches Claude"
    assert "ANTHROPIC_API_KEY" not in env, "no API key reaches Claude"
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == world.cfg["junk"]["claude_token"], "the token from the config"
    (log,) = dumps(tmp_path / "claude", "log")
    assert log[0][1] == 0, "Claude's junk list runs on the secret-free config"
    assert len(log[0][2]) == 1, "Claude's junk list runs on the secret-free config"
    assert log[1][1] == 0, "Claude's junk decide records its verdict"
    with closing(db.connect(cfg)) as conn:
        assert [tuple(r) for r in conn.execute("SELECT decider, verdict FROM junk_decision")] == [("claude", "keep")]
    assert not (config.abs_path(cfg["paths"]["scratch"]) / "junk-review").exists(), "the config copy is deleted"


@budget(load="pure")
def test_claudes_environment_needs_the_token():
    """A run without junk.claude_token (preflight refuses one) fails before Claude starts: it could not log in."""
    with pytest.raises(review_run.ReviewError, match="claude_token"):
        review_run.child_env(None, "r1", {})
    assert review_run.child_env("t", "r1", {})["CLAUDE_CODE_OAUTH_TOKEN"] == "t", "the token is passed on"  # noqa: S105  # a fake test token


@budget(load="pure")
def test_the_command_line_needs_an_executable_claude(tmp_path):
    """A junk.claude_path that is no executable (preflight refuses one) fails before Claude starts."""
    cfg: config.Config = {**base_cfg(), "junk": {**base_cfg()["junk"], "claude_path": str(tmp_path / "none")}}
    with pytest.raises(review_run.ReviewError, match="no executable"):
        review_run.command(cfg, "junk")


@budget(load="pure")
def test_the_child_config_holds_no_secret_and_absolute_paths(world):
    """T6: child_config scrubs all 4 explicit secrets and absolutizes relative logging/paths entries."""
    cfg = copy.deepcopy(world.cfg)
    for section, key, val in (
        ("database", "password", "dummy"),
        ("kavita", "api_key", "dummy"),
        ("notify", "discord_webhook", "https://discord.invalid/api/webhooks/1/x"),
        ("junk", "claude_token", "dummy"),
    ):
        cfg[section][key] = val
    cfg["logging"]["dir"] = "state/logs"
    cfg["paths"]["candidates"] = "share/candidates"
    child = review_run.child_config(cfg)
    assert child["kavita"]["api_key"] is None, "secrets are null"
    assert child["junk"]["claude_token"] is None, "secrets are null"
    assert child["database"]["password"] is None, "the database password is a secret too"
    assert child["notify"]["discord_webhook"] is None, "the discord webhook is a secret too"
    assert child["logging"]["dir"] == str(config.ROOT / "state/logs")
    assert child["paths"]["candidates"] == str(config.ROOT / "share/candidates")


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_review_runs_with_bad_manifest(world, tmp_path, caplog):
    cfg: Any = {**world.cfg, "junk": {**world.cfg["junk"], "ml_model": "clip_missing"}}  # no such bundle
    with closing(db.connect(cfg)) as conn:
        fleet.store(conn, cfg)  # junk.ml_model is a shared setting: as state version --yes after setting it
    exe = fake_claude(tmp_path / "claude", cfg, ["list", "decide:keep"])
    code, cfg = review_cmd(tmp_path, cfg, exe)
    assert code == 0, "a bad ML bundle only warns in a review"
    assert "ML embedding sync skipped" in caplog.text
    with closing(db.connect(cfg)) as conn:
        assert [tuple(r) for r in conn.execute("SELECT decider, verdict FROM junk_decision")] == [("claude", "keep")]


@budget(load="subprocess", seconds=20)
def test_nothing_listable_starts_no_claude(world, tmp_path):
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE junk_candidate SET verdict = 'unsure'")
    exe = fake_claude(tmp_path / "claude", world.cfg, ["list"])
    assert review_cmd(tmp_path, world.cfg, exe)[0] == 0
    assert dumps(tmp_path / "claude", "argv") == [], "only unsure (or stuck) candidates: Claude is not started"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_a_crash_before_list_counts_nothing_and_exits_1(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, ["crash"], exit_code=3, reply=None)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 1, "a failed Claude run exits 1"
    assert [r["reviews"] for r in candidate_rows(cfg)] == [0], "a review that never listed the candidate counts nothing"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_2_lists_in_1_review_count_once_and_the_limit_stops_listing(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, ["list", "list"])
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0
    assert [(r["reviews"], r["review_open"]) for r in candidate_rows(cfg)] == [(1, 0)], "counted once, when it ended"
    review_cmd(tmp_path, world.cfg, exe)
    assert [r["reviews"] for r in candidate_rows(cfg)] == [2], "a second review counts again"
    assert review_cmd(tmp_path, world.cfg, exe)[0] == 0
    assert len(dumps(tmp_path / "claude", "argv")) == 2, "past the review limit, Claude is not started again"
    with closing(db.connect(cfg)) as conn:
        assert review.listable(conn, cfg) == [], "a stuck candidate is never listed"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_an_error_result_exits_1_and_records_no_success(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, ["list"], reply={"is_error": True, "subtype": "error_auth"})
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 1
    with closing(db.connect(cfg)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())
    assert meta["junk-review.last_result"].startswith("error")
    assert "peak" in meta["junk-review.last_result"], "an error result names the usage reached too"
    assert "junk-review.last_success" not in meta


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_a_review_with_a_refused_call_is_an_error_and_still_counts(world, tmp_path):
    """A refused call (a chained command) fails the review; it still counts, so review_limit stops a loop."""
    refused = {"tool_name": "Bash", "tool_input": {"command": 'C="junk decide"; $C 1 junk; $C 2 keep'}}
    reply = {"is_error": False, "num_turns": 3, "permission_denials": [refused]}
    exe = fake_claude(tmp_path / "claude", world.cfg, ["list"], reply=reply)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 1, "a refused call fails the review"
    assert [(r["reviews"], r["review_open"]) for r in candidate_rows(cfg)] == [(1, 0)], "counted, as every review"
    with closing(db.connect(cfg)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())
    assert meta["junk-review.last_result"].startswith("error: claude was refused 1 tool call(s)"), meta
    assert "junk-review.last_success" not in meta


@budget(load="pure")
def test_the_prompt_asks_for_1_whole_command_per_call():
    text = review_run.PROMPT.read_text(encoding="utf-8")
    assert "1 command per Bash call" in text, "a chained or variable-built command is refused"
    assert "no `;`, `&&`, `||` or `|`" in text, text


@budget(load="subprocess", seconds=20)
def test_a_review_removes_every_sheets_folder(world, tmp_path):
    stale = config.abs_path(world.cfg["paths"]["candidates"]) / f"{groups.FOLDER_PREFIX}old"
    stale.mkdir(parents=True)
    exe = fake_claude(tmp_path / "claude", world.cfg, ["list"])
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0
    left = list(config.abs_path(cfg["paths"]["candidates"]).glob(f"{groups.FOLDER_PREFIX}*"))
    assert left == [], "a killed review's sheets go"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_a_run_cut_short_records_the_contexts_it_reached(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, ["call:500", "list", "call:700", "crash"], exit_code=3)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 1
    with closing(db.connect(cfg)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())
    assert meta["junk-review.last_result"] == "error: claude exited 3; start 500, peak 700, reads 0, shown 0", (
        "a run with no result still records the first call's context and the largest"
    )


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_the_review_result_records_turns_seconds_tokens_start_and_peak(world, tmp_path):
    reply = {
        "is_error": False,
        "num_turns": 3,
        "duration_ms": 4500,
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 900, "output_tokens": 5},
        "modelUsage": {"claude": {"contextWindow": 1000000}},
    }
    exe = fake_claude(tmp_path / "claude", world.cfg, ["call:500", "list", "call:700", "call:650"], reply=reply)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0
    with closing(db.connect(cfg)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())
    assert meta["junk-review.last_result"] == (
        "ok: 3 turn(s), 4 s, 915 tokens, start 500, peak 700 of 1000000, reads 0, shown 0"
    ), "the result names turns, seconds, tokens, the first call's context and the largest (each message once)"


def review_log(cfg):
    return (config.abs_path(cfg["logging"]["dir"]) / "junk-review.log").read_bytes().decode("utf-8")


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_the_review_counts_images_read_candidates_shown_and_unsure_verdicts(world, tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PIPELINE_LOGGING_LEVEL", "INFO")
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):  # an earlier review's unsure mark
        conn.execute(
            """INSERT INTO junk_candidate (series_key, kind, key, reason, folder, review_id, verdict, created_at)
            SELECT series_key, kind, %s, reason, folder || 'x', 'earlier', 'unsure', created_at
            FROM junk_candidate""",
            (f"{'00' * 3168}|1.4",),
        )
    actions = ["list", "read:a/unit.png,a/context.png", "read:b/unit.png", "read:a/info.json", "show", "decide:unsure"]
    exe = fake_claude(tmp_path / "claude", world.cfg, actions)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0
    with closing(db.connect(cfg)) as conn:
        result = one(conn, "SELECT value FROM meta WHERE key = 'junk-review.last_result'")
    assert result.endswith(", reads 3, shown 1"), (
        "each image read counts once (each line is printed twice), 2 in 1 message included; a file that is no image"
        " does not; the candidate a show call named counts,"
        " another junk command (the list) does not"
    )
    assert "1 candidate(s) reviewed, 1 unsure" in review_log(cfg), (
        "the log line counts this review's unsure verdicts, not an earlier review's"
    )


@budget()
def test_the_review_counts_each_candidate_its_show_calls_named_once():
    prefix = review_run.join_command(["python", "-m", "manga_pipeline.cli", "--config", "C:/x/r.yaml", "junk"])

    def bash(n, command) -> review_run.ClaudeReply:
        return {
            "type": "assistant",
            "message": {
                "id": f"m{n}",
                "content": [{"type": "tool_use", "id": f"t{n}", "name": "Bash", "input": {"command": command}}],
            },
        }

    lines = [
        bash(1, f"{prefix} show 11 12 13"),
        bash(2, f"{prefix} show 12 2>&1 'x y'"),
        bash(3, f"{prefix} decide 14 junk"),
        bash(4, f"{prefix} show 15 'unclosed"),
    ]
    assert review_run.acts(lines, prefix) == "reads 0, shown 3", (
        "1 call naming 3 candidates counts each; a candidate shown again counts once; a word that is no id (a redirect,"
        " quoted text) none; another junk command none; a call whose quoting does not parse none"
    )


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_a_review_cut_short_still_counts_what_it_read(world, tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PIPELINE_LOGGING_LEVEL", "INFO")
    exe = fake_claude(tmp_path / "claude", world.cfg, ["list", "read:a/unit.png", "show", "crash"], exit_code=3)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 1
    log_text = review_log(cfg)
    assert "error: claude exited 3; start 0, peak 0, reads 1, shown 1" in log_text, "a run cut short counts its acts"
    assert "0 candidate(s) reviewed, 0 unsure" in log_text, (
        "non-zero exit without permission denials clears review_open without burning review_limit"
    )
    assert [(r["reviews"], r["review_open"]) for r in candidate_rows(cfg)] == [(0, 0)]


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_a_review_that_cannot_start_claude_records_why(world, tmp_path):
    """No claude executable (preflight refuses that run): the review fails and records the reason, not "not run"."""
    cfg = copy.deepcopy(world.cfg)
    cfg["junk"]["claude_path"] = str(tmp_path / "none")
    with closing(db.connect(cfg)) as conn, pytest.raises(review_run.ReviewError, match="no executable"):
        review_run.run(cfg, conn)
    with closing(db.connect(cfg)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())
    assert "is no executable" in meta["junk-review.last_result"], "the reason Claude did not start is recorded"
    assert "junk-review.last_success" not in meta


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_claude_may_read_only_the_candidates_folder_and_run_6_junk_commands(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, [])
    _, cfg = review_cmd(tmp_path, world.cfg, exe)
    (argv,) = dumps(tmp_path / "claude", "argv")
    allowed = argv[argv.index("--allowedTools") + 1 : argv.index("--add-dir")]
    candidates = review_run.rule_path(config.abs_path(cfg["paths"]["candidates"]))
    assert candidates.startswith("//"), "Read: the candidates folder only"
    assert allowed[0] == f"Read({candidates}/**)", "Read: the candidates folder only"
    assert [a.split(" junk ")[1] for a in allowed[1:]] == [
        "list)",
        "show *)",
        "decide *)",
        "cut *)",
        "settle *)",
        "inspect *)",
    ], "the 6 junk commands; list exactly, so never list --all"
    assert argv[argv.index("--tools") + 1] == "Read,Bash"
    assert "--permission-prompts" in argv


@budget(load="pure")
def test_review_checks_need_claude_and_its_token(tmp_path):
    cfg: config.Config = {
        **base_cfg(),
        "junk": {**base_cfg()["junk"], "claude_path": str(tmp_path / "none"), "claude_token": None},
    }
    problem = preflight.claude_settings(cfg)
    assert "claude_path" in problem_text(problem), "both are needed to start Claude"
    assert "claude_token" in problem_text(problem), "both are needed to start Claude"
    blank: config.Config = {**cfg, "junk": {**cfg["junk"], "claude_token": "  "}}
    assert "claude_token" in problem_text(preflight.claude_settings(blank)), "a blank token is no token"
    assert preflight.CLAUDE_SETTINGS in cli.COMMANDS["junk review"].checks


def _review_hiding_the_token(world: World, tmp_path, capsys, monkeypatch, reply):
    """Run a review whose Claude replies `reply`; return its exit code.

    Asserts the token is in neither the log nor the output.
    """
    monkeypatch.setenv("MANGA_PIPELINE_LOGGING_LEVEL", "DEBUG")
    token = "tok-SECRET-4711"  # noqa: S105  # a fake test token
    cfg: Any = {**world.cfg, "junk": {**world.cfg["junk"], "claude_token": token}}
    exe = fake_claude(tmp_path / "claude", cfg, ["list", "decide:keep"], reply=reply)
    code, cfg = review_cmd(tmp_path, cfg, exe)
    log_text = review_log(cfg)
    assert "junk review" in log_text, "the token is never logged"
    assert token not in log_text, "the token is never logged"
    captured = capsys.readouterr()
    assert token not in captured.err, "nor in an error message"
    assert token not in captured.out, "nor in an error message"
    return code


@budget(load="subprocess", seconds=20)
def test_the_token_is_never_in_the_log_of_a_review(world, tmp_path, capsys, monkeypatch):
    assert _review_hiding_the_token(world, tmp_path, capsys, monkeypatch, None) == 0, "the review succeeded"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_the_token_is_never_in_an_error(world, tmp_path, capsys, monkeypatch):
    reply = {"is_error": True, "subtype": "error_auth"}
    assert _review_hiding_the_token(world, tmp_path, capsys, monkeypatch, reply) == 1, "the review hit the error"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_the_review_child_sees_the_reviews_set_values(world: World, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, ["list"])
    cfg: Any = {**world.cfg, "junk": {**world.cfg["junk"], "claude_path": str(exe)}}
    path = config_file(tmp_path, cfg)  # review_batch is machine-local: --set needs no new fleet version
    assert cli.main(["--config", str(path), "--set", "junk.review_batch=7", "junk", "review"]) == 0
    (child,) = [yaml.safe_load(p.read_bytes()) for p in sorted((tmp_path / "claude" / "dump").glob("config-*.yaml"))]
    assert child["junk"]["review_batch"] == 7, "Claude's junk commands run with the review's --set values"
    for section, key in config.secret_keys():
        assert child[section][key] is None, f"the config file Claude can read holds no secret: {section}.{key}"


@budget(load="pure")
@pytest.mark.parametrize(
    ("path", "want"),
    [(r"F:\data\candidates", "//f/data/candidates"), ("/srv/manga/candidates", "//srv/manga/candidates")],
)
def test_an_absolute_rule_path_starts_with_two_slashes(path, want):
    p = PureWindowsPath(path) if ":" in path else PurePosixPath(path)
    assert review_run.rule_path(p) == want, "Claude Code reads //path as absolute; F: becomes //f"


@budget(load="pure")
def test_the_junk_command_prefix_is_posix_with_forward_slashes():
    """Claude's Bash tool is Git Bash on Windows: backslashes in a path are lost there (7a probe)."""
    got = review_run.join_command(
        [r"C:\Python313\python.exe", "-m", "manga_pipeline.cli", "--config", r"F:\s\c 1.yaml"]
    )
    assert got == "C:/Python313/python.exe -m manga_pipeline.cli --config 'F:/s/c 1.yaml'", got


@budget(load="pure")
def test_the_prompt_is_version_21_and_names_its_show_cut_settle_and_inspect_forms():
    """Prompt v21 names all cut/show/batch/inspect forms, context.png-only strips, bundle sheets, and pre-injection."""
    text = review_run.PROMPT.read_text(encoding="utf-8")
    assert "prompt version 21" in text, "the version that keeps featureless units and has no sliver rule"
    assert "A thin sliver" not in text, "no sliver rule: a featureless unit is content"
    assert "units holding no text, logo or drawing that can be told to be a junk" in text, "Content stays names them"
    assert 'A featureless unit (see "Content\n   stays") is never unsure' in text, "step 2 never holds them unsure"
    assert "official staff" in text, "and the credit rows and warning"
    forms = (
        "{prefix} show ID [ID ...]",
        "{prefix} decide --batch ID:junk|keep|unsure",
        "{prefix} cut --spans ID",
        "{prefix} cut --spans CHAPTER A:B",
        "{prefix} cut --spans CHAPTER head|tail",
        "{prefix} cut CHAPTER:START:END[:keep]",
        "{prefix} cut --edge ID above|below [--apply-if-clean]",
        "{prefix} inspect CHAPTER [PAGE]",
        "{prefix} settle ID [ID ...]",
        "run `{prefix} settle ID` (not `decide ID keep`",
        "If every junk row is already washed grey as removed, run `{prefix} settle ID`",
        "--credit",
        "--apply-if-clean",
        "--record DIGEST",
        "--side above|below",
        "When a bundle mixes junk and content across separate members",
        "When junk and content share rows inside 1 bundle member",
        "read `context.png` only",
        "already provided at the",
        "is decided only after you read its `context.png`",
        "fails its preflight check (exit 4)",
        "`key span … is taken`",
        "a line `fix: junk cut ARGS`, the retry is `{prefix} cut ARGS --apply-if-clean`",
        "it goes to step 4, and only a cut that fails",
    )
    for form in forms:
        assert form in text, f"the prompt names the form {form!r}"


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device: KEYWORD_TEXT)
    return Site(tmp_path, monkeypatch)


def cut_rows(cfg):
    with closing(db.connect(cfg)) as conn:
        return [
            tuple(r)
            for r in conn.execute(
                "SELECT decider, written_by FROM junk_decision WHERE kind = 'cut' AND retired_by IS NULL ORDER BY id"
            )
        ]


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=30)
def test_a_review_draws_proposes_and_records_a_cut_then_keeps_the_candidate(site, tmp_path):
    """The real-head notice block: spans, the oracle's cut proposed and recorded with its digest, then keep."""
    chapter = real_head(site)
    ((cid,),) = site.rows("SELECT id FROM junk_candidate")
    plan = ["list", f"spans:{cid}", "cut:" + " ".join(oracle(chapter)), "decide:keep"]
    exe = fake_claude(tmp_path / "claude", site.cfg, plan)
    code, cfg = review_cmd(tmp_path, site.cfg, exe)
    (log,) = dumps(tmp_path / "claude", "log")
    assert code == 0, f"the review ends ok, no call refused: {log}"
    assert [(e[0], e[1]) for e in log] == [("list", 0), ("spans", 0), ("cut", 0), ("record", 0), ("decide", 0)], log
    (act,) = {a for _, a in cut_rows(cfg)}
    assert cut_rows(cfg) == [("claude", act)], "the review's cut is recorded, by claude"
    assert site.rows("SELECT verdict, decider FROM junk_decision WHERE source = %s", f"candidate {cid}") == [
        ("keep", "claude")
    ], "then the candidate is kept"
    (env,) = dumps(tmp_path / "claude", "env")
    folder = groups.folder(cfg, f"{env[review.REVIEW_ID_VARIABLE]}-cut")
    sheets = sheets_of(log[1][2]) + sheets_of(log[2][2])
    assert sheets, log
    assert all(p.parent == folder for p in sheets), "the review's sheets go to review-<id>-cut/"
    assert not folder.exists(), "and are removed when the review ends"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=45)
def test_a_review_records_2_cuts_in_turn(site, tmp_path):
    first = real_head(site, 2, "Long")
    second = real_head(site, 2, "Other")
    plan = ["list", "cut:" + " ".join(oracle(first)), "cut:" + " ".join(oracle(second)), "decide:keep"]
    exe = fake_claude(tmp_path / "claude", site.cfg, plan)
    code, cfg = review_cmd(tmp_path, site.cfg, exe)
    (log,) = dumps(tmp_path / "claude", "log")
    assert code == 0, log
    rows = cut_rows(cfg)
    assert [d for d, _ in rows] == ["claude", "claude"], "both cuts active"
    assert len({a for _, a in rows}) == 2, "each in its own act"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=30)
def test_a_refused_cut_is_no_refused_tool_call_and_the_review_ends_ok(site, tmp_path):
    """A cut naming a chapter that does not exist is refused by junk cut (exit 2), not by the permission rules."""
    chapter = real_head(site)
    plan = ["list", f"cut:{chapter + 1000}:0:100", "decide:unsure"]
    exe = fake_claude(tmp_path / "claude", site.cfg, plan)
    code, cfg = review_cmd(tmp_path, site.cfg, exe)
    (log,) = dumps(tmp_path / "claude", "log")
    assert [(e[0], e[1]) for e in log] == [("list", 0), ("cut", 2), ("decide", 0)], log
    assert code == 0, f"the command's refusal is no refused tool call: the review ends ok: {log}"
    assert cut_rows(cfg) == [], "nothing is recorded"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=30)
def test_a_review_records_a_cut_with_apply_if_clean_in_one_call(site, tmp_path):
    """A clean cut under review records in 1 Bash call with --apply-if-clean and writes 0 proposal sheets."""
    chapter = real_head(site)
    ((cid,),) = site.rows("SELECT id FROM junk_candidate")
    plan = ["list", f"spans:{cid}", "cut_clean:" + " ".join(oracle(chapter)), "decide:keep"]
    exe = fake_claude(tmp_path / "claude", site.cfg, plan)
    code, cfg = review_cmd(tmp_path, site.cfg, exe)
    (log,) = dumps(tmp_path / "claude", "log")
    assert code == 0, f"the review ends ok: {log}"
    assert [(e[0], e[1]) for e in log] == [("list", 0), ("spans", 0), ("cut_clean", 0), ("decide", 0)], log
    assert "junk act " in log[2][2], log[2][2]
    assert "sheet: " not in log[2][2], log[2][2]
    (act,) = {a for _, a in cut_rows(cfg)}
    assert cut_rows(cfg) == [("claude", act)], "the review's cut is recorded in 1 call, by claude"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=30)
def test_a_review_records_an_edge_with_apply_if_clean_in_one_call(site, tmp_path):
    """A clean --edge under review records junk + edge chain in 1 Bash call with --apply-if-clean."""
    chapter = panel_strip(site, PANELS)
    cid, _ = candidate_for(site, chapter, 2500)
    plan = ["list", f"edge_clean:{cid} below"]
    exe = fake_claude(tmp_path / "claude", site.cfg, plan)
    code, _cfg = review_cmd(tmp_path, site.cfg, exe)
    (log,) = dumps(tmp_path / "claude", "log")
    assert code == 0, f"the review ends ok: {log}"
    assert [(e[0], e[1]) for e in log] == [("list", 0), ("edge_clean", 0)], log
    assert "junk act " in log[1][2], log[1][2]
    assert "sheet: " not in log[1][2], log[1][2]
    assert site.rows("SELECT verdict, decider, chain IS NOT NULL FROM junk_decision WHERE retired_by IS NULL") == [
        ("junk", "claude", True),
    ]


@budget(load="pure")
def test_claude_model_is_passed_when_set_and_omitted_when_empty(tmp_path):
    """junk.claude_model passes --model only when non-empty, is machine-local, and is no secret."""
    exe = tmp_path / ("claude.cmd" if os.name == "nt" else "claude")
    exe.write_text("", encoding="utf-8")
    exe.chmod(0o755)
    base = config.load()
    base["junk"]["claude_path"] = str(exe)
    base["junk"]["claude_model"] = ""
    argv_default = review_run.command(base, "p")
    assert "--model" not in argv_default, argv_default
    base["junk"]["claude_model"] = "claude-sonnet-4-6"
    argv_model = review_run.command(base, "p")
    assert argv_model[-2:] == ["--model", "claude-sonnet-4-6"], argv_model
    assert "claude_model" not in fleet.shared_settings(base).get("junk", {}), "claude_model is machine-local"
    assert review_run.child_config(base)["junk"]["claude_model"] == "claude-sonnet-4-6", "not treated as a secret"


@budget(load="pure")
def test_claude_saves_no_session_of_its_own(tmp_path):
    """The transcript file is the one copy of a review: Claude runs with --no-session-persistence."""
    exe = tmp_path / ("claude.cmd" if os.name == "nt" else "claude")
    exe.write_text("", encoding="utf-8")
    exe.chmod(0o755)
    cfg = config.load()
    cfg["junk"]["claude_path"] = str(exe)
    argv = review_run.command(cfg, "p")
    assert "--no-session-persistence" in argv, argv


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=30)
def test_review_preinjects_listing_and_show_details_and_preserves_literal_prefix_in_ocr(world, tmp_path):
    """Prompt stdin includes the listing and show blocks, without substituting literal {prefix} in OCR text."""
    with closing(db.connect(world.cfg)) as conn:
        folder = one(conn, "SELECT folder FROM junk_candidate")
    info_path = config.abs_path(world.cfg["paths"]["candidates"]) / folder / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["text"] = "literal {prefix} in ocr"
    info_path.write_text(json.dumps(info), encoding="utf-8")
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:keep"])
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0, dumps(tmp_path / "claude", "log")
    prompt = (tmp_path / "claude" / "dump" / "prompt-0.txt").read_text(encoding="utf-8")
    assert "## Candidates to review" in prompt, prompt
    assert "## Candidate details" in prompt, prompt
    assert "text: literal {prefix} in ocr" in prompt, "manifest is appended after {prefix} substitution"
    (log,) = dumps(tmp_path / "claude", "log")
    assert [(e[0], e[1]) for e in log] == [("decide_batch", 0)], f"0 list/show calls needed: {log}"
    assert [(r["reviews"], r["review_open"]) for r in candidate_rows(cfg)] == [(1, 0)], "counted once"
    with closing(db.connect(cfg)) as conn:
        assert one(conn, "SELECT verdict FROM junk_decision") == "keep"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=15)
def test_review_handles_share_unreachable_during_manifest_build_and_empty_listing_race(world, tmp_path, monkeypatch):
    """Share drop during manifest build records unreachable and exits 0; empty listing race spawns no Claude."""
    world.cfg["junk"]["claude_path"] = str(fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:keep"]))
    with closing(db.connect(world.cfg)) as conn:
        monkeypatch.setattr(review, "format_listing", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(5, "share")))
        review_run.run(world.cfg, conn)
        last = one(conn, "SELECT value FROM meta WHERE key = 'junk-review.last_result'")
        assert last == "unreachable: share", last
        assert [(r["reviews"], r["review_open"]) for r in candidate_rows(world.cfg)] == [(0, 0)], "not counted"
        monkeypatch.setattr(review, "listing", lambda *_a, **_kw: [])
        review_run.run(world.cfg, conn)
        assert one(conn, "SELECT value FROM meta WHERE key = 'junk-review.last_result'") == "ok: nothing to review"


@budget(load="db", seconds=15)
@pytest.mark.parametrize(
    ("argv", "needle"),
    [
        ([], "junk decide takes"),
        (["1:junk"], "junk decide takes"),
        (["1:junk", "keep"], "use --batch"),
        (["1", "bogus"], "verdict must be one of"),
        (["--batch", "badtoken"], "bad --batch item"),
        (["--batch", "1:junk", "1:keep"], "named twice"),
        (["2", "keep", "--batch", "1:junk"], "not positional arguments"),
        (["--batch", "1:junk", "--keep-rest"], "not --batch"),
    ],
    ids=[
        "empty",
        "single-batch-token-no-flag",
        "colon-id-no-flag",
        "bad-verdict",
        "bad-batch",
        "dup-id-batch",
        "mixed-pos",
        "keep-rest",
    ],
)
def test_cli_junk_decide_refuses_malformed_inputs_with_exit_2(world, tmp_path, capsys, argv, needle):
    """Malformed positional or --batch junk decide invocations exit 2 (never uncaught exit 1)."""
    cfg_path = str(config_file(tmp_path, world.cfg))
    code = cli.main(["--config", cfg_path, "junk", "decide", *argv])
    err = capsys.readouterr().err
    assert code == 2, err
    assert needle in err, err


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=15)
def test_cli_junk_decide_batch_supports_repeated_flag(site, tmp_path, capsys):
    """Repeated --batch flags extend rather than overwrite earlier pairs."""
    c1 = real_head(site, 2, "Long")
    c2 = real_head(site, 2, "Other")
    ids = [r[0] for r in site.rows("SELECT id FROM junk_candidate ORDER BY id")]
    assert len(ids) == 2, (c1, c2, ids)
    cfg_path = str(config_file(tmp_path, site.cfg))
    code = cli.main(["--config", cfg_path, "junk", "decide", "--batch", f"{ids[0]}:junk", "--batch", f"{ids[1]}:keep"])
    err = capsys.readouterr().err
    assert code == 0, err
    verdicts = dict(site.rows("SELECT source, verdict FROM junk_decision ORDER BY id"))
    assert verdicts == {f"candidate {ids[0]}": "junk", f"candidate {ids[1]}": "keep"}, verdicts


def kept(cfg, tmp_path):
    """Point the logs at tmp_path/logs as the entry point sets them up for `junk review`; return the transcript file."""
    cfg["logging"]["dir"] = str(tmp_path / "logs")
    logs.setup(cfg, "junk-review")
    return tmp_path / "logs" / "junk-review.transcript.log"


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=15)
def test_a_review_keeps_its_transcript_whole_but_images_and_the_token(world, tmp_path, monkeypatch):
    """SPEC "Junk decisions", review: the prompt, every line Claude printed and its stderr go to the transcript file."""
    tok = "sk-ant-oat-transcript-123"
    world.cfg["junk"]["claude_path"] = str(fake_claude(tmp_path / "claude", world.cfg, []))
    world.cfg["junk"]["claude_token"] = tok
    path = kept(world.cfg, tmp_path)
    image = "A" * 500  # an image read of any size
    said = {"text": f"echo {tok}", tok: "key", "data": "B" * 300_000}  # a long string that is no image
    block = {"type": "image", "source": {"type": "base64", "data": image, "media_type": "image/png"}}
    tool = {
        "type": "user",
        "message": {"content": [{"type": "tool_result", "content": [block, said]}]},
        "tool_use_result": {"type": "image", "file": {"base64": image, "type": "image/png"}},
    }

    def printed(*_a, **kw):
        kw["stdout"].write((json.dumps(tool) + "\n").encode())
        kw["stdout"].write(f"not json {tok}\n".encode())
        kw["stdout"].write(b'{"type":"result","is_error":false,"subtype":"success","num_turns":1,"duration_ms":1}\n')
        kw["stderr"].write(f"warning {tok}\n".encode())
        return review_run.subprocess.CompletedProcess(["claude"], 0)

    monkeypatch.setattr(review_run, "_run_claude", printed)
    with closing(db.connect(world.cfg)) as conn:
        review_run.run(world.cfg, conn)
    text = path.read_text(encoding="utf-8")
    assert tok not in text, "the token is never in a transcript"
    got = records(path)
    assert len({r["review"] for r in got}) == 1, "every record names its review"
    assert "## Candidates to review" in got[0]["prompt"], "the 1st record is the whole prompt, with the manifest"
    assert [list(r)[1] for r in got] == ["prompt", "line", "line", "line", "stderr"], got
    line = got[1]["line"]
    assert line["message"]["content"][0]["content"][0]["source"]["data"] == "<omitted 500 characters>", (
        "an image content block's data is replaced by its length, whatever its size"
    )
    assert line["tool_use_result"]["file"]["base64"] == "<omitted 500 characters>", (
        "a tool result's image file is replaced by its length"
    )
    assert line["message"]["content"][0]["content"][1] == {
        "text": "echo [REDACTED]",
        "[REDACTED]": "key",
        "data": "B" * 300_000,
    }, "the token is scrubbed from a JSON line's strings and keys, and a long string that is no image is kept whole"
    assert got[2]["line"] == "not json [REDACTED]", "a line that is no JSON is kept as its scrubbed text"
    assert got[4]["stderr"] == "warning [REDACTED]\n", "stderr is kept scrubbed"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=15)
def test_a_timed_out_review_keeps_its_transcript_and_no_empty_stderr(world, tmp_path, monkeypatch):
    world.cfg["junk"]["claude_path"] = str(fake_claude(tmp_path / "claude", world.cfg, []))
    path = kept(world.cfg, tmp_path)

    def write_then_timeout(*_a, **kw):
        kw["stdout"].write(b'{"type":"assistant","message":{"id":"m1","content":[]}}\n')
        raise review_run.subprocess.TimeoutExpired(["claude"], review_run.TIMEOUT_S)

    monkeypatch.setattr(review_run, "_run_claude", write_then_timeout)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="killed after"):
        review_run.run(world.cfg, conn)
    assert [list(r)[1] for r in records(path)] == ["prompt", "line"], "a run killed at the time limit keeps its lines"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_a_review_that_cannot_start_claude_keeps_no_transcript(world, tmp_path):
    cfg = copy.deepcopy(world.cfg)
    cfg["junk"]["claude_path"] = str(tmp_path / "none")
    path = kept(cfg, tmp_path)
    with closing(db.connect(cfg)) as conn, pytest.raises(review_run.ReviewError, match="no executable"):
        review_run.run(cfg, conn)
    assert not path.exists(), "a review whose Claude never starts keeps no transcript"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=15)
def test_timeout_with_zero_json_lines_counts_no_review(world, tmp_path, monkeypatch):
    """A Claude timeout before emitting any JSON line clears review_open without incrementing reviews."""
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:keep"])
    world.cfg["junk"]["claude_path"] = str(exe)

    def raise_timeout(*_a, **_kw):
        raise review_run.subprocess.TimeoutExpired(["claude"], review_run.TIMEOUT_S)

    monkeypatch.setattr(review_run, "_run_claude", raise_timeout)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="killed after"):
        review_run.run(world.cfg, conn)
    assert [(r["reviews"], r["review_open"]) for r in candidate_rows(world.cfg)] == [(0, 0)], "0 reviews counted"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=15)
def test_timeout_after_json_lines_counts_no_review(world, tmp_path, monkeypatch):
    """A Claude timeout even after emitting JSON lines clears review_open without incrementing reviews."""
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:keep"])
    world.cfg["junk"]["claude_path"] = str(exe)

    def write_then_timeout(*_a, **kw):
        kw["stdout"].write(b'{"type":"assistant","message":{"id":"m1","content":[]}}\n')
        kw["stderr"].write(b"timed out stderr\n")
        raise review_run.subprocess.TimeoutExpired(["claude"], review_run.TIMEOUT_S)

    monkeypatch.setattr(review_run, "_run_claude", write_then_timeout)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="timed out stderr"):
        review_run.run(world.cfg, conn)
    assert [(r["reviews"], r["review_open"]) for r in candidate_rows(world.cfg)] == [(0, 0)], (
        "timeout after JSON lines still burns 0 reviews"
    )


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=15)
def test_is_error_and_stderr_capture_do_not_burn_review_limit(world, tmp_path, monkeypatch):
    """is_error clears review_open with 0 reviews; stderr tail is captured in error result on non-zero exit."""
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:keep"])
    world.cfg["junk"]["claude_path"] = str(exe)

    def fake_is_error(*_a, **kw):
        kw["stdout"].write(
            b'{"type":"result","is_error":true,"subtype":"rate_limit","num_turns":1,"duration_ms":1000}\n'
        )
        kw["stderr"].write(b"anthropic 429 rate limited\n")
        return review_run.subprocess.CompletedProcess(["claude"], 0)

    monkeypatch.setattr(review_run, "_run_claude", fake_is_error)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="rate_limit"):
        review_run.run(world.cfg, conn)
    assert [(r["reviews"], r["review_open"]) for r in candidate_rows(world.cfg)] == [(0, 0)], (
        "is_error does not increment reviews"
    )
    with closing(db.connect(world.cfg)) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key = 'junk-review.first_start'").fetchone() is not None

    def fake_crash_stderr(*_a, **kw):
        kw["stderr"].write(b"fatal: OAuth token expired\n")
        return review_run.subprocess.CompletedProcess(["claude"], 2)

    monkeypatch.setattr(review_run, "_run_claude", fake_crash_stderr)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="OAuth token expired"):
        review_run.run(world.cfg, conn)
    assert [(r["reviews"], r["review_open"]) for r in candidate_rows(world.cfg)] == [(0, 0)]


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=15)
def test_claude_token_scrubbed_across_boundary_straddling_stderr_denials_and_subtype(
    world, tmp_path, monkeypatch, caplog
):
    """M19: non-empty claude_token is scrubbed from full stderr before tail slicing, denials, and subtype."""
    tok = "sk-ant-oat-secret-987654321"
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:keep"])
    world.cfg["junk"]["claude_path"] = str(exe)
    world.cfg["junk"]["claude_token"] = tok

    # Place token straddling the STDERR_TAIL boundary so post-slice scrubbing would leave a fragment behind.
    pad_after = "y" * (review_run.STDERR_TAIL - len(tok) // 2)
    raw_err = ("x" * 100 + tok + pad_after).encode("utf-8")

    def fake_err(*_a, **kw):
        kw["stdout"].write(
            f'{{"type":"result","is_error":true,"subtype":"err-{tok}","num_turns":1,"duration_ms":1000}}\n'.encode()
        )
        kw["stderr"].write(raw_err)
        return review_run.subprocess.CompletedProcess(["claude"], 0)

    monkeypatch.setattr(review_run, "_run_claude", fake_err)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError) as exc:
        review_run.run(world.cfg, conn)
    msg = str(exc.value)
    assert tok not in msg
    assert tok[len(tok) // 2 :] not in msg, f"token suffix leaked across STDERR_TAIL boundary: {msg!r}"
    assert "[REDACTED]" in msg

    def fake_denied(*_a, **kw):
        kw["stdout"].write(
            f'{{"type":"result","is_error":false,"subtype":"success",'
            f'"permission_denials":[{{"tool_input":{{"command":"{tok}"}}}}],'
            f'"num_turns":1,"duration_ms":1000}}\n'.encode()
        )
        return review_run.subprocess.CompletedProcess(["claude"], 0)

    monkeypatch.setattr(review_run, "_run_claude", fake_denied)
    with (
        caplog.at_level("WARNING"),
        closing(db.connect(world.cfg)) as conn,
        pytest.raises(review_run.ReviewError, match="refused 1 tool call"),
    ):
        review_run.run(world.cfg, conn)
    assert tok not in caplog.text, f"token leaked in permission_denials warning: {caplog.text!r}"
    assert "[REDACTED]" in caplog.text, f"expected redacted permission_denials warning, got: {caplog.text!r}"

    # Empty token must not corrupt stderr text.
    world.cfg["junk"]["claude_token"] = ""

    def fake_plain(*_a, **kw):
        kw["stderr"].write(b"plain failure message\n")
        return review_run.subprocess.CompletedProcess(["claude"], 2)

    monkeypatch.setattr(review_run, "_run_claude", fake_plain)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="plain failure message"):
        review_run.run(world.cfg, conn)


@budget(load="pure")
def test_rule_path_handles_windows_drive_unc_and_posix_paths():
    """Minor #17a: rule_path preserves leading // for UNC paths while converting drive letters to //x/..."""
    assert review_run.rule_path(PureWindowsPath("F:/share/candidates")) == "//f/share/candidates"
    assert review_run.rule_path(PureWindowsPath("//server/share/candidates")) == "//server/share/candidates"
    assert review_run.rule_path(PurePosixPath("/mnt/share/candidates")) == "//mnt/share/candidates"


@budget(load="pure")
def test_review_run_coalesces_null_json_fields():
    """Minor #18: context, contexts, acts, and usage handle JSON null values without raising."""
    null_usage = json.loads('{"input_tokens": null, "cache_creation_input_tokens": null}')
    assert review_run.context(null_usage) == 0
    lines = json.loads(
        """[
            {"type": "assistant", "message": {"id": "m1", "usage": null, "content": null}},
            {"type": "assistant", "message": {"id": "m2", "content": [
                {"type": "tool_use", "id": "t1", "name": "Read", "input": null}
            ]}}
        ]"""
    )
    assert review_run.contexts(lines) == "start 0, peak 0"
    assert review_run.acts(lines, "p") == "reads 0, shown 0"
    reply = json.loads('{"type": "result", "usage": null, "modelUsage": null, "duration_ms": null}')
    assert review_run.usage(lines, reply) == "0 s, 0 tokens, start 0, peak 0 of 0"


@budget(load="pure")
def test_claude_command_isolates_mcp_config_and_setting_sources(tmp_path):
    """review_run.command passes --strict-mcp-config and --setting-sources "" so host MCPs/settings do not load."""
    exe = tmp_path / ("claude.cmd" if os.name == "nt" else "claude")
    exe.write_text("", encoding="utf-8")
    exe.chmod(0o755)
    cfg = config.load()
    cfg["junk"]["claude_path"] = str(exe)
    argv = review_run.command(cfg, "p")
    assert "--strict-mcp-config" in argv, f"missing --strict-mcp-config in {argv!r}"
    assert "--setting-sources" in argv, f"missing --setting-sources in {argv!r}"
    assert argv[argv.index("--setting-sources") + 1] == "", f"expected empty --setting-sources value in {argv!r}"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=15)
def test_run_claude_starts_new_session_and_kills_process_group_on_posix_timeout(world, tmp_path, monkeypatch):
    """On POSIX, review_run starts claude in its own session and kills the whole process group on timeout."""
    world.cfg["junk"]["claude_path"] = str(fake_claude(tmp_path / "claude", world.cfg, []))
    monkeypatch.setattr(review_run.sys, "platform", "linux")
    killed: list[tuple[int, int]] = []
    started: list[dict[str, object]] = []
    monkeypatch.setattr(review_run.os, "killpg", lambda pid, sig: killed.append((pid, sig)), raising=False)
    monkeypatch.setattr(review_run.signal, "SIGKILL", 9, raising=False)

    class FakePopen:
        pid = 4242
        returncode = -9

        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            started.append(kwargs)
            self.calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def communicate(self, *_args, timeout=None, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                raise review_run.subprocess.TimeoutExpired(self.cmd, timeout or 1)
            return None, None

        def wait(self):
            return self.returncode

    monkeypatch.setattr(review_run.subprocess, "Popen", FakePopen)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="killed after"):
        review_run.run(world.cfg, conn)
    assert started, "claude must be spawned via Popen, not subprocess.run"
    assert started[0].get("start_new_session") is True, "POSIX claude must start in its own session/process group"
    assert killed == [(4242, 9)], "timeout must SIGKILL the entire process group via os.killpg"


@pytest.mark.skip(reason="ported in Phase 5")
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@budget(load="subprocess", seconds=20)
def test_timeout_kills_sleeping_child_in_claudes_process_group(world, tmp_path, monkeypatch):
    """A timed-out fake claude spawning a sleeping child leaves no surviving child process on POSIX."""
    pid_file = tmp_path / "child.pid"
    script = tmp_path / "slow_claude.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"tmp = Path({str(pid_file) + '.part'!r})\n"
        "tmp.write_text(str(child.pid), encoding='utf-8')\n"
        f"tmp.replace({str(pid_file)!r})\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    exe = tmp_path / "claude"
    exe.write_bytes(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n'.encode())
    exe.chmod(0o755)
    world.cfg["junk"]["claude_path"] = str(exe)
    monkeypatch.setattr(review_run, "TIMEOUT_S", 3)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="killed after 3 s"):
        review_run.run(world.cfg, conn)
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    try:
        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        assert not alive, f"sleeping child {child_pid} survived claude's timeout"
    finally:
        with suppress(OSError):
            os.kill(child_pid, getattr(signal, "SIGKILL", signal.SIGTERM))


# ---------------------------------------------------------------- the shared launcher (plan mixed-review, step 1)


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="subprocess", seconds=20)
def test_junk_reviews_argv_and_prompt_are_todays(world, tmp_path):
    """The launcher's change leaves junk review's command line and prompt as they were before it."""
    exe = fake_claude(tmp_path / "claude", world.cfg, ["list"])
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0, dumps(tmp_path / "claude", "log")
    (argv,) = dumps(tmp_path / "claude", "argv")
    lister = next(a for a in argv if a.startswith("Bash(") and a.endswith(" list)"))
    prefix = lister[len("Bash(") : -len(" list)")]
    child = config.abs_path(cfg["paths"]["scratch"]) / "junk-review" / PurePosixPath(shlex.split(prefix)[-2]).name
    expected = review_run.join_command([sys.executable, "-m", "manga_pipeline.cli", "--config", str(child), "junk"])
    assert prefix == expected, "the junk commands run on the review's child config"
    candidates_dir = str(config.abs_path(cfg["paths"]["candidates"]))
    assert argv == [
        "-p",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--output-format",
        "stream-json",
        "--verbose",
        "--permission-prompts",
        "none",
        "--tools",
        "Read,Bash",
        "--allowedTools",
        f"Read({review_run.rule_path(candidates_dir)}/**)",
        f"Bash({prefix} list)",
        f"Bash({prefix} show *)",
        f"Bash({prefix} decide *)",
        f"Bash({prefix} cut *)",
        f"Bash({prefix} settle *)",
        f"Bash({prefix} inspect *)",
        "--add-dir",
        candidates_dir,
        *(["--model", cfg["junk"]["claude_model"].strip()] if cfg["junk"]["claude_model"].strip() else []),
    ], "today's argv, the executable aside"
    prompt = (tmp_path / "claude" / "dump" / "prompt-0.txt").read_bytes().decode("utf-8")
    head = review_run.PROMPT.read_text(encoding="utf-8").replace("{prefix}", prefix)
    assert prompt.startswith(head + "\n\n## Candidates to review\n\n"), "today's prompt, then the manifest"
    assert prompt.endswith("\n"), "the manifest ends the prompt"


@budget(load="subprocess", seconds=20)
def test_launch_runs_a_session_in_its_folders_and_returns_claudes_final_text(tmp_path):
    """Any session (prompt file, tools, folders) goes through the launcher, which returns Claude's last result text."""
    cfg = base_cfg()
    cfg["paths"]["scratch"] = str(tmp_path / "scratch")
    scratch = tmp_path / "scratch"
    (scratch / "junk-review").mkdir(parents=True)
    (scratch / "junk-review" / "x.yaml").write_bytes(b"{}")  # fake_claude reads a child config there
    reply = {"is_error": False, "num_turns": 2, "permission_denials": [], "result": '{"files": []}'}
    exe = fake_claude(tmp_path / "claude", cfg, [], reply=reply)
    cfg["junk"]["claude_path"] = str(exe)
    prompt = tmp_path / "prompt.md"
    prompt.write_bytes(b"run {prefix} now")
    work, out = tmp_path / "work", tmp_path / "out"
    cmd = review_run.claude_command(cfg, ["Bash(p preview *)"], [work, tmp_path / "more"])
    env = review_run.child_env("t", "s1")
    outcome = review_run.launch(review_run.Call(cmd, env, prompt, "p", "s1", "M", out, work))
    assert outcome == review_run.Outcome(outcome.status, ran=True, text='{"files": []}'), outcome
    assert outcome.status.startswith("ok: 2 turn(s)"), outcome
    (argv,) = dumps(tmp_path / "claude", "argv")
    assert argv[argv.index("--allowedTools") + 1 : argv.index("--add-dir")] == ["Bash(p preview *)"], argv
    assert argv[argv.index("--add-dir") + 1 :] == [str(work), str(tmp_path / "more")], "every folder it may read"
    assert (tmp_path / "claude" / "dump" / "prompt-0.txt").read_bytes() == b"run p now\n\nM\n", "prompt and manifest"
    assert (out / "s1.jsonl").is_file(), "its output goes to the output folder"
