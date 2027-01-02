"""`junk review` with a fake claude (SPEC "Junk decisions", review; "CLI" exit codes).

What Claude's process gets, when Claude is started at all, and how reviews are counted (determiner-only).
"""

import copy
import json
import os
import shutil
import signal
import sys
import time
from contextlib import closing, suppress
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pytest
import yaml

from manga_pipeline import cli, config, db, errors, intake, logs, preflight, process, workflow
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.junk import groups, ml_embeddings, question_store, resolver_store, review, review_run, show
from manga_pipeline.metadata import sources

from tests import base_cfg
from tests.builders import config_file, one, problem_text, run_part
from tests.test_junk_stage import Site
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


def question_rows(cfg):
    with closing(db.connect(cfg)) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM question ORDER BY id")]


@budget(load="subprocess", seconds=20)
def test_claude_gets_no_pipeline_variable_and_no_api_key_and_its_commands_work(world, tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PIPELINE_LOGGING_LEVEL", "INFO")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide:content"])
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0
    (env,) = dumps(tmp_path / "claude", "env")
    assert not [k for k in env if k.upper().startswith("MANGA_PIPELINE_")], "no MANGA_PIPELINE_ variable reaches Claude"
    assert "ANTHROPIC_API_KEY" not in env, "no API key reaches Claude"
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == world.cfg["junk"]["claude_token"], "the token from the config"
    (log,) = dumps(tmp_path / "claude", "log")
    assert log[0][1] == 0, "Claude's junk decide records its verdict"
    with closing(db.connect(cfg)) as conn:
        assert [tuple(r) for r in conn.execute("SELECT determiner, nature FROM decision")] == [("claude", "content")]
    assert not (config.abs_path(cfg["paths"]["scratch"]) / "junk-review").exists(), "the config copy is deleted"


@budget(load="pure")
def test_claudes_environment_needs_the_token(tmp_path):
    """A run without junk.claude_token (preflight refuses one) fails before Claude starts: it could not log in."""
    child = tmp_path / "c.yaml"
    with pytest.raises(review_run.ReviewError, match="claude_token"):
        review_run.child_env(None, "r1", child, {})
    env = review_run.child_env("t", "r1", child, {})
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "t", "the token is passed on"  # noqa: S105  # a fake test token
    assert env[review_run.CHILD_CONFIG_VARIABLE] == str(child)


@budget(load="pure")
def test_the_command_line_needs_an_executable_claude(tmp_path):
    """A junk.claude_path that is no executable (preflight refuses one) fails before Claude starts."""
    cfg: config.Config = {**base_cfg(), "junk": {**base_cfg()["junk"], "claude_path": str(tmp_path / "none")}}
    with pytest.raises(review_run.ReviewError, match="no executable"):
        review_run.command(cfg, "junk")


@budget(load="pure")
def test_the_child_config_holds_no_secret_and_absolute_paths(world):
    """`child_config` scrubs all 4 explicit secrets and absolutizes relative logging/paths entries."""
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


@budget(load="subprocess", seconds=20)
def test_nothing_listable_starts_no_claude(world, tmp_path):
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE question SET unsure = TRUE")
    exe = fake_claude(tmp_path / "claude", world.cfg, [])
    assert review_cmd(tmp_path, world.cfg, exe)[0] == 0
    assert dumps(tmp_path / "claude", "argv") == [], "only unsure (or stuck) questions: Claude is not started"


@budget(load="subprocess", seconds=20)
def test_a_crash_before_list_counts_nothing_and_exits_1(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, ["crash"], exit_code=3, reply=None)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 1, "a failed Claude run exits 1"
    assert [r["reviews"] for r in question_rows(cfg)] == [0], "a review that crashed counts nothing"


@budget(load="subprocess", seconds=20)
def test_review_counts_once_and_the_limit_sets_unsure(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, [])
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0
    assert [(r["reviews"], r["review_open"], r["unsure"]) for r in question_rows(cfg)] == [(1, 0, False)]
    review_cmd(tmp_path, world.cfg, exe)
    assert [(r["reviews"], r["unsure"]) for r in question_rows(cfg)] == [(2, True)], (
        "reaching review_limit marks the question unsure"
    )
    assert review_cmd(tmp_path, world.cfg, exe)[0] == 0
    assert len(dumps(tmp_path / "claude", "argv")) == 2, "past the review limit, Claude is not started again"
    with closing(db.connect(cfg)) as conn:
        assert review.listable(conn, cfg) == [], "a stuck question is never listed"


@budget(load="subprocess", seconds=20)
def test_an_error_result_exits_1_and_records_no_success(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, [], reply={"is_error": True, "subtype": "error_auth"})
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 1
    with closing(db.connect(cfg)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())
    assert meta["junk-review.last_result"].startswith("error")
    assert "peak" in meta["junk-review.last_result"], "an error result names the usage reached too"
    assert "junk-review.last_success" not in meta


@budget(load="subprocess", seconds=20)
def test_a_review_with_a_refused_call_is_an_error_and_still_counts(world, tmp_path):
    """A refused call (a chained command) fails the review; it still counts, so review_limit stops a loop."""
    refused = {"tool_name": "Bash", "tool_input": {"command": 'C="junk decide"; $C 1 junk; $C 2 content'}}
    reply = {"is_error": False, "num_turns": 3, "permission_denials": [refused]}
    exe = fake_claude(tmp_path / "claude", world.cfg, [], reply=reply)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 1, "a refused call fails the review"
    assert [(r["reviews"], r["review_open"]) for r in question_rows(cfg)] == [(1, 0)], "counted, as every review"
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
    exe = fake_claude(tmp_path / "claude", world.cfg, [])
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0
    left = list(config.abs_path(cfg["paths"]["candidates"]).glob(f"{groups.FOLDER_PREFIX}*"))
    assert left == [], "a killed review's sheets go"


@budget(load="subprocess", seconds=20)
def test_a_run_cut_short_records_the_contexts_it_reached(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, ["call:500", "call:700", "crash"], exit_code=3)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 1
    with closing(db.connect(cfg)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())
    assert meta["junk-review.last_result"] == "error: claude exited 3; start 500, peak 700, reads 0"


@budget(load="subprocess", seconds=20)
def test_the_review_result_records_turns_seconds_tokens_start_and_peak(world, tmp_path):
    reply = {
        "is_error": False,
        "num_turns": 3,
        "duration_ms": 4500,
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 900, "output_tokens": 5},
        "modelUsage": {"claude": {"contextWindow": 1000000}},
    }
    exe = fake_claude(tmp_path / "claude", world.cfg, ["call:500", "call:700", "call:650"], reply=reply)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0
    with closing(db.connect(cfg)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())
    assert meta["junk-review.last_result"] == (
        "ok: 3 turn(s), 4 s, 915 tokens, start 500, peak 700 of 1000000, reads 0"
    )


def review_log(cfg):
    return (config.abs_path(cfg["logging"]["dir"]) / "junk-review.log").read_bytes().decode("utf-8")


@budget(load="subprocess", seconds=20)
def test_the_review_counts_images_read_and_unsure_verdicts(world, tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PIPELINE_LOGGING_LEVEL", "INFO")
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):  # an earlier review's unsure mark
        conn.execute(
            """INSERT INTO question (series_key, key_kind, key_value, reasons, folder, review_id, unsure,
                created_at, meta)
            SELECT series_key, key_kind, %s, reasons, folder || 'x', 'earlier', TRUE, created_at, meta
            FROM question""",
            (f"{'0f' * 8}|1.4",),
        )
    actions = ["read:a/unit.png,a/context.png", "read:b/unit.png", "read:a/info.json", "decide:unsure"]
    exe = fake_claude(tmp_path / "claude", world.cfg, actions)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0
    with closing(db.connect(cfg)) as conn:
        result = one(conn, "SELECT value FROM meta WHERE key = 'junk-review.last_result'")
    assert result.endswith(", reads 3"), result
    assert "1 question(s) reviewed, 1 unsure" in review_log(cfg), (
        "the log line counts this review's unsure verdicts, not an earlier review's"
    )


@budget()
def test_the_review_counts_images_read():
    def read(n, path) -> review_run.ClaudeReply:
        return {
            "type": "assistant",
            "message": {
                "id": f"m{n}",
                "content": [{"type": "tool_use", "id": f"t{n}", "name": "Read", "input": {"file_path": path}}],
            },
        }

    lines = [
        read(1, "a/unit.png"),
        read(2, "a/info.json"),
        read(3, "b/context.png"),
    ]
    assert review_run.acts(lines) == "reads 2"


@budget(load="subprocess", seconds=20)
def test_a_review_cut_short_still_counts_what_it_read(world, tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PIPELINE_LOGGING_LEVEL", "INFO")
    exe = fake_claude(tmp_path / "claude", world.cfg, ["read:a/unit.png", "crash"], exit_code=3)
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 1
    log_text = review_log(cfg)
    assert "error: claude exited 3; start 0, peak 0, reads 1" in log_text, "a run cut short counts its acts"
    assert "0 question(s) reviewed, 0 unsure" in log_text
    assert [(r["reviews"], r["review_open"]) for r in question_rows(cfg)] == [(0, 0)]


@budget(load="subprocess", seconds=20)
def test_a_review_that_cannot_start_claude_records_why(world, tmp_path):
    """No claude executable (preflight refuses that run): the review fails and records the reason, not 'not run'."""
    cfg = copy.deepcopy(world.cfg)
    cfg["junk"]["claude_path"] = str(tmp_path / "none")
    with closing(db.connect(cfg)) as conn, pytest.raises(review_run.ReviewError, match="no executable"):
        review_run.run(cfg, conn)
    with closing(db.connect(cfg)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())
    assert "is no executable" in meta["junk-review.last_result"], "the reason Claude did not start is recorded"
    assert "junk-review.last_success" not in meta


@budget(load="subprocess", seconds=20)
def test_claude_may_read_only_the_candidates_folder_and_run_2_junk_commands(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, [])
    _, cfg = review_cmd(tmp_path, world.cfg, exe)
    (argv,) = dumps(tmp_path / "claude", "argv")
    allowed = argv[argv.index("--allowedTools") + 1 : argv.index("--add-dir")]
    candidates = review_run.rule_path(config.abs_path(cfg["paths"]["candidates"]))
    assert candidates.startswith("//"), "Read: the candidates folder only"
    assert allowed[0] == f"Read({candidates}/**)", "Read: the candidates folder only"
    assert [a.split(" junk ")[1] for a in allowed[1:]] == [
        "decide *)",
        "inspect *)",
    ], "the 2 determiner-only junk commands (no list, no show, no cut, no settle)"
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
    """Run a review whose Claude replies `reply`; return its exit code."""
    monkeypatch.setenv("MANGA_PIPELINE_LOGGING_LEVEL", "DEBUG")
    token = "tok-SECRET-4711"  # noqa: S105  # a fake test token
    cfg: Any = {**world.cfg, "junk": {**world.cfg["junk"], "claude_token": token}}
    exe = fake_claude(tmp_path / "claude", cfg, ["decide:content"], reply=reply)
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


@budget(load="subprocess", seconds=20)
def test_the_token_is_never_in_an_error(world, tmp_path, capsys, monkeypatch):
    reply = {"is_error": True, "subtype": "error_auth"}
    assert _review_hiding_the_token(world, tmp_path, capsys, monkeypatch, reply) == 1, "the review hit the error"


@budget(load="subprocess", seconds=20)
def test_the_review_child_sees_the_reviews_set_values(world: World, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, [])
    cfg: Any = {**world.cfg, "junk": {**world.cfg["junk"], "claude_path": str(exe)}}
    path = config_file(tmp_path, cfg)
    assert cli.main(["--config", str(path), "--set", "junk.ocr_workers=3", "junk", "review"]) == 0
    (child,) = [yaml.safe_load(p.read_bytes()) for p in sorted((tmp_path / "claude" / "dump").glob("config-*.yaml"))]
    assert child["junk"]["ocr_workers"] == 3, "Claude's junk commands run with the review's --set values"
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
    got = review_run.join_command(
        [r"C:\Python313\python.exe", "-m", "manga_pipeline.cli", "--config", r"F:\s\c 1.yaml"]
    )
    assert got == "C:/Python313/python.exe -m manga_pipeline.cli --config 'F:/s/c 1.yaml'", got


@budget(load="pure")
def test_the_prompt_is_version_26_determiner_only():
    """Prompt v26 is determiner-only: picture-read rule, official-credit guard, overlaid-on-panel rule, batching."""
    text = review_run.PROMPT.read_text(encoding="utf-8")
    flat = " ".join(text.split())
    assert "prompt version 26" in text
    assert "determiner only" in text
    assert "junk cut" not in text
    assert "junk settle" not in text
    assert "--keep-rest" not in text
    assert "{prefix} list" not in text
    assert "{prefix} show" not in text
    assert "NEVER answer `junk` from OCR text alone" in text
    assert "cut-off edge of a panel" in text
    assert "NEVER official credits" in text
    assert "MSTORYHUB" in text
    assert "Localization Produced by Kakao Ent." in flat
    assert (
        "except a localization-only credit line on a standalone anti-piracy,"
        " copyright-warning or reader-etiquette card or band, above"
    ) in flat
    assert "carrying an anti-piracy, copyright-warning or reader-etiquette notice" in flat
    assert "is `content`, not `contains-junk`" in flat
    assert "or anti-piracy lines bundled with official credits" not in flat
    assert "ALWAYS `contains-junk`" in flat
    assert "whereas a `spot` unit whose bounds hold only the mark stays `junk`" in flat
    assert "except the covered-head case directly above" in flat
    assert "bonus/spin-off" not in flat
    assert "ALWAYS read BOTH `unit.png` and `context.png`" in text
    assert "parallel" in text
    assert "contains-junk" in text
    assert "official next-chapter preview panels" in text
    assert "group sheet" in text
    for form in (
        "{prefix} decide --batch ID:content|junk|contains-junk|unsure[:SUBJECT[:ORIGIN]] [...]",
        "{prefix} decide ID [ID ...] content|junk|contains-junk|unsure [--subject SUBJECT] [--origin ORIGIN]",
        "{prefix} inspect CHAPTER [PAGE]",
    ):
        assert form in text, f"the prompt names the form {form!r}"


@budget(load="pure")
def test_claude_model_is_passed_when_set_and_omitted_when_empty(tmp_path):
    """junk.claude_model passes --model only when non-empty, and the child's config leaves it to the database."""
    exe = tmp_path / ("claude.cmd" if os.name == "nt" else "claude")
    exe.write_text("", encoding="utf-8")
    exe.chmod(0o755)
    base = base_cfg()
    base["junk"]["claude_path"] = str(exe)
    base["junk"]["claude_model"] = ""
    argv_default = review_run.command(base, "p")
    assert "--model" not in argv_default, argv_default
    base["junk"]["claude_model"] = "claude-sonnet-4-6"
    argv_model = review_run.command(base, "p")
    assert argv_model[-2:] == ["--model", "claude-sonnet-4-6"], argv_model
    assert "claude_model" not in review_run.child_config(base)["junk"], "a shared setting is in no config file"


@budget(load="pure")
def test_claude_saves_no_session_of_its_own(tmp_path):
    exe = tmp_path / ("claude.cmd" if os.name == "nt" else "claude")
    exe.write_text("", encoding="utf-8")
    exe.chmod(0o755)
    cfg = base_cfg()
    cfg["junk"]["claude_path"] = str(exe)
    argv = review_run.command(cfg, "p")
    assert "--no-session-persistence" in argv, argv


@budget(load="subprocess", seconds=30)
def test_review_preinjects_listing_and_show_details_and_preserves_literal_prefix_in_ocr(world, tmp_path):
    """Prompt stdin includes the listing and show blocks, without substituting literal {prefix} in OCR text."""
    with closing(db.connect(world.cfg)) as conn:
        folder = one(conn, "SELECT folder FROM question")
    info_path = config.abs_path(world.cfg["paths"]["candidates"]) / folder / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["text"] = "literal {prefix} in ocr"
    info_path.write_text(json.dumps(info), encoding="utf-8")
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:content"])
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0, dumps(tmp_path / "claude", "log")
    prompt = (tmp_path / "claude" / "dump" / "prompt-0.txt").read_text(encoding="utf-8")
    assert "## Questions to review" in prompt, prompt
    assert "## Question details" in prompt, prompt
    assert "text: literal {prefix} in ocr" in prompt, "manifest is appended after {prefix} substitution"
    (log,) = dumps(tmp_path / "claude", "log")
    assert [(e[0], e[1]) for e in log] == [("decide_batch", 0)], f"0 list/show calls needed: {log}"
    assert [(r["reviews"], r["review_open"]) for r in question_rows(cfg)] == [(1, 0)], "counted once"
    with closing(db.connect(cfg)) as conn:
        assert one(conn, "SELECT nature FROM decision") == "content"


@budget(load="db", seconds=15)
def test_review_handles_share_unreachable_during_manifest_build_and_empty_listing_race(world, tmp_path, monkeypatch):
    world.cfg["junk"]["claude_path"] = str(fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:content"]))
    with closing(db.connect(world.cfg)) as conn:
        monkeypatch.setattr(review, "format_listing", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(5, "share")))
        review_run.run(world.cfg, conn)
        last = one(conn, "SELECT value FROM meta WHERE key = 'junk-review.last_result'")
        assert last == "unreachable: share", last
        assert [(r["reviews"], r["review_open"]) for r in question_rows(world.cfg)] == [(0, 0)], "not counted"
        monkeypatch.setattr(review, "listing", lambda *_a, **_kw: [])
        review_run.run(world.cfg, conn)
        assert one(conn, "SELECT value FROM meta WHERE key = 'junk-review.last_result'") == "ok: nothing to review"


@budget(load="db", seconds=15)
@pytest.mark.parametrize(
    ("argv", "needle"),
    [
        ([], "junk decide takes"),
        (["1:junk"], "junk decide takes"),
        (["1:junk", "content"], "use --batch"),
        (["1", "bogus"], "verdict must be one of"),
        (["--batch", "badtoken"], "bad --batch item"),
        (["--batch", "1:junk", "1:content"], "named twice"),
        (["2", "content", "--batch", "1:junk"], "not positional arguments"),
    ],
    ids=[
        "empty",
        "single-batch-token-no-flag",
        "colon-id-no-flag",
        "bad-verdict",
        "bad-batch",
        "dup-id-batch",
        "mixed-pos",
    ],
)
def test_cli_junk_decide_refuses_malformed_inputs_with_exit_2(world, tmp_path, capsys, argv, needle):
    cfg_path = str(config_file(tmp_path, world.cfg))
    code = cli.main(["--config", cfg_path, "junk", "decide", *argv])
    err = capsys.readouterr().err
    assert code == 2, err
    assert needle in err, err


@budget(load="db", seconds=15)
def test_cli_junk_decide_batch_supports_repeated_flag(tmp_path, monkeypatch, capsys):
    s = Site(tmp_path, monkeypatch)
    s.download("Long", 2, cbz(seed="a", credit=True))
    s.download("Other", 2, cbz(seed="b", credit=True))
    s.parts()
    ids = [r[0] for r in s.rows("SELECT id FROM question ORDER BY id")]
    assert len(ids) == 2, ids
    cfg_path = str(config_file(tmp_path, s.cfg))
    code = cli.main(
        ["--config", cfg_path, "junk", "decide", "--batch", f"{ids[0]}:junk", "--batch", f"{ids[1]}:content"]
    )
    err = capsys.readouterr().err
    assert code == 0, err
    natures = dict(s.rows("SELECT command, nature FROM decision ORDER BY id"))
    assert natures == {f"question {ids[0]}": "junk", f"question {ids[1]}": "content"}, natures


def kept(cfg, tmp_path):
    cfg["logging"]["dir"] = str(tmp_path / "logs")
    logs.setup(cfg, "junk-review")
    return tmp_path / "logs" / "junk-review.transcript.log"


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@budget(load="db", seconds=15)
def test_a_review_keeps_its_transcript_whole_but_images_and_the_token(world, tmp_path, monkeypatch):
    tok = "sk-ant-oat-transcript-123"
    world.cfg["junk"]["claude_path"] = str(fake_claude(tmp_path / "claude", world.cfg, []))
    world.cfg["junk"]["claude_token"] = tok
    path = kept(world.cfg, tmp_path)
    image = "A" * 500
    said = {"text": f"echo {tok}", tok: "key", "data": "B" * 300_000}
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
    assert "## Questions to review" in got[0]["prompt"], "the 1st record is the whole prompt, with the manifest"
    assert [list(r)[1] for r in got] == ["prompt", "line", "line", "line", "stderr"], got
    line = got[1]["line"]
    assert line["message"]["content"][0]["content"][0]["source"]["data"] == "<omitted 500 characters>"
    assert line["tool_use_result"]["file"]["base64"] == "<omitted 500 characters>"
    assert line["message"]["content"][0]["content"][1] == {
        "text": "echo [REDACTED]",
        "[REDACTED]": "key",
        "data": "B" * 300_000,
    }
    assert got[2]["line"] == "not json [REDACTED]"
    assert got[4]["stderr"] == "warning [REDACTED]\n"


@budget(load="db", seconds=15)
def test_a_timed_out_review_keeps_its_transcript_and_no_empty_stderr(world, tmp_path, monkeypatch):
    world.cfg["junk"]["claude_path"] = str(fake_claude(tmp_path / "claude", world.cfg, []))
    path = kept(world.cfg, tmp_path)

    def write_then_timeout(*_a, **kw):
        kw["stdout"].write(b'{"type":"assistant","message":{"id":"m1","content":[]}}\n')
        raise review_run.subprocess.TimeoutExpired(["claude"], world.cfg["junk"]["review_timeout_minutes"] * 60)

    monkeypatch.setattr(review_run, "_run_claude", write_then_timeout)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="killed after"):
        review_run.run(world.cfg, conn)
    assert [list(r)[1] for r in records(path)] == ["prompt", "line"]


@budget(load="subprocess", seconds=20)
def test_a_review_that_cannot_start_claude_keeps_no_transcript(world, tmp_path):
    cfg = copy.deepcopy(world.cfg)
    cfg["junk"]["claude_path"] = str(tmp_path / "none")
    path = kept(cfg, tmp_path)
    with closing(db.connect(cfg)) as conn, pytest.raises(review_run.ReviewError, match="no executable"):
        review_run.run(cfg, conn)
    assert not path.exists()


@budget(load="db", seconds=15)
def test_timeout_with_zero_json_lines_counts_no_review(world, tmp_path, monkeypatch):
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:content"])
    world.cfg["junk"]["claude_path"] = str(exe)

    def raise_timeout(*_a, **_kw):
        raise review_run.subprocess.TimeoutExpired(["claude"], world.cfg["junk"]["review_timeout_minutes"] * 60)

    monkeypatch.setattr(review_run, "_run_claude", raise_timeout)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="killed after"):
        review_run.run(world.cfg, conn)
    assert [(r["reviews"], r["review_open"]) for r in question_rows(world.cfg)] == [(0, 0)]


@budget(load="db", seconds=15)
def test_timeout_after_json_lines_counts_no_review(world, tmp_path, monkeypatch):
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:content"])
    world.cfg["junk"]["claude_path"] = str(exe)

    def write_then_timeout(*_a, **kw):
        kw["stdout"].write(b'{"type":"assistant","message":{"id":"m1","content":[]}}\n')
        kw["stderr"].write(b"timed out stderr\n")
        raise review_run.subprocess.TimeoutExpired(["claude"], world.cfg["junk"]["review_timeout_minutes"] * 60)

    monkeypatch.setattr(review_run, "_run_claude", write_then_timeout)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="timed out stderr"):
        review_run.run(world.cfg, conn)
    assert [(r["reviews"], r["review_open"]) for r in question_rows(world.cfg)] == [(0, 0)]


@budget(load="db", seconds=15)
def test_is_error_and_stderr_capture_do_not_burn_review_limit(world, tmp_path, monkeypatch):
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:content"])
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
    assert [(r["reviews"], r["review_open"]) for r in question_rows(world.cfg)] == [(0, 0)]
    with closing(db.connect(world.cfg)) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key = 'junk-review.first_start'").fetchone() is not None

    def fake_crash_stderr(*_a, **kw):
        kw["stderr"].write(b"fatal: OAuth token expired\n")
        return review_run.subprocess.CompletedProcess(["claude"], 2)

    monkeypatch.setattr(review_run, "_run_claude", fake_crash_stderr)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="OAuth token expired"):
        review_run.run(world.cfg, conn)
    assert [(r["reviews"], r["review_open"]) for r in question_rows(world.cfg)] == [(0, 0)]


@budget(load="db", seconds=15)
def test_claude_token_scrubbed_across_boundary_straddling_stderr_denials_and_subtype(
    world, tmp_path, monkeypatch, caplog
):
    tok = "sk-ant-oat-secret-987654321"
    exe = fake_claude(tmp_path / "claude", world.cfg, ["decide_batch:content"])
    world.cfg["junk"]["claude_path"] = str(exe)
    world.cfg["junk"]["claude_token"] = tok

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
    assert tok[len(tok) // 2 :] not in msg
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
    assert tok not in caplog.text
    assert "[REDACTED]" in caplog.text

    world.cfg["junk"]["claude_token"] = ""

    def fake_plain(*_a, **kw):
        kw["stderr"].write(b"plain failure message\n")
        return review_run.subprocess.CompletedProcess(["claude"], 2)

    monkeypatch.setattr(review_run, "_run_claude", fake_plain)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="plain failure message"):
        review_run.run(world.cfg, conn)


@budget(load="pure")
def test_rule_path_handles_windows_drive_unc_and_posix_paths():
    assert review_run.rule_path(PureWindowsPath("F:/share/candidates")) == "//f/share/candidates"
    assert review_run.rule_path(PureWindowsPath("//server/share/candidates")) == "//server/share/candidates"
    assert review_run.rule_path(PurePosixPath("/mnt/share/candidates")) == "//mnt/share/candidates"


@budget(load="pure")
def test_review_run_coalesces_null_json_fields():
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
    assert review_run.acts(lines) == "reads 0"
    reply = json.loads('{"type": "result", "usage": null, "modelUsage": null, "duration_ms": null}')
    assert review_run.usage(lines, reply) == "0 s, 0 tokens, start 0, peak 0 of 0"


@budget(load="pure")
def test_claude_command_isolates_mcp_config_and_setting_sources(tmp_path):
    exe = tmp_path / ("claude.cmd" if os.name == "nt" else "claude")
    exe.write_text("", encoding="utf-8")
    exe.chmod(0o755)
    cfg = base_cfg()
    cfg["junk"]["claude_path"] = str(exe)
    argv = review_run.command(cfg, "p")
    assert "--strict-mcp-config" in argv
    assert "--setting-sources" in argv
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert "--disable-slash-commands" in argv


@budget(load="db", seconds=15)
def test_run_claude_starts_new_session_and_kills_process_group_on_posix_timeout(world, tmp_path, monkeypatch):
    world.cfg["junk"]["claude_path"] = str(fake_claude(tmp_path / "claude", world.cfg, []))
    monkeypatch.setattr(review_run.sys, "platform", "linux")
    killed: list[tuple[int, int]] = []
    started: list[dict[str, object]] = []
    monkeypatch.setattr(review_run.os, "killpg", lambda pid, sig: killed.append((pid, sig)), raising=False)
    monkeypatch.setattr(review_run.signal, "SIGKILL", 9, raising=False)

    now = [0.0]
    monkeypatch.setattr(review_run, "_clock", lambda: now[0])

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

        def wait(self, timeout=None):
            if timeout is not None:
                now[0] += timeout + 1
                raise review_run.subprocess.TimeoutExpired(self.cmd, timeout)
            return self.returncode

    monkeypatch.setattr(review_run.subprocess, "Popen", FakePopen)
    with closing(db.connect(world.cfg)) as conn, pytest.raises(review_run.ReviewError, match="killed after"):
        review_run.run(world.cfg, conn)
    assert started
    assert started[0].get("start_new_session") is True
    assert killed == [(4242, 9)]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@budget(load="subprocess", seconds=20)
def test_timeout_kills_sleeping_child_in_claudes_process_group(tmp_path):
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
    prompt = tmp_path / "prompt.md"
    prompt.write_text("hi", encoding="utf-8")
    outcome = review_run.launch(
        review_run.Call([str(exe)], {}, prompt, "junk", "s1", "", tmp_path / "out", tmp_path / "cwd", timeout_s=3)
    )
    assert "killed after 3 s" in outcome.status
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


@budget(load="subprocess", seconds=20)
def test_junk_reviews_argv_and_prompt_are_determiner_only(world, tmp_path):
    exe = fake_claude(tmp_path / "claude", world.cfg, [])
    code, cfg = review_cmd(tmp_path, world.cfg, exe)
    assert code == 0, dumps(tmp_path / "claude", "log")
    (argv,) = dumps(tmp_path / "claude", "argv")
    (env,) = dumps(tmp_path / "claude", "env")
    decider = next(a for a in argv if a.startswith("Bash(") and a.endswith(" decide *)"))
    prefix = decider[len("Bash(") : -len(" decide *)")]
    child = Path(env[review_run.CHILD_CONFIG_VARIABLE])
    expected = review_run.join_command([sys.executable, "-m", "manga_pipeline.cli", "junk"])
    assert prefix == expected
    assert "--config" not in prefix
    candidates_dir = str(config.abs_path(cfg["paths"]["candidates"]))
    assert argv == [
        "-p",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--output-format",
        "stream-json",
        "--verbose",
        "--permission-prompts",
        "none",
        "--tools",
        "Read,Bash",
        "--allowedTools",
        f"Read({review_run.rule_path(candidates_dir)}/**)",
        f"Bash({prefix} decide *)",
        f"Bash({prefix} inspect *)",
        "--add-dir",
        candidates_dir,
        *(["--model", cfg["junk"]["claude_model"].strip()] if cfg["junk"]["claude_model"].strip() else []),
        "--system-prompt-file",
        str(child.parent / f"{child.stem}.system.md"),
    ]
    assert not (child.parent / f"{child.stem}.system.md").exists(), "system prompt temp file is unlinked after launch"
    system_text = (tmp_path / "claude" / "dump" / "system-0.txt").read_bytes().decode("utf-8")
    head = review_run.PROMPT.read_text(encoding="utf-8").replace("{prefix}", prefix)
    assert system_text == head
    assert "in the user message" in " ".join(system_text.split())
    assert "at the bottom of this prompt" not in " ".join(system_text.split())
    prompt = (tmp_path / "claude" / "dump" / "prompt-0.txt").read_bytes().decode("utf-8")
    assert prompt.startswith("## Questions to review\n\n")
    assert prompt.endswith("\n")


@budget(load="subprocess", seconds=20)
def test_launch_runs_a_session_in_its_folders_and_returns_claudes_final_text(tmp_path):
    cfg = base_cfg()
    cfg["paths"]["scratch"] = str(tmp_path / "scratch")
    scratch = tmp_path / "scratch"
    (scratch / "junk-review").mkdir(parents=True)
    (scratch / "junk-review" / "x.yaml").write_bytes(b"{}")
    reply = {"is_error": False, "num_turns": 2, "permission_denials": [], "result": '{"files": []}'}
    exe = fake_claude(tmp_path / "claude", cfg, [], reply=reply)
    cfg["junk"]["claude_path"] = str(exe)
    prompt = tmp_path / "prompt.md"
    prompt.write_bytes(b"run {prefix} now")
    work, out = tmp_path / "work", tmp_path / "out"
    cmd = review_run.claude_command(cfg, ["Bash(p preview *)"], [work, tmp_path / "more"])
    env = review_run.child_env("t", "s1", scratch / "junk-review" / "x.yaml")
    outcome = review_run.launch(review_run.Call(cmd, env, prompt, "p", "s1", "M", out, work, timeout_s=60))
    assert outcome == review_run.Outcome(outcome.status, ran=True, text='{"files": []}'), outcome
    assert outcome.status.startswith("ok: 2 turn(s)"), outcome
    (argv,) = dumps(tmp_path / "claude", "argv")
    assert argv[argv.index("--allowedTools") + 1 : argv.index("--add-dir")] == ["Bash(p preview *)"], argv
    assert argv[argv.index("--add-dir") + 1 : argv.index("--system-prompt-file")] == [str(work), str(tmp_path / "more")]
    assert (tmp_path / "claude" / "dump" / "system-0.txt").read_bytes() == b"run p now"
    assert (tmp_path / "claude" / "dump" / "prompt-0.txt").read_bytes() == b"M\n"
    assert not (out / "s1.system.md").exists(), "system prompt temp file is unlinked after launch"
    assert (out / "s1.jsonl").is_file()
    review_run.launch(review_run.Call(cmd, env, prompt, "p", "s2", "", out, work, timeout_s=60))
    assert (tmp_path / "claude" / "dump" / "prompt-1.txt").read_bytes() == b"Begin.\n"
    assert not (out / "s2.system.md").exists()


@budget(load="db")
def test_review_run_syncs_embeddings_on_held_and_ran_and_swallows_errors(tmp_path, monkeypatch):
    """`review_run.run` syncs embeddings after cleanup (even when held) and again after Claude ran; errors warn."""
    site = Site(tmp_path, monkeypatch)
    site.cfg["junk"]["ml_model"] = "clip_test"
    sync_calls: list[int] = []
    mode = "ok"

    def fake_sync(_cfg: config.Config, _conn: db.Connection, options: ml_embeddings.SyncOptions | None = None) -> int:
        sync_calls.append(1)
        if options is not None and options.on_progress is not None:
            options.on_progress(1, 1, 1)
        if mode == "unreachable":
            svc = "ml_model"
            raise errors.Unreachable(svc, "down")
        if mode == "oserror":
            msg = "share vanished"
            raise OSError(msg)
        if mode == "valueerror":
            msg = "bad manifest"
            raise ValueError(msg)
        return 1

    monkeypatch.setattr(ml_embeddings, "sync_missing", fake_sync)
    monkeypatch.setattr(review_run, "_run_cleanup", lambda _cfg, _conn: True)

    # 1. Held early return still runs sync once.
    monkeypatch.setattr(review_run, "_held", lambda _cfg, _conn: "nothing waiting")
    with closing(db.connect(site.cfg)) as conn:
        review_run.run(site.cfg, conn)
    assert len(sync_calls) == 1

    # 2. Claude-ran path syncs both before and after the session.
    sync_calls.clear()
    monkeypatch.setattr(review_run, "_held", lambda _cfg, _conn: None)
    monkeypatch.setattr(
        review_run, "_run_session", lambda _cfg, _conn, _folder, _rid, _hb: ("ok: 1 turn(s)", True, False)
    )
    with closing(db.connect(site.cfg)) as conn:
        review_run.run(site.cfg, conn)
    assert len(sync_calls) == 2

    # 3. Sync errors (Unreachable, OSError, ValueError) are swallowed with a warning.
    monkeypatch.setattr(review_run, "_held", lambda _cfg, _conn: "nothing waiting")
    for err in ("unreachable", "oserror", "valueerror"):
        mode = err
        with closing(db.connect(site.cfg)) as conn:
            review_run.run(site.cfg, conn)

    # 4. Empty ml_model skips sync_missing completely.
    sync_calls.clear()
    site.cfg["junk"]["ml_model"] = ""
    mode = "ok"
    with closing(db.connect(site.cfg)) as conn:
        review_run.run(site.cfg, conn)
    assert sync_calls == []


@budget(load="pure")
def test_show_lines_deduplicates_non_empty_removed_lists_only(tmp_path, monkeypatch):
    """`seen_removed` deduplicates identical non-empty `(chapter, removed)` lists and skips empty lists."""
    cfg = copy.deepcopy(base_cfg())
    cfg["paths"]["candidates"] = str(tmp_path / "cand")
    cand = tmp_path / "cand"

    def _make_q(qid: int, folder: str, chapter: int, removed: list[dict[str, Any]]) -> question_store.QuestionRow:
        d = cand / folder
        d.mkdir(parents=True, exist_ok=True)
        info = {
            "series": "Alpha",
            "unit_kind": "block",
            "ground": "own",
            "zone": "head",
            "reasons": ["r"],
            "text": "t",
            "wording": None,
            "unit_height": 100,
            "chapters": 1,
            "position": {"chapter": chapter, "page": 0, "rows": [0, 100], "box": None, "height": 100},
            "removed": removed,
            "cited": [],
            "page_end": None,
            "semantic_own_series": False,
        }
        (d / "info.json").write_text(json.dumps(info), encoding="utf-8")
        return question_store.QuestionRow(
            id=qid,
            series_key="Alpha",
            key_kind="signature",
            key_value=f"sig-{qid}",
            unsure=False,
            offered=False,
            reasons=("r",),
            folder=folder,
            closed_at=None,
            reviews=0,
            review_id=None,
            review_open=0,
            meta=question_store.QuestionMeta(unit_kind="block"),
        )

    monkeypatch.setattr(show, "waiting_line", lambda _conn, _row: "waiting chapters 0: none")
    monkeypatch.setattr(show, "seen_line", lambda _conn, _row: "seen in 0 chapters: none")
    r_same = [{"start": 0, "end": 50, "label": "removed 0:50 decision 1"}]
    r_diff = [{"start": 0, "end": 80, "label": "removed 0:80 decision 2"}]
    q1 = _make_q(1, "q1", 10, r_same)
    q2 = _make_q(2, "q2", 10, r_same)
    q3 = _make_q(3, "q3", 10, r_diff)
    q4 = _make_q(4, "q4", 10, [])
    q5 = _make_q(5, "q5", 10, [])

    seen: dict[tuple[int, tuple[str, ...]], int] = {}
    fake_conn: Any = None
    out = [show.lines(cfg, fake_conn, q, seen_removed=seen) for q in (q1, q2, q3, q4, q5)]
    assert "removed 0:50 decision 1" in out[0]
    assert "removed: same as question 1" in out[1]
    assert "removed 0:80 decision 2" in out[2]
    assert not any(line.startswith("removed") for line in out[3])
    assert not any(line.startswith("removed") for line in out[4])


@budget(load="pure")
def test_child_config_env_guards(tmp_path, monkeypatch, capsys):
    """CLI guards refuse --config with MANGA_JUNK_CHILD_CONFIG, empty value, and bare session IDs."""
    other = tmp_path / "other.yaml"
    other.write_bytes(b"{}")

    monkeypatch.setenv(review_run.CHILD_CONFIG_VARIABLE, str(other))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--config", str(other), "junk", "list"])
    assert exc.value.code == 2
    assert "--config is refused" in capsys.readouterr().err

    monkeypatch.setenv(review_run.CHILD_CONFIG_VARIABLE, "")
    with pytest.raises(SystemExit) as exc:
        cli.main(["junk", "list"])
    assert exc.value.code == 2
    assert "must not be empty" in capsys.readouterr().err

    monkeypatch.delenv(review_run.CHILD_CONFIG_VARIABLE)
    for var in (review.REVIEW_ID_VARIABLE, resolver_store.RESOLVE_ID_VARIABLE):
        monkeypatch.setenv(var, "sess-1")
        with pytest.raises(SystemExit) as exc:
            cli.main(["junk", "list"])
        assert exc.value.code == 2
        assert review_run.CHILD_CONFIG_VARIABLE in capsys.readouterr().err
        monkeypatch.delenv(var)

    # Valid MANGA_JUNK_CHILD_CONFIG alone (without --config) passes the guard and is passed to load_machine.
    seen: list[Path | None] = []
    real_load = cli.config.load_machine
    monkeypatch.setattr(
        cli.config, "load_machine", lambda p, **kw: (seen.append(Path(p) if p else None), real_load(None, **kw))[1]
    )

    def _stub_open(*_args, **_kw):
        msg = "stub"
        raise db.NoDatabaseError(msg)

    monkeypatch.setattr(cli.db, "open_database", _stub_open)
    monkeypatch.setenv(review_run.CHILD_CONFIG_VARIABLE, str(other))
    assert cli.main(["junk", "list"]) == 4
    assert seen == [other]
    assert "stub" in capsys.readouterr().err


@budget(load="db", seconds=15)
def test_review_run_forwards_configured_timeout_minutes_in_seconds(world, tmp_path, monkeypatch):
    world.cfg["junk"]["claude_path"] = str(fake_claude(tmp_path / "claude", world.cfg, []))
    world.cfg["junk"]["review_timeout_minutes"] = 23
    seen_timeouts: list[int] = []

    def fake_launch(call: review_run.Call) -> review_run.Outcome:
        seen_timeouts.append(call.timeout_s)
        return review_run.Outcome("ok: 1 turn(s)", ran=True, text="ok")

    monkeypatch.setattr(review_run, "launch", fake_launch)
    with closing(db.connect(world.cfg)) as conn:
        review_run.run(world.cfg, conn)
    assert seen_timeouts == [23 * 60]


@budget(load="subprocess", seconds=15)
def test_run_claude_polls_growth_and_silence_and_cleans_stdin(tmp_path, monkeypatch):
    """Output growth fires `on_progress`, silence fires `check_alive`, and `.stdin` is removed on exit."""
    monkeypatch.setattr(review_run, "CLAUDE_POLL_S", 0.05)
    script = tmp_path / "talk_claude.py"
    script.write_text(
        "import json, sys, time\n"
        "prompt = sys.stdin.read()\n"
        "time.sleep(0.08)\n"
        "sys.stdout.write(json.dumps({'type': 'assistant', 'message': {'id': 'm1', 'content': []}}) + '\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(0.18)\n"
        "msg = {'type': 'result', 'num_turns': 1, 'is_error': False, 'result': prompt.strip()}\n"
        "sys.stdout.write(json.dumps(msg) + '\\n')\n"
        "sys.stdout.flush()\n",
        encoding="utf-8",
    )
    prompt = tmp_path / "prompt.md"
    prompt.write_text("sys", encoding="utf-8")
    out_dir = tmp_path / "out"
    events: list[str] = []
    outcome = review_run.launch(
        review_run.Call(
            [sys.executable, str(script)],
            {},
            prompt,
            "junk",
            "poll1",
            "hello",
            out_dir,
            tmp_path / "cwd",
            timeout_s=10,
            on_progress=lambda: events.append("progress"),
            check_alive=lambda: events.append("alive"),
        )
    )
    assert outcome.status.startswith("ok:"), outcome.status
    assert outcome.text == "hello"
    assert "progress" in events, events
    assert "alive" in events, events
    assert not (out_dir / "poll1.stdin").exists()


@budget(load="subprocess", seconds=15)
def test_run_claude_kills_on_db_error_and_survives_lock_not_available(tmp_path, monkeypatch, caplog):
    """`LockNotAvailable` leaves Claude running; `db.OperationalError` from `check_alive` kills it and cleans stdin."""
    monkeypatch.setattr(review_run, "CLAUDE_POLL_S", 0.05)
    script = tmp_path / "wait_claude.py"
    script.write_text(
        "import json, sys, time\n"
        "sys.stdout.write('step\\n'); sys.stdout.flush()\n"
        "time.sleep(0.18)\n"
        "sys.stdout.write(json.dumps({'type': 'result', 'num_turns': 1, 'is_error': False}) + '\\n')\n"
        "sys.stdout.flush()\n",
        encoding="utf-8",
    )
    prompt = tmp_path / "prompt.md"
    prompt.write_text("sys", encoding="utf-8")
    out_dir = tmp_path / "out"

    # 1. Real Heartbeat hitting LockNotAvailable leaves Claude running to completion.
    seen_lock: list[int] = []

    def lock_busy(_conn):
        seen_lock.append(1)
        msg = "write lock timeout"
        raise db.LockNotAvailable(msg)

    monkeypatch.setattr(workflow.db, "transaction", lock_busy)
    fake_conn: Any = None
    hb = workflow.Heartbeat(fake_conn, "junk-review", interval_s=0.0)
    with caplog.at_level("WARNING", logger="manga_pipeline.workflow"):
        ok = review_run.launch(
            review_run.Call(
                [sys.executable, str(script)],
                {},
                prompt,
                "junk",
                "lock1",
                "hi",
                out_dir,
                tmp_path / "cwd",
                timeout_s=10,
                on_progress=hb.beat,
            )
        )
    assert ok.status.startswith("ok:"), ok.status
    assert seen_lock
    assert "heartbeat skipped (write lock busy)" in caplog.text
    assert not (out_dir / "lock1.stdin").exists()

    # 2. OperationalError from check_alive kills Claude and cleans up `.stdin`.
    quiet = tmp_path / "quiet_claude.py"
    quiet.write_text("import time; time.sleep(10)\n", encoding="utf-8")

    def boom_alive() -> None:
        msg = "terminating connection"
        raise db.OperationalError(msg)

    with pytest.raises(db.OperationalError, match="terminating connection"):
        review_run.launch(
            review_run.Call(
                [sys.executable, str(quiet)],
                {},
                prompt,
                "junk",
                "dead1",
                "hi",
                out_dir,
                tmp_path / "cwd",
                timeout_s=10,
                check_alive=boom_alive,
            )
        )
    assert not (out_dir / "dead1.stdin").exists()
