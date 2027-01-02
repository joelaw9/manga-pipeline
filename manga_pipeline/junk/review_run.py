"""`junk review` (SPEC "Junk decisions", review): starts `claude -p` when some question is reviewable.

It exits at once when none is, or when fewer than `junk.review_min` are and the oldest has waited less than
`junk.review_max_wait_minutes`.

Claude's environment is built from nothing: OS variables, `CLAUDE_CODE_OAUTH_TOKEN`, `review.REVIEW_ID_VARIABLE`, and
`CHILD_CONFIG_VARIABLE`. Claude's `junk` commands read that redacted copy of this machine's settings (every secret set
to null and every path absolute, written to `<paths.scratch>/junk-review/<id>.yaml`; `--config` is refused when
`CHILD_CONFIG_VARIABLE` is set), and the shared settings from the database. Claude is a determiner
only: it may read the candidates folder and run `decide` and `inspect` — nothing else (no `cut`, no `settle`).
"""

import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import timedelta
from pathlib import Path, PurePath
from typing import IO, Literal, NamedTuple, TypedDict

import yaml

from manga_pipeline import config, db, errors, workflow
from manga_pipeline.junk import groups, ml_embeddings, question_store, review, show

log = logging.getLogger(__name__)
transcript = logging.getLogger("manga_pipeline.transcript")  # the transcript file's logger (SPEC "Logging")

type Json = dict[str, Json] | list[Json] | str | int | float | bool | None

STDERR_TAIL = 500  # max characters of Claude's stderr appended to an error result
CLAUDE_POLL_S = 60.0  # max seconds between Claude poll wakes for progress/liveness checks
PROMPT = Path(__file__).with_name("review_prompt.md")
CHILD_CONFIG_VARIABLE = "MANGA_JUNK_CHILD_CONFIG"
PATH_KEYS: tuple[tuple[Literal["logging"], Literal["dir"]], ...] = (("logging", "dir"),)
_clock = time.monotonic  # Claude poll deadline clock (patched in tests)


class ReviewError(errors.CommandError):
    """Claude's run failed (non-zero exit, an error result, a refused tool call, or the time limit)."""


class Usage(TypedDict, total=False):
    """The token counts of 1 API call (a message's usage) or of the whole run (the result's)."""

    input_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    output_tokens: int


class ToolInput(TypedDict, total=False):
    """The fields junk review reads of a tool use's input: a Read's path."""

    file_path: str


class ContentBlock(TypedDict, total=False):
    """The fields junk review reads of an assistant message's content block: a tool use's id, tool and input."""

    type: str
    id: str
    name: str
    input: ToolInput


class Message(TypedDict, total=False):
    """The fields junk review reads of an assistant message: its id, its usage and its content blocks."""

    id: str
    usage: Usage
    content: list[ContentBlock]


class ModelUsage(TypedDict, total=False):
    """The field junk review reads of a model's usage in the result: its context window."""

    contextWindow: int


class ClaudeReply(TypedDict, total=False):
    """The fields junk review reads of the lines `claude -p --output-format stream-json` prints."""

    type: str
    message: Message
    permission_denials: list[object]
    is_error: bool
    subtype: str
    num_turns: int
    duration_ms: int
    usage: Usage
    modelUsage: dict[str, ModelUsage]
    result: str


def child_config(cfg: config.Config) -> config.MachineConfig:
    """Return this machine's settings with every secret null and every configured path absolute."""
    out = config.only_machine(cfg)
    for section, name in config.secret_keys():
        out[section][name] = None
    for section, name in PATH_KEYS:
        out[section][name] = str(config.abs_path(out[section][name]))
    for name, value in out["paths"].items():
        if isinstance(value, str):
            out["paths"][name] = str(config.abs_path(value))
    return out


def base_env(
    token: str | None,
    extra: Mapping[str, str],
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return Claude's minimal OS environment, PYTHONPATH, OAuth token, and caller `extra` variables."""
    if token is None:
        msg = "junk.claude_token is not set: Claude cannot log in"
        raise ReviewError(msg)
    environ = os.environ if environ is None else environ
    names = config.OS_VARIABLES + (config.WINDOWS_VARIABLES if os.name == "nt" else ())
    env = {n: environ[n] for n in names if n in environ}
    env["PYTHONPATH"] = str(config.ROOT)
    env["CLAUDE_CODE_OAUTH_TOKEN"] = token
    env.update(extra)
    return env


def child_env(
    token: str | None,
    review_id: str,
    child_config_path: Path,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return Claude's environment: OS variables, PYTHONPATH, token, review id, and child config path."""
    return base_env(
        token,
        {
            review.REVIEW_ID_VARIABLE: review_id,
            CHILD_CONFIG_VARIABLE: str(child_config_path),
        },
        environ,
    )


def join_command(parts: Iterable[str]) -> str:
    """Return a command line as Claude's Bash tool reads it (POSIX shell with forward slashes)."""
    return shlex.join(p.replace("\\", "/") for p in parts)


def rule_path(path: str | PurePath) -> str:
    """Return an absolute path as a Claude Code permission rule writes it."""
    p = path if isinstance(path, PurePath) else Path(path)
    if p.drive.endswith(":"):
        return "//" + p.drive[0].lower() + p.as_posix()[len(p.drive) :]
    posix = p.as_posix()
    return posix if posix.startswith("//") else "/" + posix


def command(cfg: config.Config, prefix: str) -> list[str]:
    """Return junk review's claude -p command line (determiner-only: `decide`, `inspect`)."""
    candidates_dir = config.abs_path(cfg["paths"]["candidates"])
    allowed = [
        f"Read({rule_path(candidates_dir)}/**)",
        f"Bash({prefix} decide *)",
        f"Bash({prefix} inspect *)",
    ]
    return claude_command(cfg, allowed, [candidates_dir])


def claude_command(
    cfg: config.Config, allowed: Sequence[str], add_dirs: Sequence[Path], *, model: str | None = None
) -> list[str]:
    """Return a claude -p command line allowing `allowed` and reading `add_dirs`."""
    claude = shutil.which(cfg["junk"]["claude_path"])
    if claude is None:
        msg = f"junk.claude_path {cfg['junk']['claude_path']!r} is no executable"
        raise ReviewError(msg)
    argv = [
        claude,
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
        *allowed,
        "--add-dir",
        *map(str, add_dirs),
    ]
    chosen = cfg["junk"]["claude_model"] if model is None else model
    if chosen := chosen.strip():
        argv.extend(["--model", chosen])
    return argv


def record_run_meta(
    conn: db.Connection,
    owner: str,
    values: Iterable[tuple[str, str]],
    *,
    first_start: str | None = None,
    clear_first_start: bool = False,
) -> None:
    """Persist `<owner>.*` run metadata keys (and optional `first_start` set/clear) in 1 transaction."""
    with db.transaction(conn):
        db.meta_set_many(conn, [(f"{owner}.{k}", v) for k, v in values])
        if first_start is not None:
            db.meta_set_if_absent(conn, f"{owner}.first_start", first_start)
        if clear_first_start:
            db.meta_delete(conn, f"{owner}.first_start")


def check_conn_alive(conn: db.Connection) -> Callable[[], None]:
    """Return a lock-free liveness check so a terminated DB session interrupts silent Claude polls."""

    def _check() -> None:
        conn.execute("SELECT 1")

    return _check


def record_session_end(
    conn: db.Connection,
    owner: str,
    result: str,
    *,
    ok: bool | None = None,
    write_end: bool = True,
) -> bool:
    """Record `last_heartbeat`, `last_result` (optional `last_end`, and `last_success` when ok); return `is_ok`."""
    end = db.now(conn)
    is_ok = result.startswith("ok") if ok is None else ok
    pairs = [("last_heartbeat", end), ("last_result", result)]
    if write_end:
        pairs.append(("last_end", end))
    if is_ok:
        pairs.append(("last_success", end))
    record_run_meta(conn, owner, pairs, clear_first_start=is_ok)
    return is_ok


def prepare_child_cli(cfg: config.Config, folder: Path, session_id: str) -> tuple[str, Path]:
    """Create `folder`, write redacted child config YAML `<session_id>.yaml`, and return `(cli_prefix, child_path)`."""
    folder.mkdir(parents=True, exist_ok=True)
    child = folder / f"{session_id}.yaml"
    child.write_bytes(yaml.safe_dump(child_config(cfg), sort_keys=False).encode("utf-8"))
    prefix = join_command([sys.executable, "-m", "manga_pipeline.cli", "junk"])
    return prefix, child


class Call(NamedTuple):
    """1 `claude -p` session's inputs."""

    cmd: Sequence[str]
    env: Mapping[str, str]
    prompt: Path
    prefix: str
    session_id: str
    manifest: str
    out: Path
    cwd: Path
    timeout_s: int
    on_progress: Callable[[], object] | None = None
    check_alive: Callable[[], object] | None = None


class Outcome(NamedTuple):
    """How a session ended."""

    status: str
    ran: bool
    text: str | None


def _build_manifest(
    cfg: config.Config,
    conn: db.Connection,
    rows: Sequence[question_store.QuestionRow],
    review_id: str,
) -> str:
    """Format the pre-injected listing and `show` details for `rows`, writing near-group sheets."""
    seen_removed: dict[tuple[int, tuple[str, ...]], int] = {}
    with workflow.share_errors():
        list_lines = review.format_listing(cfg, conn, rows, review_id)
        details = ["\n".join(show.lines(cfg, conn, r, seen_removed=seen_removed)) for r in rows]
    return "## Questions to review\n\n" + "\n".join(list_lines) + "\n\n## Question details\n\n" + "\n\n".join(details)


def _run_session(
    cfg: config.Config,
    conn: db.Connection,
    folder: Path,
    review_id: str,
    hb: workflow.Heartbeat,
) -> tuple[str, bool, bool]:
    """Build config, list questions, build manifest, and invoke Claude; returns `(result, ran, unreachable)`."""
    prefix, child_cfg = prepare_child_cli(cfg, folder, review_id)
    try:
        cmd = command(cfg, prefix)
        env = child_env(cfg["junk"]["claude_token"], review_id, child_cfg)
    except ReviewError as e:
        return f"error: {e}", False, False
    rows = review.listing(conn, cfg, review_id)
    if not rows:
        log.info("junk review: no question to review")
        return "ok: nothing to review", False, False
    try:
        manifest = _build_manifest(cfg, conn, rows, review_id)
    except workflow.Unreachable as e:
        log.warning("junk review: unreachable (%s), review ended", e)
        return f"unreachable: {e.service}", False, True
    cwd = config.abs_path(cfg["paths"]["candidates"])
    timeout_s = cfg["junk"]["review_timeout_minutes"] * 60
    outcome = launch(
        Call(
            cmd,
            env,
            PROMPT,
            prefix,
            review_id,
            manifest,
            folder,
            cwd,
            timeout_s=timeout_s,
            on_progress=hb.beat,
            check_alive=check_conn_alive(conn),
        )
    )
    return outcome.status, outcome.ran, False


def _held(cfg: config.Config, conn: db.Connection) -> str | None:
    """Return why no review starts, as its ok result, or None (SPEC "Junk decisions", review: the minimum)."""
    rows = review.reviewable(conn, cfg)
    if not rows:
        return "ok: nothing to review"
    least = int(cfg["junk"]["review_min"])
    if len(rows) >= least:
        return None
    oldest_row = conn.execute(
        "SELECT min(created_at) FROM question WHERE id = ANY(%s)",
        ([r.id for r in rows],),
    ).fetchone()
    if (
        oldest_row is not None
        and oldest_row[0] is not None
        and workflow.after(str(oldest_row[0]), timedelta(minutes=cfg["junk"]["review_max_wait_minutes"]))
        <= db.now(conn)
    ):
        return None
    return f"ok: {len(rows)} question(s) waiting, under junk.review_min {least}"


def _run_cleanup(cfg: config.Config, conn: db.Connection) -> bool:
    """Clean up closed questions; return False when unreachable."""
    try:
        with workflow.share_errors():
            gone_q = question_store.cleanup(cfg, conn)
    except workflow.Unreachable as e:
        log.warning("junk review: unreachable (%s), review ended", e)
        stamp = db.now(conn)
        record_run_meta(
            conn,
            "junk-review",
            [("last_end", stamp), ("last_heartbeat", stamp), ("last_result", f"unreachable: {e.service}")],
        )
        return False
    if gone_q:
        log.info("junk review: %d closed question(s) cleaned up", gone_q)
    return True


def _sync_embeddings(cfg: config.Config, conn: db.Connection, hb: workflow.Heartbeat | None = None) -> None:
    """Best-effort embedding sync for active non-ML `decided/` images (matches `ML_MODEL_SOFT`)."""
    if not cfg["junk"]["ml_model"].strip():
        return

    def _beat(*_a: int) -> None:
        if hb is not None:
            hb.beat()

    options = ml_embeddings.DEFAULT_OPTIONS if hb is None else ml_embeddings.SyncOptions(on_progress=_beat)
    try:
        added = ml_embeddings.sync_missing(cfg, conn, options)
        if added:
            log.info("junk review: embedded %d missing decision image(s)", added)
    except (errors.Unreachable, OSError, ValueError) as e:
        log.warning("junk review: embedding sync skipped: %s", e)


def run(cfg: config.Config, conn: db.Connection) -> None:
    """Run 1 review. Raises ReviewError when Claude's run failed; reviews count on ok or permission denials only."""
    start = db.now(conn)
    hb = workflow.Heartbeat(conn, "junk-review")
    with db.transaction(conn):
        db.meta_set(conn, "junk-review.last_start", start)
        db.meta_set_if_absent(conn, "junk-review.first_start", start)
        hb.in_tx(start)
    with db.transaction(conn):
        conn.execute("UPDATE question SET review_open = 0 WHERE review_open = 1")  # left by a killed review
    if not _run_cleanup(cfg, conn):
        return
    _sync_embeddings(cfg, conn, hb)
    folder = config.abs_path(cfg["paths"]["scratch"]) / "junk-review"
    shutil.rmtree(folder, ignore_errors=True)
    groups.remove_all(cfg)
    held = _held(cfg, conn)
    if held is not None:
        log.info("junk review: %s", held)
        record_session_end(conn, "junk-review", held, ok=True)
        return
    review_id = uuid.uuid4().hex
    result, ran, unreachable, terminated, ok = "error: not run", False, False, False, False
    limit = int(cfg["junk"]["review_limit"])
    try:
        result, ran, unreachable = _run_session(cfg, conn, folder, review_id, hb)
    except SystemExit:
        terminated = True
        raise
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        groups.remove_all(cfg)
        if not terminated:
            with db.transaction(conn):
                counted, unsure = question_store.finish_review(conn, review_id, ran=ran, review_limit=limit)
            ok = record_session_end(conn, "junk-review", result)
            log.info("junk review %s: %s; %d question(s) reviewed, %d unsure", review_id, result, counted, unsure)
    if ran:
        _sync_embeddings(cfg, conn, hb)
    if not unreachable and not ok:
        raise ReviewError(result)


def _scrub(text: str, token: str) -> str:
    """Replace non-empty token occurrences in text with [REDACTED]."""
    return text.replace(token, "[REDACTED]") if token else text


def _stderr_tail(path: Path, token: str = "") -> str:
    """Return the last STDERR_TAIL characters of Claude's scrubbed stderr file (trimmed), or empty string."""
    if not path.is_file():
        return ""
    text = _scrub(path.read_bytes().decode("utf-8", errors="replace").strip(), token)
    if len(text) > STDERR_TAIL:
        text = text[-STDERR_TAIL:]
    return " ".join(text.splitlines())


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """Kill `proc` and, on POSIX, every process in its session/process group."""
    if sys.platform != "win32":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
    else:
        proc.kill()


def _poll_claude(
    proc: subprocess.Popen[bytes],
    call: Call,
    stdout: IO[bytes],
    stderr: IO[bytes],
    deadline: float,
) -> None:
    """Wait for `proc`, calling `on_progress` on output growth and `check_alive` on silent wakes."""
    last_sizes = (os.fstat(stdout.fileno()).st_size, os.fstat(stderr.fileno()).st_size)
    while True:
        remaining = deadline - _clock()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(call.cmd, call.timeout_s)
        try:
            proc.wait(timeout=min(remaining, CLAUDE_POLL_S))
        except subprocess.TimeoutExpired:
            sizes = (os.fstat(stdout.fileno()).st_size, os.fstat(stderr.fileno()).st_size)
            if sizes != last_sizes:
                last_sizes = sizes
                if call.on_progress is not None:
                    call.on_progress()
            elif call.check_alive is not None:
                call.check_alive()
        else:
            return


def _run_claude(
    call: Call,
    prompt_bytes: bytes,
    *,
    stdout: IO[bytes],
    stderr: IO[bytes],
    cwd: Path,
) -> subprocess.CompletedProcess[bytes]:
    """Run Claude in its own process group (POSIX) so a timeout kills its Bash children too."""
    in_path = call.out / f"{call.session_id}.stdin"
    try:
        in_path.write_bytes(prompt_bytes)
        with (
            in_path.open("rb") as stdin,
            subprocess.Popen(
                call.cmd,
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                env=call.env,
                cwd=cwd,
                start_new_session=sys.platform != "win32",
            ) as proc,
        ):
            try:
                if call.on_progress is None and call.check_alive is None:
                    proc.wait(timeout=call.timeout_s)
                else:
                    _poll_claude(proc, call, stdout, stderr, _clock() + call.timeout_s)
            except BaseException:
                _kill_group(proc)
                proc.wait()
                raise
            return subprocess.CompletedProcess(call.cmd, proc.returncode)
    finally:
        in_path.unlink(missing_ok=True)


def launch(call: Call) -> Outcome:
    """Run 1 Claude session, its transcript kept (SPEC "Logging"); return how it ended and its final result text."""
    token = call.env.get("CLAUDE_CODE_OAUTH_TOKEN", "")
    system_prompt = call.prompt.read_text(encoding="utf-8").replace("{prefix}", call.prefix)
    user_msg = f"{call.manifest}\n" if call.manifest else "Begin.\n"
    call.cwd.mkdir(parents=True, exist_ok=True)
    call.out.mkdir(parents=True, exist_ok=True)
    sys_prompt_file = call.out / f"{call.session_id}.system.md"
    run_call = call._replace(cmd=[*call.cmd, "--system-prompt-file", str(sys_prompt_file)])
    out = call.out / f"{call.session_id}.jsonl"
    err = call.out / f"{call.session_id}.stderr"
    done: subprocess.CompletedProcess[bytes] | None = None
    try:
        sys_prompt_file.write_bytes(system_prompt.encode("utf-8"))
        with out.open("wb") as stdout, err.open("wb") as stderr:
            try:
                done = _run_claude(run_call, user_msg.encode("utf-8"), stdout=stdout, stderr=stderr, cwd=call.cwd)
            except subprocess.TimeoutExpired:
                pass
            finally:
                stdout.flush()
                stderr.flush()
                _keep(call.session_id, "prompt", _scrub(f"{system_prompt}\n\n{user_msg}", token))
                lines = _reply(out, call.session_id, token)
                if said := _scrub(err.read_bytes().decode("utf-8", errors="replace"), token):
                    _keep(call.session_id, "stderr", said)
    finally:
        sys_prompt_file.unlink(missing_ok=True)
    tail = _stderr_tail(err, token)
    suffix = f"; stderr: {tail}" if tail else ""
    if done is None:
        why = f"error: claude was killed after {call.timeout_s} s; {contexts(lines)}, {acts(lines)}{suffix}"
        return Outcome(why, ran=False, text=None)
    seen = acts(lines)
    results = [line for line in lines if line.get("type") == "result"]
    reply = results[-1] if results else None
    if reply is None:
        why = f"claude exited {done.returncode}" if done.returncode else "claude printed no JSON result"
        return Outcome(f"error: {why}; {contexts(lines)}, {seen}{suffix}", ran=False, text=None)
    used = f"{usage(lines, reply)}, {seen}"
    text = None if (result := reply.get("result")) is None else _scrub(result, token)
    if denials := reply.get("permission_denials"):
        log.warning("claude session %s: claude was refused %s", call.session_id, _scrub(str(denials), token))
        return Outcome(f"error: claude was refused {len(denials)} tool call(s); {used}", ran=True, text=text)
    if done.returncode != 0:
        return Outcome(f"error: claude exited {done.returncode}; {used}{suffix}", ran=False, text=text)
    if reply.get("is_error"):
        subtype = _scrub(str(reply.get("subtype")), token)
        return Outcome(f"error: claude reported an error ({subtype}); {used}{suffix}", ran=False, text=text)
    return Outcome(f"ok: {reply.get('num_turns')} turn(s), {used}", ran=True, text=text)


def context(u: Usage) -> int:
    """Return a call's context: its input, cache creation and cache read tokens."""
    return (
        (u.get("input_tokens") or 0)
        + (u.get("cache_creation_input_tokens") or 0)
        + (u.get("cache_read_input_tokens") or 0)
    )


def contexts(lines: list[ClaudeReply]) -> str:
    """Return a run's first call's context and its largest, from its assistant lines."""
    calls: dict[str, int] = {}
    for line in lines:
        message = line.get("message")
        if line.get("type") == "assistant" and message is not None and "id" in message:
            calls.setdefault(message["id"], context(message.get("usage") or {}))
    sizes = list(calls.values())
    start, peak = (sizes[0], max(sizes)) if sizes else (0, 0)
    return f"start {start}, peak {peak}"


def acts(lines: list[ClaudeReply]) -> str:
    """Return the images Claude read."""
    uses: dict[str, ContentBlock] = {}
    for line in lines:
        message = line.get("message")
        if line.get("type") != "assistant" or message is None:
            continue
        for block in message.get("content") or []:
            if block.get("type") == "tool_use" and "id" in block:
                uses.setdefault(block["id"], block)
    reads = sum(
        1
        for u in uses.values()
        if u.get("name") == "Read" and ((u.get("input") or {}).get("file_path") or "").endswith(".png")
    )
    return f"reads {reads}"


def usage(lines: list[ClaudeReply], reply: ClaudeReply) -> str:
    """Return a run's usage as the review result names it."""
    total = reply.get("usage") or {}
    tokens = context(total) + (total.get("output_tokens") or 0)
    window = max(((m or {}).get("contextWindow") or 0 for m in (reply.get("modelUsage") or {}).values()), default=0)
    return f"{(reply.get('duration_ms') or 0) // 1000} s, {tokens} tokens, {contexts(lines)} of {window}"


def _reply(path: Path, review_id: str, token: str) -> list[ClaudeReply]:
    """Return assistant and result lines from stream-json `path`, writing scrubbed records to the transcript."""
    out: list[ClaudeReply] = []
    with path.open("rb") as lines:
        for raw in lines:
            try:
                loaded = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError):
                _keep(review_id, "line", _clean(raw.decode("utf-8", errors="replace").rstrip("\r\n"), token))
                continue
            kept: Json = loaded
            _keep(review_id, "line", _clean(kept, token))
            line: ClaudeReply | list[object] | str | float | bool | None = loaded
            if isinstance(line, dict) and line.get("type") in ("assistant", "result"):
                out.append(line)
    return out


def _clean(value: Json, token: str) -> Json:
    """Return value with the token replaced in every string and key, and image data replaced by its length."""
    if isinstance(value, str):
        return _scrub(value, token)
    if isinstance(value, dict):
        return {
            _scrub(k, token): f"<omitted {len(v)} characters>"
            if isinstance(v, str) and _image_data(value, k)
            else _clean(v, token)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_clean(v, token) for v in value]
    return value


def _image_data(holder: dict[str, Json], key: str) -> bool:
    """Whether holder[key] is an image read's base64."""
    return (key == "data" and holder.get("type") == "base64") or key == "base64"


def _keep(review_id: str, field: str, value: Json) -> None:
    """Write 1 transcript record to the transcript file."""
    transcript.info(json.dumps({"review": review_id, field: value}))
