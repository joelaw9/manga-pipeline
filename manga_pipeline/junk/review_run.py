"""`junk review` (SPEC "Junk decisions", review): starts `claude -p` when some candidate is reviewable.

It exits at once when none is, or when fewer than `junk.review_min` are and the oldest has waited less than
`junk.review_max_wait_minutes`.

Claude's environment is built from nothing: the OS variables a program needs, the Claude token from the config as
CLAUDE_CODE_OAUTH_TOKEN, and this review's id as review.REVIEW_ID_VARIABLE; no MANGA_PIPELINE_ variable and no API
key. Claude's `junk` commands read a copy of this run's resolved config with every secret set to null and every path
absolute, written to <paths.scratch>/junk-review/<id>.yaml for the review's length. Claude may read the candidates
folder and run the 6 junk commands, nothing else; a run with a refused tool call fails. When Claude has ended cleanly
(`ok`) or on `permission_denials`, each candidate this review listed counts 1 review (so `junk.review_limit` still
stops a candidate that keeps leading Claude into a refused call); infrastructure errors clear `review_open` without
incrementing `reviews`.
"""

import copy
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import timedelta
from pathlib import Path, PurePath
from typing import IO, Literal, NamedTuple, TypedDict

import yaml

from manga_pipeline import config, db, errors, workflow
from manga_pipeline.junk import candidates, groups, ml_embeddings, question_store, review, show

log = logging.getLogger(__name__)
transcript = logging.getLogger("manga_pipeline.transcript")  # the transcript file's logger (SPEC "Logging")

type Json = dict[str, Json] | list[Json] | str | int | float | bool | None

TIMEOUT_S = 15 * 60  # the Claude process is killed after this
STDERR_TAIL = 500  # max characters of Claude's stderr appended to an error result
PROMPT = Path(__file__).with_name("review_prompt.md")
OS_VARIABLES = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE")
WINDOWS_VARIABLES = ("USERPROFILE", "SYSTEMROOT", "TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "COMSPEC", "PATHEXT")
PATH_KEYS: tuple[tuple[Literal["logging"], Literal["dir"]], ...] = (("logging", "dir"),)


class ReviewError(errors.CommandError):
    """Claude's run failed (non-zero exit, an error result, a refused tool call, or the time limit)."""


class Usage(TypedDict, total=False):
    """The token counts of 1 API call (a message's usage) or of the whole run (the result's)."""

    input_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    output_tokens: int


class ToolInput(TypedDict, total=False):
    """The fields junk review reads of a tool use's input: a Read's path, a Bash call's command."""

    file_path: str
    command: str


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
    """The fields junk review reads of the lines `claude -p --output-format stream-json` prints.

    An assistant line (type "assistant") carries its message; the result line (type "result") the rest.
    """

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


def child_config(cfg: config.Config) -> config.Config:
    """Return the resolved config with every secret null and every configured path absolute."""
    out = copy.deepcopy(cfg)
    for section, name in config.secret_keys():
        out[section][name] = None
    for section, name in PATH_KEYS:
        out[section][name] = str(config.abs_path(out[section][name]))
    for name, value in out["paths"].items():
        if isinstance(value, str):
            out["paths"][name] = str(config.abs_path(value))
    return out


def child_env(token: str | None, review_id: str, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return Claude's environment: the OS variables present, the project root as PYTHONPATH, the token, the review id.

    Nothing else.
    """
    if token is None:
        msg = "junk.claude_token is not set: Claude cannot log in"
        raise ReviewError(msg)
    environ = os.environ if environ is None else environ
    names = OS_VARIABLES + (WINDOWS_VARIABLES if os.name == "nt" else ())
    env = {n: environ[n] for n in names if n in environ}
    env["PYTHONPATH"] = str(config.ROOT)  # the junk commands run as python -m from the candidates folder
    env["CLAUDE_CODE_OAUTH_TOKEN"] = token
    env[review.REVIEW_ID_VARIABLE] = review_id
    return env


def join_command(parts: Iterable[str]) -> str:
    """Return a command line as Claude's Bash tool reads it.

    A POSIX shell on every platform (Git Bash on Windows, which drops backslashes), so paths go in forward slashes
    (Claude's Bash rules compare this text).
    """
    return shlex.join(p.replace("\\", "/") for p in parts)


def rule_path(path: str | PurePath) -> str:
    """Return an absolute path as a Claude Code permission rule writes it.

    `//` and its POSIX form, a Windows drive as its lower-case letter (F: -> //f/...), and UNC paths kept as
    //server/share/.... A single leading `/` would anchor to Claude's working directory.
    """
    p = path if isinstance(path, PurePath) else Path(path)
    if p.drive.endswith(":"):
        return "//" + p.drive[0].lower() + p.as_posix()[len(p.drive) :]
    posix = p.as_posix()
    return posix if posix.startswith("//") else "/" + posix


def command(cfg: config.Config, prefix: str) -> list[str]:
    """Return junk review's claude -p command line; ReviewError when junk.claude_path is no executable."""
    candidates_dir = config.abs_path(cfg["paths"]["candidates"])
    allowed = [
        f"Read({rule_path(candidates_dir)}/**)",
        f"Bash({prefix} list)",  # exactly: `list --all` is a person's
        f"Bash({prefix} show *)",
        f"Bash({prefix} decide *)",
        f"Bash({prefix} cut *)",
        f"Bash({prefix} settle *)",
        f"Bash({prefix} inspect *)",
    ]
    return claude_command(cfg, allowed, [candidates_dir])


def claude_command(cfg: config.Config, allowed: Sequence[str], add_dirs: Sequence[Path]) -> list[str]:
    """Return a claude -p command line allowing the tool rules `allowed` and reading `add_dirs`.

    ReviewError when junk.claude_path is no executable.
    """
    claude = shutil.which(cfg["junk"]["claude_path"])
    if claude is None:
        msg = f"junk.claude_path {cfg['junk']['claude_path']!r} is no executable"
        raise ReviewError(msg)
    argv = [
        claude,
        "-p",
        "--no-session-persistence",  # the transcript file is the one copy: Claude's own grows by GBs a day
        "--strict-mcp-config",  # ignore any host MCP servers not passed on this command line
        "--setting-sources",
        "",  # ignore user/project/local settings and hooks (OAuth token arrives via env)
        "--output-format",
        "stream-json",
        "--verbose",  # stream-json needs it: every assistant message, with its usage
        "--permission-prompts",
        "none",
        "--tools",
        "Read,Bash",
        "--allowedTools",
        *allowed,
        "--add-dir",
        *map(str, add_dirs),
    ]
    if model := cfg["junk"]["claude_model"].strip():
        argv.extend(["--model", model])
    return argv


def _meta(
    conn: db.Connection,
    values: Iterable[tuple[str, str]],
    *,
    first_start: str | None = None,
    clear_first_start: bool = False,
) -> None:
    with db.transaction(conn):
        db.executemany(
            conn,
            "INSERT INTO meta (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            [(f"junk-review.{k}", v) for k, v in values],
        )
        if first_start is not None:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('junk-review.first_start', %s) ON CONFLICT (key) DO NOTHING",
                (first_start,),
            )
        if clear_first_start:
            conn.execute("DELETE FROM meta WHERE key = 'junk-review.first_start'")


class Call(NamedTuple):
    """1 `claude -p` session's inputs.

    Its command line (claude_command), environment, prompt file (its `{prefix}` replaced by prefix, the manifest
    appended), its id, the output folder its stdout and stderr files go to, and its working folder.
    """

    cmd: Sequence[str]
    env: Mapping[str, str]
    prompt: Path
    prefix: str
    session_id: str
    manifest: str
    out: Path
    cwd: Path


class Outcome(NamedTuple):
    """How a session ended.

    Its status (`ok: ...` or `error: ...`), whether it ran (ok or refused tool calls: Claude worked), and Claude's
    final result text (None when it printed no result).
    """

    status: str
    ran: bool
    text: str | None


def _build_manifest(cfg: config.Config, conn: db.Connection, rows: Sequence[db.Row], review_id: str) -> str:
    """Format the pre-injected listing and `show` details for `rows`, writing group and bundle sheets."""
    with workflow.share_errors():
        list_lines = review.format_listing(cfg, conn, rows, review_id)
        details = ["\n".join(show.lines(cfg, conn, r)) for r in rows]
    return "## Candidates to review\n\n" + "\n".join(list_lines) + "\n\n## Candidate details\n\n" + "\n\n".join(details)


def _finish_candidates(conn: db.Connection, review_id: str, *, ran: bool) -> tuple[int, int]:
    """Close `review_open` for `review_id`; increment `reviews` only when `ran` is True (ok or permission denials)."""
    with db.transaction(conn):
        if ran:
            reviewed = conn.execute(
                """UPDATE junk_candidate SET reviews = reviews + 1, review_open = 0
                WHERE review_id = %s AND review_open = 1 RETURNING verdict = 'unsure'""",
                (review_id,),
            ).fetchall()
            return len(reviewed), sum(bool(r[0]) for r in reviewed)
        conn.execute(
            "UPDATE junk_candidate SET review_open = 0 WHERE review_id = %s AND review_open = 1",
            (review_id,),
        )
        return 0, 0


def _run_session(cfg: config.Config, conn: db.Connection, folder: Path, review_id: str) -> tuple[str, bool, bool]:
    """Build config, list candidates, build manifest, and invoke Claude; returns `(result, ran, unreachable)`."""
    folder.mkdir(parents=True)
    child = folder / f"{review_id}.yaml"
    child.write_bytes(yaml.safe_dump(child_config(cfg), sort_keys=False).encode("utf-8"))
    prefix = join_command([sys.executable, "-m", "manga_pipeline.cli", "--config", str(child), "junk"])
    try:
        cmd = command(cfg, prefix)
        env = child_env(cfg["junk"]["claude_token"], review_id)
    except ReviewError as e:  # Claude could not start: recorded as the result, nothing listed
        return f"error: {e}", False, False
    rows = review.listing(conn, cfg, review_id)
    if not rows:
        log.info("junk review: no candidate to review")
        return "ok: nothing to review", False, False
    try:
        manifest = _build_manifest(cfg, conn, rows, review_id)
    except workflow.Unreachable as e:
        log.warning("junk review: unreachable (%s), review ended", e)
        return f"unreachable: {e.service}", False, True
    cwd = config.abs_path(cfg["paths"]["candidates"])
    outcome = launch(Call(cmd, env, PROMPT, prefix, review_id, manifest, folder, cwd))
    return outcome.status, outcome.ran, False


def _held(cfg: config.Config, conn: db.Connection) -> str | None:
    """Return why no review starts, as its ok result, or None (SPEC "Junk decisions", review: the minimum).

    None reviewable, or fewer than junk.review_min while the oldest is younger than junk.review_max_wait_minutes.
    """
    rows = review.reviewable(conn, cfg)
    if not rows:
        return "ok: nothing to review"
    least = cfg["junk"]["review_min"]
    if len(rows) >= least:
        return None
    oldest = min(r["created_at"] for r in rows)  # open_rows orders by reviews first: rows[0] need not be the oldest
    if workflow.after(oldest, timedelta(minutes=cfg["junk"]["review_max_wait_minutes"])) <= db.now(conn):
        return None
    return f"ok: {len(rows)} candidate(s) waiting, under junk.review_min {least}"


def _run_cleanup(cfg: config.Config, conn: db.Connection) -> bool:
    """Clean up closed legacy candidates and redesigned questions; return False when unreachable."""
    try:
        with workflow.share_errors():
            gone = candidates.cleanup(cfg, conn)
            gone_q = question_store.cleanup(cfg, conn)
    except workflow.Unreachable as e:  # as a part: recorded, exit 0, the next timer run tries again
        log.warning("junk review: unreachable (%s), review ended", e)
        _meta(conn, [("last_end", db.now(conn)), ("last_result", f"unreachable: {e.service}")])
        return False
    if gone:
        log.info("junk review: %d closed candidate(s) cleaned up", gone)
    if gone_q:
        log.info("junk review: %d closed question(s) cleaned up", gone_q)
    return True


def run(cfg: config.Config, conn: db.Connection) -> None:
    """Run 1 review. Raises ReviewError when Claude's run failed; reviews count on ok or permission denials only."""
    start = db.now(conn)
    _meta(conn, [("last_start", start)], first_start=start)
    with db.transaction(conn):
        conn.execute("UPDATE junk_candidate SET review_open = 0 WHERE review_open = 1")  # left by a killed review
    if not _run_cleanup(cfg, conn):
        return
    try:
        with workflow.share_errors():
            embedded = ml_embeddings.sync_missing(cfg, conn)
    except (workflow.Unreachable, ValueError) as e:
        log.warning("junk review: ML embedding sync skipped (%s)", e)
        embedded = 0
    if embedded:
        log.info("junk review: %d decision embedding(s) synced", embedded)
    folder = config.abs_path(cfg["paths"]["scratch"]) / "junk-review"
    shutil.rmtree(folder, ignore_errors=True)
    groups.remove_all(cfg)
    held = _held(cfg, conn)
    if held is not None:
        log.info("junk review: %s", held)
        end = db.now(conn)
        _meta(conn, [("last_end", end), ("last_result", held), ("last_success", end)], clear_first_start=True)
        return
    review_id = uuid.uuid4().hex
    result, ran, unreachable, terminated, ok = "error: not run", False, False, False, False
    try:
        result, ran, unreachable = _run_session(cfg, conn, folder, review_id)
    except SystemExit:
        terminated = True
        raise
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        groups.remove_all(cfg)
        if not terminated:
            counted, unsure = _finish_candidates(conn, review_id, ran=ran)
            end = db.now(conn)
            ok = result.startswith("ok")
            _meta(
                conn,
                [("last_end", end), ("last_result", result)] + ([("last_success", end)] if ok else []),
                clear_first_start=ok,
            )
            log.info("junk review %s: %s; %d candidate(s) reviewed, %d unsure", review_id, result, counted, unsure)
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


def _run_claude(
    call: Call,
    prompt_bytes: bytes,
    *,
    stdout: IO[bytes],
    stderr: IO[bytes],
    cwd: Path,
) -> subprocess.CompletedProcess[bytes]:
    """Run Claude in its own process group (POSIX) so a timeout kills its Bash children too."""
    with subprocess.Popen(
        call.cmd,
        stdin=subprocess.PIPE,
        stdout=stdout,
        stderr=stderr,
        env=call.env,
        cwd=cwd,
        start_new_session=sys.platform != "win32",
    ) as proc:
        try:
            proc.communicate(input=prompt_bytes, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            proc.communicate()
            raise
        except BaseException:
            _kill_group(proc)
            proc.wait()
            raise
        return subprocess.CompletedProcess(call.cmd, proc.returncode)


def launch(call: Call) -> Outcome:
    """Run 1 Claude session, its transcript kept (SPEC "Logging"); return how it ended and its final result text."""
    token = call.env.get("CLAUDE_CODE_OAUTH_TOKEN", "")
    prompt = call.prompt.read_text(encoding="utf-8").replace("{prefix}", call.prefix)
    if call.manifest:
        prompt = f"{prompt}\n\n{call.manifest}\n"
    call.cwd.mkdir(parents=True, exist_ok=True)
    call.out.mkdir(parents=True, exist_ok=True)
    # stdout to a file in the output folder: stream-json repeats every image read, too much to hold in memory
    out = call.out / f"{call.session_id}.jsonl"
    err = call.out / f"{call.session_id}.stderr"
    done: subprocess.CompletedProcess[bytes] | None = None
    with out.open("wb") as stdout, err.open("wb") as stderr:
        try:
            done = _run_claude(call, prompt.encode("utf-8"), stdout=stdout, stderr=stderr, cwd=call.cwd)
        except subprocess.TimeoutExpired:
            pass  # judged below, with what Claude printed before it was killed
        finally:  # the timeout and a SIGTERM's SystemExit keep the transcript too
            stdout.flush()  # the files are still open: what was written through them is read below
            stderr.flush()
            # written when Claude ends, as 1 block: a run across midnight stays in 1 day's file
            _keep(call.session_id, "prompt", _scrub(prompt, token))  # whole: the manifest is what Claude was given
            lines = _reply(out, call.session_id, token)
            if said := _scrub(err.read_bytes().decode("utf-8", errors="replace"), token):
                _keep(call.session_id, "stderr", said)
    tail = _stderr_tail(err, token)
    suffix = f"; stderr: {tail}" if tail else ""
    if done is None:
        why = f"error: claude was killed after {TIMEOUT_S} s; {contexts(lines)}, {acts(lines, call.prefix)}{suffix}"
        return Outcome(why, ran=False, text=None)
    seen = acts(lines, call.prefix)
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
    """Return a call's context: its input, cache creation and cache read tokens (the old reviewer's measure)."""
    return (
        (u.get("input_tokens") or 0)
        + (u.get("cache_creation_input_tokens") or 0)
        + (u.get("cache_read_input_tokens") or 0)
    )


def contexts(lines: list[ClaudeReply]) -> str:
    """Return a run's first call's context and its largest, from its assistant lines (a run cut short has them too).

    Each assistant message counts once (its content blocks arrive as lines sharing its id and usage).
    """
    calls: dict[str, int] = {}
    for line in lines:
        message = line.get("message")
        if line.get("type") == "assistant" and message is not None and "id" in message:
            calls.setdefault(message["id"], context(message.get("usage") or {}))
    sizes = list(calls.values())
    start, peak = (sizes[0], max(sizes)) if sizes else (0, 0)
    return f"start {start}, peak {peak}"


def acts(lines: list[ClaudeReply], prefix: str) -> str:
    """Return the images Claude read and the candidates its `show` calls named, from its assistant lines.

    A run cut short has them too. Each tool use counts once by its id: a message's content blocks arrive as lines
    sharing the message's id, and 1 message may hold several tool uses. A `show` call is a Bash command starting with
    the review's own `show`; its candidates are the arguments that are whole numbers, as `junk show` reads them (1 call
    may name several; a candidate named again counts once; a call whose quoting does not parse names none).
    """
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
    show = f"{prefix} show "
    commands = ((u.get("input") or {}).get("command") or "" for u in uses.values() if u.get("name") == "Bash")
    shown = {c for command in commands if command.startswith(show) for c in _ids(command[len(show) :])}
    return f"reads {reads}, shown {len(shown)}"


def _ids(args: str) -> list[int]:
    """Return the whole-number arguments of a show call's argument text; none when its quoting does not parse."""
    try:
        words = shlex.split(args)
    except ValueError:  # an unclosed quote: no candidate it names can be read
        return []
    return [int(w) for w in words if w.isdecimal()]


def usage(lines: list[ClaudeReply], reply: ClaudeReply) -> str:
    """Return a run's usage as the review result names it: seconds, tokens, its first call's context and the peak."""
    total = reply.get("usage") or {}
    tokens = context(total) + (total.get("output_tokens") or 0)
    window = max(((m or {}).get("contextWindow") or 0 for m in (reply.get("modelUsage") or {}).values()), default=0)
    return f"{(reply.get('duration_ms') or 0) // 1000} s, {tokens} tokens, {contexts(lines)} of {window}"


def _reply(path: Path, review_id: str, token: str) -> list[ClaudeReply]:
    """Return the assistant and result lines Claude printed to `path` (stream-json), read 1 line at a time.

    Every line also goes to the review's transcript (SPEC "Junk decisions", review), cleaned (`_clean`): parsed, or as
    its text when it is no JSON. A line that is no JSON object, or another type (a tool result, with its image), is
    not returned. Unchecked: an object is not checked to be an assistant or a result line beyond its type.
    """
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
    """Return value with the token replaced in every string and key, and each image's data replaced by its length."""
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
    """Whether holder[key] is an image read's base64: a base64 block's `data`, or any `base64` field (`file.base64`)."""
    return (key == "data" and holder.get("type") == "base64") or key == "base64"


def _keep(review_id: str, field: str, value: Json) -> None:
    """Write 1 transcript record, `{"review": review_id, field: value}`, to the transcript file (SPEC "Logging")."""
    transcript.info(
        json.dumps({"review": review_id, field: value})
    )  # ASCII escapes: a lone surrogate Claude prints still writes
