"""A guard hook's input and output: a Claude Code PreToolUse call on stdin, its decision on stdout.

A refusal is a deny decision, its reason shown to Claude; a rewrite is an allow or ask decision with the call's whole
new input (`updatedInput` replaces the input), its reason shown to the user; an allowed call prints nothing. Each
exits 0. Malformed input raises (exit 1), which Claude Code shows as a hook error and lets the call run: no failure of a
guard ever blocks every call.
"""

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast


@dataclass(frozen=True)
class Deny:
    """Refuse the call, telling Claude why."""

    reason: str


@dataclass(frozen=True)
class Rewrite:
    """Run the call with this whole input instead: allowed, or asking the user when ask is set."""

    tool_input: Mapping[str, object]
    reason: str
    ask: bool = False


type Decision = Deny | Rewrite | None
# (tool name, tool input, the session's working folder) -> the decision; None lets the call run as it is
type Decide = Callable[[str, Mapping[str, object], str], Decision]


def read_call(text: str) -> tuple[str, Mapping[str, object], str]:
    """Return a PreToolUse call's tool name, input and cwd; ValueError (not JSON) or TypeError (another shape) else."""
    data: object = json.loads(text)
    if not isinstance(data, dict):
        msg = "hook input is not a JSON object"
        raise TypeError(msg)
    call = cast("dict[str, object]", data)
    tool, tool_input, cwd = call.get("tool_name"), call.get("tool_input"), call.get("cwd")
    if not isinstance(tool, str) or not isinstance(tool_input, dict) or not isinstance(cwd, str):
        msg = "hook input lacks a tool_name string, a tool_input object or a cwd string"
        raise TypeError(msg)
    return tool, cast("dict[str, object]", tool_input), cwd


def text_field(tool_input: Mapping[str, object], key: str) -> str:
    """Return a tool input's text field, "" when absent or not text."""
    value = tool_input.get(key)
    return value if isinstance(value, str) else ""


def output(decision: Decision) -> str:
    """Return the hook's stdout for a decision: "" to let the call run as it is."""
    match decision:
        case None:
            return ""
        case Deny(reason):
            out: dict[str, object] = {"permissionDecision": "deny", "permissionDecisionReason": reason}
        case Rewrite(tool_input, reason, ask):
            permission = "ask" if ask else "allow"
            out = {
                "permissionDecision": permission,
                "permissionDecisionReason": reason,
                "updatedInput": dict(tool_input),
            }
    return json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", **out}})


def run(decide: Decide) -> None:
    """Read the call from stdin and print the decision decide makes."""
    sys.stdout.write(output(decide(*read_call(sys.stdin.read()))))
