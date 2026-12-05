"""A guard hook's input and output: a Claude Code PreToolUse call on stdin, a deny decision on stdout.

A refusal is a deny decision with exit 0; an allowed call prints nothing. Malformed input raises (exit 1), which
Claude Code shows as a hook error and lets the call run: no failure of a guard ever blocks every call.
"""

import json
import sys
from collections.abc import Callable, Mapping
from typing import cast

# (tool name, tool input, the session's working folder) -> why the call is refused, else None
type Decide = Callable[[str, Mapping[str, object], str], str | None]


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


def run(decide: Decide) -> None:
    """Read the call from stdin and print a deny decision when decide names a reason."""
    reason = decide(*read_call(sys.stdin.read()))
    if reason is not None:
        decision = {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}
        sys.stdout.write(json.dumps({"hookSpecificOutput": decision}))
