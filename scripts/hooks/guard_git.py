"""Refuse a git command that skips the hooks or fast-forwards, and `gh pr merge --auto` (AGENTS.md, "Merging").

The command text is split into words with shlex, so a flag inside a quoted argument (a commit message) passes, and each
`git` or `gh` word is read with the words after it, a here-document's lines too (put text that spells out a refused
command in a file). Refused: `--no-verify`, `--ff` and `--ff-only`, abbreviated too, on any git command but SEARCHES;
`-n` on `git commit` and `git am`, alone or in a cluster; a setting of SETTINGS given another value, or unset, through
`-c` or `git config`; `--auto` on `gh pr merge`.

A command whose quotes do not balance (an apostrophe in a here-document) is split with its quotes ignored: a direct act
is still refused, and so is a quoted text that spells one out.

What passes: an alias, a script, a variable, a command inside a quoted string (`bash -c "..."`, `"$(...)"`), a setting
changed by an environment variable, `--config-env`, an included file or an edit of the config file, and a command
hidden by quote marks that pair up across commands. `git pull` of another branch is not guarded: this repo's
`merge.ff = false` makes its merge a merge commit, which runs the hook.
"""

import shlex
from collections.abc import Iterator, Mapping
from pathlib import PureWindowsPath

from scripts.hooks import _hook

ESCAPES = {"Bash": "\\", "PowerShell": "`"}  # each shell's escape character, which also continues a line
OPERATORS = "();<>|&\n"
REDIRECTIONS = frozenset({"<", ">", ">>", "<<", "<<<", ">&", "<&", "&>", "&>>", ">|", "<>"})
STREAMS = frozenset({"0", "1", "2", "*"})
GIT_VALUES = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"})
SEARCHES = frozenset({"grep", "log"})  # their arguments may be the text looked for
SHORT_SKIP = frozenset({"commit", "am"})
SHORT_VALUES = "mFCctU"  # git commit's short options that take the rest of the word, or the next word, as their value
SHORT_OPTIONAL = "Su"  # those that take only the rest of the word
SETTINGS = {"core.hookspath": ".githooks", "merge.ff": "false"}
CONFIG_READS = frozenset({"get", "list", "--get", "--get-all", "--get-regexp"})
CONFIG_UNSETS = frozenset({"unset", "--unset", "--unset-all"})

SKIP = "AGENTS.md, Merging: never skip the hooks with --no-verify (-n); fix the failing check instead."
FAST_FORWARD = "AGENTS.md, Merging: a fast-forward runs no hook; merge with a plain `git merge BRANCH`."
SETTING = "AGENTS.md, Merging: core.hooksPath stays .githooks and merge.ff stays false, so that the hooks run."
AUTO = "AGENTS.md, Merging: --auto can merge before the checks end; wait for them, then merge the checked commit."


def _split(command: str, escape: str, quotes: str) -> list[str]:
    """Return the command's words and operators; ValueError when a quote or an escape is left open."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=OPERATORS)
    lexer.whitespace_split = True
    lexer.whitespace = " \t"
    lexer.commenters = ""
    lexer.escape = escape
    lexer.quotes = quotes
    return list(lexer)


def commands(text: str, escape: str) -> list[list[str]]:
    """Return the words of each command in a shell text, its redirections left out."""
    text = text.replace("\r\n", "\n").replace(f"{escape}\n", " ")
    try:
        tokens = _split(text, escape, "'\"")
    except ValueError:
        tokens = [token.strip("'\"") for token in _split(text, "", "")]
    out: list[list[str]] = [[]]
    is_target = False
    for token in tokens:
        if is_target:
            is_target = False
        elif token in REDIRECTIONS:
            is_target = True
            if out[-1] and out[-1][-1] in STREAMS:
                out[-1].pop()
        elif token and not token.strip(OPERATORS):
            out.append([])
        else:
            out[-1].append(token)
    return out


def _calls(words: list[str], program: str) -> Iterator[list[str]]:
    """Yield the arguments after each word that names the program."""
    for i, word in enumerate(words):
        if PureWindowsPath(word).name.lower() in {program, f"{program}.exe"}:
            yield words[i + 1 :]


def _is_short_skip(args: list[str]) -> bool:
    """Return whether `git commit` arguments hold `-n`, alone or in a cluster, as an option and not as a value."""
    is_value = False
    for word in args:
        if is_value:
            is_value = False
            continue
        if word == "--":
            return False
        if not word.startswith("-") or word.startswith("--"):
            continue
        for i, letter in enumerate(word[1:], 1):
            if letter == "n":
                return True
            if letter in SHORT_VALUES + SHORT_OPTIONAL:
                is_value = letter in SHORT_VALUES and i == len(word) - 1
                break
    return False


def _changes_setting(args: list[str]) -> bool:
    """Return whether `git config` arguments unset a setting of SETTINGS or give it another value."""
    keys = [i for i, word in enumerate(args) if word.lower() in SETTINGS]
    if not keys or CONFIG_READS.intersection(args):
        return False
    if CONFIG_UNSETS.intersection(args):
        return True
    value = args[keys[0] + 1 : keys[0] + 2]
    return bool(value) and not value[0].startswith("-") and value[0] != SETTINGS[args[keys[0]].lower()]


def _parts(args: list[str]) -> tuple[list[str], str, list[str]]:
    """Return a git call's `-c` settings, its command and the command's arguments."""
    settings: list[str] = []
    at = 0
    while at < len(args) and args[at].startswith("-"):
        if args[at] == "-c":
            settings += args[at + 1 : at + 2]
        at += 2 if args[at] in GIT_VALUES else 1
    return settings, "".join(args[at : at + 1]), args[at + 1 :]


def _git(args: list[str]) -> str | None:
    """Return why a git call is refused, else None."""
    settings, verb, rest = _parts(args)
    pairs = [setting.partition("=") for setting in settings]
    if any(SETTINGS.get(key.lower(), value) != value for key, _, value in pairs):
        return SETTING
    if verb == "config":
        return SETTING if _changes_setting(rest) else None
    if verb in SEARCHES:
        return None
    flags = [word.lower() for word in rest]
    # git takes no abbreviation shorter than `--no-veri`: `--no-ver` could also be `--no-verbose`.
    is_long_skip = any(flag.startswith("--no-veri") and "--no-verify".startswith(flag) for flag in flags)
    if is_long_skip or (verb in SHORT_SKIP and _is_short_skip(rest)):
        return SKIP
    is_fast_forward = any(flag.startswith("--ff") and "--ff-only".startswith(flag) for flag in flags)
    return FAST_FORWARD if is_fast_forward else None


def _gh(args: list[str]) -> str | None:
    """Return why a gh call is refused, else None."""
    is_auto = any(word.split("=")[0] == "--auto" for word in args)
    return AUTO if is_auto and "pr" in args and "merge" in args else None


def decide(tool: str, tool_input: Mapping[str, object]) -> str | None:
    """Return why a shell command is refused, else None."""
    if tool not in ESCAPES:
        return None
    for words in commands(_hook.text_field(tool_input, "command"), ESCAPES[tool]):
        for program, check in (("git", _git), ("gh", _gh)):
            for args in _calls(words, program):
                if reason := check(args):
                    return reason
    return None


if __name__ == "__main__":
    _hook.run(decide)
