"""Refuse a git command that skips the hooks or fast-forwards, and `gh pr merge --auto` (AGENTS.md, "Merging").

`--no-verify`, `--ff` and `--ff-only`, abbreviated too, are matched as whole words of the command's text, wherever they
stand: a text that only names one is refused too (put such text in a file). Read from the command's words, split with
shlex: `-n` on `git commit` (also in a cluster: `-nm`) and on `git am`; `core.hooksPath` and `merge.ff` given another
value than SETTINGS, unset or removed with their section, through `-c` or `git config`; `--auto` on `gh pr merge`.

What passes: an alias, a script, a variable, and a long flag broken over 2 lines. Of what is read from words: a command
whose quotes do not balance; one between 2 quote characters, even the apostrophes of a comment; a program name joined to
a backtick or a brace; `-n` or `--auto` after a redirection, a parenthesis or a word that holds a line break or `$(`;
`git am -n` in a cluster; a setting changed by an environment variable, `--config-env`, `--rename-section`, an included
file, an edit of the config file, or with an option between its name and its value; and `pull.ff`. A here-document's
lines and a comment's words are read as commands. `git pull` of another branch is not guarded: this repo's
`merge.ff = false` makes its merge a merge commit, which runs the hook.
"""

import re
import shlex
from collections.abc import Iterator, Mapping
from itertools import pairwise, takewhile
from pathlib import PureWindowsPath

from scripts.hooks import _hook

NO_VERIFY = re.compile(r"(?<![\w-])--no-v(?:e(?:r(?:i(?:fy?)?)?)?)?(?![\w-])", re.IGNORECASE)
FAST_FORWARD = re.compile(r"(?<![\w-])--ff(?:-(?:o(?:n(?:ly?)?)?)?)?(?![\w-])", re.IGNORECASE)
ESCAPES = {"Bash": "\\", "PowerShell": "`"}  # each shell's escape character, which also continues a line
OPERATORS = "();<>|&\n"
GIT_VALUES = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env", "--attr-source"})
COMMIT_N = re.compile(r"-[aeiopqsvz]*n")  # after git commit's short options that take no value
TAKES_NEXT = re.compile(r"-[aeiopqsvz]*[mFCctU]")  # the next word is this option's value
SETTINGS = {"core.hookspath": ".githooks", "merge.ff": "false"}
CONFIG_READS = frozenset({"--get", "--get-all", "--get-regexp", "--get-urlmatch"})
CONFIG_REMOVALS = frozenset({"unset", "--unset", "--unset-all", "remove-section", "--remove-section"})

IN_FILE = "Text that only names it goes in a file (`git commit -F FILE`)."
SKIP = f"AGENTS.md, Merging: never skip the hooks with --no-verify (-n); fix the failing check instead. {IN_FILE}"
NO_HOOK = f"AGENTS.md, Merging: a fast-forward runs no hook; merge with a plain `git merge BRANCH`. {IN_FILE}"
SETTING = f"AGENTS.md, Merging: core.hooksPath stays .githooks and merge.ff false, so that the hooks run. {IN_FILE}"
AUTO = f"AGENTS.md, Merging: --auto can merge before the checks end; wait for them, then merge. {IN_FILE}"


def _commands(text: str, escape: str) -> list[list[str]]:
    """Return the words of each command in a shell text; ValueError when a quote is left open."""
    lexer = shlex.shlex(text.replace("\r\n", "\n").replace(f"{escape}\n", ""), posix=True, punctuation_chars=OPERATORS)
    lexer.whitespace_split = True
    lexer.whitespace = " \t"
    lexer.commenters = ""
    lexer.escape = escape
    out: list[list[str]] = [[]]
    for token in lexer:
        if token in {"{", "}"} or (token and not token.strip(OPERATORS)):
            if token[0] in "<>" and out[-1][-1:] in (["1"], ["2"], ["*"]):  # the stream of `2>`
                out[-1].pop()
            out.append([])
        else:
            out[-1].append(token)
    return out


def _calls(words: list[str], program: str) -> Iterator[list[str]]:
    """Yield the arguments after each word that names the program."""
    for i, word in enumerate(words):
        if PureWindowsPath(word).name.lower() in {program, f"{program}.exe"}:
            yield words[i + 1 :]


def _parts(args: list[str]) -> tuple[list[str], str, list[str]]:
    """Return a git call's `-c` settings, its command and the command's arguments."""
    settings: list[str] = []
    at = 0
    while at < len(args) and args[at].startswith("-"):
        if args[at] == "-c":
            settings += args[at + 1 : at + 2]
        at += 2 if args[at] in GIT_VALUES else 1
    return settings, "".join(args[at : at + 1]), args[at + 1 :]


def _is_short_skip(args: list[str]) -> bool:
    """Return whether a git call is a `git commit` or `git am` with `-n`."""
    _, verb, rest = _parts(args)
    options = list(takewhile(lambda word: word != "--", rest))
    if verb == "am":
        return "-n" in options
    return verb == "commit" and any(
        COMMIT_N.match(word) and not TAKES_NEXT.fullmatch(before) for before, word in pairwise(["", *options])
    )


def _changes_setting(args: list[str]) -> bool:
    """Return whether a git call gives a setting of SETTINGS another value, or removes it."""
    settings, verb, rest = _parts(args)
    pairs = [setting.partition("=")[::2] for setting in settings]
    is_read = rest[:1] == ["get"] or (rest[:1] != ["set"] and not CONFIG_READS.isdisjoint(rest))
    if verb == "config" and not is_read:
        names = [word.lower() for word in rest]
        if CONFIG_REMOVALS.intersection(rest) and {"core", "merge", *SETTINGS}.intersection(names):
            return True
        words = [word for word in rest if word != "--"]
        pairs += [(name, value) for name, value in pairwise(words) if not value.startswith("-")]
    return any(SETTINGS.get(name.lower(), value) != value for name, value in pairs)


def _is_auto_merge(args: list[str]) -> bool:
    """Return whether a gh call is `gh pr merge --auto`."""
    return {"pr", "merge"} <= set(args) and any(word.split("=")[0] == "--auto" for word in args)


def _read(words: list[str]) -> str | None:
    """Return why 1 command is refused by its words, else None."""
    plain = list(takewhile(lambda word: "\n" not in word and "$(" not in word, words))
    if any(map(_is_short_skip, _calls(plain, "git"))):
        return SKIP
    if any(_changes_setting(args + words[len(plain) :]) for args in _calls(plain, "git")):
        return SETTING
    return AUTO if any(map(_is_auto_merge, _calls(plain, "gh"))) else None


def decide(tool: str, tool_input: Mapping[str, object]) -> str | None:
    """Return why a shell command is refused, else None."""
    if tool not in ESCAPES:
        return None
    text = _hook.text_field(tool_input, "command")
    if NO_VERIFY.search(text):
        return SKIP
    if FAST_FORWARD.search(text):
        return NO_HOOK
    try:
        commands = _commands(text, ESCAPES[tool])
    except ValueError:
        return None
    return next(filter(None, map(_read, commands)), None)


if __name__ == "__main__":
    _hook.run(decide)
