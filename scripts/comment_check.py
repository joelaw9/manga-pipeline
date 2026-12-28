"""The comment check (AGENTS.md "Code standards"): a comment describes the code as it is.

Reports each comment or docstring that tells of another state of the code (what it was, what it is to become), names the
work that made it (a phase, a pull request, a plan, a decision or finding number), or instructs whoever edits it. The
comments and docstrings are parsed (Python's by its own parser, other languages' by pygments), so a string or an
identifier holding the same words is no finding; RULES are phrases matched in their text, a phrase that runs over a line
break included. It is a search for phrases, not proof that a comment complies. PYTHON, LISTS and LEXERS name the kinds
of file read.

Usage: python scripts/comment_check.py [--staged]. Without --staged every tracked file is read from the working tree;
with it, only the files staged for commit, as staged. Exit status: 0 when nothing is found, 1 when a comment is.
"""

import argparse
import ast
import io
import re
import shutil
import subprocess
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from pygments.lexers import find_lexer_class_by_name
from pygments.token import Token

ROOT = Path(__file__).resolve().parent.parent
# A file's lexer by its suffix, or by its whole name when it has none.
LEXERS = {  # the pygments lexer of each kind of file but Python and the plain lists
    ".sql": "postgresql",
    ".html": "html",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".example": "yaml",
    ".service": "systemd",
    ".timer": "systemd",
    "pre-commit": "bash",
    "pre-merge-commit": "bash",
    "quick-checks": "bash",
    "static-checks": "bash",
}
PYTHON = {".py", ".pyi"}
LISTS = {
    ".txt",
    ".gitignore",
    ".gitattributes",
    ".gitleaksignore",
}  # 1 entry per line; a line starting with # is a comment
MARKERS = re.compile(r'^[ \t]*(?:#+|;+|--+|//+|/\*+|\*+/?|<!--|[rR]?(?:"""|\'\'\'|"|\'))?[ \t]*', re.MULTILINE)


class Rule(NamedTuple):
    """A kind of comment that is refused: why, and the phrases that show it (a space matches any white space)."""

    why: str
    phrases: tuple[str, ...]


RULES = (
    Rule(
        "names the work that made the code, not the code",
        (
            r"\b[Pp]hases?\s*\d",
            r"\bPRs?\s*#?\d",
            r"\([Pp]lan (?:[A-Z]|[a-z0-9]+-)",
            r"\b[Pp]lan (?:phase-|[a-z0-9]+(?:-[a-z0-9]+){2,})",
            r"\bOption [A-C]\b",
            r"\bPlan [AB]\b",
            r"\bplan step\b",
            r"\bPLAN\b",
            r"\bagent-workspace\b",
            r"\bjunk-redesign",
            r"\b[Dd]ecisions? [A-Z]?\d+\.\d",
            r"\bD\d{1,2}(?:\.\d+)?\b",
            r"\b(?:Opus|Gemini|Neon)(?: finding)? #?[mM]?\d",
            r"^[A-Z]\d{1,2}(?:(?: \+ |/)[A-Z]\d{1,2})*(?: \([a-z]\))?:",
            r"\((?!R1[58]\b)[A-PRTUW-Z]\d{1,2}(?:[,:] [^)\n]*)?\)",
        ),
    ),
    Rule(
        "tells what the code was",
        (
            r"\bused to (?:be|do|have|hold|return|take)\b",
            r"\b(?:[Pp]reviously|[Ff]ormerly|[Oo]riginally),? (?:this|it|we|the|in|was|were|a|an)\b",
            r"\b[Rr]edesign(?:ed|s)?\b",
            r"\bpre-(?:redesign|cutover|merge|refactor)\b(?!-)",
            r"(?:^|[.;(]\s*)(?:[Cc]opied|[Ee]xtracted|[Mm]oved|[Ss]plit out) (?:whole )?from\b",
            r"\bported\b",
            r"\b[Bb]ulk[- ]convert",
            r"\bkavita_enrich\b",
            r"(?<!\.)\boptimizer[/.]\w",
            r"\b(?:[Ss]een|[Mm]easured|[Oo]bserved|[Uu]ser|[Oo]n)\b[^\n]{0,30}\b20\d\d-\d\d-\d\d\b",
            r"\bold(?:er)? (?:metadata )?(?:tool|code|behaviou?r|implementation|version of this)\b",
            r"\b(?:before|since|after) (?:the|this) (?:fix|refactor|rewrite of this|redesign|cutover|port|merge)\b",
            r"\bas before\b",
        ),
    ),
    Rule(
        "tells what the code is to become",
        (
            r"\b(?:TODO|FIXME|XXX|HACK)\b",
            r"\bfor now\b",
            r"\b[Tt]emporary (?:hack|fix|workaround|solution|shim|code)",
            r"\b(?:[Rr]evisit|[Ff]ollow-?up (?:PR|change|work))\b",
            (
                r"\b(?:will|to) be (?:added|removed|replaced|implemented|dropped|renamed|moved|refactored) "
                r"(?:in|by|when|once|later)\b"
            ),
            r"\b(?:in|until|for) (?:a|the) (?:later|future|next) (?:PR|phase|change|version|release|session)\b",
            r"\bnot (?:yet )?(?:implemented|wired|built) yet\b",
            r"\bnot yet (?:implemented|wired|built|supported)\b",
            r"\bis deferred\b",
            r"\buntil the pilot\b",
        ),
    ),
    Rule(
        "instructs whoever edits the code",
        (
            r"\b(?:next|future) (?:agents?|sessions?|developers?|maintainers?)\b",
            (
                r"\b(?:[Dd]o not|[Dd]on't|[Nn]ever) (?:remove|delete|change|edit|modify|touch|refactor|rename) "
                r"(?:this|these)\b"
            ),
            r"\bNOTE TO\b",
            r"\b(?:[Pp]lease|[Rr]emember to|[Mm]ake sure to|[Bb]e sure to) ",
        ),
    ),
)
FINDERS = [(rule.why, re.compile("|".join(rule.phrases).replace(" ", r"\s+"), re.MULTILINE)) for rule in RULES]


class Finding(NamedTuple):
    """1 refused phrase: its file, line, text and why."""

    path: str
    line: int
    phrase: str
    why: str


class Comment(NamedTuple):
    """A comment as written: its first line, its text, and whether only white space precedes it there."""

    line: int
    text: str
    alone: bool


def _python(text: str) -> Iterator[Comment]:
    """Yield the comments of Python source."""
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            yield Comment(token.start[0], token.string, not token.line[: token.start[1]].strip())


def _docstrings(text: str) -> Iterator[tuple[int, str]]:
    """Yield (line, text without markers) of each docstring of Python source."""
    for node in ast.walk(ast.parse(text)):
        if (
            isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
            and ast.get_docstring(node, clean=False) is not None
        ):
            doc = node.body[0]
            yield doc.lineno, MARKERS.sub("", ast.get_source_segment(text, doc) or "")


def _lexed(text: str, lexer: str) -> Iterator[Comment]:
    """Yield the comments pygments' lexer finds."""
    line, before = 1, ""
    for kind, value in find_lexer_class_by_name(lexer)(stripnl=False, ensurenl=False).get_tokens(text):
        if kind in Token.Comment and kind not in Token.Comment.Preproc:
            yield Comment(line, value.rstrip("\n"), not before.strip())
        line += value.count("\n")
        before = value.rpartition("\n")[2] if "\n" in value else before + value


def _list(text: str) -> Iterator[Comment]:
    """Yield the comment lines of a plain list."""
    for line, value in enumerate(text.splitlines(), 1):
        if value.lstrip().startswith("#"):
            yield Comment(line, value, alone=True)


def comments(path: str, text: str) -> Iterator[tuple[int, str]]:
    """Yield (line, text without markers) of a file's docstrings and comments.

    A comment alone on the line after another continues it.
    """
    kind = _kind(path)
    if kind in PYTHON:
        yield from _docstrings(text)
        found = _python(text)
    elif kind in LISTS:
        found = _list(text)
    else:
        found = _lexed(text, LEXERS[kind])
    start, block = 0, ""
    for comment in sorted(found):
        if block and comment.alone and comment.line == start + block.count("\n") + 1:
            block += "\n" + comment.text
            continue
        if block:
            yield start, MARKERS.sub("", block)
        start, block = comment.line, comment.text.rstrip("\n")
    if block:
        yield start, MARKERS.sub("", block)


def _kind(path: str) -> str:
    """Return a file's suffix, or its name when it has none."""
    name = PurePosixPath(path)
    return name.suffix or name.name


def _is_read(path: str) -> bool:
    """Return whether the check reads this kind of file."""
    return _kind(path) in PYTHON | LISTS | LEXERS.keys()


def check(path: str, text: str) -> list[Finding]:
    """Return the findings of a file's text; none for a kind of file the check does not read."""
    if not _is_read(path):
        return []
    return [
        Finding(path, line + body.count("\n", 0, m.start()), " ".join(m.group().split()), why)
        for line, body in comments(path, text)
        for why, finder in FINDERS
        for m in finder.finditer(body)
    ]


def _git(*args: str) -> bytes:
    """Return a git command's output in the project."""
    git = shutil.which("git")
    if git is None:
        msg = "git is not on PATH"
        raise FileNotFoundError(msg)
    return subprocess.run([git, *args], cwd=ROOT, capture_output=True, check=True).stdout


def files(*, staged: bool) -> Iterator[tuple[str, bytes]]:
    """Yield (path, content) of the files to check: the staged ones as staged, else every tracked one on disk."""
    if staged:
        for path in _paths("diff", "--cached", "--name-only", "--diff-filter=d", "-z"):
            yield path, _git("show", f":{path}")
        return
    for path in _paths("ls-files", "-z"):
        if (ROOT / path).exists():  # a file deleted on disk is listed until its deletion is staged
            yield path, (ROOT / path).read_bytes()


def _checked(path: str, content: bytes) -> list[Finding]:
    """Return check's findings, or 1 naming the file when it cannot be read as what it is."""
    try:
        return check(path, content.decode("utf-8-sig"))
    except (UnicodeDecodeError, SyntaxError, tokenize.TokenError) as e:
        return [Finding(path, 1, str(e), "cannot be parsed")]


def _paths(*args: str) -> list[str]:
    """Return the paths a git listing gives, of the files the check reads."""
    return [path for path in _git(*args).decode().split("\0") if path and _is_read(path)]


def main(argv: list[str] | None = None) -> int:
    """Print every finding; see the module docstring."""
    parser = argparse.ArgumentParser(description="Refuse comments that do not describe the code as it is.")
    parser.add_argument("--staged", action="store_true", help="check only the files staged for commit, as staged")
    args = parser.parse_args(argv)
    found = [f for path, content in files(staged=args.staged) for f in _checked(path, content)]
    sys.stdout.write("".join(f"{f.path}:{f.line}: {f.why}: {f.phrase!a}\n" for f in found))
    if found:
        sys.stderr.write("comment_check: a comment describes the code as it is: reword it, or remove it\n")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
