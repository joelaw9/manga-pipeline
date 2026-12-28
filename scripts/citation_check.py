"""The citation check: every SPEC citation names a section of the spec (AGENTS.md, "Code standards").

A citation is `SPEC` followed by 1 or more quoted names: `SPEC "Parts"`, `SPEC "CLI", "Run lock"`,
`SPEC "State", Layout; "Conversion"`; every quoted name in it must be a `##` or `###` heading of `docs/spec/*.md`.
Citations are read from Python comments and string literals (tokenize; consecutive comment lines joined, so a wrapped
citation reads whole), from the inline text of the Markdown docs (markdown-it), and from the comment lines of the other
files that cite. EXAMPLES, whose citations are test data, is not read.

Usage: python scripts/citation_check.py. Exit status: 0 when nothing is found, 1 when a citation names no heading.
"""

import functools
import io
import re
import sys
import tokenize
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIRS = ("manga_pipeline", "scripts", "tests")
EXAMPLES = ROOT / "tests" / "test_spec_citations.py"
MARKDOWN = ("AGENTS.md", "SPEC.md", "README.md", "deploy/README.md")
# Files whose citations stand in comment lines (glob, comment marker): consecutive comment lines read as 1 text.
COMMENTED = (
    ("config.yaml.example", "#"),
    ("manga_pipeline/settings.yaml", "#"),
    ("pyproject.toml", "#"),
    (".github/workflows/tests.yml", "#"),
    ("tests/test_config.yaml", "#"),
    ("tests/test_settings.yaml", "#"),
    ("manga_pipeline/schema/*.sql", "--"),
)
# A name in double quotes, or in single quotes (a citation inside a double-quoted string: `"SPEC 'Parts': ..."`).
NAME = r"""(?:"[^"]+"|'[^']+')"""
# After a name: `, "B"`, `; "B"`, ` and "B"`, or `, subtopic words; "B"` (no quote, bracket or sentence stop between).
NEXT = r"""\s*(?:,\s*and\s+|,\s*(?:[^"',;:().]*;\s*)?|;\s*|\s+and\s+)""" + NAME
CITATION = re.compile(rf"SPEC\s+({NAME}(?:{NEXT})*)")
QUOTED = re.compile(r""""([^"]+)"|'([^']+)'""")

LAYOUT_TOKENS = frozenset({tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT})
TEXT_TOKENS = frozenset({tokenize.STRING, tokenize.FSTRING_MIDDLE})
MD = MarkdownIt("commonmark").enable("table")


def headings() -> set[str]:
    """Return the `##` and `###` headings of docs/spec/*.md."""
    out: set[str] = set()
    for path in sorted((ROOT / "docs" / "spec").glob("*.md")):
        tokens = MD.parse(path.read_text(encoding="utf-8"))
        out |= {
            tokens[i + 1].content.strip()
            for i, tok in enumerate(tokens)
            if tok.type == "heading_open" and tok.tag in {"h2", "h3"}
        }
    return out


def cited(text: str) -> list[str]:
    """Return every section name the citations in a flat text name, inner whitespace collapsed."""
    return [" ".join((d or s).split()) for m in CITATION.finditer(text) for d, s in QUOTED.findall(m.group(1))]


def python_texts(source: str) -> list[str]:
    """Return a module's comment runs (consecutive comment lines joined) and string literals, f-strings' text too."""
    texts: list[str] = []
    run: list[str] = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            run.append(tok.string.lstrip("#"))
        elif tok.type not in LAYOUT_TOKENS:
            if run:
                texts.append(" ".join(run))
                run = []
            if tok.type in TEXT_TOKENS:
                texts.append(tok.string)
    if run:
        texts.append(" ".join(run))
    return texts


def markdown_texts(source: str) -> list[str]:
    """Return a Markdown document's inline texts (paragraphs, list items, headings, table cells)."""
    return [tok.content for tok in MD.parse(source) if tok.type == "inline"]


def comment_runs(source: str, marker: str) -> list[str]:
    """Return a file's comment runs: consecutive lines holding the marker, the text after it joined."""
    texts: list[str] = []
    run: list[str] = []
    for line in [*source.splitlines(), ""]:
        if marker in line:
            run.append(line.split(marker, 1)[1])
        elif run:
            texts.append(" ".join(run))
            run = []
    return texts


def all_citations() -> dict[str, list[str]]:
    """Return {cited name: files citing it} over every file that cites the spec."""
    python = [
        p
        for folder in PYTHON_DIRS
        for p in sorted((ROOT / folder).rglob("*.py"))
        if "__pycache__" not in p.parts and p != EXAMPLES
    ]
    markdown = [ROOT / rel for rel in MARKDOWN] + sorted((ROOT / "docs" / "spec").glob("*.md"))
    readers = (
        [(p, python_texts) for p in python]
        + [(p, markdown_texts) for p in markdown]
        + [
            (p, functools.partial(comment_runs, marker=marker))
            for pattern, marker in COMMENTED
            for p in sorted(ROOT.glob(pattern))
        ]
    )
    found: dict[str, list[str]] = {}
    for path, read in readers:
        source = path.read_text(encoding="utf-8")
        if "SPEC" not in source:  # tokenizing is the scan's cost
            continue
        for text in read(source):
            for name in cited(text):
                found.setdefault(name, []).append(path.relative_to(ROOT).as_posix())
    return found


def unknown(citations: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return {cited name that is no heading: files citing it}."""
    known = headings()
    return {name: sorted(set(files)) for name, files in citations.items() if name not in known}


def main() -> int:
    """Print every citation that names no heading; see the module docstring."""
    found = unknown(all_citations())
    sys.stdout.write("".join(f'{path}: SPEC "{name}"\n' for name, files in found.items() for path in files))
    if found:
        sys.stderr.write("citation_check: a SPEC citation names a ## or ### heading of docs/spec/*.md\n")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
