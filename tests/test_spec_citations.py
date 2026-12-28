"""Every SPEC citation names a section of the spec (AGENTS.md, "Code standards": docstrings name their SPEC section).

A citation is `SPEC` followed by 1 or more quoted names: `SPEC "Parts"`, `SPEC "CLI", "Run lock"`,
`SPEC "State", Layout; "Conversion"`; every quoted name in it must be a `##` or `###` heading of `docs/spec/*.md`.
Citations are read from Python comments and string literals (tokenize; consecutive comment lines joined, so a wrapped
citation reads whole), from the inline text of the Markdown docs (markdown-it), and from the comment lines of the other
files that cite.
"""

import functools
import io
import re
import tokenize
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

from tests.timing import budget

ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIRS = ("manga_pipeline", "scripts", "tests")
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
        elif tok.type not in {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}:
            if run:
                texts.append(" ".join(run))
                run = []
            if tok.type in {tokenize.STRING, tokenize.FSTRING_MIDDLE}:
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
        if "__pycache__" not in p.parts and p != Path(__file__).resolve()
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
        for text in read(path.read_text(encoding="utf-8")):
            for name in cited(text):
                found.setdefault(name, []).append(path.relative_to(ROOT).as_posix())
    return found


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ('(SPEC "Parts")', ["Parts"]),
        ('(SPEC "CLI", "Run lock", "Logging", "Preflight")', ["CLI", "Run lock", "Logging", "Preflight"]),
        ('SPEC "State", Layout; "Conversion"', ["State", "Conversion"]),
        ('SPEC "Retroactive updates", Split chapters)', ["Retroactive updates"]),
        ('SPEC "Bad downloads" and "Publishing"', ["Bad downloads", "Publishing"]),
        ('SPEC "Bad\n    downloads"', ["Bad downloads"]),
        ('SPEC "Parts": the order is "x"', ["Parts"]),
        ("\"SPEC 'Parts': in order\"", ["Parts"]),
        ("SPEC 'CLI', 'Run lock'", ["CLI", "Run lock"]),
    ],
)
@budget(load="pure")
def test_a_citation_names_every_quoted_section_in_its_list(text, names):
    assert cited(text) == names, "every quoted name of a citation is read, and nothing after it ends"


@budget(load="pure")
def test_wrapped_comment_lines_read_as_1_citation():
    source = '# the check (SPEC "Chapter stages",\n# "Needs human")\nx = 1\n'
    assert [n for t in python_texts(source) for n in cited(t)] == ["Chapter stages", "Needs human"], (
        "a citation wrapped over consecutive comment lines is read whole"
    )


@budget(load="pure")
def test_comment_runs_join_consecutive_comment_lines_only():
    sql = '-- Schema step (SPEC "State",\n-- "Conversion")\nCREATE TABLE x ();\n-- (SPEC "Parts")\n'
    assert [n for t in comment_runs(sql, "--") for n in cited(t)] == ["State", "Conversion", "Parts"], (
        "a run of consecutive comment lines reads as 1 text; a code line ends it"
    )


@budget(load="pure")
def test_f_string_text_is_read():
    source = "x = f\"SPEC 'Bad downloads': not renamed when {y}\"\n"
    assert [n for t in python_texts(source) for n in cited(t)] == ["Bad downloads"], "an f-string's text is read"


@budget(2.0, load="fs")  # ~300 files tokenized and parsed
def test_every_spec_citation_names_a_spec_section():
    known = headings()
    found = all_citations()
    assert sum(map(len, found.values())) > 900, "the scan finds the repo's citations (about 1,060), not none"
    unknown = {name: sorted(set(files)) for name, files in found.items() if name not in known}
    assert not unknown, f"SPEC citations naming no docs/spec heading: {unknown}"
