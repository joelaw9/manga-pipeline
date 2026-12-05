"""AGENTS.md's Layout table names every module of the program and its scripts (AGENTS.md, "Layout").

A file is named by a row whose first cell lists its path (a later code span in that cell takes the first span's folder:
`manga_pipeline/intake.py`, `process.py`, `export.py`), or by its folder's row (a first cell ending in `/`) whose role
cell names `<file>.py`. A path mentioned in another row's role cell does not count.
"""

from pathlib import Path, PurePosixPath

from markdown_it import MarkdownIt
from markdown_it.token import Token

from tests.timing import budget

ROOT = Path(__file__).resolve().parent.parent
COVERED = ("manga_pipeline", "scripts")


def layout_rows(source: str) -> list[tuple[list[str], list[str]]]:
    """Return the Layout table's rows as (code spans of the first cell, code spans of the role cell)."""
    tokens = MarkdownIt("commonmark").enable("table").parse(source)
    start = next(
        i for i, tok in enumerate(tokens) if tok.type == "heading_open" and tokens[i + 1].content.strip() == "Layout"
    )
    table = next(i for i in range(start, len(tokens)) if tokens[i].type == "table_open")
    rows: list[tuple[list[str], list[str]]] = []
    cells: list[list[str]] = []
    for tok in tokens[table:]:
        if tok.type == "table_close":
            break
        if tok.type == "tr_open":
            cells = []
        elif tok.type == "inline":
            cells.append(_code_spans(tok))
        elif tok.type == "tr_close":
            rows.append((cells[0], cells[1]))  # the header row too: its first cell holds no path
    return rows


def _code_spans(inline: Token) -> list[str]:
    """Return the contents of an inline token's code spans."""
    return [child.content for child in inline.children or [] if child.type == "code_inline"]


def named(rows: list[tuple[list[str], list[str]]]) -> set[str]:
    """Return the repo paths the table names: each first cell's paths, and each folder row's `<file>.py` spans."""
    out: set[str] = set()
    for first, role in rows:
        if not first:
            continue
        folder = PurePosixPath(first[0]).parent
        for span in first:
            path = span if "/" in span else str(folder / span)
            out.add(path)
            if path.endswith("/"):
                out |= {f"{path}{name}" for name in role if name.endswith(".py") and "/" not in name}
    return out


def modules() -> list[str]:
    """Return every Python file of the program and its scripts, but package markers."""
    return sorted(
        p.relative_to(ROOT).as_posix()
        for folder in COVERED
        for p in (ROOT / folder).rglob("*.py")
        if p.name != "__init__.py" and "__pycache__" not in p.parts
    )


@budget(load="pure")
def test_a_shared_first_cell_names_each_file_in_its_folder():
    rows = [(["manga_pipeline/intake.py", "process.py"], ["the parts"])]
    assert named(rows) == {"manga_pipeline/intake.py", "manga_pipeline/process.py"}, (
        "a later span of a first cell takes the first span's folder"
    )


@budget(load="pure")
def test_a_folder_row_names_only_its_listed_files():
    rows = [(["manga_pipeline/metadata/"], ["sources.py", "due", "manga_pipeline/other.py"])]
    assert named(rows) == {"manga_pipeline/metadata/", "manga_pipeline/metadata/sources.py"}, (
        "a folder row names a file by `<file>.py`; a function's name or another folder's path does not count"
    )


@budget(load="fs")
def test_every_module_has_a_layout_row():
    listed = named(layout_rows((ROOT / "AGENTS.md").read_text(encoding="utf-8")))
    found = modules()
    assert len(found) > 100, "the scan finds the program's modules (about 140), not none"
    missing = [m for m in found if m not in listed]
    assert not missing, f"modules with no row in AGENTS.md's Layout table: {missing}"
