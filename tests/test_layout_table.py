"""scripts/layout_check.py: which paths a Layout row names, and that every module of the repo has a row."""

from scripts import layout_check

from tests.timing import budget


@budget(load="pure")
def test_a_shared_first_cell_names_each_file_in_its_folder():
    rows = [(["manga_pipeline/intake.py", "process.py"], ["the parts"])]
    assert layout_check.named(rows) == {"manga_pipeline/intake.py", "manga_pipeline/process.py"}, (
        "a later span of a first cell takes the first span's folder"
    )


@budget(load="pure")
def test_a_folder_row_names_only_its_listed_files():
    rows = [(["manga_pipeline/metadata/"], ["sources.py", "due", "manga_pipeline/other.py"])]
    assert layout_check.named(rows) == {"manga_pipeline/metadata/", "manga_pipeline/metadata/sources.py"}, (
        "a folder row names a file by `<file>.py`; a function's name or another folder's path does not count"
    )


@budget(load="fs")
def test_every_module_has_a_layout_row():
    assert len(layout_check.modules()) > 100, "the scan finds the program's modules (about 140), not none"
    missing = layout_check.missing()
    assert not missing, f"modules with no row in AGENTS.md's Layout table: {missing}"


@budget(load="fs")
def test_the_check_names_a_module_without_a_row(tmp_path, monkeypatch, capsys):
    table = "## Layout\n\n| Path | Role |\n|---|---|\n| `scripts/a.py` | a |\n"
    (tmp_path / "AGENTS.md").write_text(table, encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    for name in ("a.py", "b.py"):
        (tmp_path / "scripts" / name).write_text("", encoding="utf-8")
    monkeypatch.setattr(layout_check, "ROOT", tmp_path)
    assert layout_check.main() == 1, "a module without a row is refused"
    assert capsys.readouterr().out == "scripts/b.py: no row in AGENTS.md's Layout table\n", "and named, the other not"
