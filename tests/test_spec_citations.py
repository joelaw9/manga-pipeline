"""scripts/citation_check.py: what it reads as a citation, and that every citation of the repo names a section."""

import pytest

from scripts import citation_check

from tests.timing import budget


def _names(texts):
    return [name for text in texts for name in citation_check.cited(text)]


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
    assert citation_check.cited(text) == names, "every quoted name of a citation is read, and nothing after it ends"


@budget(load="pure")
def test_wrapped_comment_lines_read_as_1_citation():
    source = '# the check (SPEC "Chapter stages",\n# "Needs human")\nx = 1\n'
    assert _names(citation_check.python_texts(source)) == [
        "Chapter stages",
        "Needs human",
    ], "a citation wrapped over consecutive comment lines is read whole"


@budget(load="pure")
def test_comment_runs_join_consecutive_comment_lines_only():
    sql = '-- Schema step (SPEC "State",\n-- "Conversion")\nCREATE TABLE x ();\n-- (SPEC "Parts")\n'
    assert _names(citation_check.comment_runs(sql, "--")) == [
        "State",
        "Conversion",
        "Parts",
    ], "a run of consecutive comment lines reads as 1 text; a code line ends it"


@budget(load="pure")
def test_f_string_text_is_read():
    source = "x = f\"SPEC 'Bad downloads': not renamed when {y}\"\n"
    assert _names(citation_check.python_texts(source)) == ["Bad downloads"], "an f-string's text is read"


@budget(2.0, load="fs")  # ~300 files tokenized and parsed
def test_every_spec_citation_names_a_spec_section():
    found = citation_check.all_citations()
    assert sum(map(len, found.values())) > 900, "the scan finds the repo's citations (about 1,060), not none"
    unknown = citation_check.unknown(found)
    assert not unknown, f"SPEC citations naming no docs/spec heading: {unknown}"


@budget(load="fs")
def test_the_check_names_a_wrong_citation_and_its_file(tmp_path, monkeypatch, capsys):
    (tmp_path / "docs" / "spec").mkdir(parents=True)
    (tmp_path / "docs" / "spec" / "a.md").write_text("## Parts\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "x.py").write_text('# (SPEC "Parts", "Gone")\n', encoding="utf-8")
    monkeypatch.setattr(citation_check, "ROOT", tmp_path)
    monkeypatch.setattr(citation_check, "MARKDOWN", ())
    assert citation_check.main() == 1, "a citation that names no heading is refused"
    assert capsys.readouterr().out == 'scripts/x.py: SPEC "Gone"\n', "the wrong name and its file, not the right one"
