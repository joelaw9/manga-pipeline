"""scripts/comment_check.py: which comments it refuses, what it reads as a comment, and the staged files it checks."""

import shutil
import subprocess

import pytest

from scripts import comment_check

from tests.timing import budget


@budget(load="pure")
@pytest.mark.parametrize(
    "comment",
    [
        "Phase 7c adds from_kavita",
        "settled in PR 4.5b",
        "settled in PR#385",
        "the cap (D21)",
        "D6.1: blocks stay scorable",
        "M14: build strips control characters",
        "measured (plan junk-cut-span-edges)",
        "see agent-workspace/notes.md",
        "seen on Kavita 0.9.1, 2026-11-15",
        "the redesigned store",
        "Copied from formats.py",
        "this used to be 524 flags",
        "the old code waited here",
        "TODO tidy",
        "kept for now",
        "subtract is deferred",
        "to be removed in the next PR",
        "future agents read this first",
        "do not change this",
    ],
)
def test_refused(comment):
    assert comment_check.check("a.py", f"x = 1  # {comment}\n"), "a comment on another state of the code is refused"
    assert comment_check.check("a.py", f'"""{comment}"""\n'), "a docstring is read as a comment is"


@budget(load="pure")
@pytest.mark.parametrize(
    "comment",
    [
        "None when Kavita no longer holds the series",
        "a later run tries again",
        "the series' old name stays its localized name",
        "season 2 (S2) starts at 10",
        "phases of the moon",
        "the plan's kept pages",
        "a temporary file, removed at the end",
        "never deleted: the row is history",
        "other sessions holding the lock",
        "rated for adults (R18)",
        "pages extracted from the archive",
        "the plan read-only callers share",
        "never delete it: Kavita reads it",
        "a series with an `.optimizer.json` record",
    ],
)
def test_allowed(comment):
    assert comment_check.check("a.py", f"x = 1  # {comment}\n") == [], "what the program does at run time is allowed"


@budget(load="pure")
def test_only_comments_are_read():
    text = 'x = "Phase 7"\nredesigned = f"{x} TODO"\nsql(\n    """TODO""",\n)\n'
    assert comment_check.check("a.py", text) == [], "a string or a name is no comment"


@budget(load="pure")
def test_phrase_over_a_line_break_is_found_at_its_line():
    text = "x = 1\n# one\n# two. Copied\n# from there\n\n# fine\n"
    (found,) = comment_check.check("a.py", text)
    assert (found.line, found.phrase) == (3, ". Copied from"), "following comments are 1 text; the line is the phrase's"


@budget(load="pure")
@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("a.sql", "SELECT 1; -- Phase 7\n"),
        ("a.html", "<script>\n// TODO\nlet a;\n</script>\n<!-- x -->\n"),
        ("a.toml", "a = 1  # Phase 7\n"),
        ("config.yaml.example", "a: 1  # Phase 7\n"),
        ("deploy/a.service", "[Unit]\n# Phase 7\n"),
        (".githooks/pre-commit", "#!/bin/sh\n# Phase 7\n"),
        (".gitignore", "# Phase 7\na/\n"),
        ("rules.txt", "Boys' Love\n# Phase 7\nGirls' Love\n"),
    ],
)
def test_every_kind_of_file_is_read(path, text):
    assert len(comment_check.check(path, text)) == 1, "1 comment is refused in each language"


@budget(load="pure")
def test_a_blank_line_or_code_ends_a_comment():
    assert comment_check.check("a.sql", "-- copied\n\n-- from here\n") == [], "a blank line parts 2 comments"
    text = '# h\n"""One. Copied\n"""\n\n# from here\n'
    assert comment_check.check("a.py", text) == [], "a blank line ends a docstring too"
    text = 'def f():\n    """Copied\n    """\n    # from here\n'
    assert comment_check.check("a.py", text) == [], "a docstring and a comment are 2 texts"
    assert comment_check.check("a.py", "# Copied\nx = 1  # from here\n") == [], "code parts 2 comments"


@budget(load="pure")
@pytest.mark.parametrize("text", ["#  M14: x\n", "def f():\n    '''M14: x'''\n", 'def f():\n    r"""M14: x"""\n'])
def test_a_label_is_found_after_any_marker(text):
    assert len(comment_check.check("a.py", text)) == 1, "a label that opens a comment is refused"


@budget(load="pure")
def test_a_docstring_is_read_at_its_own_lines():
    text = 'x = 1\n\f\ndef f(a="TODO"):\n    """Phase 7"""\n'
    assert [f.line for f in comment_check.check("a.py", text)] == [4], "a form feed ends no line; a default is code"


@budget(load="pure")
def test_unlisted_kind_is_not_read():
    assert comment_check.check("a.md", "<!-- TODO -->") == [], "a kind of file LEXERS does not name is not read"


@budget(load="subprocess")
def test_staged_reads_the_index(tmp_path, monkeypatch, capsys):
    git_exe = shutil.which("git")
    assert git_exe is not None, "git is on PATH"

    def git(*args):
        subprocess.run([git_exe, *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    monkeypatch.setattr(comment_check, "ROOT", tmp_path)
    (tmp_path / "a.py").write_text("# Phase 7\n", encoding="utf-8")
    git("add", "a.py")
    (tmp_path / "a.py").write_text("# fine\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("# TODO\n", encoding="utf-8")
    assert comment_check.main(["--staged"]) == 1, "the staged text is refused, whatever the working tree holds"
    assert "a.py:1:" in capsys.readouterr().out
    assert comment_check.main([]) == 0, "without --staged the working tree's text of the tracked files is read"
    git("add", "a.py")
    assert comment_check.main(["--staged"]) == 0, "a clean staged file passes; an unstaged one is not read"
    (tmp_path / "b.py").unlink()
    git("rm", "-q", "--cached", "a.py")
    (tmp_path / "c.py").write_text("# fine\n", encoding="utf-8")
    git("add", "c.py")
    (tmp_path / "c.py").unlink()
    assert comment_check.main([]) == 0, "a tracked file deleted on disk is passed over"
    (tmp_path / "c.py").write_text("def (\n", encoding="utf-8")
    capsys.readouterr()
    assert comment_check.main([]) == 1, "a file that does not parse is refused"
    assert "c.py:1: cannot be parsed" in capsys.readouterr().out, "and named"
