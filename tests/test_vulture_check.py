"""scripts/vulture_check.py: which findings are TypedDict fields, and where a vulture report line points."""

import ast
from pathlib import Path

from scripts import vulture_check

from tests.timing import budget

SOURCE = """\
from typing import TypedDict
import typing

class Plain(TypedDict):
    a: int
    b: str

class Generic[T](typing.TypedDict, total=False):
    c: T

class Child(Plain):
    d: int

class NotTyped:
    e: int

    def f(self) -> None:
        g: int = 1

def h() -> None:
    i: int = 2
"""


@budget(load="pure")
def test_the_fields_of_typeddicts_are_located_and_nothing_else():
    path = Path("m.py")
    assert vulture_check.typeddict_fields({path: ast.parse(SOURCE)}) == {(path, 5), (path, 6), (path, 9), (path, 12)}, (
        "a field of a TypedDict (plain, generic, through typing, or inheriting one) is located; a field of another "
        "class and an annotated variable in a function are not"
    )


@budget(load="pure")
def test_a_typeddict_inheriting_one_of_another_module_is_found():
    base, child = Path("base.py"), Path("child.py")
    trees = {
        base: ast.parse("from typing import TypedDict\nclass Base(TypedDict):\n    a: int\n"),
        child: ast.parse("from base import Base\nclass Child(Base):\n    b: int\n"),
    }
    assert vulture_check.typeddict_fields(trees) == {(base, 3), (child, 3)}, "a subclass of a TypedDict is one too"


@budget(load="pure")
def test_a_class_inheriting_a_functional_typeddict_is_one():
    path = Path("m.py")
    tree = ast.parse(
        "from typing import TypedDict\n"
        'Keyword = TypedDict("Keyword", {"class": str})\n'
        "class Child(Keyword):\n"
        "    a: int\n"
    )
    assert vulture_check.typeddict_fields({path: tree}) == {(path, 4)}, (
        "a class whose base is a functional TypedDict is a TypedDict: its fields are located"
    )


@budget(load="fs")
def test_a_report_line_gives_its_file_resolved_under_the_root_and_its_line(tmp_path):
    line = "manga_pipeline/clients/x.py:12: unused variable 'a' (60% confidence)"
    assert vulture_check.location(line, tmp_path) == ((tmp_path / "manga_pipeline" / "clients" / "x.py").resolve(), 12)


@budget(load="pure")
def test_module_qualified_and_generic_typeddict_subclasses_and_name_collision_isolation():
    """Minor #20 + T19: resolves module.ClassName, subscripts, AnnAssign TypedDict, and isolates name collisions."""
    base = Path("pkg/base.py")
    other = Path("pkg/other.py")
    child = Path("pkg/child.py")
    trees = {
        base: ast.parse(
            "import typing\n"
            "class Base[T](typing.TypedDict):\n"
            "    a: T\n"
            'Func: object = typing.TypedDict("Func", {"x": int})\n'
        ),
        other: ast.parse("class Base:\n    unrelated: int\n"),
        child: ast.parse(
            "from pkg import base, other\n"
            "class Good(base.Base[int]):\n"
            "    b: int\n"
            "class GoodFunc(base.Func):\n"
            "    c: str\n"
            "class NotTyped(other.Base):\n"
            "    d: int\n"
        ),
    }
    assert vulture_check.typeddict_fields(trees) == {(base, 3), (child, 3), (child, 5)}, (
        "module-qualified generic and AnnAssign functional TypedDicts are tracked; same-named non-TypedDict is not"
    )


@budget(load="fs")
def test_vulture_check_main_exit_codes(tmp_path, monkeypatch, capsys):
    """T19: main() returns 0 when only TypedDict fields are reported, 1 on real dead code, and vulture rc on error."""
    pkg = tmp_path / "manga_pipeline"
    pkg.mkdir()
    src = pkg / "m.py"
    src.write_text("from typing import TypedDict\nclass T(TypedDict):\n    a: int\nunused = 1\n", encoding="utf-8")
    monkeypatch.setattr(vulture_check, "ROOT", tmp_path)

    def fake_run(returncode: int, stdout: str, stderr: str = ""):
        return lambda *_a, **_kw: vulture_check.subprocess.CompletedProcess(["vulture"], returncode, stdout, stderr)

    monkeypatch.setattr(
        vulture_check.subprocess,
        "run",
        fake_run(3, "manga_pipeline/m.py:3: unused variable 'a' (60% confidence)\n"),
    )
    assert vulture_check.main() == 0
    assert capsys.readouterr().out == ""

    monkeypatch.setattr(
        vulture_check.subprocess,
        "run",
        fake_run(3, "manga_pipeline/m.py:4: unused variable 'unused' (60% confidence)\n"),
    )
    assert vulture_check.main() == 1
    assert "unused variable 'unused'" in capsys.readouterr().out

    monkeypatch.setattr(vulture_check.subprocess, "run", fake_run(2, "", "vulture: syntax error\n"))
    assert vulture_check.main() == 2
    assert "syntax error" in capsys.readouterr().err


@budget(load="fs")
def test_vulture_check_skips_only_redesign_in_progress_files(tmp_path, monkeypatch, capsys):
    pkg = tmp_path / "manga_pipeline" / "junk"
    pkg.mkdir(parents=True)
    wip = pkg / "wip.py"
    live = pkg / "live.py"
    wip.write_text("unused_wip = 1\n", encoding="utf-8")
    live.write_text("unused_live = 1\n", encoding="utf-8")
    monkeypatch.setattr(vulture_check, "ROOT", tmp_path)
    monkeypatch.setattr(vulture_check, "REDESIGN_IN_PROGRESS", ("manga_pipeline/junk/wip.py",))

    def fake_run(returncode: int, stdout: str, stderr: str = ""):
        return lambda *_a, **_kw: vulture_check.subprocess.CompletedProcess(["vulture"], returncode, stdout, stderr)

    monkeypatch.setattr(
        vulture_check.subprocess,
        "run",
        fake_run(3, "manga_pipeline/junk/wip.py:1: unused variable 'unused_wip' (60% confidence)\n"),
    )
    assert vulture_check.main() == 0
    assert capsys.readouterr().out == ""

    monkeypatch.setattr(
        vulture_check.subprocess,
        "run",
        fake_run(
            3,
            "manga_pipeline/junk/wip.py:1: unused variable 'unused_wip' (60% confidence)\n"
            "manga_pipeline/junk/live.py:1: unused variable 'unused_live' (60% confidence)\n",
        ),
    )
    assert vulture_check.main() == 1
    out = capsys.readouterr().out
    assert "unused_wip" not in out
    assert "unused_live" in out
