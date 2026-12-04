"""Offline unit tests for scripts/mutation_report.py."""

import json

from scripts import mutation_report

from tests.timing import budget


def _write_meta(mutants_dir, rel_py, exit_codes):
    path = mutants_dir / f"{rel_py}.meta"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"exit_code_by_key": exit_codes}), encoding="utf-8")


@budget(load="fs")
def test_report_aggregates_sorts_and_includes_zero_mutant_modules(tmp_path):
    src = tmp_path / "manga_pipeline"
    (src / "sub").mkdir(parents=True)
    (src / "__init__.py").write_text("", encoding="utf-8")
    (src / "a.py").write_text("x = 1\n", encoding="utf-8")
    (src / "sub" / "b.py").write_text("y = 2\n", encoding="utf-8")

    mutants = tmp_path / "mutants"
    mutants.mkdir()
    (mutants / "mutmut-stats.json").write_text(json.dumps({"git_commit": "abcdef1234567890"}), encoding="utf-8")
    # __init__.py intentionally has no .meta file to verify 0-mutant enumeration from --source
    _write_meta(mutants, "manga_pipeline/a.py", {"m1": 1, "m2": 3, "m3": 0, "m4": 36})
    _write_meta(mutants, "manga_pipeline/sub/b.py", {"m1": 0, "m2": 0, "m3": 37, "m4": 34})

    out = tmp_path / "out" / "baseline.md"
    code = mutation_report.main(
        ["--mutants", str(mutants), "--source", str(src), "--out", str(out), "--date", "2026-11-29"]
    )
    assert code == 0, "complete run must exit 0"
    text = out.read_text(encoding="utf-8")
    assert "`abcdef123456`" in text, "commit is taken from mutmut-stats.json"
    assert "| **Mutation score** | **42.86%** |" in text, "3 effective kills (2 killed + 1 typecheck) / 7 scored"
    assert "| `manga_pipeline/__init__.py` | 0 | 0 | 0 | 0 | 0 | n/a |" in text, "0-mutant module without .meta listed"
    pos_b = text.index("`manga_pipeline/sub/b.py`")
    pos_a = text.index("`manga_pipeline/a.py`")
    pos_init = text.index("`manga_pipeline/__init__.py`")
    assert pos_b < pos_a < pos_init, "modules sort by survived desc, then total desc, then name"


@budget(load="fs")
def test_report_refuses_incomplete_run_with_not_checked_mutants(tmp_path, capsys):
    src = tmp_path / "manga_pipeline"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n", encoding="utf-8")
    mutants = tmp_path / "mutants"
    _write_meta(mutants, "manga_pipeline/a.py", {"m1": 1, "m2": None})

    out = tmp_path / "baseline.md"
    code = mutation_report.main(["--mutants", str(mutants), "--source", str(src), "--out", str(out)])
    assert code == 2, "incomplete run must exit 2"
    assert "not_checked" in capsys.readouterr().err
    assert not out.exists(), "refused run writes no output"


@budget(load="fs")
def test_report_refuses_missing_or_malformed_metadata(tmp_path, capsys):
    src = tmp_path / "manga_pipeline"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n", encoding="utf-8")
    out = tmp_path / "baseline.md"

    assert mutation_report.main(["--mutants", str(tmp_path / "missing"), "--source", str(src), "--out", str(out)]) == 2
    assert "not found" in capsys.readouterr().err

    mutants = tmp_path / "mutants"
    _write_meta(mutants, "manga_pipeline/a.py", {"m1": True})
    assert mutation_report.main(["--mutants", str(mutants), "--source", str(src), "--out", str(out)]) == 2
    assert "invalid exit code" in capsys.readouterr().err
