"""Generate a deterministic markdown mutation-testing baseline report from mutmut 3.x `.meta` files.

Reads every `<module>.py.meta` under `--mutants` and cross-checks against every `.py` file under `--source`
(default `manga_pipeline`) so 0-mutant modules are still accounted for. Refuses incomplete runs (`not_checked > 0`
or `interrupted > 0`) with exit code 2.

Usage:
    python scripts/mutation_report.py --mutants mutants --source manga_pipeline --out baseline.md
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeIs

STATUS_BY_EXIT_CODE: dict[int | None, str] = {
    1: "killed",
    3: "killed",
    0: "survived",
    5: "no_tests",
    33: "no_tests",
    2: "interrupted",
    None: "not_checked",
    34: "skipped",
    35: "suspicious",
    36: "timeout",
    -24: "timeout",
    24: "timeout",
    152: "timeout",
    255: "timeout",
    37: "typecheck",
    -11: "segfault",
    -9: "segfault",
}


class ReportError(Exception):
    """Raised when mutation metadata is missing, malformed, or incomplete."""


@dataclass(frozen=True)
class Counts:
    """Aggregated mutant status counts for 1 module or the whole run."""

    killed: int = 0
    survived: int = 0
    timeout: int = 0
    segfault: int = 0
    suspicious: int = 0
    no_tests: int = 0
    skipped: int = 0
    typecheck: int = 0
    not_checked: int = 0
    interrupted: int = 0
    other: int = 0

    @property
    def total(self) -> int:
        """Total mutants across all statuses."""
        return (
            self.killed
            + self.survived
            + self.timeout
            + self.segfault
            + self.suspicious
            + self.no_tests
            + self.skipped
            + self.typecheck
            + self.not_checked
            + self.interrupted
            + self.other
        )

    @property
    def killed_effective(self) -> int:
        """Mutants caught by tests or type checking."""
        return self.killed + self.typecheck

    @property
    def scored(self) -> int:
        """Denominator for mutation score (excludes skipped, not_checked, interrupted)."""
        return (
            self.killed_effective
            + self.survived
            + self.timeout
            + self.segfault
            + self.suspicious
            + self.no_tests
            + self.other
        )

    @property
    def other_bucket(self) -> int:
        """Non-killed, non-survived, non-timeout counts for compact per-module display."""
        return self.segfault + self.suspicious + self.no_tests + self.skipped + self.other

    def score_text(self) -> str:
        """Format mutation score percentage, or `n/a` when no scored mutants exist."""
        if self.scored == 0:
            return "n/a"
        return f"{(self.killed_effective / self.scored) * 100.0:.2f}%"


@dataclass(frozen=True)
class ModuleRow:
    """Mutation summary for 1 Python module."""

    module: str
    counts: Counts


def _is_mapping(value: object) -> TypeIs[Mapping[object, object]]:
    return isinstance(value, Mapping)


def _parse_meta(path: Path) -> Counts:
    """Parse 1 mutmut 3.x `.meta` JSON file into Counts."""
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"cannot read metadata file {path}: {exc}"
        raise ReportError(msg) from exc
    if not _is_mapping(raw):
        msg = f"metadata file {path} must contain a JSON object"
        raise ReportError(msg)
    exit_codes: object = raw.get("exit_code_by_key")
    if not _is_mapping(exit_codes):
        msg = f"metadata file {path} missing dict field 'exit_code_by_key'"
        raise ReportError(msg)

    tally: dict[str, int] = {}
    for key, value in exit_codes.items():
        if not isinstance(key, str):
            msg = f"metadata file {path} has non-string mutant key {key!r}"
            raise ReportError(msg)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            msg = f"metadata file {path} has invalid exit code {value!r} for {key}"
            raise ReportError(msg)
        status = STATUS_BY_EXIT_CODE.get(value, "other")
        tally[status] = tally.get(status, 0) + 1

    return Counts(
        killed=tally.get("killed", 0),
        survived=tally.get("survived", 0),
        timeout=tally.get("timeout", 0),
        segfault=tally.get("segfault", 0),
        suspicious=tally.get("suspicious", 0),
        no_tests=tally.get("no_tests", 0),
        skipped=tally.get("skipped", 0),
        typecheck=tally.get("typecheck", 0),
        not_checked=tally.get("not_checked", 0),
        interrupted=tally.get("interrupted", 0),
        other=tally.get("other", 0),
    )


def _sum_counts(rows: Sequence[ModuleRow]) -> Counts:
    """Sum Counts across all modules."""
    return Counts(
        killed=sum(r.counts.killed for r in rows),
        survived=sum(r.counts.survived for r in rows),
        timeout=sum(r.counts.timeout for r in rows),
        segfault=sum(r.counts.segfault for r in rows),
        suspicious=sum(r.counts.suspicious for r in rows),
        no_tests=sum(r.counts.no_tests for r in rows),
        skipped=sum(r.counts.skipped for r in rows),
        typecheck=sum(r.counts.typecheck for r in rows),
        not_checked=sum(r.counts.not_checked for r in rows),
        interrupted=sum(r.counts.interrupted for r in rows),
        other=sum(r.counts.other for r in rows),
    )


def collect(mutants_dir: Path, source_dir: Path) -> list[ModuleRow]:
    """Collect per-module counts for every `.py` file under `source_dir` from `mutants_dir`."""
    if not mutants_dir.is_dir():
        msg = f"mutants directory not found: {mutants_dir}"
        raise ReportError(msg)
    if not source_dir.is_dir():
        msg = f"source directory not found: {source_dir}"
        raise ReportError(msg)

    pkg_name = source_dir.name
    source_files = sorted(p for p in source_dir.rglob("*.py") if "__pycache__" not in p.parts)
    if not source_files:
        msg = f"no Python files found under {source_dir}"
        raise ReportError(msg)

    rows: list[ModuleRow] = []
    for src in source_files:
        rel = src.relative_to(source_dir)
        module = f"{pkg_name}/{rel.as_posix()}"
        meta_path = mutants_dir / pkg_name / f"{rel.as_posix()}.meta"
        counts = _parse_meta(meta_path) if meta_path.is_file() else Counts()
        rows.append(ModuleRow(module=module, counts=counts))

    totals = _sum_counts(rows)
    if totals.not_checked > 0 or totals.interrupted > 0:
        msg = (
            f"incomplete mutation run: {totals.not_checked} not_checked, {totals.interrupted} interrupted "
            "(finish `mutmut run` before generating a baseline)"
        )
        raise ReportError(msg)

    return sorted(rows, key=lambda r: (-r.counts.survived, -r.counts.total, r.module))


def _commit_from_stats(mutants_dir: Path) -> str:
    """Read `git_commit` from `mutmut-stats.json` if present, else `unknown`."""
    stats_path = mutants_dir / "mutmut-stats.json"
    if not stats_path.is_file():
        return "unknown"
    try:
        raw: object = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "unknown"
    if _is_mapping(raw):
        commit: object = raw.get("git_commit")
        if isinstance(commit, str) and commit.strip():
            return commit.strip()[:12]
    return "unknown"


def render(
    rows: Sequence[ModuleRow],
    *,
    commit: str,
    run_date: str,
    mutmut_version: str,
) -> str:
    """Render the deterministic markdown baseline report."""
    totals = _sum_counts(rows)
    formula = (
        "(killed + typecheck) / (killed + typecheck + survived + timeout + segfault + suspicious + no_tests + other)"
    )
    lines = [
        "# Mutation testing baseline",
        "",
        f"- **Commit:** `{commit}`",
        f"- **Date:** {run_date}",
        f"- **Tool:** `mutmut=={mutmut_version}` (`mutate_only_covered_lines = true`)",
        f"- **Modules:** {len(rows)}",
        f"- **Score formula:** `{formula}`",
        "",
        "## Summary",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Total mutants | {totals.total} |",
        f"| Killed | {totals.killed} |",
        f"| Caught by typecheck | {totals.typecheck} |",
        f"| Survived | {totals.survived} |",
        f"| Timeout | {totals.timeout} |",
        f"| Segfault | {totals.segfault} |",
        f"| Suspicious | {totals.suspicious} |",
        f"| No tests | {totals.no_tests} |",
        f"| Skipped | {totals.skipped} |",
        f"| Other | {totals.other} |",
        f"| **Mutation score** | **{totals.score_text()}** |",
        "",
        "## Per-module breakdown",
        "",
        "| Module | Total | Killed | Survived | Timeout | Other | Score |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| `{row.module}` | {row.counts.total} | {row.counts.killed_effective} | {row.counts.survived}"
        f" | {row.counts.timeout} | {row.counts.other_bucket} | {row.counts.score_text()} |"
        for row in rows
    )
    lines.append("")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a markdown mutation baseline from mutmut 3.x .meta files.")
    parser.add_argument("--mutants", type=Path, default=Path("mutants"), help="Path to mutmut's mutants/ directory.")
    parser.add_argument("--source", type=Path, default=Path("manga_pipeline"), help="Path to mutated source package.")
    parser.add_argument("--out", type=Path, required=True, help="Output markdown report path.")
    parser.add_argument("--commit", default=None, help="Git commit SHA (defaults to mutmut-stats.json git_commit).")
    parser.add_argument("--mutmut-version", default="3.8.1", help="mutmut version recorded in the report header.")
    parser.add_argument("--date", default=None, help="Run date YYYY-MM-DD (defaults to today UTC).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns 0 on success, 2 on missing/malformed/incomplete metadata."""
    args = _parser().parse_args(argv)
    mutants_dir: Path = args.mutants
    source_dir: Path = args.source
    out_path: Path = args.out
    commit: str = args.commit if isinstance(args.commit, str) else _commit_from_stats(mutants_dir)
    run_date: str = args.date if isinstance(args.date, str) else datetime.now(UTC).date().isoformat()
    mutmut_version: str = args.mutmut_version

    try:
        rows = collect(mutants_dir, source_dir)
    except ReportError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    text = render(rows, commit=commit, run_date=run_date, mutmut_version=mutmut_version)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
