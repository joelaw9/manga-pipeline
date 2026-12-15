"""Batch-sample and migrate multiple series using `source sample` and `source migrate` (SPEC "Source review").

Runs `manga_pipeline.cli source sample` serially on each user-supplied target and proceeds to
`manga_pipeline.cli source migrate --yes` only when every sampled `file ...` line passes (`better` or `duplicate`),
holding any series with a missing, mislabelled, unserved, refused, or non-matching chapter.

Continues past per-series `workflow.Refused` exits (exit 2 without CLI/config usage error) and held samples. Stops
immediately on every other non-zero child exit (unexpected/unreachable error 1, CLI/config error 2, lock held 3,
preflight/database/fleet version 4, SIGTERM 143, or signal termination).

Usage, from the project root:
    python -m scripts.batch_migrate --pair SERIES:NEW[:OLD[,OLD...]]... [--dry-run] [--chapters N] [--config PATH]
    python -m scripts.batch_migrate --plan PATH [--dry-run] [--chapters N] [--config PATH]

Exit codes: 0 all entries migrated (or clean under --dry-run), 1 completed with held/refused entries or stopped on
child exit 1, 2 bad CLI arguments, plan file, or child config/usage error, else the stopping child's exit code
(negative signal codes normalized to 128 + signal).
"""

import argparse
import io
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, NamedTuple, TypeIs

REFUSED_EXIT = 2
LOCK_EXIT = 3
SIGNAL_EXIT_BASE = 128
GOOD_BETTER_SUFFIX = ": better: would replace"
GOOD_DUP_MARKER = ": duplicate: would be dropped ("
UNCOVERED_PREFIX = "published keys no other linked manga lists: "
NOT_QUEUED_PREFIX = "not queued: "
PASSED_PREFIX = "passed "
PLAN_KEYS = frozenset({"series_id", "manga_id", "retire"})

type Status = Literal["MIGRATED", "WOULD_MIGRATE", "HELD", "REFUSED", "STOPPED"]


class Migration(NamedTuple):
    """One validated migration target: series id, new Suwayomi manga id, and optional old manga ids to retire."""

    series_id: int
    manga_id: int
    retire: tuple[int, ...]


class RunResult(NamedTuple):
    """Result of 1 `manga_pipeline.cli` subprocess invocation."""

    returncode: int
    stdout: str
    stderr: str


type Runner = Callable[[Sequence[str]], RunResult]


class SampleVerdict(NamedTuple):
    """Structured gate verdict over 1 `source sample` stdout."""

    passed: bool
    matched: int
    total: int
    reason: str
    bad_lines: tuple[str, ...]


class EntryOutcome(NamedTuple):
    """Outcome of processing 1 Migration entry in `run_batch`."""

    migration: Migration
    status: Status
    detail: str
    notes: tuple[str, ...] = ()


class BatchOptions(NamedTuple):
    """Execution flags forwarded to `source sample` / `source migrate`."""

    dry_run: bool = False
    chapters: int | None = None
    config_path: str | None = None


class BatchResult(NamedTuple):
    """Aggregate result of `run_batch`."""

    outcomes: tuple[EntryOutcome, ...]
    stopped_code: int | None


def _is_dict(v: object) -> TypeIs[dict[object, object]]:
    return isinstance(v, dict)


def _is_list(v: object) -> TypeIs[list[object]]:
    return isinstance(v, list)


def _positive_int(raw: object, label: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        msg = f"{label} must be a positive integer, got {raw!r}"
        raise ValueError(msg)
    return raw


def _parse_int_token(token: str, label: str) -> int:
    clean = token.strip()
    if not (clean.isascii() and clean.isdecimal()) or int(clean) <= 0:
        msg = f"{label} must be a positive integer, got {token!r}"
        raise ValueError(msg)
    return int(clean)


def parse_pair(spec: str) -> Migration:
    """Parse `SERIES:NEW[:OLD[,OLD...]]` into a validated Migration."""
    match spec.split(":"):
        case [series_tok, manga_tok]:
            retire_tok = ""
        case [series_tok, manga_tok, retire_tok]:
            pass
        case _:
            msg = f"invalid --pair {spec!r}: expected SERIES:NEW or SERIES:NEW:OLD[,OLD...]"
            raise ValueError(msg)
    series_id = _parse_int_token(series_tok, "series_id")
    manga_id = _parse_int_token(manga_tok, "manga_id")
    retire = (
        tuple(_parse_int_token(tok, "retire manga_id") for tok in retire_tok.split(",")) if retire_tok.strip() else ()
    )
    return Migration(series_id, manga_id, retire)


def load_plan(path: Path) -> list[Migration]:
    """Load and validate a JSON migration plan of {series_id, manga_id, retire?} objects."""
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"cannot read plan {path}: {exc}"
        raise ValueError(msg) from exc
    if not _is_list(raw) or not raw:
        msg = f"plan {path} must be a non-empty JSON list"
        raise ValueError(msg)

    out: list[Migration] = []
    for idx, item in enumerate(raw):
        if not _is_dict(item):
            msg = f"plan[{idx}] must be a JSON object"
            raise ValueError(msg)
        extra = {str(k) for k in item} - PLAN_KEYS
        if extra:
            msg = f"plan[{idx}] has unknown key(s): {sorted(extra)}"
            raise ValueError(msg)
        if "series_id" not in item or "manga_id" not in item:
            msg = f"plan[{idx}] requires 'series_id' and 'manga_id'"
            raise ValueError(msg)
        series_id = _positive_int(item["series_id"], f"plan[{idx}].series_id")
        manga_id = _positive_int(item["manga_id"], f"plan[{idx}].manga_id")
        retire_raw = item.get("retire", [])
        if not _is_list(retire_raw):
            msg = f"plan[{idx}].retire must be a list of positive integers"
            raise ValueError(msg)
        retire = tuple(_positive_int(r, f"plan[{idx}].retire") for r in retire_raw)
        out.append(Migration(series_id, manga_id, retire))
    return out


def validate_migrations(items: Sequence[Migration]) -> list[Migration]:
    """Validate cross-entry invariants: non-empty, unique series_id/manga_id/retire ids, manga_id not in own retire."""
    if not items:
        msg = "no migrations given"
        raise ValueError(msg)
    seen_series: set[int] = set()
    seen_manga: set[int] = set()
    seen_retire: set[int] = set()
    for m in items:
        if m.series_id in seen_series:
            msg = f"duplicate series_id {m.series_id} in batch"
            raise ValueError(msg)
        seen_series.add(m.series_id)
        if m.manga_id in seen_manga:
            msg = f"duplicate target manga_id {m.manga_id} in batch"
            raise ValueError(msg)
        seen_manga.add(m.manga_id)
        if len(set(m.retire)) != len(m.retire):
            msg = f"series {m.series_id} lists duplicate retire manga_id(s): {list(m.retire)}"
            raise ValueError(msg)
        if m.manga_id in m.retire:
            msg = f"series {m.series_id} cannot retire target manga {m.manga_id}"
            raise ValueError(msg)
        for old_id in m.retire:
            if old_id in seen_retire:
                msg = f"duplicate retire manga_id {old_id} across batch entries"
                raise ValueError(msg)
            seen_retire.add(old_id)
    return list(items)


def _is_good_file_line(line: str) -> bool:
    """Return whether 1 unindented `file ...` line from `source sample` is a passing match (`better` or `duplicate`)."""
    if line.endswith(GOOD_BETTER_SUFFIX):
        return True
    idx = line.rfind(GOOD_DUP_MARKER)
    if idx == -1 or not line.endswith(")"):
        return False
    inner = line[idx + len(GOOD_DUP_MARKER) : -1]
    return bool(inner) and "(" not in inner and ")" not in inner


def evaluate_sample(stdout: str) -> SampleVerdict:
    """Require >= 1 unindented `file ` line and 100% of them to be `better` or `duplicate`."""
    file_lines = [ln for ln in stdout.splitlines() if ln.startswith("file ")]
    if not file_lines:
        return SampleVerdict(passed=False, matched=0, total=0, reason="no sampled file lines in output", bad_lines=())
    bad = tuple(ln for ln in file_lines if not _is_good_file_line(ln))
    matched = len(file_lines) - len(bad)
    if bad:
        return SampleVerdict(
            passed=False,
            matched=matched,
            total=len(file_lines),
            reason=f"{len(bad)}/{len(file_lines)} sampled file(s) failed",
            bad_lines=bad,
        )
    return SampleVerdict(
        passed=True,
        matched=matched,
        total=len(file_lines),
        reason=f"{matched}/{len(file_lines)} matched",
        bad_lines=(),
    )


def _run_cli(args: Sequence[str]) -> RunResult:
    proc = subprocess.run(
        [sys.executable, "-m", "manga_pipeline.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return RunResult(proc.returncode, proc.stdout, proc.stderr)


def _cli_prefix(config_path: str | None) -> list[str]:
    return ["--config", config_path] if config_path else []


def _nonempty_lines(text: str) -> list[str]:
    return [stripped for line in text.splitlines() if (stripped := line.strip())]


def _is_cli_config_error(res: RunResult) -> bool:
    """Return whether a child exit-2 came from `manga_pipeline.cli`'s argparse/config parser (`p.error`)."""
    return any(ln.startswith("manga_pipeline") and ": error:" in ln for ln in _nonempty_lines(res.stderr))


def _is_per_series_refusal(res: RunResult) -> bool:
    return res.returncode == REFUSED_EXIT and not _is_cli_config_error(res)


def _error_line(res: RunResult) -> str:
    """Pick the most informative error line from a failing child result (ignoring leading INFO/WARNING/usage lines)."""
    err_lines = _nonempty_lines(res.stderr)
    for line in reversed(err_lines):
        if line.startswith("error: ") or (line.startswith("manga_pipeline") and ": error:" in line):
            return line
    if err_lines:
        return err_lines[-1]
    out_lines = _nonempty_lines(res.stdout)
    return out_lines[-1] if out_lines else f"exit {res.returncode}"


def _migrate_summary(stdout: str) -> tuple[str, tuple[str, ...]]:
    """Extract the `passed ...` headline and any noteworthy `not queued:` / uncovered-keys lines from migrate stdout."""
    lines = _nonempty_lines(stdout)
    headline = next((ln for ln in reversed(lines) if ln.startswith(PASSED_PREFIX)), lines[-1] if lines else "ok")
    notes = tuple(
        ln
        for ln in lines
        if ln.startswith(NOT_QUEUED_PREFIX) or (ln.startswith(UNCOVERED_PREFIX) and not ln.endswith(": none"))
    )
    return headline, notes


def _sample_args(m: Migration, *, config_path: str | None, chapters: int | None) -> list[str]:
    args = [*_cli_prefix(config_path), "source", "sample", str(m.series_id), str(m.manga_id)]
    if chapters is not None:
        args += ["--chapters", str(chapters)]
    return args


def _migrate_args(m: Migration, *, config_path: str | None) -> list[str]:
    args = [*_cli_prefix(config_path), "source", "migrate", str(m.series_id), str(m.manga_id)]
    for old_id in m.retire:
        args += ["--retire", str(old_id)]
    args.append("--yes")
    return args


def _stop_outcome(m: Migration, step: str, res: RunResult) -> EntryOutcome:
    msg = _error_line(res)
    hint = " (run `state pause` before batching to avoid lock contention)" if res.returncode == LOCK_EXIT else ""
    notes = tuple(ln for ln in res.stderr.splitlines() if ln.strip())
    return EntryOutcome(m, "STOPPED", f"{step} exited {res.returncode}: {msg}{hint}", notes)


def _normalize_exit(code: int) -> int:
    return SIGNAL_EXIT_BASE + abs(code) if code < 0 else code


def run_batch(
    migrations: Sequence[Migration],
    options: BatchOptions | None = None,
    *,
    runner: Runner = _run_cli,
    on_outcome: Callable[[EntryOutcome], None] | None = None,
) -> BatchResult:
    """Sample and migrate each entry serially; stop immediately on any non-zero exit other than per-series refusal."""
    opts = options or BatchOptions()
    outcomes: list[EntryOutcome] = []

    def emit(outcome: EntryOutcome) -> None:
        outcomes.append(outcome)
        if on_outcome is not None:
            on_outcome(outcome)

    for m in migrations:
        sres = runner(_sample_args(m, config_path=opts.config_path, chapters=opts.chapters))
        if sres.returncode != 0:
            if _is_per_series_refusal(sres):
                emit(EntryOutcome(m, "HELD", f"source sample refused ({_error_line(sres)})"))
                continue
            emit(_stop_outcome(m, "source sample", sres))
            return BatchResult(tuple(outcomes), sres.returncode)

        verdict = evaluate_sample(sres.stdout)
        if not verdict.passed:
            emit(EntryOutcome(m, "HELD", verdict.reason, verdict.bad_lines))
            continue
        if opts.dry_run:
            emit(EntryOutcome(m, "WOULD_MIGRATE", verdict.reason))
            continue

        mres = runner(_migrate_args(m, config_path=opts.config_path))
        if mres.returncode != 0:
            if _is_per_series_refusal(mres):
                emit(EntryOutcome(m, "REFUSED", f"source migrate refused ({_error_line(mres)})"))
                continue
            emit(_stop_outcome(m, "source migrate", mres))
            return BatchResult(tuple(outcomes), mres.returncode)

        summary, notes = _migrate_summary(mres.stdout)
        emit(EntryOutcome(m, "MIGRATED", f"{verdict.reason}; {summary}", notes))

    return BatchResult(tuple(outcomes), None)


def _format_outcome(outcome: EntryOutcome) -> str:
    m = outcome.migration
    retire = f" retire={','.join(map(str, m.retire))}" if m.retire else ""
    lines = [f"[{outcome.status}] s{m.series_id} -> manga {m.manga_id}{retire}: {outcome.detail}"]
    lines.extend(f"  {note}" for note in outcome.notes)
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample and migrate multiple series serially via `source sample` -> `source migrate`."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--pair",
        action="append",
        default=[],
        metavar="SERIES:NEW[:OLD[,OLD...]]",
        help="series migration target (repeatable)",
    )
    src.add_argument("--plan", type=Path, help="JSON list of {series_id, manga_id, retire?}")
    parser.add_argument("--dry-run", action="store_true", help="run `source sample` only; migrate nothing")
    parser.add_argument("--chapters", type=int, default=None, help="forwarded to `source sample --chapters N`")
    parser.add_argument("--config", default=None, help="machine config file forwarded to manga_pipeline.cli")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, runner: Runner = _run_cli) -> int:
    """CLI entry point for `python -m scripts.batch_migrate`."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")

    args = _parse_args(argv)
    if args.chapters is not None and args.chapters < 1:
        sys.stderr.write("error: --chapters must be >= 1\n")
        return 2
    try:
        items = load_plan(args.plan) if args.plan is not None else [parse_pair(p) for p in args.pair]
        migrations = validate_migrations(items)
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    def _print(outcome: EntryOutcome) -> None:
        sys.stdout.write(_format_outcome(outcome) + "\n")
        sys.stdout.flush()

    result = run_batch(
        migrations,
        BatchOptions(dry_run=args.dry_run, chapters=args.chapters, config_path=args.config),
        runner=runner,
        on_outcome=_print,
    )
    counts = {
        st: sum(1 for o in result.outcomes if o.status == st)
        for st in ("MIGRATED", "WOULD_MIGRATE", "HELD", "REFUSED", "STOPPED")
    }
    sys.stdout.write(
        f"Summary ({len(result.outcomes)}/{len(migrations)} processed): "
        f"migrated={counts['MIGRATED']}, would_migrate={counts['WOULD_MIGRATE']}, "
        f"held={counts['HELD']}, refused={counts['REFUSED']}, stopped={counts['STOPPED']}\n"
    )
    if result.stopped_code is not None:
        return _normalize_exit(result.stopped_code)
    return 1 if (counts["HELD"] or counts["REFUSED"]) else 0


if __name__ == "__main__":
    sys.exit(main())
