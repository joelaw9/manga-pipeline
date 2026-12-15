"""Pure unit tests for scripts/batch_migrate.py."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from scripts import batch_migrate

from tests.timing import budget

GOOD_SAMPLE_OUT = (
    "series 632 Test (pages) against manga 131126 Test\n"
    "file 1 #1 / chapter 10 Ch.1: better: would replace\n"
    "  candidate: pages 20, width 1200\n"
)

REALISTIC_MIGRATE_OUT = (
    "published keys no other linked manga lists: none\n"
    "manga 101 Old Title out of Suwayomi's library and unlinked from series 1\n"
    "manga 11 New Title linked to series 1\n"
    "passed 2 chapters to Suwayomi's queue (#10 - #11)\n"
)


@budget(load="pure")
@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("632:131126:131128", batch_migrate.Migration(632, 131126, (131128,))),
        ("10:20:30,40", batch_migrate.Migration(10, 20, (30, 40))),
        ("10:20", batch_migrate.Migration(10, 20, ())),
        ("10:20:", batch_migrate.Migration(10, 20, ())),
    ],
    ids=["single-retire", "multi-retire", "no-retire", "trailing-colon"],
)
def test_parse_pair_accepts_valid_specs(spec, expected):
    """Checks --pair parsing with 0, 1, and multiple retire ids."""
    assert batch_migrate.parse_pair(spec) == expected, "valid --pair spec must parse into Migration"


@budget(load="pure")
@pytest.mark.parametrize(
    "spec",
    ["632", "632:1:2:3", "0:1:2", "632:abc", "632:1:2,-3", "²:1:2"],
    ids=["too-few", "too-many", "zero-id", "non-numeric", "negative-retire", "unicode-superscript"],
)
def test_parse_pair_rejects_malformed_specs(spec):
    """Malformed --pair tokens fail fast with ValueError."""
    with pytest.raises(ValueError, match=r"invalid --pair|positive integer"):
        batch_migrate.parse_pair(spec)


@budget(load="pure")
def test_load_plan_and_validate_migrations(tmp_path):
    """Checks JSON plan loading, strict field validation, and cross-entry uniqueness."""
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(
            [{"series_id": 632, "manga_id": 131126, "retire": [131128]}, {"series_id": 670, "manga_id": 121856}]
        ),
        encoding="utf-8",
    )
    items = batch_migrate.validate_migrations(batch_migrate.load_plan(plan_file))
    assert items == [
        batch_migrate.Migration(632, 131126, (131128,)),
        batch_migrate.Migration(670, 121856, ()),
    ], "plan loader must return validated Migrations"

    # Retiring X in entry 1 and targeting X in entry 2 is valid
    handoff = batch_migrate.validate_migrations(
        [batch_migrate.Migration(1, 10, (99,)), batch_migrate.Migration(2, 99, ())]
    )
    assert len(handoff) == 2, "retiring X in 1 entry and targeting X in another must be allowed"

    bad_extra = tmp_path / "extra.json"
    bad_extra.write_text(json.dumps([{"series_id": 1, "manga_id": 2, "skip_sample": True}]), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown key"):
        batch_migrate.load_plan(bad_extra)

    bad_bool = tmp_path / "bool.json"
    bad_bool.write_text(json.dumps([{"series_id": True, "manga_id": 2}]), encoding="utf-8")
    with pytest.raises(ValueError, match="positive integer"):
        batch_migrate.load_plan(bad_bool)

    with pytest.raises(ValueError, match="duplicate series_id"):
        batch_migrate.validate_migrations([batch_migrate.Migration(1, 2, ()), batch_migrate.Migration(1, 3, ())])
    with pytest.raises(ValueError, match="duplicate target manga_id"):
        batch_migrate.validate_migrations([batch_migrate.Migration(1, 2, ()), batch_migrate.Migration(2, 2, ())])
    with pytest.raises(ValueError, match="duplicate retire"):
        batch_migrate.validate_migrations([batch_migrate.Migration(1, 2, (9, 9))])
    with pytest.raises(ValueError, match="duplicate retire manga_id"):
        batch_migrate.validate_migrations([batch_migrate.Migration(1, 2, (9,)), batch_migrate.Migration(2, 3, (9,))])
    with pytest.raises(ValueError, match="cannot retire target"):
        batch_migrate.validate_migrations([batch_migrate.Migration(1, 2, (2,))])


@budget(load="pure")
def test_evaluate_sample_matches_source_sample_outcomes():
    """Checks evaluate_sample on real source_sample wording and rejects partial/left-out/adversarial lines."""
    better = "better: would replace"
    dup = "duplicate: would be dropped (more junk removed: 1 against 0)"
    wrong = "not the same chapter: a person decides (pages 20 against 45)"

    good_stdout = "\n".join(
        [
            "series 632 Test (pages) against manga 131126 Test",
            f"file 1 #1 / chapter 10 Chapter 1 Refused by Hero: {better}",
            "  candidate: pages 20, width 1200",
            '  for review: block (text: "refused not the same chapter")',
            f"file 2 #2 / chapter 11 Chapter 2: {dup}",
            "junk counts only what the series' stored decisions remove",
        ]
    )
    ok = batch_migrate.evaluate_sample(good_stdout)
    assert ok.passed is True, "all better/duplicate file lines must pass"
    assert (ok.matched, ok.total) == (2, 2), "matched and total counts must agree"

    # Partial sample with 1 left-out (missing or mislabelled) MUST fail
    partial_stdout = "\n".join(
        [
            f"file 1 #1 / chapter 10 Ch.1: {dup}",
            "file 2 #2: no match on the manga: left out",
            "file 3 #3 / chapter 12 Ch.3: mislabelled: repeat pages of other published chapters: left out",
        ]
    )
    partial = batch_migrate.evaluate_sample(partial_stdout)
    assert partial.passed is False, "any left-out file line must fail the gate"
    assert (partial.matched, partial.total) == (1, 3), "partial counts must distinguish matched from total"
    assert len(partial.bad_lines) == 2, "all failing file lines must be recorded"

    # Adversarial chapter title containing duplicate wording MUST still fail on any real failure outcome
    tricky_stdout = "\n".join(
        [
            f"file 1 #1 / chapter 10 : duplicate: would be dropped (fake): {wrong}",
            "file 2 #2 / chapter 11 : duplicate: would be dropped (fake): future failure (reason)",
            "file 3 #3 / chapter 12 Ch.3: its junk edit is refused (too much removed): a person decides",
            "file 4 #4 / chapter 13 Ch.4: duplicate: would be dropped ()",
        ]
    )
    tricky = batch_migrate.evaluate_sample(tricky_stdout)
    assert tricky.passed is False, "adversarial titles and empty duplicate reasons must fail"
    assert (tricky.matched, tricky.total) == (0, 4), "none of the 4 adversarial/refused lines may match"

    empty = batch_migrate.evaluate_sample("series 632 Test\n")
    assert empty.passed is False, "zero sampled file lines must fail"
    assert empty.total == 0, "empty output must report total=0"


@budget(load="pure")
def test_run_batch_dry_run_migrates_nothing_and_forwards_optional_flags():
    """Dry-run samples every entry, forwards --chapters/--config only when set, and never invokes migrate."""
    calls: list[list[str]] = []

    def runner(args):
        calls.append(list(args))
        return batch_migrate.RunResult(0, GOOD_SAMPLE_OUT, "")

    res = batch_migrate.run_batch(
        [batch_migrate.Migration(632, 131126, (131128,))],
        batch_migrate.BatchOptions(dry_run=True, chapters=5, config_path="alt.yaml"),
        runner=runner,
    )
    assert res.stopped_code is None, "dry-run pass must not stop"
    assert [o.status for o in res.outcomes] == ["WOULD_MIGRATE"], "dry-run must report WOULD_MIGRATE"
    assert calls == [["--config", "alt.yaml", "source", "sample", "632", "131126", "--chapters", "5"]], (
        "dry-run must forward --config and --chapters and skip source migrate"
    )


@budget(load="pure")
def test_run_batch_migrates_passing_holds_bad_and_parses_multiline_output():
    """Passing samples run migrate (with multi-retire), extract queue/note lines, and continue past rc=2 refusals."""
    calls: list[list[str]] = []
    migrate_with_notes = (
        "published keys no other linked manga lists: #4, #5\n"
        "manga 101 Old A out of Suwayomi's library and unlinked from series 1\n"
        "manga 102 Old B out of Suwayomi's library and unlinked from series 1\n"
        "manga 11 New Title linked to series 1\n"
        "passed 2 chapters to Suwayomi's queue (#10 - #11)\n"
        "not queued: Ch.12: split part of #12\n"
    )

    def runner(args):
        calls.append(list(args))
        if args[:2] == ["source", "sample"]:
            sid = args[2]
            if sid == "1":
                return batch_migrate.RunResult(0, GOOD_SAMPLE_OUT, "2026-01-01 INFO sampled chapter 10: 20 pages\n")
            if sid == "2":
                return batch_migrate.RunResult(0, "file 9 #1: no match on the manga: left out\n", "")
            if sid == "3":
                return batch_migrate.RunResult(
                    2, "", "2026-01-01 WARNING soft preflight\nerror: no run of at least 4 published files\n"
                )
            return batch_migrate.RunResult(0, GOOD_SAMPLE_OUT, "")
        if args[2] == "4":
            return batch_migrate.RunResult(
                2, "", "2026-01-01 INFO checking manga 44\nerror: manga 44 linked to another series\n"
            )
        return batch_migrate.RunResult(0, migrate_with_notes, "")

    items = [
        batch_migrate.Migration(1, 11, (101, 102)),
        batch_migrate.Migration(2, 22, (103,)),
        batch_migrate.Migration(3, 33, (104,)),
        batch_migrate.Migration(4, 44, (105,)),
    ]
    res = batch_migrate.run_batch(items, runner=runner)
    assert res.stopped_code is None, "per-series holds and rc=2 refusals must not stop the batch"
    assert [o.status for o in res.outcomes] == ["MIGRATED", "HELD", "HELD", "REFUSED"], "statuses must match outcomes"
    assert calls[0] == ["source", "sample", "1", "11"], "--chapters must be omitted when None"
    assert calls[1] == ["source", "migrate", "1", "11", "--retire", "101", "--retire", "102", "--yes"], (
        "every retire id must be forwarded as a separate --retire flag"
    )
    assert not any(c[:2] == ["source", "migrate"] and c[2] in ("2", "3") for c in calls), (
        "held entries must never invoke source migrate"
    )
    assert "passed 2 chapters to Suwayomi's queue (#10 - #11)" in res.outcomes[0].detail, (
        "MIGRATED headline must extract the passed-chapters line"
    )
    assert res.outcomes[0].notes == (
        "published keys no other linked manga lists: #4, #5",
        "not queued: Ch.12: split part of #12",
    ), "uncovered keys and not-queued lines must be preserved as notes"
    assert "error: no run of at least 4 published files" in res.outcomes[2].detail, (
        "stderr parser must skip leading WARNING lines to find the error line"
    )
    assert "error: manga 44 linked to another series" in res.outcomes[3].detail, (
        "stderr parser must skip leading INFO lines to find the error line"
    )


@budget(load="pure")
@pytest.mark.parametrize(
    ("step", "stop_rc", "stderr"),
    [
        ("sample", 1, "2026-01-01 INFO sampled\nTraceback...\nRuntimeError: boom"),
        ("sample", 3, "error: intake lock held"),
        ("sample", 4, "error: preflight failed"),
        ("sample", 143, ""),
        ("sample", -9, ""),
        ("sample", 2, "usage: manga_pipeline ...\nmanga_pipeline: error: config file missing\n"),
        ("migrate", 1, "error: Suwayomi unreachable"),
        ("migrate", 3, "error: intake lock held"),
        ("migrate", 4, "error: fleet version mismatch"),
        ("migrate", 143, ""),
    ],
    ids=[
        "sample-err-1",
        "sample-lock-3",
        "sample-preflight-4",
        "sample-sigterm-143",
        "sample-sigkill-neg9",
        "sample-config-err-2",
        "migrate-err-1",
        "migrate-lock-3",
        "migrate-preflight-4",
        "migrate-sigterm-143",
    ],
)
def test_run_batch_stops_immediately_on_non_refusal_exits(step, stop_rc, stderr):
    """Any non-zero exit other than per-series refusal halts the batch on sample or migrate."""
    calls: list[list[str]] = []

    def runner(args):
        calls.append(list(args))
        if step == "migrate" and args[:2] == ["source", "sample"]:
            return batch_migrate.RunResult(0, GOOD_SAMPLE_OUT, "")
        return batch_migrate.RunResult(stop_rc, "", stderr)

    items = [batch_migrate.Migration(1, 11, ()), batch_migrate.Migration(2, 22, ())]
    res = batch_migrate.run_batch(items, runner=runner)
    assert res.stopped_code == stop_rc, "stopping child exit code must be preserved"
    assert len(calls) == (1 if step == "sample" else 2), "entry 2 must not run after stop"
    assert res.outcomes[0].status == "STOPPED", "stopping entry must report STOPPED"
    if stop_rc == 3:
        assert "state pause" in res.outcomes[0].detail, "exit 3 must include the state pause hint"
    if "RuntimeError: boom" in stderr:
        assert "RuntimeError: boom" in res.outcomes[0].detail, "last stderr line must surface tracebacks"
        assert "Traceback..." in res.outcomes[0].notes, "stderr lines must be attached as notes on STOPPED"


@budget(load="pure")
def test_main_exit_codes_plan_and_summary(tmp_path, capsys):
    """CLI main() handles --plan, --chapters validation, REFUSED/HELD exit 1, and stopped_code propagation."""
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps([{"series_id": 632, "manga_id": 131126, "retire": [131128]}]), encoding="utf-8")

    rc_ok = batch_migrate.main(
        ["--plan", str(plan_file), "--dry-run"],
        runner=lambda _args: batch_migrate.RunResult(0, GOOD_SAMPLE_OUT, ""),
    )
    assert rc_ok == 0, "clean dry-run via --plan must exit 0"
    assert "would_migrate=1" in capsys.readouterr().out, "summary must report would_migrate=1"

    rc_migrated = batch_migrate.main(
        ["--pair", "632:131126:131128"],
        runner=lambda args: (
            batch_migrate.RunResult(0, GOOD_SAMPLE_OUT, "")
            if args[:2] == ["source", "sample"]
            else batch_migrate.RunResult(0, REALISTIC_MIGRATE_OUT, "")
        ),
    )
    assert rc_migrated == 0, "clean live migration must exit 0"
    assert "migrated=1" in capsys.readouterr().out, "summary must report migrated=1"

    rc_refused = batch_migrate.main(
        ["--pair", "632:131126"],
        runner=lambda args: (
            batch_migrate.RunResult(0, GOOD_SAMPLE_OUT, "")
            if args[:2] == ["source", "sample"]
            else batch_migrate.RunResult(2, "", "error: already linked elsewhere\n")
        ),
    )
    assert rc_refused == 1, "completed batch with REFUSED entry must exit 1"
    assert "refused=1" in capsys.readouterr().out, "summary must report refused=1"

    rc_stopped = batch_migrate.main(
        ["--pair", "632:131126"],
        runner=lambda _args: batch_migrate.RunResult(3, "", "error: lock held\n"),
    )
    assert rc_stopped == 3, "main() must propagate stopping exit code 3"
    capsys.readouterr()

    rc_sig = batch_migrate.main(
        ["--pair", "632:131126"],
        runner=lambda _args: batch_migrate.RunResult(-9, "", ""),
    )
    assert rc_sig == 137, "negative signal returncode -9 must normalize to 137"
    capsys.readouterr()

    assert batch_migrate.main(["--pair", "bad-spec"]) == 2, "bad --pair must exit 2"
    assert batch_migrate.main(["--pair", "1:2", "--chapters", "0"]) == 2, "--chapters 0 must exit 2"


@budget(load="fs", seconds=2)
def test_module_entrypoint_exits_2_on_bad_pair():
    """Real `python -m scripts.batch_migrate` entry point parses args and exits 2 on invalid input."""
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.batch_migrate", "--pair", "bad-spec"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 2, f"expected exit 2, got {proc.returncode}: {proc.stderr}"
    assert "invalid --pair" in proc.stderr, "entry point must report validation error on stderr"
