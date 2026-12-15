"""Tests for scripts/backfill_decided_ocr.py (plan korean-ocr-fallback-and-backfill)."""

import errno
import json
from contextlib import closing

import pytest
from PIL import Image

from manga_pipeline import config, db, preflight
from manga_pipeline.junk import candidates, ocr
from scripts import backfill_decided_ocr as bf

from tests.builders import config_file, site_cfg
from tests.timing import budget


def _make_decided(root, name, info, *, png=True, corrupt_png=False):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    if png:
        if corrupt_png:
            (folder / "unit.png").write_bytes(b"not a valid png")
        else:
            Image.new("RGB", (40, 40), (255, 255, 255)).save(folder / "unit.png")
    if info is not None:
        raw = json.dumps(info, ensure_ascii=False).encode("utf-8") if isinstance(info, (dict, list)) else info
        (folder / "info.json").write_bytes(raw)
    return folder


def _insert_decision(conn, key, images, *, kind="block", decider="claude"):
    conn.execute(
        """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, images)
        VALUES ('s1', %s, %s, 'junk', %s, '2026-01-01T00:00:00Z', %s)""",
        (kind, key, decider, images),
    )


@budget(load="fs")
def test_run_backfill_updates_text_preserves_fields_and_journals_write_ahead(tmp_path, monkeypatch):
    decided = tmp_path / "decided"
    full_info = {
        "series": "s1",
        "kind": "block",
        "reason": "seen in 3 chapters",
        "text": "",
        "chapters": 3,
        "chapter": 42,
        "position": {"where": "tail", "rows": [100, 220], "height": 2000},
        "removed": [],
        "cited": [9],
    }
    _make_decided(decided, "f1", full_info)
    _make_decided(decided, "f2", {**full_info, "text": None})
    _make_decided(decided, "f3", {**full_info, "text": "KEEP ME"})
    journal = tmp_path / "cp.jsonl"

    events = []
    real_write = bf._write_info_atomic  # noqa: SLF001

    def spy_write(img_dir, info):
        events.append(("journal_lines_before_write", len(journal.read_text(encoding="utf-8").splitlines())))
        real_write(img_dir, info)
        events.append(("wrote", img_dir.name))

    monkeypatch.setattr(bf, "_write_info_atomic", spy_write)
    monkeypatch.setattr(ocr, "texts", lambda ims, _dev, _w: ["원작작화", "ENGLISH", "KEEP ME"][: len(ims)])

    stats = bf.run_backfill(
        decided, ["f1", "f2", "f3"], bf.BackfillOptions("cpu", 1, batch_size=64, checkpoint=journal)
    )
    assert stats == bf.BackfillStats(processed=3, changed=2, gained_hangul=1, skipped=0)

    # Write-ahead: done=False entry for f1 was flushed BEFORE f1's info.json was replaced, then done=True after
    assert events[0] == ("journal_lines_before_write", 1)
    assert events[1] == ("wrote", "f1")
    assert events[2] == ("journal_lines_before_write", 3)
    assert events[3] == ("wrote", "f2")

    got1 = candidates.read_info(decided / "f1")
    assert got1 == {**full_info, "text": "원작작화"}, "all non-text CandidateInfo fields preserved"
    assert not (decided / "f1" / "info.json.part").exists(), "no .part file left behind"
    assert candidates.read_info(decided / "f2")["text"] == "ENGLISH", "null text normalized to '' and updated"
    assert candidates.read_info(decided / "f3")["text"] == "KEEP ME"

    entries = bf.read_journal(journal)
    assert entries == [
        bf.JournalEntry("f1", "", "원작작화", done=False),
        bf.JournalEntry("f1", "", "원작작화", done=True),
        bf.JournalEntry("f2", "", "ENGLISH", done=False),
        bf.JournalEntry("f2", "", "ENGLISH", done=True),
        bf.JournalEntry("f3", "KEEP ME", "KEEP ME", done=True),
    ]


@budget(load="db")
def test_failed_write_is_retried_on_resume_and_restored_by_rollback(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    decided = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED
    with closing(db.connect(cfg)) as conn:
        for i, name in enumerate(("f1", "f2"), 1):
            _make_decided(decided, name, {"series": "s1", "kind": "block", "reason": "r", "text": "OLD", "chapters": 1})
            _insert_decision(conn, f"k{i}", name)

    cfg_path = config_file(tmp_path, cfg)
    journal = tmp_path / "cp.jsonl"
    monkeypatch.setattr(ocr, "provider_problem", lambda _dev: None)
    monkeypatch.setattr(ocr, "texts", lambda ims, _dev, _w: ["원작작화"] * len(ims))

    real_write = bf._write_info_atomic  # noqa: SLF001
    failed_once = []

    def fail_on_f2(img_dir, info):
        if img_dir.name == "f2" and not failed_once:
            failed_once.append(1)
            raise OSError(errno.EIO, "share dropped mid-write")
        real_write(img_dir, info)

    monkeypatch.setattr(bf, "_write_info_atomic", fail_on_f2)

    # First run writes f1, flushes done=False for f2, then fails on f2's SMB write -> exit 1.
    assert bf.main(["--config", str(cfg_path), "--checkpoint", str(journal)]) == 1
    assert candidates.read_info(decided / "f1")["text"] == "원작작화"
    assert candidates.read_info(decided / "f2")["text"] == "OLD", "f2 was not replaced on failed write"

    # Resume skips committed f1 and retries uncommitted f2.
    assert bf.main(["--config", str(cfg_path), "--checkpoint", str(journal)]) == 0
    assert candidates.read_info(decided / "f2")["text"] == "원작작화", "uncommitted folder is retried on resume"

    # Rollback still restores both f1 and f2 to their first recorded old text.
    assert bf.main(["--config", str(cfg_path), "--rollback", str(journal)]) == 0
    assert candidates.read_info(decided / "f1")["text"] == "OLD"
    assert candidates.read_info(decided / "f2")["text"] == "OLD"


@budget(load="db")
def test_ocr_error_names_the_failing_folder(tmp_path, monkeypatch, capsys):
    cfg = site_cfg(tmp_path)
    decided = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED
    with closing(db.connect(cfg)) as conn:
        for i, name in enumerate(("a_good", "b_bad"), 1):
            _make_decided(decided, name, {"series": "s1", "kind": "block", "reason": "r", "text": "", "chapters": 1})
            _insert_decision(conn, f"k{i}", name)

    cfg_path = config_file(tmp_path, cfg)
    monkeypatch.setattr(ocr, "provider_problem", lambda _dev: None)

    def fail_second(_ims, _dev, _w):
        raise ocr.OcrError(1, RuntimeError("bad tile"))

    monkeypatch.setattr(ocr, "texts", fail_second)
    assert bf.main(["--config", str(cfg_path)]) == 1
    assert "OCR of b_bad failed: RuntimeError: bad tile" in capsys.readouterr().err


@budget(load="fs")
def test_run_backfill_skips_corrupt_or_missing_files_without_aborting_batch(tmp_path, monkeypatch):
    decided = tmp_path / "decided"
    _make_decided(decided, "good", {"series": "s1", "kind": "block", "reason": "r", "text": "", "chapters": 1})
    _make_decided(
        decided,
        "corrupt_png",
        {"series": "s1", "kind": "block", "reason": "r", "text": "", "chapters": 1},
        corrupt_png=True,
    )
    _make_decided(
        decided, "missing_png", {"series": "s1", "kind": "block", "reason": "r", "text": "", "chapters": 1}, png=False
    )
    _make_decided(decided, "missing_info", None)
    _make_decided(decided, "bad_json", b"{not json")
    _make_decided(decided, "non_dict", ["list", "not", "dict"])

    called_sizes = []
    monkeypatch.setattr(ocr, "texts", lambda ims, _dev, _w: called_sizes.append(len(ims)) or ["원작작화"] * len(ims))

    stats = bf.run_backfill(
        decided,
        ["good", "corrupt_png", "missing_png", "missing_info", "bad_json", "non_dict"],
        bf.BackfillOptions("cpu", 1, batch_size=64),
    )
    assert stats == bf.BackfillStats(processed=1, changed=1, gained_hangul=1, skipped=5)
    assert called_sizes == [1], "bad PNGs and info.json skipped eagerly before ocr.texts"
    assert candidates.read_info(decided / "good")["text"] == "원작작화"


@budget(load="fs")
def test_load_one_reraises_share_error(tmp_path, monkeypatch):
    decided = tmp_path / "decided"
    _make_decided(decided, "f1", {"series": "s1", "kind": "block", "reason": "r", "text": "", "chapters": 1})

    def broken(_dest):
        raise OSError(errno.EIO, "share dropped")

    monkeypatch.setattr(candidates, "read_info", broken)
    with pytest.raises(OSError, match="share dropped"):
        bf._load_one(decided, "f1")  # noqa: SLF001


@budget(load="fs", seconds=2.0)
def test_rollback_restores_first_recorded_old_value_and_skips_ocr_and_db(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path, built=False)
    decided = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED
    _make_decided(decided, "f1", {"series": "s1", "kind": "block", "reason": "r", "text": "NEW2", "chapters": 1})
    _make_decided(decided, "f2", {"series": "s1", "kind": "block", "reason": "r", "text": "SAME", "chapters": 1})
    journal = tmp_path / "cp.jsonl"
    # Duplicate entries for f1 simulate crash + resume: rollback must take the FIRST entry ("ORIG1").
    journal.write_text(
        "\n".join(
            [
                json.dumps({"folder": "f1", "old": "ORIG1", "new": "NEW1", "done": False}),
                json.dumps({"folder": "f1", "old": "NEW1", "new": "NEW2", "done": True}),
                json.dumps({"folder": "f2", "old": "SAME", "new": "SAME", "done": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg_path = config_file(tmp_path, cfg)

    # Prove --rollback runs neither OCR_DEVICE preflight nor DB connection.
    def forbid(*_a, **_kw):
        msg = "must not run during rollback"
        raise AssertionError(msg)

    monkeypatch.setattr(ocr, "provider_problem", forbid)
    monkeypatch.setattr(db, "read_only_snapshot", forbid)
    seen_checks = []
    real_preflight = preflight.run

    def spy_preflight(c, checks):
        seen_checks.extend(checks)
        return real_preflight(c, checks)

    monkeypatch.setattr(preflight, "run", spy_preflight)

    rc = bf.main(["--config", str(cfg_path), "--rollback", str(journal)])
    assert rc == 0
    assert seen_checks == [preflight.SHARE_FOLDERS_PRESENT], "rollback checks share folders only"
    assert candidates.read_info(decided / "f1")["text"] == "ORIG1"
    assert candidates.read_info(decided / "f2")["text"] == "SAME"


@budget(load="db")
def test_cli_dry_run_limit_and_checkpoint_resume(tmp_path, monkeypatch, capsys):
    cfg = site_cfg(tmp_path)
    decided = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED
    with closing(db.connect(cfg)) as conn:
        for i, name in enumerate(("a1", "a2", "a3"), 1):
            _make_decided(decided, name, {"series": "s1", "kind": "block", "reason": "r", "text": "", "chapters": 1})
            _insert_decision(conn, f"k{i}", name)
        # Superseded, retired, ML, and non-scored rows must not be selected.
        active_id = db.one_row(conn, "SELECT id FROM junk_decision WHERE key = 'k1'")[0]
        act_id = db.one_row(
            conn, "INSERT INTO junk_act (command, at) VALUES ('redecide', '2026-01-01T00:00:00Z') RETURNING id"
        )[0]
        conn.execute(
            """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, images, superseded_by)
            VALUES ('s1', 'block', 'ksup', 'junk', 'claude', '2026-01-01T00:00:00Z', 'skip_sup', %s)""",
            (active_id,),
        )
        conn.execute(
            """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, images, retired_by)
            VALUES ('s1', 'block', 'kret', 'junk', 'claude', '2026-01-01T00:00:00Z', 'skip_ret', %s)""",
            (act_id,),
        )
        _insert_decision(conn, "kml", "skip_ml", decider="ml")
        _insert_decision(conn, "kfr", "skip_frame", kind="frame")

    cfg_path = config_file(tmp_path, cfg)
    journal = tmp_path / "cp.jsonl"
    monkeypatch.setattr(ocr, "provider_problem", lambda _dev: None)

    # 1. --dry-run runs 0 OCR and prints counts
    ocr_calls = []

    def fake_texts(ims, _dev, _w):
        ocr_calls.append(len(ims))
        return ["원작작화"] * len(ims)

    monkeypatch.setattr(ocr, "texts", fake_texts)
    assert bf.main(["--config", str(cfg_path), "--checkpoint", str(journal), "--dry-run"]) == 0
    assert ocr_calls == [], "--dry-run must not invoke OCR"
    assert "total_db=3, already_checkpointed=0, remaining=3, run=3" in capsys.readouterr().out

    # 2. --limit 1 processes a1 only
    assert bf.main(["--config", str(cfg_path), "--checkpoint", str(journal), "--limit", "1"]) == 0
    assert ocr_calls == [1]
    assert candidates.read_info(decided / "a1")["text"] == "원작작화"
    assert candidates.read_info(decided / "a2")["text"] == ""

    # 3. --limit 1 again caps REMAINING un-checkpointed folders (processes a2, skips a1)
    assert bf.main(["--config", str(cfg_path), "--checkpoint", str(journal), "--limit", "1"]) == 0
    assert ocr_calls == [1, 1]
    assert candidates.read_info(decided / "a2")["text"] == "원작작화"
    assert candidates.read_info(decided / "a3")["text"] == ""

    # 4. Full resume processes only a3, and a repeat run does 0 OCR
    assert bf.main(["--config", str(cfg_path), "--checkpoint", str(journal)]) == 0
    assert ocr_calls == [1, 1, 1]
    assert candidates.read_info(decided / "a3")["text"] == "원작작화"
    assert bf.main(["--config", str(cfg_path), "--checkpoint", str(journal)]) == 0
    assert ocr_calls == [1, 1, 1], "repeat run with same checkpoint invokes 0 OCR"


@budget(load="pure")
@pytest.mark.parametrize(
    "argv",
    [
        ["--batch-size", "0"],
        ["--limit", "-1"],
        ["--rollback", "x.jsonl", "--dry-run"],
        ["--rollback", "x.jsonl", "--checkpoint", "y.jsonl"],
        ["--rollback", "x.jsonl", "--limit", "5"],
    ],
)
def test_bad_cli_args_exit_2(argv):
    assert bf.main(argv) == 2
