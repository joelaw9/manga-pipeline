"""`junk check` (SPEC "Junk decisions", decision commands): each verdict against what the stage then does."""

import json
import os
import zipfile
from contextlib import closing

import numpy as np
import pytest

from manga_pipeline import config, db, edit, errors, process, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import check, decision_store, ml_scorer, ocr, review, runner, scan_store
from manga_pipeline.stages import junk as junk_stage

from tests.builders import run_part
from tests.test_junk_ml import _FakeClipSession, _FakeHeadSession, _make_bundle
from tests.test_junk_stage import (
    KEYWORD_TEXT,
    LEFT_MARK,
    Site,
    open_questions,
    scan_pass,
    store_paint,
    strip_cbz,
    two_mark_chapter,
    two_mark_page,
)
from tests.timing import budget
from tests.world import cbz, decide_junk

# The tables a decide writes: junk check must leave every row of them as it found it
WRITTEN = ("chapter", "question", "scan", "dossier", "judged_unit", "series_conversion")


@pytest.fixture
def site(tmp_path, monkeypatch):
    return Site(tmp_path, monkeypatch)


def lines(site, *chapter_ids):
    """Return junk check's lines for these chapters, as the command prints them."""
    with closing(db.read_only(site.cfg)) as conn:
        return check.run(site.cfg, conn, list(chapter_ids))


def only_chapter(site):
    ((chapter_id,),) = site.rows("SELECT id FROM chapter")
    return chapter_id


def tables(site):
    """Return every row of the tables a decide writes, as text, by table."""
    return {t: sorted(map(str, site.rows(sql.SQL("SELECT * FROM {}").format(sql.Identifier(t))))) for t in WRITTEN}


def strip_waiting(site, monkeypatch):
    """Return the id of 1 strip chapter waiting on its keyword edge blocks."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: KEYWORD_TEXT)
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, strip_cbz("k2"))
    site.parts()
    assert site.chapters() == [("junk", "waiting", "junk_decision")], site.chapters()
    return only_chapter(site)


def as_needs_human(site, chapter_id):
    """Put a waiting chapter at needs_human, as a held decide leaves it, for retry."""
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE chapter SET status = 'needs_human', waiting_on = NULL, last_error = 'held' WHERE id = %s",
            (chapter_id,),
        )


def retry_and_process(site, chapter_id):
    with closing(db.connect(site.cfg)) as conn:
        workflow.retry_chapter(site.cfg, conn, chapter_id)
    run_part(site.cfg, process)


@budget(load="db", seconds=30)
def test_a_waiting_chapter_stays_waiting_until_its_question_is_decided_then_clears(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    chapter_id = only_chapter(site)
    (line, _) = lines(site, chapter_id)
    assert "stays waiting" in line, line
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the wait pass agrees"
    decide_junk(site.cfg, "junk")
    got = lines(site, chapter_id)
    assert "clears" in got[0], got
    assert any("applies: remove page 3" in ln for ln in got), got
    run_part(site.cfg, process)
    assert site.chapters()[0][0] != "junk", "the stage agrees: the chapter leaves junk"
    (after, _) = lines(site, chapter_id)
    assert "not junk" in after or "nothing to predict" in after, after


@budget(load="db", seconds=10)
def test_an_unsure_question_holds_with_the_stages_own_reason(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    chapter_id = only_chapter(site)
    (q,) = open_questions(site)
    with closing(db.connect(site.cfg)) as conn:
        review.decide(conn, [q.id], "unsure", None, db.now(conn))
    (line, _) = lines(site, chapter_id)
    assert "needs_human" in line, line
    run_part(site.cfg, process)
    ((status, reason),) = site.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human", "the stage agrees"
    assert line.endswith(f"needs_human: {reason}"), (line, reason)


@budget(load="db", seconds=20)
def test_a_retried_strip_chapter_waits_on_the_questions_it_names(site, monkeypatch):
    chapter_id = strip_waiting(site, monkeypatch)
    as_needs_human(site, chapter_id)
    got = lines(site, chapter_id)
    picks = [line for line in got if line.startswith("  holds: ")]
    assert "waits on" in got[0], got
    assert picks, got
    retry_and_process(site, chapter_id)
    ((status, listed),) = site.rows("SELECT c.status, s.questions FROM chapter c JOIN scan s ON s.chapter_id = c.id")
    assert status == "waiting", "the stage agrees"
    assert listed, listed


@budget(load="db", seconds=20)
def test_text_a_new_template_partly_covers_is_read_again(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: KEYWORD_TEXT)
    chapter_id = two_mark_chapter(site)
    scan_pass(site, chapter_id)
    store_paint(site, two_mark_page(), LEFT_MARK)
    got = lines(site, chapter_id)
    assert any("rows 110:170): keyword" in ln for ln in got), got
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the stage agrees"


@budget(load="db", seconds=20)
def test_junk_that_would_leave_too_little_needs_a_human_with_the_stages_reason(site, monkeypatch):
    chapter_id = strip_waiting(site, monkeypatch)
    decide_junk(site.cfg, "junk")
    before = tables(site)
    (line, _) = lines(site, chapter_id)
    assert tables(site) == before, "junk check writes nothing"
    scratch = config.abs_path(site.cfg["paths"]["scratch"]) / check.FOLDER / str(os.getpid())
    assert not any(scratch.glob("*")), "its scratch folder is removed"
    assert "needs_human:" in line, line
    run_part(site.cfg, process)
    ((status, reason),) = site.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human", "the stage agrees"
    assert line.endswith(f"needs_human: {reason}"), (line, reason)


@budget(load="db", seconds=10)
def test_chapters_no_part_would_decide_are_told_apart_and_the_rest_still_run(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    chapter_id = only_chapter(site)
    got = lines(site, 999999, chapter_id)
    assert got[0] == "chapter 999999: no such chapter", got
    assert "stays waiting" in got[1], got
    assert got[-1] == check.NOT_PREDICTED, got
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET status = 'needs_human'")
    assert "not taken" in lines(site, chapter_id)[0]
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET status = 'ok'")
        conn.execute("DELETE FROM scan")
    assert "rescans" in lines(site, chapter_id)[0]


@budget(load="db", seconds=10)
def test_an_override_layout_other_than_the_series_rescans(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    chapter_id = only_chapter(site)
    ((key,),) = site.rows("SELECT rules_key FROM series")
    overrides = config.abs_path(site.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{key}.yaml").write_text("layout: pages\n", encoding="utf-8", newline="\n")
    assert "stays waiting" in lines(site, chapter_id)[0]
    (overrides / f"{key}.yaml").write_text("layout: strip\n", encoding="utf-8", newline="\n")
    assert "rescans" in lines(site, chapter_id)[0]


@budget(load="db", seconds=10)
def test_op_line_and_outcome_lines_format_redesigned_edit_ops(site, monkeypatch):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    chapter_id = only_chapter(site)
    as_needs_human(site, chapter_id)
    unit_cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
    e: edit.Edit = {
        "version": 1,
        "ops": [
            {"op": "remove_page", "page": 3, "cause": unit_cause},
            {"op": "remove_rows", "page": 0, "rows": [10, 50], "cause": unit_cause},
            {"op": "blank", "page": 1, "box": [0, 0, 20, 20], "fill": [255, 255, 255], "cause": unit_cause},
            {"op": "infill", "page": 2, "box": [5, 5, 25, 25], "mask": "m", "cause": unit_cause},
            {"op": "merge", "page": 4, "sliver": 5, "cause": {"kind": "cleanup", "reason": "slice"}},
            {"op": "divide", "pages": 8, "cause": {"kind": "cleanup", "reason": "resliced"}},
        ],
    }
    monkeypatch.setattr(
        junk_stage, "predict_scan", lambda *_a, **_kw: runner.RunResult(status="done", rounds=1, edit=e)
    )
    got = lines(site, chapter_id)
    assert "clears: the decide ends Done" in got[0]
    assert got[1:-1] == [
        "  applies: remove page 3",
        "  applies: remove page 0 rows 10:50",
        "  applies: blank page 1 box [0, 0, 20, 20]",
        "  applies: infill page 2 box [5, 5, 25, 25]",
        "  applies: merge page 4 sliver 5",
        "  applies: divide (resliced) pages=8",
    ]


@budget(load="db", seconds=20)
def test_a_share_drop_in_predict_ends_the_run_and_an_unreadable_download_is_reported(site, monkeypatch):
    chapter_id = strip_waiting(site, monkeypatch)
    as_needs_human(site, chapter_id)

    def gone(*_args, **_kwargs):
        svc, why = "share", "the share is gone"
        raise workflow.Unreachable(svc, why)

    monkeypatch.setattr(junk_stage, "predict_scan", gone)
    with pytest.raises(workflow.Unreachable):
        lines(site, chapter_id)

    def broken(*_args, **_kwargs):
        msg = "not a zip file"
        raise zipfile.BadZipFile(msg)

    monkeypatch.setattr(junk_stage, "predict_scan", broken)
    with pytest.raises(errors.CommandError, match=f"chapter {chapter_id}: "):
        lines(site, chapter_id)


@budget(load="db", seconds=20)
def test_a_stored_scan_the_decide_cannot_read_fails_naming_its_chapter(site, monkeypatch):
    chapter_id = strip_waiting(site, monkeypatch)
    as_needs_human(site, chapter_id)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE scan SET questions = '[\"bad\"]'")
    with pytest.raises(errors.CommandError, match=f"chapter {chapter_id}: "):
        lines(site, chapter_id)


@budget(load="db", seconds=20)
def test_junk_check_predicts_semantic_clip_wait_without_loading_onnx(tmp_path, monkeypatch):
    """`junk check` evaluates semantic CLIP triggers via manifest + bank without loading ONNX."""
    site = Site(tmp_path, monkeypatch)
    models_dir = tmp_path / "ml-models"
    _make_bundle(models_dir, model_id="clip_chk")
    manifest_path = models_dir / "clip_chk" / ml_scorer.MANIFEST_NAME
    clip_sha = json.loads(manifest_path.read_text(encoding="utf-8"))["clip_sha256"]
    site.cfg["paths"]["ml_models"] = str(models_dir)
    site.cfg["junk"]["ml_model"] = "clip_chk"
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 1)

    vec = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.5),
    )
    monkeypatch.setattr(ocr, "texts", lambda ims, _device, _workers, _model_dir: ["" for _ in ims])

    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="OtherSeries",
                nature="junk",
                determiner="claude",
                decided_at="2026-01-01T00:00:00+00:00",
                keys=(decision_store.KeySpec("signature", "aaaaaaaaaaaaaaaa|1.0"),),
                command="seed",
                images="seed-chk",
            ),
        )
        conn.execute(
            "INSERT INTO embedding (images, model_sha, embedding) VALUES ('seed-chk', %s, %s)",
            (clip_sha, vec.astype(np.float16).tobytes()),
        )

    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, strip_cbz("k-sem"))
    site.parts()
    chapter_id = only_chapter(site)
    assert site.chapters() == [("junk", "waiting", "junk_decision")]
    ((doc_raw,),) = site.rows("SELECT document::text FROM scan WHERE chapter_id = %s", chapter_id)
    assert "clip_b64" in doc_raw

    # Now forbid ONNX loading completely during `junk check`.
    def boom(*_args, **_kwargs):
        msg = "junk check must not load ONNX sessions"
        raise AssertionError(msg)

    monkeypatch.setattr(ml_scorer, "_cpu_session", boom)
    monkeypatch.setattr(ml_scorer, "_loaded", [])
    (line, *_) = lines(site, chapter_id)
    assert "stays waiting" in line, line


@budget(load="db", seconds=20)
def test_junk_check_and_predict_scan_guard_against_page_aspect_drift(site, tmp_path, monkeypatch):
    """On `pages` aspect drift, `junk check` reports rescans and `predict_scan` raises ValueError."""
    chapter_id = strip_waiting(site, monkeypatch)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE scan SET layout = 'pages' WHERE chapter_id = %s", (chapter_id,))
        conn.execute("UPDATE series_conversion SET layout = 'pages', page_aspect = '[2.0]'")
    (line, *_) = lines(site, chapter_id)
    assert "rescans: series page_aspect changed" in line, line

    with closing(db.connect(site.cfg)) as conn:
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (chapter_id,))
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (ch["series_id"],))
        sr = scan_store.load_scan(conn, chapter_id)
        assert sr is not None
        with pytest.raises(ValueError, match="page_aspect changed"):
            junk_stage.predict_scan(site.cfg, conn, junk_stage.PredictTarget(ch, series, sr, {}, tmp_path / "drift"))
