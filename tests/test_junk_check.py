"""`junk check` (SPEC "Junk decisions", decision commands): each verdict against what the stage then does."""

import errno
import json
import os
import zipfile
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from manga_pipeline import config, db, errors, process, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import chapter_scan, check, ml_scorer, ocr, review
from manga_pipeline.stages import junk as junk_stage

from tests.builders import run_part
from tests.test_junk_cut import Cli, digest_of, oracle, real_head
from tests.test_junk_ml import CLIP_SHA, _make_bundle, _unit_vec
from tests.test_junk_stage import KEYWORD_TEXT, Site, edits, open_candidates, strip_cbz
from tests.timing import budget
from tests.world import cbz, decide_junk

if TYPE_CHECKING:
    from manga_pipeline.junk import candidates, legacy_types, strip_units

# The tables a decide writes: junk check must leave every row of them as it found it
WRITTEN = ("chapter", "junk_candidate", "junk_watermark", "junk_scan", "chapter_edit", "series_conversion")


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
    monkeypatch.setattr(ocr, "text", lambda _im, _device: KEYWORD_TEXT)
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


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=30)
def test_a_waiting_chapter_stays_waiting_until_its_candidate_is_decided_then_clears(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    chapter_id = only_chapter(site)
    (line, _) = lines(site, chapter_id)
    assert "stays waiting" in line, "no decision on its candidate: the wait pass leaves it waiting"
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the wait pass agrees"
    decide_junk(site.cfg, "junk")
    got = lines(site, chapter_id)
    assert "clears" in got[0], got
    assert "  applies: pages dropped 3" in got, "the credit page junk decided is dropped"
    run_part(site.cfg, process)
    assert site.chapters()[0][0] != "junk", "the stage agrees: the chapter leaves junk"
    (after, _) = lines(site, chapter_id)
    assert "not junk" in after or "nothing to predict" in after, "a chapter past junk is refused"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=10)
def test_an_unsure_candidate_holds_with_the_stages_own_reason(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    chapter_id = only_chapter(site)
    (cand,) = open_candidates(site)
    with closing(db.connect(site.cfg)) as conn:
        review.decide(conn, [cand["id"]], "unsure", None, db.now(conn))
    (line, _) = lines(site, chapter_id)
    assert "needs_human" in line, line
    run_part(site.cfg, process)
    ((status, reason),) = site.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human", "the stage agrees"
    assert line.endswith(f"needs_human: {reason}"), (line, reason)


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=20)
def test_a_retried_strip_chapter_waits_on_the_candidates_it_names(site, monkeypatch):
    chapter_id = strip_waiting(site, monkeypatch)
    as_needs_human(site, chapter_id)
    got = lines(site, chapter_id)
    picks = [line for line in got if line.startswith("  holds: candidate ")]
    assert "waits on" in got[0], got
    assert picks, "each open candidate it would wait on is named by its id"
    retry_and_process(site, chapter_id)
    ((status, listed),) = site.rows(
        "SELECT c.status, s.candidates FROM chapter c JOIN junk_scan s ON s.chapter_id = c.id"
    )
    assert status == "waiting", "the stage agrees"
    assert f"waits on {len(json.loads(listed))} candidates" in got[0], (got[0], listed)


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=20)
def test_junk_that_would_leave_too_little_needs_a_human_with_the_stages_reason(site, monkeypatch):
    chapter_id = strip_waiting(site, monkeypatch)
    decide_junk(site.cfg, "junk")
    before = tables(site)
    (line, _) = lines(site, chapter_id)
    assert tables(site) == before, "junk check writes nothing"
    scratch = config.abs_path(site.cfg["paths"]["scratch"]) / check.FOLDER / str(os.getpid())
    assert not any(scratch.glob("*")), "its scratch folder is removed"
    assert "needs_human: junk removal would leave" in line, line
    run_part(site.cfg, process)
    ((status, reason),) = site.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human", "the stage agrees"
    assert line.endswith(f"needs_human: {reason}"), (line, reason)


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=10)
def test_chapters_no_part_would_decide_are_told_apart_and_the_rest_still_run(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    chapter_id = only_chapter(site)
    got = lines(site, 999999, chapter_id)
    assert got[0] == "chapter 999999: no such chapter", got
    assert "stays waiting" in got[1], "the next chapter still runs"
    assert got[-1] == check.NOT_PREDICTED, "the output ends on what is not predicted"
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET status = 'needs_human'")
    assert "not taken" in lines(site, chapter_id)[0], "a needs_human series' chapters are decided by no part"
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET status = 'ok'")
        conn.execute("DELETE FROM junk_scan")
    assert "rescans" in lines(site, chapter_id)[0], "no current scan: the stage scans again"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=10)
def test_an_override_layout_other_than_the_series_rescans(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    chapter_id = only_chapter(site)
    ((key,),) = site.rows("SELECT rules_key FROM series")
    overrides = config.abs_path(site.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{key}.yaml").write_text("layout: pages\n", encoding="utf-8", newline="\n")
    assert "stays waiting" in lines(site, chapter_id)[0], "the override names the series' own layout: no rescan"
    (overrides / f"{key}.yaml").write_text("layout: strip\n", encoding="utf-8", newline="\n")
    assert "rescans" in lines(site, chapter_id)[0], "another layout: the stage's layout change rescans it"


@budget(load="pure")
def test_a_cut_covering_a_tail_piece_in_part_is_named_and_idle_cuts_are_listed():
    edit: legacy_types.ChapterEdit = {
        "drop_pages": [],
        "bands": [],
        "join": [],
        "split": False,
        "split_pages": None,
        "strip_removed": [{"start": 0, "end": 50, "why": "cut", "decision": 7}],
        "blank": [],
    }
    applied = chapter_scan.Applied(edit, [], [], None, [])
    piece: strip_units.PieceUnit = {"kind": "piece", "start": 30, "end": 80, "where": "tail", "sig": "s"}
    pick: candidates.Candidate = {"kind": "piece", "key": "s", "unit": piece, "reason": "tail piece"}
    got = junk_stage.Verdict(applied, [], [pick], [None], [])
    held = check.holds(got)
    assert held[0] == "  holds: new candidate (piece, rows 30:80): tail piece", held
    assert held[1] == "    cut decision 7 covers rows 30:50 of it; the rest needs a decide", held
    cuts = [db.row(id=7, key="a"), db.row(id=8, key="b")]
    assert check.idle_cuts(got, cuts) == ["  cut decision 8 (key span b) removes nothing here"], (
        "only the cut that removed nothing is listed"
    )


def recorded_cut(site, tmp_path, capsys, monkeypatch):
    """Return (chapter, cut decision) of the real head with junk cut's oracle cut recorded, its notice block kept."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device: KEYWORD_TEXT)
    run = Cli(site, tmp_path, capsys)
    chapter = real_head(site)
    _, out, _ = run("junk", "cut", *oracle(chapter))
    assert run("junk", "cut", *oracle(chapter), "--record", digest_of(out))[0] == 0, "the cut is recorded"
    ((cut_id,),) = site.rows("SELECT id FROM junk_decision WHERE kind = 'cut'")
    (line, _) = lines(site, chapter)
    assert "stays waiting" in line, "a cut covers no candidate: it ends no wait"
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the wait pass agrees"
    assert decide_junk(site.cfg, "keep") >= 1, "the notice block is kept"
    return chapter, cut_id


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=90)
def test_a_recorded_cut_is_rendered_from_the_download_as_the_stage_applies_it(site, tmp_path, capsys, monkeypatch):
    chapter, cut_id = recorded_cut(site, tmp_path, capsys, monkeypatch)
    got = lines(site, chapter)
    applied = [line for line in got if line.endswith(f"cut (decision {cut_id})")]
    assert applied, ("the cut is applied from the rendered download", got)
    assert "waits on" in got[0], ("the card's short lines beside the cut are offered", got)
    run_part(site.cfg, process)
    query = "SELECT c.status, s.candidates FROM chapter c JOIN junk_scan s ON s.chapter_id = c.id"
    ((status, listed),) = site.rows(query)
    assert status == "waiting", "the stage agrees"
    assert f"waits on {len(json.loads(listed))} candidates" in got[0], (got[0], listed)
    assert decide_junk(site.cfg, "keep") >= 1
    got = lines(site, chapter)
    assert "clears" in got[0], got
    run_part(site.cfg, process)
    (edit,) = edits(site)
    stage = [
        f"  applies: rows {r['start']}:{r['end']} cut (decision {cut_id})"
        for r in edit["strip_removed"]
        if r["why"] == "cut" and r.get("decision") == cut_id
    ]
    assert stage, "the stage applied the cut"
    assert [line for line in got if line.endswith(f"cut (decision {cut_id})")] == stage, "the same rows"
    scratch = config.abs_path(site.cfg["paths"]["scratch"]) / check.FOLDER / str(os.getpid())
    assert not scratch.exists(), "the run's scratch folder is removed"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=90)
def test_a_share_drop_in_a_render_ends_the_run_and_an_unreadable_download_is_listed(
    site, tmp_path, capsys, monkeypatch
):
    chapter, _ = recorded_cut(site, tmp_path, capsys, monkeypatch)

    def gone(*_args):
        raise OSError(errno.EIO, "the share is gone")

    monkeypatch.setattr(junk_stage, "extract", gone)
    with pytest.raises(workflow.Unreachable):
        lines(site, chapter)

    def broken(*_args):
        msg = "not a zip file"
        raise zipfile.BadZipFile(msg)

    monkeypatch.setattr(junk_stage, "extract", broken)
    got = lines(site, chapter)
    assert got[0].endswith("cannot be read: not a zip file"), got
    assert got[1] == check.NOT_PREDICTED, "the run goes on"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=20)
def test_a_stored_scan_the_decide_cannot_read_fails_naming_its_chapter(site, monkeypatch):
    chapter_id = strip_waiting(site, monkeypatch)
    as_needs_human(site, chapter_id)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        # current (layout, marks, short) but its blocks gone: what the decide reads is missing
        conn.execute("UPDATE junk_scan SET scan = (scan::jsonb - 'blocks')::text")
    with pytest.raises(errors.CommandError, match=f"chapter {chapter_id}: "):
        lines(site, chapter_id)


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="db", seconds=20)
def test_junk_check_predicts_semantic_clip_wait_without_loading_onnx(site, monkeypatch):
    """Junk check checks clip_sha currency and evaluates semantic CLIP triggers via manifest+bank with zero ONNX."""
    chapter_id = strip_waiting(site, monkeypatch)
    # Decide all existing candidates keep so the chapter would otherwise report 'clears'
    assert decide_junk(site.cfg, "keep") >= 1
    _make_bundle(Path(site.cfg["paths"]["ml_models"]), model_id="clip_check")
    site.cfg["junk"]["ml_model"] = "clip_check"
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 1)

    def boom(*_args, **_kwargs):
        msg = "junk check must never load ONNX"
        raise AssertionError(msg)

    monkeypatch.setattr(ml_scorer, "_load", boom)

    # 1. Pre-CLIP scan (no clip_sha) reports rescans when junk.ml_model is set
    stale = lines(site, chapter_id)
    assert "rescans:" in stale[0], stale

    # 2. Stamp clip_sha + clip embedding on an undecided block and add matching bank decision
    vec = _unit_vec(1.0, 0.0)
    clip_b64 = ml_scorer.encode_embedding(vec.astype(np.float16).tobytes())
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        ((raw_scan,),) = conn.execute("SELECT scan FROM junk_scan WHERE chapter_id = %s", (chapter_id,)).fetchall()
        sc = json.loads(raw_scan)
        sc["clip_sha"] = CLIP_SHA
        # Replace first block's signature with a fresh undecided signable signature and attach clip
        sc["blocks"][0]["sig"] = "0f0f0f0f0f0f0f0f|1.0"
        sc["blocks"][0]["joins"] = []
        sc["blocks"][0]["text"] = ""
        sc["blocks"][0]["clip"] = clip_b64
        conn.execute("UPDATE junk_scan SET scan = %s WHERE chapter_id = %s", (json.dumps(sc), chapter_id))
        cur = conn.execute(
            """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, source, images)
            VALUES ('OtherSeries', 'block', 'f0f0f0f0f0f0f0f0|1.0', 'junk', 'claude', '2026-01-01T00:00:00+00:00',
                    'seed', 'check-seed') RETURNING id"""
        )
        row = cur.fetchone()
        assert row is not None
        did = int(row[0])
        conn.execute(
            "INSERT INTO junk_decision_embedding (images, clip_sha256, embedding) VALUES ('check-seed', %s, %s)",
            (CLIP_SHA, vec.astype(np.float16).tobytes()),
        )
        conn.execute("UPDATE chapter SET status = 'ready', waiting_on = NULL WHERE id = %s", (chapter_id,))

    got = lines(site, chapter_id)
    assert "waits on 1 candidates" in got[0], got
    assert any(f"CLIP similarity to decision {did} (OtherSeries)" in line for line in got), got

    # 3. Bank below MIN_BANK reports 'waits:' per chapter without crashing the command
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 1000)
    small = lines(site, chapter_id)
    assert "waits:" in small[0]
    assert "embedding bank" in small[0]

    # 4. Missing/broken manifest raises CommandError cleanly (no raw Unreachable traceback)
    site.cfg["junk"]["ml_model"] = "no_such_model"
    with pytest.raises(errors.CommandError, match="ML model unavailable"):
        lines(site, chapter_id)
