"""`tests/junk_stages.py`: what it reports is what the junk stage does, and it stores nothing."""

import argparse
import dataclasses
from contextlib import closing
from typing import Any

import numpy as np
import pytest

from manga_pipeline import archive, db, intake, process
from manga_pipeline.db import sql
from manga_pipeline.junk import (
    decision_store,
    dossier_store,
    ml_scorer,
    ocr,
    propose,
    question_store,
    runner,
    scan_store,
    segment,
    subsplit,
)
from manga_pipeline.stages import junk as junk_stage

from tests import e2e_regression, junk_stages, link_ocr_models
from tests.builders import config_file, run_part
from tests.test_e2e_regression import _archive_synthetic_credit_pack
from tests.test_junk_ml import _FakeClipSession, _FakeHeadSession, _make_bundle
from tests.test_junk_runner import (
    _dec_row,
    _make_art,
    _opts,
    _pattern_art,
    _save_page,
    _subsplit_strip_seg,
)
from tests.test_junk_stage import KEYWORD_TEXT, Site, banner_cbz, panels_cbz, strip_cbz
from tests.timing import budget
from tests.world import cbz, decide_junk


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    return Site(tmp_path, monkeypatch)


def junk_ids(site):
    """Return the ids of the chapters at junk."""
    return [r[0] for r in site.rows("SELECT id FROM chapter WHERE stage = 'junk' ORDER BY id")]


def decide(site, tmp_path, ids):
    """Return what the script's passes give for these chapters, all scanned first, by chapter id."""
    with closing(db.read_only(site.cfg)) as conn:
        session = junk_stages.Session(site.cfg, conn, tmp_path / "work")
        chapters = [junk_stages.live_chapter(site.cfg, conn, i, is_file=False) for i in ids]
        scanned = [session.scan(ch) for ch in chapters]
        return {i: session.decide(sc) for i, sc in zip(ids, scanned, strict=True)}


def ops_of(got):
    """Return the operations of a finished chapter's edit."""
    assert got.result.edit is not None
    return got.result.edit["ops"]


def run_main(site, tmp_path, *args, out="report"):
    """Run the command on the site; return (exit code, report.txt)."""
    path = config_file(tmp_path, site.cfg)
    code = junk_stages.main([*args, "--config", str(path), "--out", str(tmp_path / out)])
    return code, (tmp_path / out / "report.txt").read_text(encoding="utf-8")


def table_rows(site):
    """Return every table's row count."""
    names = site.rows("SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename")
    return {name: site.rows(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(name)))[0][0] for (name,) in names}


def long_strip(site):
    """Make series `Long`, a strip, known to Kavita and Suwayomi."""
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")


def assert_same_as_the_stage(site, ran):
    """Assert the pipeline's dossiers hold the edits and judged units the script's passes gave."""
    for chapter_id, got in ran.items():
        assert got.result.status == "done", got.result
        draft = got.result.dossier
        with closing(db.connect(site.cfg)) as conn:
            stored = dossier_store.latest_for_chapter(conn, chapter_id)
            assert stored is not None, "the pipeline finished the chapter too"
            columns = dossier_store.JudgedUnitDraft._fields
            judged = [
                tuple(r[c] for c in columns)
                for r in conn.execute("SELECT * FROM judged_unit WHERE dossier_id = %s ORDER BY unit_no", (stored.id,))
            ]
        assert stored.document["edit"] == draft.document["edit"], "the same operations with the same causes"
        assert judged == [tuple(u) for u in draft.judged_units], "the same judged units"


@budget(load="pool", seconds=20)
def test_a_finished_page_chapter_gets_the_edit_the_stage_gives_it(site, tmp_path):
    site.download("Alpha", 2, cbz(seed="a2", credit=True))
    site.parts()
    decide_junk(site.cfg, "junk")
    run_part(site.cfg, process)
    site.download("Alpha", 3, cbz(seed="a3", credit=True))
    run_part(site.cfg, intake)
    ran = decide(site, tmp_path, junk_ids(site))
    assert [op["op"] for got in ran.values() for op in ops_of(got)] == ["remove_page"], "the page decided junk"
    run_part(site.cfg, process)
    assert_same_as_the_stage(site, ran)


@budget(load="pool", seconds=20)
def test_a_finished_strip_chapter_gets_the_edit_the_stage_gives_it(site, tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: KEYWORD_TEXT)
    long_strip(site)
    site.download("Long", 2, strip_cbz("l2"))
    site.parts()
    decide_junk(site.cfg, "junk")
    run_part(site.cfg, process)
    ((held, reason),) = site.rows("SELECT id, last_error FROM chapter WHERE status = 'needs_human'")
    got = decide(site, tmp_path / "held", [held])[held].result
    assert (got.status, got.reason) == ("needs_human", reason), "a chapter with no page left goes to a person"

    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    site.download("Long", 3, panels_cbz(["l2 1 a", "b", "c", "d", "e", "f"]))
    run_part(site.cfg, intake)
    ran = decide(site, tmp_path, [i for i in junk_ids(site) if i != held])
    assert any(op["op"] == "remove_rows" for got in ran.values() for op in ops_of(got)), (
        "the panel decided junk in chapter 2"
    )
    run_part(site.cfg, process)
    assert_same_as_the_stage(site, ran)


@budget(load="pool", seconds=20)
def test_waiting_chapters_ask_what_the_stage_asks(site, tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: KEYWORD_TEXT)
    long_strip(site)
    for n in (2, 3):
        site.download("Long", n, strip_cbz(f"l{n}"))
    run_part(site.cfg, intake)
    ids = junk_ids(site)
    assert len(ids) == 2
    ran = decide(site, tmp_path, ids)
    run_part(site.cfg, process)
    with closing(db.connect(site.cfg)) as conn:
        asked = {(q.key_kind, q.key_value) for q in question_store.open_rows(conn)}
        for chapter_id, got in ran.items():
            stored = scan_store.load_scan(conn, chapter_id)
            assert stored is not None
            assert stored.document["waiting_keys"] == [list(k) for k in got.result.waiting_keys]
            assert len(stored.questions) == len(got.result.questions), "each waits on as many questions"
    ran_asked = {(q.key_kind, q.key_value) for got in ran.values() for q in got.result.questions}
    assert asked <= ran_asked, "every question the pipeline opened"
    assert asked, "the chapters do wait"


@budget(load="pool", seconds=20)
def test_a_report_shows_the_picked_stages_and_stores_nothing(site, tmp_path, monkeypatch):
    site.download("Alpha", 2, cbz(seed="a2", credit=True))
    run_part(site.cfg, intake)
    (chapter_id,) = junk_ids(site)
    before = table_rows(site)
    with monkeypatch.context() as patch:
        patch.setattr(db, "connect", None)  # the only opener of a session that can write
        code, whole = run_main(site, tmp_path, "--chapter", str(chapter_id), out="whole")
    assert code == 0, whole
    for stage in junk_stages.STAGES:
        assert f"  {stage}: " in whole, f"{stage} is shown by default"
    assert "NOT proposed [" in whole, "a unit nobody proposed is listed"
    assert "result: waits on " in whole
    assert "preview: the pipeline cleans up once the questions are answered" in whole
    pictures = sorted(p.name for p in (tmp_path / "whole" / f"chapter-{chapter_id}").iterdir())
    assert pictures == [f"page-{n:04d}.png" for n in range(4)], "a picture per page"

    code, one_stage = run_main(site, tmp_path, "--chapter", str(chapter_id), "--stages", "determine", out="one")
    assert code == 0
    assert "  determine: " in one_stage
    assert not [s for s in junk_stages.STAGES if s != "determine" and f"  {s}: " in one_stage], "no other stage"

    code, page = run_main(site, tmp_path, "--chapter", str(chapter_id), "--page", "3", out="page")
    assert code == 0
    assert "page 3 rows" in page
    assert "page 1 rows" not in page, "only the page asked for"
    assert [p.name for p in (tmp_path / "page" / f"chapter-{chapter_id}").iterdir()] == ["page-0003.png"]
    assert table_rows(site) == before, "no row is written"


@budget(load="pool", seconds=20)
def test_the_operations_printed_are_those_of_the_edit(site, tmp_path):
    site.download("Alpha", 2, cbz(seed="a2", credit=True))
    site.parts()
    decide_junk(site.cfg, "junk")
    ids = junk_ids(site)
    _, text = run_main(site, tmp_path, "--chapter", str(ids[0]))
    ops = ops_of(decide(site, tmp_path, ids)[ids[0]])
    result = text.partition("result: done")[2]
    assert ops, "the credit page is removed"
    printed = [line.strip() for line in result.splitlines() if line.startswith("    ")]
    assert printed == [junk_stages.op_text(op) for op in ops]


@budget(load="pool", seconds=20)
def test_segment_alone_reads_no_text(site, tmp_path, monkeypatch):
    def no_ocr(*_args):
        msg = "text was read"
        raise AssertionError(msg)

    site.download("Alpha", 2, cbz(seed="a2", credit=True))
    run_part(site.cfg, intake)
    monkeypatch.setattr(ocr, "text", no_ocr)
    monkeypatch.setattr(ocr, "texts", no_ocr)
    code, text = run_main(site, tmp_path, "--chapter", str(junk_ids(site)[0]), "--stages", "segment")
    assert code == 0, text
    assert "  segment: " in text
    assert "round" not in text, "no round ran"


@budget(load="pool", seconds=20)
def test_a_chapter_that_cannot_be_read_does_not_stop_the_others(site, tmp_path):
    bad = site.download("Alpha", 2, cbz(seed="bad"))
    site.download("Alpha", 3, cbz(seed="good"))
    run_part(site.cfg, intake)
    bad_id, good_id = junk_ids(site)
    bad.write_bytes(b"not a zip any more")
    code, text = run_main(site, tmp_path, "--chapter", str(bad_id), str(good_id))
    assert code == 1
    assert f"=== chapter-{bad_id}: FAILED: " in text
    assert f"=== chapter-{good_id} (Alpha)" in text


@budget(load="pool", seconds=20)
def test_an_unknown_id_is_refused_before_anything_runs(site, tmp_path, capsys):
    site.download("Alpha", 2, cbz(seed="a2"))
    run_part(site.cfg, intake)
    path = config_file(tmp_path, site.cfg)
    ids = [str(junk_ids(site)[0]), "999999"]
    assert junk_stages.main(["--chapter", *ids, "--config", str(path), "--out", str(tmp_path / "r")]) == 1
    captured = capsys.readouterr()
    assert "no chapter 999999" in captured.err
    assert "scanning" not in captured.out


@budget(load="pool", seconds=20)
def test_a_published_file_with_no_original_runs_as_a_rework(site, tmp_path):
    site.download("Alpha", 2, cbz(seed="a2"))
    run_part(site.cfg, intake)
    ((file_id,),) = site.rows("SELECT id FROM published_file WHERE state = 'confirmed'")
    with closing(db.read_only(site.cfg)) as conn:
        ch = junk_stages.live_chapter(site.cfg, conn, file_id, is_file=True)
    assert ch.row["kind"] == "rewrite", "the library file is already cut, as a rework reads it"
    assert ch.row["content_digest"] == archive.pages_digest(ch.cbz)
    code, text = run_main(site, tmp_path, "--file", str(file_id))
    assert code == 0, text
    assert "the library file, which is already cut" in text


@budget(load="pool", seconds=20)
def test_an_adopted_file_runs_as_its_conversion_does(site):
    site.download("Alpha", 2, cbz(seed="a2"))
    run_part(site.cfg, intake)
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE published_file SET origin = 'library'")
    ((file_id,),) = site.rows("SELECT id FROM published_file WHERE state = 'confirmed'")
    with closing(db.read_only(site.cfg)) as conn:
        ch = junk_stages.live_chapter(site.cfg, conn, file_id, is_file=True)
    assert ch.row["kind"] == "download"
    assert ch.source == "the adopted library file, not converted"


@budget(load="pool", seconds=20)
def test_an_ocr_failure_ends_the_run(site, tmp_path, monkeypatch, capsys):
    def broken(*_args):
        raise ocr.OcrError(0, OSError("no model"))

    for n in (2, 3):
        site.download("Alpha", n, cbz(seed=f"a{n}", credit=True))
    run_part(site.cfg, intake)
    monkeypatch.setattr(ocr, "texts", broken)
    path = config_file(tmp_path, site.cfg)
    ids = [str(i) for i in junk_ids(site)]
    assert junk_stages.main(["--chapter", *ids, "--config", str(path), "--out", str(tmp_path / "r")]) == 1
    captured = capsys.readouterr()
    assert "OCR failed: OSError: no model" in captured.err
    assert "FAILED" not in captured.out, "not a fault of 1 chapter"


@budget(load="pool", seconds=20)
def test_a_card_its_series_repeats_is_recurring_though_1_chapter_is_asked_for(site, tmp_path):
    for n in (2, 3, 4):
        site.download("Three", n, banner_cbz(f"h{n}"))
    run_part(site.cfg, intake)
    out = junk_stages.Output(tmp_path, junk_stages.STAGES, None)
    with closing(db.read_only(site.cfg)) as conn:
        chapters = [junk_stages.live_chapter(site.cfg, conn, i, is_file=False) for i in junk_ids(site)]
        assert scan_store.load_sightings(conn, "Three") == [], "the database has seen the card nowhere"
        asked = [dataclasses.replace(ch, asked=i == 0) for i, ch in enumerate(chapters)]
        junk_stages.show_stages(asked, junk_stages.Session(site.cfg, conn, tmp_path / "work"), out)
        text = (tmp_path / "report.txt").read_text(encoding="utf-8")
        assert "because: recurring" in text
        assert text.count("\n=== ") == 1, "only the chapter asked for is reported"
        assert junk_stages.LATER_CHAPTERS_NOTE not in text, "the series' first chapter misses nothing"
        last = [dataclasses.replace(ch, asked=i == len(chapters) - 1) for i, ch in enumerate(chapters)]
        (tmp_path / "last").mkdir()
        out = junk_stages.Output(tmp_path / "last", junk_stages.STAGES, None)
        junk_stages.show_stages(last, junk_stages.Session(site.cfg, conn, tmp_path / "work2"), out)
    assert junk_stages.LATER_CHAPTERS_NOTE in (tmp_path / "last" / "report.txt").read_text(encoding="utf-8")


@budget(load="pool", seconds=20)
def test_a_unit_ml_keeps_is_shown_with_its_probability(site, tmp_path, monkeypatch):
    models = tmp_path / "bundles"
    _make_bundle(models, model_id="clip_keep")
    link_ocr_models(models)
    site.cfg["paths"]["ml_models"] = str(models)
    site.cfg["junk"]["ml_model"] = "clip_keep"
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.01),
    )
    monkeypatch.setattr(ml_scorer, "audited", lambda *_args: False)
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 1)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Other",
                nature="junk",
                determiner="claude",
                decided_at=db.now(conn),
                keys=(decision_store.KeySpec("signature", "aaaaaaaaaaaaaaaa|1.0"),),
                images="seed",
            ),
        )
        conn.execute(
            "INSERT INTO embedding (images, model_sha, embedding) VALUES ('seed', %s, %s)",
            (junk_stage.want_clip_sha(site.cfg), np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float16).tobytes()),
        )
    site.download("Alpha", 2, cbz(seed="a2", credit=True))
    run_part(site.cfg, intake)
    code, text = run_main(site, tmp_path, "--chapter", str(junk_ids(site)[0]))
    assert code == 0, text
    assert "ml kept: no longer proposed, junk probability 0.010: [" in text
    assert "result: done" in text, "ML's answer settles the chapter"


def reported(seg, dec, opts, stages=junk_stages.STAGES):
    """Run the runner on a segmented chapter; return (its result, the script's report of it)."""
    events: list[junk_stages.Event] = []
    with junk_stages.recording(events):
        res = runner.run_chapter(seg, dec, opts)
    report = junk_stages.Report(seg.cv, stages, None)
    report.events(events, waiting=res.status == "waiting")
    report.result(res)
    return res, "\n".join(report.lines)


def discord_opts(split_height, lines) -> runner.RunOptions:
    """Return run options whose OCR reads a junk word in units under `split_height`, `lines` in a whole one."""
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
    return _opts()._replace(
        words=words,
        ocr_fn=lambda ims: ["discord" if im.height < split_height else "discord\nhello" for im in ims],
        ocr_lines_fn=lambda _im: lines,
    )


NO_DECISIONS = decision_store.Decisions.of_index(decision_store.Index([], []), "s")


@budget(load="fs")
def test_only_a_split_the_runner_took_is_shown(tmp_path):
    seg = _subsplit_strip_seg(tmp_path)
    opts = discord_opts(350, [(20, 40, "discord"), (200, 220, "hello")])
    _, taken = reported(seg, NO_DECISIONS, opts)
    assert "cut at strip row 96: top banner 0:" in taken, "the gutter's middle, which no piece touches"
    assert "new: [" in taken
    whole = unit(0, (0, 400))
    cut = subsplit.SubsplitCandidate(96, "top", (0, 96), "keyword", "gutter", (96, 400), remainder_kind="clean")
    report = junk_stages.Report(seg.cv, ("segment",), None)
    report.segment([whole])
    report.events([junk_stages.Event("find_subsplit", (), cut)], waiting=False)
    report.segment([whole])
    assert "cut at" not in "\n".join(report.lines), "a split tried and dropped leaves the unit whole"


@budget(load="fs")
def test_a_contains_junk_unit_is_shown_cleared_once_its_banner_is_cut_off(tmp_path):
    art = _make_art(800, 500, seed=72)
    art[160:180] = 255
    path, name, size = _save_page(tmp_path, "001.png", art)
    seg = segment.segment_chapter([path], [name], [size], layout="pages", aspects=(1.6,))
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    opts = discord_opts(220, [(40, 80, "discord"), (350, 390, "hello")])
    opts = opts._replace(
        ocr_fn=lambda ims: [
            "discord" if im.height < 220 else "hello" if im.height < 700 else "discord\nhello" for im in ims
        ]
    )
    key = (1, "signature", leaf["signature"], None)
    marked = decision_store.Decisions.of_index(decision_store.Index([_dec_row(1, "contains junk")], [key]), "s")
    waits, text = reported(seg, marked, opts)
    assert waits.status == "waiting"
    assert "contains junk, kept so far: settled once the questions are answered: [" in text
    banner = next(q for q in waits.questions if q.rows == (0, 160))
    rows = [_dec_row(1, "contains junk"), _dec_row(2, "junk")]
    index = decision_store.Index(rows, [key, (2, "signature", banner.key_value, None)])
    done, text = reported(seg, decision_store.Decisions.of_index(index, "s"), opts)
    assert done.status == "done"
    assert done.kept_notes == ()
    assert "contains junk, cleared: its junk is out: [" in text


@budget(load="fs")
def test_every_ml_answer_is_shown_after_ml_removed_a_unit_too(tmp_path):
    panels = []
    for i in range(6):
        panels += [_pattern_art(200, 500, seed_bias=i * 7), np.full((60, 500, 3), 255, dtype=np.uint8)]
    path, name, size = _save_page(tmp_path, "001.png", np.concatenate(panels))
    seg = segment.segment_chapter([path], [name], [size], layout="strip")
    calls = []

    def score(_unit):
        calls.append(1)
        return ml_scorer.Score(0.99, "junk") if len(calls) == 1 or len(calls) > 6 else ml_scorer.Score(0.5, None)

    opts = discord_opts(10_000, [])._replace(
        ocr_lines_fn=None,
        ml_score_fn=score,
        ml_auto_junk=True,
        ml_audit_keep_every=10,
        ml_audit_junk_every=20,
    )
    res, text = reported(seg, NO_DECISIONS, opts)
    assert res.status == "waiting"
    assert text.count("ml junk, junk probability 0.990: [") == 1, text
    assert text.count("ml no answer: still undecided, junk probability 0.500: [") == 5, "the rest of the 1st pass"
    held = "ml says junk, not acted on (held): still undecided, junk probability 0.990: ["
    assert text.count(held) == 5, "ML removes in 1 pass only"
    assert len(calls) == 11


def unit(uid, rows) -> segment.Unit:
    """Return a block unit of page 0."""
    return {
        "id": uid,
        "kind": "block",
        "rows": rows,
        "box": (0, rows[0], 1000, rows[1]),
        "pages": [{"page": 0, "y0": rows[0], "y1": rows[1]}],
        "zone": "first",
        "ground": "own",
        "signature": "",
        "parent": None,
        "members": [],
        "page_index": None,
        "page_end": None,
        "seams": [],
    }


@budget(load="pure")
def test_recording_puts_the_stages_back_after_an_error():
    real = propose.run
    broken_call: list[Any] = [None, [], None, None]
    with pytest.raises(AttributeError), junk_stages.recording([]):
        propose.run(*broken_call)
    assert propose.run is real


@budget(load="pool", seconds=30)
def test_a_pack_chapter_runs_on_a_scratch_database_that_is_dropped(tmp_path, monkeypatch):
    reg_dir, sid = _archive_synthetic_credit_pack(tmp_path)
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    dropped = []
    real_drop = e2e_regression.drop_database
    monkeypatch.setattr(
        e2e_regression, "drop_database", lambda cfg: (dropped.append(cfg["database"]["name"]), real_drop(cfg))
    )
    link_ocr_models(tmp_path / "ml-models")

    def run(name, *more):
        args = ["--pack-chapter", f"s{sid}/1", "--ml-model", "", "--regression-dir", str(reg_dir), *more]
        args += ["--config", "config.yaml.example", "--set", f"paths.ml_models={(tmp_path / 'ml-models').as_posix()}"]
        assert junk_stages.main([*args, "--out", str(tmp_path / name)]) == 0
        return (tmp_path / name / "report.txt").read_text(encoding="utf-8")

    own = run("own", "--keep-series-decisions")
    assert "remove page 3" in own, "the pack's own decision on the credit page"
    assert "pack original of published file" in own
    assert dropped, "the scratch database is dropped"
    assert dropped == [dropped[0]] * 2
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: KEYWORD_TEXT)
    assert "result: waits on " in run("bare"), "without its series' decisions the page is a question"


@budget(load="pure")
def test_pack_tokens_name_chapters_and_bring_their_series(tmp_path):
    chapter = {"scanlator": None, "pages_digest": "d"}
    chapters = [
        {**chapter, "orig_pf_id": 10 + n, "filename": f"Chapter {n}.cbz", "suwayomi_name": f"Chapter {n}", "number": n}
        for n in (1.0, 2.0, 2.0, 3.5)
    ]
    entry = {"prod_series_id": 7, "prod_rules_key": "Key", "layout": "pages", "page_aspect": "[1.4]"}
    manifest = {"series": [{**entry, "chapters": chapters}]}
    got = junk_stages.pack_chapters(tmp_path, manifest, ["s7/3.5"])
    assert [(ch.label, ch.asked) for ch in got] == [("s7-1", False), ("s7-2", False), ("s7-2", False), ("s7-3.5", True)]
    assert all(ch.asked for ch in junk_stages.pack_chapters(tmp_path, manifest, ["s7"]))
    for token, why in (("s7/2", "2 chapters"), ("s7/9", "0 chapters"), ("s7/x", "no chapter number"), ("s8", "not in")):
        with pytest.raises(ValueError, match=why):
            junk_stages.pack_chapters(tmp_path, manifest, [token])


@budget(load="pure")
def test_a_stage_range_runs_forwards_only():
    assert junk_stages.stage_range("propose") == ("propose",)
    assert junk_stages.stage_range("propose:outcome") == ("propose", "determine", "outcome")
    for text in ("outcome:propose", "nope", "propose:nope", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            junk_stages.stage_range(text)


@budget(load="db")
def test_run_options_forwards_distinct_ml_audit_rates(site):
    """stages/junk.py:run_options forwards ml_audit_keep_every and ml_audit_junk_every without swapping them."""
    site.cfg["junk"]["ml_audit_keep_every"] = 7
    site.cfg["junk"]["ml_audit_junk_every"] = 13
    site.download("Alpha", 1, cbz())
    run_part(site.cfg, intake)
    with closing(db.connect(site.cfg)) as conn:
        ch = db.one_row(conn, "SELECT * FROM chapter LIMIT 1")
        rcfg = junk_stage.RunConfig(chapter=ch, key="Alpha", aspects=None, emb_ver=None)
        opts = junk_stage.run_options(site.cfg, conn, rcfg, with_semantic=False)
    assert (opts.ml_audit_keep_every, opts.ml_audit_junk_every) == (7, 13)
