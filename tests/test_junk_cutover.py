"""The junk stage in the workflow: after-commit acts, the 2 passes and their waits, dossiers, reset, publish."""

import errno
import io
import json
import logging
import shutil
import zipfile
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import (
    config,
    db,
    edit,
    errors,
    export,
    identify,
    images,
    intake,
    process,
    rewrite,
    state,
    workflow,
)
from manga_pipeline.junk import (
    decision_store,
    dossier_store,
    marks,
    ocr,
    propose,
    propose_lookup,
    runner,
    scan_store,
    segment,
)
from manga_pipeline.stages import junk as junk_stage
from manga_pipeline.stages import publish

from tests.builders import add_chapter, add_series, adopted
from tests.fakes.kavita import FakeKavita
from tests.fakes.suwayomi import FakeSuwayomi
from tests.source_world import candidate, main, make_world, pages
from tests.timing import budget
from tests.world import World, cbz, credit_page


def _draft(
    series_key: str,
    chapter_id: int | None,
    digest: str,
    audit: tuple[dossier_store.JudgedUnitDraft, dossier_store.InfillAuditDraft] | None = None,
):
    return dossier_store.DossierDraft(
        series_key=series_key,
        chapter_id=chapter_id,
        content_digest=digest,
        decided_at="2026-01-01T00:00:00+00:00",
        rounds=1,
        units=0 if audit is None else 1,
        proposals=0,
        natures={} if audit is None else {"junk": 1},
        resolutions={} if audit is None else {"infilled": 1},
        segment_version=segment.SEGMENT_VERSION,
        ocr_version=ocr.OCR_VERSION,
        document=json.loads(json.dumps({"edit": edit.empty_edit()})),
        judged_units=() if audit is None else (audit[0],),
        infill_audits=() if audit is None else (audit[1],),
    )


def _dummy_audit(
    conn, series_key: str, sig: str, images_path: str
) -> tuple[dossier_store.JudgedUnitDraft, dossier_store.InfillAuditDraft]:
    with db.transaction(conn):
        act_id = decision_store.new_act(conn, "test", "2026-01-01T00:00:00+00:00")
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature="junk",
                determiner="human",
                decided_at="2026-01-01T00:00:00+00:00",
                keys=(decision_store.KeySpec("signature", sig),),
            ),
            act_id=act_id,
        )
    assert res.decision_id is not None
    unit = dossier_store.JudgedUnitDraft(
        unit_no=0,
        key_kind="signature",
        key_value=sig,
        nature="junk",
        determiner="human",
        decision_id=res.decision_id,
        resolution="infilled",
    )
    audit = dossier_store.InfillAuditDraft(unit_no=0, decision_id=res.decision_id, images=images_path)
    return unit, audit


# ---------------------------------------------------------------- workflow.Done.after_commit


@budget(load="db", seconds=5)
def test_done_after_commit_runs_once_after_commit(tmp_path):
    cfg = adopted(tmp_path)
    events: list[str] = []
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        cid = add_chapter(conn, sid, '["",null,"","1",""]', number=1, stage="junk", status="ready")
        ctx = workflow.context(cfg, conn, "process")
        claimed = workflow.claim(ctx, ("junk",))
        assert claimed is not None
        assert claimed["id"] == cid

        def record(c: db.Connection) -> None:
            assert c.info.transaction_status != 0
            events.append("record")

        def after_commit() -> None:
            row = db.one_row(conn, "SELECT stage, status FROM chapter WHERE id = %s", (cid,))
            assert (row["stage"], row["status"]) == ("convert", "ready")
            events.append("after_commit")

        workflow.work(ctx, claimed, lambda _ctx, _ch: workflow.Done(record=record, after_commit=after_commit))
    assert events == ["record", "after_commit"]


@budget(load="db", seconds=5)
def test_done_after_commit_skipped_on_lost_claim_and_rollback(tmp_path):
    cfg = adopted(tmp_path)
    called: list[str] = []
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        cid = add_chapter(conn, sid, '["",null,"","1",""]', number=1, stage="junk", status="ready")
        ctx = workflow.context(cfg, conn, "process")
        claimed = workflow.claim(ctx, ("junk",))
        assert claimed is not None
        assert claimed["id"] == cid

        # Simulate lost claim before Done commits.
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET claimed_by = 'other' WHERE id = %s", (cid,))
        workflow.work(ctx, claimed, lambda _ctx, _ch: workflow.Done(after_commit=lambda: called.append("lost")))
        assert called == []

        # Simulate rollback inside record callback (separate series because cid stays claimed by 'other').
        sid2 = add_series(conn, "S2")
        cid2 = add_chapter(conn, sid2, '["",null,"","2",""]', number=2, stage="junk", status="ready")
        claimed2 = workflow.claim(ctx, ("junk",))
        assert claimed2 is not None
        assert claimed2["id"] == cid2

        def boom(_c: db.Connection) -> None:
            msg = "abort record"
            raise RuntimeError(msg)

        workflow.work(
            ctx,
            claimed2,
            lambda _ctx, _ch: workflow.Done(record=boom, after_commit=lambda: called.append("rollback")),
        )
        row2 = db.one_row(conn, "SELECT stage, status, attempts FROM chapter WHERE id = %s", (cid2,))
    assert (row2["stage"], row2["status"], row2["attempts"]) == ("junk", "ready", 1)
    assert called == []


@budget(load="db", seconds=5)
def test_done_after_commit_exception_does_not_revert_done(tmp_path, caplog):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        cid = add_chapter(conn, sid, '["",null,"","1",""]', number=1, stage="junk", status="ready")
        ctx = workflow.context(cfg, conn, "process")
        claimed = workflow.claim(ctx, ("junk",))
        assert claimed is not None
        assert claimed["id"] == cid

        def bad_hook() -> None:
            msg = "hook boom"
            raise RuntimeError(msg)

        with caplog.at_level(logging.ERROR, logger="manga_pipeline.workflow"):
            workflow.work(ctx, claimed, lambda _ctx, _ch: workflow.Done(after_commit=bad_hook))
        row = db.one_row(conn, "SELECT stage, status FROM chapter WHERE id = %s", (cid,))
    assert (row["stage"], row["status"]) == ("convert", "ready")
    assert any("after_commit hook failed" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------- export.clean_dossiers


@budget(load="db", seconds=5)
def test_clean_dossiers_deletes_unnamed_rows_and_guards_paths(tmp_path, caplog):
    cfg = adopted(tmp_path)
    cand_root = config.abs_path(cfg["paths"]["candidates"])
    good_dir = cand_root / "infill-audit" / "ch-1-1"
    good_dir.mkdir(parents=True)
    (good_dir / "0.png").write_bytes(b"png")
    outside = tmp_path / "outside-keep"
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_text("safe", encoding="utf-8")

    with closing(db.connect(cfg)) as conn:
        audit_ok = _dummy_audit(conn, "S", "0123456789abcdef|1.0", "infill-audit/ch-1-1")
        audit_bad = _dummy_audit(conn, "S", "fedcba9876543210|1.0", "../outside-keep")
        with db.transaction(conn):
            did_ok = dossier_store.save_dossier(conn, _draft("S", None, "d1", audit_ok))
            did_bad = dossier_store.save_dossier(conn, _draft("S", None, "d2", audit_bad))
        ctx = workflow.context(cfg, conn, "export")
        with caplog.at_level(logging.WARNING, logger="manga_pipeline.export"):
            export.clean_dossiers(ctx)
        left = [r[0] for r in conn.execute("SELECT id FROM dossier WHERE id = ANY(%s)", ([did_ok, did_bad],))]

    assert left == []
    assert not good_dir.exists()
    assert marker.exists(), "path traversal outside candidates root must be refused"
    assert any("refusing to remove infill-audit path" in r.getMessage() for r in caplog.records)


@budget(load="db", seconds=5)
def test_clean_dossiers_turns_non_missing_share_oserror_into_unreachable(tmp_path, monkeypatch):
    cfg = adopted(tmp_path)
    cand_root = config.abs_path(cfg["paths"]["candidates"])
    target = cand_root / "infill-audit" / "ch-2-1"
    target.mkdir(parents=True)

    with closing(db.connect(cfg)) as conn:
        audit = _dummy_audit(conn, "S", "0123456789abcdef|1.0", "infill-audit/ch-2-1")
        with db.transaction(conn):
            dossier_store.save_dossier(conn, _draft("S", None, "d-err", audit))
        ctx = workflow.context(cfg, conn, "export")

        def fail_rmtree(_path):
            raise OSError(errno.EIO, "stale share")

        monkeypatch.setattr(shutil, "rmtree", fail_rmtree)
        with pytest.raises(errors.Unreachable, match="stale share"):
            export.clean_dossiers(ctx)


# ---------------------------------------------------------------- stages/junk.py 2-pass & waiting


@budget(load="db", seconds=15)
def test_junk_two_pass_and_decision_over_any_key_or_stale_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "texts", lambda ims, *_args: [""] * len(ims))
    world = World(tmp_path)
    world.kavita_series("Alpha")
    mid = world.manga("Alpha")
    world.download(mid, "Chapter 2", data=cbz(seed="tp2", credit=True))
    world.run(intake)
    world.run(process)

    # After 1 process run: Pass 1 wrote scan, Pass 2 waited on junk_decision with waiting_units populated.
    with closing(db.connect(world.cfg)) as conn:
        ch = db.one_row(conn, "SELECT * FROM chapter")
        assert (ch["stage"], ch["status"], ch["waiting_on"]) == ("junk", "waiting", "junk_decision")
        sr = scan_store.load_scan(conn, ch["id"])
        assert sr is not None
        waiting_units = sr.document.get("waiting_units")
        assert isinstance(waiting_units, list)
        assert waiting_units
        ctx = world.context(conn, "process")
        assert junk_stage.junk_decision_over(ctx, ch) is False

        # Deciding 1 waiting unit (plus 1 phantom undecided unit) ends the wait (any-not-all).
        first = waiting_units[0]
        assert isinstance(first, list)
        sig_val = first[1]
        assert isinstance(sig_val, str)
        phantom = ["block", "f" * 16 + "|1.0", None, None, None]
        extra_doc = {**sr.document, "waiting_units": [first, phantom]}
        with db.transaction(conn):
            scan_store.save_scan(conn, sr._replace(document=extra_doc))
            act_id = decision_store.new_act(conn, "test", db.now(conn))
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=sr.series_key,
                    nature="content",
                    determiner="human",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("signature", sig_val),),
                ),
                act_id=act_id,
            )
        assert junk_stage.junk_decision_over(ctx, ch) is True

        # End-to-end: running process after the decision finishes junk and advances to convert/comicinfo.
        with db.transaction(conn):
            scan_store.save_scan(conn, sr)
        world.run(process)
        after_ch = db.one_row(conn, "SELECT stage, status FROM chapter WHERE id = %s", (ch["id"],))
        assert after_ch["stage"] != "junk"

        # Stale scan (different segment_version) also ends the wait.
        with db.transaction(conn):
            scan_store.save_scan(conn, sr._replace(segment_version=999))
        assert junk_stage.junk_decision_over(ctx, ch) is True


@budget(load="db", seconds=10)
def test_junk_decision_over_wording_height_mismatch_does_not_spin(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        cid = add_chapter(
            conn, sid, '["",null,"","1",""]', number=1, stage="junk", status="ready", content_digest="dig-w"
        )
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = 'S' WHERE id = %s", (sid,))
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'strip', 'computed')", (sid,)
            )
            scan_store.save_scan(
                conn,
                scan_store.ScanRow(
                    chapter_id=cid,
                    series_id=sid,
                    series_key="S",
                    layout="strip",
                    content_digest="dig-w",
                    segment_version=segment.SEGMENT_VERSION,
                    ocr_version=ocr.OCR_VERSION,
                    embedding_version=None,
                    scanned_at="2026-01-01T00:00:00+00:00",
                    questions=(),
                    document={
                        "aspects": None,
                        "waiting_units": [["block", "0123456789abcdef|1.0", "credit line join discord", 400, None]],
                    },
                ),
            )
            act_id = decision_store.new_act(conn, "test", "2026-01-01T00:00:00+00:00")
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="human",
                    decided_at="2026-01-01T00:00:00+00:00",
                    keys=(
                        decision_store.KeySpec("signature", "fedcba9876543210|1.0"),
                        decision_store.KeySpec("wording", "credit line join discord", unit_height=100),
                    ),
                ),
                act_id=act_id,
            )
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        ctx = workflow.context(cfg, conn, "process")
        assert junk_stage.junk_decision_over(ctx, ch) is False, "height 100 must not wake unit at height 400"

        with db.transaction(conn):
            act_id = decision_store.new_act(conn, "test2", "2026-01-01T00:01:00+00:00")
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="human",
                    decided_at="2026-01-01T00:01:00+00:00",
                    keys=(
                        decision_store.KeySpec("signature", "1122334455667788|1.0"),
                        decision_store.KeySpec("wording", "credit line join discord", unit_height=400),
                    ),
                ),
                act_id=act_id,
            )
        assert junk_stage.junk_decision_over(ctx, ch) is True


@budget(load="db", seconds=10)
def test_junk_decision_over_leaf_agreement_one_other_series(tmp_path):
    cfg = adopted(tmp_path)
    sig = "0123456789abcdef|1.0"
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        cid = add_chapter(
            conn, sid, '["",null,"","1",""]', number=1, stage="junk", status="ready", content_digest="dig-l"
        )
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = 'S' WHERE id = %s", (sid,))
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'strip', 'computed')", (sid,)
            )
            act_id = decision_store.new_act(conn, "other", "2026-01-01T00:00:00+00:00")
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="OtherSeries",
                    nature="junk",
                    determiner="claude",
                    decided_at="2026-01-01T00:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", sig),),
                ),
                act_id=act_id,
            )
            scan_store.save_scan(
                conn,
                scan_store.ScanRow(
                    chapter_id=cid,
                    series_id=sid,
                    series_key="S",
                    layout="strip",
                    content_digest="dig-l",
                    segment_version=segment.SEGMENT_VERSION,
                    ocr_version=ocr.OCR_VERSION,
                    embedding_version=None,
                    scanned_at="2026-01-01T00:00:00+00:00",
                    questions=(),
                    document={"aspects": None, "waiting_units": [["block", sig, None, None, None]]},
                ),
            )
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        ctx = workflow.context(cfg, conn, "process")
        assert junk_stage.junk_decision_over(ctx, ch) is False, "block needs 2 other series"

        with db.transaction(conn):
            sr = scan_store.load_scan(conn, cid)
            assert sr is not None
            scan_store.save_scan(
                conn,
                sr._replace(document={"aspects": None, "waiting_units": [["leaf", sig, None, None, None]]}),
            )
        assert junk_stage.junk_decision_over(ctx, ch) is True, "leaf junk agreement needs 1 other series"


@budget(load="db", seconds=15)
def test_junk_decision_over_and_decide_pass_handle_aspect_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "texts", lambda ims, *_args: [""] * len(ims))
    world = World(tmp_path)
    world.kavita_series("Alpha")
    mid = world.manga("Alpha")
    world.download(mid, "Chapter 2", data=cbz(seed="asp2", credit=True))
    world.run(intake)
    world.run(process)

    with closing(db.connect(world.cfg)) as conn:
        ch = db.one_row(conn, "SELECT * FROM chapter")
        sr = scan_store.load_scan(conn, ch["id"])
        assert sr is not None
        assert sr.layout == "pages"
        with db.transaction(conn):
            conn.execute("UPDATE series_conversion SET page_aspect = '[2.0]' WHERE series_id = %s", (ch["series_id"],))
        ctx = world.context(conn, "process")
        assert junk_stage.junk_decision_over(ctx, ch) is True

        # Running process again detects aspect drift and rescans, updating stored aspects to [2.0].
        seen_scan = []
        real_scan = runner.scan_chapter

        def spy_scan(seg, decisions, opts, *, extras=None):
            seen_scan.append(opts.series_aspects)
            return real_scan(seg, decisions, opts, extras=extras)

        monkeypatch.setattr(runner, "scan_chapter", spy_scan)
        world.run(process)
        sr_after = scan_store.load_scan(conn, ch["id"])
        assert sr_after is not None
        assert sr_after.document.get("aspects") == [2.0]
        assert seen_scan == [[2.0]]


@budget(load="db", seconds=15)
def test_source_sample_waiting_preserves_decided_partial_edit(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ocr, "texts", lambda ims, *_args: [""] * len(ims))
    world = make_world(tmp_path, monkeypatch)
    decided_credit = credit_page("decided-junk")
    undecided_credit = credit_page("still-waiting")
    manga, chapters = candidate(world, range(1, 6))
    for n in range(1, 6):
        world.suwayomi.set_pages(chapters[n], [*pages(16, n=3, seed=str(n)), decided_credit, undecided_credit])

    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        series = db.one_row(conn, "SELECT * FROM series WHERE id = 1")
        sig = images.sig_to_str(images.signature(Image.open(io.BytesIO(decided_credit))))
        act_id = decision_store.new_act(conn, "test", "2026-01-01T00:00:00+00:00")
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series["rules_key"] or "Alpha",
                nature="junk",
                determiner="human",
                decided_at="2026-01-01T00:00:00+00:00",
                keys=(decision_store.KeySpec("signature", sig),),
            ),
            act_id=act_id,
        )
    ran = main(world, capsys, "source", "sample", "1", str(manga), "--chapters", "1")
    assert ran.code == 0, ran
    joined = "\n".join(ran.lines)
    assert "  for review: signature (" in joined, joined
    assert "junk 1," in joined, f"decided junk page must be preserved in partial edit: {joined}"


@budget(load="db", seconds=15)
def test_junk_after_commit_moves_ml_pictures_and_cleans_claim_dir(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.kavita_series("Alpha")
    mid = world.manga("Alpha")
    world.download(mid, "Chapter 2", data=cbz(seed="aud2"))
    world.run(intake)
    monkeypatch.setattr(ocr, "texts", lambda ims, *_args: [""] * len(ims))
    ml_decision = runner.MlDecisionDraft(
        placeholder_id=-1,
        unit_id=1,
        unit_kind="block",
        keys=(decision_store.KeySpec("signature", images.sig_to_str(((0x1234_5678_9ABC_DEF0,), 1.7))),),
        ground="art",
        zone="start",
        page_end=None,
        ocr_text="",
        wording=None,
        unit_height=None,
        chapters=1,
        page=0,
        rows=(0, 10),
        reasons=(),
        semantic_reasons=(),
        semantic_own_series=False,
        cited=(),
        removed_ranges=(),
    )
    real_run = runner.run_chapter

    def fake_run(seg, decisions, opts, *, scan=None):
        res = real_run(seg, decisions, opts, scan=scan)
        return res._replace(ml_decisions=(ml_decision,)) if res.status == "done" else res

    monkeypatch.setattr(runner, "run_chapter", fake_run)
    world.run(process)

    ((folder,),) = world.rows("SELECT images FROM decision WHERE determiner = 'ml'")
    dst = config.abs_path(world.cfg["paths"]["candidates"]) / "decided" / folder
    assert sorted(p.name for p in dst.iterdir()) == ["context.png", "info.json", "unit.png"]
    scratch = config.abs_path(world.cfg["paths"]["scratch"])
    assert not any(scratch.iterdir()) if scratch.exists() else True


# ---------------------------------------------------------------- merging a held series


@budget(load="db", seconds=5)
def test_merge_held_deletes_scan_rows_for_held_series(tmp_path):
    cfg = adopted(tmp_path)
    target_dir = config.abs_path(cfg["paths"]["library"]) / "Target"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "Ch.1.cbz").write_bytes(cbz(seed="t1"))
    kavita = FakeKavita({4: "/kavita/library"}, cfg["paths"]["kavita_path_map"])
    kid = kavita.add_series("Target", "Target", 4)
    kavita.scan_library(4)
    kavita.run_scans()
    suwayomi = FakeSuwayomi(config.abs_path(cfg["paths"]["downloads"]))
    src_id = suwayomi.add_source("Src")
    mid = suwayomi.add_manga("Held", src_id)
    with closing(db.connect(cfg)) as conn:
        held_id = add_series(conn, "Held", origin="new")
        target_id = add_series(conn, "Target", origin="kavita", kavita_library_id=4)
        cid = add_chapter(conn, held_id, '["",null,"","1",""]', number=1, stage="junk", status="ready")
        with db.transaction(conn):
            conn.execute("UPDATE series SET admitted_at = NULL WHERE id = %s", (held_id,))
            conn.execute("UPDATE series SET kavita_series_id = %s WHERE id = %s", (kid, target_id))
            conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, %s, 'Held', %s)",
                (mid, src_id, held_id),
            )
            scan_store.save_scan(
                conn,
                scan_store.ScanRow(
                    chapter_id=cid,
                    series_id=held_id,
                    series_key="Held",
                    layout="pages",
                    content_digest="dig",
                    segment_version=segment.SEGMENT_VERSION,
                    ocr_version=ocr.OCR_VERSION,
                    embedding_version=None,
                    scanned_at="2026-01-01T00:00:00+00:00",
                    questions=(),
                    document={"waiting_keys": []},
                ),
            )
        identify.link(cfg, conn, kavita, kid, identify.manga_link_subject(suwayomi, mid))
        count_row = conn.execute("SELECT count(*) FROM scan WHERE series_id = %s", (held_id,)).fetchone()
        assert count_row is not None
        assert count_row[0] == 0
        assert conn.execute("SELECT id FROM series WHERE id = %s", (held_id,)).fetchone() is None
        moved_row = conn.execute("SELECT series_id FROM chapter WHERE id = %s", (cid,)).fetchone()
        assert moved_row is not None
        assert moved_row[0] == target_id


# ---------------------------------------------------------------- state.reset


@budget(load="db", seconds=5)
def test_state_reset_preserves_infill_audit_folder(tmp_path):
    cfg = adopted(tmp_path)
    cand_root = config.abs_path(cfg["paths"]["candidates"])
    audit_file = cand_root / "infill-audit" / "ch-1-1" / "0.png"
    audit_file.parent.mkdir(parents=True)
    audit_file.write_bytes(b"keep-audit")
    decided_file = cand_root / "decided" / "1.png"
    decided_file.parent.mkdir(parents=True)
    decided_file.write_bytes(b"keep-decided")
    stale = cand_root / "stale-dir"
    stale.mkdir()
    (stale / "drop.png").write_bytes(b"drop")

    with closing(db.connect(cfg)) as conn:
        state.reset(cfg, conn)

    assert audit_file.read_bytes() == b"keep-audit"
    assert decided_file.read_bytes() == b"keep-decided"
    assert not stale.exists()


# ---------------------------------------------------------------- publish & rewrite._settle


@budget(load="db", seconds=10)
def test_publish_writes_junk_dossier_and_clears_junk_chapter(tmp_path):
    world = World(tmp_path)
    world.kavita_series("Solo Leveling", bulk=(("Ch.1.cbz", "Grp_Chapter 1", "1"),))
    world.run(intake)
    ((sid,),) = world.rows("SELECT id FROM series")
    staged = config.abs_path(world.cfg["paths"]["staging"]) / "pub-ch2.cbz"
    staged.write_bytes(cbz(pages=3, seed="pub2"))
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, download_path,
            content_digest, staged_path, staged_size, library_path, comicinfo_series, comicinfo_number, naming_kind,
            naming_volume_source, convert_result, discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,"","2",""]', 2, 'publish', 'claimed', 'export', 'downloads/Src/S/Ch.2.cbz',
            'dig-pub2', 'staging/pub-ch2.cbz', %s, 'library/Solo Leveling/Ch.2.cbz', 'Solo Leveling', '2', 'main',
            'none', '{"cover":null,"reshape":null}', '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
        staged.stat().st_size,
    )
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            rk = db.one_row(conn, "SELECT rules_key FROM series WHERE id = %s", (sid,))[0] or f"s{sid}"
            did = dossier_store.save_dossier(conn, _draft(rk, cid, "dig-pub2"))
        ctx = world.context(conn, "export")
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        out = publish.run(ctx, ch)
        assert isinstance(out, workflow.Done)
        assert out.record is not None
        with db.transaction(conn):
            out.record(conn)
        pf = db.one_row(
            conn,
            "SELECT junk_chapter, junk_dossier FROM published_file WHERE library_path = %s",
            ("library/Solo Leveling/Ch.2.cbz",),
        )
    assert pf["junk_chapter"] is None
    assert pf["junk_dossier"] == did


@budget(load="db", seconds=10)
def test_rewrite_settle_handles_pre_cutover_pending_copy_with_junk_chapter(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        with db.transaction(conn):
            stale_did = dossier_store.save_dossier(conn, _draft("S", None, "old-dig"))
            fid_row = conn.execute(
                """INSERT INTO published_file (library_path, series_id, identity, state, origin,
                    junk_dossier, pending_path, pending_staged, pending_size, pending_step, pending_copy)
                VALUES ('library/S/Ch.1.cbz', %s, '["",null,"","1",""]', 'confirmed', 'pipeline',
                    %s, 'library/S/Ch.1.cbz', 'staging/s.cbz', 123, %s, %s)
                RETURNING id""",
                (
                    sid,
                    stale_did,
                    rewrite.STEP_OLD_REMOVED,
                    json.dumps(
                        {
                            "values": {"junk_chapter": 42, "pages_out": 5},
                            "original": None,
                        }
                    ),
                ),
            ).fetchone()
            assert fid_row is not None
            fid = fid_row["id"]
        row = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (fid,))
        ctx = workflow.context(cfg, conn, "export")
        rewrite.finish(ctx, row)
        after = db.one_row(
            conn, "SELECT junk_chapter, junk_dossier, pages_out FROM published_file WHERE id = %s", (fid,)
        )
    assert after["junk_chapter"] is None
    assert after["junk_dossier"] is None
    assert after["pages_out"] == 5


@budget(load="db", seconds=15)
def test_pages_chapter_with_null_page_aspect_does_not_rescan_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "texts", lambda ims, *_args: [""] * len(ims))
    world = World(tmp_path)
    world.kavita_series("Alpha")
    mid = world.manga("Alpha")
    # 2 pages with distinct aspect ratios -> < ASPECT_MIN_PAGES (3), so _aspects returns [] and page_aspect stays NULL.
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for idx, size in ((1, (200, 300)), (2, (200, 360))):
            im = Image.new("RGB", size, (40, 80, 120))
            px = im.load()
            assert px is not None
            for x in range(0, size[0], 2):
                for y in range(size[1]):
                    px[x, y] = (200, 200, 200)
            buf = io.BytesIO()
            im.save(buf, "PNG")
            z.writestr(f"{idx:03}.png", buf.getvalue())
    world.download(mid, "Chapter 2", data=data.getvalue())
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series_conversion SET layout = 'pages', page_aspect = NULL")

    scan_calls = 0
    real_scan = runner.scan_chapter

    def spy_scan(seg, decisions, opts, *, extras=None):
        nonlocal scan_calls
        scan_calls += 1
        return real_scan(seg, decisions, opts, extras=extras)

    monkeypatch.setattr(runner, "scan_chapter", spy_scan)
    world.run(process)
    assert scan_calls == 1, f"expected 1 scan pass with NULL page_aspect, got {scan_calls}"
    with closing(db.connect(world.cfg)) as conn:
        ch = db.one_row(conn, "SELECT id, stage, status FROM chapter")
        assert ch["stage"] != "junk" or ch["status"] == "waiting"
        pa_row = conn.execute("SELECT page_aspect FROM series_conversion").fetchone()
        assert pa_row is not None
        assert pa_row[0] is None


@budget(load="db", seconds=15)
def test_junk_decision_over_spot_ignores_wording_and_checks_reps(tmp_path):
    cfg = adopted(tmp_path)
    p1 = tmp_path / "001.png"
    im = Image.new("RGB", (200, 300), (255, 255, 255))
    im.save(p1, "PNG")
    seg = segment.segment_chapter([p1], ["001.png"], [(200, 300)], layout="pages")
    spot_id = runner.overlay_start_id(seg)
    mask = np.ones((24, 24), dtype=np.bool_)
    rep_key = marks.Template(np.full((24, 24, 3), 20, dtype=np.uint8), mask).key_text()
    own_key = marks.Template(np.full((24, 24, 3), 40, dtype=np.uint8), mask).key_text()
    spot: propose_lookup.Spot = {
        "id": spot_id,
        "kind": "spot",
        "variant": 0,
        "reps": (rep_key,),
        "page": 0,
        "tight": (0, 0, 24, 24),
        "box": (0, 0, 24, 24),
        "rows": (0, 24),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "template": own_key,
        "ground": "plain",
        "parent": None,
    }
    extras = propose_lookup.PageScanExtras(placements=(), spots=(spot,), spot_groups=((spot_id,),), text_features={})
    ev = propose.UnitEvidence(
        ocr_text="credit line join discord",
        wording="credit line join discord",
        unit_height=100,
        text_hits=("discord",),
        domain_hit=False,
        qr_urls=(),
        qr_junk=False,
        clip_b64=None,
        semantic_hit=False,
        semantic_reasons=(),
        band_metrics=None,
        masked_ids=frozenset(),
    )
    scan_res = runner.ScanChapterResult(
        seg=seg,
        extras=extras,
        evidence={spot_id: ev},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        cid = add_chapter(
            conn, sid, '["",null,"","1",""]', number=1, stage="junk", status="ready", content_digest="dig-sp"
        )
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = 'S' WHERE id = %s", (sid,))
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'computed')", (sid,)
            )
            act_id = decision_store.new_act(conn, "w", "2026-01-01T00:00:00+00:00")
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="human",
                    decided_at="2026-01-01T00:00:00+00:00",
                    keys=(
                        decision_store.KeySpec("signature", "fedcba9876543210|1.0"),
                        decision_store.KeySpec("wording", "credit line join discord", unit_height=100),
                    ),
                ),
                act_id=act_id,
            )
        dec = decision_store.Decisions(conn, "S")
        opts = runner.RunOptions(
            series_key="S",
            chapter_id=cid,
            content_digest="dig-sp",
            decided_at="2026-01-01T00:00:00+00:00",
            words={"keywords": ["discord"], "weak": [], "paired": [], "suppress": []},
            write_nothing=True,
        )
        res = runner.run_chapter(seg, dec, opts, scan=scan_res)
        assert res.status == "waiting"
        assert res.waiting_units == (runner.WaitingUnit(unit_kind="spot", spot_template=rep_key),)
        assert res.waiting_keys == (("template", rep_key),)
        assert res.proposal_count == 1
        assert all(k != "wording" for k, _ in res.waiting_keys)
        with db.transaction(conn):
            scan_store.save_scan(
                conn,
                scan_store.ScanRow(
                    chapter_id=cid,
                    series_id=sid,
                    series_key="S",
                    layout="pages",
                    content_digest="dig-sp",
                    segment_version=segment.SEGMENT_VERSION,
                    ocr_version=ocr.OCR_VERSION,
                    embedding_version=None,
                    scanned_at="2026-01-01T00:00:00+00:00",
                    questions=(),
                    document={
                        "aspects": None,
                        "waiting_units": [
                            [w.unit_kind, w.signature, w.wording, w.unit_height, w.spot_template]
                            for w in res.waiting_units
                        ],
                    },
                ),
            )
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        ctx = workflow.context(cfg, conn, "process")
        assert junk_stage.junk_decision_over(ctx, ch) is False, "spot must not wake on wording decision"

        with db.transaction(conn):
            act_id = decision_store.new_act(conn, "sp", "2026-01-01T00:01:00+00:00")
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="content",
                    determiner="human",
                    decided_at="2026-01-01T00:01:00+00:00",
                    keys=(decision_store.KeySpec("template", rep_key),),
                    found_by="spot",
                ),
                act_id=act_id,
            )
        assert junk_stage.junk_decision_over(ctx, ch) is True, "spot wakes on cluster representative decision"
