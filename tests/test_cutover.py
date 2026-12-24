"""Exhaustive tests for Phase 8b cutover, rollback, ml_embeddings decided_roots, and sample_published."""

import json
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import yaml
from PIL import Image

from manga_pipeline import config, db, pause, workflow
from manga_pipeline.convert import plan
from manga_pipeline.junk import decision_store, ml_embeddings, ml_scorer
from scripts import cutover, junk_journal, rollback, sample_published

from tests.builders import AT, adopted, one, running, series_of
from tests.timing import budget

SIG_1 = "0f0f0f0f0f0f0f0f|0.7"
SIG_2 = "f0f0f0f0f0f0f0f0|0.7"
SIG_3 = "aaaa5555aaaa5555|0.7"


def _add_series_with_folder(conn: db.Connection, cfg: config.Config, name: str = "Cutover Series") -> int:
    sid = series_of(conn, name, "strip")
    lib_dir = config.abs_path(cfg["paths"]["library"]) / name
    lib_dir.mkdir(parents=True, exist_ok=True)
    with db.transaction(conn):
        conn.execute("UPDATE series SET folder = %s WHERE id = %s", (config.to_stored(cfg, lib_dir), sid))
    return sid


class _ChapterSpec(NamedTuple):
    stage: str = "junk"
    status: str = "ready"
    waiting_on: str | None = None
    wait_data: str | None = None
    kind: str = "download"
    last_error: str | None = None
    published_file_id: int | None = None
    took_file: bool = False
    staged_path: str | None = None
    staged_size: int | None = None
    library_path: str | None = None
    download_path: str | None = None
    notes: str | None = None
    content_digest: str | None = "digest-x"
    discovered_at: str = AT
    join_parts: list[int] | None = None


class _PfSpec(NamedTuple):
    origin: str = "pipeline"
    state: str = "confirmed"
    pending_path: str | None = None
    previous_values: str | None = None
    junk_dossier: int | None = None
    junk_chapter: int | None = None
    junk: float | None = 0.05
    pages_in: int | None = 20
    pages_out: int | None = 18
    indexed_since: str | None = None


def _insert_chapter(
    conn: db.Connection,
    cfg: config.Config,
    sid: int,
    num: str,
    spec: _ChapterSpec | None = None,
) -> int:
    s = spec or _ChapterSpec()
    dl_path = s.download_path
    if dl_path is None and s.kind == "download":
        dl = config.abs_path(cfg["paths"]["downloads"]) / f"ch_{num}.cbz"
        dl.parent.mkdir(parents=True, exist_ok=True)
        dl.write_bytes(b"cbz")
        dl_path = config.to_stored(cfg, dl)
    with db.transaction(conn):
        return int(
            db.one_row(
                conn,
                """INSERT INTO chapter (
                    series_id, kind, identity, number, stage, status, waiting_on, wait_data,
                    last_error, published_file_id, took_file, staged_path, staged_size,
                    library_path, download_path, notes, content_digest, discovered_at, updated_at,
                    join_parts, attempts, claimed_by
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s
                ) RETURNING id""",
                (
                    sid,
                    s.kind,
                    json.dumps(["src", None, None, num, ""]),
                    float(num),
                    s.stage,
                    s.status,
                    s.waiting_on,
                    s.wait_data,
                    s.last_error,
                    s.published_file_id,
                    s.took_file,
                    s.staged_path,
                    s.staged_size,
                    s.library_path,
                    dl_path,
                    s.notes,
                    s.content_digest,
                    s.discovered_at,
                    s.discovered_at,
                    s.join_parts,
                    2 if s.status == "ready" and s.stage == "junk" else 0,
                    "proc@old" if s.status == "claimed" else None,
                ),
            )[0]
        )


def _insert_pf(
    conn: db.Connection,
    cfg: config.Config,
    sid: int,
    name: str,
    spec: _PfSpec | None = None,
) -> int:
    s = spec or _PfSpec()
    lib = config.abs_path(cfg["paths"]["library"]) / name
    lib.parent.mkdir(parents=True, exist_ok=True)
    lib.write_bytes(b"lib-cbz")
    with db.transaction(conn):
        return int(
            db.one_row(
                conn,
                """INSERT INTO published_file (
                    series_id, identity, library_path, size, state, origin,
                    pending_path, previous_values, junk_dossier, junk_chapter,
                    junk, pages_in, pages_out, indexed_since, comicinfo_number
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, '1')
                RETURNING id""",
                (
                    sid,
                    json.dumps(["src", None, None, "1", ""]),
                    config.to_stored(cfg, lib),
                    7,
                    s.state,
                    s.origin,
                    s.pending_path,
                    s.previous_values,
                    s.junk_dossier,
                    s.junk_chapter,
                    s.junk,
                    s.pages_in,
                    s.pages_out,
                    s.indexed_since,
                ),
            )[0]
        )


def _write_cfg_yaml(tmp_path: Path, cfg: config.Config) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


@budget(load="db")
def test_classify_junk_hold_three_way(tmp_path: Path) -> None:
    cfg = adopted(tmp_path)
    ov_dir = str(config.abs_path(cfg["paths"]["naming_overrides"]))
    for msg in (
        f"x {workflow.COPY_HELD}file.cbz",
        "chapter take chose the published a.cbz (file 1)",
        "the series has 2 published files of this chapter: a.cbz, b.cbz",
        "a better copy of the published a.cbz cannot replace it",
        "the series' volume basis is its override file, and it has none",
        "a.yaml: volume 'x' is not a whole number",
        f"{ov_dir}/foo.yaml: bad yaml",
        "overrides layout must be 'strip' or 'pages'",
    ):
        assert cutover.classify_junk_hold(cfg, msg) == "non_junk", msg

    for msg in (
        "junk candidate 1 (block): Claude was unsure",
        "junk question 42 unsure",
        "junk offer cannot apply: page 1",
        "junk removal would leave 0 rows of 100 px",
        "junk decision 12's card grows past its segment",
        "junk stage failed",
        "RapidOCR returned NUL byte on unit 3",
        "propose failed to converge within 5 rounds",
        "OCR text of strip rows 0-100 holds a NUL character",
        plan.DROPS_EVERY_PAGE,
    ):
        assert cutover.classify_junk_hold(cfg, msg) == "junk", msg

    for msg in (None, "", "unexpected cosmic ray error"):
        with pytest.raises(cutover.UnknownHoldError):
            cutover.classify_junk_hold(cfg, msg)


@budget(load="db")
def test_cutover_preconditions_and_exclusive_lock(tmp_path: Path) -> None:
    cfg = adopted(tmp_path)
    cfg_path = _write_cfg_yaml(tmp_path, cfg)
    snap_path = tmp_path / "snap.json"
    journal_path = tmp_path / "journal.json"
    dec_src = tmp_path / "dec_src"
    dec_src.mkdir()
    junk_journal.write_journal(journal_path, {"version": 1, "baseline_at": "2026-12-20T00:00:00Z", "entries": []})
    assert cutover.main(["snapshot", "--config", str(cfg_path), "--out", str(snap_path)]) == 0
    base_args = [
        "run",
        "--config",
        str(cfg_path),
        "--snapshot",
        str(snap_path),
        "--journal",
        str(journal_path),
        "--decided-src",
        str(dec_src),
        "--skip-embeddings",
    ]

    with closing(db.connect(cfg)) as conn:
        sid = _add_series_with_folder(conn, cfg)
        # 1. Unpaused refused.
        assert cutover.main(base_args) == 2

        pause.set_pause(conn)
        # 2. Exclusive lock held by another session refused.
        with running(cfg, "intake"):
            assert cutover.main(base_args) == 2

        # 3. rolled_back_at refused.
        with db.transaction(conn):
            workflow.set_meta(conn, cutover.ROLLED_BACK_META, AT)
        assert cutover.main(base_args) == 2
        with db.transaction(conn):
            conn.execute("DELETE FROM meta WHERE key = %s", (cutover.ROLLED_BACK_META,))

        # 4. Claimed chapter refused.
        cid = _insert_chapter(conn, cfg, sid, "1", _ChapterSpec(status="claimed"))
        assert cutover.main(base_args) == 2
        with db.transaction(conn):
            conn.execute("DELETE FROM chapter WHERE id = %s", (cid,))

        # 5. Open rewrite chapter refused.
        rw_id = _insert_chapter(conn, cfg, sid, "2", _ChapterSpec(kind="rewrite", stage="comicinfo"))
        assert cutover.main(base_args) == 2
        with db.transaction(conn):
            conn.execute("DELETE FROM chapter WHERE id = %s", (rw_id,))

        # 6. pending_path refused.
        pf_id = _insert_pf(conn, cfg, sid, "S/p.cbz")
        with db.transaction(conn):
            conn.execute(
                "UPDATE published_file SET pending_path = 'library/S/p2.cbz', "
                "pending_staged = 'staging/p2.cbz', pending_step = 0 WHERE id = %s",
                (pf_id,),
            )
        assert cutover.main(base_args) == 2
        with db.transaction(conn):
            conn.execute(
                "UPDATE published_file SET pending_path = NULL, pending_staged = NULL, pending_step = NULL "
                "WHERE id = %s",
                (pf_id,),
            )

        # 7. Snapshot drift refused.
        with db.transaction(conn):
            conn.execute("INSERT INTO junk_act (command, at) VALUES ('manual', %s)", (AT,))
        assert cutover.main(base_args) == 2
        assert cutover.main(["snapshot", "--config", str(cfg_path), "--out", str(snap_path)]) == 0

        # 8. Missing staged file at publish refused.
        pub_id = _insert_chapter(
            conn,
            cfg,
            sid,
            "3",
            _ChapterSpec(
                stage="publish",
                status="ready",
                staged_path="staging/missing.cbz",
                staged_size=10,
                library_path="library/Cutover Series/ch3.cbz",
            ),
        )
        assert cutover.main(base_args) == 2
        with db.transaction(conn):
            conn.execute("DELETE FROM chapter WHERE id = %s", (pub_id,))

        # 9. Unknown junk/needs_human refused.
        unk_id = _insert_chapter(
            conn, cfg, sid, "4", _ChapterSpec(stage="junk", status="needs_human", last_error="mystery boom")
        )
        assert cutover.main(base_args) == 2
        with db.transaction(conn):
            conn.execute("DELETE FROM chapter WHERE id = %s", (unk_id,))

        # 10. Clean dry-run exits 0 and writes no meta.
        assert cutover.main([*base_args, "--dry-run"]) == 0
        assert workflow.get_meta(conn, cutover.CUTOVER_META) is None


def _seed_inflight_matrix(conn: db.Connection, cfg: config.Config, sid: int) -> dict[str, int]:
    pf_obj = _insert_pf(
        conn,
        cfg,
        sid,
        "Cutover Series/ch1.cbz",
        _PfSpec(junk_chapter=99, previous_values='{"before": {"junk_chapter": 88}}'),
    )
    pf_null = _insert_pf(conn, cfg, sid, "Cutover Series/ch2.cbz", _PfSpec(previous_values='{"before": null}'))
    pf_adopted = _insert_pf(conn, cfg, sid, "Cutover Series/ch3.cbz", _PfSpec(origin="library"))
    pf_take = _insert_pf(conn, cfg, sid, "Cutover Series/ch4.cbz")

    staged_file = config.abs_path(cfg["paths"]["staging"]) / "ch10.cbz"
    staged_file.parent.mkdir(parents=True, exist_ok=True)
    staged_file.write_bytes(b"staged-data")
    moved_file = config.abs_path(cfg["paths"]["library"]) / "Cutover Series" / "ch11.cbz"
    moved_file.write_bytes(b"moved-123")

    c_take = _insert_chapter(
        conn, cfg, sid, "9", _ChapterSpec(stage="convert", published_file_id=pf_take, took_file=True)
    )
    with db.transaction(conn):
        conn.execute(
            "INSERT INTO volume_cover (chapter_id, path, sha256, volume) VALUES (%s, 'p', 'd', '1')",
            (c_take,),
        )
    return {
        "pf_obj": pf_obj,
        "pf_null": pf_null,
        "pf_adopted": pf_adopted,
        "c_open_copy": _insert_chapter(
            conn, cfg, sid, "5", _ChapterSpec(stage="junk", status="waiting", waiting_on="open_copy")
        ),
        "c_non_junk": _insert_chapter(
            conn,
            cfg,
            sid,
            "6",
            _ChapterSpec(stage="junk", status="needs_human", last_error=f"x {workflow.COPY_HELD}ch1"),
        ),
        "c_junk_hold": _insert_chapter(
            conn, cfg, sid, "7", _ChapterSpec(stage="junk", status="needs_human", last_error="junk candidate 1: unsure")
        ),
        "c_junk_wait": _insert_chapter(
            conn,
            cfg,
            sid,
            "8",
            _ChapterSpec(
                stage="junk",
                status="waiting",
                waiting_on="junk_decision",
                notes=json.dumps(["a numbered notice title kept as a chapter", "convert:old note"]),
            ),
        ),
        "c_take": c_take,
        "c_adopted": _insert_chapter(
            conn, cfg, sid, "10", _ChapterSpec(stage="convert", published_file_id=pf_adopted, took_file=False)
        ),
        "c_pub_rewind": _insert_chapter(
            conn,
            cfg,
            sid,
            "11",
            _ChapterSpec(
                stage="publish",
                staged_path=config.to_stored(cfg, staged_file),
                staged_size=11,
                library_path="library/Cutover Series/ch10.cbz",
            ),
        ),
        "c_pub_moved": _insert_chapter(
            conn,
            cfg,
            sid,
            "12",
            _ChapterSpec(
                stage="publish",
                staged_path="staging/already-moved.cbz",
                staged_size=9,
                library_path=config.to_stored(cfg, moved_file),
            ),
        ),
        "c_confirm": _insert_chapter(conn, cfg, sid, "13", _ChapterSpec(stage="confirm")),
    }


def _assert_cutover_inflight_state(conn: db.Connection, cfg: config.Config, ids: dict[str, int]) -> None:
    assert one(conn, "SELECT previous_values FROM published_file WHERE id = %s", (ids["pf_obj"],)) == {
        "before": {"junk_chapter": 88, "junk_dossier": None}
    }
    assert one(conn, "SELECT previous_values FROM published_file WHERE id = %s", (ids["pf_null"],)) == {"before": None}
    assert one(conn, "SELECT status FROM chapter WHERE id = %s", (ids["c_open_copy"],)) == "waiting"
    assert one(conn, "SELECT status FROM chapter WHERE id = %s", (ids["c_non_junk"],)) == "needs_human"
    assert one(conn, "SELECT stage FROM chapter WHERE id = %s", (ids["c_pub_moved"],)) == "publish"
    assert one(conn, "SELECT stage FROM chapter WHERE id = %s", (ids["c_confirm"],)) == "confirm"
    for key in ("c_junk_hold", "c_junk_wait", "c_take", "c_adopted", "c_pub_rewind"):
        row = conn.execute("SELECT stage, status, attempts FROM chapter WHERE id = %s", (ids[key],)).fetchone()
        assert row is not None
        assert tuple(row) == ("junk", "ready", 0)
    assert json.loads(one(conn, "SELECT notes FROM chapter WHERE id = %s", (ids["c_junk_wait"],))) == [
        "a numbered notice title kept as a chapter"
    ]
    assert one(conn, "SELECT published_file_id FROM chapter WHERE id = %s", (ids["c_take"],)) is None
    assert one(conn, "SELECT took_file FROM chapter WHERE id = %s", (ids["c_take"],)) is False
    assert one(conn, "SELECT count(*) FROM volume_cover WHERE chapter_id = %s", (ids["c_take"],)) == 0
    assert one(conn, "SELECT published_file_id FROM chapter WHERE id = %s", (ids["c_adopted"],)) == ids["pf_adopted"]
    assert not (config.abs_path(cfg["paths"]["staging"]) / "ch10.cbz").exists()


@budget(5.0, load="db")
def test_cutover_end_to_end_previous_values_and_inflight_and_rollback(tmp_path: Path) -> None:
    cfg = adopted(tmp_path)
    cfg_path = _write_cfg_yaml(tmp_path, cfg)
    snap_path = tmp_path / "snap.json"
    journal_path = tmp_path / "journal.json"
    dec_src = tmp_path / "dec_src"
    dec_dst = tmp_path / "dec_dst"
    (dec_src / "q-1-1-1").mkdir(parents=True)
    (dec_src / "q-1-1-1" / "unit.png").write_bytes(b"img")
    (config.abs_path(cfg["paths"]["candidates"]) / "decided").mkdir(parents=True, exist_ok=True)
    junk_journal.write_journal(
        journal_path,
        {
            "version": 1,
            "baseline_at": "2026-12-20T00:00:00Z",
            "entries": [
                {
                    "op": "decide",
                    "series_key": "Cutover Series",
                    "nature": "junk",
                    "determiner": "claude",
                    "decided_at": "2026-12-21T01:00:00Z",
                    "images": "q-1-1-1",
                    "keys": [{"key_kind": "signature", "key_value": SIG_1, "unit_height": None}],
                }
            ],
        },
    )

    with closing(db.connect(cfg)) as conn:
        sid = _add_series_with_folder(conn, cfg)
        pause.set_pause(conn)
        ids = _seed_inflight_matrix(conn, cfg, sid)
        assert cutover.main(["snapshot", "--config", str(cfg_path), "--out", str(snap_path)]) == 0
        run_args = [
            "run",
            "--config",
            str(cfg_path),
            "--snapshot",
            str(snap_path),
            "--journal",
            str(journal_path),
            "--decided-src",
            str(dec_src),
            "--decided-dst",
            str(dec_dst),
            "--skip-embeddings",
        ]
        assert cutover.main(run_args) == 0
        cutover_at = workflow.get_meta(conn, cutover.CUTOVER_META)
        assert cutover_at is not None
        assert workflow.get_meta(conn, cutover.CONVERTED_META) is not None
        _assert_cutover_inflight_state(conn, cfg, ids)
        assert cutover.main(run_args) == 0
        assert workflow.get_meta(conn, cutover.CUTOVER_META) == cutover_at

        with db.transaction(conn):
            act_id = decision_store.new_act(conn, "junk decide", db.now(conn))
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="Cutover Series",
                    nature="content",
                    determiner="human",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("signature", SIG_2),),
                ),
                act_id=act_id,
            )
            workflow.set_meta(conn, "junk-resolve.last_start", cutover_at)
        rw_ch = _insert_chapter(
            conn,
            cfg,
            sid,
            "14",
            _ChapterSpec(
                kind="rewrite",
                stage="junk",
                status="waiting",
                waiting_on="junk_decision",
                published_file_id=ids["pf_obj"],
            ),
        )
        link_dir = config.abs_path(cfg["paths"]["staging"]) / workflow.LINK_FOLDER / str(ids["pf_null"])
        link_dir.mkdir(parents=True, exist_ok=True)
        link_file = link_dir / "ch2.cbz"
        link_file.write_bytes(b"link")
        rb_ch = _insert_chapter(
            conn,
            cfg,
            sid,
            "15",
            _ChapterSpec(
                kind="download",
                stage="junk",
                status="waiting",
                waiting_on="junk_decision",
                published_file_id=ids["pf_null"],
                download_path=config.to_stored(cfg, link_file),
                discovered_at=db.now(conn),
            ),
        )
        report_path = tmp_path / "rb-report.json"
        with running(cfg, "junk-resolve"):
            assert rollback.main(["--config", str(cfg_path), "--report-out", str(report_path)]) == 2
        assert rollback.main(["--config", str(cfg_path), "--report-out", str(report_path)]) == 0
        rb = json.loads(report_path.read_text(encoding="utf-8"))
        assert len(rb["window_decisions"]) == 1
        assert set(rb["dropped_ids"]) == {rw_ch, rb_ch}
        assert rb["retired_resolve_owner"] is True
        assert workflow.get_meta(conn, cutover.ROLLED_BACK_META) is not None
        assert workflow.get_meta(conn, "junk-resolve.last_start") is None
        assert not link_dir.exists()
        for dropped in (rw_ch, rb_ch):
            row = conn.execute(
                "SELECT status, waiting_on, last_error FROM chapter WHERE id = %s", (dropped,)
            ).fetchone()
            assert row is not None
            assert tuple(row) == ("done", None, "dropped: rollback")
        assert rollback.main(["--config", str(cfg_path)]) == 0


@budget(load="db")
def test_ml_embeddings_decided_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = adopted(tmp_path)
    cfg["junk"]["ml_model"] = "dummy-model"
    alt_root = tmp_path / "alt_decided"
    (alt_root / "q-9-1-1").mkdir(parents=True)
    Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8), "RGB").save(alt_root / "q-9-1-1" / "unit.png")

    monkeypatch.setattr(
        ml_scorer,
        "read_meta",
        lambda _c: ml_scorer.Meta(trained_at="2026-12-20T00:00:00Z", clip_sha256="sha-abc", error=None),
    )
    monkeypatch.setattr(
        ml_scorer,
        "embed_rgbs",
        lambda _c, rgbs, **_kw: [np.zeros(4, dtype=np.float32).tobytes() for _ in rgbs],
    )
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            act_id = decision_store.new_act(conn, "test", AT)
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="human",
                    decided_at=AT,
                    images="q-9-1-1",
                    keys=(decision_store.KeySpec("signature", SIG_3),),
                ),
                act_id=act_id,
            )
        inserted = ml_embeddings.sync_missing(
            cfg, conn, ml_embeddings.SyncOptions(threads=0, io_workers=1, decided_roots=(alt_root,))
        )
        assert inserted == 1
        assert one(conn, "SELECT count(*) FROM embedding WHERE images = 'q-9-1-1'") == 1

        with pytest.raises(ValueError, match="decided_roots"):
            ml_embeddings.sync_missing(cfg, conn, ml_embeddings.SyncOptions(decided_roots=()))


@budget(load="db")
def test_sample_published_deterministic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = adopted(tmp_path)
    cfg_path = _write_cfg_yaml(tmp_path, cfg)
    with closing(db.connect(cfg)) as conn:
        sid = _add_series_with_folder(conn, cfg, "Sample Series")
        _insert_pf(conn, cfg, sid, "Sample Series/a.cbz", _PfSpec(indexed_since="2026-12-22T00:00:00Z"))
        _insert_pf(conn, cfg, sid, "Sample Series/b.cbz", _PfSpec(indexed_since="2026-12-22T01:00:00Z"))
        _insert_pf(conn, cfg, sid, "Sample Series/old.cbz", _PfSpec(indexed_since="2026-12-01T00:00:00Z"))

    assert (
        sample_published.main(
            [
                "--config",
                str(cfg_path),
                "--since",
                "2026-12-21T00:00:00Z",
                "--count",
                "1",
                "--seed",
                "7",
            ]
        )
        == 0
    )
    out1 = capsys.readouterr().out
    assert "Sampled 1 of 2" in out1
    assert "Sample Series" in out1
    assert "old.cbz" not in out1

    assert (
        sample_published.main(
            [
                "--config",
                str(cfg_path),
                "--since",
                "2026-12-21T00:00:00Z",
                "--count",
                "1",
                "--seed",
                "7",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == out1

    # --until without --since must exclude timestamp-less confirmed files (NULL dossier and NULL indexed_since).
    with closing(db.connect(cfg)) as conn:
        sid = one(conn, "SELECT id FROM series WHERE name = 'Sample Series'")
        _insert_pf(conn, cfg, sid, "Sample Series/pre-cutover.cbz", _PfSpec(indexed_since=None))
    assert (
        sample_published.main(
            ["--config", str(cfg_path), "--until", "2026-12-26T00:00:00Z", "--count", "10", "--seed", "7"]
        )
        == 0
    )
    until_out = capsys.readouterr().out
    assert "pre-cutover.cbz" not in until_out
    assert "Sampled 3 of 3" in until_out


@budget(load="db")
def test_rollback_excludes_window_rebuild_at_publish_with_missing_staged(tmp_path: Path) -> None:
    cfg = adopted(tmp_path)
    cfg_path = _write_cfg_yaml(tmp_path, cfg)
    with closing(db.connect(cfg)) as conn:
        sid = _add_series_with_folder(conn, cfg)
        pause.set_pause(conn)
        pf_id = _insert_pf(conn, cfg, sid, "Cutover Series/rb.cbz")
        cutover_at = db.now(conn)
        with db.transaction(conn):
            workflow.set_meta(conn, cutover.CUTOVER_META, cutover_at)
        link_dir = config.abs_path(cfg["paths"]["staging"]) / workflow.LINK_FOLDER / str(pf_id)
        link_dir.mkdir(parents=True, exist_ok=True)
        link_file = link_dir / "rb.cbz"
        link_file.write_bytes(b"link")
        rb_id = _insert_chapter(
            conn,
            cfg,
            sid,
            "20",
            _ChapterSpec(
                kind="download",
                stage="publish",
                status="ready",
                published_file_id=pf_id,
                download_path=config.to_stored(cfg, link_file),
                staged_path="staging/missing-rebuild.cbz",
                staged_size=99,
                library_path="library/Cutover Series/rb.cbz",
                discovered_at=db.now(conn),
            ),
        )
        report_path = tmp_path / "rb-dry.json"
        assert rollback.main(["--config", str(cfg_path), "--dry-run", "--report-out", str(report_path)]) == 0
        dry = json.loads(report_path.read_text(encoding="utf-8"))
        assert dry["dropped_ids"] == [rb_id]
        assert dry["inflight_before"] == {}
        assert dry["rewound_ids"] == []
        assert rollback.main(["--config", str(cfg_path), "--report-out", str(report_path)]) == 0
        live = json.loads(report_path.read_text(encoding="utf-8"))
        assert live["dropped_ids"] == [rb_id]
        assert one(conn, "SELECT status FROM chapter WHERE id = %s", (rb_id,)) == "done"
