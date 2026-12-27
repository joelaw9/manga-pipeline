"""The report command (SPEC "CLI", R23): snapshot diffs, DB stats, convert flags, and CLI wiring."""

import json
from contextlib import closing
from pathlib import Path

import pytest

from manga_pipeline import cli, db, report, workflow
from manga_pipeline.junk import decision_store, dossier_store

from tests.builders import TILES, add_chapter, add_series, config_file, site_cfg
from tests.timing import budget


def _write_snapshot(
    path: Path,
    paused: str,
    files: list[dict[str, object]],
    summary_extra: dict[str, object],
    *,
    series: list[int] | None = None,
) -> Path:
    summary = {
        "rows_read": len(files),
        "files_read": sum(1 for f in files if f.get("bytes") is not None),
        "errors": {},
        "bytes": {},
        "formats": {},
        **summary_extra,
    }
    data = {"paused": paused, "series": series, "summary": summary, "files": files}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@budget(load="pure")
def test_fmt_bytes_units_and_sign():
    assert report.fmt_bytes(0) == "0 B"
    assert report.fmt_bytes(512) == "512 B"
    assert report.fmt_bytes(-512) == "-512 B"
    assert report.fmt_bytes(2048) == "2.00 KiB (2,048 B)"
    assert report.fmt_bytes(1024**2 * 3 // 2) == "1.50 MiB (1,572,864 B)"
    assert report.fmt_bytes(-(1024**3)) == "-1.00 GiB (-1,073,741,824 B)"


@budget(load="fs")
@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ("not json", "cannot read snapshot"),
        (json.dumps([]), "expected JSON object"),
        (json.dumps({"summary": {}, "files": []}), "paused"),
        (
            json.dumps(
                {
                    "paused": "2026-01-01T00:00:00Z",
                    "series": None,
                    "summary": {"rows_read": 0, "files_read": 0, "errors": {}, "bytes": {}, "formats": {}},
                    "files": "nope",
                }
            ),
            "files",
        ),
        (
            json.dumps(
                {
                    "paused": "2026-01-01T00:00:00Z",
                    "series": None,
                    "summary": {
                        "rows_read": 1,
                        "files_read": 1,
                        "errors": {},
                        "bytes": {"library": 10},
                        "formats": {"library": {"jpeg": [1]}},
                    },
                    "files": [],
                }
            ),
            "formats",
        ),
        (
            json.dumps(
                {
                    "paused": "2026-01-01T00:00:00Z",
                    "series": None,
                    "summary": {
                        "rows_read": True,
                        "files_read": 0,
                        "errors": {},
                        "bytes": {},
                        "formats": {},
                    },
                    "files": [],
                }
            ),
            "rows_read",
        ),
        # Duplicate file id
        (
            json.dumps(
                {
                    "paused": "2026-01-01T00:00:00Z",
                    "series": None,
                    "summary": {"rows_read": 2, "files_read": 2, "errors": {}, "bytes": {}, "formats": {}},
                    "files": [
                        {"id": 1, "origin": "library", "bytes": 10, "error": None},
                        {"id": 1, "origin": "library", "bytes": 20, "error": None},
                    ],
                }
            ),
            "duplicate",
        ),
        # Missing origin
        (
            json.dumps(
                {
                    "paused": "2026-01-01T00:00:00Z",
                    "series": None,
                    "summary": {"rows_read": 1, "files_read": 1, "errors": {}, "bytes": {}, "formats": {}},
                    "files": [{"id": 1, "origin": "", "bytes": 10, "error": None}],
                }
            ),
            "origin",
        ),
        # bytes=None with error=None
        (
            json.dumps(
                {
                    "paused": "2026-01-01T00:00:00Z",
                    "series": None,
                    "summary": {"rows_read": 1, "files_read": 0, "errors": {}, "bytes": {}, "formats": {}},
                    "files": [{"id": 1, "origin": "library", "bytes": None, "error": None}],
                }
            ),
            "bytes",
        ),
        # Negative bytes
        (
            json.dumps(
                {
                    "paused": "2026-01-01T00:00:00Z",
                    "series": None,
                    "summary": {"rows_read": 1, "files_read": 1, "errors": {}, "bytes": {}, "formats": {}},
                    "files": [{"id": 1, "origin": "library", "bytes": -5, "error": None}],
                }
            ),
            "bytes",
        ),
    ],
)
def test_load_snapshot_refuses_malformed_json(tmp_path, payload, match):
    p = tmp_path / "bad.json"
    p.write_text(payload, encoding="utf-8")
    with pytest.raises(workflow.Refused, match=match):
        report.load_snapshot(p)


@budget(load="fs")
def test_load_snapshot_refuses_missing_file(tmp_path):
    with pytest.raises(workflow.Refused, match="cannot read snapshot"):
        report.load_snapshot(tmp_path / "missing.json")


@budget(load="fs")
def test_snapshot_lines_single_and_diff_reconciles_exact_bytes(tmp_path):
    before_path = _write_snapshot(
        tmp_path / "before.json",
        "2026-01-01T00:00:00+00:00",
        [
            {"id": 1, "origin": "library", "bytes": 10_000_000, "error": None},
            {"id": 2, "origin": "library", "bytes": 5_000_000, "error": None},
            {"id": 3, "origin": "pipeline", "bytes": 2_000_000, "error": None},
            {"id": 5, "origin": "library", "bytes": None, "error": "missing"},
        ],
        {
            "bytes": {"library": 15_000_000, "pipeline": 2_000_000},
            "formats": {
                "library": {"jpeg": [100, 14_000_000], "png": [10, 1_000_000]},
                "pipeline": {"avif": [20, 2_000_000]},
            },
            "errors": {"missing": 1},
        },
    )
    after_path = _write_snapshot(
        tmp_path / "after.json",
        "2026-01-02T00:00:00+00:00",
        [
            {"id": 1, "origin": "pipeline", "bytes": 3_000_000, "error": None},
            {"id": 2, "origin": "pipeline", "bytes": 1_500_000, "error": None},
            {"id": 4, "origin": "pipeline", "bytes": 1_000_000, "error": None},
            {"id": 5, "origin": "pipeline", "bytes": 500_000, "error": None},
        ],
        {
            "bytes": {"pipeline": 6_000_000},
            "formats": {"pipeline": {"avif": [125, 6_000_000]}},
        },
    )

    before = report.load_snapshot(before_path)
    after = report.load_snapshot(after_path)

    single_before = "\n".join(report.snapshot_lines(before, None))
    assert "Snapshot (before, paused 2026-01-01T00:00:00+00:00):" in single_before
    assert "3 / 4 read" in single_before
    assert "errors: missing=1" in single_before
    assert "jpeg" in single_before

    single_after = "\n".join(report.snapshot_lines(None, after))
    assert "Snapshot (after, paused 2026-01-02T00:00:00+00:00):" in single_after

    diff = "\n".join(report.snapshot_lines(before, after))
    assert "total before:" in diff
    assert "17,000,000 B" in diff
    assert "3 / 4 files read" in diff
    assert "total after:" in diff
    assert "6,000,000 B" in diff
    assert "4 / 4 files read" in diff
    assert "net saved:" in diff
    assert "11,000,000 B" in diff
    assert "errors:       before (missing=1) -> after (none)" in diff
    # Matched readable ids {1, 2}: 15,000,000 -> 4,500,000, saved 10,500,000 (70.00%).
    assert "matched (2 files):" in diff
    assert "15,000,000 B" in diff
    assert "4,500,000 B" in diff
    assert "10,500,000 B" in diff
    assert "70.00%" in diff
    # File 5 existed in both (missing -> readable), so delta is only +1 (id 4) / -1 (id 3).
    assert "+1 added, -1 removed" in diff
    assert "readability changed: 0 became unreadable, 1 became readable" in diff
    assert "library" in diff
    assert "pipeline" in diff
    assert "jpeg" in diff
    assert "avif" in diff


@budget(load="fs")
def test_snapshot_diff_refuses_mismatched_series_scope_and_handles_negative_and_zero(tmp_path):
    full_path = _write_snapshot(
        tmp_path / "full.json",
        "2026-01-01T00:00:00+00:00",
        [],
        {},
        series=None,
    )
    scoped_path = _write_snapshot(
        tmp_path / "scoped.json",
        "2026-01-02T00:00:00+00:00",
        [{"id": 1, "origin": "pipeline", "bytes": 100, "error": None}],
        {"bytes": {"pipeline": 100}},
        series=[7],
    )
    full = report.load_snapshot(full_path)
    scoped = report.load_snapshot(scoped_path)
    assert "series=[7]" in "\n".join(report.snapshot_lines(scoped, None))
    with pytest.raises(workflow.Refused, match="different series scopes"):
        report.snapshot_lines(full, scoped)

    # Zero before and negative savings (after > before).
    bigger_path = _write_snapshot(
        tmp_path / "bigger.json",
        "2026-01-03T00:00:00+00:00",
        [{"id": 1, "origin": "pipeline", "bytes": 250, "error": None}],
        {"bytes": {"pipeline": 250}},
        series=[7],
    )
    bigger = report.load_snapshot(bigger_path)
    neg = "\n".join(report.snapshot_lines(scoped, bigger))
    assert "net saved:    -150 B (-150.00%)" in neg

    zero_diff = "\n".join(report.snapshot_lines(full, full))
    assert "net saved:    0 B (n/a)" in zero_diff


@budget(load="db")
def test_report_unbuilt_database_does_not_create_db(tmp_path):
    cfg = site_cfg(tmp_path, built=False)
    lines = report.run(cfg)
    assert any("no database" in line for line in lines)
    assert not db.built(cfg), "report must not create or migrate an unbuilt database"


@budget(load="db")
def test_report_empty_database_prints_none(tmp_path):
    cfg = site_cfg(tmp_path)
    out = "\n".join(report.run(cfg))
    assert "Published files (database):\n  none" in out
    assert "Conversions (done chapters):\n  none" in out
    assert "Junk dossiers (current published files):\n  none" in out
    assert "needs_human: none" in out
    assert "waiting:     none" in out
    assert "notes: none" in out


def _seed_report_db(conn: db.Connection) -> None:
    sid = add_series(conn, "Sample Series")
    c_done_1 = add_chapter(conn, sid, json.dumps([None, None, None, "1"]), stage="confirm", status="done")
    c_done_2 = add_chapter(conn, sid, json.dumps([None, None, None, "2"]), stage="confirm", status="done")
    c_dropped = add_chapter(conn, sid, json.dumps([None, None, None, "5"]), stage="publish", status="done")
    c_rewrite = add_chapter(conn, sid, json.dumps([None, None, None, "6"]), stage="confirm", status="done")
    c_human = add_chapter(conn, sid, json.dumps([None, None, None, "3"]), stage="junk", status="needs_human")
    add_chapter(
        conn,
        sid,
        json.dumps([None, None, None, "4"]),
        stage="junk",
        status="waiting",
        waiting_on="junk_decision",
    )
    res1 = json.dumps(
        {
            "bytes_in": 3_000_000,
            "bytes_out": 1_000_000,
            "route": "pages",
            "outcome": "converted",
            "avif_rejected": False,
            "cover_skipped": True,
            "reshape": False,
            "blanked": [1],
            "lifted": {"003.jpg": 2},
            "dropped": [2, 3],
        }
    )
    res2 = json.dumps(
        {
            "bytes_in": 2_000_000,
            "bytes_out": 1_800_000,
            "route": "strip",
            "outcome": "avif_rejected",
            "avif_rejected": True,
            "cover_skipped": False,
            "reshape": True,
            "blanked": [],
            "dropped": [],
        }
    )
    rewrite_res = json.dumps(
        {
            "cover": "volume/abc.jpg",
            "cover_skipped": True,
            "dropped_index": None,
            "inserted_index": 0,
            "cover_state": "cover:1",
        }
    )
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO published_file
            (series_id, library_path, identity, origin, state, size)
            VALUES (%s, 'library/s/c1.cbz', %s, 'pipeline', 'confirmed', 1000000),
                   (%s, 'library/s/c2.cbz', %s, 'bulk', 'confirmed', 4000000),
                   (%s, 'library/s/c3.cbz', %s, 'bulk', 'confirmed', NULL),
                   (%s, 'library/s/c4.cbz', %s, 'library', 'confirmed', NULL)""",
            (
                sid,
                json.dumps([None, None, None, "1"]),
                sid,
                json.dumps([None, None, None, "2"]),
                sid,
                json.dumps([None, None, None, "3"]),
                sid,
                json.dumps([None, None, None, "4"]),
            ),
        )
        conn.execute(
            "UPDATE chapter SET convert_result = %s, notes = %s WHERE id = %s",
            (res1, json.dumps(["convert: blanked 1 page", "validate: short chapter"]), c_done_1),
        )
        conn.execute("UPDATE chapter SET convert_result = %s WHERE id = %s", (res2, c_done_2))
        # Dropped post-convert download and cover-rewrite chapter must be excluded from conversion totals.
        conn.execute(
            "UPDATE chapter SET convert_result = %s, last_error = 'dropped by a person' WHERE id = %s",
            (res1, c_dropped),
        )
        conn.execute(
            "UPDATE chapter SET kind = 'rewrite', convert_result = %s WHERE id = %s",
            (rewrite_res, c_rewrite),
        )
        conn.execute(
            "UPDATE chapter SET notes = %s WHERE id = %s",
            (json.dumps(["convert: reshaped"]), c_human),
        )
        dec = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Sample Series",
                nature="junk",
                determiner="claude",
                decided_at="2026-12-01T00:00:00+00:00",
                keys=(decision_store.KeySpec("signature", f"{TILES[0]}|0.7"),),
            ),
        )
        assert dec.decision_id is not None
        d_cur = dossier_store.save_dossier(
            conn,
            dossier_store.DossierDraft(
                series_key="Sample Series",
                chapter_id=None,
                content_digest="rep-cur",
                decided_at="2026-12-01T00:00:00+00:00",
                rounds=1,
                units=2,
                proposals=2,
                natures={"junk": 2},
                resolutions={"removed": 1, "kept": 1},
                segment_version=1,
                ocr_version=None,
                document={"edit": {"version": 1, "ops": []}},
                judged_units=(
                    dossier_store.JudgedUnitDraft(
                        0, "signature", f"{TILES[0]}|0.7", "junk", "claude", dec.decision_id, None, "removed"
                    ),
                    dossier_store.JudgedUnitDraft(
                        1, "wording", "kept sample text", "junk", "ml", None, None, "kept", "no_safe_cut"
                    ),
                ),
            ),
        )
        # Orphaned dossier must be excluded from report counts.
        dossier_store.save_dossier(
            conn,
            dossier_store.DossierDraft(
                series_key="Sample Series",
                chapter_id=None,
                content_digest="rep-orphan",
                decided_at="2026-12-01T00:00:00+00:00",
                rounds=10,
                units=10,
                proposals=10,
                natures={"junk": 10},
                resolutions={"removed": 10},
                segment_version=1,
                ocr_version=None,
                document={"edit": {"version": 1, "ops": []}},
            ),
        )
        pf_id = db.one_row(
            conn,
            "UPDATE published_file SET junk_dossier = %s WHERE series_id = %s AND library_path = 'library/s/c1.cbz'"
            " RETURNING id",
            (d_cur, sid),
        )[0]
        conn.execute(
            "INSERT INTO reach (published_file_id, decision_id, listed_at) VALUES (%s, %s, %s)",
            (pf_id, dec.decision_id, "2026-12-01T00:00:00+00:00"),
        )


@budget(load="db")
def test_report_db_and_cli_end_to_end(tmp_path, capsys):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        _seed_report_db(conn)

    before_path = _write_snapshot(
        tmp_path / "b.json",
        "2026-01-01T00:00:00+00:00",
        [{"id": 1, "origin": "library", "bytes": 5_000_000, "error": None}],
        {"bytes": {"library": 5_000_000}, "formats": {"library": {"jpeg": [50, 5_000_000]}}},
    )
    after_path = _write_snapshot(
        tmp_path / "a.json",
        "2026-01-02T00:00:00+00:00",
        [{"id": 1, "origin": "pipeline", "bytes": 1_000_000, "error": None}],
        {"bytes": {"pipeline": 1_000_000}, "formats": {"pipeline": {"avif": [50, 1_000_000]}}},
    )
    cfg_path = config_file(tmp_path, cfg)

    rc = cli.main(["--config", str(cfg_path), "report", "--before", str(before_path), "--after", str(after_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Library snapshot comparison (" in out
    assert "Published files (database):" in out
    assert "(1 unsized)" in out
    assert "size unrecorded" in out
    assert "(2 unsized)" in out
    assert "Conversions (done chapters):" in out
    assert "Junk dossiers (current published files):" in out
    assert "dossiers: 1, units: 2, proposals: 2, rounds: 1" in out
    assert "natures by determiner: junk/claude=1, junk/ml=1" in out
    assert "resolutions: kept=1, removed=1" in out
    assert "kept notes: no_safe_cut=1" in out
    assert "worklist: 1 unattempted (1 total), reach: 1, open infill audits: 0" in out
    assert "chapters: 2" in out
    assert "5,000,000 B" in out
    assert "2,800,000 B" in out
    assert "2,200,000 B" in out
    assert "pages=1, strip=1" in out
    assert "avif_rejected=1, converted=1" in out
    assert "avif_rejected=1" in out
    assert "blanked=1" in out
    assert "lifted=1" in out
    assert "cover_skipped=1" in out
    assert "dropped_pages=2" in out
    assert "reshaped=1" in out
    assert "needs_human: junk=1" in out
    assert "waiting:     junk_decision=1" in out
    assert "convert: 2" in out
    assert "validate: 1" in out

    # Missing snapshot exits 2 (workflow.Refused).
    rc_bad = cli.main(["--config", str(cfg_path), "report", "--after", str(tmp_path / "nope.json")])
    assert rc_bad == 2
    assert "cannot read snapshot" in capsys.readouterr().err

    # --scheduled report is refused (exit 2).
    with pytest.raises(SystemExit) as exc:
        cli.main(["--config", str(cfg_path), "--scheduled", "report"])
    assert exc.value.code == 2


@budget(load="pure")
def test_report_command_table_is_read_only():
    cmd = cli.COMMANDS["report"]
    assert cmd.locks == ()
    assert cmd.idle is None
    assert cmd.builds is False
    assert cmd.automated is False
    assert cmd.checks == ()
    assert cmd.log is None


@budget(load="fs")
def test_load_snapshot_refuses_invalid_utf8(tmp_path):
    """Minor #12: load_snapshot converts UnicodeDecodeError to workflow.Refused."""
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\xff\xfe")
    with pytest.raises(workflow.Refused, match="cannot read snapshot"):
        report.load_snapshot(bad)
