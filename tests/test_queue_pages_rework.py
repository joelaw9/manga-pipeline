"""Unit tests for `scripts/queue_pages_rework.py` and `scripts/verify_pages_rework_batch.py`."""

import io
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from manga_pipeline import archive, config, conversions, db, rework
from manga_pipeline.junk import decision_store, ocr
from scripts import queue_pages_rework, verify_pages_rework_batch

from tests.builders import add_series
from tests.builders import site_cfg as make_site_cfg
from tests.timing import budget


def _png_bytes(seed: int, w: int = 80, h: int = 120) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, "PNG")
    return buf.getvalue()


def _write_cbz(path: Path, pages: list[tuple[str, bytes]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    archive.write(path, pages)
    digest = archive.pages_digest(path)
    assert digest is not None
    return digest


def _set_layout(conn: db.Connection, series_id: int, layout: str = "pages") -> None:
    conn.execute(
        """INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, %s, 'computed')
           ON CONFLICT (series_id) DO UPDATE SET layout = EXCLUDED.layout""",
        (series_id, layout),
    )


def _insert_file(conn: db.Connection, cfg: config.Config, series_id: int, name: str, **overrides) -> tuple[int, Path]:
    local = config.abs_path(cfg["paths"]["library"]) / name
    _write_cbz(local, [("000.png", _png_bytes(1)), ("001.png", _png_bytes(2))])
    stored = config.to_stored(cfg, local)
    pending_path = overrides.get("pending_path")
    fid = db.one_row(
        conn,
        """INSERT INTO published_file (
               library_path, series_id, state, origin, original, previous,
               median_page_width, junk_dossier, pending_path, pending_staged, pending_step,
               source_name, identity
           ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
           RETURNING id""",
        (
            stored,
            series_id,
            overrides.get("state", "confirmed"),
            overrides.get("origin", "pipeline"),
            overrides.get("original"),
            overrides.get("previous"),
            overrides.get("median_page_width", 800),
            overrides.get("junk_dossier"),
            pending_path,
            "staged.cbz" if pending_path is not None else None,
            0 if pending_path is not None else None,
            f"src_{name}",
            json.dumps(["src", None, "", name, ""]),
        ),
    )[0]
    return int(fid), local


def _insert_dossier(
    conn: db.Connection,
    series_key: str,
    content_digest: str,
    decided_at: str,
    **opts,
) -> int:
    ops = opts.get("ops", [])
    doc = json.dumps({"edit": {"version": 1, "ops": ops}, "rounds": 1})
    did = db.one_row(
        conn,
        """INSERT INTO dossier (
               series_key, content_digest, decided_at, rounds, units, proposals,
               natures, resolutions, segment_version, document
           ) VALUES (%s, %s, %s, 1, 1, 0, '{}', '{}', 4, %s::jsonb)
           RETURNING id""",
        (series_key, content_digest, decided_at, doc),
    )[0]
    if opts.get("with_cj_kept", False):
        conn.execute(
            """INSERT INTO judged_unit (
                   dossier_id, unit_no, series_key, key_kind, key_value, nature, determiner, resolution
               ) VALUES (%s, 0, %s, 'signature', '123456789abcdef0|1.0', 'contains junk', 'human', 'kept')""",
            (did, series_key),
        )
    return int(did)


@budget(load="pure")
def test_parse_since_normalizes_utc_and_rejects_naive_or_invalid():
    """parse_since normalizes Z and offsets to db.now UTC format and rejects naive or malformed input."""
    assert queue_pages_rework.parse_since("2026-12-27T12:00:00Z") == "2026-12-27T12:00:00+00:00"
    assert queue_pages_rework.parse_since("2026-12-27T20:00:00+10:00") == "2026-12-27T10:00:00+00:00"
    with pytest.raises(ValueError, match="timezone"):
        queue_pages_rework.parse_since("2026-12-27T12:00:00")
    with pytest.raises(ValueError, match="valid ISO"):
        queue_pages_rework.parse_since("z")


@budget(load="fs")
def test_load_target_spec_accepts_both_formats_and_rejects_bad_inputs(tmp_path: Path):
    """load_target_spec parses file-id lists and series_widths buckets and fails fast on invalid input."""
    list_path = tmp_path / "files.json"
    list_path.write_text(json.dumps([{"file_id": 10}, {"file_id": 20}, {"file_id": 10}]), encoding="utf-8")
    assert queue_pages_rework.load_target_spec(series_ids=None, files_json=list_path) == queue_pages_rework.TargetSpec(
        (10, 20), None, None
    )

    sw_path = tmp_path / "sw.json"
    sw_path.write_text(json.dumps({"series_widths": {"7": [800, 1200]}}), encoding="utf-8")
    assert queue_pages_rework.load_target_spec(series_ids=None, files_json=sw_path) == queue_pages_rework.TargetSpec(
        None, {7: frozenset({800, 1200})}, None
    )

    with pytest.raises(ValueError, match="exactly one"):
        queue_pages_rework.load_target_spec(series_ids=[1], files_json=list_path)

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps([{"file_id": True}]), encoding="utf-8")
    with pytest.raises(ValueError, match="integer"):
        queue_pages_rework.load_target_spec(series_ids=None, files_json=bad_path)

    wrong_shape = tmp_path / "shape.json"
    wrong_shape.write_text(json.dumps({"other": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="file_id"):
        queue_pages_rework.load_target_spec(series_ids=None, files_json=wrong_shape)


@budget(load="db")
def test_select_candidates_filters_scope_layout_busy_since_rework_only_and_widths(tmp_path: Path):
    """select_candidates enforces pages layout, export eligibility, rework-only --since, and width/NULL/CJ rules."""
    site_cfg = make_site_cfg(tmp_path)
    since = "2026-12-27T12:00:00Z"
    with closing(db.connect(site_cfg)) as conn:
        sid = add_series(conn, "Alpha", kavita_library_id=site_cfg["kavita"]["library_id"])
        sid_strip = add_series(conn, "StripSeries", kavita_library_id=site_cfg["kavita"]["library_id"])
        sid_bad_lib = add_series(conn, "Beta", kavita_library_id=site_cfg["kavita"]["library_id"] + 99)
        sid_bad_status = add_series(
            conn, "Gamma", kavita_library_id=site_cfg["kavita"]["library_id"], status="needs_human"
        )
        for s_id, lay in ((sid, "pages"), (sid_strip, "strip"), (sid_bad_lib, "pages"), (sid_bad_status, "pages")):
            _set_layout(conn, s_id, lay)

        d_old = _insert_dossier(conn, "alpha", "d1", "2026-12-20T00:00:00+00:00")
        d_new = _insert_dossier(conn, "alpha", "d2", "2026-12-27T12:00:00+00:00")  # exact equality at +00:00 vs Z
        d_cj = _insert_dossier(conn, "alpha", "d3", "2026-12-20T00:00:00+00:00", with_cj_kept=True)

        f_match, _ = _insert_file(conn, site_cfg, sid, "match.cbz", median_page_width=812, junk_dossier=d_old)
        f_null_w, _ = _insert_file(conn, site_cfg, sid, "nullw.cbz", median_page_width=None, junk_dossier=d_old)
        f_cj, _ = _insert_file(conn, site_cfg, sid, "cj.cbz", median_page_width=1400, junk_dossier=d_cj)
        _insert_file(conn, site_cfg, sid, "wrongw.cbz", median_page_width=1400, junk_dossier=d_old)
        _insert_file(conn, site_cfg, sid, "lib.cbz", origin="library", median_page_width=800)
        _insert_file(conn, site_cfg, sid, "unconf.cbz", state="unconfirmed", median_page_width=800)
        _insert_file(conn, site_cfg, sid, "busy.cbz", median_page_width=800, pending_path="p.cbz")
        _insert_file(conn, site_cfg, sid, "done_since.cbz", median_page_width=800, junk_dossier=d_new)

        # Metadata rewrite (content_digest IS NULL) since --since must NOT suppress the file.
        f_meta_rw, _ = _insert_file(conn, site_cfg, sid, "meta_rw.cbz", median_page_width=800)
        conn.execute(
            """INSERT INTO chapter (
                   series_id, identity, stage, status, kind, published_file_id,
                   content_digest, discovered_at, updated_at
               ) VALUES (%s, '["s",null,"","8",""]', 'comicinfo', 'done', 'rewrite', %s,
                         NULL, '2026-12-27T14:00:00+00:00', '2026-12-27T14:00:00+00:00')""",
            (sid, f_meta_rw),
        )
        # Rework chapter (content_digest IS NOT NULL) since --since MUST suppress the file.
        f_ch_since, _ = _insert_file(conn, site_cfg, sid, "ch_since.cbz", median_page_width=800)
        conn.execute(
            """INSERT INTO chapter (
                   series_id, identity, stage, status, kind, published_file_id,
                   content_digest, discovered_at, updated_at
               ) VALUES (%s, '["s",null,"","9",""]', 'junk', 'done', 'rewrite', %s,
                         'abc', '2026-12-27T14:00:00+00:00', '2026-12-27T14:00:00+00:00')""",
            (sid, f_ch_since),
        )
        _insert_file(conn, site_cfg, sid_strip, "strip.cbz", median_page_width=800)
        _insert_file(conn, site_cfg, sid_bad_lib, "badlib.cbz", median_page_width=800)
        _insert_file(conn, site_cfg, sid_bad_status, "badstat.cbz", median_page_width=800)

        sw_path = tmp_path / "sw.json"
        sw_path.write_text(
            json.dumps(
                {
                    "series_widths": {
                        str(sid): [800],
                        str(sid_strip): [800],
                        str(sid_bad_lib): [800],
                        str(sid_bad_status): [800],
                    }
                }
            ),
            encoding="utf-8",
        )
        spec = queue_pages_rework.load_target_spec(series_ids=None, files_json=sw_path)
        got = [int(r["id"]) for r in queue_pages_rework.select_candidates(conn, site_cfg, spec, since)]
        assert got == [f_match, f_null_w, f_cj, f_meta_rw]


@budget(load="db")
def test_queue_candidates_routes_rebuild_vs_rework_cap_and_dry_run(tmp_path: Path, monkeypatch):
    """queue_candidates routes on-disk originals to rebuild_for_reach, else rework.queue, respecting cap/dry-run."""
    site_cfg = make_site_cfg(tmp_path)
    with closing(db.connect(site_cfg)) as conn:
        sid = add_series(conn, "RouteSeries", kavita_library_id=site_cfg["kavita"]["library_id"])
        _set_layout(conn, sid, "pages")
        orig_local = config.abs_path(site_cfg["paths"]["retention"]) / "orig.cbz"
        _write_cbz(orig_local, [("000.png", _png_bytes(10)), ("001.png", _png_bytes(11))])
        f_reb, _ = _insert_file(conn, site_cfg, sid, "reb.cbz", original=config.to_stored(site_cfg, orig_local))
        f_rew, _ = _insert_file(conn, site_cfg, sid, "rew.cbz", original=None)
        f_cap, _ = _insert_file(conn, site_cfg, sid, "cap.cbz", original=None)
        rows = queue_pages_rework.select_candidates(
            conn, site_cfg, queue_pages_rework.TargetSpec((f_reb, f_rew, f_cap), None, None), "2026-12-27T00:00:00Z"
        )

        rebuilt_ids: list[int] = []
        reworked_ids: list[int] = []

        def fake_rebuild(_cfg, _conn, fid, _opts):
            rebuilt_ids.append(fid)
            return "queued", ""

        def fake_rework(_cfg, _conn, fids, _opts=None):
            reworked_ids.extend(fids)
            return [999] if len(reworked_ids) == 1 else []

        monkeypatch.setattr(conversions, "rebuild_for_reach", fake_rebuild)
        monkeypatch.setattr(rework, "queue", fake_rework)

        dry = queue_pages_rework.queue_candidates(site_cfg, conn, rows, 5, dry_run=True)
        assert dry == (1, 2, 0)
        assert rebuilt_ids == []
        assert reworked_ids == []

        got = queue_pages_rework.queue_candidates(site_cfg, conn, rows, 5, dry_run=False)
        assert rebuilt_ids == [f_reb]
        assert reworked_ids == [f_rew, f_cap]
        assert got == (1, 1, 1)


@budget(load="db")
def test_verify_load_batch_rows_includes_cleared_cj_outside_width_bucket(tmp_path: Path):
    """Under series_widths, verify includes newly reworked dossiers even after their CJ kept flag cleared."""
    site_cfg = make_site_cfg(tmp_path)
    with closing(db.connect(site_cfg)) as conn:
        sid = add_series(conn, "CJVerify", kavita_library_id=site_cfg["kavita"]["library_id"])
        _set_layout(conn, sid, "pages")
        d_cleared = _insert_dossier(conn, "cjv", "dig1", "2026-12-27T15:00:00+00:00")
        f_cj_cleared, _ = _insert_file(conn, site_cfg, sid, "cj.cbz", median_page_width=1400, junk_dossier=d_cleared)
        spec = queue_pages_rework.TargetSpec(None, {sid: frozenset({800})}, None)
        batch_rows, new_rows = verify_pages_rework_batch.load_batch_rows(conn, site_cfg, spec, "2026-12-27T14:00:00Z")
        assert [int(r["id"]) for r in batch_rows] == [f_cj_cleared]
        assert [int(r["id"]) for r in new_rows] == [f_cj_cleared]


@budget(load="db")
def test_verify_main_exits_nonzero_on_digest_mismatch_and_check_b_handles_edges(tmp_path: Path, monkeypatch):
    """Verify main() exits 1 on Check A digest mismatch; Check B handles cover-only, missing, and glued CBZs."""
    site_cfg = make_site_cfg(tmp_path)
    with closing(db.connect(site_cfg)) as conn:
        sid = add_series(conn, "VerifySeries", kavita_library_id=site_cfg["kavita"]["library_id"])
        _set_layout(conn, sid, "pages")
        prev_local = config.abs_path(site_cfg["paths"]["retention"]) / "prev.cbz"
        orig_local = config.abs_path(site_cfg["paths"]["retention"]) / "orig.cbz"
        _write_cbz(prev_local, [("000.png", _png_bytes(20)), ("001.png", _png_bytes(21))])
        orig_digest = _write_cbz(orig_local, [("000.png", _png_bytes(30)), ("001.png", _png_bytes(31))])

        ops: list[dict[str, object]] = [
            {"op": "remove_rows", "page": 0, "rows": [10, 40], "cause": {"kind": "unit"}},
            {"op": "remove_page", "page": 1, "cause": {"kind": "unit"}},
        ]
        d_ok = _insert_dossier(conn, "v", orig_digest, "2026-12-27T15:00:00+00:00", ops=ops)
        d_bad = _insert_dossier(conn, "v", "deadbeef" * 8, "2026-12-27T15:00:00+00:00", ops=ops)

        _insert_file(
            conn,
            site_cfg,
            sid,
            "ok.cbz",
            previous=config.to_stored(site_cfg, prev_local),
            original=config.to_stored(site_cfg, orig_local),
            junk_dossier=d_ok,
        )
        _insert_file(
            conn,
            site_cfg,
            sid,
            "bad.cbz",
            previous=config.to_stored(site_cfg, prev_local),
            original=config.to_stored(site_cfg, orig_local),
            junk_dossier=d_bad,
        )
        spec = queue_pages_rework.TargetSpec(None, None, (sid,))
        _, new_rows = verify_pages_rework_batch.load_batch_rows(conn, site_cfg, spec, "2026-12-27T14:00:00Z")
        rendered, errs = verify_pages_rework_batch.check_a_removed_sheets(site_cfg, new_rows, tmp_path / "sheets")
        assert len(rendered) == 2
        assert len(errs) == 1
        assert "deadbeef" in errs[0]

        # Write a cover-only CBZ, a missing file row, and a glued-card CBZ for Check B.
        f_cover, cover_path = _insert_file(conn, site_cfg, sid, "cover.cbz")
        _write_cbz(cover_path, [("cover.png", _png_bytes(40))])
        f_missing, missing_path = _insert_file(conn, site_cfg, sid, "missing.cbz")
        missing_path.unlink()
        f_glued, glued_path = _insert_file(conn, site_cfg, sid, "glued.cbz")
        rng = np.random.default_rng(7)
        arr = rng.integers(40, 200, size=(800, 500, 3), dtype=np.uint8)
        arr[160:180] = 255
        buf = io.BytesIO()
        Image.fromarray(arr, "RGB").save(buf, "PNG")
        _write_cbz(glued_path, [("000.png", buf.getvalue())])

        monkeypatch.setattr(ocr, "primary_lines", lambda _im, _d, _m: [(40, 80, "JOIN OUR DISCORD"), (350, 390, "Hi")])
        monkeypatch.setattr(ocr, "lines", lambda _im, _d: [])
        dec_idx = decision_store.index(conn)
        cb_rows = verify_pages_rework_batch.load_batch_rows(
            conn,
            site_cfg,
            queue_pages_rework.TargetSpec((f_cover, f_missing, f_glued), None, None),
            "2026-12-27T14:00:00Z",
        )[0]
        findings, cb_errs = verify_pages_rework_batch.check_b_remaining_cards(site_cfg, cb_rows, dec_idx)
        assert any(f["file_id"] == f_glued for f in findings)
        assert not any(f["file_id"] == f_cover for f in findings)
        assert len(cb_errs) == 1
        assert f"file {f_missing}" in cb_errs[0]

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(site_cfg), encoding="utf-8")
    out_dir = tmp_path / "out"
    exit_code = verify_pages_rework_batch.main(
        ["--config", str(cfg_path), "--since", "2026-12-27T14:00:00Z", "--series", str(sid), "--out", str(out_dir)]
    )
    assert exit_code == 1
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["check_a_errors"]) == 1
    assert len(summary["check_b_errors"]) == 1

    # Future --since yields 0 new dossiers -> exits 1 rather than silently passing.
    empty_out = tmp_path / "empty_out"
    assert (
        verify_pages_rework_batch.main(
            [
                "--config",
                str(cfg_path),
                "--since",
                "2099-01-01T00:00:00Z",
                "--series",
                str(sid),
                "--out",
                str(empty_out),
            ]
        )
        == 1
    )
