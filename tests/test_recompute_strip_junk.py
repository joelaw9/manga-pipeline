"""Recomputing pipeline strip published_file.junk (scripts/recompute_strip_junk.py; SPEC "Library copies")."""

import json
from contextlib import closing
from pathlib import Path

import pytest

from manga_pipeline import db, images, page_store
from scripts import recompute_strip_junk

from tests.builders import add_chapter, add_series, config_file, one, running, site_cfg
from tests.timing import budget


def _pages(specs: list[tuple[str, int, int]]) -> list[images.MeasuredPage]:
    return [
        {
            "index": i,
            "name": name,
            "bytes": w * h // 8,
            "sha1": f"{i:040x}",
            "width": w,
            "height": h,
            "format": "jpg",
            "blank": False,
            "phash": f"{i:016x}",
            "junk_signature": None,
            "colour_class": "colour",
            "chroma": "420",
        }
        for i, (name, w, h) in enumerate(specs)
    ]


def _edit(removed_end: int) -> str:
    removed = [{"start": 0, "end": removed_end, "why": "credit"}] if removed_end else []
    return json.dumps(
        {
            "drop_pages": [],
            "bands": [],
            "join": [],
            "split": False,
            "split_pages": None,
            "strip_removed": removed,
            "blank": [],
        }
    )


def _add_strip_chapter(conn, series_id, specs, removed_end):
    cid = add_chapter(conn, series_id, '["", null, "", "1", ""]', stage="confirm", status="done")
    with db.transaction(conn):
        if specs:
            page_store.save(conn, cid, _pages(specs))
        if removed_end is not None:
            conn.execute(
                "INSERT INTO chapter_edit (chapter_id, edit) VALUES (%s, %s)",
                (cid, _edit(removed_end)),
            )
    return cid


def _fixture(tmp_path):
    """Build a DB with wrong/right/null/skipped pipeline strip rows plus pages, bulk, and adopted rows."""
    cfg = site_cfg(tmp_path)
    cfg_path = config_file(tmp_path, cfg)
    mixed = [("cover.jpg", 500, 800), ("001.jpg", 800, 1200), ("002.jpg", 1000, 1500), ("003.jpg", 1000, 1500)]
    uniform = [("001.jpg", 800, 1200), ("002.jpg", 800, 1200)]
    with closing(db.connect(cfg)) as conn:
        strip_sid = add_series(conn, "StripSeries")
        pages_sid = add_series(conn, "PagesSeries")
        with db.transaction(conn):
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'strip', 'computed'),"
                " (%s, 'pages', 'computed')",
                (strip_sid, pages_sid),
            )
        wrong_cid = _add_strip_chapter(conn, strip_sid, mixed, 100)
        right_cid = _add_strip_chapter(conn, strip_sid, uniform, 80)
        null_cid = _add_strip_chapter(conn, strip_sid, mixed, 200)
        no_edit_cid = _add_strip_chapter(conn, strip_sid, mixed, None)
        no_pages_cid = _add_strip_chapter(conn, strip_sid, [], 100)
        pages_cid = add_chapter(conn, pages_sid, '["", null, "", "1", ""]', stage="confirm", status="done")
        with db.transaction(conn):
            page_store.save(conn, pages_cid, _pages(mixed))
            conn.execute(
                "INSERT INTO chapter_edit (chapter_id, edit) VALUES (%s, %s)",
                (
                    pages_cid,
                    json.dumps(
                        {
                            "drop_pages": [1],
                            "bands": [],
                            "join": [],
                            "split": False,
                            "split_pages": None,
                            "strip_removed": [],
                            "blank": [],
                        }
                    ),
                ),
            )

        def add_file(series_id, path, junk, *, origin="pipeline", junk_chapter=None):
            with db.transaction(conn):
                return one(
                    conn,
                    """INSERT INTO published_file (library_path, series_id, identity, state, origin, junk, junk_chapter)
                    VALUES (%s, %s, '["", null, "", "1", ""]', 'confirmed', %s, %s, %s) RETURNING id""",
                    (path, series_id, origin, junk, junk_chapter),
                )

        ids = {
            "wrong": add_file(strip_sid, "library/StripSeries/Ch.1.cbz", 100 * 1000 / 900, junk_chapter=wrong_cid),
            "right": add_file(strip_sid, "library/StripSeries/Ch.2.cbz", 100.0, junk_chapter=right_cid),
            "null": add_file(strip_sid, "library/StripSeries/Ch.3.cbz", None, junk_chapter=null_cid),
            "pages": add_file(pages_sid, "library/PagesSeries/Ch.1.cbz", 5.0, junk_chapter=pages_cid),
            "bulk": add_file(strip_sid, "library/StripSeries/Ch.4.cbz", 333.0, origin="bulk", junk_chapter=wrong_cid),
            "adopted": add_file(
                strip_sid, "library/StripSeries/Ch.5.cbz", 444.0, origin="library", junk_chapter=wrong_cid
            ),
            "joined": add_file(strip_sid, "library/StripSeries/Ch.6.cbz", 555.0, junk_chapter=None),
            "no_edit": add_file(strip_sid, "library/StripSeries/Ch.7.cbz", 666.0, junk_chapter=no_edit_cid),
            "no_pages": add_file(strip_sid, "library/StripSeries/Ch.8.cbz", 777.0, junk_chapter=no_pages_cid),
        }
    return cfg, cfg_path, ids


def _junks(cfg, ids):
    with closing(db.connect(cfg)) as conn:
        rows = conn.execute("SELECT id, junk FROM published_file WHERE id = ANY(%s)", (list(ids.values()),)).fetchall()
    by_id = {r["id"]: r["junk"] for r in rows}
    return {name: by_id[fid] for name, fid in ids.items()}


@budget(load="db", seconds=3)
def test_recompute_updates_only_wrong_pipeline_strip_rows_is_idempotent_and_restores(tmp_path, capsys):
    """Changes only wrong pipeline strip rows, reports skipped rows, is idempotent, and restores old values."""
    cfg, cfg_path, ids = _fixture(tmp_path)
    before = _junks(cfg, ids)
    out1, out2 = tmp_path / "run1.json", tmp_path / "run2.json"

    assert recompute_strip_junk.main(["--out", str(out1), "--config", str(cfg_path)]) == 0, "first run succeeds"
    run1_stdout = capsys.readouterr().out
    assert "skipped: 3 (no_junk_chapter=1, missing_edit=1, missing_pages=1)" in run1_stdout, (
        "stdout explicitly reports skipped pipeline strip rows"
    )
    after = _junks(cfg, ids)
    assert after == {
        "wrong": 100.0,
        "right": 100.0,
        "null": 200.0,
        "pages": 5.0,
        "bulk": 333.0,
        "adopted": 444.0,
        "joined": 555.0,
        "no_edit": 666.0,
        "no_pages": 777.0,
    }, "only wrong and null pipeline strip rows change; right, pages, bulk, adopted, and skipped rows stay untouched"

    record1 = json.loads(out1.read_text(encoding="utf-8"))
    assert record1["checked"] == 3, "only the 3 pipeline strip rows with junk_chapter + edit + pages are checked"
    assert record1["changed"] == 2, "only the 2 rows whose junk differed are recorded"
    assert record1["skipped"] == {"no_junk_chapter": 1, "missing_edit": 1, "missing_pages": 1}, (
        "every skipped pipeline strip row is counted by reason in the report"
    )
    assert [(c["id"], c["old"], c["new"]) for c in record1["changes"]] == [
        (ids["wrong"], before["wrong"], 100.0),
        (ids["null"], None, 200.0),
    ], "output file records old and new values in id order"

    assert recompute_strip_junk.main(["--out", str(out2), "--config", str(cfg_path)]) == 0, "second run succeeds"
    record2 = json.loads(out2.read_text(encoding="utf-8"))
    assert record2["changed"] == 0, "second run changes 0 rows"
    assert record2["changes"] == [], "second run records no changes"

    assert recompute_strip_junk.main(["--restore", str(out1), "--config", str(cfg_path)]) == 0, "restore succeeds"
    assert _junks(cfg, ids) == before, "--restore returns every changed row to its exact old value (including None)"


@budget(load="db")
def test_dry_run_reports_changes_and_skipped_without_modifying_database(tmp_path, capsys):
    """Computes and reports changed and skipped counts under --dry-run without modifying any published_file row."""
    cfg, cfg_path, ids = _fixture(tmp_path)
    before = _junks(cfg, ids)

    assert recompute_strip_junk.main(["--dry-run", "--config", str(cfg_path)]) == 0, "dry run succeeds"
    assert _junks(cfg, ids) == before, "--dry-run leaves every published_file row unchanged"
    out = capsys.readouterr().out
    assert "changed: 2; skipped: 3 (no_junk_chapter=1, missing_edit=1, missing_pages=1) (dry run)" in out, (
        "dry run prints changed and skipped counts"
    )


@budget(load="fs")
def test_check_out_and_read_restore_refuse_invalid_paths_and_malformed_json(tmp_path):
    """Fails fast on existing/missing-parent --out paths and missing, malformed, or duplicate-id --restore files."""
    existing = tmp_path / "existing.json"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(recompute_strip_junk.RefusedError, match="already exists"):
        recompute_strip_junk.check_out(existing)
    assert existing.read_text(encoding="utf-8") == "keep", "existing --out content is untouched"

    with pytest.raises(recompute_strip_junk.RefusedError, match="not a folder"):
        recompute_strip_junk.check_out(tmp_path / "no-such-dir" / "out.json")

    with pytest.raises(recompute_strip_junk.RefusedError, match="not a file"):
        recompute_strip_junk.read_restore(tmp_path / "absent.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(recompute_strip_junk.RefusedError, match="cannot read JSON"):
        recompute_strip_junk.read_restore(bad_json)

    bad_id = tmp_path / "bad_id.json"
    bad_id.write_text(json.dumps({"changes": [{"id": True, "junk_chapter": 1, "old": 1.0, "new": 2.0}]}))
    with pytest.raises(recompute_strip_junk.RefusedError, match="id must be an integer"):
        recompute_strip_junk.read_restore(bad_id)

    bad_jc = tmp_path / "bad_jc.json"
    bad_jc.write_text(json.dumps({"changes": [{"id": 1, "junk_chapter": None, "old": 1.0, "new": 2.0}]}))
    with pytest.raises(recompute_strip_junk.RefusedError, match="junk_chapter must be an integer"):
        recompute_strip_junk.read_restore(bad_jc)

    bad_new = tmp_path / "bad_new.json"
    bad_new.write_text(json.dumps({"changes": [{"id": 1, "junk_chapter": 1, "old": 1.0, "new": None}]}))
    with pytest.raises(recompute_strip_junk.RefusedError, match="new must be a finite number"):
        recompute_strip_junk.read_restore(bad_new)

    dup_id = tmp_path / "dup.json"
    dup_id.write_text(
        json.dumps(
            {
                "changes": [
                    {"id": 1, "junk_chapter": 10, "old": 1.0, "new": 2.0},
                    {"id": 1, "junk_chapter": 10, "old": 2.0, "new": 3.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(recompute_strip_junk.RefusedError, match="duplicate"):
        recompute_strip_junk.read_restore(dup_id)


@budget(load="db", seconds=3)
def test_restore_refuses_missing_or_intervening_changed_rows_atomically(tmp_path):
    """Refuses with exit 2 and leaves every row untouched when a restore row is missing or drifted since recompute."""
    cfg, cfg_path, ids = _fixture(tmp_path)
    out = tmp_path / "run1.json"
    assert recompute_strip_junk.main(["--out", str(out), "--config", str(cfg_path)]) == 0
    after_recompute = _junks(cfg, ids)

    # 1. Missing published_file id refuses atomically
    unknown_id = tmp_path / "unknown.json"
    unknown_id.write_text(
        json.dumps(
            {
                "changes": [
                    {"id": ids["wrong"], "junk_chapter": 1, "old": 1.0, "new": 100.0},
                    {"id": 999_999, "junk_chapter": 1, "old": 2.0, "new": 200.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert recompute_strip_junk.main(["--restore", str(unknown_id), "--config", str(cfg_path)]) == 2, (
        "missing published_file id refuses the whole restore atomically"
    )
    assert _junks(cfg, ids) == after_recompute, "missing id refusal leaves every row untouched"

    # 2. Intervening junk change refuses atomically
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE published_file SET junk = 999.0 WHERE id = %s", (ids["null"],))
    with_drift = _junks(cfg, ids)
    assert recompute_strip_junk.main(["--restore", str(out), "--config", str(cfg_path)]) == 2, (
        "an intervening change to published_file.junk refuses --restore atomically"
    )
    assert _junks(cfg, ids) == with_drift, "junk drift refusal leaves every row (including 'wrong') untouched"

    # 3. Intervening junk_chapter change (e.g. better copy replace or join) refuses atomically
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE published_file SET junk = 200.0, junk_chapter = NULL WHERE id = %s", (ids["null"],))
    assert recompute_strip_junk.main(["--restore", str(out), "--config", str(cfg_path)]) == 2, (
        "an intervening change to published_file.junk_chapter refuses --restore atomically"
    )
    assert _junks(cfg, ids) == after_recompute, "junk_chapter drift refusal leaves every row untouched"


@budget(load="db", seconds=2)
def test_unwritable_out_exits_2_and_leaves_db_untouched(tmp_path, monkeypatch):
    """Turns an OSError writing --out (and an existing directory as --out) into exit 2 with no DB changes."""
    cfg, cfg_path, ids = _fixture(tmp_path)
    before = _junks(cfg, ids)

    existing_dir = tmp_path / "already_dir"
    existing_dir.mkdir()
    assert recompute_strip_junk.main(["--out", str(existing_dir), "--config", str(cfg_path)]) == 2, (
        "an existing directory path is refused as --out"
    )

    out = tmp_path / "unwritable.json"

    def deny_write(self: Path, data: bytes) -> int:
        if self.name.endswith(".part"):
            msg = "read-only filesystem"
            raise PermissionError(msg)
        return orig_write(self, data)

    orig_write = Path.write_bytes
    monkeypatch.setattr(Path, "write_bytes", deny_write)
    assert recompute_strip_junk.main(["--out", str(out), "--config", str(cfg_path)]) == 2, (
        "an OSError writing --out exits 2 (RefusedError)"
    )
    assert not out.exists(), "no output file left behind"
    assert not out.with_name(out.name + ".part").exists(), "no .part file left behind"
    assert _junks(cfg, ids) == before, "failed output write leaves the database untouched"


@budget(load="db")
def test_exits_3_when_another_part_holds_the_idle_lock(tmp_path):
    """Holds lock.IDLE exclusive so running while a pipeline part runs exits 3 and writes nothing."""
    cfg, cfg_path, ids = _fixture(tmp_path)
    before = _junks(cfg, ids)
    out = tmp_path / "blocked.json"

    with running(cfg, "process"):
        assert recompute_strip_junk.main(["--out", str(out), "--config", str(cfg_path)]) == 3, (
            "a running part holds lock.IDLE shared, so the script exits 3"
        )
    assert not out.exists(), "blocked run writes no output file"
    assert _junks(cfg, ids) == before, "blocked run leaves the database untouched"
