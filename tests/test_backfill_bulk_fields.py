"""Tests for scripts/backfill_bulk_fields.py and baseline.chapter_junk / baseline.record_covers."""

import errno
import io
import json
import zipfile
from contextlib import closing
from typing import cast

import pytest

from manga_pipeline import baseline, db, intake, lock, workflow
from manga_pipeline.convert import record_reader
from scripts import backfill_bulk_fields

from tests.builders import config_file
from tests.pages import solid_png
from tests.timing import budget
from tests.world import World, bulk_record


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def _zip_pages(pages):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, (w, h) in pages:
            z.writestr(name, solid_png((w, h)))
    return buf.getvalue()


@budget(load="db")
def test_backfill_populates_pages_strip_and_covers_and_is_idempotent(world):
    # Pages series with 2 dropped pages on Ch.1 and cover on Vol.1 Ch.1
    world.kavita_series("Pages Series", bulk=(("Vol.1 Ch.1.cbz", "Grp_Ch 1", "1", "1"),), layout="pages")
    (world.library / "Pages Series" / "Vol.1 Ch.1.cbz").write_bytes(
        _zip_pages([("000_cover.png", (800, 1200)), ("001.png", (800, 1200))])
    )
    rec_path = world.library / "Pages Series" / record_reader.RECORD_NAME
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["chapters"][0]["edits"]["drops"] = [0, 5]
    rec["series"]["covers"] = {"volumes": {"1": {"chapter": "Vol.1 Ch.1.cbz"}}}
    rec_path.write_text(json.dumps(rec), encoding="utf-8")

    # Strip series: Ch.1 has 0 removed rows, Ch.2 has 400 non-join + 100 join removed rows on width 800 -> 500.0
    world.kavita_series(
        "Strip Series",
        bulk=(("Ch.1.cbz", "Grp_Ch 1", "1"), ("Ch.2.cbz", "Grp_Ch 2", "2")),
        layout="strip",
    )
    for fname in ("Ch.1.cbz", "Ch.2.cbz"):
        (world.library / "Strip Series" / fname).write_bytes(_zip_pages([("001.png", (800, 2000))]))
    strip_rec_path = world.library / "Strip Series" / record_reader.RECORD_NAME
    strip_rec = json.loads(strip_rec_path.read_text(encoding="utf-8"))
    strip_rec["chapters"][1]["edits"]["reshape"] = {
        "removed": [{"start": 0, "end": 400, "why": "credit"}, {"start": 400, "end": 500, "why": "join"}]
    }
    strip_rec_path.write_text(json.dumps(strip_rec), encoding="utf-8")

    world.run(intake)
    want = {
        "library/Pages Series/Vol.1 Ch.1.cbz": (2.0, "volume:1"),
        "library/Strip Series/Ch.1.cbz": (0.0, "none"),
        "library/Strip Series/Ch.2.cbz": (500.0, "none"),
    }
    baselined = {
        p: (j, c) for p, j, c in world.rows("SELECT library_path, junk, cover_state FROM published_file ORDER BY id")
    }
    assert baselined == want, "baseline._write records junk (pages and strip) and cover_state from the record"
    world.rows("UPDATE published_file SET junk = NULL, cover_state = NULL RETURNING id")

    # Dry-run writes nothing
    with closing(db.open_database(world.cfg, builds=False)) as conn:
        dry = backfill_bulk_fields.run(world.cfg, conn, workers=2, dry_run=True)
    assert (dry.series_processed, dry.junk_updated, dry.junk_pages, dry.junk_strip_zero, dry.junk_strip_nonzero) == (
        2,
        3,
        1,
        1,
        1,
    )
    assert dry.cover_updated == 3
    assert world.rows("SELECT count(*) FROM published_file WHERE junk IS NOT NULL") == [(0,)]

    # Live run fills all 3 rows
    with closing(db.open_database(world.cfg, builds=False)) as conn:
        live = backfill_bulk_fields.run(world.cfg, conn, workers=2, dry_run=False)
    assert (live.junk_updated, live.cover_updated) == (3, 3)
    got = {
        p: (j, c) for p, j, c in world.rows("SELECT library_path, junk, cover_state FROM published_file ORDER BY id")
    }
    assert got == {
        "library/Pages Series/Vol.1 Ch.1.cbz": (2.0, "volume:1"),
        "library/Strip Series/Ch.1.cbz": (0.0, "none"),
        "library/Strip Series/Ch.2.cbz": (500.0, "none"),
    }

    # Re-run is a no-op
    with closing(db.open_database(world.cfg, builds=False)) as conn:
        again = backfill_bulk_fields.run(world.cfg, conn, workers=1, dry_run=False)
    assert (again.series_processed, again.junk_updated, again.cover_updated) == (0, 0, 0)


@budget(load="db")
def test_backfill_handles_missing_record_and_corrupt_strip_cbz(world):
    # Series without .optimizer.json falls back to CBZ member_state for cover_state and skips junk cleanly
    world.kavita_series("No Record", bulk=(("Vol.1 Ch.1.cbz", "Grp_Ch 1", "1", "1"),), layout="pages")
    (world.library / "No Record" / "Vol.1 Ch.1.cbz").write_bytes(
        _zip_pages([("000_cover.png", (800, 1200)), ("001.png", (800, 1200))])
    )
    # Strip series with corrupt CBZ leaves junk = NULL without aborting
    world.kavita_series("Broken Strip", bulk=(("Ch.1.cbz", "Grp_Ch 1", "1"),), layout="strip")
    (world.library / "Broken Strip" / "Ch.1.cbz").write_bytes(_zip_pages([("001.png", (800, 2000))]))
    strip_rec_path = world.library / "Broken Strip" / record_reader.RECORD_NAME
    strip_rec = json.loads(strip_rec_path.read_text(encoding="utf-8"))
    strip_rec["chapters"][0]["edits"]["reshape"] = {"removed": [{"start": 0, "end": 400, "why": "credit"}]}
    strip_rec_path.write_text(json.dumps(strip_rec), encoding="utf-8")

    world.run(intake)
    (world.library / "No Record" / record_reader.RECORD_NAME).unlink()
    (world.library / "Broken Strip" / "Ch.1.cbz").write_bytes(b"not a zip")
    world.rows("UPDATE published_file SET junk = NULL, cover_state = NULL RETURNING id")

    with closing(db.open_database(world.cfg, builds=False)) as conn:
        summary = backfill_bulk_fields.run(world.cfg, conn, workers=1, dry_run=False)
    assert summary.series_no_record == 1
    assert summary.skipped_missing_files == 1
    got = {
        p: (j, c) for p, j, c in world.rows("SELECT library_path, junk, cover_state FROM published_file ORDER BY id")
    }
    assert got == {
        "library/No Record/Vol.1 Ch.1.cbz": (None, "volume:1"),
        "library/Broken Strip/Ch.1.cbz": (None, "none"),
    }


@budget(load="db")
def test_backfill_main_does_not_apply_schema_steps_and_respects_exclusive_lock(tmp_path, capsys):
    world = World(tmp_path / "w")
    with closing(db.open_database(world.cfg, builds=False)) as conn:
        with db.transaction(conn):
            conn.execute("DELETE FROM schema_step WHERE name >= '0087'")
        before = [r[0] for r in conn.execute("SELECT name FROM schema_step ORDER BY name")]

    cfg_path = str(config_file(tmp_path, world.cfg))
    assert backfill_bulk_fields.main(["--dry-run", "--config", cfg_path]) == 0
    assert "backfill_bulk_fields (dry-run):" in capsys.readouterr().out
    with closing(db.open_database(world.cfg, builds=False)) as conn:
        after = [r[0] for r in conn.execute("SELECT name FROM schema_step ORDER BY name")]
    assert after == before, "--dry-run must never apply schema steps"

    # Holding SHARED idle lock makes live write exit 3 (LockHeld)
    with (
        closing(db.open_database(world.cfg, builds=False)) as holder,
        lock.held(holder, world.cfg, (), lock.SHARED),
    ):
        assert backfill_bulk_fields.main(["--config", cfg_path]) == 3

    # Once released, live mode runs cleanly and exits 0 without applying schema steps
    assert backfill_bulk_fields.main(["--config", cfg_path]) == 0
    assert "backfill_bulk_fields:" in capsys.readouterr().out
    with closing(db.open_database(world.cfg, builds=False)) as conn:
        after_live = [r[0] for r in conn.execute("SELECT name FROM schema_step ORDER BY name")]
    assert after_live == before, "live backfill must not apply schema steps either"


@budget(load="pure")
def test_record_covers_skips_invalid_volumes_and_chapter_junk_reraises_share_error(tmp_path, monkeypatch):
    rec = cast("record_reader.Record", bulk_record("S", 1, [], covers={"bad": "Ch.1.cbz", "2": "Vol.2 Ch.5.cbz"}))
    assert baseline.record_covers(rec) == {"Vol.2 Ch.5.cbz": "volume:2"}

    chapter = cast(
        "record_reader.RecordChapter",
        {
            "output": "Ch.1.cbz",
            "file": "Ch.1.cbz",
            "sources": [],
            "kind": "main",
            "volume": None,
            "volume_source": "none",
            "number": "1",
            "title": None,
            "pages_out": 1,
            "edits": {"drops": [], "reshape": {"removed": [{"start": 0, "end": 100, "why": "credit"}]}},
        },
    )

    def share_io_error(*_a, **_kw):
        raise OSError(errno.EIO, "share dropped")

    monkeypatch.setattr("zipfile.ZipFile", share_io_error)
    with pytest.raises(workflow.Unreachable), workflow.share_errors():
        baseline.chapter_junk(tmp_path, chapter, "strip")
