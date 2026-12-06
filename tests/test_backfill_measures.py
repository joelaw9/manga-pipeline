"""Tests for scripts/backfill_measures.py (plan measure-backfill): validate's measures, filled ahead of intake."""

import errno
import json
import shutil
from contextlib import closing

import pytest

from manga_pipeline import config, db, intake, preflight
from manga_pipeline.convert import image
from manga_pipeline.stages import validate
from scripts import backfill_measures

from tests.builders import WinFileNotFoundError, config_file
from tests.fakes import convert as fake_convert
from tests.timing import budget
from tests.world import World

SERIES = {
    "Solo Leveling": (("Ch.1.cbz", "Solo_Chapter 1", "1"), ("Ch.2.cbz", "Solo_Chapter 2", "2")),
    "Omniscient Reader": (("Ch.1.cbz", "Orv_Chapter 1", "1"), ("Ch.2.cbz", "Orv_Chapter 2", "2")),
}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """2 baselined series of 2 unmeasured files each; the pool pickles every job and result as spawn does."""
    world = World(tmp_path)
    for name, bulk in SERIES.items():
        world.kavita_series(name, bulk=bulk)
    world.run(intake)  # baselines both: their published files, with no measures (no download validated)
    monkeypatch.setattr(image, "pool", fake_convert.PicklingPool)
    return world


def _files(world):
    """{file id: (local path, page_phashes, strip_length)}, in id order."""
    return {
        file_id: (config.to_local(world.cfg, path), phashes, length)
        for file_id, path, phashes, length in world.rows(
            "SELECT id, library_path, page_phashes, strip_length FROM published_file ORDER BY id"
        )
    }


def _run(world, *, dry_run=False):
    lines: list[str] = []
    with closing(db.open_database(world.cfg, builds=False)) as conn:
        backfill_measures.run(world.cfg, conn, lines.append, backfill_measures.Options(2, dry_run=dry_run))
    return lines


@budget(load="pool")
def test_backfill_measures_reverse_takes_the_series_from_the_end(world, monkeypatch):
    real = validate.measure_file
    series_of = dict(world.rows("SELECT id, series_id FROM published_file"))
    order: list[int] = []

    def spy(cfg, file_id, library_path, pending_path):
        if series_of[file_id] not in order:
            order.append(series_of[file_id])
        return real(cfg, file_id, library_path, pending_path)

    monkeypatch.setattr(validate, "measure_file", spy)
    monkeypatch.setattr(preflight, "run", lambda _cfg, _checks: [])
    cfg_path = str(config_file(world.share.parent, world.cfg))
    assert backfill_measures.main(["--workers", "1", "--reverse", "--config", cfg_path]) == 0, "the run completes"
    ids = [r[0] for r in world.rows("SELECT id FROM series ORDER BY id")]
    assert order == ids[::-1], "the series are measured from the end of the order (both rank 2: by id)"


@budget(load="pool")
def test_backfill_measures_fills_unmeasured_files_as_validate_would_and_is_idempotent(world, monkeypatch):
    real = validate.measure_file
    measured: list[int] = []

    def spy(cfg, file_id, library_path, pending_path):
        measured.append(file_id)
        return real(cfg, file_id, library_path, pending_path)

    monkeypatch.setattr(validate, "measure_file", spy)
    files = _files(world)
    assert len(files) == 4, "2 series of 2 files"
    assert all(v[1:] == (None, None) for v in files.values()), "the baseline stores no measures"
    first = next(iter(files))
    with closing(db.open_database(world.cfg, builds=False)) as conn:
        validate.store_measures(conn, [('["ffff"]', 7, first)])
    _run(world)
    assert sorted(measured) == sorted(set(files) - {first}), "a file already measured is never read"
    for file_id, (local, phashes, length) in _files(world).items():
        if file_id == first:
            assert (phashes, length) == ('["ffff"]', 7), "a file already measured is left as it is"
            continue
        expected = real(world.cfg, file_id, config.to_stored(world.cfg, local), None)
        assert isinstance(expected, tuple), "the file is readable"
        assert phashes is not None, "pHashes stored"
        assert (json.loads(phashes), length) == expected, "the values validate stores"
    assert _run(world)[0].startswith("0 files lacking measures"), "a second run finds nothing to measure"


@budget(load="pool")
def test_backfill_measures_skips_missing_and_unreadable_files(world):
    files = list(_files(world).values())
    files[0][0].unlink()
    files[1][0].write_bytes(b"not a zip")
    lines = _run(world)
    after = list(_files(world).values())
    assert after[0][1:] == (None, None), "a missing file stays unmeasured"
    assert after[1][1:] == (None, None), "an unreadable file stays unmeasured"
    assert all(f[1] is not None for f in after[2:]), "the other files are stored"
    assert len([line for line in lines if line.startswith("skipped:")]) == 2, "each skip is printed with its reason"
    assert lines[-1].startswith("done: 2 stored, 2 skipped"), "the summary counts both"


@budget(load="pool")
def test_backfill_measures_stops_on_a_dropped_share(world, monkeypatch, capsys):
    ids = list(_files(world))
    real = validate.measure_file

    def dropped(cfg, file_id, library_path, pending_path):
        if file_id == ids[2]:  # the 2nd series' 1st file
            e = WinFileNotFoundError(errno.ENOENT, "the network path was not found", library_path)
            e.winerror = 53
            raise e
        return real(cfg, file_id, library_path, pending_path)

    monkeypatch.setattr(validate, "measure_file", dropped)
    monkeypatch.setattr(preflight, "run", lambda _cfg, _checks: [])
    cfg_path = str(config_file(world.share.parent, world.cfg))
    assert backfill_measures.main(["--workers", "1", "--config", cfg_path]) == 1, "a dropped share exits 1"
    assert "share" in capsys.readouterr().err, "the share is named"
    stored = [file_id for file_id, f in _files(world).items() if f[1] is not None]
    assert stored[:2] == ids[:2], "the 1st series' files stay stored"
    assert ids[2] not in stored, "the file the share failed on is not stored"


def _chapter(conn, series_id, number, status, discovered):
    conn.execute(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, waiting_on, discovered_at,
            updated_at)
        VALUES (%s, 'download', %s, %s, 'discover', %s, %s, %s, now() - make_interval(hours => %s), now())""",
        (
            series_id,
            json.dumps(["", None, "", number, ""]),
            number,
            status,
            "intake" if status == "claimed" else None,
            "bulk_conversion" if status == "waiting" else None,
            discovered,
        ),
    )


@budget(load="db")
def test_backfill_measures_takes_series_in_claim_order(tmp_path):
    world = World(tmp_path)
    for name, bulk in {
        **SERIES,
        "Tower of God": (("Ch.1.cbz", "Tog_Chapter 1", "1"),),
        "Wind Breaker": (("Ch.1.cbz", "Wb_Chapter 1", "1"),),
        "Lookism": (("Ch.1.cbz", "Look_Chapter 1", "1"),),
    }.items():
        world.kavita_series(name, bulk=bulk)
    world.run(intake)  # baselines all 5
    with closing(db.open_database(world.cfg, builds=False)) as conn:
        ids = dict(conn.execute("SELECT name, id FROM series").fetchall())
        with db.transaction(conn):
            _chapter(conn, ids["Omniscient Reader"], "3", "ready", 1)  # ready, discovered an hour ago
            _chapter(conn, ids["Tower of God"], "2", "ready", 5)  # ready, discovered earlier: taken first
            _chapter(conn, ids["Wind Breaker"], "2", "ready", 9)  # ready and earliest, but a chapter is claimed there
            _chapter(conn, ids["Wind Breaker"], "3", "claimed", 9)
            _chapter(conn, ids["Lookism"], "2", "waiting", 9)  # open, not ready
        order = [(s.id, s.rank) for s in backfill_measures.listed(world.cfg, conn)]
    assert order == [
        (ids["Tower of God"], 0),
        (ids["Omniscient Reader"], 0),
        (ids["Wind Breaker"], 0),
        (ids["Lookism"], 1),
        (ids["Solo Leveling"], 2),
    ], "claim's order among the series intake waits on (a claimed series last), then open chapters, then the rest"


@budget(load="db")
def test_backfill_measures_dry_run_writes_nothing(world):
    lines = _run(world, dry_run=True)
    assert lines == ["4 files lacking measures in 2 series; 0 of them in the 0 series intake waits on"], (
        "a dry run prints the counts"
    )
    assert all(f[1:] == (None, None) for f in _files(world).values()), "a dry run stores nothing"


@budget(load="db")
def test_backfill_measures_refuses_without_the_share(world, capsys):
    cfg_path = str(config_file(world.share.parent, world.cfg))
    assert backfill_measures.main(["--workers", "0", "--config", cfg_path]) == 2, "--workers 0 is refused"
    assert backfill_measures.main(["--workers", "62", "--config", cfg_path]) == 2, "over Windows' pool limit"
    shutil.move(world.library, world.share.parent / "library-away")  # the share's library folder is gone
    assert backfill_measures.main(["--config", cfg_path]) == 4, "a failed preflight exits 4"
    assert "share folders" in capsys.readouterr().err, "the failed check is named"
    assert all(f[1:] == (None, None) for f in _files(world).values()), "nothing is stored"
