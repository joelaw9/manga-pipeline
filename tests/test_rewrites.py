"""Retroactive rewrites (SPEC "Retroactive updates").

A published file whose volume should change is rewritten in place (renamed when its name holds the volume), never
re-encoded, with the Kavita series id and the reader's progress kept; queued on its file's row, finished step by step by
export, restored once Kavita has re-read it.
"""

import errno
import io
import json
import os
import sys
import time
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from manga_pipeline import (
    archive,
    chapter_names,
    config,
    db,
    edit,
    export,
    images,
    intake,
    names,
    process,
    retention,
    rewrite,
    rewrite_covers,
    state,
    workflow,
)
from manga_pipeline import comicinfo as comicinfo_xml
from manga_pipeline.junk import dossier_store
from manga_pipeline.metadata import naming
from manga_pipeline.stages import publish

from tests.builders import add_series, one, present, site_cfg
from tests.timing import budget
from tests.world import World, cbz, comicinfo

SERIES = "Solo Leveling"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def library(world):
    """Add a Kavita series with 2 bulk chapters and chapter 3 published by the pipeline with no volume, all confirmed.

    Bulk Vol.1 Ch.1, Vol.1 Ch.2, their ComicInfo with Genre and Tags; Ch.3.cbz. Returns the Kavita id.
    """
    bulk = (("Vol.1 Ch.1.cbz", "Grp_Chapter 1", "1", "1"), ("Vol.1 Ch.2.cbz", "Grp_Chapter 2", "2", "1"))
    kid = world.kavita_series(SERIES, bulk=bulk, basis="filename")
    for name, number in (("Vol.1 Ch.1.cbz", 1), ("Vol.1 Ch.2.cbz", 2)):
        xml = comicinfo(Series=SERIES, Number=number, Volume=1, Translator="Grp", Genre="Isekai", Tags="Magic")
        (world.library / SERIES / name).write_bytes(cbz(pages=4, seed=name, comicinfo=xml))
    world.kavita.scan_library(4)
    world.kavita.run_scans()
    world.download(world.manga(SERIES), "Chapter 3", data=cbz(pages=4, seed="3"))
    for part in (intake, intake, process, export):
        world.run(part)
    world.kavita.run_scans()
    world.run(export)
    assert files(world) == ["Ch.3.cbz", "Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"], "set up"
    assert world.rows("SELECT count(*) FROM published_file WHERE state = 'confirmed'") == [(3,)], "set up"
    return kid


def files(world):
    return sorted(p.name for p in (world.library / SERIES).iterdir() if p.name.endswith(".cbz"))


def override(world, volumes):
    folder = config.abs_path(world.cfg["paths"]["naming_overrides"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{SERIES}.yaml").write_text(
        "volumes:\n" + "".join(f'  {v}: "{r}"\n' for v, r in volumes.items()), encoding="utf-8"
    )


def scan(world):
    """Make the next export request a library scan, and let Kavita run it.

    The last request is made older than kavita.rescan_after_minutes (SPEC "Publishing").
    """
    world.rows("UPDATE meta SET value = '2000-01-01T00:00:00+00:00' WHERE key = %s RETURNING key", export.REQUESTED_AT)
    world.run(export)
    world.kavita.run_scans()


def progress(world, kid):
    return {f["path"].name: (f["pages_read"], f["pages"]) for f in world.kavita.series_files(kid)}


def read(world, kid, name, pages):
    f = next(f for f in world.kavita.series_files(kid) if f["path"].name == name)
    world.kavita.save_progress(kid, f["volume_id"], f["chapter_id"], pages)


@budget(load="db", seconds=30)
def test_an_override_range_rewrites_and_renames_published_files_keeping_progress(world):
    kid = library(world)
    read(world, kid, "Vol.1 Ch.2.cbz", 4)  # fully read
    read(world, kid, "Ch.3.cbz", 2)
    override(world, {1: "1", 2: "2-"})
    world.run(export)
    assert files(world) == ["Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz", "Vol.2 Ch.3.cbz"], (
        "the bulk file keeps its name, the pipeline file is renamed for its new volume; no old file is left"
    )
    assert world.rows("SELECT library_path, comicinfo_volume FROM published_file ORDER BY id") == [
        (f"library/{SERIES}/Vol.1 Ch.1.cbz", "1"),
        (f"library/{SERIES}/Vol.1 Ch.2.cbz", "2"),
        (f"library/{SERIES}/Vol.2 Ch.3.cbz", "2"),
    ], "1 row per file, at its new path and volume"
    kept = sorted(p.name for p in config.abs_path(world.cfg["paths"]["retention"]).rglob("*.cbz"))
    assert {"Ch.3.cbz", "Vol.1 Ch.2.cbz"} <= set(kept), "the old files are kept the retention way"
    scan(world)
    assert progress(world, kid)["Vol.1 Ch.2.cbz"][0] == 0, "Kavita lost the progress (a new volume: a new chapter)"
    world.run(export)
    after = progress(world, kid)
    assert after["Vol.1 Ch.2.cbz"] == (4, 4), "fully read stays read"
    assert after["Vol.2 Ch.3.cbz"][0] == 2, "part-read keeps its pages"
    assert after["Vol.1 Ch.1.cbz"][0] == 0, "unread stays unread"
    assert world.rows("SELECT kavita_series_id FROM series") == [(kid,)], "the series id is kept"
    assert world.rows("SELECT count(*) FROM published_file WHERE indexed_since IS NOT NULL") == [(0,)], "done"


@budget(load="db", seconds=30)
def test_a_rewrite_keeps_the_old_files_own_fields_and_pages_and_carries_the_series_fields(world):
    library(world)
    before = (world.library / SERIES / "Vol.1 Ch.2.cbz").read_bytes()
    override(world, {1: "1", 2: "2-"})
    world.run(export)
    path = world.library / SERIES / "Vol.1 Ch.2.cbz"
    with zipfile.ZipFile(path) as new, zipfile.ZipFile(io.BytesIO(before)) as old:
        pages = [n for n in old.namelist() if n.endswith(".png")]
        assert all(new.read(n) == old.read(n) for n in pages), "pages copied byte for byte"
        fields = comicinfo_xml.read_all(new.read("ComicInfo.xml"))
    assert (fields["Volume"], fields["Number"], fields["Translator"]) == ("2", "2", "Grp"), "new volume, own fields"
    assert fields["Manga"], "the series-level fields now"
    assert (fields["Genre"], fields["Tags"]) == ("Isekai", "Magic"), "no record gives genres: the old file's own kept"
    assert fields["Series"] == SERIES, "the series-level fields now"


@budget(load="db", seconds=30)
def test_a_rewrite_keeps_the_last_valid_copy_of_a_repeated_element(world):
    """A rewrite reads the old file's own fields as every other reader does (comicinfo.valid_fields)."""
    library(world)
    old = b"<ComicInfo><Number>2</Number><Year>2020</Year><Year>abc</Year></ComicInfo>"
    with closing(db.connect(world.cfg)) as conn:
        series = present(conn.execute("SELECT * FROM series").fetchone())
        fields = rewrite.file_fields(world.context(conn, "export"), series, old, "1")
    assert fields.get("Year") == "2020", "Year abc is invalid: the valid Year 2020 is kept"


def crash_after(monkeypatch, step, name):
    """Arrange a crash (the process killed) right after finish's act `step` on the file named `name`.

    Before the act is recorded.
    """
    real = rewrite.record_step

    def record(conn, file_id, done):
        path = one(conn, "SELECT library_path FROM published_file WHERE id = %s", (file_id,))
        if done == step and path.endswith("/" + name):
            msg = "killed"
            raise KeyboardInterrupt(msg)
        return real(conn, file_id, done)

    monkeypatch.setattr(rewrite, "record_step", record)


@budget(load="db", seconds=60)
@pytest.mark.parametrize("name", ["Vol.1 Ch.2.cbz", "Ch.3.cbz"], ids=["same-name", "rename"])
@pytest.mark.parametrize("step", [1, 2, 3, 4])
def test_a_crash_after_each_act_of_a_rewrite_recovers_on_the_next_export(world, monkeypatch, step, name):
    kid = library(world)
    read(world, kid, "Vol.1 Ch.2.cbz", 2)
    read(world, kid, "Ch.3.cbz", 2)
    override(world, {2: "2-"})
    started = time.time() - 1
    with monkeypatch.context() as m:
        crash_after(m, step, name)
        with pytest.raises(KeyboardInterrupt):
            world.run(export)
    world.run(export)
    assert files(world) == ["Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz", "Vol.2 Ch.3.cbz"], "1 file per chapter"
    assert world.rows("SELECT library_path, comicinfo_volume, pending_path FROM published_file ORDER BY id")[1:] == [
        (f"library/{SERIES}/Vol.1 Ch.2.cbz", "2", None),
        (f"library/{SERIES}/Vol.2 Ch.3.cbz", "2", None),
    ], "finished from its recorded step"
    with zipfile.ZipFile(world.library / SERIES / "Vol.1 Ch.2.cbz") as z:
        assert comicinfo_xml.read_all(z.read("ComicInfo.xml"))["Volume"] == "2", "the new file is in place"
    kept = config.abs_path(world.cfg["paths"]["retention"]) / "library-files" / SERIES
    assert (kept / name).stat().st_mtime > started, "the old file kept, with its retention period from now"
    scan(world)
    world.run(export)
    assert progress(world, kid)["Vol.1 Ch.2.cbz"][0] == 2
    assert progress(world, kid)["Vol.2 Ch.3.cbz"][0] == 2


@budget(load="db", seconds=30)
def test_state_reset_mid_rewrite_loses_neither_the_file_nor_the_progress(world, monkeypatch):
    kid = library(world)
    read(world, kid, "Ch.3.cbz", 2)
    override(world, {2: "2-"})
    with monkeypatch.context() as m:
        crash_after(m, 2, "Ch.3.cbz")  # linked into retention, not yet renamed in
        with pytest.raises(KeyboardInterrupt):
            world.run(export)
    with closing(db.connect(world.cfg)) as conn:
        state.reset(world.cfg, conn)
    assert world.rows("SELECT count(*) FROM chapter") == [(0,)], "the rewrite chapters are gone"
    world.run(export)
    assert "Vol.2 Ch.3.cbz" in files(world), "finished from its row"
    assert "Ch.3.cbz" not in files(world), "finished from its row"
    scan(world)
    world.run(export)
    assert progress(world, kid)["Vol.2 Ch.3.cbz"][0] == 2, "the progress is restored"


@budget(load="db", seconds=30)
def test_a_target_already_in_the_library_is_never_overwritten(world):
    library(world)
    (world.library / SERIES / "Vol.2 Ch.3.cbz").write_bytes(b"someone else's")
    override(world, {2: "2-"})
    world.run(export)
    ((status, error),) = world.rows(
        "SELECT status, last_error FROM chapter WHERE kind = 'rewrite' AND status <> 'done'"
    )
    assert status == "needs_human"
    assert "Vol.2 Ch.3.cbz" in error
    assert (world.library / SERIES / "Vol.2 Ch.3.cbz").read_bytes() == b"someone else's"


@budget(load="db", seconds=60)
def test_a_rewrite_failing_before_its_rename_is_retried_then_stuck_and_dropped(world, monkeypatch):
    library(world)
    override(world, {2: "2-"})
    with monkeypatch.context() as m:
        m.setattr(retention, "put_library", lambda *_a: (_ for _ in ()).throw(PermissionError("denied")))
        for _ in range(4):  # workflow.attempt_limit 3: tried 3 times, then left for a person
            world.run(export)
    stuck = world.rows("SELECT id, pending_attempts, pending_error FROM published_file WHERE pending_error IS NOT NULL")
    assert [(n, "denied" in e) for _, n, e in stuck] == [(3, True), (3, True)], "3 attempts each; the run went on"
    with closing(db.connect(world.cfg)) as conn:
        for file_id, _, _ in stuck:
            rewrite.drop(conn, file_id, 3)
    world.run(export)  # compared again: the rewrites are made afresh
    assert files(world) == ["Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz", "Vol.2 Ch.3.cbz"]


@budget(load="db", seconds=60)
def test_a_rewrite_failing_after_its_rename_is_not_dropped_but_retried(world, monkeypatch):
    library(world)
    override(world, {2: "2-"})
    real = type(world.library).unlink

    def unlink(self, *args, **kwargs):
        if self.name == "Ch.3.cbz":
            msg = "locked"
            raise PermissionError(msg)
        return real(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(type(world.library), "unlink", unlink)
        for _ in range(3):
            world.run(export)
    ((file_id,),) = world.rows("SELECT id FROM published_file WHERE pending_error IS NOT NULL")
    with closing(db.connect(world.cfg)) as conn, pytest.raises(workflow.Refused, match="rewrite retry"):
        rewrite.drop(conn, file_id, 3)
    with closing(db.connect(world.cfg)) as conn:
        rewrite.retry(conn, file_id)
    world.run(export)
    assert files(world) == ["Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz", "Vol.2 Ch.3.cbz"], "finished: no second file left"


@budget(load="db", seconds=30)
def test_progress_already_higher_in_kavita_is_not_lowered(world):
    kid = library(world)
    read(world, kid, "Ch.3.cbz", 2)
    override(world, {2: "2-"})
    world.run(export)
    scan(world)
    read(world, kid, "Vol.2 Ch.3.cbz", 3)  # read on in Kavita before the restore
    world.run(export)
    assert progress(world, kid)["Vol.2 Ch.3.cbz"][0] == 3, "the carried progress is written only when higher"


@budget(load="db", seconds=60)
def test_a_rewrite_kavita_never_re_reads_is_charged_to_the_limit(world):
    library(world)
    override(world, {2: "2-"})
    world.run(export)
    for _ in range(3):  # 3 repeat requests, Kavita running none
        old = "2000-01-01T00:00:00+00:00"
        world.rows("UPDATE meta SET value = %s WHERE key = %s RETURNING key", old, export.REQUESTED_AT)
        world.rows("UPDATE published_file SET indexed_since = %s WHERE indexed_since IS NOT NULL RETURNING id", old)
        world.run(export)
    errors = world.rows("SELECT pending_error FROM published_file WHERE pending_error IS NOT NULL")
    assert len(errors) == 2, "past the limit: listed for a person"
    assert all("not re-read" in e for (e,) in errors), "past the limit: listed for a person"


def stale_record(world, name):
    """Make Kavita hold the file's old size with its current date, as a scan that read the old file then stamped it."""
    key = next(k for k in world.kavita.files if k.endswith(f"/{name}"))
    world.kavita.files[key]["bytes"] += 1
    world.kavita.files[key]["mtime"] = world.kavita.local_path(key).stat().st_mtime_ns
    return world.kavita.local_path(key)


def repeat_request(world):
    """Make the next export's library scan request a repeat one that charges every waiting file."""
    old = "2000-01-01T00:00:00+00:00"
    world.rows("UPDATE meta SET value = %s WHERE key = %s RETURNING key", old, export.REQUESTED_AT)
    world.rows("UPDATE published_file SET indexed_since = %s WHERE indexed_since IS NOT NULL RETURNING id", old)


@budget(load="db", seconds=30)
def test_a_file_kavita_judged_unchanged_is_touched_before_the_repeat_request_and_re_read(world):
    library(world)
    override(world, {1: "1", 2: "2-"})
    world.run(export)
    scan(world)
    path = stale_record(world, "Vol.2 Ch.3.cbz")
    world.run(export)
    world.kavita.scan_library(4)
    world.kavita.run_scans()
    world.run(export)
    assert world.rows("SELECT count(*) FROM published_file WHERE indexed_since IS NOT NULL") == [(1,)], (
        "set up: Kavita judges the file unchanged by its date, keeps the old size through a scan, and the file waits"
    )
    before = path.stat().st_mtime_ns
    seen = []
    request = world.kavita.scan_library
    world.kavita.scan_library = lambda library_id: (seen.append(path.stat().st_mtime_ns), request(library_id))
    repeat_request(world)
    world.run(export)
    assert seen, "a repeat scan request is made"
    assert seen[0] > before, "the waiting file is touched before the repeat scan request"
    world.kavita.run_scans()
    world.run(export)
    assert world.rows("SELECT count(*) FROM published_file WHERE indexed_since IS NOT NULL") == [(0,)], (
        "the touched file is re-read by the next scan and its wait ends"
    )
    assert world.rows("SELECT count(*) FROM published_file WHERE pending_error IS NOT NULL") == [(0,)], (
        "the touched file is re-read by the next scan and its wait ends"
    )


def waiting_file(world):
    """Leave 1 rewritten file waiting for Kavita since long ago; return its row id and library file."""
    library(world)
    override(world, {1: "1", 2: "2-"})
    world.run(export)
    repeat_request(world)
    world.rows("UPDATE published_file SET indexed_since = NULL WHERE library_path NOT LIKE '%%Ch.3.cbz' RETURNING id")
    ((fid,),) = world.rows("SELECT id FROM published_file WHERE indexed_since IS NOT NULL")
    return fid, world.library / SERIES / "Vol.2 Ch.3.cbz"


def scans(world):
    return len([w for w in world.kavita.writes if w[0] == "scan_library"])


@budget(load="db", seconds=30)
def test_a_file_whose_wait_began_after_the_last_request_is_not_touched(world):
    fid, path = waiting_file(world)
    world.rows("UPDATE published_file SET indexed_since = '2001-01-01T00:00:00+00:00' WHERE id = %s RETURNING id", fid)
    before = path.stat().st_mtime_ns
    world.run(export)
    assert path.stat().st_mtime_ns == before, "only a file the request charges is touched"
    assert world.rows("SELECT wait_charges FROM published_file WHERE id = %s", fid) == [(0,)], "and it is not charged"


@pytest.mark.parametrize("trouble", ["missing", "refused"])
@budget(load="db", seconds=30)
def test_a_file_that_cannot_be_touched_is_logged_and_charged_and_the_scan_is_requested(
    world, monkeypatch, caplog, trouble
):
    fid, path = waiting_file(world)
    if trouble == "missing":
        path.unlink()
    else:

        def refuse(_path):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(rewrite.os, "utime", refuse)
    before = scans(world)
    world.run(export)
    assert "not touched before the scan request" in caplog.text, "the file that cannot be touched is logged"
    assert scans(world) == before + 1, "1 file that cannot be touched never stops the scan request"
    assert world.rows("SELECT wait_charges FROM published_file WHERE id = %s", fid) == [(1,)], "and it is charged"


@budget(load="db", seconds=30)
def test_a_missing_file_on_an_unmounted_share_ends_the_run_before_the_scan_request(world, monkeypatch):
    fid, path = waiting_file(world)
    path.unlink()
    monkeypatch.setattr(rewrite.preflight, "share_present", lambda _cfg: False)
    before = scans(world)
    world.run(export)
    assert scans(world) == before, "an unmounted share ends the run before the request"
    assert world.rows("SELECT wait_charges FROM published_file WHERE id = %s", fid) == [(0,)], "and charges nothing"


@budget(load="db", seconds=30)
def test_naming_diff_lists_the_rewrites_and_the_differences_apart(world):
    library(world)
    override(world, {2: "2-"})
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        series = db.one_row(conn, "SELECT * FROM series WHERE origin = 'kavita'")
        queued, wants, unknown, apart, edits = rewrite.diff(ctx, series)
    assert queued == [
        (f"library/{SERIES}/Vol.1 Ch.2.cbz", "1", "2", f"library/{SERIES}/Vol.1 Ch.2.cbz", None, None),
        (f"library/{SERIES}/Ch.3.cbz", None, "2", f"library/{SERIES}/Vol.2 Ch.3.cbz", None, None),
    ]
    assert (wants, unknown) == ([], False), "export's comparisons read the files' covers; no image to want"
    assert apart == [], "no source volume to read again in a filename series; no hand edits"
    assert edits == [], "no source volume to read again in a filename series; no hand edits"
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'rewrite'") == [(0,)], "it writes nothing"


@budget(load="db", seconds=30)
def test_process_keeps_a_queued_rewrites_staged_file(world, monkeypatch):
    library(world)
    override(world, {2: "2-"})
    with monkeypatch.context() as m:
        crash_after(m, 1, "Ch.3.cbz")
        with pytest.raises(KeyboardInterrupt):
            world.run(export)
    with closing(db.connect(world.cfg)) as conn:
        state.reset(world.cfg, conn)
        ((staged,),) = conn.execute("SELECT pending_staged FROM published_file WHERE pending_staged IS NOT NULL")
        path = config.to_local(world.cfg, staged)
        os.utime(path, (1, 1))  # older than a day
        process.clean_staging(world.context(conn, "process"))
    assert path.exists(), "a queued rewrite's staged file is kept"


@budget(load="db", seconds=30)
def test_the_cap_holds_and_a_series_cut_short_is_compared_again(tmp_path):
    world = World(tmp_path, export={"retention_days": 7, "rewrites_open": 1})
    library(world)
    before = world.rows("SELECT naming_hash FROM series_naming")
    override(world, {1: "1", 2: "2-"})
    with closing(db.connect(world.cfg)) as conn:
        rewrite.compare(world.context(conn, "export"))
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'rewrite'") == [(1,)], "1 open at a time"
    assert world.rows("SELECT naming_hash FROM series_naming") == before, "cut short: its old hash is kept"
    world.run(export)
    world.run(export)
    assert files(world) == ["Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz", "Vol.2 Ch.3.cbz"]
    assert world.rows("SELECT comicinfo_volume FROM published_file ORDER BY id") == [("1",), ("2",), ("2",)]


@budget(load="db", seconds=30)
def test_an_unchanged_series_is_compared_without_the_write_lock(world, monkeypatch):
    """A series whose naming inputs match its stored hash opens no write transaction during the comparison."""
    library(world)
    opened = []
    transaction = db.transaction

    def counted(conn):
        opened.append(conn)
        return transaction(conn)

    with closing(db.connect(world.cfg)) as conn:
        rewrite.compare(world.context(conn, "export"))  # stores the hash of the inputs as they now are
        assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'rewrite'") == [(0,)], "set up: nothing to change"
        monkeypatch.setattr(db, "transaction", counted)
        rewrite.compare(world.context(conn, "export"))
    assert opened == [], "an unchanged series takes no database-wide write lock"


@budget(load="db", seconds=30)
def test_a_malformed_override_file_holds_its_series_and_the_comparison_goes_on(world):
    """A series whose override file is malformed is needs_human, and the next series is still compared."""
    library(world)
    other = "Tower of God"
    world.kavita_series(other, bulk=(("Vol.1 Ch.1.cbz", "Grp_Chapter 1", "1", "1"),), basis="filename")
    world.kavita.scan_library(4)
    world.kavita.run_scans()
    world.download(world.manga(other), "Chapter 2", data=cbz(pages=4, seed="other 2"))
    for part in (intake, intake, process, export):
        world.run(part)
    world.kavita.run_scans()
    world.run(export)
    assert world.rows("SELECT name FROM series ORDER BY id") == [(SERIES,), (other,)], "set up: compared in this order"
    assert world.rows("SELECT count(*) FROM series_naming") == [(2,)], "set up: both hashes stored"
    folder = config.abs_path(world.cfg["paths"]["naming_overrides"])
    (folder / f"{SERIES}.yaml").write_bytes(b"- not a mapping\n")
    (folder / f"{other}.yaml").write_bytes(b'volumes:\n  2: "1-"\n')
    with closing(db.connect(world.cfg)) as conn:
        rewrite.compare(world.context(conn, "export"))
    (status, reason), *_ = world.rows("SELECT status, status_reason FROM series WHERE name = %s", SERIES)
    assert status == "needs_human", "a malformed override file needs a person"
    assert "comparing its published files" in reason, "the reason names the comparison"
    ((queued,),) = world.rows(
        "SELECT count(*) FROM chapter c JOIN series s ON s.id = c.series_id WHERE c.kind = 'rewrite' AND s.name = %s",
        other,
    )
    assert queued > 0, "the next series is still compared and its rewrite queued"


@budget(load="db", seconds=30)
def test_a_change_landing_during_a_rewrite_is_not_lost(world):
    library(world)
    override(world, {2: "2-"})
    with closing(db.connect(world.cfg)) as conn:
        rewrite.compare(world.context(conn, "export"))  # queued, not yet written
    override(world, {1: "1-2", 3: "3-"})
    world.run(export)  # the first rewrites finish
    scan(world)
    world.run(export)  # re-read and restored: the series is compared again with the new override
    world.run(export)
    assert world.rows("SELECT comicinfo_volume FROM published_file ORDER BY id") == [("1",), ("1",), ("3",)]
    assert "Vol.3 Ch.3.cbz" in files(world)


@budget(load="db", seconds=30)
def test_a_needs_human_or_out_of_scope_series_gets_no_rewrite(world):
    library(world)
    override(world, {2: "2-"})
    world.rows("UPDATE series SET status = 'needs_human', status_reason = 'held' RETURNING id")
    world.run(export)
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'rewrite'") == [(0,)], "a held series is not compared"


@budget(load="db", seconds=30)
def test_an_out_of_scope_series_gets_no_rewrite(tmp_path):
    world = World(tmp_path)
    library(world)
    override(world, {2: "2-"})
    out = World(tmp_path, series={"only": ["Another"]})
    with closing(db.connect(out.cfg)) as conn:
        rewrite.compare(out.context(conn, "export"))
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'rewrite'") == [(0,)], "outside series.only"


@budget(load="db", seconds=30)
def test_an_adopted_file_is_never_compared_and_counts_at_the_volume_it_holds(world):
    library(world)
    world.rows("UPDATE published_file SET origin = 'library' WHERE library_path LIKE %s RETURNING id", "%Ch.3.cbz")
    override(world, {2: "2-"})
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        series = db.one_row(conn, "SELECT * FROM series WHERE origin = 'kavita'")
        queued = rewrite.diff(ctx, series)[0]
    assert [q[0] for q in queued] == [f"library/{SERIES}/Vol.1 Ch.2.cbz"], (
        "the bulk file moves to volume 2; the adopted Ch.3 is left as it is"
    )
    world.run(export)
    assert files(world) == ["Ch.3.cbz", "Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"], "no rewrite of the adopted file"
    assert world.rows("SELECT comicinfo_volume FROM published_file WHERE origin = 'library'") == [(None,)]


@budget(load="db", seconds=30)
def test_naming_inputs_add_planned_rows_to_the_stored_ones(world):
    library(world)
    planned: naming.Row[naming.RowKey] = naming.Row(
        key=("planned", 0),
        settled=True,
        kind=names.MAIN,
        number=4.0,
        season=None,
        src_volume="2",
        volume=2,
        volume_source="filename",
        marker_title="",
        title="",
        date=None,
        order=0,
    )
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        series = db.one_row(conn, "SELECT * FROM series WHERE origin = 'kavita'")
        stored = chapter_names.inputs(ctx, series)[0]
        given = chapter_names.inputs(ctx, series, planned=[planned])[0]
    assert given == [*stored, planned], "an adoption's files not stored yet are named beside the stored ones"


@budget(load="db", seconds=30)
def test_an_adopted_file_turned_pipeline_file_is_compared_again(world):
    library(world)
    world.rows("UPDATE published_file SET origin = 'library' WHERE library_path LIKE %s RETURNING id", "%Ch.3.cbz")
    override(world, {1: "1-2", 2: "3-"})
    world.run(export)
    assert files(world) == ["Ch.3.cbz", "Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"], "set up: the adopted file is left"
    world.rows("UPDATE published_file SET origin = 'pipeline' WHERE library_path LIKE %s RETURNING id", "%Ch.3.cbz")
    world.run(export)
    assert files(world) == ["Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz", "Vol.2 Ch.3.cbz"], (
        "a file's origin is a naming input: converted, it is compared again though nothing else changed"
    )


@budget(load="db", seconds=30)
def test_a_stored_edit_matching_an_adopted_file_rewrites_nothing(world):
    library(world)
    world.rows("UPDATE published_file SET origin = 'library' WHERE library_path LIKE %s RETURNING id", "%Ch.3.cbz")
    world.rows(
        """INSERT INTO naming_edit (series_id, season, side, number, title, edited_at)
        SELECT id, NULL, false, '3', 'The Hunt', '2026-01-01T00:00:00+00:00' FROM series WHERE origin = 'kavita'
        RETURNING series_id"""
    )
    world.run(export)
    assert files(world) == ["Ch.3.cbz", "Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"], (
        "an edit stored before the file was adopted does not reach it until it is converted"
    )
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'rewrite'") == [(0,)]


@budget(load="db")
def test_publish_path_clash_distinguishes_library_queued_and_own_file(tmp_path):
    """publish.path_clash reports 'library', 'queued', or None and ignores the file's own row."""
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, name="Alpha")
        with db.transaction(conn):
            f1 = db.one_row(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES ('library/Alpha/Ch.1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'pipeline') RETURNING id""",
                (sid,),
            )[0]
            f2 = db.one_row(
                conn,
                """INSERT INTO published_file (
                    library_path, series_id, identity, state, origin, pending_path, pending_staged, pending_step
                ) VALUES (
                    'library/Alpha/Ch.2.cbz', %s, '["",null,null,2,""]', 'confirmed', 'pipeline',
                    'library/Alpha/Ch.3.cbz', 'staging/s.cbz', 0
                ) RETURNING id""",
                (sid,),
            )[0]
        assert publish.path_clash(conn, sid, "library/Alpha/Ch.1.cbz", f1) is None
        assert publish.path_clash(conn, sid, "library/Alpha/Ch.1.cbz", f2) == "library"
        assert publish.path_clash(conn, sid, "library/Alpha/Ch.3.cbz", f1) == "queued"
        assert publish.path_clash(conn, sid, "library/Alpha/Ch.3.cbz", f2) is None
        assert publish.path_clash(conn, sid, "library/Alpha/Ch.4.cbz", f1) is None


@budget(load="db", seconds=30)
def test_export_restore_all_skips_files_finished_in_the_same_run(world, monkeypatch):
    library(world)
    world.rows(
        """INSERT INTO naming_edit (series_id, season, side, number, title, edited_at)
        SELECT id, NULL, false, '1', 'Renamed', '2026-01-01T00:00:00+00:00' FROM series WHERE origin = 'kavita'
        RETURNING series_id"""
    )
    orig_files = world.kavita.series_files
    calls = 0

    def spy_files(series_id):
        nonlocal calls
        calls += 1
        return orig_files(series_id)

    monkeypatch.setattr(world.kavita, "series_files", spy_files)
    world.run(export)
    # 1 call in publish_run (progress snapshot), 0 calls in restore_all for the file just finished in this run
    assert calls == 1, "restore_all skips polling Kavita for files finished in the same export run"


@budget(load="db", seconds=30)
def test_unchanged_second_compare_makes_zero_hash_and_override_reads(world, monkeypatch):
    library(world)
    world.run(export)
    override_reads = 0
    inputs_calls = 0
    real_override = rewrite.volumes.override_file
    real_inputs = rewrite.chapter_names.inputs

    def spy_override(folder, key):
        nonlocal override_reads
        override_reads += 1
        return real_override(folder, key)

    def spy_inputs(ctx, series, *args, **kwargs):
        nonlocal inputs_calls
        inputs_calls += 1
        return real_inputs(ctx, series, *args, **kwargs)

    monkeypatch.setattr(rewrite.volumes, "override_file", spy_override)
    monkeypatch.setattr(rewrite.chapter_names, "inputs", spy_inputs)
    world.run(export)
    assert (override_reads, inputs_calls) == (0, 0), "2nd unchanged export skips _hash/_plan and override_file"

    # Adding an override file flips dirty=true via _mark_global_dirty
    override(world, {1: "1", 2: "2-"})
    world.run(export)
    assert override_reads >= 1, "new override file triggers re-compare"

    # Deleting the override file also flips dirty=true
    override_reads = 0
    (config.abs_path(world.cfg["paths"]["naming_overrides"]) / f"{SERIES}.yaml").unlink()
    world.run(export)
    assert override_reads >= 1, "deleted override file triggers re-compare"


@budget(load="db", seconds=30)
def test_all_eight_naming_dirty_triggers_mark_series_dirty_and_increment_seq(world):
    library(world)
    world.run(export)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)

    def assert_dirtied(action):
        world.rows("UPDATE series_naming SET dirty = false WHERE series_id = %s RETURNING series_id", sid)
        ((seq_before,),) = world.rows("SELECT dirty_seq FROM series_naming WHERE series_id = %s", sid)
        action()
        ((dirty, seq_after),) = world.rows("SELECT dirty, dirty_seq FROM series_naming WHERE series_id = %s", sid)
        assert dirty is True
        assert seq_after > seq_before

    # 1. fetched
    assert_dirtied(
        lambda: world.rows(
            "INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at) "
            "VALUES (%s, 'mangadex', 'aggregate', '{}'::jsonb, 'h1', '2026-01-01') "
            "ON CONFLICT (series_id, source, kind) DO UPDATE SET payload_hash = 'h2' RETURNING series_id",
            sid,
        )
    )
    # 2. published_file
    assert_dirtied(
        lambda: world.rows(
            "UPDATE published_file SET comicinfo_title = 'Changed' WHERE series_id = %s RETURNING id", sid
        )
    )
    # 3. chapter
    assert_dirtied(
        lambda: world.rows(
            "INSERT INTO chapter "
            "(series_id, kind, identity, number, download_path, stage, status, discovered_at, updated_at) "
            "VALUES (%s, 'download', '[\"\",null,\"\",\"99\",\"\"]', 99.0, 'downloads/t.cbz', 'validate', "
            "'ready', '2026-01-01', '2026-01-01') RETURNING id",
            sid,
        )
    )
    ((cid,),) = world.rows("SELECT id FROM chapter WHERE download_path = 'downloads/t.cbz'")
    # 4. volume_cover (resolves series_id via chapter)
    assert_dirtied(
        lambda: world.rows(
            "INSERT INTO volume_cover (chapter_id, path, sha256, volume) "
            "VALUES (%s, 'c.jpg', 's', '1') RETURNING chapter_id",
            cid,
        )
    )
    # 5. series_volume_cover
    assert_dirtied(
        lambda: world.rows(
            "INSERT INTO series_volume_cover (series_id, volume, source_url, path, sha256) "
            "VALUES (%s, 1, 'https://example.invalid/v1.jpg', 'v1.jpg', 's') RETURNING series_id",
            sid,
        )
    )
    # 6. volume_cover_wanted
    assert_dirtied(
        lambda: world.rows(
            "INSERT INTO volume_cover_wanted (series_id, volume) VALUES (%s, 2) RETURNING series_id", sid
        )
    )
    # 7. naming_edit
    assert_dirtied(
        lambda: world.rows(
            "INSERT INTO naming_edit (series_id, season, side, number, title, edited_at) "
            "VALUES (%s, NULL, false, 1, 'Edited', '2026-01-01') RETURNING series_id",
            sid,
        )
    )
    # 8. series (tracked columns) + DELETE paths (volume_cover, naming_edit)
    assert_dirtied(lambda: world.rows("UPDATE series SET naming_basis = 'override' WHERE id = %s RETURNING id", sid))
    assert_dirtied(lambda: world.rows("UPDATE series SET baseline_at = '2026-01-02' WHERE id = %s RETURNING id", sid))
    assert_dirtied(lambda: world.rows("DELETE FROM volume_cover WHERE chapter_id = %s RETURNING chapter_id", cid))
    assert_dirtied(lambda: world.rows("DELETE FROM naming_edit WHERE series_id = %s RETURNING series_id", sid))


@budget(load="db", seconds=30)
def test_volume_error_leaves_series_dirty_for_next_export(world, monkeypatch):
    library(world)
    world.run(export)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    world.rows(
        "UPDATE series_naming SET dirty = true, dirty_seq = dirty_seq + 1 WHERE series_id = %s RETURNING series_id", sid
    )
    fail_once = True
    real_inputs = rewrite.chapter_names.inputs

    def bad_vol(ctx, series, *args, **kwargs):
        nonlocal fail_once
        if fail_once:
            fail_once = False
            msg = "fractional volume"
            raise rewrite.volumes.VolumeError(msg)
        return real_inputs(ctx, series, *args, **kwargs)

    monkeypatch.setattr(rewrite.chapter_names, "inputs", bad_vol)
    # Force hash mismatch so _plan -> chapter_names.inputs runs
    world.rows("UPDATE series_naming SET naming_hash = 'stale' WHERE series_id = %s RETURNING series_id", sid)
    world.run(export)
    ((dirty,),) = world.rows("SELECT dirty FROM series_naming WHERE series_id = %s", sid)
    assert dirty is True, "VolumeError leaves dirty=true so the next export retries"
    world.run(export)
    ((dirty2,),) = world.rows("SELECT dirty FROM series_naming WHERE series_id = %s", sid)
    assert dirty2 is False, "retry clears dirty once VolumeError is gone"


@budget(load="db", seconds=30)
def test_compare_runs_plan_and_override_reads_without_holding_write_lock(world, monkeypatch):
    library(world)
    write_lock_free: list[bool] = []
    real_inputs = rewrite.chapter_names.inputs

    def spy_inputs(ctx, series, *args, **kwargs):
        with closing(db.connect(world.cfg)) as other:
            got = other.execute("SELECT pg_try_advisory_lock(%s)", (db.WRITE_LOCK,)).fetchone()
            assert got is not None
            if got[0]:
                other.execute("SELECT pg_advisory_unlock(%s)", (db.WRITE_LOCK,))
            write_lock_free.append(bool(got[0]))
        return real_inputs(ctx, series, *args, **kwargs)

    monkeypatch.setattr(rewrite.chapter_names, "inputs", spy_inputs)
    world.run(export)
    assert write_lock_free == [True], "_plan runs in a REPEATABLE READ snapshot without holding WRITE_LOCK"


@budget(load="db", seconds=30)
def test_concurrent_dirty_during_snapshot_aborts_commit_without_clearing_dirty(world, monkeypatch):
    library(world)
    world.run(export)
    override(world, {1: "1", 2: "2-"})
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    real_inputs = rewrite.chapter_names.inputs
    mutated = False

    def race_during_plan(ctx, series, *args, **kwargs):
        nonlocal mutated
        result = real_inputs(ctx, series, *args, **kwargs)
        if not mutated:
            mutated = True
            with closing(db.connect(world.cfg)) as other, db.transaction(other):
                other.execute(
                    "INSERT INTO volume_cover_wanted (series_id, volume) VALUES (%s, 99) ON CONFLICT DO NOTHING",
                    (sid,),
                )
        return result

    monkeypatch.setattr(rewrite.chapter_names, "inputs", race_during_plan)
    with closing(db.connect(world.cfg)) as conn:
        rewrite.compare(world.context(conn, "export"))
    ((dirty,),) = world.rows("SELECT dirty FROM series_naming WHERE series_id = %s", sid)
    assert dirty is True, "concurrent dirty aborts commit cleanly without clearing dirty=true"
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'rewrite'") == [(0,)], "no stale rewrites queued"


def changed_before_the_snapshot(world, monkeypatch, update, params):
    """Run update on another connection once compare has read its candidates, before the series' snapshot."""
    real = rewrite.rewrite_covers.fill_states

    def then_update(ctx, series):
        known = real(ctx, series)
        with closing(db.connect(world.cfg)) as other, db.transaction(other):
            other.execute(update, params)
        return known

    monkeypatch.setattr(rewrite.rewrite_covers, "fill_states", then_update)


@budget(load="db", seconds=30)
def test_a_basis_changed_after_the_candidates_are_read_is_the_one_compared(world, monkeypatch):
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    world.rows("UPDATE series_naming SET dirty = true WHERE series_id = %s RETURNING series_id", sid)
    changed_before_the_snapshot(
        world, monkeypatch, "UPDATE series SET naming_basis = %s WHERE id = %s", (naming.SIDE_DEFAULT, sid)
    )
    real_inputs, real_hash, planned, hashed = rewrite.chapter_names.inputs, rewrite.__dict__["_hash"], [], []

    def spy_inputs(ctx, series, *args, **kwargs):
        planned.append(series["naming_basis"])
        return real_inputs(ctx, series, *args, **kwargs)

    def spy_hash(ctx, series):
        hashed.append(series["naming_basis"])
        return real_hash(ctx, series)

    monkeypatch.setattr(rewrite.chapter_names, "inputs", spy_inputs)
    monkeypatch.setattr(rewrite, "_hash", spy_hash)
    with closing(db.connect(world.cfg)) as conn:
        rewrite.compare(world.context(conn, "export"))
    assert (hashed, planned) == ([naming.SIDE_DEFAULT], [naming.SIDE_DEFAULT]), (
        "the series is hashed and planned as the snapshot reads it"
    )
    assert world.rows("SELECT dirty FROM series_naming WHERE series_id = %s", sid) == [(False,)], "compared whole"


@budget(load="db", seconds=30)
def test_a_rules_key_changed_after_the_override_file_was_read_leaves_the_series_dirty(world, monkeypatch):
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    world.rows("UPDATE series_naming SET dirty = true WHERE series_id = %s RETURNING series_id", sid)
    changed_before_the_snapshot(world, monkeypatch, "UPDATE series SET rules_key = 'Another Key' WHERE id = %s", (sid,))
    with closing(db.connect(world.cfg)) as conn:
        rewrite.compare(world.context(conn, "export"))
    assert world.rows("SELECT dirty FROM series_naming WHERE series_id = %s", sid) == [(True,)], (
        "compared next run, with the new key's override file"
    )


@budget(load="db", seconds=30)
def test_a_series_no_longer_ok_when_its_snapshot_starts_is_not_compared(world, monkeypatch):
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    world.rows("UPDATE series_naming SET dirty = true WHERE series_id = %s RETURNING series_id", sid)
    changed_before_the_snapshot(world, monkeypatch, "UPDATE series SET status = 'needs_human' WHERE id = %s", (sid,))
    with closing(db.connect(world.cfg)) as conn:
        rewrite.compare(world.context(conn, "export"))
    assert world.rows("SELECT dirty FROM series_naming WHERE series_id = %s", sid) == [(True,)], (
        "compared once it is ok again"
    )


@budget(load="db", seconds=30)
def test_state_reset_clears_naming_meta_and_recompares_all_series(world):
    library(world)
    world.run(export)
    assert world.rows("SELECT key FROM meta WHERE key IN ('naming_code', 'naming_overrides_stat') ORDER BY key") == [
        ("naming_code",),
        ("naming_overrides_stat",),
    ]
    with closing(db.connect(world.cfg)) as conn:
        workflow.reset(conn)
    assert world.rows("SELECT key FROM meta WHERE key IN ('naming_code', 'naming_overrides_stat')") == []
    assert world.rows("SELECT count(*) FROM series_naming") == [(0,)]
    world.run(export)
    assert world.rows("SELECT dirty FROM series_naming") == [(False,)], "next export compares all series cleanly"


@budget(load="db", seconds=30)
def test_metadata_rewrite_with_missing_staged_file_is_cleared_and_recompared(world, monkeypatch):
    library(world)
    world.rows(
        """INSERT INTO naming_edit (series_id, season, side, number, title, edited_at)
        SELECT id, NULL, false, '1', 'Renamed', '2026-01-01T00:00:00+00:00' FROM series WHERE origin = 'kavita'
        RETURNING series_id"""
    )
    with monkeypatch.context() as m:
        m.setattr(export.rewrite, "finish_all", lambda _ctx: set())
        world.run(export)
    ((file_id, staged),) = world.rows(
        "SELECT id, pending_staged FROM published_file WHERE pending_path IS NOT NULL AND pending_copy IS NULL"
    )
    config.to_local(world.cfg, staged).unlink()
    world.run(export)
    assert world.rows("SELECT pending_path, pending_attempts FROM published_file WHERE id = %s", file_id) == [
        (None, 0)
    ], "a metadata rewrite with missing staged file is cleared cleanly"
    world.run(export)
    assert world.rows("SELECT comicinfo_title FROM published_file WHERE id = %s", file_id) == [("Renamed",)], (
        "the next export re-compares and completes the metadata rewrite"
    )


@budget(load="db", seconds=15)
def test_publish_refuses_to_reuse_a_gone_files_busy_row(world):
    """publish.run returns NeedsHuman without moving staged when a gone file's row is FILE_BUSY."""
    library(world)
    ((sid, fid),) = world.rows(
        "SELECT series_id, id FROM published_file WHERE library_path = %s", f"library/{SERIES}/Ch.3.cbz"
    )
    target = world.library / SERIES / "Ch.3.cbz"
    target.unlink()
    stale_staged = config.abs_path(world.cfg["paths"]["staging"]) / "stale-rewrite.cbz"
    stale_staged.write_bytes(cbz(pages=4, seed="stale"))
    world.rows(
        """UPDATE published_file
        SET pending_path = %s, pending_staged = 'staging/stale-rewrite.cbz', pending_size = %s, pending_step = 0
        WHERE id = %s RETURNING id""",
        f"library/{SERIES}/Vol.2 Ch.3.cbz",
        stale_staged.stat().st_size,
        fid,
    )
    new_staged = config.abs_path(world.cfg["paths"]["staging"]) / "new-ch3.cbz"
    new_staged.write_bytes(cbz(pages=4, seed="new3"))
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, download_path,
            content_digest, staged_path, staged_size, library_path, comicinfo_series, comicinfo_number, naming_kind,
            naming_volume_source, convert_result, discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,3,""]', 3, 'publish', 'claimed', 'export', 'downloads/Src/S/Ch.3.cbz',
            'digest3', 'staging/new-ch3.cbz', %s, %s, %s, '3', 'main', 'none', '{"cover":null,"reshape":null}',
            '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
        new_staged.stat().st_size,
        f"library/{SERIES}/Ch.3.cbz",
        SERIES,
    )
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        chapter = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        outcome = publish.run(ctx, chapter)
    assert isinstance(outcome, workflow.NeedsHuman), f"expected NeedsHuman on busy gone row, got {outcome!r}"
    assert "open work" in outcome.reason
    assert new_staged.exists(), "staged file is untouched when publish refuses"
    assert not target.exists(), "library target is not written when publish refuses"


@budget(load="db", seconds=15)
def test_publish_reusing_a_gone_files_row_resets_every_published_file_column(world):
    """publish.run reusing a gone file's idle row resets every non-PK column cleanly."""
    library(world)
    ((sid, fid),) = world.rows(
        "SELECT series_id, id FROM published_file WHERE library_path = %s", f"library/{SERIES}/Ch.3.cbz"
    )
    target = world.library / SERIES / "Ch.3.cbz"
    target.unlink()
    world.rows(
        """UPDATE published_file
        SET joined_parts = 3, wait_charges = 2, pending_attempts = 4,
            carry_pages_read = 5, carry_old_pages = 10, carry_new_pages = 10,
            carry_page_shift = 1, carry_kavita_modified = '2026-01-01T00:00:00',
            original = 'retention/Src/S/old.cbz', previous = 'retention/library-files/S/prev.cbz',
            previous_values = '{"before": {}}'::jsonb, take_chapter = 77
        WHERE id = %s RETURNING id""",
        fid,
    )
    new_staged = config.abs_path(world.cfg["paths"]["staging"]) / "fresh-ch3.cbz"
    new_staged.write_bytes(cbz(pages=4, seed="fresh3"))
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, download_path,
            content_digest, staged_path, staged_size, library_path, comicinfo_series, comicinfo_number, naming_kind,
            naming_volume_source, convert_result, discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,3,""]', 3, 'publish', 'claimed', 'export', 'downloads/Src/S/Ch.3.cbz',
            'digest-fresh3', 'staging/fresh-ch3.cbz', %s, %s, %s, '3', 'main', 'none', '{"cover":null,"reshape":null}',
            '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
        new_staged.stat().st_size,
        f"library/{SERIES}/Ch.3.cbz",
        SERIES,
    )
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            series_key = db.one_row(conn, "SELECT rules_key FROM series WHERE id = %s", (sid,))[0] or f"s{sid}"
            dossier_store.save_dossier(
                conn,
                dossier_store.DossierDraft(
                    series_key=series_key,
                    chapter_id=cid,
                    content_digest="digest-fresh3",
                    decided_at="2026-01-01T00:00:00+00:00",
                    rounds=1,
                    units=0,
                    proposals=0,
                    natures={},
                    resolutions={},
                    segment_version=1,
                    ocr_version=None,
                    document=json.loads(json.dumps({"edit": edit.empty_edit()})),
                ),
            )
        ctx = world.context(conn, "export")
        chapter = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        outcome = publish.run(ctx, chapter)
        assert isinstance(outcome, workflow.Done), f"expected Done, got {outcome!r}"
        with db.transaction(conn):
            assert outcome.record is not None
            outcome.record(conn)
        row = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (fid,))
        all_cols = {
            r[0]
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = 'published_file'"
            ).fetchall()
        }
    assert set(row.keys()) == all_cols
    reset_to_none = (
        "joined_parts",
        "indexed_since",
        "pending_error",
        "original",
        "previous",
        "previous_values",
        "unedited",
        "take_chapter",
        *rewrite.PENDING,
        *rewrite.CARRY,
    )
    for col in reset_to_none:
        assert row[col] is None, f"published_file.{col} was not reset: {row[col]!r}"
    assert row["wait_charges"] == 0, f"wait_charges was not reset: {row['wait_charges']!r}"
    assert row["pending_attempts"] == 0, f"pending_attempts was not reset: {row['pending_attempts']!r}"
    assert row["state"] == "unconfirmed"
    assert row["junk_chapter"] is None
    assert row["junk_dossier"] is not None


@budget(load="db", seconds=15)
def test_staged_gone_before_step_retained_does_not_treat_unchanged_target_as_renamed(world):
    """_staged_gone before STEP_RETAINED never treats unchanged target as renamed; samefile with previous too."""
    library(world)
    ((fid, lib_path),) = world.rows(
        "SELECT id, library_path FROM published_file WHERE library_path LIKE %s", "%Ch.1.cbz"
    )
    target = config.to_local(world.cfg, lib_path)
    size = target.stat().st_size
    # Case 1: step = 0 (< STEP_RETAINED), same-name target already matches pending_size & Volume.
    # Unlinking staged must NOT mark it STEP_RENAMED; non-copy rewrite is dropped cleanly.
    world.rows(
        """UPDATE published_file
        SET pending_path = %s, pending_staged = 'staging/missing-1.cbz', pending_size = %s,
            pending_volume = comicinfo_volume, pending_title = comicinfo_title, pending_step = 0
        WHERE id = %s RETURNING id""",
        lib_path,
        size,
        fid,
    )
    with closing(db.connect(world.cfg)) as conn:
        finished = rewrite.finish_all(world.context(conn, "export"))
    assert finished == {fid}
    assert world.rows("SELECT pending_path, indexed_since FROM published_file WHERE id = %s", fid) == [(None, None)], (
        "step < STEP_RETAINED with missing staged must drop the rewrite, NOT settle it as renamed"
    )

    # Case 2: step = STEP_RETAINED, pending_previous hard-linked to target (target.samefile(kept) is True).
    kept = retention.put_library(world.cfg, target)
    assert kept is not None
    world.rows(
        """UPDATE published_file
        SET pending_path = %s, pending_staged = 'staging/missing-2.cbz', pending_size = %s,
            pending_volume = comicinfo_volume, pending_title = comicinfo_title,
            pending_step = %s, pending_previous = %s
        WHERE id = %s RETURNING id""",
        lib_path,
        size,
        rewrite.STEP_RETAINED,
        config.to_stored(world.cfg, kept),
        fid,
    )
    with closing(db.connect(world.cfg)) as conn:
        rewrite.finish_all(world.context(conn, "export"))
    assert world.rows("SELECT pending_path, indexed_since FROM published_file WHERE id = %s", fid) == [(None, None)], (
        "target.samefile(pending_previous) proves the rename never ran"
    )


@budget(load="db", seconds=15)
def test_export_rewrite_helpers_respect_series_only_scope(world):
    """finish_all, restore_all, refresh_covers, waiting, charge_waits, touch_waiting, request_scan keep SCOPE."""
    library(world)
    world.cfg["series"]["only"] = ["OtherSeriesOnly"]
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    rows = world.rows("SELECT id, library_path FROM published_file WHERE series_id = %s ORDER BY id", sid)
    assert len(rows) >= 3
    (fid1, path1), (fid2, _), (fid3, _) = rows[:3]
    world.rows("UPDATE series SET scan_due = 1 WHERE id = %s RETURNING id", sid)
    world.rows(
        """UPDATE published_file
        SET pending_path = %s, pending_staged = 'staging/out-of-scope.cbz', pending_size = 10,
            pending_volume = comicinfo_volume, pending_title = comicinfo_title, pending_step = 0
        WHERE id = %s RETURNING id""",
        path1,
        fid1,
    )
    world.rows(
        "UPDATE published_file SET indexed_since = '2020-01-01T00:00:00+00:00' WHERE id = %s RETURNING id",
        fid2,
    )
    world.rows("UPDATE published_file SET carry_cover = true WHERE id = %s RETURNING id", fid3)
    scans_before = len([w for w in world.kavita.writes if w[0] == "scan_library"])
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        assert rewrite.finish_all(ctx) == set()
        assert rewrite.waiting(ctx) == 0
        with db.transaction(conn):
            assert rewrite.charge_waits(ctx, "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00") == 0
        assert rewrite.touch_waiting(ctx, "2026-01-01T00:00:00+00:00") == 0
        rewrite.restore_all(ctx)
        rewrite.refresh_covers(ctx)
        export.request_scan(ctx)
    assert len([w for w in world.kavita.writes if w[0] == "scan_library"]) == scans_before
    assert world.rows("SELECT scan_due FROM series WHERE id = %s", sid) == [(1,)]
    assert world.rows("SELECT indexed_since IS NOT NULL, wait_charges FROM published_file WHERE id = %s", fid2) == [
        (True, 0)
    ]
    assert world.rows("SELECT carry_cover FROM published_file WHERE id = %s", fid3) == [(True,)]


@budget(load="db", seconds=15)
def test_rewrite_hash_changes_on_same_path_redownload_and_wanted_cover_limit(world):
    """Rewrite naming_hash covers download metadata at the same path and volume_cover_wanted attempt limit."""
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, source, stage, status, download_path,
            comicinfo_title, discovered_at, updated_at)
        VALUES (%s, 'download', '10', 10, 'S', 'junk', 'ready', 'downloads/S/Solo/Ch10.cbz',
            'Old Title', '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
    )
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        rewrite.compare(ctx)
        h1 = db.one_row(conn, "SELECT naming_hash FROM series_naming WHERE series_id = %s", (sid,))[0]
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET comicinfo_title = 'New Title' WHERE id = %s", (cid,))
            conn.execute(
                "UPDATE series_naming SET dirty = true, dirty_seq = dirty_seq + 1 WHERE series_id = %s", (sid,)
            )
        rewrite.compare(ctx)
        h2 = db.one_row(conn, "SELECT naming_hash FROM series_naming WHERE series_id = %s", (sid,))[0]
        assert h2 != h1, "changing comicinfo_title at the same download_path must change naming_hash"
        with db.transaction(conn):
            conn.execute(
                "INSERT INTO volume_cover_wanted (series_id, volume, attempts) VALUES (%s, 1, %s)",
                (sid, world.cfg["workflow"]["attempt_limit"]),
            )
            conn.execute(
                "UPDATE series_naming SET dirty = true, dirty_seq = dirty_seq + 1 WHERE series_id = %s", (sid,)
            )
        rewrite.compare(ctx)
        h3 = db.one_row(conn, "SELECT naming_hash FROM series_naming WHERE series_id = %s", (sid,))[0]
        assert h3 != h2, "volume_cover_wanted reaching attempt_limit must change naming_hash"


@budget(load="pure")
def test_copy_shift_returns_zero_when_old_pages_is_zero():
    """Verifies copy_shift guards against zero old_pages and scales non-zero counts."""
    assert rewrite.copy_shift(5, 0, 10) == 0
    assert rewrite.copy_shift(4, 8, 12) == 2


@budget(load="db", seconds=15)
def test_restore_all_handles_unread_fully_read_clamping_and_same_name_downshift(world, monkeypatch):
    """Checks restore_all for unread, already-read, clamped shifts, seen-page fallback, and exact-page downshift."""
    kid = library(world)
    ((fid1,), (fid2,), (fid3,)) = world.rows("SELECT id FROM published_file ORDER BY id")
    by_name = {f["path"].name: f for f in world.kavita.series_files(kid)}
    for fid, name in ((fid1, "Vol.1 Ch.1.cbz"), (fid2, "Vol.1 Ch.2.cbz"), (fid3, "Ch.3.cbz")):
        world.rows("UPDATE published_file SET size = %s WHERE id = %s RETURNING id", by_name[name]["bytes"], fid)
    calls: list[tuple[str, tuple[object, ...]]] = []

    def rec_mark_read(series_id, chapter_ids):
        calls.append(("mark_read", (series_id, list(chapter_ids))))

    def rec_save(series_id, volume_id, chapter_id, pages):
        calls.append(("save", (series_id, volume_id, chapter_id, pages)))

    # Case 1: fid1 unread (read=0, old_pages=0), fid2 already fully read in Kavita, fid3 shifted below 1 -> clamped to 1
    read(world, kid, "Vol.1 Ch.2.cbz", 4)
    monkeypatch.setattr(world.kavita, "mark_read", rec_mark_read)
    monkeypatch.setattr(world.kavita, "save_progress", rec_save)
    world.rows(
        """UPDATE published_file
        SET indexed_since = '2020-01-01T00:00:00+00:00', carry_pages_read = 0, carry_old_pages = 0,
            carry_new_pages = 4, carry_page_shift = 1, carry_kavita_modified = NULL
        WHERE id = %s RETURNING id""",
        fid1,
    )
    world.rows(
        """UPDATE published_file
        SET indexed_since = '2020-01-01T00:00:00+00:00', carry_pages_read = 4, carry_old_pages = 4,
            carry_new_pages = 4, carry_page_shift = 0, carry_kavita_modified = '2020-01-01T00:00:00'
        WHERE id = %s RETURNING id""",
        fid2,
    )
    world.rows(
        """UPDATE published_file
        SET indexed_since = '2020-01-01T00:00:00+00:00', carry_pages_read = 1, carry_old_pages = 4,
            carry_new_pages = 4, carry_page_shift = -3, carry_kavita_modified = '2020-01-01T00:00:00'
        WHERE id = %s RETURNING id""",
        fid3,
    )
    with closing(db.connect(world.cfg)) as conn:
        rewrite.restore_all(world.context(conn, "export"))
    ch3 = next(f for f in world.kavita.series_files(kid) if f["path"].name == "Ch.3.cbz")
    assert calls == [("save", (kid, ch3["volume_id"], ch3["chapter_id"], 1))], (
        "unread and already-read make no Kavita calls; negative shift clamps to 1"
    )

    # Case 2: fid1 shift above seen pages with carry_new_pages=None clamps to seen['pages'];
    # fid2 same-name downshift (read=3, shift=-1 -> want=2) writes when Kavita holds 3, skips when Kavita holds 4
    monkeypatch.undo()
    read(world, kid, "Vol.1 Ch.2.cbz", 3)
    read(world, kid, "Ch.3.cbz", 4)
    calls.clear()
    monkeypatch.setattr(world.kavita, "mark_read", rec_mark_read)
    monkeypatch.setattr(world.kavita, "save_progress", rec_save)
    world.rows(
        """UPDATE published_file
        SET indexed_since = '2020-01-01T00:00:00+00:00', carry_pages_read = 3, carry_old_pages = 4,
            carry_new_pages = NULL, carry_page_shift = 5, carry_kavita_modified = '2020-01-01T00:00:00'
        WHERE id = %s RETURNING id""",
        fid1,
    )
    world.rows(
        """UPDATE published_file
        SET indexed_since = '2020-01-01T00:00:00+00:00', carry_pages_read = 3, carry_old_pages = 4,
            carry_new_pages = 4, carry_page_shift = -1, carry_kavita_modified = '2020-01-01T00:00:00'
        WHERE id = %s RETURNING id""",
        fid2,
    )
    world.rows(
        """UPDATE published_file
        SET indexed_since = '2020-01-01T00:00:00+00:00', carry_pages_read = 3, carry_old_pages = 4,
            carry_new_pages = 4, carry_page_shift = -1, carry_kavita_modified = '2020-01-01T00:00:00'
        WHERE id = %s RETURNING id""",
        fid3,
    )
    with closing(db.connect(world.cfg)) as conn:
        rewrite.restore_all(world.context(conn, "export"))
    ch1 = next(f for f in world.kavita.series_files(kid) if f["path"].name == "Vol.1 Ch.1.cbz")
    ch2 = next(f for f in world.kavita.series_files(kid) if f["path"].name == "Vol.1 Ch.2.cbz")
    assert calls == [
        ("save", (kid, ch1["volume_id"], ch1["chapter_id"], 4)),
        ("save", (kid, ch2["volume_id"], ch2["chapter_id"], 2)),
    ], "clamps to seen['pages'] when carry_new_pages is None, and lowers only when Kavita holds exact snapshot page"


@budget(load="db", seconds=15)
def test_file_fields_merges_web_links_pops_volume_when_none_and_drops_invalid_fields(world):
    """Checks file_fields merges deduplicated Web links, removes Volume when None, and drops bad fields."""
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
                VALUES (%s, 'mangabaka', 'series', %s::jsonb, 'h', '2026-01-01')
                ON CONFLICT (series_id, source, kind) DO UPDATE SET payload = excluded.payload""",
                (sid, '{"canonical_url": "https://series.example/1"}'),
            )
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (sid,))
        old = comicinfo(
            Series=SERIES,
            Number=1,
            Volume=1,
            Year="not-a-year",
            Web="https://series.example/1 https://chapter.example/3",
        ).encode("utf-8")
        fields = rewrite.file_fields(world.context(conn, "export"), series, old, None)
    assert fields["Web"] == "https://series.example/1 https://chapter.example/3"
    assert "Volume" not in fields
    assert "Year" not in fields


@budget(load="db", seconds=15)
def test_drop_and_retry_refuse_missing_or_non_stuck_rows(world):
    """Verifies drop and retry raise Refused for missing rows and non-stuck rewrites."""
    library(world)
    ((fid,),) = world.rows("SELECT id FROM published_file ORDER BY id LIMIT 1")
    with closing(db.connect(world.cfg)) as conn:
        with pytest.raises(workflow.Refused, match="no stuck rewrite"):
            rewrite.drop(conn, 999999, 3)
        with pytest.raises(workflow.Refused, match="no failed rewrite"):
            rewrite.retry(conn, 999999)
        with db.transaction(conn):
            conn.execute(
                "UPDATE published_file SET pending_path = library_path, pending_staged = 'staging/s.cbz',"
                " pending_size = 10, pending_step = 0, pending_attempts = 1 WHERE id = %s",
                (fid,),
            )
        with pytest.raises(workflow.Refused, match="no stuck rewrite"):
            rewrite.drop(conn, fid, 3)
        with db.transaction(conn):
            conn.execute(
                "UPDATE published_file SET pending_path = NULL, pending_staged = NULL, pending_size = NULL,"
                " pending_step = NULL, pending_attempts = 0, indexed_since = '2026-01-01' WHERE id = %s",
                (fid,),
            )
        with pytest.raises(workflow.Refused, match="no stuck rewrite"):
            rewrite.drop(conn, fid, 3)


@budget(load="db", seconds=15)
def test_finish_skips_completed_retention_step_and_handles_zero_retention(world):
    """Ensures finish does not re-link into retention at STEP_RETAINED and handles retention_days=0."""
    library(world)
    ((fid, lib_path),) = world.rows("SELECT id, library_path FROM published_file WHERE library_path LIKE '%Ch.3.cbz'")
    staged = config.abs_path(world.cfg["paths"]["staging"]) / "step2-test.cbz"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(cbz(pages=4, seed="step2", comicinfo=comicinfo(Series=SERIES, Number=3, Volume=2)))
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """UPDATE published_file
                SET pending_path = %s, pending_staged = %s, pending_size = %s,
                    pending_volume = '2', pending_step = %s
                WHERE id = %s""",
                (lib_path, config.to_stored(world.cfg, staged), staged.stat().st_size, rewrite.STEP_RETAINED, fid),
            )
        row = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (fid,))
        rewrite.finish(world.context(conn, "export"), row)
    kept_dir = config.abs_path(world.cfg["paths"]["retention"]) / "library-files" / SERIES
    assert not kept_dir.exists() or list(kept_dir.glob("*.cbz")) == [], "STEP_RETAINED must not re-link into retention"

    world.cfg["export"]["retention_days"] = 0
    staged2 = config.abs_path(world.cfg["paths"]["staging"]) / "zero-ret.cbz"
    staged2.write_bytes(cbz(pages=4, seed="zero-ret", comicinfo=comicinfo(Series=SERIES, Number=3, Volume=3)))
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """UPDATE published_file
                SET pending_path = %s, pending_staged = %s, pending_size = %s,
                    pending_volume = '3', pending_step = 0, indexed_since = NULL
                WHERE id = %s""",
                (lib_path, config.to_stored(world.cfg, staged2), staged2.stat().st_size, fid),
            )
        row2 = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (fid,))
        rewrite.finish(world.context(conn, "export"), row2)
        assert db.one_row(conn, "SELECT comicinfo_volume FROM published_file WHERE id = %s", (fid,))[0] == "3"


@budget(load="fs")
def test_is_new_checks_missing_size_and_title_removal(tmp_path):
    """Checks is_new returns False for missing or wrong-size targets and verifies removed title fallback."""
    cfg = site_cfg(tmp_path)
    lib = config.abs_path(cfg["paths"]["library"]) / SERIES
    lib.mkdir(parents=True, exist_ok=True)
    missing = lib / "Missing.cbz"
    row_missing = db.row(
        pending_size=10, pending_title=None, comicinfo_title=None, comicinfo_number="3", pending_volume="2"
    )
    assert rewrite.is_new(missing, row_missing) is False

    target = lib / "Ch.3.cbz"
    data = cbz(pages=2, seed="t", comicinfo=comicinfo(Series=SERIES, Number=3, Volume=2, Title="Chapter 3"))
    target.write_bytes(data)
    row_untitle = db.row(
        pending_size=len(data),
        pending_title=None,
        comicinfo_title="Old Custom Title",
        comicinfo_number="3",
        pending_volume="2",
    )
    assert rewrite.is_new(target, row_untitle) is True
    row_wrong_size = db.row(
        pending_size=len(data) + 1,
        pending_title=None,
        comicinfo_title="Old Custom Title",
        comicinfo_number="3",
        pending_volume="2",
    )
    assert rewrite.is_new(target, row_wrong_size) is False


@budget(load="db", seconds=15)
def test_restore_all_and_refresh_covers_continue_past_skipped_unready_or_failing_rows(world, monkeypatch):
    """Ensures restore_all and refresh_covers continue to subsequent rows after skip, equal-time, or failure."""
    kid = library(world)
    rows = world.rows("SELECT id, library_path, size FROM published_file ORDER BY id")
    (fid1, _path1, _), (fid2, _path2, _), (fid3, _path3, _) = rows
    ch2 = next(f for f in world.kavita.series_files(kid) if f["path"].name == "Vol.1 Ch.2.cbz")
    # fid1 skipped, fid2 has exact same carry_kavita_modified (not strictly later), fid3 ready to restore
    world.rows("UPDATE published_file SET size = %s WHERE id = %s RETURNING id", ch2["bytes"], fid2)
    world.rows(
        """UPDATE published_file
        SET indexed_since = '2020-01-01T00:00:00+00:00', carry_pages_read = 3, carry_old_pages = 4,
            carry_new_pages = 4, carry_page_shift = 0, carry_kavita_modified = '2020-01-01T00:00:00'
        WHERE id = %s RETURNING id""",
        fid1,
    )
    world.rows(
        """UPDATE published_file
        SET indexed_since = '2020-01-01T00:00:00+00:00', carry_pages_read = 3, carry_old_pages = 4,
            carry_new_pages = 4, carry_page_shift = 0, carry_kavita_modified = %s
        WHERE id = %s RETURNING id""",
        ch2["modified"],
        fid2,
    )
    world.rows(
        """UPDATE published_file
        SET indexed_since = '2020-01-01T00:00:00+00:00', carry_pages_read = 3, carry_old_pages = 4,
            carry_new_pages = 4, carry_page_shift = 0, carry_kavita_modified = '2020-01-01T00:00:00'
        WHERE id = %s RETURNING id""",
        fid3,
    )
    with closing(db.connect(world.cfg)) as conn:
        rewrite.restore_all(world.context(conn, "export"), skip={fid1})
    assert world.rows("SELECT id, indexed_since IS NULL FROM published_file ORDER BY id") == [
        (fid1, False),
        (fid2, False),
        (fid3, True),
    ]

    # refresh_covers continues past 1 failing series to refresh the second
    kid2 = kid + 1
    with closing(db.connect(world.cfg)) as conn:
        sid2 = add_series(conn, "Second Series", status="ok")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = %s WHERE id = %s", (kid2, sid2))
            fid_s2 = db.one_row(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, state, size, origin,
                    comicinfo_series, comicinfo_number, carry_cover)
                VALUES (%s, 'library/Second Series/Ch.1.cbz', '["", null, "", "1", ""]', 'confirmed', 100, 'pipeline',
                    'Second Series', '1', true)
                RETURNING id""",
                (sid2,),
            )[0]
    world.rows(
        "UPDATE published_file SET carry_cover = true, indexed_since = NULL WHERE id = %s RETURNING id",
        fid3,
    )
    world.rows("UPDATE published_file SET indexed_since = NULL WHERE id IN (%s, %s) RETURNING id", fid1, fid2)
    attempted: list[int] = []
    refreshed: list[int] = []

    def flaky_refresh(_lib_id, series_id):
        attempted.append(series_id)
        if series_id == kid:
            raise rewrite.http.HttpError(500, "http://kavita/refresh", b"boom")
        refreshed.append(series_id)

    monkeypatch.setattr(world.kavita, "refresh_covers", flaky_refresh)
    with closing(db.connect(world.cfg)) as conn:
        rewrite.refresh_covers(world.context(conn, "export"))
    assert attempted == [kid, kid2]
    assert refreshed == [kid2]
    assert world.rows("SELECT id, carry_cover FROM published_file WHERE id IN (%s, %s) ORDER BY id", fid3, fid_s2) == [
        (fid3, True),
        (fid_s2, None),
    ]


@budget(load="db", seconds=15)
def test_compare_clears_dirty_at_exact_cap_and_continues_past_skipped_series(world):
    """Checks compare clears dirty when todo==room and advances past a series needing baseline."""
    library(world)
    ((sid1,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    with closing(db.connect(world.cfg)) as conn:
        sid_nb = add_series(conn, "Needs Baseline", status="ok")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = 999 WHERE id = %s", (sid_nb,))
    world.cfg["export"]["rewrites_open"] = 2
    override(world, {1: "1", 2: "2-"})
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        rewrite.compare(ctx)
        assert db.one_row(conn, "SELECT dirty FROM series_naming WHERE series_id = %s", (sid1,))[0] is False
        assert rewrite.open_count(conn) == 2


@budget(load="db", seconds=15)
def test_publish_run_is_idempotent_when_already_queued_or_indexed(world):
    """Verifies publish_run returns Done immediately when its rewrite is already queued or indexed."""
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    ((fid1, path1),) = world.rows(
        "SELECT id, library_path FROM published_file WHERE series_id = %s ORDER BY id LIMIT 1", sid
    )
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        with db.transaction(conn):
            conn.execute(
                "UPDATE published_file SET pending_path = %s, pending_staged = 'staging/s.cbz',"
                " pending_size = 10, pending_step = 0 WHERE id = %s",
                (path1, fid1),
            )
        ch = db.row(published_file_id=fid1, library_path=path1, staged_path="staging/s.cbz")
        assert isinstance(rewrite.publish_run(ctx, ch), workflow.Done)
        with db.transaction(conn):
            conn.execute(
                "UPDATE published_file SET pending_path = NULL, pending_staged = NULL, pending_size = NULL,"
                " pending_step = NULL, indexed_since = '2026-01-01' WHERE id = %s",
                (fid1,),
            )
        assert isinstance(rewrite.publish_run(ctx, ch), workflow.Done)


@budget(load="db", seconds=15)
def test_diff_orders_hand_edits_and_skips_unconfirmed_or_busy_files(world):
    """Checks diff sorts hand edits by (side, season, number) and omits busy or unconfirmed files from queued."""
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    ((_fid1,), (fid2,), (fid3,)) = world.rows("SELECT id FROM published_file ORDER BY id")
    override(world, {1: "1", 2: "2-"})
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO naming_edit (series_id, season, side, number, title, volume, edited_at) VALUES
                (%s, NULL, true, 1, 'Side1', NULL, '2026-01-01'),
                (%s, 2, false, 1, 'S2', NULL, '2026-01-01'),
                (%s, NULL, false, 2, 'Ch2', NULL, '2026-01-01'),
                (%s, NULL, false, 1, 'Ch1', NULL, '2026-01-01')""",
                (sid, sid, sid, sid),
            )
            conn.execute("UPDATE published_file SET state = 'unconfirmed' WHERE id = %s", (fid2,))
            conn.execute("UPDATE published_file SET pending_error = 'boom' WHERE id = %s", (fid3,))
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (sid,))
        queued, _wants, _unknown, _apart, edits = rewrite.diff(world.context(conn, "export"), series)
    assert [e[0] for e in edits] == ["1", "2", "S2 1", "side 1"]
    queued_paths = [q[0] for q in queued]
    assert f"library/{SERIES}/Vol.1 Ch.2.cbz" not in queued_paths, "unconfirmed file excluded"
    assert f"library/{SERIES}/Ch.3.cbz" not in queued_paths, "busy file excluded"


def _patch_posix_dir_fds(monkeypatch, real_platform: str, tracked: set[Path], events: list[tuple[str, Path]]) -> None:
    real_open, real_fsync, real_close = os.open, os.fsync, os.close
    dir_fds: dict[int, Path] = {}

    def track_open(path, flags, *args, **kwargs):
        p = Path(path)
        if p in tracked:
            fd = 9101 + len(dir_fds) if real_platform == "win32" else real_open(path, flags, *args, **kwargs)
            dir_fds[fd] = p
            return fd
        return real_open(path, flags, *args, **kwargs)

    def track_fsync(fd):
        if fd in dir_fds:
            events.append(("dir_fsync", dir_fds[fd]))
            if real_platform == "win32":
                return
        real_fsync(fd)

    def track_close(fd):
        if fd in dir_fds:
            dir_fds.pop(fd)
            if real_platform == "win32":
                return
        real_close(fd)

    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(os, "fsync", track_fsync)
    monkeypatch.setattr(os, "close", track_close)


def _track_posix_dir_fsync(monkeypatch, *folders: Path) -> list[tuple[str, Path]]:
    """Patch POSIX platform and os/Path hooks to record replace, link, unlink, and parent-folder fsync events."""
    events: list[tuple[str, Path]] = []
    real_platform = sys.platform
    real_replace, real_link, real_unlink = Path.replace, os.link, Path.unlink

    def track_replace(self, target):
        events.append(("replace", Path(target)))
        return real_replace(self, target)

    def track_link(src, dst, *args, **kwargs):
        events.append(("link", Path(dst)))
        return real_link(src, dst, *args, **kwargs)

    def track_unlink(self, *args, **kwargs):
        events.append(("unlink", Path(self)))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "replace", track_replace)
    monkeypatch.setattr(os, "link", track_link)
    monkeypatch.setattr(Path, "unlink", track_unlink)
    _patch_posix_dir_fds(monkeypatch, real_platform, set(folders), events)
    return events


@budget(load="db", seconds=15)
def test_publish_and_rewrite_finish_fsync_parent_folder_after_replace(world, monkeypatch):
    """publish.run uses place_new (link + both dir fsyncs); same-name rewrite.finish replaces and fsyncs."""
    library(world)
    ((sid, fid, lib_path),) = world.rows(
        "SELECT series_id, id, library_path FROM published_file WHERE library_path = %s",
        f"library/{SERIES}/Ch.3.cbz",
    )
    series_dir = world.library / SERIES
    staged_pub = config.abs_path(world.cfg["paths"]["staging"]) / "pub-ch4.cbz"
    events = _track_posix_dir_fsync(monkeypatch, series_dir, staged_pub.parent)

    # 1. publish.run (new file via archive.place_new)
    staged_pub.write_bytes(cbz(pages=4, seed="pub4"))
    target_pub = series_dir / "Ch.4.cbz"
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, download_path,
            content_digest, staged_path, staged_size, library_path, comicinfo_series, comicinfo_number, naming_kind,
            naming_volume_source, convert_result, discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,4,""]', 4, 'publish', 'claimed', 'export', 'downloads/Src/S/Ch.4.cbz',
            'digest4', 'staging/pub-ch4.cbz', %s, %s, %s, '4', 'main', 'none', '{"cover":null,"reshape":null}',
            '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
        staged_pub.stat().st_size,
        f"library/{SERIES}/Ch.4.cbz",
        SERIES,
    )
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        chapter = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        outcome = publish.run(ctx, chapter)
    assert isinstance(outcome, workflow.Done)
    assert events == [
        ("link", target_pub),
        ("dir_fsync", series_dir),
        ("unlink", staged_pub),
        ("dir_fsync", staged_pub.parent),
    ], "publish.run must link, fsync target dir, unlink staged, and fsync staging dir"

    # 2. rewrite.finish
    events.clear()
    staged_rw = config.abs_path(world.cfg["paths"]["staging"]) / "rw-ch3.cbz"
    staged_rw.write_bytes(cbz(pages=4, seed="rw3", comicinfo=comicinfo(Series=SERIES, Number=3, Volume=2)))
    target_rw = series_dir / "Ch.3.cbz"
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """UPDATE published_file
                SET pending_path = %s, pending_staged = %s, pending_size = %s,
                    pending_volume = '2', pending_step = %s
                WHERE id = %s""",
                (
                    lib_path,
                    config.to_stored(world.cfg, staged_rw),
                    staged_rw.stat().st_size,
                    rewrite.STEP_RETAINED,
                    fid,
                ),
            )
        row = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (fid,))
        rewrite.finish(world.context(conn, "export"), row)
    assert events == [("replace", target_rw), ("dir_fsync", series_dir)], (
        "rewrite.finish must fsync the series folder after replacing the library file"
    )

    # 3. rewrite.finish rename fsyncs parent folder after old.unlink()
    events.clear()
    staged_rn = config.abs_path(world.cfg["paths"]["staging"]) / "rw-ch3-rn.cbz"
    staged_rn.write_bytes(cbz(pages=4, seed="rw3rn", comicinfo=comicinfo(Series=SERIES, Number=3, Volume=2)))
    target_rn = series_dir / "Vol.2 Ch.3.cbz"
    old_rn = series_dir / "Ch.3.cbz"
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """UPDATE published_file
                SET pending_path = %s, pending_staged = %s, pending_size = %s,
                    pending_volume = '2', pending_step = %s
                WHERE id = %s""",
                (
                    config.to_stored(world.cfg, target_rn),
                    config.to_stored(world.cfg, staged_rn),
                    staged_rn.stat().st_size,
                    rewrite.STEP_RETAINED,
                    fid,
                ),
            )
        row = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (fid,))
        rewrite.finish(world.context(conn, "export"), row)
    assert events == [
        ("link", target_rn),
        ("dir_fsync", series_dir),
        ("unlink", staged_rn),
        ("dir_fsync", staged_rn.parent),
        ("unlink", old_rn),
        ("dir_fsync", old_rn.parent),
    ], "rewrite.finish rename must place_new then unlink old and fsync old's parent folder"


@budget(load="db", seconds=15)
def test_export_compare_turns_share_error_into_unreachable(world, monkeypatch):
    """A share OSError during export's rewrite.compare is turned into Unreachable('share')."""
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, download_path,
            discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,4,""]', 4, 'validate', 'ready', 'downloads/Src/S/Ch.4.cbz',
            '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
    )
    override(world, {2: "2-"})

    def fail_share(_cbz):
        raise OSError(errno.EIO, "stale share handle")

    monkeypatch.setattr(archive, "read_comicinfo", fail_share)
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        with pytest.raises(workflow.Unreachable, match="stale share handle") as exc:
            export.work(ctx)
    assert exc.value.service == workflow.SHARE, "share errors during rewrite.compare raise Unreachable('share')"


@budget(load="fs")
def test_copy_replacing_without_replace_is_byte_identical_and_rejects_conflicts(tmp_path):
    """copy_replacing without replace matches archive.write byte-for-byte and rejects bad omit/replace specs."""
    src = tmp_path / "src.cbz"
    ref, d1, d2 = tmp_path / "ref.cbz", tmp_path / "d1.cbz", tmp_path / "d2.cbz"
    data = cbz(pages=2, seed="copy-replacing")
    src.write_bytes(data)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        pages = [(n, z.read(n)) for n in archive.archive_pages(z.namelist())]
    xml = comicinfo_xml.build({"Series": SERIES, "Number": "1", "PageCount": 2})
    archive.write(ref, [*pages, (archive.COMICINFO, xml)])
    rewrite.copy_replacing(src, d1, xml)
    rewrite.copy_replacing(src, d2, xml, replace=None)
    assert d1.read_bytes() == ref.read_bytes(), "copy_replacing without replace matches archive.write byte-for-byte"
    assert d2.read_bytes() == ref.read_bytes(), "replace=None matches archive.write byte-for-byte"
    first = pages[0][0]
    with pytest.raises(ValueError, match="both omitted and replaced"):
        rewrite.copy_replacing(src, tmp_path / "bad1.cbz", xml, omit={first}, replace={first: b"x"})
    with pytest.raises(ValueError, match="must not name"):
        rewrite.copy_replacing(src, tmp_path / "bad2.cbz", xml, replace={archive.COMICINFO: b"x"})
    with pytest.raises(ValueError, match="not found"):
        rewrite.copy_replacing(src, tmp_path / "bad3.cbz", xml, replace={"999.png": b"x"})


def _seed_publish_lock_case(world: World, sid: int, idx: int, *, already_renamed: bool) -> int:
    series_dir = config.abs_path(world.cfg["paths"]["library"]) / SERIES
    staged = config.abs_path(world.cfg["paths"]["staging"]) / f"pub-lock-{idx}.cbz"
    staged.write_bytes(cbz(pages=2, seed=f"pub-lock-{idx}"))
    target = series_dir / f"Ch.{10 + idx}.cbz"
    if already_renamed:
        staged.replace(target)
    size = target.stat().st_size if already_renamed else staged.stat().st_size
    convert_json = json.dumps(
        {
            "cover": {
                "volume": "1",
                "name": "000_cover.avif",
                "format": "avif",
                "score": 90,
                "bytes": 1,
                "width": 1,
                "height": 1,
            },
            "reshape": None,
        }
    )
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, download_path,
            content_digest, staged_path, staged_size, library_path, comicinfo_series, comicinfo_number,
            naming_kind, naming_volume_source, convert_result, discovered_at, updated_at)
        VALUES (%s, 'download', %s, %s, 'publish', 'claimed', 'export', 'downloads/Src/S/Ch.cbz',
            %s, %s, %s, %s, %s, %s, 'main', 'none', %s, '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
        f'["",null,null,{10 + idx},""]',
        10 + idx,
        f"digest-lock-{idx}",
        f"staging/pub-lock-{idx}.cbz",
        size,
        f"library/{SERIES}/Ch.{10 + idx}.cbz",
        SERIES,
        str(10 + idx),
        convert_json,
    )
    blank_edit = {
        "version": 1,
        "ops": [
            {
                "op": "blank",
                "page": 0,
                "box": [0, 0, 4, 4],
                "fill": [255, 255, 255],
                "mask": images.mask_text(np.ones((4, 4), dtype=bool)),
                "cause": {"kind": "unit", "unit": 0, "decision": None, "rule": "ocr_stamp:asura"},
            }
        ],
    }
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO page (chapter_id, page_index, name, bytes, sha1, width, height, format, blank, phash,"
            " colour_class, chroma) VALUES (%s, 0, '001.png', 10, 's', 10, 10, 'png', 0,"
            " '0', 'gray', '4:4:4')",
            (cid,),
        )
        conn.execute(
            "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'computed')"
            " ON CONFLICT (series_id) DO NOTHING",
            (sid,),
        )
        dossier_store.save_dossier(
            conn,
            dossier_store.DossierDraft(
                series_key=SERIES,
                chapter_id=cid,
                content_digest=f"digest-lock-{idx}",
                decided_at="2026-01-01T00:00:00+00:00",
                rounds=1,
                units=1,
                proposals=0,
                natures={"junk": 1},
                resolutions={"blanked": 1},
                segment_version=5,
                ocr_version="v1",
                document={"edit": blank_edit},
                judged_units=(),
                infill_audits=(),
            ),
        )
        conn.execute(
            "INSERT INTO volume_cover (chapter_id, path, sha256, volume) VALUES (%s, 'covers/1.jpg', 'old-sha', '1')",
            (cid,),
        )
        conn.execute(
            "INSERT INTO series_volume_cover (series_id, volume, source_url, path, sha256)"
            " VALUES (%s, 1, 'https://example/c.jpg', 'covers/1.jpg', 'old-sha')"
            " ON CONFLICT (series_id, volume) DO UPDATE SET sha256 = 'old-sha'",
            (sid,),
        )
    return cid


@budget(load="db", seconds=15)
@pytest.mark.parametrize("already_renamed", [False, True])
def test_publish_validates_edit_outside_transaction_and_rechecks_cover_state_inside(
    world, monkeypatch, *, already_renamed
):
    """`publish.run` runs mask decoding outside `record(conn)` and re-checks `cover_state` inside it."""
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    idx = int(already_renamed)
    cid = _seed_publish_lock_case(world, sid, idx, already_renamed=already_renamed)
    calls: list[str] = []
    in_tx = False
    real_mask_of = images.mask_of
    real_current_state = rewrite_covers.current_state

    def spy_mask_of(text, box):
        calls.append("mask_of_in_tx" if in_tx else "mask_of_out_tx")
        return real_mask_of(text, box)

    def spy_current_state(c, ch_id, s_id, state_val):
        if in_tx:
            calls.append("current_state_in_tx")
        return real_current_state(c, ch_id, s_id, state_val)

    monkeypatch.setattr(images, "mask_of", spy_mask_of)
    monkeypatch.setattr(rewrite_covers, "current_state", spy_current_state)
    with closing(db.connect(world.cfg)) as conn:
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        outcome = publish.run(world.context(conn, "export"), ch)
        assert isinstance(outcome, workflow.Done)
        with db.transaction(conn):
            conn.execute(
                "UPDATE series_volume_cover SET sha256 = 'new-sha' WHERE series_id = %s AND volume = 1",
                (sid,),
            )
        in_tx = True
        with db.transaction(conn):
            assert outcome.record is not None
            outcome.record(conn)
        in_tx = False
    ((cover_state,),) = world.rows(
        "SELECT cover_state FROM published_file WHERE library_path = %s",
        f"library/{SERIES}/Ch.{10 + idx}.cbz",
    )
    assert "mask_of_in_tx" not in calls
    assert "mask_of_out_tx" in calls
    assert "current_state_in_tx" in calls
    assert cover_state == "stale:1"


@budget(load="fs")
def test_copy_replacing_with_xml_none_omits_comicinfo(tmp_path):
    """`copy_replacing(..., None)` omits `ComicInfo.xml` and preserves all other members byte-for-byte."""
    src = tmp_path / "src.cbz"
    dst = tmp_path / "dst.cbz"
    src.write_bytes(cbz(pages=2, seed="copy-none"))
    rewrite.copy_replacing(src, dst, None)
    with zipfile.ZipFile(src) as z_src, zipfile.ZipFile(dst) as z_dst:
        assert not any(archive.is_comicinfo(n) for n in z_dst.namelist())
        src_pages = archive.archive_pages(z_src.namelist())
        dst_pages = archive.archive_pages(z_dst.namelist())
        assert dst_pages == src_pages
        for n in src_pages:
            assert z_dst.read(n) == z_src.read(n)


@budget(load="db", seconds=15)
def test_publish_run_copy_checks_staged_before_retention_kept(world, monkeypatch):
    """Better-copy `rewrite.publish_run` checks `staged` before `retention.kept` runs."""
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    ((fid,),) = world.rows(
        "SELECT id FROM published_file WHERE series_id = %s AND library_path LIKE %s",
        sid,
        "%Vol.1 Ch.1.cbz",
    )
    dl = config.abs_path(world.cfg["paths"]["downloads"]) / "Src" / "S" / "Ch.1.cbz"
    dl.parent.mkdir(parents=True, exist_ok=True)
    dl.write_bytes(cbz(pages=2, seed="dl-copy"))
    staged = config.abs_path(world.cfg["paths"]["staging"]) / "copy-ch1.cbz"
    staged_bytes = cbz(pages=2, seed="copy-ch1")
    staged.write_bytes(staged_bytes)
    convert_json = json.dumps({"cover": None, "reshape": None})
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, published_file_id,
            download_path, content_digest, staged_path, staged_size, library_path, comicinfo_series, comicinfo_number,
            naming_kind, naming_volume_source, convert_result, discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,1,""]', 1, 'publish', 'claimed', 'export', %s,
            'downloads/Src/S/Ch.1.cbz', 'dig-copy', 'staging/copy-ch1.cbz', %s, %s, %s, '1', 'main', 'none', %s,
            now(), now())
        RETURNING id""",
        sid,
        fid,
        len(staged_bytes),
        f"library/{SERIES}/Vol.1 Ch.1.cbz",
        SERIES,
        convert_json,
    )
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))

        def fail_kept(*_a, **_kw):
            msg = "retention.kept must not run when staged is missing or wrong size"
            raise AssertionError(msg)

        with monkeypatch.context() as mp:
            mp.setattr(retention, "kept", fail_kept)
            staged.unlink()
            with pytest.raises(FileNotFoundError, match="missing"):
                rewrite.publish_run(ctx, ch)
            staged.write_bytes(staged_bytes + b"!")
            with pytest.raises(FileNotFoundError, match="size"):
                rewrite.publish_run(ctx, ch)

        staged.write_bytes(staged_bytes)
        out = rewrite.publish_run(ctx, ch)
        assert isinstance(out, workflow.Done)
        with db.transaction(conn):
            assert out.record is not None
            out.record(conn)
    assert world.rows("SELECT carry_new_pages FROM published_file WHERE id = %s", fid) == [(2,)]


@budget(load="db", seconds=15)
def test_override_file_add_edit_delete_dirties_only_matching_series(world):
    """Adding, editing, or deleting 1 override YAML dirties only that series; code/corrupt meta dirties all."""
    library(world)
    other_name = "Other Series"
    with closing(db.connect(world.cfg)) as conn:
        other_sid = add_series(conn, other_name, "kavita")
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = %s WHERE id = %s", (other_name, other_sid))
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE series_naming SET dirty = false, dirty_seq = 0 WHERE series_id = ANY(%s)",
            ([sid, other_sid],),
        )
    ov_dir = config.abs_path(world.cfg["paths"]["naming_overrides"])
    ov_dir.mkdir(parents=True, exist_ok=True)
    ov_file = ov_dir / f"{SERIES}.yaml"

    def _run_dirty():
        with closing(db.connect(world.cfg)) as conn:
            rewrite.compare(world.context(conn, "export"))

    def _seqs():
        return dict(world.rows("SELECT series_id, dirty_seq FROM series_naming"))

    # Seed initial clean meta from real _overrides_stat output.
    _run_dirty()
    base = _seqs()

    # Add 1 override file -> only SERIES dirty_seq increments.
    ov_file.write_text("volumes: {}\n", encoding="utf-8")
    _run_dirty()
    assert _seqs() == {sid: base[sid] + 1, other_sid: base[other_sid]}

    # Edit 1 override file -> only SERIES dirty_seq increments.
    ov_file.write_text("volumes:\n  '1': '1-2'\n", encoding="utf-8")
    _run_dirty()
    assert _seqs() == {sid: base[sid] + 2, other_sid: base[other_sid]}

    # Delete 1 override file -> only SERIES dirty_seq increments.
    ov_file.unlink()
    _run_dirty()
    assert _seqs() == {sid: base[sid] + 3, other_sid: base[other_sid]}

    # Corrupt naming_overrides_stat -> both dirty_seq increment.
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        workflow.set_meta(conn, "naming_overrides_stat", "{not-json")
    _run_dirty()
    assert _seqs() == {sid: base[sid] + 4, other_sid: base[other_sid] + 1}

    # Changed naming_code -> both dirty_seq increment.
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        workflow.set_meta(conn, "naming_code", "old-code")
    _run_dirty()
    assert _seqs() == {sid: base[sid] + 5, other_sid: base[other_sid] + 2}


def _first_page(seed: str) -> bytes:
    data = cbz(pages=1, seed=seed)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return z.read(archive.archive_pages(z.namelist())[0])


def _corrupt_member(path: Path, needle: bytes) -> None:
    raw = bytearray(path.read_bytes())
    raw[raw.index(needle)] ^= 0xFF
    path.write_bytes(bytes(raw))


def _publish_copy_row(world, ids: tuple[int, int], paths: tuple[Path, Path, Path], digest: str) -> workflow.OUTCOMES:
    sid, fid = ids
    dl, staged, target_lib = paths
    dl.write_bytes(staged.read_bytes())
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, download_path,
            content_digest, staged_path, staged_size, library_path, published_file_id, comicinfo_series,
            comicinfo_number, naming_kind, naming_volume_source, convert_result, discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,3,""]', 3, 'publish', 'claimed', 'export', %s,
            %s, %s, %s, %s, %s, %s, '3', 'main', 'none', '{"cover":null,"reshape":null}',
            '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
        config.to_stored(world.cfg, dl),
        digest,
        config.to_stored(world.cfg, staged),
        staged.stat().st_size,
        config.to_stored(world.cfg, target_lib),
        fid,
        SERIES,
    )
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        out = rewrite.publish_run(ctx, ch)
        if isinstance(out, workflow.Done) and out.record is not None:
            with db.transaction(conn):
                out.record(conn)
        return out


@budget(load="db", seconds=20)
def test_copy_publish_carry_cover_uses_cover_member_bytes(world):
    """publish_run checks Kavita cover member bytes (no KeyError) and only tolerates corrupt old files."""
    library(world)
    ((sid, fid, lib_path),) = world.rows(
        "SELECT series_id, id, library_path FROM published_file WHERE library_path = %s",
        f"library/{SERIES}/Ch.3.cbz",
    )
    old_cbz = config.to_local(world.cfg, lib_path)
    img0, cover_a, cover_b = _first_page("same0"), _first_page("covA"), _first_page("covB")
    xml = comicinfo_xml.build({"Series": SERIES, "Number": "3", "PageCount": 2})

    archive.write(old_cbz, [("001.png", img0), ("cover.png", cover_a), (archive.COMICINFO, xml)])
    staging = config.abs_path(world.cfg["paths"]["staging"])
    staged_same, staged_diff, staged_bad = staging / "same.cbz", staging / "diff.cbz", staging / "bad.cbz"
    archive.write(staged_same, [("001.png", img0), ("cover.png", cover_a), (archive.COMICINFO, xml)])
    archive.write(staged_diff, [("001.png", img0), ("cover.png", cover_b), (archive.COMICINFO, xml)])
    archive.write(staged_bad, [("001.png", img0), ("cover.png", cover_a), (archive.COMICINFO, xml)])
    _corrupt_member(staged_bad, cover_a)
    dl = config.abs_path(world.cfg["paths"]["downloads"]) / "Src" / SERIES / "Ch.3.cbz"
    dl.parent.mkdir(parents=True, exist_ok=True)
    world.kavita.run_scans()

    def _reset() -> None:
        sets = db.sql.SQL(", ").join(
            db.sql.SQL("{} = NULL").format(db.sql.Identifier(c)) for c in (*workflow.FILE_PENDING, *workflow.FILE_CARRY)
        )
        world.rows(db.sql.SQL("UPDATE published_file SET {} WHERE id = %s RETURNING id").format(sets), fid)
        world.rows(
            "UPDATE chapter SET status = 'done', claimed_by = NULL WHERE published_file_id = %s RETURNING id", fid
        )

    assert isinstance(_publish_copy_row(world, (sid, fid), (dl, staged_same, old_cbz), "d-same"), workflow.Done)
    assert world.rows("SELECT carry_cover FROM published_file WHERE id = %s", fid) == [(False,)]

    _reset()
    assert isinstance(_publish_copy_row(world, (sid, fid), (dl, staged_diff, old_cbz), "d-diff"), workflow.Done)
    assert world.rows("SELECT carry_cover FROM published_file WHERE id = %s", fid) == [(True,)]

    _reset()
    with pytest.raises(archive.UNREADABLE):
        _publish_copy_row(world, (sid, fid), (dl, staged_bad, old_cbz), "d-bad-staged")

    _reset()
    _corrupt_member(old_cbz, cover_a)
    assert isinstance(_publish_copy_row(world, (sid, fid), (dl, staged_same, old_cbz), "d-bad-old"), workflow.Done)
    assert world.rows("SELECT carry_cover FROM published_file WHERE id = %s", fid) == [(True,)]


@budget(load="db", seconds=20)
def test_refresh_covers_defers_only_active_ok_work_up_to_one_hour(world, monkeypatch):
    """refresh_covers defers while s.status='ok' and active work exists, ignores waiting/needs_human, caps at 1 h."""
    kid = library(world)
    ((sid, fid1, fid2),) = world.rows(
        "SELECT min(series_id), min(id), max(id) FROM published_file WHERE series_id = (SELECT id FROM series LIMIT 1)"
    )
    world.rows("UPDATE published_file SET carry_cover = true WHERE id = %s RETURNING id", fid1)
    refreshed: list[int] = []
    monkeypatch.setattr(world.kavita, "refresh_covers", lambda _lib, s: refreshed.append(s))

    # Active ready replacement chapter defers and writes meta stamp
    ((ch_id,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, published_file_id,
            discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,99,""]', 99, 'junk', 'ready', %s, '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
        fid2,
    )
    with closing(db.connect(world.cfg)) as conn:
        rewrite.refresh_covers(world.context(conn, "export"))
    assert refreshed == []
    key = f"{rewrite.COVER_REFRESH_PREFIX}{sid}"
    assert world.rows("SELECT value FROM meta WHERE key = %s", key)

    # 2nd call while deferral stamp is still fresh (since > cutoff) must still defer
    with closing(db.connect(world.cfg)) as conn:
        rewrite.refresh_covers(world.context(conn, "export"))
    assert refreshed == []

    # Waiting chapter does NOT defer; non-stuck indexed_since DOES defer; failed indexed_since does NOT defer
    world.rows("UPDATE chapter SET status = 'waiting', waiting_on = 'junk_decision' WHERE id = %s RETURNING id", ch_id)
    world.rows("UPDATE published_file SET indexed_since = '2026-01-01T00:00:00+00:00' WHERE id = %s RETURNING id", fid2)
    with closing(db.connect(world.cfg)) as conn:
        rewrite.refresh_covers(world.context(conn, "export"))
    assert refreshed == [], "non-stuck indexed_since must defer"
    world.rows("UPDATE published_file SET pending_error = 'stuck' WHERE id = %s RETURNING id", fid2)
    with closing(db.connect(world.cfg)) as conn:
        rewrite.refresh_covers(world.context(conn, "export"))
    assert refreshed == [kid]
    assert world.rows("SELECT value FROM meta WHERE key = %s", key) == []
    world.rows("UPDATE published_file SET indexed_since = NULL, pending_error = NULL WHERE id = %s RETURNING id", fid2)

    # Re-arm with active chapter, verify needs_human series does NOT defer
    refreshed.clear()
    world.rows("UPDATE published_file SET carry_cover = true WHERE id = %s RETURNING id", fid1)
    world.rows("UPDATE chapter SET status = 'ready', waiting_on = NULL WHERE id = %s RETURNING id", ch_id)
    world.rows("UPDATE series SET status = 'needs_human' WHERE id = %s RETURNING id", sid)
    with closing(db.connect(world.cfg)) as conn:
        rewrite.refresh_covers(world.context(conn, "export"))
    assert refreshed == [kid]

    # Re-arm ok series with 1h+ expired deferral stamp: refreshes and deletes meta key
    refreshed.clear()
    world.rows("UPDATE series SET status = 'ok' WHERE id = %s RETURNING id", sid)
    world.rows("UPDATE published_file SET carry_cover = true WHERE id = %s RETURNING id", fid1)
    with closing(db.connect(world.cfg)) as conn:
        old_stamp = workflow.after(db.now(conn), -(rewrite.COVER_REFRESH_MAX_WAIT))
        with db.transaction(conn):
            workflow.set_meta(conn, key, old_stamp)
        rewrite.refresh_covers(world.context(conn, "export"))
    assert refreshed == [kid]
    assert world.rows("SELECT value FROM meta WHERE key = %s", key) == []
    assert world.rows("SELECT carry_cover FROM published_file WHERE id = %s", fid1) == [(None,)]


@budget(load="db", seconds=15)
def test_place_new_crash_recovery_and_collision_in_publish_and_rewrite(world):
    """publish.run and rewrite.finish recover from same-inode crash leftovers and refuse distinct collisions."""
    library(world)
    ((sid, fid, lib_path),) = world.rows(
        "SELECT series_id, id, library_path FROM published_file WHERE library_path = %s",
        f"library/{SERIES}/Ch.3.cbz",
    )
    series_dir = world.library / SERIES
    staging = config.abs_path(world.cfg["paths"]["staging"])

    # 1. publish.run recovers when staged and target share an inode
    staged_pub = staging / "pub-crash.cbz"
    data_pub = cbz(pages=4, seed="pub-crash")
    staged_pub.write_bytes(data_pub)
    target_pub = series_dir / "Ch.4.cbz"
    os.link(staged_pub, target_pub)
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, download_path,
            content_digest, staged_path, staged_size, library_path, comicinfo_series, comicinfo_number, naming_kind,
            naming_volume_source, convert_result, discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,4,""]', 4, 'publish', 'claimed', 'export', 'downloads/Src/S/Ch.4.cbz',
            'digest4c', 'staging/pub-crash.cbz', %s, %s, %s, '4', 'main', 'none', '{"cover":null,"reshape":null}',
            '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
        staged_pub.stat().st_size,
        f"library/{SERIES}/Ch.4.cbz",
        SERIES,
    )
    with closing(db.connect(world.cfg)) as conn:
        out = publish.run(
            world.context(conn, "export"), db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        )
    assert isinstance(out, workflow.Done)
    assert not staged_pub.exists()
    assert target_pub.read_bytes() == data_pub

    # 2. publish.run returns NeedsHuman on distinct collision without overwriting target
    staged_col = staging / "pub-col.cbz"
    staged_col.write_bytes(cbz(pages=4, seed="pub-col"))
    target_col = series_dir / "Ch.5.cbz"
    target_col.write_bytes(b"foreign-file")
    ((cid2,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, download_path,
            content_digest, staged_path, staged_size, library_path, comicinfo_series, comicinfo_number, naming_kind,
            naming_volume_source, convert_result, discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,5,""]', 5, 'publish', 'claimed', 'export', 'downloads/Src/S/Ch.5.cbz',
            'digest5c', 'staging/pub-col.cbz', %s, %s, %s, '5', 'main', 'none', '{"cover":null,"reshape":null}',
            '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
        staged_col.stat().st_size,
        f"library/{SERIES}/Ch.5.cbz",
        SERIES,
    )
    with closing(db.connect(world.cfg)) as conn:
        out2 = publish.run(
            world.context(conn, "export"), db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid2,))
        )
    assert isinstance(out2, workflow.NeedsHuman)
    assert target_col.read_bytes() == b"foreign-file"

    # 3. rewrite.finish (rename) recovers when staged and target share an inode
    staged_rw = staging / "rw-crash.cbz"
    staged_rw.write_bytes(cbz(pages=4, seed="rw-crash", comicinfo=comicinfo(Series=SERIES, Number=3, Volume=2)))
    target_rw = series_dir / "Vol.2 Ch.3.cbz"
    os.link(staged_rw, target_rw)
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """UPDATE published_file
                SET pending_path = %s, pending_staged = %s, pending_size = %s,
                    pending_volume = '2', pending_step = %s
                WHERE id = %s""",
                (
                    config.to_stored(world.cfg, target_rw),
                    config.to_stored(world.cfg, staged_rw),
                    staged_rw.stat().st_size,
                    rewrite.STEP_RETAINED,
                    fid,
                ),
            )
        row = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (fid,))
        rewrite.finish(world.context(conn, "export"), row)
    assert not staged_rw.exists()
    assert target_rw.exists()
    assert not config.to_local(world.cfg, lib_path).exists()

    # 4. rewrite.finish (rename) raises FileExistsError on distinct collision leaving target intact
    staged_rw_col = staging / "rw-col.cbz"
    staged_rw_col.write_bytes(cbz(pages=4, seed="rw-col", comicinfo=comicinfo(Series=SERIES, Number=3, Volume=3)))
    target_rw_col = series_dir / "Vol.3 Ch.3.cbz"
    target_rw_col.write_bytes(b"existing-vol3")
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """UPDATE published_file
                SET pending_path = %s, pending_staged = %s, pending_size = %s,
                    pending_volume = '3', pending_step = %s
                WHERE id = %s""",
                (
                    config.to_stored(world.cfg, target_rw_col),
                    config.to_stored(world.cfg, staged_rw_col),
                    staged_rw_col.stat().st_size,
                    rewrite.STEP_RETAINED,
                    fid,
                ),
            )
        row = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (fid,))
        with pytest.raises(FileExistsError, match="never overwritten"):
            rewrite.finish(world.context(conn, "export"), row)
    assert target_rw_col.read_bytes() == b"existing-vol3"


@budget(load="db", seconds=15)
def test_retry_rewinds_wrong_size_staged_at_publish_but_not_comicinfo(world):
    """`retry_chapter` rewinds a resized `staged` file at `publish` to `convert`, leaving `comicinfo` alone."""
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    ((fid1,),) = world.rows(
        "SELECT id FROM published_file WHERE series_id = %s AND library_path LIKE %s",
        sid,
        "%Vol.1 Ch.1.cbz",
    )
    ((fid2,),) = world.rows(
        "SELECT id FROM published_file WHERE series_id = %s AND library_path LIKE %s",
        sid,
        "%Vol.1 Ch.2.cbz",
    )
    staged_pub = config.abs_path(world.cfg["paths"]["staging"]) / "bad-pub.cbz"
    staged_ci = config.abs_path(world.cfg["paths"]["staging"]) / "bad-ci.cbz"
    staged_pub.write_bytes(b"truncated")
    staged_ci.write_bytes(b"truncated")
    ((cid_pub,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, published_file_id,
            staged_path, staged_size, library_path, comicinfo_series, comicinfo_number, convert_result,
            discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,1,""]', 1, 'publish', 'needs_human', %s,
            'staging/bad-pub.cbz', 9999, %s, %s, '1', '{"cover":null,"reshape":null}', now(), now())
        RETURNING id""",
        sid,
        fid1,
        f"library/{SERIES}/Vol.1 Ch.1.cbz",
        SERIES,
    )
    ((cid_ci,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, published_file_id,
            staged_path, staged_size, library_path, comicinfo_series, comicinfo_number, convert_result,
            discovered_at, updated_at)
        VALUES (%s, 'rewrite', '["",null,null,2,""]', 2, 'comicinfo', 'needs_human', %s,
            'staging/bad-ci.cbz', 9999, %s, %s, '2', '{"cover":null,"cover_state":"none"}', now(), now())
        RETURNING id""",
        sid,
        fid2,
        f"library/{SERIES}/Vol.1 Ch.2.cbz",
        SERIES,
    )
    with closing(db.connect(world.cfg)) as conn:
        workflow.retry_chapter(world.cfg, conn, cid_pub)
        workflow.retry_chapter(world.cfg, conn, cid_ci)
    assert world.rows("SELECT stage, status, staged_path FROM chapter WHERE id = %s", cid_pub) == [
        ("convert", "ready", None)
    ]
    assert world.rows("SELECT stage, status, staged_path FROM chapter WHERE id = %s", cid_ci) == [
        ("comicinfo", "ready", "staging/bad-ci.cbz")
    ]


@budget(load="db", seconds=15)
def test_publish_refuses_staged_file_with_wrong_size(world):
    """`publish.run` raises FileNotFoundError and leaves `target` absent when `staged` size != `staged_size`."""
    library(world)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    staged = config.abs_path(world.cfg["paths"]["staging"]) / "bad-size-pub.cbz"
    staged.write_bytes(b"truncated")
    target = world.library / SERIES / "Ch.9.cbz"
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, download_path,
            content_digest, staged_path, staged_size, library_path, comicinfo_series, comicinfo_number, naming_kind,
            naming_volume_source, convert_result, discovered_at, updated_at)
        VALUES (%s, 'download', '["",null,null,9,""]', 9, 'publish', 'claimed', 'export', 'downloads/Src/S/Ch.9.cbz',
            'digest9s', 'staging/bad-size-pub.cbz', 9999, %s, %s, '9', 'main', 'none', '{"cover":null,"reshape":null}',
            '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
        f"library/{SERIES}/Ch.9.cbz",
        SERIES,
    )
    with closing(db.connect(world.cfg)) as conn:
        chapter = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        with pytest.raises(FileNotFoundError, match="size 9 != expected 9999"):
            publish.run(world.context(conn, "export"), chapter)
    assert not target.exists()
    assert staged.read_bytes() == b"truncated"
