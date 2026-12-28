"""scripts/rebuild_optimizer_files.py (SPEC "Retroactive updates"): bulk files rebuilt from their originals."""

import argparse
import io
import json
import os
import zipfile
from contextlib import closing

import pytest

from manga_pipeline import archive, cli, config, conversions, db, export, intake, names, process, restore
from manga_pipeline.convert import record_reader
from manga_pipeline.metadata import step
from scripts import rebuild_optimizer_files as script

from tests.builders import WinFileNotFoundError, config_file
from tests.test_better_copies import SERIES, library
from tests.test_record_reader import RUN_ID, series_record
from tests.test_rewrites import progress, read, scan
from tests.timing import budget
from tests.world import World, cbz

STEMS = ("Grp_Chapter 1", "Grp_Chapter 2")


@pytest.fixture
def world(tmp_path):
    """Return a world with 2 confirmed bulk files whose record names an original each, both on disk."""
    world = World(tmp_path)
    library(world)
    folder = originals(world) / RUN_ID / SERIES
    folder.mkdir(parents=True)
    for stem in STEMS:
        (folder / f"{stem}.cbz").write_bytes(cbz(seed=stem, pages=4))
    edit_record(world, lambda r: [s.update(trash_run=RUN_ID, trash_folder=SERIES) for s in r["sources"]])
    return world


def originals(world):
    return world.share.parent / "originals"


def edit_record(world, change):
    path = world.library / SERIES / record_reader.RECORD_NAME
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    world.write_record(SERIES, record)


def ids(world):
    """Return the 2 files' ids by number."""
    return [i for (i,) in world.rows("SELECT id FROM published_file ORDER BY comicinfo_number")]


def series_id(world):
    ((sid,),) = world.rows("SELECT DISTINCT series_id FROM published_file")
    return sid


def original_of(world, number=1):
    return originals(world) / RUN_ID / SERIES / f"Grp_Chapter {number}.cbz"


def run(world, *, series=(), files=(), limit=10, dry_run=False):
    """Run the script's Rebuilder over the world; return its lines."""
    request = script.Request(originals(world), series, files, limit, dry_run)
    with closing(db.connect(world.cfg)) as conn:
        return list(script.Rebuilder(world.cfg, conn, request).run())


def row(world, file_id):
    ((found,),) = world.rows("SELECT to_jsonb(p) FROM published_file p WHERE id = %s", file_id)
    return found


def open_chapters(world):
    return world.rows("SELECT published_file_id, id FROM chapter WHERE status <> 'done' ORDER BY id")


def links(world):
    folder = config.abs_path(world.cfg["paths"]["retention"]) / script.FOLDER
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def untouched(world):
    """Whether nothing is linked, recorded or queued."""
    recorded = world.rows("SELECT count(*) FROM published_file WHERE original IS NOT NULL") != [(0,)]
    return not links(world) and not recorded and not open_chapters(world)


def finish_open(world):
    """Take every open chapter to its confirmed file, no longer busy."""
    for part in (intake, process, export):
        world.run(part)
    scan(world)
    world.run(export)
    assert not open_chapters(world), "set up: every rebuild finished"


@budget(load="db", seconds=60)
def test_a_series_is_rebuilt_from_its_originals_and_a_file_put_back_stays_until_named(world):
    first, second = ids(world)
    ((kavita_id,),) = world.rows("SELECT kavita_series_id FROM series WHERE kavita_series_id IS NOT NULL")
    read(world, kavita_id, "Vol.1 Ch.2.cbz", 4)
    old = original_of(world).stat().st_mtime - 90 * 86400
    os.utime(original_of(world), (old, old))
    lines = run(world, series=[series_id(world)])
    assert [ln.split(":")[0] for ln in lines[:2]] == [f"file {first}", f"file {second}"], "in the order of numbers"
    assert lines[-1].startswith("2 queued, 0 listed, 0 left by --limit")
    assert links(world) == [f"{series_id(world)}/{first}.cbz", f"{series_id(world)}/{second}.cbz"]
    link = config.to_local(world.cfg, row(world, first)["original"])
    assert link.samefile(original_of(world)), "the link is the original, not a copy"
    assert link.stat().st_mtime > old + 86400, "its retention period starts now"

    finish_open(world)
    after = row(world, first)
    assert (after["origin"], after["state"]) == ("pipeline", "confirmed")
    assert after["previous"] is not None, "the replaced file is kept"
    assert progress(world, kavita_id)["Vol.1 Ch.2.cbz"] == (4, 4), "the reader's progress is kept"
    assert archive.pages_digest(config.to_local(world.cfg, after["original"])) == archive.pages_digest(
        original_of(world)
    ), "made from the original's pages"
    assert original_of(world).exists(), "the originals' folder keeps its file"

    with closing(db.connect(world.cfg)) as conn:
        assert restore.run(world.context(conn, "export"), [first]) == (1, []), "set up"
    world.run(export)
    world.kavita.run_scans()
    scan(world)
    world.run(export)
    back = row(world, first)
    assert (back["origin"], back["indexed_since"]) == ("bulk", None), "set up: the optimizer's file is back"
    assert run(world, series=[series_id(world)])[0] == (
        f"file {first}: it had a rebuild that was dropped or put back: name it with --files to take it again"
    ), "a series run leaves what the person put back"
    assert run(world, files=[first, second])[-1].startswith("1 queued, 1 listed"), "named itself, it is taken"
    assert [f for f, _ in open_chapters(world)] == [first]


@budget(load="db", seconds=40)
def test_reruns_leave_open_rebuilds_and_dropped_ones_alone_and_the_limit_stops(world):
    first, second = ids(world)
    assert run(world, series=[series_id(world)], limit=1)[-1].startswith("1 queued, 0 listed, 1 left by --limit")
    before = row(world, first)
    lines = run(world, series=[series_id(world)], limit=1)
    assert lines[0] == f"file {first}: busy (a rebuild or another change is open)"
    assert row(world, first) == before, "the open rebuild keeps its original"
    assert [f for f, _ in open_chapters(world)] == [first, second], "the 2nd run takes the next file"

    chapter_id = open_chapters(world)[0][1]
    world.rows("UPDATE chapter SET status = 'needs_human', last_error = 'x' WHERE id = %s RETURNING id", chapter_id)
    cli.chapter_drop(world.cfg, argparse.Namespace(chapter=chapter_id))
    assert "name it with --files" in run(world, series=[series_id(world)])[0], "a dropped rebuild is not made again"
    assert run(world, files=[first])[-1].startswith("1 queued"), "unless the file is named"


@budget(load="db", seconds=30)
def test_a_run_goes_on_from_a_link_and_from_a_record_with_no_chapter(world, monkeypatch):
    first, second = ids(world)

    def crash(*_args):
        msg = "crash"
        raise RuntimeError(msg)

    for owner, act, file_id in ((script.Rebuilder, "_record", first), (conversions, "rebuild", second)):
        with monkeypatch.context() as m:
            m.setattr(owner, act, crash)
            with pytest.raises(RuntimeError, match="crash"):
                run(world, files=[file_id])
    assert len(links(world)) == 2, "set up: 1 file only linked, 1 recorded too"
    assert (row(world, first)["original"], open_chapters(world)) == (None, []), "set up"
    assert row(world, second)["original"] is not None, "set up"
    assert run(world, series=[series_id(world)])[-1].startswith("2 queued, 0 listed")


def _merge(record):
    record["chapters"][0]["sources"].append("Grp_Chapter 1b.cbz")
    record["sources"][0]["fate"] = "merged"
    record["sources"].append(record["sources"][0] | {"file": "Grp_Chapter 1b.cbz", "sha256": "f" * 64})


def _no_place(record):
    del record["sources"][0]["trash_run"], record["sources"][0]["trash_folder"]


def _escape(record):
    record["sources"][0].update(trash_run="..", trash_folder="..")


@budget(load="db", seconds=20)
@pytest.mark.parametrize(
    ("change", "why"),
    [
        (_merge, "merged from 2 originals"),
        (_no_place, "its record names no place of its original"),
        (_escape, "disallowed segment '..'"),
    ],
)
def test_a_file_whose_record_gives_no_single_original_is_listed(world, change, why):
    edit_record(world, change)
    (line, summary) = run(world, files=ids(world)[:1])
    assert why in line
    assert summary.startswith("0 queued, 1 listed")
    assert untouched(world)


def _missing(world, _file_id):
    original_of(world).unlink()


def _broken_page(world, _file_id):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("001.png", b"no image")
    original_of(world).write_bytes(data.getvalue())


def _not_an_archive(world, _file_id):
    original_of(world).write_bytes(b"no archive")


def _set_identity(world, file_id, name):
    identity = names.identity(names.parse(name, ""))
    world.rows("UPDATE published_file SET identity = %s WHERE id = %s RETURNING id", identity, file_id)


def _other_identity(world, file_id):
    _set_identity(world, file_id, "Chapter 7")


def _no_number(world, file_id):
    _set_identity(world, file_id, "Oneshot")


@budget(load="db", seconds=20)
@pytest.mark.parametrize(
    ("change", "why"),
    [
        (_missing, "is missing"),
        (_broken_page, "does not pass validation"),
        (_not_an_archive, "does not pass validation"),
        (_other_identity, "would be parsed as"),
        (_no_number, "gives no chapter number"),
    ],
)
def test_an_original_a_rebuild_cannot_take_is_listed_before_anything_is_written(world, change, why):
    file_id = ids(world)[0]
    change(world, file_id)
    (line, summary) = run(world, files=[file_id])
    assert why in line
    assert summary.startswith("0 queued, 1 listed")
    assert untouched(world)


@budget(load="db", seconds=30)
def test_a_series_whose_record_does_not_load_is_listed_and_the_others_go_on(world):
    world.kavita_series("Other", bulk=(("Ch.1.cbz", "Grp_Chapter 1", "1"),))
    world.rows("DELETE FROM meta WHERE key = %s RETURNING key", step.BASELINE_PASS_AT)
    world.run(intake)
    ((other, other_file),) = world.rows(
        "SELECT series_id, id FROM published_file WHERE library_path LIKE '%%/Other/%%'"
    )
    (world.library / "Other" / record_reader.RECORD_NAME).write_text("{", encoding="utf-8")
    named = world.rows("SELECT id FROM published_file WHERE series_id <> %s", other)
    lines = run(world, files=[other_file, *(i for (i,) in named)])
    assert [ln for ln in lines if ln.startswith(f"file {other_file}: its series' record cannot be used")]
    assert lines[-1].startswith("2 queued, 1 listed")


@budget(load="db", seconds=20)
@pytest.mark.parametrize(
    "change",
    [
        "UPDATE published_file SET library_path = 'library/S/new.cbz' WHERE id = %s RETURNING id",
        "UPDATE published_file SET origin = 'pipeline' WHERE id = %s RETURNING id",
        "UPDATE published_file SET state = 'unconfirmed' WHERE id = %s RETURNING id",
        "UPDATE published_file SET pending_error = 'x' WHERE id = %s RETURNING id",
    ],
    ids=["renamed", "replaced", "unconfirmed", "busy"],
)
def test_a_file_changed_after_its_selection_is_listed_and_not_recorded(world, monkeypatch, change):
    file_id = ids(world)[0]
    check = script.validation.check

    def changed_meanwhile(*args):
        world.rows(change, file_id)
        return check(*args)

    monkeypatch.setattr(script.validation, "check", changed_meanwhile)
    assert run(world, files=[file_id])[0] == f"file {file_id}: changed since it was selected: name it again"
    assert (row(world, file_id)["original"], open_chapters(world)) == (None, [])


@budget(load="db", seconds=20)
def test_a_file_with_another_file_at_its_links_place_is_listed(world):
    file_id = ids(world)[0]
    place = config.abs_path(world.cfg["paths"]["retention"]) / script.FOLDER / str(series_id(world))
    place.mkdir(parents=True)
    (place / f"{file_id}.cbz").write_bytes(b"other")
    assert "another file is at its link's place" in run(world, files=[file_id])[0]
    assert (row(world, file_id)["original"], open_chapters(world)) == (None, [])
    assert (place / f"{file_id}.cbz").read_bytes() == b"other"


@budget(load="db", seconds=30)
def test_the_command_lists_all_in_a_dry_run_and_queues_up_to_its_limit(world, tmp_path, capsys):
    first, second = ids(world)
    base = [str(originals(world)), "--config", str(config_file(tmp_path, world.cfg)), "--limit", "1"]
    assert script.main([*base, "--series", str(series_id(world)), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"file {second}: would be rebuilt from" in out, "the limit does not stop a dry run"
    assert "dry run: 2 to queue, 0 listed" in out
    assert untouched(world)
    assert script.main([*base, "--files", "999999", str(first), str(second)]) == 0
    out = capsys.readouterr().out
    assert "file 999999: no such published file" in out
    assert "1 queued, 1 listed, 1 left by --limit" in out


@budget(load="db", seconds=20)
@pytest.mark.parametrize(
    ("change", "why"),
    [
        ("UPDATE published_file SET origin = 'pipeline' WHERE id = %s RETURNING id", "origin pipeline"),
        ("UPDATE published_file SET state = 'unconfirmed' WHERE id = %s RETURNING id", "not confirmed yet"),
        (
            "UPDATE series s SET status = 'needs_human' FROM published_file f WHERE f.id = %s RETURNING 1",
            "its series is needs_human",
        ),
    ],
)
def test_a_file_that_cannot_be_rebuilt_now_is_not_selected(world, change, why):
    file_id = ids(world)[0]
    world.rows(change, file_id)
    assert why in run(world, files=[file_id])[0]
    assert untouched(world)


@budget(load="db", seconds=20)
def test_a_file_out_of_scope_and_a_series_without_bulk_files_are_listed(world):
    world.cfg["series"]["only"] = ["Another Series"]
    assert "out of scope" in run(world, files=ids(world)[:1])[0]
    assert run(world, series=[999999])[0] == "series 999999: no bulk file"
    assert untouched(world)


@budget(load="db", seconds=20)
@pytest.mark.parametrize("act", ["load", "check"], ids=["its record", "its original"])
def test_a_share_that_drops_stops_the_run_with_exit_1(world, tmp_path, capsys, monkeypatch, act):
    def dropped(*_args):
        error = WinFileNotFoundError(2, "no such file")
        error.winerror = 53
        raise error

    monkeypatch.setattr({"load": record_reader, "check": script.validation}[act], act, dropped)
    args = [str(originals(world)), "--config", str(config_file(tmp_path, world.cfg)), "--limit", "9"]
    assert script.main([*args, "--series", str(series_id(world))]) == 1
    assert "stopped, run it again" in capsys.readouterr().err
    assert untouched(world)


@budget(load="pure")
@pytest.mark.parametrize("bad", [["--limit", "0"], ["--limit", "2", "--files", "1"], []])
def test_bad_arguments_exit_2(tmp_path, bad):
    with pytest.raises(SystemExit) as stop:
        script.main([str(tmp_path), "--series", "1", *bad])
    assert stop.value.code == 2


@budget(load="pure")
def test_the_chapter_source_is_taken_beside_a_duplicate_of_the_same_name(tmp_path):
    data = series_record(["Ch.1.cbz"], folder="Folder")
    chapter = data["sources"][0]
    data["sources"].insert(0, chapter | {"sha256": "e" * 64, "fate": "duplicate", "trash_folder": "Elsewhere"})
    (tmp_path / record_reader.RECORD_NAME).write_text(json.dumps(data), encoding="utf-8")
    record = record_reader.load(tmp_path)
    assert script.original_place(record, "source 1") == f"{RUN_ID}/Folder/source 1.cbz"
    with pytest.raises(script.NotTakenError, match="0 chapters"):
        script.original_place(record, "source 9")
