"""`chapter take` (SPEC "Library copies"): a person takes a held download as its published file's better copy."""

import copy
import json
from contextlib import closing

import pytest

from manga_pipeline import cli, config, db, library_copy, process, workflow

from tests.builders import config_file
from tests.test_library_copy import BEST, CopyWorld, outcome, published_copy, through_junk
from tests.timing import budget


@pytest.fixture
def world(tmp_path):
    w = CopyWorld(tmp_path, sources={"ranking": [BEST, "Src (EN)"], "download_timeout_hours": 24})
    w.kavita_series("Solo Leveling")
    w.manga_id = w.manga("Solo Leveling")
    return w


DUMMY = {"id": 1, "identity": "x", "published_file_id": None, "name": "S"}


def held(world, **copy):
    """Hold Chapter 5 as not the same chapter as its published file (10 pages against the download's 3)."""
    through_junk(world, copies=[{"pages_in": 10, **copy}])
    _stage, status, error = outcome(world)
    assert status == "needs_human", "set up: held as not the same chapter"
    assert error.startswith(workflow.COPY_HELD), "set up: held as not the same chapter"


def take(world, chapter_id=1):
    with closing(db.connect(world.cfg)) as conn:
        return library_copy.take(world.cfg, conn, chapter_id)


def sql(world, statement, *params):
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(statement, params)


def chapter(world):
    ((stage, status, file_id, took, error),) = world.rows(
        "SELECT stage, status, published_file_id, took_file, last_error FROM chapter"
    )
    return stage, status, file_id, took, error or ""


# ---------------------------------------------------------------- the copy check


@budget(load="db")
@pytest.mark.parametrize(
    ("copy", "why"),
    [
        ({}, "another length"),
        ({"width": 17}, "another length, and narrower: the rule would make it a duplicate"),
    ],
)
def test_a_taken_copy_takes_its_file_whatever_the_rule_says(world, copy, why):
    held(world, **copy)
    assert take(world)["id"] == 2, "the file it takes: the chapter's published copy"
    world.run(process)
    assert chapter(world)[:4] == ("comicinfo", "ready", 2, True), f"{why}: it names its file and goes on"


@budget(load="db")
def test_a_taken_copy_measures_neither_copy(world, monkeypatch):
    held(world)
    take(world)

    def measured(*_args):
        raise AssertionError

    monkeypatch.setattr(library_copy, "original", measured)
    monkeypatch.setattr(library_copy, "decide", measured)
    world.run(process)
    assert chapter(world)[:3] == ("comicinfo", "ready", 2), "a broken published file is never read for a take"


@budget(load="db")
def test_a_taken_copy_of_a_busy_file_waits_for_a_retry_that_still_takes(world):
    held(world)
    take(world)
    sql(world, "UPDATE published_file SET pending_error = 'a failed rewrite' WHERE id = 2")
    world.run(process)
    _stage, status, _file, _took, error = chapter(world)
    assert status == "needs_human", "the busy hold decides first"
    assert "busy with a change" in error, "the busy hold decides first"
    sql(world, "UPDATE published_file SET pending_error = NULL WHERE id = 2")
    with closing(db.connect(world.cfg)) as conn:
        workflow.retry_chapter(world.cfg, conn, 1)
    world.run(process)
    assert chapter(world)[:3] == ("comicinfo", "ready", 2), "retry keeps the take"


@budget(load="db")
def test_a_take_of_a_file_that_is_no_longer_the_copy_is_held_naming_both_and_taken_again(world):
    held(world)
    take(world)
    sql(world, "UPDATE chapter SET take_file = 99")
    world.run(process)
    _stage, status, _file, _took, error = chapter(world)
    assert status == "needs_human", "another file is the copy now"
    assert error.startswith(workflow.COPY_HELD), "held as a copy hold, so chapter take may settle it"
    assert "(file 2), not file 99" in error, "names both"
    assert take(world)["id"] == 2, "chapter take again records the copy"
    assert world.rows("SELECT take_file FROM chapter") == [(2,)]
    world.run(process)
    assert chapter(world)[:3] == ("comicinfo", "ready", 2)


@budget(load="db")
def test_a_taken_file_a_volume_now_tells_apart_is_held(world):
    held(world, name="Vol.1 Ch.5.cbz")
    take(world)
    sql(world, "UPDATE published_file SET comicinfo_volume = '1', volume_source = 'filename' WHERE id = 2")
    sql(world, "UPDATE chapter SET download_comicinfo = %s", json.dumps({"Volume": "2"}))
    world.run(process)
    _stage, status, file_id, _took, error = chapter(world)
    assert (status, file_id) == ("needs_human", None), "not published as a 2nd chapter 5 beside the file taken"
    assert "no longer this download's copy" in error, "names the file taken"
    assert not error.startswith(workflow.COPY_HELD), "no copy hold: chapter take would find no copy to take"
    assert "chapter take" not in workflow.human_line("chapter", db.row(**DUMMY, stage="junk"), error)[1]


@budget(load="db")
def test_a_taken_file_gone_from_the_library_leaves_a_new_chapter(world):
    held(world)
    take(world)
    (world.library / "Solo Leveling" / "Ch.5.cbz").unlink()
    world.run(process)
    assert chapter(world)[:3] == ("comicinfo", "ready", None), "no copy left: a new chapter"


@budget(load="db")
def test_2_published_files_still_hold_a_taken_copy(world):
    held(world)
    take(world)
    published_copy(world, name="Ch.5 - again.cbz")
    world.run(process)
    _stage, status, _file, _took, error = chapter(world)
    assert status == "needs_human"
    assert "2 published files" in error


@budget(load="db")
def test_a_taken_copy_holding_the_published_files_own_pages_is_a_duplicate(world):
    held(world)
    take(world)
    ((download,),) = world.rows("SELECT download_path FROM chapter")
    page_bytes = config.to_local(world.cfg, download).read_bytes()
    (world.library / "Solo Leveling" / "Ch.5.cbz").write_bytes(page_bytes)
    sql(world, "UPDATE published_file SET pages_in = NULL, reshaped = NULL WHERE id = 2")
    world.run(process)
    stage, status, _file, _took, error = chapter(world)
    assert (stage, status) == ("junk", "done"), "the digest duplicate decides at junk's start, before any take"
    assert "the same pages" in error


# ---------------------------------------------------------------- the command


@budget(load="db")
def test_take_records_the_file_and_makes_the_chapter_ready(world):
    held(world)
    sql(world, "UPDATE chapter SET attempts = 2, retry_after = now()")
    file = take(world)
    assert file["library_path"].endswith("Ch.5.cbz")
    ((take_file, status, attempts, retry_after),) = world.rows(
        "SELECT take_file, status, attempts, retry_after FROM chapter"
    )
    assert (take_file, status, attempts, retry_after) == (2, "ready", 0, None)


def refused(world, chapter_id=1):
    with pytest.raises(workflow.Refused) as e:
        take(world, chapter_id)
    assert world.rows("SELECT take_file FROM chapter") in ([(None,)], []), "a refusal records nothing"
    return str(e.value)


@budget(load="db")
def test_take_is_refused_for_a_chapter_it_does_not_settle(world):
    assert "no chapter 1" in refused(world), "no chapter"
    held(world)
    sql(world, "UPDATE chapter SET status = 'ready'")
    assert "not needs_human" in refused(world), "not held"
    sql(world, "UPDATE chapter SET status = 'needs_human', stage = 'validate'")
    assert "at validate" in refused(world), "held at another stage"
    sql(world, "UPDATE chapter SET stage = 'junk', last_error = 'a junk candidate Claude was unsure of'")
    assert "not held as not the same chapter" in refused(world), "held for another reason: a mistyped id"
    sql(world, "UPDATE chapter SET last_error = %s, published_file_id = 2", f"{workflow.COPY_HELD}x: y")
    assert "already names published file 2" in refused(world), "a better copy past its take"
    sql(world, "UPDATE chapter SET published_file_id = NULL, kind = 'rewrite'")
    assert "a rewrite chapter, not a download" in refused(world), "a rewrite has no download to take"


@budget(load="db")
def test_take_is_refused_without_exactly_1_published_copy(world):
    held(world)
    published_copy(world, name="Ch.5 - again.cbz")
    assert "2 published files" in refused(world), "2 copies: the copy check's own lookup"
    (world.library / "Solo Leveling" / "Ch.5 - again.cbz").unlink()
    (world.library / "Solo Leveling" / "Ch.5.cbz").unlink()
    assert "no published file of this chapter is in the library" in refused(world), "no copy on the share"


@budget(load="db")
def test_take_records_the_copy_of_the_downloads_volume(world):
    held(world, name="Vol.2 Ch.5.cbz")
    published_copy(world, name="Vol.1 Ch.5.cbz")
    sql(world, "UPDATE published_file SET volume_source = 'filename', comicinfo_volume = '2' WHERE id = 2")
    sql(world, "UPDATE published_file SET volume_source = 'filename', comicinfo_volume = '1' WHERE id = 3")
    sql(world, "UPDATE chapter SET download_comicinfo = %s", json.dumps({"Volume": "2"}))
    assert take(world)["id"] == 2, "the copy check's own lookup: Vol.1 Ch.5 is another chapter"


@budget(load="db")
def test_retry_and_a_layout_change_keep_the_take(world):
    held(world)
    take(world)
    sql(world, "UPDATE chapter SET status = 'needs_human'")
    with closing(db.connect(world.cfg)) as conn:
        workflow.retry_chapter(world.cfg, conn, 1)
        with db.transaction(conn):
            workflow.layout_changed(conn, 1)
    assert world.rows("SELECT take_file FROM chapter") == [(2,)]


@budget(load="pure")
def test_a_copy_hold_names_chapter_take_and_no_other_hold_does():
    row = {"id": 7, "identity": "x", "stage": "junk", "published_file_id": None, "name": "S"}
    fix = workflow.human_line("chapter", db.row(**row), f"{workflow.COPY_HELD}a.cbz: pages_in 3 against 10")[1]
    assert fix == "retry 7, chapter take 7, chapter drop 7"
    assert "chapter take" not in workflow.human_line("chapter", db.row(**row), "a junk candidate unsure")[1]
    validate = db.row(**{**row, "stage": "validate"})
    assert "chapter take" not in workflow.human_line("chapter", validate, f"{workflow.COPY_HELD}a.cbz: x")[1]


@budget(load="db", seconds=5)
def test_the_command_exits_2_on_a_refusal(world, tmp_path, capsys):
    held(world)
    sql(world, "UPDATE chapter SET status = 'ready'")
    path = str(config_file(tmp_path, world.cfg))
    assert cli.main(["--config", path, "chapter", "take", "1"]) == 2
    assert "not needs_human" in capsys.readouterr().err
    sql(world, "UPDATE chapter SET status = 'needs_human'")
    assert cli.main(["--config", path, "chapter", "take", "1"]) == 0, "taken"
    assert world.rows("SELECT take_file, status FROM chapter") == [(2, "ready")]


@budget(load="db", seconds=5)
def test_the_command_exits_4_with_no_database(world, tmp_path, capsys):
    cfg = copy.deepcopy(world.cfg)
    cfg["database"]["name"] = f"{cfg['database']['name']}_missing"
    assert cli.main(["--config", str(config_file(tmp_path, cfg)), "chapter", "take", "1"]) == 4
    assert "no database" in capsys.readouterr().err
