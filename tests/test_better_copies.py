"""Better copies (SPEC "Library copies", "Retroactive updates").

A download that is a better copy of a published file replaces it under its name, with its naming, cover and the
reader's progress kept, the download put aside at publish.
"""

import argparse
import io
import zipfile
from contextlib import closing

import pytest
from PIL import Image

from manga_pipeline import (
    archive,
    cli,
    config,
    db,
    export,
    handled,
    intake,
    library_copy,
    process,
    retention,
    rewrite,
    workflow,
)
from manga_pipeline import comicinfo as comicinfo_xml

from tests.builders import one
from tests.convert_pages import NO_EDIT
from tests.test_cover_rewrites import bulk_file, recorded_covers, refreshes
from tests.test_rewrites import SERIES, crash_after, files, progress, read, scan
from tests.timing import budget
from tests.world import World, cbz, settle


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def library(world, cover=()):
    """Add bulk Vol.1 Ch.1 and Vol.1 Ch.2, confirmed and their covers read.

    4 PNG pages of 16 px each; cover: outputs holding a 000_cover page. Returns the Kavita id.
    """
    bulk = (("Vol.1 Ch.1.cbz", "Grp_Chapter 1", "1", "1"), ("Vol.1 Ch.2.cbz", "Grp_Chapter 2", "2", "1"))
    kid = world.kavita_series(SERIES, bulk=bulk, basis="filename")
    for name, number in (("Vol.1 Ch.1.cbz", 1), ("Vol.1 Ch.2.cbz", 2)):
        (world.library / SERIES / name).write_bytes(bulk_file(name, number, cover=name in cover))
    world.kavita.scan_library(4)
    world.kavita.run_scans()
    world.run(intake)  # its baseline pass records the bulk files
    world.run(export)  # nothing published yet: a run that only reads the covers
    assert world.rows("SELECT count(*) FROM published_file WHERE cover_state IS NOT NULL") == [(2,)], "set up"
    return kid


def pages(width, n=4, seed=""):
    """Return a CBZ of n PNG pages `width` px wide (1.5 times as tall), each its own colour."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for i in range(1, n + 1):
            out = io.BytesIO()
            Image.new("RGB", (width, width * 3 // 2), (40 + i * 30, 90, 200 - i * 20 + len(seed))).save(out, "PNG")
            z.writestr(f"{i:03}.png", out.getvalue())
    return data.getvalue()


def copy(world, name="Chapter 2", width=20, n=4):
    """Add a download of the series' manga; return its path."""
    manga = next((i for i, m in world.suwayomi.manga_rows.items() if m["title"] == SERIES), None)
    manga = manga or world.manga(SERIES)
    return world.download(manga, name, data=pages(width, n, name))[1]


def through(world):
    for part in (intake, intake, process, export):
        world.run(part)


def row(world, name="Vol.1 Ch.2.cbz"):
    ((r,),) = world.rows("SELECT to_jsonb(p) FROM published_file p WHERE library_path = %s", f"library/{SERIES}/{name}")
    return r


@budget(load="db", seconds=10)
def test_a_wider_copy_replaces_its_bulk_file_under_its_name_keeping_its_naming_and_progress(world):
    kid = library(world)
    read(world, kid, "Vol.1 Ch.2.cbz", 2)
    download = copy(world, width=20)  # 20 >= 1.05 x 16
    before = progress(world, kid)
    through(world)
    assert files(world) == ["Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"], "1 file, under its name"
    assert not download.exists(), "the download put aside at publish"
    kept = config.abs_path(world.cfg["paths"]["retention"])
    assert any(p.name == "Vol.1 Ch.2.cbz" for p in (kept / "library-files").rglob("*.cbz")), "the old file kept"
    r = row(world)
    assert (r["origin"], r["median_page_width"], r["comicinfo_volume"], r["comicinfo_number"]) == (
        "pipeline",
        20,
        "1",
        "2",
    ), "the row describes the copy; its naming is the file's"
    assert r["pending_copy"] is None
    assert r["source_name"] == "Chapter 2"
    with zipfile.ZipFile(world.library / SERIES / "Vol.1 Ch.2.cbz") as z:
        fields = comicinfo_xml.read_all(z.read("ComicInfo.xml"))
    assert (fields["Volume"], fields["Number"]) == ("1", "2")
    assert world.rows(
        "SELECT count(*) FROM handled_chapter WHERE identity LIKE '%%\"2\"%%' AND content_digest IS NOT NULL"
        " AND outcome = 'published' AND handled_at > '2001'"
    ) != [(0,)]
    scan(world)
    world.run(export)
    assert progress(world, kid)["Vol.1 Ch.2.cbz"] == (2, 4), f"same name and volume: Kavita kept it ({before})"
    assert refreshes(world) == [("refresh_covers", world.cfg["kavita"]["library_id"], kid)], "page 1 is new"
    world.run(intake)
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'download' AND status <> 'done'") == [(0,)], (
        "the download is never taken again"
    )


@budget(load="pure", seconds=1)
def test_a_copys_progress_is_scaled_to_its_page_count():
    assert rewrite.copy_shift(2, 4, 8) == 2, "page 2 of 4 is page 4 of 8"
    assert rewrite.copy_shift(3, 6, 4) == -1, "page 3 of 6 is page 2 of 4"
    assert rewrite.copy_shift(2, 4, 4) == 0


@budget(load="db", seconds=10)
def test_an_uncensored_copy_replaces_an_untagged_file_of_the_same_width(world):
    library(world)
    copy(world, name="Chapter 2 [R18]", width=16)
    through(world)
    assert row(world)["source_name"] == "Chapter 2 [R18]", "a higher edition rating wins whatever its width"


@budget(load="db", seconds=10)
@pytest.mark.parametrize("name", ["Chapter 2", "Chapter 2 [R15]"], ids=["untagged", "censored"])
def test_a_lower_rated_copy_of_an_uncensored_file_is_a_duplicate(world, name):
    library(world)
    world.rows(
        "UPDATE published_file SET source_name = 'Grp_Chapter 2 [R19]' WHERE library_path LIKE '%%Ch.2.cbz'"
        " RETURNING id"
    )
    copy(world, name=name, width=40)
    through(world)
    ((stage, status, error),) = world.rows("SELECT stage, status, last_error FROM chapter WHERE kind = 'download'")
    assert (stage, status) == ("junk", "done"), "wider, but a lower rating"
    assert "a duplicate" in error, "wider, but a lower rating"
    assert row(world)["origin"] == "bulk"


@budget(load="db", seconds=10)
def test_a_copy_takes_its_files_own_cover_page_when_no_image_is_stored(world):
    kid = library(world, cover=("Vol.1 Ch.2.cbz",))
    recorded_covers(world, kid, {1: "Vol.1 Ch.2.cbz"})
    world.run(export)
    copy(world, width=20)  # 4 pages, as the file's beside its cover page
    through(world)
    assert row(world)["origin"] == "pipeline", "replaced by the copy"
    with zipfile.ZipFile(world.library / SERIES / "Vol.1 Ch.2.cbz") as z:
        names = z.namelist()
    assert names[0].startswith("000_cover."), "a chapter keeps its cover"
    assert row(world)["cover_state"] == "volume:1", "a chapter keeps its cover"


@budget(load="db", seconds=10)
def test_a_busy_file_holds_the_copy_and_chapter_drop_lets_it_go(world):
    library(world)
    world.rows("UPDATE published_file SET pending_error = 'stuck' WHERE library_path LIKE '%%Ch.2.cbz' RETURNING id")
    download = copy(world, width=20)
    through(world)
    ((chapter_id, status, error),) = world.rows("SELECT id, status, last_error FROM chapter WHERE kind = 'download'")
    assert status == "needs_human"
    assert "busy" in error

    cli.chapter_drop(world.cfg, argparse.Namespace(chapter=chapter_id))
    assert not download.exists()
    assert world.rows("SELECT count(*) FROM handled_chapter WHERE outcome = 'dropped'") == [(1,)]


@budget(load="db", seconds=10)
@pytest.mark.parametrize("step", [1, 2, 3, 4])
def test_a_crash_after_each_act_of_a_copys_replacement_recovers(world, monkeypatch, step):
    library(world)
    copy(world, width=20)
    for part in (intake, intake, process):
        world.run(part)
    with monkeypatch.context() as m:
        crash_after(m, step, "Vol.1 Ch.2.cbz")
        with pytest.raises(KeyboardInterrupt):
            world.run(export)
    world.run(export)
    assert files(world) == ["Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"]
    r = row(world)
    assert (r["origin"], r["median_page_width"], r["pending_copy"]) == ("pipeline", 20, None)


@budget(load="db", seconds=10)
def test_a_copy_changes_no_other_chapters_name(world):
    library(world)
    copy(world, width=20)
    world.download(next(iter(world.suwayomi.manga_rows)), "Chapter 3", data=cbz(pages=4, seed="3"))
    through(world)
    assert files(world) == ["Ch.3.cbz", "Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"], "chapter 3 published beside the copy"


@budget(load="db", seconds=10)
def test_a_dropped_copy_replacement_leaves_the_file_and_records_the_copy_dropped(world, monkeypatch):
    library(world)
    copy(world, width=20)
    with monkeypatch.context() as m:
        m.setattr(retention, "put_library", lambda *_a: (_ for _ in ()).throw(PermissionError("denied")))
        for part in (intake, intake, process, export, export, export):
            world.run(part)
    ((file_id,),) = world.rows("SELECT id FROM published_file WHERE pending_copy IS NOT NULL")
    with closing(db.connect(world.cfg)) as conn:
        rewrite.drop(conn, file_id, world.cfg["workflow"]["attempt_limit"])
    assert row(world)["origin"] == "bulk", "the file stays as it is"
    assert row(world)["pending_copy"] is None, "the file stays as it is"
    assert world.rows(
        "SELECT outcome FROM handled_chapter WHERE identity = (SELECT identity FROM chapter WHERE kind = 'download')"
    ) == [("dropped",)], "the copy is recorded dropped, not published"


@budget(load="db", seconds=10)
def test_a_copy_of_a_file_whose_cover_is_not_read_yet_keeps_the_files_cover(world):
    library(world, cover=("Vol.1 Ch.2.cbz",))
    world.rows("UPDATE published_file SET cover_state = NULL RETURNING id")  # baselined, not yet read by export
    copy(world, width=20)  # 4 pages, as the file's beside its cover page
    for part in (intake, intake, process):
        world.run(part)
    assert world.rows("SELECT v.volume FROM volume_cover v JOIN chapter c ON c.id = v.chapter_id") == [("1",)], (
        "the file's own cover page goes with the copy"
    )


@budget(load="db", seconds=10)
def test_a_copy_of_a_file_holding_another_volumes_cover_takes_none(world):
    library(world, cover=("Vol.1 Ch.2.cbz",))
    world.rows("UPDATE published_file SET cover_state = 'volume:2' WHERE library_path LIKE '%%Ch.2.cbz' RETURNING id")
    copy(world, width=20)
    for part in (intake, intake, process):
        world.run(part)
    assert world.rows("SELECT published_file_id IS NOT NULL FROM chapter WHERE kind = 'download'") == [(True,)], (
        "the copy takes its file"
    )
    assert world.rows("SELECT volume FROM volume_cover") == [], "volume 2's cover in a volume 1 file goes with no copy"


@budget(load="db", seconds=10)
def test_rewrite_drop_of_a_failed_kavita_wait_leaves_the_cover_refresh_to_the_next_export(world):
    kid = library(world)
    copy(world, width=20)
    through(world)  # renamed in; Kavita runs no scan
    for _ in range(3):  # 3 repeat requests, Kavita re-reading nothing: the wait fails at workflow.attempt_limit
        old = "2000-01-01T00:00:00+00:00"
        world.rows("UPDATE meta SET value = %s WHERE key = %s RETURNING key", old, export.REQUESTED_AT)
        world.rows("UPDATE published_file SET indexed_since = %s WHERE indexed_since IS NOT NULL RETURNING id", old)
        world.run(export)
    ((file_id,),) = world.rows("SELECT id FROM published_file WHERE pending_error IS NOT NULL")
    with closing(db.connect(world.cfg)) as conn:
        rewrite.drop(conn, file_id, world.cfg["workflow"]["attempt_limit"])
    assert refreshes(world) == [], "set up: no refresh while the wait ran"
    world.run(export)
    assert refreshes(world) == [("refresh_covers", world.cfg["kavita"]["library_id"], kid)], (
        "the copy's page 1 is new: the dropped wait leaves its cover refresh due"
    )
    assert row(world)["carry_cover"] is None, "the refresh ran: the file is free again"


@budget(load="db", seconds=10)
def test_better_copy_writes_published_file_id_atomically_in_done_record_and_layout_changed_clears_only_took_file(world):
    """after_junk returns Take without writing chapter; layout_changed clears only took_file better copies."""
    library(world)
    copy(world, width=20)
    for part in (intake, intake):
        world.run(part)
    ((sid, fid),) = world.rows("SELECT series_id, id FROM published_file WHERE library_path LIKE '%%Ch.2.cbz'")
    ((cid,),) = world.rows("SELECT id FROM chapter WHERE kind = 'download'")
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "process")
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        outcome = library_copy.after_junk(ctx, ch, NO_EDIT)
        assert isinstance(outcome, library_copy.Take), f"expected Take, got {outcome!r}"
        assert one(conn, "SELECT published_file_id FROM chapter WHERE id = %s", (cid,)) is None, (
            "after_junk must not write published_file_id before Done.record commits"
        )
        with db.transaction(conn):
            outcome.record(conn)
            conn.execute("UPDATE chapter SET stage = 'convert' WHERE id = %s", (cid,))
        assert one(conn, "SELECT published_file_id FROM chapter WHERE id = %s", (cid,)) == fid
        assert one(conn, "SELECT took_file FROM chapter WHERE id = %s", (cid,)) is True

        # Add a new download at convert with a validate-assigned volume_cover (took_file = false)
        ((new_cid,),) = conn.execute(
            """INSERT INTO chapter (series_id, kind, identity, number, stage, status, download_path,
                discovered_at, updated_at)
            VALUES (%s, 'download', '["",null,null,9,""]', 9, 'convert', 'ready', 'downloads/Src/S/Ch.9.cbz',
                '2026-01-01', '2026-01-01') RETURNING id""",
            (sid,),
        ).fetchall()
        with db.transaction(conn):
            conn.execute(
                "INSERT INTO volume_cover (chapter_id, path, sha256, volume) VALUES (%s, 'v.jpg', 'abc', 1)",
                (new_cid,),
            )
            workflow.layout_changed(conn, sid)
        assert one(conn, "SELECT published_file_id FROM chapter WHERE id = %s", (cid,)) is None, (
            "layout_changed clears published_file_id on took_file better copy"
        )
        assert one(conn, "SELECT took_file FROM chapter WHERE id = %s", (cid,)) is False
        assert one(conn, "SELECT count(*) FROM volume_cover WHERE chapter_id = %s", (new_cid,)) == 1, (
            "layout_changed preserves validate-assigned volume_cover on new download"
        )


@budget(load="db", seconds=10)
def test_library_copy_reads_pending_path_when_library_path_moved(world):
    """library_copy._file_path falls back to pending_path when library_path was already renamed."""
    library(world)
    copy(world, width=20)
    for part in (intake, intake):
        world.run(part)
    ((fid, lib_path),) = world.rows("SELECT id, library_path FROM published_file WHERE library_path LIKE '%%Ch.2.cbz'")
    ((cid,),) = world.rows("SELECT id FROM chapter WHERE kind = 'download'")
    old_local = config.to_local(world.cfg, lib_path)
    new_stored = lib_path.replace("Ch.2.cbz", "Ch.002.cbz")
    new_local = config.to_local(world.cfg, new_stored)
    old_local.rename(new_local)
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """UPDATE published_file
                SET pending_path = %s, pending_staged = 'staging/s.cbz', pending_step = 1
                WHERE id = %s""",
                (new_stored, fid),
            )
        ctx = world.context(conn, "process")
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        pub = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (fid,))
        assert library_copy.judge(ctx, ch) is None
        measured = library_copy.original(ctx, pub)
        assert measured.pages_in > 0


@budget(load="db", seconds=10)
def test_take_record_raises_and_rolls_back_when_file_becomes_busy_mid_junk(world):
    """If FILE_BUSY flips between after_junk and Done.record, record raises RuntimeError and rolls back."""
    library(world)
    copy(world, width=20)
    for part in (intake, intake):
        world.run(part)
    ((fid,),) = world.rows("SELECT id FROM published_file WHERE library_path LIKE '%%Ch.2.cbz'")
    ((cid,),) = world.rows("SELECT id FROM chapter WHERE kind = 'download'")
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "process")
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        outcome = library_copy.after_junk(ctx, ch, NO_EDIT)
        assert isinstance(outcome, library_copy.Take)
        with db.transaction(conn):
            conn.execute(
                """UPDATE published_file
                SET pending_path = library_path, pending_staged = 'staging/s.cbz', pending_step = 0
                WHERE id = %s""",
                (fid,),
            )
        with pytest.raises(RuntimeError, match="became busy before junk finished"), db.transaction(conn):
            outcome.record(conn)
        assert one(conn, "SELECT published_file_id FROM chapter WHERE id = %s", (cid,)) is None
        assert one(conn, "SELECT took_file FROM chapter WHERE id = %s", (cid,)) is False


@budget(load="db", seconds=10)
@pytest.mark.parametrize("origin", ["bulk", "library"])
def test_a_download_taken_past_the_same_chapter_test_replaces_its_file(world, origin):
    """A held download a person took replaces its file (SPEC "Library copies")."""
    library(world)
    download = copy(world, width=16, n=8)  # 8 pages against the file's 4: not the same chapter
    for part in (intake, intake, process):
        world.run(part)
    ((chapter_id, error),) = world.rows("SELECT id, last_error FROM chapter WHERE kind = 'download'")
    assert error.startswith(workflow.COPY_HELD), "set up: held as not the same chapter"
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE published_file SET origin = %s", (origin,))
    with closing(db.connect(world.cfg)) as conn:
        library_copy.take(world.cfg, conn, chapter_id)
    for part in (process, intake, export):
        world.run(part)
    assert files(world) == ["Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"], "1 file, under its name"
    assert not download.exists(), "the download put aside at publish"
    r = row(world)
    assert (r["origin"], r["pages_in"], r["source_name"]) == ("pipeline", 8, "Chapter 2"), "the row is the download's"
    assert r["previous"] is not None, "the replaced file is kept: rewrite restore undoes the take"


def chosen(world, name="Chapter 2", width=15, n=4, choose=0):
    """Add a download of chapter 2 and record its Suwayomi chapter (plus choose) as Vol.1 Ch.2's chosen copy.

    width 15 < 0.95 x 16: by the rule alone a duplicate. Returns the download's path.
    """
    manga = next((i for i, m in world.suwayomi.manga_rows.items() if m["title"] == SERIES), None)
    suwayomi_id, path = world.download(manga or world.manga(SERIES), name, data=pages(width, n, name))
    world.rows(
        "UPDATE published_file SET take_chapter = %s WHERE library_path LIKE '%%Ch.2.cbz' RETURNING id",
        suwayomi_id + choose,
    )
    return path


@budget(load="db", seconds=10)
def test_a_chosen_copy_the_rule_finds_a_duplicate_replaces_its_file(world):
    """Source replace --take (SPEC "Library copies"): a duplicate of the file's chosen copy is better."""
    library(world)
    download = chosen(world)
    through(world)
    r = row(world)
    assert (r["origin"], r["median_page_width"], r["source_name"]) == ("pipeline", 15, "Chapter 2"), "taken"
    assert not download.exists(), "the download put aside at publish"
    assert r["take_chapter"] is None, "the chosen copy clears its choice once taken"


@budget(load="db", seconds=10)
@pytest.mark.parametrize("outcome", ["published", "duplicate"])
def test_a_chosen_copy_matching_handled_chapter_replaces_and_clears_then_repeat_is_put_aside(world, outcome):
    """A chosen copy skips handled.put_aside, clears take_chapter on settle, and a repeat copy is then put aside."""
    library(world)
    download = chosen(world)
    ((sid, take_id),) = world.rows(
        "SELECT series_id, take_chapter FROM published_file WHERE library_path LIKE '%%Ch.2.cbz'"
    )
    digest = archive.pages_digest(download)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        handled.record(conn, sid, '["", null, "", "2", ""]', outcome, digest)
    through(world)
    r = row(world)
    assert (r["origin"], r["median_page_width"], r["take_chapter"]) == ("pipeline", 15, None)
    assert not download.exists(), "the download put aside at publish"
    download.write_bytes(pages(15, 4, "Chapter 2"))
    settle(download)
    world.suwayomi.chapter_rows[take_id]["isDownloaded"] = True
    world.run(intake)
    world.run(intake)
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'download'") == [(2,)]
    ((stage, status, error),) = world.rows(
        "SELECT stage, status, last_error FROM chapter WHERE kind = 'download' ORDER BY id DESC LIMIT 1"
    )
    assert stage == "discover"
    assert status == "done"
    assert "handled chapter" in error
    assert not download.exists(), "repeat download put aside at discover once take_chapter cleared"


@budget(load="db", seconds=10)
def test_repeating_take_on_a_file_already_holding_those_pages_is_put_aside(world):
    """A 2nd --take naming a file whose current dossier already holds the download's digest is put aside at discover."""
    library(world)
    download = chosen(world)
    ((take_id,),) = world.rows("SELECT take_chapter FROM published_file WHERE library_path LIKE '%%Ch.2.cbz'")
    through(world)
    first = row(world)
    assert first["junk_dossier"] is not None
    prev_before = first["previous"]
    world.rows("UPDATE published_file SET take_chapter = %s WHERE library_path LIKE '%%Ch.2.cbz' RETURNING id", take_id)
    download.write_bytes(pages(15, 4, "Chapter 2"))
    settle(download)
    world.suwayomi.chapter_rows[take_id]["isDownloaded"] = True
    world.run(intake)
    world.run(intake)
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'download'") == [(2,)]
    ((stage, status, error),) = world.rows(
        "SELECT stage, status, last_error FROM chapter WHERE kind = 'download' ORDER BY id DESC LIMIT 1"
    )
    assert stage == "discover"
    assert status == "done"
    assert "handled chapter" in error
    assert not download.exists()
    assert row(world)["previous"] == prev_before


@budget(load="db", seconds=10)
def test_repeat_chosen_copy_during_pending_replace_is_put_aside_at_discover(world, monkeypatch):
    """A repeat download between publish_run and _settle is put aside instead of hitting needs_human."""
    library(world)
    download = chosen(world)
    ((take_id,),) = world.rows("SELECT take_chapter FROM published_file WHERE library_path LIKE '%%Ch.2.cbz'")
    for part in (intake, intake, process):
        world.run(part)
    with monkeypatch.context() as m:
        crash_after(m, 1, "Vol.1 Ch.2.cbz")
        with pytest.raises(KeyboardInterrupt):
            world.run(export)
    mid = row(world)
    assert mid["pending_copy"] is not None
    assert mid["take_chapter"] == take_id
    download.write_bytes(pages(15, 4, "Chapter 2"))
    settle(download)
    world.suwayomi.chapter_rows[take_id]["isDownloaded"] = True
    world.run(intake)
    world.run(intake)
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'download'") == [(2,)]
    ((stage, status, error),) = world.rows(
        "SELECT stage, status, last_error FROM chapter WHERE kind = 'download' ORDER BY id DESC LIMIT 1"
    )
    assert stage == "discover"
    assert status == "done"
    assert "handled chapter" in error
    assert not download.exists()


@budget(load="db", seconds=10)
def test_a_different_chapter_replacing_a_file_keeps_take_chapter(world):
    """A better copy from another Suwayomi chapter leaves the file's chosen copy intact."""
    library(world)
    manga = next((i for i, m in world.suwayomi.manga_rows.items() if m["title"] == SERIES), None)
    manga = manga or world.manga(SERIES)
    suwayomi_id, _path = world.download(manga, "Chapter 2", data=pages(20, 4, "Chapter 2"))
    world.rows(
        "UPDATE published_file SET take_chapter = %s WHERE library_path LIKE '%%Ch.2.cbz' RETURNING id",
        suwayomi_id + 1000,
    )
    through(world)
    r = row(world)
    assert (r["origin"], r["median_page_width"], r["take_chapter"]) == ("pipeline", 20, suwayomi_id + 1000)


@budget(load="db", seconds=10)
def test_a_choice_naming_another_suwayomi_chapter_leaves_the_rule_alone(world):
    """A re-download from another Suwayomi chapter is judged by the rule alone: a duplicate is dropped."""
    library(world)
    chosen(world, choose=1000)
    through(world)
    ((error,),) = world.rows("SELECT last_error FROM chapter WHERE kind = 'download'")
    assert "a duplicate" in error, "the choice names another Suwayomi chapter"
    assert row(world)["origin"] == "bulk"


@budget(load="db", seconds=10)
def test_a_hand_placed_duplicate_of_a_file_with_no_choice_is_dropped(world):
    """No Suwayomi chapter and no choice: None never matches None."""
    library(world)
    copy(world, width=15)
    for part in (intake, intake):
        world.run(part)
    world.rows("UPDATE chapter SET suwayomi_chapter_id = NULL WHERE kind = 'download' RETURNING id")
    for part in (process, export):
        world.run(part)
    ((error,),) = world.rows("SELECT last_error FROM chapter WHERE kind = 'download'")
    assert "a duplicate" in error, "a hand-placed download is judged by the rule alone"
    assert row(world)["origin"] == "bulk"


@budget(load="db", seconds=10)
def test_a_chosen_copy_that_is_not_the_same_chapter_is_still_held(world):
    """The choice overrides only a duplicate: not the same chapter is held for a person."""
    library(world)
    chosen(world, width=16, n=8)  # 8 pages against the file's 4
    for part in (intake, intake, process):
        world.run(part)
    ((status, error),) = world.rows("SELECT status, last_error FROM chapter WHERE kind = 'download'")
    assert (status, error.startswith(workflow.COPY_HELD)) == ("needs_human", True), error


@budget(load="db", seconds=15)
def test_a_chosen_copy_sent_back_to_junk_by_a_layout_change_is_taken_again(world):
    """layout_changed clears the chapter's take; the choice on the file takes it again at junk."""
    library(world)
    chosen(world)
    for part in (intake, intake, process):
        world.run(part)
    ((sid, cid),) = world.rows("SELECT series_id, id FROM chapter WHERE kind = 'download' AND took_file")
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET stage = 'convert', status = 'ready' WHERE id = %s", (cid,))
        workflow.layout_changed(conn, sid)
    assert world.rows("SELECT stage, took_file FROM chapter WHERE id = %s", cid) == [("junk", False)], "set up"
    for part in (process, export):
        world.run(part)
    assert row(world)["source_name"] == "Chapter 2", "taken again"
