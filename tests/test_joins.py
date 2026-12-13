"""Split chapters' joins (SPEC "Retroactive updates", Split chapters): a run of published parts becomes chapter N."""

import io
import zipfile
from contextlib import closing

import pytest

from manga_pipeline import archive, comicinfo, config, db, export, intake, joins, process, rewrite, state, workflow
from manga_pipeline.db import sql

from tests.builders import add_series
from tests.timing import budget
from tests.world import World, cbz
from tests.world import comicinfo as comicinfo_xml

SERIES = "Solo Leveling"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def published(world, *chapters):
    """Add the bulk series and publish the chapters (Suwayomi names, e.g. "Chapter 3.1") through the pipeline.

    Each download holds 4 pages. Returns the Kavita id once every file is confirmed and no join runs yet: the cap is
    0 while they are published.
    """
    world.cfg["export"]["rewrites_open"] = 0
    kid = world.kavita_series(SERIES, basis="filename")
    manga = world.manga(SERIES)
    for name in chapters:
        world.download(manga, name, data=cbz(pages=4, seed=name))
    for part in (intake, intake, process, export):
        world.run(part)
    world.kavita.run_scans()
    world.run(export)
    world.cfg["export"]["rewrites_open"] = 50
    return kid


def files(world):
    return sorted(p.name for p in (world.library / SERIES).iterdir() if p.name.endswith(".cbz"))


def pages(path):
    """Return the page members' bytes of a CBZ, in reading order."""
    with zipfile.ZipFile(path) as z:
        return [z.read(n) for n in archive.archive_pages(z.namelist())]


def scan(world):
    world.rows("UPDATE meta SET value = '2000-01-01T00:00:00+00:00' WHERE key = %s RETURNING key", export.REQUESTED_AT)
    world.run(export)
    world.kavita.run_scans()


def read(world, kid, name, n):
    f = next(f for f in world.kavita.series_files(kid) if f["path"].name == name)
    world.kavita.save_progress(kid, f["volume_id"], f["chapter_id"], n)


def progress(world, kid):
    return {f["path"].name: (f["pages_read"], f["pages"]) for f in world.kavita.series_files(kid)}


@budget(load="db", seconds=60)
def test_a_published_run_ends_as_1_file_holding_every_page_in_order_with_progress_kept(world):
    kid = published(world, "Chapter 3.1", "Chapter 3.2")
    folder = world.library / SERIES
    assert {"Ch.3.1.cbz", "Ch.3.2.cbz"} <= set(files(world)), "set up: each part published alone first"
    parts = pages(folder / "Ch.3.1.cbz") + pages(folder / "Ch.3.2.cbz")
    read(world, kid, "Ch.3.1.cbz", 4)  # read in full
    read(world, kid, "Ch.3.2.cbz", 2)
    world.run(export)  # queues the join, builds it, queues and finishes the replacement
    assert "Ch.3.cbz" in files(world), "chapter N"
    assert not {"Ch.3.1.cbz", "Ch.3.2.cbz"} & set(files(world)), "the parts are gone from the library"
    assert pages(folder / "Ch.3.cbz") == parts, "every page of both parts, byte for byte, in order"
    with zipfile.ZipFile(folder / "Ch.3.cbz") as z:
        fields = comicinfo.read_all(z.read(archive.COMICINFO))
        entries = comicinfo.read_pages(z.read(archive.COMICINFO))
    assert (fields["Number"], fields["Title"], fields["PageCount"]) == ("3", "Chapter 3", "8")
    assert [e["Image"] for e in entries] == [str(i) for i in range(8)], "1 Page entry per page, re-indexed"
    rows = world.rows(
        """SELECT library_path, comicinfo_number, joined_parts, identity::jsonb ->> 3 FROM published_file
        WHERE library_path LIKE %s""",
        f"library/{SERIES}/Ch.3%",
    )
    assert rows == [(f"library/{SERIES}/Ch.3.cbz", "3", 2, "3")], "1 row: chapter N, holding 2 parts"
    kept = {p.name for p in config.abs_path(world.cfg["paths"]["retention"]).rglob("*.cbz")}
    assert {"Ch.3.1.cbz", "Ch.3.2.cbz"} <= kept, "both parts kept the retention way"
    scan(world)
    world.run(export)
    assert progress(world, kid)["Ch.3.cbz"][0] == 6, "part 1 read in full (4) plus 2 pages of part 2"


@budget(load="db", seconds=60)
def test_a_later_part_joins_the_joined_file(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    world.run(export)
    scan(world)
    world.run(export)
    before = pages(world.library / SERIES / "Ch.3.cbz")
    manga = world.suwayomi.manga_rows and next(iter(world.suwayomi.manga_rows))
    world.download(manga, "Chapter 3.3", data=cbz(pages=4, seed="3.3"))
    world.cfg["export"]["rewrites_open"] = 0
    for part in (intake, intake, process, export):
        world.run(part)
    scan(world)
    world.run(export)  # confirmed
    part3 = pages(world.library / SERIES / "Ch.3.3.cbz")
    world.cfg["export"]["rewrites_open"] = 50
    world.run(export)
    assert pages(world.library / SERIES / "Ch.3.cbz") == before + part3, "the joined file, then part 3"
    assert world.rows("SELECT joined_parts FROM published_file WHERE comicinfo_number = '3'") == [(3,)]
    assert "Ch.3.3.cbz" not in files(world)


@budget(load="db", seconds=60)
def test_join_parts_false_keeps_the_parts(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    folder = config.abs_path(world.cfg["paths"]["naming_overrides"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{SERIES}.yaml").write_bytes(b"join_parts: false\n")
    world.run(export)
    assert {"Ch.3.1.cbz", "Ch.3.2.cbz"} <= set(files(world)), "the series' switch: no join"


@budget(load="db", seconds=60)
def test_a_part_still_open_holds_the_join(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    manga = next(iter(world.suwayomi.manga_rows))
    world.download(manga, "Chapter 3.2", "Other", data=cbz(pages=4, seed="other 3.2"))
    world.run(intake)  # discovered: open, its key the part's
    world.run(export)
    assert {"Ch.3.1.cbz", "Ch.3.2.cbz"} <= set(files(world)), "no join while a download of a part is open"


@budget(load="db", seconds=60)
def test_the_parts_done_chapters_name_the_joined_file_and_their_rows_go(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    (part2,) = world.rows("SELECT id FROM published_file WHERE comicinfo_number = '3.2'")[0]
    named = world.rows("SELECT count(*) FROM chapter WHERE published_file_id = %s", part2)[0][0]
    world.rows(
        "UPDATE chapter SET published_file_id = %s WHERE library_path LIKE %s RETURNING id",
        part2,
        f"library/{SERIES}/Ch.3.2.cbz",
    )  # as a conversion's chapter names its adopted file
    world.run(export)
    (joined,) = world.rows("SELECT id FROM published_file WHERE comicinfo_number = '3'")[0]
    assert world.rows("SELECT count(*) FROM published_file WHERE id = %s", part2) == [(0,)], "the part's row is gone"
    assert world.rows("SELECT count(*) FROM chapter WHERE published_file_id = %s", joined)[0][0] >= named + 1, (
        "every chapter that named it names the joined file"
    )


@budget(load="db", seconds=60)
def test_a_reset_or_a_dropped_join_leaves_no_file_busy(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    busy = sql.SQL("SELECT count(*) FROM published_file p WHERE {}").format(rewrite.BUSY.format(p=sql.Identifier("p")))

    # 1. workflow.drop_chapter on a needs_human join chapter frees both files
    with closing(db.connect(world.cfg)) as conn:
        joins.queue(world.context(conn, "export"))
    assert world.rows(busy)[0][0] == 2, "an open join holds both files"
    ((join_cid,),) = world.rows("SELECT id FROM chapter WHERE kind = 'rewrite' AND status = 'ready'")
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'needs_human' WHERE id = %s", (join_cid,))
        workflow.drop_chapter(conn, join_cid, lambda _c, _r: None)
    assert world.rows(busy)[0][0] == 0, "dropping the join chapter frees both files"

    # 2. rewrite.drop on a queued join (pending_parts IS NOT NULL) frees both files
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        joins.queue(ctx)
        workflow.drain(ctx, {"comicinfo": joins.comicinfo_run, "publish": rewrite.publish_run})
    ((first_fid,),) = world.rows("SELECT id FROM published_file WHERE pending_parts IS NOT NULL")
    assert world.rows(busy)[0][0] == 2, "a queued join with pending_parts holds both files"
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            conn.execute("UPDATE published_file SET pending_attempts = 10 WHERE id = %s", (first_fid,))
        rewrite.drop(conn, first_fid, 10)
    assert world.rows(busy)[0][0] == 0, "rewrite.drop clears pending_parts and frees both files"

    # 3. state.reset on an open join frees both files
    with closing(db.connect(world.cfg)) as conn:
        joins.queue(world.context(conn, "export"))
    assert world.rows(busy)[0][0] == 2, "an open join holds both files"
    with closing(db.connect(world.cfg)) as conn:
        state.reset(world.cfg, conn)
    assert world.rows(busy)[0][0] == 0, "a reset deletes the chapter: nothing holds them"


@budget(load="db", seconds=60)
def test_a_finish_stopped_while_removing_the_parts_is_finished_by_the_next_run(world, monkeypatch):
    published(world, "Chapter 3.1", "Chapter 3.2")
    real = rewrite.record_step

    def stops_after_the_files(conn, file_id, step):
        if step == rewrite.STEP_PARTS_REMOVED:
            msg = "stopped after the files went, before the step was recorded"
            raise RuntimeError(msg)
        return real(conn, file_id, step)

    with monkeypatch.context() as m:
        m.setattr(rewrite, "record_step", stops_after_the_files)
        world.run(export)
    assert world.rows("SELECT count(*) FROM published_file WHERE pending_error IS NOT NULL") == [(1,)], "recorded"
    world.rows("UPDATE published_file SET pending_error = NULL RETURNING id")
    world.run(export)  # the step again: the files already gone are skipped
    assert world.rows(
        "SELECT comicinfo_number, joined_parts FROM published_file WHERE comicinfo_number LIKE '3%%'"
    ) == [("3", 2)], "settled: 1 row, chapter N holding 2 parts"


@budget(load="db", seconds=60)
def test_an_unreadable_part_holds_the_join_for_a_person(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    (world.library / SERIES / "Ch.3.2.cbz").write_bytes(b"not a zip")
    world.run(export)
    assert world.rows("SELECT status FROM chapter WHERE join_parts IS NOT NULL") == [("needs_human",)]
    assert {"Ch.3.1.cbz", "Ch.3.2.cbz"} <= set(files(world)), "nothing changed in the library"


def joined(world):
    """Publish parts 3.1 and 3.2 and join them; Kavita re-reads the joined file. Returns the Suwayomi manga id."""
    published(world, "Chapter 3.1", "Chapter 3.2")
    world.run(export)
    scan(world)
    world.run(export)
    assert "Ch.3.cbz" in files(world), "set up"
    return next(iter(world.suwayomi.manga_rows))


@budget(load="db", seconds=60)
def test_a_download_of_a_part_the_joined_file_holds_is_dropped_at_discover(world):
    manga = joined(world)
    world.download(manga, "Chapter 3.2", "Other", data=cbz(pages=4, seed="other 3.2"))
    world.run(intake)
    rows = world.rows(
        "SELECT stage, status FROM chapter WHERE identity::jsonb ->> 3 = '3.2' AND status = 'done' ORDER BY id"
    )
    assert rows[-1] == ("discover", "done"), "dropped at discover, before validate"
    assert world.rows(
        "SELECT outcome FROM handled_chapter WHERE identity::jsonb ->> 3 = '3.2' ORDER BY id DESC LIMIT 1"
    ) == [("duplicate",)], "recorded handled, so a refresh does not queue it again"
    kept = {p.name for p in config.abs_path(world.cfg["paths"]["retention"]).rglob("*.cbz")}
    assert any("3.2" in n for n in kept), "the download is put aside the retention way"
    assert "Ch.3.2.cbz" not in files(world)


@budget(load="db", seconds=60)
def test_a_part_the_joined_file_does_not_hold_is_not_dropped(world):
    manga = joined(world)
    world.download(manga, "Chapter 3.3", data=cbz(pages=4, seed="3.3"))
    world.run(intake)
    assert world.rows("SELECT status FROM chapter WHERE identity::jsonb ->> 3 = '3.3'") != [("done",)], "it goes on"


@budget(load="db", seconds=60)
def test_a_part_past_discover_when_its_join_finished_is_dropped_at_junk(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    with closing(db.connect(world.cfg)) as conn:
        joins.queue(world.context(conn, "export"))  # queued before the download below is discovered
    manga = next(iter(world.suwayomi.manga_rows))
    world.download(manga, "Chapter 3.2", "Other", data=cbz(pages=4, seed="other 3.2"))
    world.run(intake)  # discover finds no joined file yet: the download goes on to junk
    world.run(export)  # the join finishes
    assert "Ch.3.cbz" in files(world), "set up: joined"
    world.run(process)
    assert world.rows(
        """SELECT stage, status FROM chapter WHERE kind = 'download' AND identity::jsonb ->> 3 = '3.2'
        ORDER BY id DESC LIMIT 1"""
    ) == [("junk", "done")], "dropped at junk's start"
    assert "Ch.3.2.cbz" not in files(world)


@budget(load="db", seconds=60)
def test_a_run_of_3_read_in_full_is_1_file_marked_read(world):
    kid = published(world, "Chapter 3.1", "Chapter 3.2", "Chapter 3.3")
    for name in ("Ch.3.1.cbz", "Ch.3.2.cbz", "Ch.3.3.cbz"):
        read(world, kid, name, 4)
    world.run(export)
    assert world.rows("SELECT joined_parts, pages_in FROM published_file WHERE comicinfo_number = '3'") == [(3, 12)], (
        "3 parts, their page counts summed"
    )
    scan(world)
    world.run(export)
    assert progress(world, kid)["Ch.3.cbz"] == (12, 12), "every part read: the joined chapter is read"


@budget(load="db", seconds=60)
def test_no_join_while_the_cap_is_full_or_for_a_series_out_of_scope(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    world.cfg["export"]["rewrites_open"] = 0
    world.run(export)
    assert world.rows("SELECT count(*) FROM chapter WHERE join_parts IS NOT NULL") == [(0,)], "the cap counts joins"
    world.cfg["export"]["rewrites_open"] = 50
    world.cfg["series"]["only"] = ["Another Series"]
    world.run(export)
    assert world.rows("SELECT count(*) FROM chapter WHERE join_parts IS NOT NULL") == [(0,)], "out of scope"


@budget(load="db", seconds=60)
def test_a_later_parts_volume_cover_and_its_page_entry_are_left_out(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    path = world.library / SERIES / "Ch.3.2.cbz"
    with zipfile.ZipFile(path) as z:
        names = archive.archive_pages(z.namelist())
        members = [(n, z.read(n)) for n in names]
        xml = z.read(archive.COMICINFO)
    entries = comicinfo.read_pages(xml)
    fields = comicinfo.read_all(xml)
    cover_entry = {"Image": "0", "Type": "FrontCover"}
    shifted = [cover_entry, *({**e, "Image": str(int(e["Image"]) + 1)} for e in entries)]
    fields["PageCount"] = str(len(members) + 1)
    archive.write(
        path,
        [("000_cover.png", members[0][1]), *members, (archive.COMICINFO, comicinfo.build(fields, shifted))],
    )
    world.rows(
        "UPDATE published_file SET size = %s WHERE library_path LIKE %s RETURNING id",
        path.stat().st_size,
        "%Ch.3.2.cbz",
    )
    world.run(export)
    joined = world.library / SERIES / "Ch.3.cbz"
    with zipfile.ZipFile(joined) as z:
        names = archive.archive_pages(z.namelist())
        got = comicinfo.read_pages(z.read(archive.COMICINFO))
    assert len(names) == 8, "4 pages of each part"
    assert not any("cover" in n for n in names), "part 2's volume cover is left out"
    assert names == sorted(names), "pages named in reading order"
    assert len(got) == 8, "1 Page entry per page"
    assert not any(e.get("Type") == "FrontCover" for e in got), "the cover's Page entry goes too"


@budget(load="db", seconds=60)
def test_a_missing_part_holds_the_join_for_a_person(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    (world.library / SERIES / "Ch.3.2.cbz").unlink()
    world.run(export)
    assert world.rows("SELECT status, attempts FROM chapter WHERE join_parts IS NOT NULL") == [("needs_human", 0)], (
        "held at once, not retried"
    )


@budget(load="db", seconds=60)
def test_a_joined_file_has_no_original(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    assert world.rows(
        "SELECT count(original) FROM published_file WHERE library_path LIKE %s", f"library/{SERIES}/Ch.3.%%"
    ) == [(2,)], "set up: each part recorded its own download"
    world.run(export)  # joins them
    assert world.rows("SELECT original FROM published_file WHERE library_path = %s", f"library/{SERIES}/Ch.3.cbz") == [
        (None,)
    ], "its pages come from several downloads: no single original (SPEC 'Retroactive updates')"


@budget(load="db", seconds=60)
def test_deferred_join_queues_on_next_export_when_series_naming_is_clean(world):
    published(world, "Chapter 3.1", "Chapter 3.2")
    world.cfg["export"]["rewrites_open"] = 0
    world.run(export)  # cap=0 defers join, while series_naming is compared/clean
    assert world.rows("SELECT count(*) FROM chapter WHERE join_parts IS NOT NULL") == [(0,)]
    world.rows("UPDATE series_naming SET dirty = false RETURNING series_id")
    world.cfg["export"]["rewrites_open"] = 10
    world.run(export)
    assert (world.library / SERIES / "Ch.3.cbz").exists(), "deferred join queues on next export even with dirty=false"


def _add_part(conn, series_id, path, number, *, title=None):
    return db.one_row(
        conn,
        """INSERT INTO published_file (series_id, library_path, identity, state, size, origin,
            comicinfo_series, comicinfo_number, comicinfo_title)
        VALUES (%s, %s, %s, 'confirmed', 100, 'pipeline', 'S', %s, %s)
        RETURNING id""",
        (series_id, path, f'["", null, "", "{number}", ""]', number, title),
    )[0]


@budget(load="db")
def test_published_returns_the_series_files_with_confirmed_and_joined_flags(world):
    """joins.published(conn, series_id) returns that series' files only, with their confirmed and joined flags."""
    with closing(db.connect(world.cfg)) as conn:
        sid1 = add_series(conn, "Alpha", status="ok")
        sid2 = add_series(conn, "Beta", status="ok")
        with db.transaction(conn):
            _add_part(conn, sid1, "library/Alpha/Ch.1.1.cbz", "1.1")
            fid2 = _add_part(conn, sid2, "library/Beta/Ch.2.cbz", "2")
            conn.execute("UPDATE published_file SET state = 'unconfirmed', joined_parts = 2 WHERE id = %s", (fid2,))
        alpha, beta = joins.published(conn, sid1), joins.published(conn, sid2)
    assert [(f.confirmed, f.joined) for f in alpha] == [(True, None)], "Alpha's 1 file, confirmed"
    assert [(f.id, f.confirmed, f.joined) for f in beta] == [(fid2, False, 2)], "Beta's 1 file, not confirmed, joined"


@budget(load="db")
def test_queue_skips_malformed_override_and_stops_mid_loop_when_cap_fills(world):
    """Ensures joins.queue skips a series with a malformed override and stops when cap fills mid-series."""
    with closing(db.connect(world.cfg)) as conn:
        sid_no_run = add_series(conn, "NoRun", status="ok")
        sid_off = add_series(conn, "JoinOff", status="ok")
        sid_bad = add_series(conn, "BadOverride", status="ok")
        sid_ok = add_series(conn, "GoodSeries", status="ok")
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = name")
        overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
        overrides.mkdir(parents=True, exist_ok=True)
        (overrides / "JoinOff.yaml").write_text("join_parts: false\n", encoding="utf-8")
        (overrides / "BadOverride.yaml").write_text("volumes: [unclosed\n", encoding="utf-8")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = 101 WHERE id = %s", (sid_no_run,))
            conn.execute("UPDATE series SET kavita_series_id = 100 WHERE id = %s", (sid_off,))
            conn.execute("UPDATE series SET kavita_series_id = 102 WHERE id = %s", (sid_bad,))
            conn.execute("UPDATE series SET kavita_series_id = 103 WHERE id = %s", (sid_ok,))
            _add_part(conn, sid_no_run, "library/NoRun/Ch.1.1.cbz", "1.1")
            _add_part(conn, sid_off, "library/JoinOff/Ch.1.1.cbz", "1.1")
            _add_part(conn, sid_off, "library/JoinOff/Ch.1.2.cbz", "1.2")
            _add_part(conn, sid_bad, "library/BadOverride/Ch.1.1.cbz", "1.1")
            _add_part(conn, sid_bad, "library/BadOverride/Ch.1.2.cbz", "1.2")
            _add_part(conn, sid_ok, "library/GoodSeries/Ch.1.1.cbz", "1.1")
            _add_part(conn, sid_ok, "library/GoodSeries/Ch.1.2.cbz", "1.2")
            _add_part(conn, sid_ok, "library/GoodSeries/Ch.2.1.cbz", "2.1")
            _add_part(conn, sid_ok, "library/GoodSeries/Ch.2.2.cbz", "2.2")
        world.cfg["export"]["rewrites_open"] = 1
        joins.queue(world.context(conn, "export"))
        queued = conn.execute("SELECT series_id, comicinfo_number FROM chapter WHERE join_parts IS NOT NULL").fetchall()
    assert [(r["series_id"], r["comicinfo_number"]) for r in queued] == [(sid_ok, "1")]


@budget(load="db")
def test_queue_holds_join_when_download_is_at_discover_or_matches_whole_chapter(world):
    """Checks joins.queue defers a run when a download is at discover or matches the whole chapter number."""
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, "HeldSeries", status="ok")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = 104 WHERE id = %s", (sid,))
            _add_part(conn, sid, "library/HeldSeries/Ch.3.1.cbz", "3.1")
            _add_part(conn, sid, "library/HeldSeries/Ch.3.2.cbz", "3.2")
            cid = db.one_row(
                conn,
                """INSERT INTO chapter (series_id, kind, identity, source, stage, status, discovered_at, updated_at)
                VALUES (%s, 'download', '["", null, "", "99", ""]', 'S', 'discover', 'ready',
                    '2026-01-01', '2026-01-01') RETURNING id""",
                (sid,),
            )[0]
        ctx = world.context(conn, "export")
        joins.queue(ctx)
        assert db.one_row(conn, "SELECT count(*) FROM chapter WHERE join_parts IS NOT NULL")[0] == 0

        with db.transaction(conn):
            conn.execute(
                """UPDATE chapter SET stage = 'junk', number = 3, identity = '["", null, "", "3", ""]' WHERE id = %s""",
                (cid,),
            )
        joins.queue(ctx)
        assert db.one_row(conn, "SELECT count(*) FROM chapter WHERE join_parts IS NOT NULL")[0] == 0

        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'done' WHERE id = %s", (cid,))
        joins.queue(ctx)
        assert db.one_row(conn, "SELECT count(*) FROM chapter WHERE join_parts IS NOT NULL")[0] == 1


@budget(load="db")
def test_join_inherits_first_non_empty_title_and_keeps_first_files_volume_cover(world):
    """Verifies join inherits title from a later part, keeps part 1's cover, and zero-pads >=10 pages."""
    folder = world.library / "Titled"
    folder.mkdir(parents=True, exist_ok=True)
    p1 = folder / "Ch.3.1.cbz"
    p2 = folder / "Ch.3.2.cbz"
    raw1 = cbz(pages=6, seed="p1", comicinfo=comicinfo_xml(Series="Titled", Number=3.1))
    with zipfile.ZipFile(p1, "w") as z_out, zipfile.ZipFile(io.BytesIO(raw1)) as z_in:
        names_in = archive.archive_pages(z_in.namelist())
        z_out.writestr("000_cover.png", z_in.read(names_in[0]))
        for n in names_in:
            z_out.writestr(n, z_in.read(n))
        z_out.writestr(archive.COMICINFO, z_in.read(archive.COMICINFO))
    p2.write_bytes(cbz(pages=5, seed="p2", comicinfo=comicinfo_xml(Series="Titled", Number=3.2, Title="The Awakening")))
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, "Titled", status="ok")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = 105 WHERE id = %s", (sid,))
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'record')",
                (sid,),
            )
            _add_part(conn, sid, "library/Titled/Ch.3.1.cbz", "3.1", title=None)
            _add_part(conn, sid, "library/Titled/Ch.3.2.cbz", "3.2", title="The Awakening")
        ctx = world.context(conn, "export")
        joins.queue(ctx)
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE join_parts IS NOT NULL")
        assert ch["library_path"] == "library/Titled/Ch.3 - The Awakening.cbz"
        workflow.drain(ctx, {"comicinfo": joins.comicinfo_run})
        staged = config.to_local(
            world.cfg, db.one_row(conn, "SELECT staged_path FROM chapter WHERE id = %s", (ch["id"],))[0]
        )
    with zipfile.ZipFile(staged) as z:
        page_names = archive.archive_pages(z.namelist())
        fields = comicinfo.read_all(z.read(archive.COMICINFO))
    assert page_names[0] == "000_cover.png", "first file's leading cover keeps its name"
    assert page_names[1] == "01.png"
    assert page_names[-1] == "11.png"
    assert len(page_names) == 12
    assert fields["Title"] == "The Awakening"
    assert fields["PageCount"] == "12"


@budget(load="db")
def test_comicinfo_run_holds_for_human_on_missing_row_empty_cbz_missing_xml_or_bad_xml(world):
    """Checks joins.comicinfo_run returns NeedsHuman for gone row, empty CBZ, missing XML, and corrupt XML."""
    folder = world.library / "Errors"
    folder.mkdir(parents=True, exist_ok=True)
    p1, p2 = folder / "Ch.1.1.cbz", folder / "Ch.1.2.cbz"
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, "Errors", status="ok")
        with db.transaction(conn):
            fid1 = _add_part(conn, sid, "library/Errors/Ch.1.1.cbz", "1.1")
            fid2 = _add_part(conn, sid, "library/Errors/Ch.1.2.cbz", "1.2")
        ctx = world.context(conn, "export")
        ch_missing_row = db.row(
            id=1,
            series_id=sid,
            published_file_id=fid1,
            join_parts=[999999],
            comicinfo_volume=None,
            comicinfo_number="1",
            comicinfo_title=None,
            claim_count=0,
        )
        res = joins.comicinfo_run(ctx, ch_missing_row)
        assert isinstance(res, workflow.NeedsHuman)
        assert "is gone" in res.reason

        # Empty CBZ (no page members)
        archive.write(p1, [(archive.COMICINFO, comicinfo_xml(Series="Errors", Number=1.1).encode("utf-8"))])
        p2.write_bytes(cbz(pages=2, seed="e2", comicinfo=comicinfo_xml(Series="Errors", Number=1.2)))
        ch = db.row(
            id=1,
            series_id=sid,
            published_file_id=fid1,
            join_parts=[fid2],
            comicinfo_volume=None,
            comicinfo_number="1",
            comicinfo_title=None,
            claim_count=0,
        )
        res_empty = joins.comicinfo_run(ctx, ch)
        assert isinstance(res_empty, workflow.NeedsHuman)
        assert "holds no page" in res_empty.reason

        # Missing ComicInfo.xml in first file
        p1.write_bytes(cbz(pages=2, seed="e1"))
        res_no_xml = joins.comicinfo_run(ctx, ch)
        assert isinstance(res_no_xml, workflow.NeedsHuman)
        assert "holds no ComicInfo.xml" in res_no_xml.reason

        # Unparseable ComicInfo.xml in second file
        p1.write_bytes(cbz(pages=2, seed="e1", comicinfo=comicinfo_xml(Series="Errors", Number=1.1)))
        with zipfile.ZipFile(p2, "w") as z:
            z.writestr("01.png", b"img")
            z.writestr(archive.COMICINFO, b"<ComicInfo><broken")
        res_bad_xml = joins.comicinfo_run(ctx, ch)
        assert isinstance(res_bad_xml, workflow.NeedsHuman)
        assert "cannot be read" in res_bad_xml.reason


@budget(load="db")
def test_comicinfo_run_omits_page_entries_when_any_part_lacks_or_has_incomplete_pages(world):
    """Ensures joined ComicInfo omits Page entries when any part lacks Pages or misses a page index."""
    folder = world.library / "NoPages"
    folder.mkdir(parents=True, exist_ok=True)
    p1, p2 = folder / "Ch.1.1.cbz", folder / "Ch.1.2.cbz"
    xml_with_pages = comicinfo.build({"Series": "NoPages", "Number": "1.1"}, [{"Image": "0"}, {"Image": "1"}])
    xml_no_pages = comicinfo.build({"Series": "NoPages", "Number": "1.2"}, [])
    xml_incomplete = comicinfo.build({"Series": "NoPages", "Number": "1.2"}, [{"Image": "0"}])
    p1.write_bytes(cbz(pages=2, seed="np1", comicinfo=xml_with_pages.decode("utf-8")))
    p2.write_bytes(cbz(pages=2, seed="np2", comicinfo=xml_no_pages.decode("utf-8")))
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, "NoPages", status="ok")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = 106 WHERE id = %s", (sid,))
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'record')",
                (sid,),
            )
            _add_part(conn, sid, "library/NoPages/Ch.1.1.cbz", "1.1")
            _add_part(conn, sid, "library/NoPages/Ch.1.2.cbz", "1.2")
        ctx = world.context(conn, "export")
        joins.queue(ctx)
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE join_parts IS NOT NULL")
        workflow.drain(ctx, {"comicinfo": joins.comicinfo_run})
        staged1 = config.to_local(
            world.cfg, db.one_row(conn, "SELECT staged_path FROM chapter WHERE id = %s", (ch["id"],))[0]
        )
        with zipfile.ZipFile(staged1) as z:
            assert comicinfo.read_pages(z.read(archive.COMICINFO)) == []

        # Incomplete Page entries (only Image="0" for a 2-page file) also yields []
        p2.write_bytes(cbz(pages=2, seed="np2", comicinfo=xml_incomplete.decode("utf-8")))
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET stage = 'comicinfo', status = 'ready' WHERE id = %s", (ch["id"],))
        workflow.drain(ctx, {"comicinfo": joins.comicinfo_run})
        staged2 = config.to_local(
            world.cfg, db.one_row(conn, "SELECT staged_path FROM chapter WHERE id = %s", (ch["id"],))[0]
        )
        with zipfile.ZipFile(staged2) as z:
            assert comicinfo.read_pages(z.read(archive.COMICINFO)) == []
