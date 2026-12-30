"""Retroactive volume cover rewrites (SPEC "Retroactive updates").

A published file whose volume cover should change is rewritten in place through convert (process), comicinfo and
publish, its other pages copied byte for byte, its Page entries shifted and the reader's progress shifted with them.
"""

import hashlib
import io
import json
import struct
import zipfile
from contextlib import closing
from pathlib import PurePosixPath

import pytest
from PIL import Image

from manga_pipeline import (
    archive,
    config,
    db,
    export,
    intake,
    names,
    process,
    retention,
    rewrite,
    rewrite_covers,
    status,
    workflow,
)
from manga_pipeline import comicinfo as comicinfo_xml
from manga_pipeline.clients import http
from manga_pipeline.metadata import covers as cover_images
from manga_pipeline.metadata import human, naming, rewrite_plan

from tests import base_cfg
from tests.builders import claimed, one
from tests.pages import solid_png
from tests.test_rewrites import SERIES, files, override, progress, read, scan
from tests.timing import budget
from tests.world import World, cbz, comicinfo


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def png(width, height=None, colour=(200, 40, 40)):
    return solid_png((width, height or width * 3 // 2), colour)


def jpeg(width=64, colour=(40, 40, 200)):
    out = io.BytesIO()
    Image.new("RGB", (width, width * 3 // 2), colour).save(out, "JPEG")
    return out.getvalue()


def bulk_file(name, number, *, cover=False, mixed=False):
    """Return a bulk file's CBZ (its ComicInfo with Page entries).

    A 000_cover page first when cover, a JPEG page among its PNG pages when mixed.
    """
    data = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(cbz(pages=4, seed=name))) as src, zipfile.ZipFile(data, "w") as z:
        pages = [(n, src.read(n)) for n in src.namelist() if n.endswith(".png")]
        if mixed:
            pages[1] = ("002.jpg", jpeg())
        if cover:
            pages.insert(0, ("000_cover.png", png(64)))
        entries = "".join(f'<Page Image="{i}" ImageSize="{len(d)}" />' for i, (_, d) in enumerate(pages))
        for n, d in pages:
            z.writestr(n, d)
        xml = comicinfo(Series=SERIES, Number=number, Volume=1, Translator="Grp", PageCount=len(pages))
        z.writestr("ComicInfo.xml", xml.replace("</ComicInfo>", f"<Pages>{entries}</Pages></ComicInfo>"))
    return data.getvalue()


def library(world, cover=(), mixed=()):
    """Build the library as test_rewrites.library does: bulk Vol.1 Ch.1 and Vol.1 Ch.2, pipeline Ch.3 with no volume.

    The outputs in cover hold a 000_cover page, which the record does not list yet; those in mixed hold a JPEG page. All
    confirmed, their covers read by export's comparison. Returns the Kavita id.
    """
    bulk = (("Vol.1 Ch.1.cbz", "Grp_Chapter 1", "1", "1"), ("Vol.1 Ch.2.cbz", "Grp_Chapter 2", "2", "1"))
    kid = world.kavita_series(SERIES, bulk=bulk, basis="filename")
    for name, number in (("Vol.1 Ch.1.cbz", 1), ("Vol.1 Ch.2.cbz", 2)):
        (world.library / SERIES / name).write_bytes(bulk_file(name, number, cover=name in cover, mixed=name in mixed))
    world.kavita.scan_library(4)
    world.kavita.run_scans()
    world.download(world.manga(SERIES), "Chapter 3", data=cbz(pages=4, seed="3"))
    for part in (intake, intake, process, export):
        world.run(part)
    world.kavita.run_scans()
    world.run(export)
    assert files(world) == ["Ch.3.cbz", "Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"], "set up"
    assert world.rows("SELECT count(*) FROM published_file WHERE cover_state IS NULL") == [(0,)], "covers read"
    return kid


def recorded_covers(world, kid, covers):
    """Set the series' bulk files' cover_state from covers {volume: output}, matching baseline/backfill."""
    by_output = {name: f"volume:{names.fmt_num(names.to_volume(str(v)))}" for v, name in covers.items()}
    rows = world.rows(
        "SELECT f.id, f.library_path FROM published_file f JOIN series s ON s.id = f.series_id"
        " WHERE s.kavita_series_id = %s AND f.origin = 'bulk'",
        kid,
    )
    for fid, path in rows:
        state = by_output.get(PurePosixPath(path).name, rewrite_covers.NONE)
        world.rows("UPDATE published_file SET cover_state = %s WHERE id = %s RETURNING id", state, fid)


def store_image(world, volume, data):
    """Store the series' volume cover image as intake stores one."""
    sha = hashlib.sha256(data).hexdigest()
    rel = f"volume/{sha}.png"
    path = config.abs_path(world.cfg["paths"]["covers"]) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    world.rows(
        """INSERT INTO series_volume_cover (series_id, volume, source_url, path, sha256)
        SELECT id, %s, 'https://uploads.mangadex.org/covers/x', %s, %s FROM series WHERE origin = 'kavita'
        ON CONFLICT (series_id, volume) DO UPDATE SET path = excluded.path, sha256 = excluded.sha256
        RETURNING series_id""",
        volume,
        rel,
        sha,
    )
    return sha


def members(world, name):
    with zipfile.ZipFile(world.library / SERIES / name) as z:
        return (
            z.namelist(),
            comicinfo_xml.read_all(z.read("ComicInfo.xml")),
            comicinfo_xml.read_pages(z.read("ComicInfo.xml")),
        )


def states(world):
    return dict(world.rows("SELECT library_path, cover_state FROM published_file ORDER BY id"))


def refreshes(world):
    return [w for w in world.kavita.writes if w[0] == "refresh_covers"]


def rewrites(world):
    return world.rows(
        "SELECT stage, status, ((stage = 'convert' OR convert_result IS NOT NULL)"
        " AND NOT EXISTS (SELECT 1 FROM volume_cover v WHERE v.chapter_id = chapter.id))"
        " FROM chapter WHERE kind = 'rewrite' ORDER BY id"
    )


@budget(load="db", seconds=60)
def test_a_cover_stored_after_publish_is_inserted_with_its_volume_in_1_rewrite_and_progress_shifted(world):
    kid = library(world)
    read(world, kid, "Ch.3.cbz", 2)
    override(world, {1: "1-2", 2: "3-"})
    store_image(world, 2, png(900))
    world.run(export)
    assert rewrites(world) == [("convert", "ready", False)], "1 rewrite carries volume, name and cover; at convert"
    world.run(process)
    world.run(export)
    assert files(world) == ["Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz", "Vol.2 Ch.3.cbz"]
    names_, fields, pages = members(world, "Vol.2 Ch.3.cbz")
    assert names_[0] == "000_cover" + names_[1][3:], "the cover goes in first, in the format of the chapter's pages"
    assert pages[0]["Type"] == "FrontCover"
    assert [p["Image"] for p in pages] == [str(i) for i in range(len(pages))]
    assert fields["PageCount"] == str(len(pages))
    assert fields["Volume"] == "2"
    assert states(world)[f"library/{SERIES}/Vol.2 Ch.3.cbz"] == "volume:2"
    scan(world)
    world.run(export)
    assert progress(world, kid)["Vol.2 Ch.3.cbz"][0] == 3, "2 pages read, 1 page put in front"
    assert refreshes(world) == [("refresh_covers", world.cfg["kavita"]["library_id"], kid)], (
        "Kavita asked once to regenerate the series' cover images"
    )
    world.run(export)
    assert len(rewrites(world)) == 1, "nothing more to rewrite"
    assert len(refreshes(world)) == 1, "and not again"


@budget(load="db", seconds=60)
def test_a_moved_boundary_drops_the_old_volumes_cover(world):
    kid = library(world, cover=("Vol.1 Ch.2.cbz",))
    recorded_covers(world, kid, {1: "Vol.1 Ch.2.cbz"})
    world.run(export)  # the covers read again: Ch.2 holds volume 1's, in volume 1: kept
    assert rewrites(world) == []
    assert states(world)[f"library/{SERIES}/Vol.1 Ch.2.cbz"] == "volume:1"
    read(world, kid, "Vol.1 Ch.2.cbz", 3)
    override(world, {1: "1", 2: "2-"})
    world.run(export)
    assert rewrites(world)[0] == ("convert", "ready", True), "volume 2 has no image: volume 1's cover is dropped"
    world.run(process)
    world.run(export)
    names_, fields, pages = members(world, "Vol.1 Ch.2.cbz")
    assert "000_cover.png" not in names_
    assert fields["Volume"] == "2"
    assert len(pages) == 4
    assert "Type" not in pages[0]
    assert [p["Image"] for p in pages] == ["0", "1", "2", "3"]
    assert states(world)[f"library/{SERIES}/Vol.1 Ch.2.cbz"] == "none"
    scan(world)
    world.run(export)
    assert progress(world, kid)["Vol.1 Ch.2.cbz"][0] == 2, "3 pages read, the cover page before them gone"


@budget(load="db", seconds=60)
def test_a_dropped_cover_lowers_the_progress_kavita_kept_for_a_same_name_file(world):
    kid = library(world, cover=("Vol.1 Ch.2.cbz",))
    read(world, kid, "Vol.1 Ch.2.cbz", 3)
    recorded_covers(world, kid, {3: "Vol.1 Ch.2.cbz"})  # volume 3's cover in a volume 1 file
    world.run(export)
    world.run(process)
    world.run(export)
    assert "000_cover.png" not in members(world, "Vol.1 Ch.2.cbz")[0]
    scan(world)
    assert progress(world, kid)["Vol.1 Ch.2.cbz"][0] == 3, "Kavita kept the chapter and its progress unshifted"
    world.run(export)
    assert progress(world, kid)["Vol.1 Ch.2.cbz"][0] == 2, "written lower: the page read is 1 earlier now"


@budget(load="db", seconds=60)
def test_an_unfit_cover_is_recorded_and_tried_again_only_for_a_new_image(world):
    library(world, mixed=("Vol.1 Ch.1.cbz",))
    override(world, {1: "1-2", 2: "3-"})
    sha = store_image(world, 1, png(900))
    before = (world.library / SERIES / "Vol.1 Ch.1.cbz").read_bytes()
    world.run(export)
    world.run(process)
    assert world.rows("SELECT last_error FROM chapter WHERE kind = 'rewrite' AND published_file_id = 1") == [
        ("dropped: volume 1 cover unfit: its pages (JPEG, PNG) share no cover format",)
    ]
    assert states(world)[f"library/{SERIES}/Vol.1 Ch.1.cbz"] == f"unfit:{sha}"
    world.run(export)
    world.run(export)
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'rewrite' AND published_file_id = 1") == [(1,)]
    assert (world.library / SERIES / "Vol.1 Ch.1.cbz").read_bytes() == before, "the file is left as it is"
    store_image(world, 1, png(900, colour=(10, 200, 10)))
    world.run(export)
    assert world.rows("SELECT count(*) FROM chapter WHERE kind = 'rewrite' AND published_file_id = 1") == [(2,)]


@budget(load="db", seconds=60)
def test_an_unfit_cover_for_a_file_holding_another_volumes_cover_still_drops_that_cover(world):
    kid = library(world, cover=("Vol.1 Ch.2.cbz",), mixed=("Vol.1 Ch.2.cbz",))
    recorded_covers(world, kid, {1: "Vol.1 Ch.2.cbz"})
    world.run(export)
    override(world, {1: "1", 2: "2-"})
    sha = store_image(world, 2, png(900))
    world.run(export)
    world.run(process)
    world.run(export)
    assert "000_cover.png" not in members(world, "Vol.1 Ch.2.cbz")[0], "volume 1's cover is gone"
    assert states(world)[f"library/{SERIES}/Vol.1 Ch.2.cbz"] == f"unfit:{sha}"


@budget(load="db", seconds=60)
def test_a_wanted_cover_is_fetched_by_intake_and_inserted_by_the_next_export_and_process(world):
    library(world)
    md = world.sources.mangadex
    md.images[("md-1", "v2.png")] = png(900)
    for kind, payload in (
        ("manga", {"id": "md-1", "attributes": {"originalLanguage": "ko"}}),
        ("covers", [{"volume": "2", "locale": "en", "fileName": "v2.png"}]),
    ):
        world.rows(
            """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
            SELECT id, 'mangadex', %s, %s, %s, '2026-11-01' FROM series WHERE origin = 'kavita'
            ON CONFLICT (series_id, source, kind) DO UPDATE SET payload = excluded.payload RETURNING series_id""",
            kind,
            json.dumps(payload),
            kind,
        )
    override(world, {1: "1-2", 2: "3-"})
    world.run(export)
    assert world.rows("SELECT volume FROM volume_cover_wanted") == [(2,)]
    assert rewrites(world) == [("publish", "done", False)], "the volume changes now; the cover waits for its image"
    world.run(intake)
    assert world.rows("SELECT count(*) FROM volume_cover_wanted") == [(0,)]
    assert world.rows("SELECT volume FROM series_volume_cover") == [(2,)], "fetched by intake"
    scan(world)
    world.run(export)  # the volume rewrite re-read by Kavita and its progress restored: the file is free again
    world.run(export)
    assert rewrites(world)[-1] == ("convert", "ready", False)
    world.run(process)
    world.run(export)
    assert members(world, "Vol.2 Ch.3.cbz")[0][0].startswith("000_cover.")


@budget(load="db", seconds=60)
def test_a_wanted_cover_failing_to_the_limit_is_listed_and_no_longer_fetched(world):
    library(world)
    world.rows(
        """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
        SELECT id, 'mangadex', 'manga', '{"id": "md-1"}', 'm', '2026-11-01' FROM series WHERE origin = 'kavita'
        ON CONFLICT (series_id, source, kind) DO UPDATE SET payload = excluded.payload RETURNING series_id"""
    )
    world.sources.mangadex.images[("md-1", "v2.png")] = b"an error page"
    world.rows(
        """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
        SELECT id, 'mangadex', 'covers', '[{"volume": "2", "locale": "en", "fileName": "v2.png"}]', 'c', '2026-11-01'
        FROM series WHERE origin = 'kavita'
        ON CONFLICT (series_id, source, kind) DO UPDATE SET payload = excluded.payload RETURNING series_id"""
    )
    override(world, {1: "1-2", 2: "3-"})
    world.run(export)
    for _ in range(4):
        world.run(intake)
    ((attempts, error),) = world.rows("SELECT attempts, last_error FROM volume_cover_wanted")
    assert attempts == 3, "3 attempts (workflow.attempt_limit), then left"
    assert "not an image" in error, "3 attempts (workflow.attempt_limit), then left"
    with db.read_only(world.cfg) as conn:
        report = " | ".join(status.report(conn, base_cfg()["workflow"]["attempt_limit"]))
    assert "volume 2 cover not fetched" in report
    assert files(world)[-1] == "Vol.2 Ch.3.cbz", "the volume rewrite went on without the cover"


@budget(load="db", seconds=60)
def test_a_file_that_cannot_be_read_skips_its_series_and_the_run_goes_on(world):
    library(world)
    world.rows("UPDATE published_file SET cover_state = NULL RETURNING id")
    world.rows("DELETE FROM series_naming RETURNING series_id")
    (world.library / SERIES / "Vol.1 Ch.1.cbz").write_bytes(b"not a zip")
    override(world, {1: "1-2", 2: "3-"})
    world.run(export)
    assert rewrites(world) == [], "not compared: its covers are unknown"
    assert world.rows("SELECT naming_hash, dirty FROM series_naming") == [("", True)], (
        "no hash stored: compared again next run"
    )
    with closing(db.read_only(world.cfg)) as conn:
        report = " | ".join(status.report(conn, base_cfg()["workflow"]["attempt_limit"]))
    assert "whose cover is not known yet: 1" in report
    assert f"series 1 ({SERIES}): library/{SERIES}/Vol.1 Ch.1.cbz" in report
    assert "Vol.1 Ch.2.cbz" not in report


@budget(load="db")
def test_status_names_the_series_and_file_of_an_unreadable_fill_states_file(world):
    """Status names the series and file of an unreadable fill_states file, not readable ones."""
    folder = world.library / SERIES
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "Vol.1 Ch.1.cbz").write_bytes(b"not a zip")
    (folder / "Vol.1 Ch.2.cbz").write_bytes(bulk_file("Vol.1 Ch.2.cbz", 2))
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            sid = one(
                conn, "INSERT INTO series (name, origin, status) VALUES (%s, 'kavita', 'ok') RETURNING id", (SERIES,)
            )
            conn.execute(
                """INSERT INTO published_file (series_id, library_path, identity, origin, state, comicinfo_volume)
                VALUES (%s, %s, '["",null,null,1,""]', 'bulk', 'confirmed', '1'),
                       (%s, %s, '["",null,null,2,""]', 'bulk', 'confirmed', '1')""",
                (sid, f"library/{SERIES}/Vol.1 Ch.1.cbz", sid, f"library/{SERIES}/Vol.1 Ch.2.cbz"),
            )
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (sid,))
        assert not rewrite_covers.fill_states(world.context(conn, "export"), series)
    with closing(db.read_only(world.cfg)) as conn:
        report = "\n".join(status.report(conn, base_cfg()["workflow"]["attempt_limit"]))
    assert "whose cover is not known yet: 1" in report
    assert SERIES in report, f"status must name the series of an unreadable fill_states file:\n{report}"
    assert f"library/{SERIES}/Vol.1 Ch.1.cbz" in report, f"status must name the unreadable fill_states file:\n{report}"
    assert "Vol.1 Ch.2.cbz" not in report, "readable files were filled and are not listed as unknown"


@budget(load="db")
def test_status_lists_files_with_carry_cover_set(world):
    """Status lists files waiting for Kavita cover refresh (carry_cover set), and prints none once cleared."""
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        sid = one(conn, "INSERT INTO series (name, origin, status) VALUES (%s, 'kavita', 'ok') RETURNING id", (SERIES,))
        fid1 = one(
            conn,
            """INSERT INTO published_file (
                series_id, library_path, identity, origin, state, cover_state, carry_cover
            ) VALUES (%s, %s, '["",null,null,1,""]', 'pipeline', 'confirmed', 'volume:1', true)
            RETURNING id""",
            (sid, f"library/{SERIES}/Vol.1 Ch.1.cbz"),
        )
        conn.execute(
            """INSERT INTO published_file (
                series_id, library_path, identity, origin, state, cover_state
            ) VALUES (%s, %s, '["",null,null,2,""]', 'pipeline', 'confirmed', 'none')""",
            (sid, f"library/{SERIES}/Vol.1 Ch.2.cbz"),
        )
    with closing(db.read_only(world.cfg)) as conn:
        report = "\n".join(status.report(conn, base_cfg()["workflow"]["attempt_limit"]))
    assert f"file {fid1} (library/{SERIES}/Vol.1 Ch.1.cbz): waiting for Kavita cover refresh" in report, (
        f"status must list files with carry_cover set:\n{report}"
    )
    assert "Vol.1 Ch.2.cbz" not in report, "files without carry_cover are not listed"
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE published_file SET carry_cover = NULL WHERE id = %s", (fid1,))
    with closing(db.read_only(world.cfg)) as conn:
        cleared = "\n".join(status.report(conn, base_cfg()["workflow"]["attempt_limit"]))
    assert "Rewrites (queued, waiting for Kavita, failed):\n  none" in cleared, "none once carry_cover clears"


# --- the pure parts


def row(fid, number, volume, source="override"):
    return naming.Row(key=("published", fid), settled=True, kind=names.MAIN, number=number, season=None,
                      src_volume=None, volume=volume, volume_source=source, marker_title="", title="", date=None,
                      order=fid)  # fmt: skip


NOTHING_KEPT = rewrite_plan.Kept(frozenset(), frozenset(), frozenset())


def cover_changes(rows, moved, *, states, images, kept=NOTHING_KEPT):
    """Return rewrite_plan.cover_changes of an override-basis series without an override file.

    Its files moved as _plan moves them.
    """
    now = rewrite_plan.moved_rows(rows, moved)
    covered = naming.covered_volumes("override", now, {}, naming.MangaDex({}))
    return rewrite_plan.cover_changes(now, covered, states=states, images=images, kept=kept)


@budget(load="pure", seconds=1)
def test_cover_changes_skip_a_taken_volume_and_an_unfit_image():
    rows = [row(1, 1, 1), row(2, 2, 1), row(3, 3, 2), row(4, 4, 2), row(5, 5, 3)]
    states = {1: "volume:1", 2: "none", 3: "none", 4: "none", 5: "unfit:abc"}
    got = cover_changes(
        rows, {}, states=states, images={"3": "abc"}, kept=rewrite_plan.Kept({"2"}, frozenset(), frozenset())
    )
    assert got == {}, "volume 1 held by its lowest file; volume 2 taken by an open chapter; 3 unfit for its image"
    got = cover_changes(rows, {}, states=states, images={"3": "new"})
    assert got == {3: ("insert", 2), 5: ("insert", 3)}, "the lowest published file; a new image is tried"


@budget(load="pure", seconds=1)
def test_cover_changes_move_a_held_cover_to_its_volumes_lowest_file_before_the_holder_drops_it():
    rows = [row(1, 1, 1), row(2, 2, 1)]
    got = cover_changes(rows, {}, states={1: "none", 2: "volume:1"}, images={"1": "abc"})
    assert got == {1: ("insert", 1)}, "the lowest file gets the cover first; the holder keeps it meanwhile"
    got = cover_changes(rows, {}, states={1: "volume:1", 2: "volume:1"}, images={"1": "abc"})
    assert got == {2: ("drop", None)}, "once the lowest file holds it, the other holder drops it"
    got = cover_changes(rows, {}, states={1: "volume:1", 2: "stale:1"}, images={"1": "abc"})
    assert got == {2: ("drop", None)}, "an old image of the volume too"


@budget(load="pure", seconds=1)
def test_cover_changes_leave_the_holder_while_the_lowest_file_cannot_take_the_cover():
    rows = [row(1, 1, 1), row(2, 2, 1)]
    got = cover_changes(rows, {}, states={1: "unfit:abc", 2: "volume:1"}, images={"1": "abc"})
    assert got == {}, "unfit for the image: the holder keeps it"
    got = cover_changes(rows, {}, states={1: "none", 2: "volume:1"}, images={})
    assert got == {1: ("insert", 1)}, "no image stored: the insert waits on it (_plan), the holder keeps it"


@budget(load="pure", seconds=1)
def test_cover_changes_leave_a_volume_whose_lowest_file_is_still_to_be_converted():
    rows = [row(1, 1, 1), row(2, 2, 1), row(3, 3, 1)]
    states = {1: "none", 2: "volume:1", 3: "stale:1"}
    got = cover_changes(
        rows, {}, states=states, images={"1": "abc"}, kept=rewrite_plan.Kept(frozenset(), {1}, frozenset())
    )
    assert got == {}, "every file of the volume keeps what it holds, an old image included"
    got = cover_changes(rows, {}, states=states, images={"1": "abc"})
    assert got == {1: ("insert", 1), 3: ("insert", 1)}, "converted: it gets the cover; the stale file is refreshed"


@budget(load="pure", seconds=1)
def test_cover_changes_pass_over_an_adopted_file_never_to_be_converted():
    rows = [row(1, 1, 1), row(2, 2, 1)]
    got = cover_changes(
        rows, {}, states={1: "volume:1", 2: "none"}, images={"1": "abc"}, kept=rewrite_plan.Kept(set(), set(), {1})
    )
    assert got == {2: ("insert", 1)}, "file 1 is no volume's cover file: file 2 is volume 1's lowest and gets it"


@budget(load="pure", seconds=1)
def test_cover_changes_replace_a_moved_files_cover_on_its_new_volumes_first():
    rows = [row(1, 1, 1), row(2, 2, 1), row(3, 3, 2)]
    states = {1: "volume:1", 2: "none", 3: "volume:2"}
    moved = {1: (2, "override"), 3: (3, "override")}  # 1 is now volume 2's first; 3 moves on to volume 3
    got = cover_changes(rows, moved, states=states, images={})
    assert got == {1: ("insert", 2), 2: ("insert", 1), 3: ("insert", 3)}


@budget(load="pure", seconds=1)
def test_cover_changes_drop_a_moved_files_cover_where_its_new_volume_has_one():
    rows = [row(1, 1, 2), row(3, 3, 3), row(4, 4, 2), row(5, 5, 3)]
    states = {1: "volume:2", 3: "volume:3", 4: "volume:2", 5: "none"}
    moved = {4: (3, "override")}  # 4 moves into volume 3, whose cover its lowest file 3 holds
    got = cover_changes(rows, moved, states=states, images={})
    assert got == {4: ("drop", None)}, "the moved file drops volume 2's cover; volume 3's stays on its lowest file"


@budget(load="pure", seconds=1)
def test_shift_pages_adds_a_front_cover_or_takes_the_dropped_page_out():
    entries = [{"Image": "0", "Type": "FrontCover"}, {"Image": "1"}, {"Image": "2", "DoublePage": "true"}]
    none_put: rewrite_covers.NoCoverPut = {
        "cover": None,
        "cover_skipped": None,
        "dropped_index": 0,
        "inserted_index": None,
        "cover_state": "none",
    }
    dropped = rewrite_covers.shift_pages(entries, none_put)
    assert dropped == [{"Image": "0"}, {"Image": "1", "DoublePage": "true"}]
    cover: rewrite_covers.InsertedPage = {
        "name": "000_cover.png", "format": "png", "score": None, "bytes": 10, "width": 5, "height": 7, "volume": "1"
    }  # fmt: skip

    def put(at: int) -> rewrite_covers.CoverPut:
        return {
            "cover": cover,
            "cover_skipped": None,
            "dropped_index": None,
            "inserted_index": at,
            "cover_state": "volume:1",
        }

    added = rewrite_covers.shift_pages(dropped, put(0))
    assert added[0] == {"Image": "0", "Type": "FrontCover", "ImageSize": "10", "ImageWidth": "5", "ImageHeight": "7"}
    assert [e["Image"] for e in added] == ["0", "1", "2"]
    assert added[2]["DoublePage"] == "true"
    assert rewrite_covers.shift_pages([], put(0)) == []
    later = rewrite_covers.shift_pages(dropped, put(1))
    assert [(e["Image"], e.get("Type")) for e in later] == [("0", None), ("1", "FrontCover"), ("2", None)], (
        "a source cover page sorting first keeps index 0; the inserted cover goes where it sorts"
    )


@budget(load="db", seconds=60)
def test_validate_gives_no_second_cover_to_a_volume_a_published_file_is_queued_to_hold(world, monkeypatch):
    library(world)
    override(world, {1: "1-2", 2: "3-"})
    store_image(world, 2, png(900))
    world.run(export)
    world.run(process)
    with monkeypatch.context() as m:
        m.setattr(retention, "put_library", lambda *_a: (_ for _ in ()).throw(PermissionError("denied")))
        world.run(export)  # published (queued as volume 2 with its cover), not finished
    assert world.rows("SELECT comicinfo_volume, pending_cover FROM published_file WHERE id = 3") == [(None, "volume:2")]
    manga = next(i for i, m in world.suwayomi.manga_rows.items() if m["title"] == SERIES)
    world.download(manga, "Chapter 4", data=cbz(pages=4, seed="4"))
    world.run(intake)
    world.run(intake)
    assert world.rows("SELECT stage FROM chapter WHERE kind = 'download' AND status <> 'done'") == [("junk",)]
    taken = world.rows(
        "SELECT count(*) FROM volume_cover v JOIN chapter c ON c.id = v.chapter_id WHERE c.kind = 'download'"
    )
    assert taken == [(0,)], "chapter 4 opens volume 2 but takes no cover"


@budget(load="db", seconds=60)
def test_comicinfo_run_again_after_convert_shifts_the_page_entries_once(world):
    kid = library(world, cover=("Vol.1 Ch.2.cbz",))
    recorded_covers(world, kid, {1: "Vol.1 Ch.2.cbz"})
    world.run(export)
    override(world, {1: "1", 2: "2-"})
    world.run(export)
    world.run(process)
    with closing(db.connect(world.cfg)) as conn:  # comicinfo twice, as after a crash before its outcome
        ctx = world.context(conn, "export")
        chapter = claimed(
            conn,
            ctx,
            one(
                conn,
                "SELECT id FROM chapter WHERE kind = 'rewrite' AND convert_result IS NOT NULL"
                " AND NOT EXISTS (SELECT 1 FROM volume_cover v WHERE v.chapter_id = chapter.id)",
            ),
        )
        for _ in range(2):
            assert isinstance(rewrite.comicinfo_run(ctx, chapter), workflow.Done)
        staged = config.to_local(world.cfg, chapter["staged_path"])
    with zipfile.ZipFile(staged) as z:
        pages = comicinfo_xml.read_pages(z.read("ComicInfo.xml"))
    assert [p["Image"] for p in pages] == ["0", "1", "2", "3"], "the dropped cover's entry gone once, not twice"


@budget(load="db", seconds=60)
@pytest.mark.parametrize("failure", ["timeout", "5xx"])
def test_mangadex_down_with_a_wanted_cover_spends_no_attempt_and_intake_goes_on(world, monkeypatch, failure):
    library(world)
    world.rows(
        """INSERT INTO volume_cover_wanted (series_id, volume) SELECT id, 2 FROM series WHERE origin = 'kavita'
        RETURNING series_id"""
    )
    error = (
        http.HttpTimeoutError("slow")
        if failure == "timeout"
        else http.HttpError(503, "https://uploads.mangadex.org/x", b"")
    )
    monkeypatch.setattr(cover_images, "volume_cover", lambda *_a: (_ for _ in ()).throw(error))
    manga = next(i for i, m in world.suwayomi.manga_rows.items() if m["title"] == SERIES)
    world.download(manga, "Chapter 4", data=cbz(pages=4, seed="4"))
    world.run(intake)
    world.run(intake)
    assert world.rows("SELECT attempts FROM volume_cover_wanted") == [(0,)], "MangaDex's problem: no attempt"
    assert world.rows("SELECT stage FROM chapter WHERE kind = 'download' AND status <> 'done'") == [("junk",)], (
        "intake went on: chapter 4 discovered and validated"
    )


@budget(load="db", seconds=60)
def test_a_failed_cover_refresh_leaves_the_file_waiting_and_a_volume_only_rewrite_asks_none(world, monkeypatch):
    kid = library(world, cover=("Vol.1 Ch.2.cbz",))
    read(world, kid, "Vol.1 Ch.2.cbz", 3)
    recorded_covers(world, kid, {3: "Vol.1 Ch.2.cbz"})  # volume 3's cover in a volume 1 file: dropped
    override(world, {1: "1-2", 2: "3-"})  # and Ch.3 gets volume 2 (no image: volume only)
    world.run(export)
    world.run(process)
    world.run(export)
    err = http.HttpError(500, "http://kavita/api/Series/refresh-metadata", b"busy")
    with monkeypatch.context() as m:
        m.setattr(world.kavita, "refresh_covers", lambda *_a: (_ for _ in ()).throw(err))
        scan(world)
        world.run(export)
    assert world.rows("SELECT library_path FROM published_file WHERE carry_cover") == [
        (f"library/{SERIES}/Vol.1 Ch.2.cbz",)
    ], "the refresh is still due; the volume-only rewrite asks none"
    assert world.rows("SELECT count(*) FROM published_file WHERE indexed_since IS NOT NULL") == [(0,)], (
        "Kavita re-read the files: no wait, no charge, no scan asked for them"
    )
    assert progress(world, kid)["Vol.1 Ch.2.cbz"][0] == 2, "its progress was restored once"
    read(world, kid, "Vol.1 Ch.2.cbz", 3)  # read on before the next run
    world.rows("UPDATE meta SET value = '2000-01-01T00:00:00+00:00' WHERE key = %s RETURNING key", export.REQUESTED_AT)
    scans = [w for w in world.kavita.writes if w[0] == "scan_library"]
    world.run(export)
    assert refreshes(world) == [("refresh_covers", world.cfg["kavita"]["library_id"], kid)]
    assert world.rows("SELECT count(*) FROM published_file WHERE carry_cover") == [(0,)]
    assert progress(world, kid)["Vol.1 Ch.2.cbz"][0] == 3, "the restore ran once: the page read on is kept"
    assert [w for w in world.kavita.writes if w[0] == "scan_library"] == scans, "no library scan asked for a refresh"


@budget(load="db", seconds=60)
def test_an_adopted_file_takes_no_volume_cover_and_wants_none(world):
    library(world)
    world.rows("UPDATE published_file SET origin = 'library' WHERE library_path LIKE %s RETURNING id", "%Ch.3.cbz")
    override(world, {1: "1-2", 2: "3-"})
    store_image(world, 2, png(900))
    world.run(export)
    assert rewrites(world) == [], "an adopted file is not rewritten until it is converted: no volume, no cover"
    assert files(world) == ["Ch.3.cbz", "Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"], "it keeps its name"
    assert world.rows("SELECT count(*) FROM volume_cover_wanted") == [(0,)], "nor wants a cover image fetched"


@budget(load="pure")
@pytest.mark.parametrize(
    ("members", "volume", "state"),
    [
        (["000_cover.jpg", "001.jpg", "ComicInfo.xml"], "2", "volume:2"),
        (["000_COVER.png", "001.png"], None, "volume:"),
        (["001.jpg", "002.jpg"], "2", "none"),
    ],
)
def test_a_member_list_gives_the_cover_state(members, volume, state):
    assert rewrite_covers.member_state(members, volume) == state, (
        "a page 000_cover, in any case, is the cover of the file's volume (none: no volume); else none"
    )


@budget(load="db", seconds=60)
def test_a_pipeline_files_unknown_cover_state_is_read_from_its_member_list(world):
    library(world)
    (world.library / SERIES / "Ch.3.cbz").write_bytes(bulk_file("Ch.3.cbz", 3, cover=True))
    world.rows(
        "UPDATE published_file SET cover_state = NULL, comicinfo_volume = '2' WHERE library_path LIKE %s RETURNING id",
        "%Ch.3.cbz",
    )
    with closing(db.connect(world.cfg)) as conn:
        series = db.one_row(conn, "SELECT * FROM series WHERE origin = 'kavita'")
        assert rewrite_covers.fill_states(world.context(conn, "export"), series), "every state known"
    assert states(world)[f"library/{SERIES}/Ch.3.cbz"] == "volume:2", "its 000_cover page is its volume's cover"


@budget(load="db", seconds=60)
def test_a_bulk_files_unknown_cover_state_is_read_from_its_member_list_without_record(world):
    library(world, cover=("Vol.1 Ch.1.cbz",))
    (world.library / SERIES / ".optimizer.json").unlink()
    world.rows("UPDATE published_file SET cover_state = NULL WHERE origin = 'bulk' RETURNING id")
    with closing(db.connect(world.cfg)) as conn:
        series = db.one_row(conn, "SELECT * FROM series WHERE origin = 'kavita'")
        assert rewrite_covers.fill_states(world.context(conn, "export"), series), "every state known without record"
    assert states(world)[f"library/{SERIES}/Vol.1 Ch.1.cbz"] == "volume:1"
    assert states(world)[f"library/{SERIES}/Vol.1 Ch.2.cbz"] == "none"


@budget(load="db", seconds=60)
def test_an_adopted_file_heading_a_covered_volume_is_not_given_its_cover(world):
    library(world)
    world.rows(
        "UPDATE published_file SET origin = 'library' WHERE library_path LIKE %s RETURNING id", "%Vol.1 Ch.1.cbz"
    )
    override(world, {1: "1-2", 2: "3-"})
    store_image(world, 1, png(900))
    world.run(export)
    assert world.rows(
        """SELECT count(*) FROM chapter c JOIN published_file p ON p.id = c.published_file_id
        WHERE c.kind = 'rewrite' AND p.origin = 'library'"""
    ) == [(0,)], "the adopted Vol.1 Ch.1 heads covered volume 1: no cover is inserted into it"
    assert states(world)[f"library/{SERIES}/Vol.1 Ch.1.cbz"] == "none", "it holds what it held"


@budget(load="db", seconds=60)
def test_a_cover_on_a_volumes_2nd_file_moves_to_its_1st_once_the_1st_is_free(world):
    kid = library(world, cover=("Vol.1 Ch.2.cbz",))
    recorded_covers(world, kid, {1: "Vol.1 Ch.2.cbz"})
    first = f"library/{SERIES}/Vol.1 Ch.1.cbz"
    world.rows("UPDATE published_file SET pending_error = 'failed' WHERE library_path = %s RETURNING id", first)
    override(world, {1: "1-2", 2: "3-"})
    store_image(world, 1, png(900))
    world.run(export)
    assert rewrites(world) == [("publish", "done", False)], "Ch.3's volume only: Ch.1 is busy, Ch.2 keeps the cover"
    world.rows("UPDATE published_file SET pending_error = NULL WHERE library_path = %s RETURNING id", first)
    scan(world)
    world.run(export)
    world.run(export)
    assert rewrites(world)[1:] == [("convert", "ready", False)], "Ch.1 gets the cover first; Ch.2 keeps it meanwhile"
    world.run(process)
    world.run(export)
    assert states(world)[first] == "volume:1"
    assert states(world)[f"library/{SERIES}/Vol.1 Ch.2.cbz"] == "volume:1", "2 holders until the next comparison"
    scan(world)
    world.run(export)
    world.run(export)
    assert rewrites(world)[-1] == ("convert", "ready", True), "then Ch.2 drops it"
    world.run(process)
    world.run(export)
    assert "000_cover.png" not in members(world, "Vol.1 Ch.2.cbz")[0]
    assert states(world)[f"library/{SERIES}/Vol.1 Ch.2.cbz"] == "none"
    assert members(world, "Vol.1 Ch.1.cbz")[0][0].startswith("000_cover."), "the cover is on the volume's 1st file"


@budget(load="db", seconds=60)
def test_an_adopted_file_holding_its_volumes_cover_keeps_it_when_the_1st_file_holds_it_too(world):
    kid = library(world, cover=("Vol.1 Ch.1.cbz", "Vol.1 Ch.2.cbz"))
    recorded_covers(world, kid, {1: "Vol.1 Ch.1.cbz"})
    world.rows(
        "UPDATE published_file SET origin = 'library', cover_state = 'volume:1'"
        " WHERE library_path LIKE %s RETURNING id",
        "%Vol.1 Ch.2.cbz",
    )
    override(world, {1: "1-2", 2: "3-"})
    store_image(world, 1, png(900))
    world.run(export)
    assert world.rows(
        """SELECT count(*) FROM chapter c JOIN published_file p ON p.id = c.published_file_id
        WHERE c.kind = 'rewrite' AND p.origin = 'library'"""
    ) == [(0,)], "an adopted file is never changed: it keeps volume 1's cover beside Ch.1's"


@budget(load="db", seconds=60)
def test_a_volume_whose_1st_file_is_still_to_be_converted_gets_no_cover_elsewhere(world):
    library(world)
    world.rows(
        "UPDATE published_file SET origin = 'library' WHERE library_path LIKE %s RETURNING id", "%Vol.1 Ch.1.cbz"
    )
    override(world, {1: "1-2", 2: "3-"})
    store_image(world, 1, png(900))
    for part in (export, process, export):
        world.run(part)
    scan(world)
    world.run(export)
    world.run(export)  # compared once more after Ch.3's rewrite finished: the stored hash is current
    assert world.rows("SELECT count(*) FROM chapter WHERE status <> 'done'") == [(0,)], "Ch.3's volume rewrite ended"
    assert world.rows("SELECT dirty FROM series_naming") == [(False,)], "compared, nothing left to compare"
    assert not any(
        "Vol.1 Ch.2" in p
        for (p,) in world.rows(
            "SELECT p.library_path FROM chapter c JOIN published_file p ON p.id = c.published_file_id"
        )
    ), "the adopted Ch.1 is volume 1's 1st file until converted: Ch.2 is given no cover"
    ((fid, sid),) = world.rows("SELECT id, series_id FROM published_file WHERE origin = 'library'")
    world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, published_file_id, discovered_at,
            updated_at)
        SELECT %s, 'download', identity, 1, 'junk', 'done', id, now(), now() FROM published_file WHERE id = %s
        RETURNING id""",
        sid,
        fid,
    )  # a conversion dropped: the adopted file is never converted
    world.run(export)
    assert world.rows(
        """SELECT p.library_path FROM chapter c JOIN published_file p ON p.id = c.published_file_id
        WHERE c.kind = 'rewrite' AND c.stage = 'convert'"""
    ) == [(f"library/{SERIES}/Vol.1 Ch.2.cbz",)], (
        "never converted: compared again, Ch.1 is no volume's cover file and Ch.2 gets volume 1's cover"
    )


@budget(load="db", seconds=15)
def test_refetch_covers_resets_series_naming_hash_and_marks_dirty(world):
    """human.refetch_covers clears series_naming.naming_hash and marks dirty so export re-compares."""
    library(world)
    world.run(export)
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    assert world.rows("SELECT naming_hash != '', dirty FROM series_naming WHERE series_id = %s", sid) == [(True, False)]
    with closing(db.connect(world.cfg)) as conn:
        human.refetch_covers(conn, sid)
    assert world.rows("SELECT naming_hash, dirty FROM series_naming WHERE series_id = %s", sid) == [("", True)]


def _seed_two_cover_rewrite_chapter(world) -> tuple[int, int]:
    library(world)
    series_dir = config.abs_path(world.cfg["paths"]["library"]) / SERIES
    lib_file = series_dir / "Vol.1 Ch.1.cbz"
    xml = comicinfo_xml.build({"Series": SERIES, "Number": "1", "Volume": "1", "PageCount": 4})
    archive.write(
        lib_file,
        [
            ("a/000_cover.png", png(900)),
            ("b/000_cover.png", png(900)),
            ("001.png", png(900)),
            ("002.png", png(900)),
            (archive.COMICINFO, xml),
        ],
    )
    ((sid,),) = world.rows("SELECT id FROM series WHERE name = %s", SERIES)
    ((fid,),) = world.rows(
        "SELECT id FROM published_file WHERE series_id = %s AND library_path LIKE %s",
        sid,
        "%Vol.1 Ch.1.cbz",
    )
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE published_file SET cover_state = 'volume:1', size = %s WHERE id = %s",
            (lib_file.stat().st_size, fid),
        )
    store_image(world, 1, png(900, colour=(20, 40, 60)))
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, published_file_id, library_path,
            comicinfo_series, comicinfo_volume, comicinfo_number, naming_kind, naming_volume_source, discovered_at,
            updated_at)
        VALUES (%s, 'rewrite', '["",null,null,1,""]', 1, 'convert', 'ready', %s, %s, %s, '1', '1', 'main', 'override',
            now(), now())
        RETURNING id""",
        sid,
        fid,
        f"library/{SERIES}/Vol.1 Ch.1.cbz",
        SERIES,
    )
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO volume_cover (chapter_id, path, sha256, volume)"
            " SELECT %s, path, sha256, '1' FROM series_volume_cover WHERE series_id = %s AND volume = 1",
            (cid, sid),
        )
    return fid, cid


@budget(load="db", seconds=30)
def test_cover_rewrite_omits_comicinfo_appends_recovers_crash_and_handles_two_covers(world, monkeypatch):
    """Cover rewrite omits ComicInfo in staging, appends safely, recovers `.cd.bak`, and counts 2 covers accurately."""
    fid, cid = _seed_two_cover_rewrite_chapter(world)
    with closing(db.connect(world.cfg)) as conn:
        p_ctx = world.context(conn, "process")
        e_ctx = world.context(conn, "export")
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'claimed', claimed_by = %s WHERE id = %s", (p_ctx.owner, cid))
        out = rewrite_covers.convert_run(p_ctx, db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,)))
        assert isinstance(out, workflow.Done)
        with db.transaction(conn):
            assert out.record is not None
            out.record(conn)
        staged = config.to_local(
            world.cfg, db.one_row(conn, "SELECT staged_path FROM chapter WHERE id = %s", (cid,))["staged_path"]
        )
        with zipfile.ZipFile(staged) as z:
            assert not any(archive.is_comicinfo(n) for n in z.namelist())
            assert len(archive.archive_pages(z.namelist())) == 3

        # Simulate an interrupted append_member: save .cbz.cd.bak and truncate central directory.
        with staged.open("rb") as f:
            with zipfile.ZipFile(f, "r") as z:
                old_cd = z.start_dir
            f.seek(old_cd)
            tail = f.read()
        bak = staged.with_name(staged.name + ".cd.bak")
        bak.write_bytes(struct.pack("<Q", old_cd) + tail)
        with staged.open("r+b") as f:
            f.truncate(old_cd)
            f.write(b"junk")

        def fail_replace(*_a, **_kw):
            msg = "replace_member must not run on staged CBZ without ComicInfo.xml"
            raise AssertionError(msg)

        monkeypatch.setattr(archive, "replace_member", fail_replace)
        with db.transaction(conn):
            conn.execute(
                "UPDATE chapter SET stage = 'comicinfo', status = 'claimed', claimed_by = %s WHERE id = %s",
                (e_ctx.owner, cid),
            )
        ci_out = rewrite.comicinfo_run(e_ctx, db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,)))
        assert isinstance(ci_out, workflow.Done)
        assert not bak.exists()
        with db.transaction(conn):
            assert ci_out.record is not None
            ci_out.record(conn)
        raw_ci = archive.read_comicinfo(staged)
        assert raw_ci is not None
        assert comicinfo_xml.valid_fields(raw_ci)["PageCount"] == "3"

        with db.transaction(conn):
            conn.execute(
                "UPDATE chapter SET stage = 'publish', status = 'claimed', claimed_by = %s WHERE id = %s",
                (e_ctx.owner, cid),
            )
        pub_out = rewrite.publish_run(e_ctx, db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,)))
        assert isinstance(pub_out, workflow.Done)
        with db.transaction(conn):
            assert pub_out.record is not None
            pub_out.record(conn)
        assert world.rows("SELECT carry_new_pages FROM published_file WHERE id = %s", fid) == [(3,)]
