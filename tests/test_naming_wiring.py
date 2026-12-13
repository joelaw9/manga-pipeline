"""The naming resolver's wiring.

SPEC "Publishing", "State", "Metadata" Volume covers, "Library copies", "Bad downloads": which chapters count when
naming, the volume-cover supply and the copy check's volume rule (D7.21).
"""

import hashlib
import json
from contextlib import closing

import pytest

from manga_pipeline import baseline, chapter_names, config, db, discovery, export, intake, names, process, workflow
from manga_pipeline.clients import http
from manga_pipeline.metadata import covers, episodes, naming, platforms
from manga_pipeline.stages import discover as discover_stage
from manga_pipeline.stages import publish

from tests.builders import add_series, episode_record, platform_list
from tests.pages import solid_png
from tests.timing import budget
from tests.world import World, bulk_record, cbz

MD = "2bdf5af2-7d55-4c03-8a1b-8b6b1b9a2b4c"
BAD = b"PK\x03\x04 truncated download"
OTHER = "Other (EN)"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def png(width, height=1400):
    return solid_png((width, height), (200, 30, 30))


def mangadex_series(world):
    """Add a `mangadex`-basis series holding Vol.1 Ch.1-2.

    Its MangaDex aggregate puts chapters 3 and 4 in volume 2 and has volume 2's cover. Returns the Suwayomi manga id.
    """
    bulk = (("Vol.1 Ch.1.cbz", "Grp_Chapter 1", "1", 1), ("Vol.1 Ch.2.cbz", "Grp_Chapter 2", "2", 1))
    kavita_id = world.kavita_series("Solo Leveling", bulk=bulk, basis="mangadex")
    world.kavita.metadata_rows[kavita_id] = {"seriesId": kavita_id, "webLinks": f"https://mangadex.org/title/{MD}"}
    md = world.sources.mangadex
    md.records[("manga", MD)] = {"id": MD, "attributes": {"originalLanguage": "ko"}}
    chapters = {"3": {"chapter": "3"}, "4": {"chapter": "4"}}
    md.records[("aggregate", MD)] = {"volumes": {"2": {"volume": "2", "chapters": chapters}}}
    md.records[("covers", MD)] = [{"volume": "2", "locale": "en", "fileName": "v2.png"}]
    md.images[(MD, "v2.png")] = png(900)
    return world.manga("Solo Leveling")


@budget(load="db", seconds=8)
def test_a_named_side_story_held_at_publish_keeps_its_number(world, monkeypatch):
    """A chapter comicinfo named keeps its name while it is needs_human: the next side story is numbered after it."""
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    monkeypatch.setattr(publish, "run", lambda _ctx, _chapter: workflow.NeedsHuman("held for the test"))
    world.download(manga, "Side Story 1", scanlator="Grp")
    for part in (intake, process, export):
        world.run(part)
    world.download(manga, "Side Story 2", scanlator="Grp")
    for part in (intake, process, export):
        world.run(part)
    assert world.rows("SELECT stage, status, naming_kind, comicinfo_number FROM chapter ORDER BY id") == [
        ("publish", "needs_human", "side", "1"),
        ("publish", "needs_human", "side", "2"),
    ], "a held, named side story still holds side number 1: the next one takes 2"


@budget(load="db", seconds=4)
def test_a_side_story_published_and_waiting_to_be_confirmed_counts_once(world):
    """A chapter at confirm is its published file's row: the side stories counted against the specials are 2, not 3."""
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.download(manga, "Side Story 1", scanlator="Grp")
    for part in (intake, process, export):
        world.run(part)
    world.download(manga, "Side Story 2", scanlator="Grp")
    world.run(intake)
    eps = [episode_record(episodes.SPECIAL, "1", "First"), episode_record(episodes.SPECIAL, "2", "Snow Day")]
    with closing(db.connect(world.cfg)) as conn:
        conn.execute(
            "INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)"
            " VALUES (1, %s, %s, %s, 'x', '2026-11-01')",
            (platforms.WEBTOONS, platforms.KIND, json.dumps(platform_list(eps))),
        )
        series = db.one_row(conn, "SELECT * FROM series WHERE id = 1")
        new = db.one_row(conn, "SELECT id FROM chapter WHERE stage <> 'confirm'")[0]
        assert db.one_row(conn, "SELECT count(*) FROM chapter WHERE stage = 'confirm'")[0] == 1, "set up"
        got = chapter_names.resolve(world.context(conn, "process"), series)
    assert got[new].title == "Side Story 2: Snow Day", "2 side stories, 2 specials: the second special's title"


@budget(load="db")
def test_published_file_without_kind_fails_fast_when_naming(world):
    world.kavita_series("Solo Leveling")
    world.download(world.manga("Solo Leveling"), "Chapter 2", scanlator="Grp")
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn:
        conn.execute("UPDATE published_file SET kind = NULL")
        series = db.one_row(conn, "SELECT * FROM series WHERE id = 1")
        with pytest.raises(ValueError, match="has no kind"):
            chapter_names.resolve(world.context(conn, "process"), series)


@budget(load="db", seconds=3)
def test_a_bulk_conversion_wait_left_at_junk_ends_with_a_baseline(world, monkeypatch):
    kavita_id = world.series_without_record("Solo Leveling")
    world.download(world.manga("Solo Leveling"), "Chapter 2", scanlator="Grp")
    with monkeypatch.context() as m:  # an older version, whose partial record made the chapter wait
        m.setattr(baseline, "take", lambda _ctx, _series: "record: partial")
        world.run(intake)
    with closing(db.connect(world.cfg)) as conn:  # as an older version left a chapter waiting past validate
        conn.execute("UPDATE chapter SET stage = 'junk'")
    assert world.rows("SELECT stage, status, waiting_on FROM chapter") == [("junk", "waiting", "bulk_conversion")]
    world.write_record("Solo Leveling", bulk_record("Solo Leveling", kavita_id, []))
    world.run(intake)
    assert world.rows("SELECT stage, status FROM chapter") == [("junk", "ready")]
    assert world.rows("SELECT baseline_at IS NOT NULL FROM series") == [(1,)], "the wait ends with the baseline taken"


@budget(load="db", seconds=4)
def test_a_volume_cover_an_open_chapter_holds_is_not_taken_by_a_lower_chapter(world):
    manga = mangadex_series(world)
    world.download(manga, "Chapter 4", scanlator="Grp")
    world.run(intake)
    world.download(manga, "Chapter 3", scanlator="Grp")
    world.run(intake)
    (ch4, ch3) = (r[0] for r in world.rows("SELECT id FROM chapter ORDER BY id"))
    assert world.rows("SELECT chapter_id, volume FROM volume_cover") == [(ch4, "2")], (
        "volume 2's cover stays with chapter 4, which took it first; chapter 3 takes none"
    )
    assert world.rows("SELECT stage, status FROM chapter WHERE id = %s", ch3) == [("junk", "ready")]


@budget(load="db", seconds=4)
def test_validate_rechecks_volume_cover_taken_inside_record(world, monkeypatch):
    """A rival volume_cover inserted between _volume_cover and record leaves only 1 holder for the volume."""
    manga = mangadex_series(world)
    world.run(intake)
    world.download(manga, "Chapter 3", scanlator="Grp")
    world.download(manga, "Chapter 4", scanlator="Grp")
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "intake")
        discovery.scan(ctx)
        while (ch := workflow.claim(ctx, ("discover",))) is not None:
            workflow.work(ctx, ch, discover_stage.run)
    (_ch3, ch4) = (r[0] for r in world.rows("SELECT id FROM chapter ORDER BY id"))
    real_fetch = covers.volume_cover
    raced = []

    def fetch_then_rival(ctx, series_id, volume):
        got = real_fetch(ctx, series_id, volume)
        if got is not None and not raced:
            raced.append(True)
            with db.transaction(ctx.conn):
                ctx.conn.execute(
                    "INSERT INTO volume_cover (chapter_id, path, sha256, volume) VALUES (%s, %s, %s, %s)",
                    (ch4, got[0], got[1], names.fmt_num(volume)),
                )
        return got

    monkeypatch.setattr(covers, "volume_cover", fetch_then_rival)
    world.run(intake)
    assert raced, "test setup: volume_cover fetched a cover and inserted a rival before record"
    assert world.rows("SELECT chapter_id, volume FROM volume_cover ORDER BY chapter_id") == [(ch4, "2")], (
        "record re-checks taken under the write lock so only the rival keeps volume 2's cover"
    )


@budget(load="db", seconds=4)
def test_a_volume_cover_mangadex_no_longer_serves_gives_no_cover(world, monkeypatch):
    manga = mangadex_series(world)
    asked = []

    def gone(md_id, file_name):
        asked.append(file_name)
        raise http.HttpError(404, f"https://uploads.mangadex.org/covers/{md_id}/{file_name}", b"")

    monkeypatch.setattr(world.sources.mangadex, "cover_image", gone)
    world.download(manga, "Chapter 3", scanlator="Grp")
    world.run(intake)
    assert world.rows("SELECT stage, status FROM chapter") == [("junk", "ready")], "the chapter goes on"
    assert asked, "asked, answered 404: no cover"
    assert world.rows("SELECT count(*) FROM volume_cover") == [(0,)], "asked, answered 404: no cover"


@budget(load="db", seconds=4)
def test_a_volume_cover_file_holding_other_bytes_is_written_again(world):
    manga = mangadex_series(world)
    world.download(manga, "Chapter 3", scanlator="Grp")
    world.run(intake)
    ((rel, sha256),) = world.rows("SELECT path, sha256 FROM series_volume_cover")
    stored = config.abs_path(world.cfg["paths"]["covers"]) / rel
    stored.write_bytes(b"not the cover")
    with closing(db.connect(world.cfg)) as conn:
        got = covers.volume_cover(world.context(conn, "intake"), 1, 2)
    assert got == (rel, sha256)
    assert hashlib.sha256(stored.read_bytes()).hexdigest() == sha256, "the file holds the cover's bytes again"


@budget(load="db", seconds=4)
def test_a_passing_replacement_whose_naming_fails_becomes_the_chapters_download(tmp_path):
    world = World(tmp_path, sources={"ranking": [OTHER], "download_timeout_hours": 24})
    world.kavita_series("Solo Leveling", basis="override")  # and no override file: naming raises VolumeError
    manga = world.manga("Solo Leveling")
    for n in [*range(1, 12), *range(13, 21)]:
        world.suwayomi.add_chapter(manga, f"Chapter {n}")
    other = world.suwayomi.add_manga("Solo Leveling", world.suwayomi.add_source("Other"), in_library=False)
    other_chapters = {n: world.suwayomi.add_chapter(other, f"Ch. {n}") for n in range(1, 21)}
    world.download(manga, "Chapter 12", data=BAD)
    world.run(intake)
    world.suwayomi.finish_downloads(BAD)  # the same chapter again: broken, so the next source is queued
    world.run(intake)
    world.suwayomi.finish_downloads(cbz(seed="other"))
    world.run(intake)
    replacement = config.to_stored(world.cfg, world.suwayomi.path(other_chapters[12]))
    ((status, download, redownload, error),) = world.rows(
        "SELECT status, download_path, redownload, last_error FROM chapter"
    )
    assert (status, download, redownload) == ("needs_human", replacement, None), (
        "the replacement is saved as the chapter's download and the re-download state cleared"
    )
    assert "override" in error


@budget(load="db", seconds=4)
@pytest.mark.parametrize(
    ("basis", "want"),
    [
        ("mangadex", ("junk", "done", "a duplicate of the published")),
        ("filename", ("validate", "needs_human", "not a whole number")),
    ],
)
def test_a_fractional_volume_is_only_read_against_a_file_name_volume(world, basis, want):
    """D7.21: a fractional volume is only read against a file-name volume.

    A published chapter whose volume a source assigned is the same chapter whatever the download's volume, so the
    download's fractional volume is never read and the copies are compared; against a file-name basis it is read, and a
    person must act before the copy check.
    """
    world.kavita_series("Solo Leveling", bulk=(("Vol.1 Ch.12.cbz", "Grp_Vol.1 Chapter 12", "12", 1),), basis=basis)
    world.download(world.manga("Solo Leveling"), "Vol.2.5 Ch.12")
    world.run(intake)
    world.run(process)
    ((stage, status, error),) = world.rows("SELECT stage, status, last_error FROM chapter")
    assert (stage, status) == want[:2], f"{basis}: {stage}: {error}"
    assert want[2] in error, f"{basis}: {stage}: {error}"


@budget(load="db", seconds=3)
def test_a_new_untitled_chapter_takes_its_mangadex_title(world):
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.download(manga, "Chapter 3", scanlator="Grp")
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn:
        conn.execute(
            "INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)"
            " VALUES (1, 'mangadex', 'chapters', %s, 'x', '2026-11-01')",
            (json.dumps([["3", "The Third"]]),),
        )
        series = db.one_row(conn, "SELECT * FROM series WHERE id = 1")
        new = db.one_row(conn, "SELECT id FROM chapter WHERE stage <> 'confirm'")[0]
        got = chapter_names.resolve(world.context(conn, "process"), series)
    assert got[new].title == "The Third", "SPEC 'Publishing': an untitled chapter takes MangaDex's title"


@budget(load="pure")
def test_same_chapter_splits_only_on_differing_filename_volumes():
    """Checks same_chapter compares volumes only when theirs_source is filename and lazily invokes ours()."""
    called = False

    def fail_if_called():
        nonlocal called
        called = True
        return 2.0

    assert chapter_names.same_chapter(fail_if_called, None, naming.FILENAME) is True
    assert chapter_names.same_chapter(fail_if_called, "1", "mangadex") is True
    assert called is False
    assert chapter_names.same_chapter(lambda: None, "1", naming.FILENAME) is True
    assert chapter_names.same_chapter(lambda: 1.0, "1", naming.FILENAME) is True
    assert chapter_names.same_chapter(lambda: 2.0, "1", naming.FILENAME) is False


@budget(load="db")
def test_edits_loads_main_and_side_hand_edits(world):
    """Verifies chapter_names.edits loads main and side naming_edit rows keyed by edit_key."""
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, "EditsSeries", status="ok")
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO naming_edit (series_id, season, side, number, title, volume, edited_at) VALUES
                (%s, 2, false, 5, 'Main Title', 3, '2026-01-01'),
                (%s, NULL, true, 1, 'Side Title', NULL, '2026-01-01')""",
                (sid, sid),
            )
        got = chapter_names.edits(conn, sid)
    assert got == {
        naming.edit_key(names.MAIN, 2, 5.0): naming.Edit("Main Title", 3.0),
        naming.edit_key(names.SIDE, None, 1.0): naming.Edit("Side Title", None),
    }


@budget(load="db")
def test_choose_basis_stores_once_and_passes_downloads_overrides_and_mangadex(world):
    """Checks choose_basis chooses and persists naming_basis from inputs/downloads and keeps existing basis."""
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, "BasisSeries", status="ok")
        with db.transaction(conn):
            conn.execute("UPDATE series SET naming_basis = NULL, rules_key = 'BasisSeries' WHERE id = %s", (sid,))
            cid = db.one_row(
                conn,
                """INSERT INTO chapter (series_id, kind, identity, number, source, stage, status, download_path,
                    discovered_at, updated_at)
                VALUES (%s, 'download', '["", null, "", "1", ""]', 1, 'S', 'junk', 'ready',
                    'downloads/S/BasisSeries/Ch.1.cbz', '2026-01-01', '2026-01-01')
                RETURNING id""",
                (sid,),
            )[0]
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (sid,))
        ctx = world.context(conn, "process")
        basis = chapter_names.choose_basis(ctx, series, downloads={cid: ("downloads/S/BasisSeries/Vol.1 Ch.1.cbz", {})})
        assert basis == naming.FILENAME
        assert db.one_row(conn, "SELECT naming_basis FROM series WHERE id = %s", (sid,))[0] == naming.FILENAME

        # Calling again when naming_basis is already stored keeps the stored value
        with db.transaction(conn):
            conn.execute("UPDATE series SET naming_basis = 'mangadex' WHERE id = %s", (sid,))
        assert chapter_names.choose_basis(ctx, series) == "mangadex"


@budget(load="db")
def test_inputs_maps_published_file_fields_and_skips_unnumbered_rows(world):
    """Checks chapter_names.inputs skips unnumbered published_file rows and maps every naming.Row field."""
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, "PubSeries", status="ok")
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO published_file (series_id, library_path, identity, state, size, origin,
                    comicinfo_series, comicinfo_number, kind)
                VALUES (%s, 'library/PubSeries/Unnumbered.cbz', '["", null, "", "", ""]', 'confirmed', 100, 'pipeline',
                    'PubSeries', NULL, 'main')""",
                (sid,),
            )
            fid1 = db.one_row(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, state, size, origin,
                    comicinfo_series, comicinfo_number, comicinfo_volume, volume_source, source_name,
                    comicinfo_title, comicinfo_date, kind)
                VALUES (%s, 'library/PubSeries/Vol.3 Ch.5.cbz', '["", "2", "", "5", ""]', 'confirmed', 100, 'pipeline',
                    'PubSeries', '5', '3', 'filename', 'Vol.3 Ch.5', 'Awakening', '2026-01-01', 'main')
                RETURNING id""",
                (sid,),
            )[0]
            fid2 = db.one_row(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, state, size, origin,
                    comicinfo_series, comicinfo_number, source_name, comicinfo_title, kind)
                VALUES (%s, 'library/PubSeries/Ch.6.cbz', '["", null, "", "6", ""]', 'confirmed', 100, 'pipeline',
                    'PubSeries', '6', NULL, NULL, 'main')
                RETURNING id""",
                (sid,),
            )[0]
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (sid,))
        rows, _overrides, mangadex, _platform = chapter_names.inputs(world.context(conn, "process"), series)
    assert mangadex == naming.MangaDex({}, {})
    assert len(rows) == 2
    r1, r2 = rows
    assert r1.key == ("published", fid1)
    assert r1.settled is True
    assert r1.season == 2
    assert r1.volume == 3.0
    assert r1.volume_source == "filename"
    assert r1.marker_title == "Vol.3 Ch.5"
    assert r1.title == "Awakening"
    assert r1.date == "2026-01-01"
    assert r2.key == ("published", fid2)
    assert r2.season is None
    assert r2.marker_title == ""
    assert r2.title == ""
