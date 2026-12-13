"""Discovery, series identification and the discover stage.

SPEC "Suwayomi", "Series identification", "Bad downloads".
"""

import errno
import zipfile
from contextlib import closing

import pytest

from manga_pipeline import archive, config, db, discovery, intake, workflow
from manga_pipeline.stages import discover

from tests.builders import add_chapter, add_series, present, settle, site_cfg
from tests.timing import budget
from tests.world import World, cbz, comicinfo


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def scan(world):
    with closing(db.connect(world.cfg)) as conn:
        discovery.scan(world.context(conn, "intake"))


def run_stage(world, chapter_id):
    """Claim the chapter at discover and run the discover stage on it; returns the outcome."""
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "intake")
        row = present(workflow.claim(ctx, ("discover",)))
        assert row["id"] == chapter_id
        return workflow.work(ctx, row, discover.run)


@budget(load="db")
def test_a_complete_download_of_a_kavita_series_becomes_a_chapter_of_it(world):
    kavita_id = world.kavita_series("Solo Leveling", localized="Na Honjaman Level Up")
    manga = world.manga("Solo Leveling")
    chapter_id, path = world.download(manga, "Chapter 2", scanlator="Grp")
    scan(world)
    series = world.rows(
        "SELECT name, kavita_series_id, kavita_library_id, folder, origin, status, localized_name FROM series"
    )
    assert series == [
        (
            "Solo Leveling",
            kavita_id,
            4,
            config.to_stored(world.cfg, world.library / "Solo Leveling"),
            "kavita",
            "ok",
            "Na Honjaman Level Up",
        )
    ], "a strict name hit stores the Kavita series with its folder (the folder of its files)"
    assert world.rows("SELECT download_path, suwayomi_chapter_id, stage, status FROM chapter") == [
        (config.to_stored(world.cfg, path), chapter_id, "discover", "ready")
    ]
    assert world.rows("SELECT manga_id FROM suwayomi_manga") == [(manga,)], "the match is stored"


@budget(load="db")
def test_a_download_is_taken_once_settled_whatever_suwayomi_flags(world):
    world.kavita_series("Solo Leveling")
    _, path = world.download(world.manga("Solo Leveling"), "Chapter 2", settled=False)
    scan(world)
    assert world.rows("SELECT count(*) FROM chapter") == [(0,)], "modified just now: it may still be written"
    assert world.rows("SELECT count(*) FROM unmatched_download") == [(0,)], "a download in progress is not listed"
    settle(path)
    scan(world)
    assert world.rows("SELECT count(*) FROM chapter") == [(1,)], "settled: taken though Suwayomi never flagged it"


@budget(load="db")
def test_a_title_differing_by_a_kept_mark_is_a_near_hit_needing_a_human_not_a_new_series(world):
    world.kavita_series("Kaiju No. 8!")
    manga = world.manga("Kaiju No. 8")
    world.download(manga, "Chapter 1")
    scan(world)
    rows = world.rows("SELECT name, status, status_reason, kavita_series_id FROM series")
    assert len(rows) == 1, "a near hit is never matched"
    assert rows[0][1] == "needs_human", "a near hit is never matched"
    assert rows[0][3] is None, "a near hit is never matched"
    assert "nearly matches: Kaiju No. 8!" in rows[0][2]
    assert f"series link {manga}" in rows[0][2]
    assert world.rows("SELECT status FROM chapter") == [("ready",)], "its chapters are recorded and held"


@budget(load="db")
def test_2_strict_hits_need_a_human(world):
    world.kavita_series("Tower", folder="A/Tower")
    world.kavita_series("TOWER!", folder="B/Tower", original="Tower")
    world.download(world.manga("Tower"), "Chapter 1")
    scan(world)
    ((status, reason),) = world.rows("SELECT status, status_reason FROM series")
    assert status == "needs_human"
    assert "matches 2 or more Kavita series" in reason


@budget(load="db")
def test_a_title_no_kavita_series_matches_is_a_new_series_listed_and_not_taken(world):
    world.kavita_series("Solo Leveling")
    _, path = world.download(world.manga("Brand New Thing"), "Chapter 1")
    scan(world)
    assert world.rows("SELECT name, origin, status, admitted_at FROM series WHERE origin = 'new'") == [
        ("Brand New Thing", "new", "ok", None)
    ], "a pending new series: its row and link, no chapter until it is admitted"
    ((listed, reason),) = world.rows("SELECT path, reason FROM unmatched_download")
    assert listed == config.to_stored(world.cfg, path)
    assert reason == "new series, metadata not fetched yet"


def _unlistable(monkeypatch, *folders, error=(22, "An unexpected network error occurred"), root=None):
    """Make os.scandir fail on these folders as Windows fails on a Samba name it cannot show (WinError 59, errno 22).

    root, if given, lists once and then fails (the share gone while discovery lists it).
    """
    real = discovery.os.scandir
    bad = {str(f) for f in folders}
    root_calls = []

    def scandir(path):
        if str(path) in bad:
            raise OSError(*error, str(path))
        if root is not None and str(path) == str(root):
            root_calls.append(path)
            if len(root_calls) > 1:
                raise OSError(22, "The network name cannot be found", str(path))
        return real(path)

    monkeypatch.setattr(discovery.os, "scandir", scandir)


@budget(load="db")
def test_a_manga_folder_that_cannot_be_listed_is_listed_and_the_rest_is_taken(world, monkeypatch):
    world.kavita_series("Solo Leveling")
    world.kavita_series("Omniscient Reader")
    _, good = world.download(world.manga("Solo Leveling"), "Chapter 2")
    _, bad = world.download(world.manga("Omniscient Reader"), "Chapter 5")
    _unlistable(monkeypatch, bad.parent)
    scan(world)
    assert world.rows("SELECT download_path FROM chapter") == [(config.to_stored(world.cfg, good),)], (
        "the other downloads are still taken"
    )
    ((listed, reason),) = world.rows("SELECT path, reason FROM unmatched_download")
    assert listed == config.to_stored(world.cfg, bad.parent), "the folder is listed"
    assert reason.startswith("its folder cannot be listed"), "the folder is listed"


@budget(load="db")
@pytest.mark.parametrize(
    ("error", "root_fails", "raised"),
    [
        ((22, "An unexpected network error occurred"), True, "The network name cannot be found"),
        ((errno.EIO, "Input/output error"), False, "Input/output error"),
    ],
    ids=["root-gone-after-listing", "share-errno"],
)
def test_a_manga_folder_error_ends_the_scan_when_the_share_is_failing(world, monkeypatch, error, root_fails, raised):
    world.kavita_series("Solo Leveling")
    _, path = world.download(world.manga("Solo Leveling"), "Chapter 2")
    root = path.parent.parent.parent
    _unlistable(monkeypatch, path.parent, error=error, root=root if root_fails else None)
    with pytest.raises(OSError, match=raised):
        scan(world)
    assert world.rows("SELECT count(*) FROM unmatched_download") == [(0,)], "a failing share lists nothing"


@budget(load="db")
def test_2_sources_of_1_kavita_series_share_its_series_row(world):
    world.kavita_series("Solo Leveling")
    first = world.manga("Solo Leveling")
    world.source = world.suwayomi.add_source("Other")
    second = world.manga("Solo Leveling")
    world.download(first, "Chapter 2")
    world.download(second, "Chapter 3")
    scan(world)
    assert world.rows("SELECT count(*) FROM series") == [(1,)]
    assert world.rows("SELECT count(DISTINCT series_id), count(*) FROM suwayomi_manga") == [(1, 2)]


@budget(load="db")
def test_files_that_cannot_be_matched_are_listed_with_their_first_sighting_kept(world):
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.download(manga, "Chapter 2")
    twin = world.suwayomi.add_chapter(manga, "Chapter 2")  # a second chapter that rebuilds to the same file name
    stray = world.suwayomi.path(twin)
    orphan = world.mangas / "Nowhere (EN)" / "Ghost" / "Chapter 1.cbz"
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(cbz())
    settle(orphan)
    scan(world)
    first = dict(world.rows("SELECT path, first_seen FROM unmatched_download"))
    reasons = dict(world.rows("SELECT path, reason FROM unmatched_download"))
    assert "2 chapters of Suwayomi manga" in reasons[config.to_stored(world.cfg, stray)]
    assert reasons[config.to_stored(world.cfg, orphan)].startswith("new series"), "no Kavita series is Ghost"
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE unmatched_download SET first_seen = '2000-01-01'")
    scan(world)
    assert set(dict(world.rows("SELECT path, first_seen FROM unmatched_download")).values()) == {"2000-01-01"}, (
        "a download still listed keeps when it was first seen"
    )
    assert set(first) == set(reasons)
    orphan.unlink()
    scan(world)
    assert config.to_stored(world.cfg, orphan) not in dict(world.rows("SELECT path, reason FROM unmatched_download")), (
        "a gone file leaves"
    )


@budget(load="db")
def test_the_stored_library_of_a_known_series_decides_its_scope(world):
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.download(manga, "Chapter 2")
    scan(world)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET kavita_library_id = 9")
        conn.execute("DELETE FROM chapter")
    scan(world)
    assert world.rows("SELECT count(*) FROM chapter") == [(0,)], "a series of another library is out of scope"


@budget(load="db")
def test_series_only_excludes_a_match_without_writing_or_listing_it(tmp_path):
    world = World(tmp_path, series={"only": ["Something Else"]})
    world.kavita_series("Solo Leveling")
    world.download(world.manga("Solo Leveling"), "Chapter 2")
    scan(world)
    assert world.rows("SELECT count(*) FROM series") == [(0,)]
    assert world.rows("SELECT count(*) FROM unmatched_download") == [(0,)], "out of scope is not unmatched"


@budget(load="db")
def test_a_download_at_a_done_chapters_path_is_a_new_chapter(world):
    world.kavita_series("Solo Leveling")
    world.download(world.manga("Solo Leveling"), "Chapter 2")
    scan(world)
    scan(world)
    assert world.rows("SELECT count(*) FROM chapter") == [(1,)], "an open chapter holds its path"
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET status = 'done'")
    scan(world)
    assert world.rows("SELECT count(*) FROM chapter") == [(2,)], "the same file downloaded again is looked at again"


@budget(load="db")
def test_discovery_checks_files_outside_the_write_transaction(world, monkeypatch):
    """A stalled share must not hold the database-wide write lock (SPEC "State": a write transaction is short)."""
    world.kavita_series("Solo Leveling")
    world.download(world.manga("Solo Leveling"), "Chapter 2")
    real_exists = discovery.errors.exists
    in_transaction: list[bool] = []
    with closing(db.connect(world.cfg)) as conn:

        def exists(local):
            in_transaction.append(db.in_transaction(conn))
            return real_exists(local)

        monkeypatch.setattr(discovery.errors, "exists", exists)
        discovery.scan(world.context(conn, "intake"))
    assert in_transaction, "the download's file was checked"
    assert not any(in_transaction), "no file is checked inside a transaction"
    assert world.rows("SELECT count(*) FROM chapter") == [(1,)], "the download is still a new chapter"


@budget(load="db")
def test_a_chapter_records_its_source_by_display_name(world):
    world.kavita_series("Solo Leveling")
    world.download(world.manga("Solo Leveling"), "Chapter 2")
    scan(world)
    assert world.rows("SELECT source FROM chapter") == [("Src (EN)",)], "sources.ranking names sources this way"


@budget(load="db")
def test_paths_open_chapters_hold_or_expect_are_neither_new_chapters_nor_not_taken(world):
    world.kavita_series("Solo Leveling")
    _, held = world.download(world.manga("Solo Leveling"), "Chapter 2")
    scan(world)
    other = world.suwayomi.add_manga("Solo Leveling", world.suwayomi.add_source("Elsewhere"), in_library=False)
    _, expected = world.download(other, "Chapter 2")  # a re-download into a manga outside the library
    _, placed = world.download(other, "Chapter 3")
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE chapter SET redownload = jsonb_build_object('expected',"
            " jsonb_build_object('path', %s::text))::text",
            (config.to_stored(world.cfg, expected),),
        )
    scan(world)
    assert world.rows("SELECT download_path FROM chapter ORDER BY id") == [
        (config.to_stored(world.cfg, held),),
        (config.to_stored(world.cfg, placed),),
    ], "no new chapter for the held or the expected path; another file of that folder is a hand-placed chapter"
    assert world.rows("SELECT count(*) FROM unmatched_download") == [(0,)], "neither is listed as not taken"


# --- the discover stage


def discovered(world, name, data=None, scanlator=None):
    world.kavita_series("Solo Leveling")
    _, path = world.download(world.manga("Solo Leveling"), name, scanlator=scanlator, data=data)
    scan(world)
    ((chapter_id,),) = world.rows("SELECT id FROM chapter")
    return chapter_id, path


@budget(load="db")
@pytest.mark.parametrize("season", ["1", "2"])
def test_a_season_is_part_of_the_identity(world, season):
    chapter_id, _ = discovered(world, f"S{season} Episode 5")
    assert isinstance(run_stage(world, chapter_id), workflow.Done)
    ((identity, digest),) = world.rows("SELECT identity, content_digest FROM chapter")
    assert identity == f'["", "{season}", "", "5", ""]', "S2 Episode 5 is not S1 Episode 5"
    assert len(digest) == 64


@budget(load="db")
def test_comicinfo_number_numbers_a_chapter_whose_name_has_none(world):
    chapter_id, _ = discovered(world, "Oneshot", data=cbz(comicinfo=comicinfo(Number="7")))
    assert isinstance(run_stage(world, chapter_id), workflow.Done)
    assert world.rows("SELECT identity FROM chapter") == [('["", null, "", "7", "oneshot"]',)]


@budget(load="db")
def test_discover_writes_the_number_its_comicinfo_gives_beside_the_identity(world):
    chapter_id, _ = discovered(world, "Oneshot", data=cbz(comicinfo=comicinfo(Number="12.5")))
    assert world.rows("SELECT number FROM chapter") == [(None,)], "no number before discover settles it"
    assert isinstance(run_stage(world, chapter_id), workflow.Done)
    assert world.rows("SELECT stage, number FROM chapter") == [("validate", 12.5)], "the ComicInfo Number, as a float"


@budget(load="db")
def test_a_chapter_with_no_number_needs_a_human_at_once(world):
    chapter_id, _ = discovered(world, "Oneshot")
    run_stage(world, chapter_id)
    assert world.rows("SELECT status, attempts FROM chapter") == [("needs_human", 0)]


@budget(load="db")
@pytest.mark.parametrize("name", ["Chapter 26.10", "Chapter 26-10", "Chapter 17.50"])
def test_a_number_whose_decimal_part_ends_in_0_needs_a_human_at_once(world, name):
    chapter_id, _ = discovered(world, name)
    run_stage(world, chapter_id)
    ((status, stage, attempts, error),) = world.rows("SELECT status, stage, attempts, last_error FROM chapter")
    assert (status, stage, attempts) == ("needs_human", "discover", 0), "held at discover, at once"
    number = name.split()[1].replace("-", ".")
    whole, part = number.split(".")
    assert error.endswith(
        f"number {number} has no single reading: {number.rstrip('0')}, or part {part} of chapter {whole}"
    )
    ((identity,),) = world.rows("SELECT identity FROM chapter")
    assert f'"{number}"' in identity, "the identity discovery stored is not chapter 26.1's either"


@budget(load="db")
def test_a_number_with_2_readings_from_comicinfo_alone_needs_a_human(world):
    chapter_id, _ = discovered(world, "Oneshot", data=cbz(comicinfo=comicinfo(Number="26.10")))
    run_stage(world, chapter_id)
    ((status, error),) = world.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human"
    assert "number 26.10 has no single reading" in error


@budget(load="db")
def test_a_number_with_2_readings_whose_pages_were_handled_is_put_aside_not_held(world):
    chapter_id, path = discovered(world, "Chapter 26.10", data=cbz(seed="x"))
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            """INSERT INTO handled_chapter (series_id, identity, outcome, content_digest, handled_at)
            VALUES (1, 'other', 'dropped', %s, 'now')""",
            (archive.pages_digest(path),),
        )
    assert isinstance(run_stage(world, chapter_id), workflow.Dropped), "the same pages again are never a person's work"
    assert world.rows("SELECT count(*) FROM handled_chapter") == [(1,)], "and no second handled chapter is recorded"


@budget(load="db")
@pytest.mark.parametrize(("name", "number"), [("Chapter 26.1", "26.1"), ("Chapter 26.5", "26.5"), ("Chapter 30", "30")])
def test_other_decimal_and_whole_numbers_pass_discover(world, name, number):
    chapter_id, _ = discovered(world, name)
    assert isinstance(run_stage(world, chapter_id), workflow.Done)
    ((identity,),) = world.rows("SELECT identity FROM chapter")
    assert f'"{number}"' in identity, "a decimal part that does not end in 0 has 1 reading"


@budget(load="db")
def test_the_same_pages_as_a_handled_chapter_are_put_aside(world):
    chapter_id, path = discovered(world, "Chapter 2", data=cbz(seed="x"))
    with closing(db.connect(world.cfg)) as conn:
        digest = archive.pages_digest(path)
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO handled_chapter (series_id, identity, outcome, content_digest, handled_at)
                VALUES (1, 'other', 'duplicate', %s, 'now')""",
                (digest,),
            )
    outcome = run_stage(world, chapter_id)
    assert isinstance(outcome, workflow.Dropped), "whatever its outcome or identity, the same pages are not redone"
    assert world.rows("SELECT stage, status FROM chapter") == [("discover", "done")]
    kept = config.abs_path(world.cfg["paths"]["retention"]) / "Src (EN)" / "Solo Leveling" / path.name
    assert not path.exists(), "put aside the retention way"
    assert kept.exists(), "put aside the retention way"


@budget(load="db", seconds=4)
def test_a_zero_page_chapter_after_a_rejected_zero_page_chapter_is_not_put_aside(world):
    """A 0-page CBZ gets no digest, so rejecting one never puts a later 0-page chapter aside at discover."""
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    empty = cbz(pages=0)
    world.download(manga, "Chapter 1", data=empty)
    scan(world)
    ((ch1,),) = world.rows("SELECT id FROM chapter")
    assert isinstance(run_stage(world, ch1), workflow.Done), "0-page Ch.1 goes on to validate"
    ((digest1,),) = world.rows("SELECT content_digest FROM chapter WHERE id = %s", ch1)
    assert digest1 is None, "0-page CBZ stores no content_digest"
    # Simulate validate rejecting the 0-page chapter as handled (rejected) with its digest_or_none
    with closing(db.connect(world.cfg)) as conn:
        dl1 = config.to_local(world.cfg, world.rows("SELECT download_path FROM chapter WHERE id = %s", ch1)[0][0])
        rej_digest = archive.digest_or_none(dl1)
        assert rej_digest is None, "digest_or_none returns None for a 0-page CBZ"
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO handled_chapter (series_id, identity, outcome, content_digest, handled_at)
                VALUES (1, '["",null,"","1",""]', 'rejected', %s, 'now')""",
                (rej_digest,),
            )
    world.download(manga, "Chapter 2", data=empty)
    scan(world)
    ((ch2,),) = world.rows("SELECT id FROM chapter WHERE id <> %s", ch1)
    outcome = run_stage(world, ch2)
    assert isinstance(outcome, workflow.Done), "a second 0-page chapter must reach validate, not be put aside"
    assert world.rows("SELECT stage, status, content_digest FROM chapter WHERE id = %s", ch2) == [
        ("validate", "ready", None)
    ], "second 0-page chapter proceeds to validate with no digest"


@budget(load="db")
@pytest.mark.parametrize("data", [b"PK\x03\x04 truncated", b"not a zip at all"])
def test_an_archive_that_cannot_be_read_goes_on_to_validate_without_a_digest(world, data):
    chapter_id, _ = discovered(world, "Chapter 2", data=data)
    assert isinstance(run_stage(world, chapter_id), workflow.Done), "validate judges a broken archive, not discover"
    assert world.rows("SELECT stage, status, identity, content_digest FROM chapter") == [
        ("validate", "ready", '["", null, "", "2", ""]', None)
    ], "its number comes from its name alone"


@budget(load="db")
def test_an_archive_that_cannot_be_read_and_has_no_number_in_its_name_needs_a_human(world):
    chapter_id, _ = discovered(world, "Oneshot", data=b"broken")
    run_stage(world, chapter_id)
    assert world.rows("SELECT status, attempts FROM chapter") == [("needs_human", 0)]


@budget(load="db")
def test_an_unnumbered_notice_is_dropped_put_aside_and_recorded(tmp_path):
    world = World(tmp_path, validate={"non_chapter_names": ["Hiatus Notice"]})
    chapter_id, path = discovered(world, "Hiatus Notice", scanlator="Grp")
    outcome = run_stage(world, chapter_id)
    assert isinstance(outcome, workflow.Dropped), "a notice is not a chapter"
    kept = config.abs_path(world.cfg["paths"]["retention"]) / "Src (EN)" / "Solo Leveling" / path.name
    assert not path.exists(), "removed the retention way"
    assert kept.exists(), "removed the retention way"
    assert world.rows("SELECT outcome, content_digest FROM handled_chapter") == [
        ("dropped", archive.pages_digest(kept))
    ], "recorded as handled, so the same pages arriving again are put aside"


@budget(load="db")
def test_a_numbered_notice_goes_on_to_be_judged_at_junk(tmp_path):
    world = World(tmp_path, validate={"non_chapter_names": ["Hiatus Notice"]})
    chapter_id, _ = discovered(world, "Chapter 12 - Hiatus Notice", scanlator="Grp")
    assert isinstance(run_stage(world, chapter_id), workflow.Done), "numbered: it may be a chapter"


@budget(load="db")
def test_a_download_gone_before_its_stage_is_dropped(world):
    chapter_id, path = discovered(world, "Chapter 2")
    path.unlink()
    assert isinstance(run_stage(world, chapter_id), workflow.Dropped)


@budget(load="db")
def test_intake_runs_discovery_and_the_stage(world):
    world.kavita_series("Solo Leveling")
    world.download(world.manga("Solo Leveling"), "Chapter 2")
    world.run(intake)
    assert world.rows("SELECT stage, status FROM chapter") == [("junk", "ready")], "discover, then validate (stub)"


@budget(load="db")
def test_a_comicinfo_that_does_not_parse_gives_no_number_and_the_name_still_counts(world):
    chapter_id, _ = discovered(world, "Chapter 5", data=cbz(comicinfo=b"<ComicInfo><Number>9</Num"))
    assert isinstance(run_stage(world, chapter_id), workflow.Done), "no failure: the ComicInfo.xml is read as missing"
    assert world.rows("SELECT stage, number FROM chapter") == [("validate", 5.0)]


@budget(load="db")
def test_an_unnumbered_name_with_a_comicinfo_that_does_not_parse_needs_a_human(world):
    chapter_id, _ = discovered(world, "Oneshot", data=cbz(comicinfo=b"<ComicInfo><Number>9</Num"))
    run_stage(world, chapter_id)
    ((status, error),) = world.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human", "no number anywhere"
    assert "ComicInfo.xml does not parse" in error, "the reason names why the ComicInfo Number is missing"


@budget(load="db")
def test_discover_opens_download_cbz_once_and_persists_download_comicinfo(world, monkeypatch):
    chapter_id, path = discovered(
        world, "Chapter 7", data=cbz(comicinfo=comicinfo(Number="7", Title="Awaken", Volume="2"))
    )
    opens = 0
    real_zip = zipfile.ZipFile

    def spy_zip(file, *args, **kwargs):
        nonlocal opens
        if str(file) == str(path):
            opens += 1
        return real_zip(file, *args, **kwargs)

    monkeypatch.setattr(zipfile, "ZipFile", spy_zip)
    assert isinstance(run_stage(world, chapter_id), workflow.Done)
    assert opens == 1, "discover opens the download CBZ once for ComicInfo.xml and pages_digest"
    ((stored,),) = world.rows("SELECT download_comicinfo FROM chapter WHERE id = %s", chapter_id)
    assert stored == {"Number": "7", "Title": "Awaken", "Volume": "2"}


@budget(load="db")
def test_handled_unnumbered_download_is_put_aside_before_place_unnumbered(world):
    """M21: an already-handled unnumbered download is put aside and dropped instead of hitting needs_human."""
    data = cbz(seed="oneshot-handled")
    chapter_id, path = discovered(world, "Oneshot", data=data)
    digest = archive.pages_digest(path)
    ((sid,),) = world.rows("SELECT series_id FROM chapter WHERE id = %s", chapter_id)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            """INSERT INTO handled_chapter (series_id, identity, outcome, content_digest, handled_at)
            VALUES (%s, '["",null,"",null,"oneshot"]', 'dropped', %s, '2026-01-01')""",
            (sid, digest),
        )
    outcome = run_stage(world, chapter_id)
    assert isinstance(outcome, workflow.Dropped), f"expected Dropped for already-handled unnumbered, got {outcome!r}"
    assert not path.exists(), "download was moved aside to retention"


@budget(load="db")
def test_existing_dated_excludes_redownloading_chapters_with_original(world):
    """Minor #15: R8 date placement ignores chapters currently redownloading (redownload has 'original')."""
    chapter_id, _ = discovered(world, "Oneshot", data=cbz(comicinfo=comicinfo(Year="2024", Month="5", Day="15")))
    ((sid,),) = world.rows("SELECT series_id FROM chapter WHERE id = %s", chapter_id)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET baseline_at = '2026-01-01' WHERE id = %s", (sid,))
        conn.execute(
            """INSERT INTO chapter (series_id, kind, identity, number, stage, status, waiting_on, download_path,
                download_comicinfo, redownload, discovered_at, updated_at)
            VALUES (%s, 'download', '["",null,null,1,""]', 1, 'validate', 'ready', NULL,
                'downloads/Src/S/Ch.1.cbz', '{"Year": "2024", "Month": "1", "Day": "1"}', NULL,
                '2026-01-01', '2026-01-01'),
                (%s, 'download', '["",null,null,5,""]', 5, 'validate', 'waiting', 'suwayomi_download',
                'downloads/Src/S/Ch.5.cbz', '{"Year": "2024", "Month": "5", "Day": "1"}',
                '{"original": {"manga_id": 1}}', '2026-01-01', '2026-01-01'),
                (%s, 'download', '["",null,null,6,""]', 6, 'validate', 'ready', NULL,
                'downloads/Src/S/Ch.6.cbz', '{"Year": "2024", "Month": "6", "Day": "1"}', NULL,
                '2026-01-01', '2026-01-01')""",
            (sid, sid, sid),
        )
    outcome = run_stage(world, chapter_id)
    assert isinstance(outcome, workflow.Done), f"expected Done, got {outcome!r}"
    ((placed,),) = world.rows("SELECT number FROM chapter WHERE id = %s", chapter_id)
    assert placed == 1.5, f"expected placement between Ch.1 and Ch.6 (1.5), not after redownloading Ch.5: {placed}"


@budget(load="db")
def test_r8_placement_uses_published_files_waits_for_sibling_and_records_note(world):
    """Checks R8 placement with published_file rows (0, main and side, nan), sibling wait, and placed note."""
    chapter_id, _ = discovered(world, "Oneshot", data=cbz(comicinfo=comicinfo(Year="2024", Month="3", Day="1")))
    ((sid,),) = world.rows("SELECT series_id FROM chapter WHERE id = %s", chapter_id)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET baseline_at = '2026-01-01' WHERE id = %s", (sid,))
        conn.execute(
            """INSERT INTO published_file
                (library_path, series_id, identity, state, origin, kind, comicinfo_number, comicinfo_date)
            VALUES
                ('library/S/Ch.0.cbz', %s, '["",null,null,0,""]', 'confirmed', 'pipeline', 'main', '0', '2024-01-01'),
                ('library/S/Ch.2.cbz', %s, '["",null,null,2,""]', 'confirmed', 'pipeline', 'main', '2', '2024-06-01'),
                ('library/S/Side.cbz', %s, '["",null,"side",1,""]', 'confirmed', 'pipeline', 'side', '1', '2024-02-01'),
                ('library/S/Bad.cbz', %s, '["",null,null,9,""]', 'confirmed', 'pipeline', 'main', 'nan', '2024-02-15')
            """,
            (sid, sid, sid, sid),
        )
        conn.execute(
            """INSERT INTO chapter
                (series_id, kind, identity, stage, status, download_path, discovered_at, updated_at)
            VALUES (
                %s, 'download', '["",null,null,null,"sib"]', 'discover', 'ready',
                'downloads/Src/S/Sib.cbz', '2099-01-01', '2099-01-01'
            )""",
            (sid,),
        )
    # Sibling still at discover -> Waiting
    waiting = run_stage(world, chapter_id)
    assert isinstance(waiting, workflow.Waiting)
    assert waiting.on == "bulk_conversion"

    # Once sibling leaves discover, R8 places between published 0 and 2 -> 0.5 and stores placed note
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE chapter SET stage = 'validate', number = 99 WHERE download_path = 'downloads/Src/S/Sib.cbz'"
        )
        conn.execute("UPDATE chapter SET status = 'ready', waiting_on = NULL WHERE id = %s", (chapter_id,))
    outcome = run_stage(world, chapter_id)
    assert isinstance(outcome, workflow.Done)
    ((placed, notes_raw),) = world.rows("SELECT number, notes FROM chapter WHERE id = %s", chapter_id)
    assert placed == 0.5
    assert notes_raw is not None
    assert "placed as chapter 0.5 by ComicInfo date 2024-03-01" in notes_raw


@budget(load="db")
def test_discover_gone_download_reason_and_unnumbered_notice_digest(world):
    """Checks exact Dropped reason for missing file and handled_chapter digest for unnumbered notice."""
    cid_gone, path_gone = discovered(world, "Chapter 1", data=cbz(seed="gone"))
    path_gone.unlink()
    outcome_gone = run_stage(world, cid_gone)
    assert isinstance(outcome_gone, workflow.Dropped)
    assert outcome_gone.reason == "the download is gone"


@budget(load="db")
def test_discover_unnumbered_notice_records_content_digest_in_handled(tmp_path):
    """Checks unnumbered notice drop records content_digest in handled_chapter."""
    world = World(tmp_path, validate={"non_chapter_names": ["Hiatus Notice"]})
    cid_notice, path_notice = discovered(world, "Hiatus Notice", data=cbz(seed="notice-digest"))
    expected_digest = archive.pages_digest(path_notice)
    outcome_notice = run_stage(world, cid_notice)
    assert isinstance(outcome_notice, workflow.Dropped)
    ((stored_digest,),) = world.rows("SELECT content_digest FROM handled_chapter WHERE outcome = 'dropped'")
    assert stored_digest == expected_digest


@budget(load="db")
@pytest.mark.parametrize(
    ("stage", "columns", "want"),
    [
        ("discover", {}, True),
        ("discover", {"status": "claimed", "claimed_by": "process@x"}, True),
        ("discover", {"status": "waiting", "waiting_on": "bulk_conversion"}, False),
        ("discover", {"status": "needs_human"}, False),
        ("validate", {}, False),
    ],
    ids=["ready", "claimed", "waiting", "needs-human", "past-discover"],
)
def test_sibling_at_discover_is_another_chapter_still_to_finish_discover(tmp_path, stage, columns, want):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, name="Alpha")
        own = add_chapter(conn, sid, '["",null,null,1,""]')
        add_chapter(conn, sid, '["",null,null,2,""]', stage=stage, **columns)
        add_chapter(conn, add_series(conn, name="Beta"), '["",null,null,1,""]')
        got = discover.sibling_at_discover(conn, sid, own)
    assert got is want, "a ready or claimed chapter of the series at discover; not itself, not another series'"


def library_row_with_anilist(world, *values):
    """Add a Kavita series, let intake make its row, give it the AniList values (origin, id); return its id."""
    world.kavita_series("Solo Leveling")
    world.run(intake)
    ((sid,),) = world.rows("SELECT id FROM series WHERE origin = 'kavita'")
    for origin, value in values:
        world.rows("INSERT INTO series_source_id VALUES (%s, 'anilist', %s, %s) RETURNING 1", sid, origin, value)
    return sid


def linked_series(world, manga_id):
    return world.rows("SELECT series_id FROM suwayomi_manga WHERE manga_id = %s", manga_id)


@budget(load="db", seconds=4)
def test_a_manga_matches_a_series_by_its_source_id(world):
    sid = library_row_with_anilist(world, ("import", "188747"))
    manga = world.manga("Another Title")
    world.suwayomi.add_tracker(manga, 2, 188747)
    world.download(manga, "Chapter 1")
    scan(world)
    assert linked_series(world, manga) == [(sid,)], "an id the series holds links the manga"


@budget(load="db", seconds=4)
def test_a_human_id_equal_to_the_manga_s_links_it_beside_a_differing_import_id(world):
    sid = library_row_with_anilist(world, ("import", "5"), ("human", "188747"))
    manga = world.manga("Another Title")
    world.suwayomi.add_tracker(manga, 2, 188747)
    world.download(manga, "Chapter 1")
    scan(world)
    assert linked_series(world, manga) == [(sid,)], "the human id is the series' id: it links the manga"


@budget(load="db", seconds=4)
@pytest.mark.parametrize("human", ["none", "5"])
def test_an_id_a_human_value_overrides_matches_no_series(world, human):
    sid = library_row_with_anilist(world, ("import", "188747"), ("human", human))
    manga = world.manga("Another Title")
    world.suwayomi.add_tracker(manga, 2, 188747)
    world.download(manga, "Chapter 1")
    scan(world)
    assert (sid,) not in linked_series(world, manga), "a human value for the source wins over the import id"


@budget(load="db", seconds=4)
def test_step_2_double_hit_outside_scope_stores_nothing(world):
    """A step-2 source-id double hit for a title outside series.only stores no held series row or link."""
    world.kavita_series("Series One")
    world.kavita_series("Series Two")
    world.run(intake)
    sids = [r[0] for r in world.rows("SELECT id FROM series ORDER BY id")]
    for sid in sids:
        world.rows("INSERT INTO series_source_id VALUES (%s, 'anilist', 'import', '188747') RETURNING 1", sid)
    world.cfg["series"]["only"] = ["Series One"]
    manga = world.manga("Out Of Scope Title")
    world.suwayomi.add_tracker(manga, 2, 188747)
    world.download(manga, "Chapter 1")
    scan(world)
    assert world.rows("SELECT id FROM series WHERE name = 'Out Of Scope Title'") == [], (
        "an out-of-scope step-2 double hit stores no held series row"
    )
    assert linked_series(world, manga) == [], "an out-of-scope step-2 double hit stores no manga link"
