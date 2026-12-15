"""Source review's survey, measure, search, switch, replace and retire (SPEC "Source review")."""

import errno
from contextlib import closing

import pytest

from manga_pipeline import cli, config, db, export, intake, library_copy, lock, process, source_review, workflow

from tests.builders import WinFileNotFoundError, add_chapter, add_series, running, scope_cfg, settle
from tests.source_world import FILES, SERIES, SOURCE, candidate, library, link, main, make_world, pages, zipped
from tests.timing import budget


@pytest.fixture
def world(tmp_path, monkeypatch):
    return make_world(tmp_path, monkeypatch)


def store_measures(w, series_id, width, bpp):
    """Give a series' files stored measures, as publishing stores them: 3 pages, this width and bits per pixel."""
    w.rows(
        "UPDATE published_file SET pages_in = 3, reshaped = 0, median_page_width = %s, strip_length = 4500, bpp = %s"
        " WHERE series_id = %s RETURNING id",
        width,
        bpp,
        series_id,
    )


# ---------------------------------------------------------------- survey, measure, search


@budget(load="db", seconds=4)
def test_survey_lists_a_series_crossing_a_trigger_first_and_leaves_a_series_in_flight_out(world, capsys):
    beta = library(world, "Beta")
    store_measures(world, 1, 1000, 1.5)
    store_measures(world, beta, 700, 1.5)
    with closing(db.connect(world.cfg)) as conn:
        add_series(conn, "Gamma")  # new, in flight: not in Kavita yet
    code, lines, _ = main(world, capsys, "source", "survey")
    assert code == 0, lines
    assert len(lines) == 2, f"only the series Kavita holds: {lines}"
    assert lines[0].startswith(f"series {beta} Beta"), "the series crossing a trigger is listed first"
    assert lines[0].endswith("triggers: width"), lines[0]
    assert lines[1].startswith("series 1 Alpha"), lines[1]
    assert lines[1].endswith("triggers: none"), lines[1]


@budget(load="db", seconds=4)
def test_survey_lists_a_series_with_an_unreadable_file_with_its_error_and_goes_on(world, capsys):
    beta = library(world, "Beta")
    ((file_id, stored),) = world.rows(
        "SELECT id, library_path FROM published_file WHERE series_id = %s ORDER BY id DESC LIMIT 1", beta
    )
    config.to_local(world.cfg, stored).write_bytes(b"not a zip")
    code, lines, _ = main(world, capsys, "source", "survey")
    assert code == 0, lines
    assert lines[0].startswith("series 1 Alpha"), "the next series is still surveyed"
    assert lines[1].startswith(f"series {beta} Beta (pages, 5 files): file {file_id} ({stored}) cannot be read:")


@budget(load="db", seconds=3)
def test_survey_ends_on_an_unreachable_share(world, capsys, monkeypatch):
    def dropped(*_args):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(library_copy, "original", dropped)
    code, lines, err = main(world, capsys, "source", "survey")
    assert code == 1
    assert lines == [], "a share that cannot be reached is no file's defect"
    assert "share" in err


@budget(load="db", seconds=3)
def test_survey_lists_only_a_file_read_as_the_file_s_defect(world, capsys, monkeypatch):
    def broken(*_args):
        msg = "a program error past the file read"
        raise ValueError(msg)

    monkeypatch.setattr(library_copy, "rating", broken)
    code, lines, err = main(world, capsys, "source", "survey")
    assert code == 1, "an error past reading the file is the program's, never listed as the file's defect"
    assert lines == [], lines
    assert "a program error past the file read" in err


@budget(load="db", seconds=3)
def test_measure_reads_a_bulk_series_from_its_files_with_no_bits_per_pixel(world, capsys):
    manga, _ = candidate(world, in_library=True)
    link(world, manga)
    code, lines, _ = main(world, capsys, "source", "measure", "1")
    assert code == 0, lines
    files = [line for line in lines if line.startswith("file ")]
    assert len(files) == FILES
    assert all("width 16, bits per pixel -," in line for line in files), "a bulk file's pages are re-encoded"
    assert "combined (latest 5): width 16, bits per pixel -, junk 0" in lines
    assert "triggers: width" in lines
    assert f"manga {manga} {SERIES}: Better (EN), in Suwayomi's library" in lines


@budget(load="db", seconds=3)
def test_a_series_in_flight_is_refused(world, capsys):
    with closing(db.connect(world.cfg)) as conn:
        new = add_series(conn, "Gamma")
    for argv in (["measure", str(new)], ["search", str(new)], ["sample", str(new), "1"]):
        code, _, err = main(world, capsys, "source", *argv)
        assert code == 2, f"{argv}: a series Kavita does not hold yet is refused"
        assert "not in Kavita yet: run once it is published" in err, f"{argv}: {err!r}"


@budget(load="db", seconds=3)
def test_search_of_a_series_with_no_linked_manga_reports_coverage_and_numbering(world, capsys):
    manga, _ = candidate(world, range(1, FILES))  # no chapter 5
    code, lines, _ = main(world, capsys, "source", "search", "1", "--source", "Better (EN)", "--source", "Gone (EN)")
    assert code == 0, lines
    found = (
        f"Better (EN): manga {manga} {SERIES}: 4 chapters, lists 4 of 5 published keys, numbering agrees on 0 of 3"
        " sample files, not in Suwayomi's library, linked to no series"
    )
    assert lines == [found, "Gone (EN): not installed"], (
        "the series is searched against its published files; with key 5 missing, no sample file's neighbours agree"
    )
    assert ("fetch_manga_and_chapters", manga) in world.suwayomi.writes, "a manga outside the library is fetched"


@budget(load="db", seconds=3)
def test_search_reads_a_library_manga_from_its_stored_chapters_and_never_fetches_it(world, capsys):
    manga, _ = candidate(world, in_library=True)
    world.suwayomi.add_chapter(manga, "Chapter 6", scanlator="Better", listed=False)  # new at the source
    code, lines, _ = main(world, capsys, "source", "search", "1", "--source", "Better (EN)")
    assert code == 0, lines
    assert "5 chapters, lists 5 of 5 published keys, numbering agrees on 3 of 3" in lines[0], lines
    assert "in Suwayomi's library" in lines[0]
    assert not [w for w in world.suwayomi.writes if w[0] == "fetch_manga_and_chapters"], "a library manga is read"


@budget(load="db", seconds=3)
def test_search_reads_a_linked_manga_outside_the_library_from_its_stored_chapters(world, capsys):
    manga, _ = candidate(world)  # not in Suwayomi's library
    link(world, manga)
    world.suwayomi.add_chapter(manga, "Chapter 6", scanlator="Better", listed=False)  # new at the source
    code, lines, _ = main(world, capsys, "source", "search", "1", "--source", "Better (EN)")
    assert code == 0, lines
    assert "5 chapters," in lines[0], lines
    assert "not in Suwayomi's library, linked to series 1" in lines[0], lines
    assert not [w for w in world.suwayomi.writes if w[0] == "fetch_manga_and_chapters"], "a linked manga is read"


# ---------------------------------------------------------------- switch


@budget(load="db", seconds=4)
def test_switch_links_and_adds_the_manga_queues_nothing_and_is_a_no_op_again(world, capsys):
    old = world.manga(SERIES)
    link(world, old)
    manga, _ = candidate(world)
    code, lines, _ = main(world, capsys, "source", "switch", "1", str(manga), "--yes")
    assert code == 0, lines
    assert world.rows("SELECT series_id FROM suwayomi_manga WHERE manga_id = %s", manga) == [(1,)]
    assert world.suwayomi.manga_rows[manga]["inLibrary"]
    code, lines, _ = main(world, capsys, "source", "switch", "1", str(manga), "--yes")
    assert code == 0
    assert lines == [f"manga {manga} is already linked to series 1 and in Suwayomi's library: nothing changed"]
    assert [w for w in world.suwayomi.writes if w[0] == "set_in_library"] == [("set_in_library", manga, True)]
    assert not world.suwayomi.queue, "nothing is queued"
    assert not [w for w in world.suwayomi.writes if w[0] in ("enqueue", "start_downloader")]
    assert world.suwayomi.manga_rows[old]["inLibrary"], "the old manga stays in the library"
    assert world.rows("SELECT manga_id FROM suwayomi_manga ORDER BY manga_id") == [(old,), (manga,)]


@budget(load="db", seconds=3)
def test_switch_is_refused_for_a_manga_linked_elsewhere_or_with_no_installed_source(world, capsys):
    beta = library(world, "Beta")
    manga, _ = candidate(world)
    link(world, manga, beta)
    code, _, err = main(world, capsys, "source", "switch", "1", str(manga), "--yes")
    assert code == 2
    assert f"manga {manga} is linked to series {beta}" in err
    orphan = world.suwayomi.add_manga(SERIES, "999")  # its extension is gone
    code, _, err = main(world, capsys, "source", "switch", "1", str(orphan), "--yes")
    assert code == 2
    assert "its source is not installed" in err
    assert world.rows("SELECT manga_id FROM suwayomi_manga") == [(manga,)], "a refused switch links nothing"
    assert not [w for w in world.suwayomi.writes if w[0] == "set_in_library"]


# ---------------------------------------------------------------- new


def new_rows(w):
    return w.rows(
        """SELECT s.id, s.name, s.alt_name, s.admit_name, s.admit_confirmed, s.admitted_at IS NULL, m.manga_id,
            c.urgent
        FROM series s JOIN suwayomi_manga m ON m.series_id = s.id LEFT JOIN series_check c ON c.series_id = s.id
        WHERE s.origin = 'new'"""
    )


@budget(load="db", seconds=3)
def test_new_makes_the_manga_its_own_named_series_and_adds_it_to_the_library(world, capsys):
    manga, _ = candidate(world)
    code, lines, err = main(world, capsys, "source", "new", str(manga), "--name", " Alpha (Manhwa) ", "--yes")
    assert code == 0, err
    ((sid, *row),) = new_rows(world)
    assert row == ["Alpha (Manhwa)", None, "Alpha (Manhwa)", True, True, manga, True], (
        "a new series named NAME, confirmed, not admitted, linked, its check due; no alt_name"
    )
    assert [w for w in world.suwayomi.writes if w[0] == "set_in_library"] == [("set_in_library", manga, True)]
    assert f"is new series {sid} (Alpha (Manhwa))" in lines[0]
    assert "its existing ones when queued" in lines[0], "the person learns the back chapters wait"


@budget(load="db", seconds=6)
def test_new_is_refused_for_a_linked_manga_an_uninstalled_source_an_empty_or_out_of_scope_name(world, capsys):
    manga, _ = candidate(world)
    link(world, manga)
    code, _, err = main(world, capsys, "source", "new", str(manga), "--name", "Alpha (Manhwa)", "--yes")
    assert (code, f"manga {manga} is linked to series 1: source retire 1 {manga} --yes there first" in err) == (2, True)
    code, _, err = main(world, capsys, "source", "new", "424242", "--name", "Alpha (Manhwa)", "--yes")
    assert (code, "Suwayomi has no manga 424242" in err) == (2, True)
    orphan = world.suwayomi.add_manga(SERIES, "999")  # its extension is gone
    code, _, err = main(world, capsys, "source", "new", str(orphan), "--name", "Alpha (Manhwa)", "--yes")
    assert (code, "its source is not installed" in err) == (2, True)
    fresh, _ = candidate(world)
    code, _, err = main(world, capsys, "source", "new", str(fresh), "--name", "  ", "--yes")
    assert (code, "--name is empty" in err) == (2, True)
    scoped = scope_cfg(world.cfg["kavita"]["library_id"], [SERIES])
    with closing(db.connect(world.cfg)) as conn, pytest.raises(workflow.Refused, match=r"series\.only does not hold"):
        source_review.new_series(workflow.context(scoped, conn, "source"), fresh, "Alpha (Manhwa)")
    assert world.rows("SELECT count(*) FROM series WHERE origin = 'new'") == [(0,)], "a refused new writes nothing"
    assert world.rows("SELECT manga_id FROM suwayomi_manga") == [(manga,)]
    assert not [w for w in world.suwayomi.writes if w[0] == "set_in_library"]
    assert main(world, capsys, "source", "new", str(fresh), "--name", "Alpha (Manhwa)", "--yes")[0] == 0
    world.suwayomi.manga_rows[fresh]["inLibrary"] = False  # as if it stopped before adding the manga
    code, _, err = main(world, capsys, "source", "new", str(fresh), "--name", "Alpha (Manhwa)", "--yes")
    assert (code, "if source new made it, add the manga to Suwayomi's library" in err) == (2, True), (
        "a series Kavita does not hold cannot be retired: the refusal names the ways that work"
    )


@budget(load="db", seconds=10)
def test_a_new_series_is_admitted_under_its_name_despite_a_shared_id_and_takes_its_manga_s_downloads(world, capsys):
    world.rows("INSERT INTO series_source_id VALUES (1, 'anilist', 'search', '7') RETURNING series_id")
    media = {"id": 7, "format": "MANGA", "title": {"romaji": SERIES, "english": SERIES, "native": None}}
    world.sources.anilist.results[SERIES] = [media]
    world.sources.anilist.records[("media", "7")] = media
    manga, _ = candidate(world, range(1, 1))
    assert main(world, capsys, "source", "new", str(manga), "--name", "Alpha (Manhwa)", "--yes")[0] == 0
    world.download(manga, "Chapter 1", scanlator=SOURCE)
    world.run(intake)
    ((sid, *row),) = world.rows(
        "SELECT id, status, comicinfo_series, admitted_at IS NOT NULL FROM series WHERE origin = 'new'"
    )
    assert row == ["ok", "Alpha (Manhwa)", True], "the person's name and word stand over the shared AniList id"
    assert world.rows("SELECT series_id FROM chapter") == [(sid,)], "its download is its own, not series 1's"
    searched = {c[2] for c in world.sources.calls if c[1] == "search"}
    assert SERIES in searched, "the name is searched without its type suffix too"


# ---------------------------------------------------------------- replace


def switched(w, capsys, numbers=range(1, FILES + 1)):
    manga, chapters = candidate(w, numbers)
    assert main(w, capsys, "source", "switch", "1", str(manga), "--yes")[0] == 0
    return manga, chapters


@budget(load="db", seconds=4)
def test_replace_queues_the_named_files_chapters_and_skips_a_busy_file_an_unfinished_key_and_no_match(world, capsys):
    manga, chapters = switched(world, capsys)
    world.suwayomi.add_chapter(manga, "Chapter 5", scanlator=SOURCE)  # 2 rows under 1 scanlator: ambiguous
    world.rows("UPDATE published_file SET pending_error = 'rename failed' WHERE id = 1 RETURNING id")  # busy
    with closing(db.connect(world.cfg)) as conn:
        add_chapter(conn, 1, '["grp", null, "", "2", ""]', "junk")  # an unfinished chapter of key 2
    code, lines, _ = main(world, capsys, "source", "replace", "1", str(manga), "--all", "--yes")
    assert code == 0, lines
    assert lines == [
        "file 1 #1: skipped: busy with a change (status lists it)",
        "file 2 #2: skipped: an unfinished chapter of the series has its chapter key",
        f"file 3 #3: queued chapter {chapters[3]} Chapter 3",
        f"file 4 #4: queued chapter {chapters[4]} Chapter 4",
        "file 5 #5: skipped: no match on the manga",
        "queued 2 of 5",
    ]
    assert [e["chapter"] for e in world.suwayomi.queue] == [chapters[3], chapters[4]]
    assert world.suwayomi.downloader == "STARTED"


@budget(load="db", seconds=3)
def test_replace_picks_dominant_scanlator_over_earlier_minority_group(world, capsys):
    """On a multi-scanlator manga, replace queues the dominant scanlator even if a minority group appears first."""
    source = world.suwayomi.add_source(SOURCE)
    manga = world.suwayomi.add_manga(SERIES, source, in_library=False)
    world.suwayomi.add_chapter(manga, "Chapter 3", scanlator="MinorGroup")
    dominant = {n: world.suwayomi.add_chapter(manga, f"Chapter {n}", scanlator="Dominant") for n in range(1, FILES + 1)}
    assert main(world, capsys, "source", "switch", "1", str(manga), "--yes")[0] == 0
    code, lines, _ = main(world, capsys, "source", "replace", "1", str(manga), "--file", "3", "--yes")
    assert code == 0, lines
    assert [e["chapter"] for e in world.suwayomi.queue] == [dominant[3]], lines


@budget(load="db", seconds=3)
def test_replace_skips_a_chapter_suwayomi_has_downloaded_with_its_file_in_place(world, capsys):
    manga, chapters = switched(world, capsys)
    downloaded = world.suwayomi.path(chapters[3])
    downloaded.parent.mkdir(parents=True)
    downloaded.write_bytes(zipped(pages()))
    world.suwayomi.chapter_rows[chapters[3]]["isDownloaded"] = True
    world.suwayomi.chapter_rows[chapters[4]]["isDownloaded"] = True  # flagged, its file gone: Suwayomi downloads it
    code, lines, _ = main(world, capsys, "source", "replace", "1", str(manga), "--file", "3", "--file", "4", "--yes")
    assert code == 0, lines
    assert lines == [
        f"file 3 #3: skipped: Suwayomi has chapter {chapters[3]} downloaded, its file in place: that file arrives",
        f"file 4 #4: queued chapter {chapters[4]} Chapter 4",
        "queued 1 of 2",
    ], "Suwayomi queues no second copy of a chapter whose file is in place"
    assert [e["chapter"] for e in world.suwayomi.queue] == [chapters[4]]


@budget(load="db", seconds=3)
def test_replace_is_refused_for_an_unlinked_manga_or_a_file_of_another_series(world, capsys):
    manga, _ = candidate(world, in_library=True)
    code, _, err = main(world, capsys, "source", "replace", "1", str(manga), "--file", "3", "--yes")
    assert code == 2
    assert f"manga {manga} is not linked to series 1" in err
    link(world, manga)
    code, _, err = main(world, capsys, "source", "replace", "1", str(manga), "--file", "99", "--yes")
    assert code == 2
    assert "no published file 99 of series 1" in err
    assert not world.suwayomi.queue


def choices(w):
    return dict(w.rows("SELECT id, take_chapter FROM published_file WHERE take_chapter IS NOT NULL ORDER BY id"))


@budget(load="db", seconds=4)
def test_replace_take_records_each_queued_and_arriving_files_chosen_copy_before_queueing(world, capsys):
    manga, chapters = switched(world, capsys)
    downloaded = world.suwayomi.path(chapters[3])
    downloaded.parent.mkdir(parents=True)
    downloaded.write_bytes(zipped(pages()))
    world.suwayomi.chapter_rows[chapters[3]]["isDownloaded"] = True  # its file in place: it arrives
    argv = ("source", "replace", "1", str(manga), "--file", "3", "--file", "4", "--take", "--yes")
    code, lines, _ = main(world, capsys, *argv)
    assert code == 0, lines
    chose = ", chosen over the rule (--take)"
    assert lines == [
        f"file 3 #3: skipped: Suwayomi has chapter {chapters[3]} downloaded, its file in place: that file arrives"
        + chose,
        f"file 4 #4: queued chapter {chapters[4]} Chapter 4{chose}",
        "queued 1 of 2",
    ]
    assert choices(world) == {3: chapters[3], 4: chapters[4]}, "the arriving file's choice too"


@budget(load="db", seconds=4)
def test_replace_without_take_clears_an_earlier_choice(world, capsys):
    manga, _ = switched(world, capsys)
    world.rows("UPDATE published_file SET take_chapter = 99 WHERE id IN (3, 4) RETURNING id")
    assert main(world, capsys, "source", "replace", "1", str(manga), "--file", "3", "--yes")[0] == 0
    assert choices(world) == {4: 99}, "the last replace of a file names what the person wants; file 4 not named"


@budget(load="db", seconds=4)
@pytest.mark.parametrize(
    ("change", "why"),
    [
        ("DELETE FROM published_file WHERE id = 4 RETURNING id", "file 4 #4: skipped: no longer published"),
        ("UPDATE published_file SET pending_error = 'x' WHERE id = 4 RETURNING id", "busy with a change"),
    ],
    ids=["removed", "busy"],
)
def test_replace_take_checks_each_file_again_before_recording(world, capsys, monkeypatch, change, why):
    manga, chapters = switched(world, capsys)
    listed = world.suwayomi.chapters

    def meanwhile(manga_id):  # between replace's first read and its transaction
        world.rows(change)
        return listed(manga_id)

    monkeypatch.setattr(world.suwayomi, "chapters", meanwhile)
    code, lines, _ = main(
        world, capsys, "source", "replace", "1", str(manga), "--file", "3", "--file", "4", "--take", "--yes"
    )
    assert code == 0, lines
    assert why in lines[1], lines
    assert choices(world) == {3: chapters[3]}
    assert [e["chapter"] for e in world.suwayomi.queue] == [chapters[3]]


@budget(load="db", seconds=4)
def test_replace_take_rechecks_an_unfinished_chapter_of_the_files_key(world, capsys, monkeypatch):
    manga, chapters = switched(world, capsys)
    listed = world.suwayomi.chapters

    def meanwhile(manga_id):
        with closing(db.connect(world.cfg)) as conn:
            add_chapter(conn, 1, '["grp", null, "", "4", ""]', "junk")
        return listed(manga_id)

    monkeypatch.setattr(world.suwayomi, "chapters", meanwhile)
    code, lines, _ = main(
        world, capsys, "source", "replace", "1", str(manga), "--file", "3", "--file", "4", "--take", "--yes"
    )
    assert code == 0, lines
    assert lines[1] == "file 4 #4: skipped: an unfinished chapter of the series has its chapter key", lines
    assert choices(world) == {3: chapters[3]}


@budget(load="db", seconds=4)
def test_replace_take_keeps_its_choices_when_queueing_fails(world, capsys, monkeypatch):
    manga, chapters = switched(world, capsys)

    def down(_ids):
        raise ConnectionError

    monkeypatch.setattr(world.suwayomi, "enqueue", down)
    code, _, err = main(world, capsys, "source", "replace", "1", str(manga), "--file", "3", "--take", "--yes")
    assert code != 0, err
    assert choices(world) == {3: chapters[3]}, "recorded before queueing: running replace again queues it"


def through(w):
    for part in (intake, intake, process, export):
        w.run(part)


@budget(load="db", seconds=5)
def test_a_replaced_better_copy_takes_its_file_and_a_worse_one_is_dropped(world, capsys):
    manga, chapters = switched(world, capsys)
    for file_id, width in ((3, 24), (4, 8)):
        assert main(world, capsys, "source", "replace", "1", str(manga), "--file", str(file_id), "--yes")[0] == 0
        world.suwayomi.finish_downloads(zipped(pages(width, seed=str(width))))
        settle(world.suwayomi.path(chapters[file_id]))
        through(world)
    rows = world.rows("SELECT id, origin, source_name FROM published_file WHERE id IN (3, 4) ORDER BY id")
    assert rows == [(3, "pipeline", "Better_Chapter 3"), (4, "bulk", "Grp_Chapter 4")], "the wider copy replaced 3"
    ((status, error),) = world.rows(
        "SELECT status, last_error FROM chapter WHERE kind = 'download' AND identity LIKE '%%\"4\"%%'"
    )
    assert status == "done"
    assert "a duplicate" in error, "the narrower copy is dropped"


# ---------------------------------------------------------------- retire


def two_sources(w):
    """Link the old manga (chapters 1 to 3) and switch to the new one (chapters 1 to 4); return (old, new, chapters)."""
    old = w.manga(SERIES)
    for n in range(1, 4):
        w.suwayomi.add_chapter(old, f"Chapter {n}", scanlator="Grp")
    link(w, old)
    new, chapters = candidate(w, range(1, FILES), in_library=True)
    link(w, new)
    return old, new, chapters


@budget(load="db", seconds=3)
def test_retire_takes_the_manga_out_of_the_library_unlinks_it_and_prints_the_keys_left_uncovered(world, capsys):
    old, new, _ = two_sources(world)
    code, lines, _ = main(world, capsys, "source", "retire", "1", str(old), "--yes")
    assert code == 0, lines
    assert lines[0] == "published keys no other linked manga lists: #5"
    assert not world.suwayomi.manga_rows[old]["inLibrary"]
    assert world.rows("SELECT manga_id FROM suwayomi_manga") == [(new,)]


@budget(load="db", seconds=4)
def test_retire_is_refused_while_its_manga_has_a_queued_chapter_a_file_or_an_expected_chapter(world, capsys):
    _, new, chapters = two_sources(world)
    world.suwayomi.enqueue([chapters[1]])
    ran = main(world, capsys, "source", "retire", "1", str(new), "--yes")
    assert ran.code == 2
    assert "in Suwayomi's download queue" in ran.err
    world.suwayomi.queue.clear()
    downloaded = world.suwayomi.path(chapters[2])
    downloaded.parent.mkdir(parents=True)
    downloaded.write_bytes(b"PK")
    ran = main(world, capsys, "source", "retire", "1", str(new), "--yes")
    assert ran.code == 2
    assert "CBZ files in its download folder" in ran.err
    downloaded.unlink()
    with closing(db.connect(world.cfg)) as conn:
        add_chapter(conn, 1, '["better", null, "", "3", ""]', "validate", suwayomi_chapter_id=chapters[3])
    ran = main(world, capsys, "source", "retire", "1", str(new), "--yes")
    assert ran.code == 2
    assert "unfinished chapters hold or expect" in ran.err
    assert world.suwayomi.manga_rows[new]["inLibrary"], "a refused retire changes nothing"
    assert len(world.rows("SELECT 1 FROM suwayomi_manga")) == 2


@budget(load="db", seconds=3)
def test_retire_is_refused_while_a_re_download_expects_a_chapter_of_its_manga(world, capsys):
    _, new, chapters = two_sources(world)
    expects = f'{{"expected": {{"manga_id": {new}, "chapter_id": {chapters[4]}}}}}'
    with closing(db.connect(world.cfg)) as conn:
        add_chapter(conn, 1, '["grp", null, "", "4", ""]', "validate", redownload=expects)
    ran = main(world, capsys, "source", "retire", "1", str(new), "--yes")
    assert ran.code == 2
    assert "unfinished chapters hold or expect" in ran.err
    assert world.suwayomi.manga_rows[new]["inLibrary"]


@budget(load="db", seconds=3)
def test_retire_is_refused_while_a_re_download_chose_a_chapter_of_its_manga(world, capsys):
    """Refuse source retire when an unfinished chapter's redownload state holds chosen pointing at the manga."""
    _, new, chapters = two_sources(world)
    chosen = f'{{"chosen": {chapters[4]}}}'
    with closing(db.connect(world.cfg)) as conn:
        add_chapter(conn, 1, '["grp", null, "", "4", ""]', "validate", redownload=chosen)
    ran = main(world, capsys, "source", "retire", "1", str(new), "--yes")
    assert ran.code == 2
    assert "unfinished chapters hold or expect" in ran.err
    assert world.suwayomi.manga_rows[new]["inLibrary"]


@budget(load="db", seconds=3)
def test_retire_on_a_dropped_share_changes_nothing(world, capsys, monkeypatch):
    old, _, _ = two_sources(world)

    def dropped(_self):
        error = WinFileNotFoundError(errno.ENOENT, "The network path was not found")
        error.winerror = 53  # how Windows reports a dropped SMB share
        raise error

    monkeypatch.setattr(source_review.Path, "iterdir", dropped)
    ran = main(world, capsys, "source", "retire", "1", str(old), "--yes")
    assert ran.code == 1, "a download folder that cannot be seen is never read as empty"
    assert world.suwayomi.manga_rows[old]["inLibrary"], "the manga stays in the library"
    assert len(world.rows("SELECT 1 FROM suwayomi_manga")) == 2, "and stays linked"


@budget(load="db", seconds=4)
def test_retire_ends_a_manga_whose_source_is_uninstalled_once_no_source_folder_holds_its_title(world, capsys):
    gone = world.suwayomi.add_manga("Delta", "999")
    link(world, gone)
    del world.suwayomi.manga_rows[gone]
    ran = main(world, capsys, "source", "retire", "1", str(gone), "--yes")
    assert ran.code == 2
    assert f"Suwayomi has no manga {gone}" in ran.err, "a manga Suwayomi no longer has is refused, naming why"
    orphan = world.suwayomi.add_manga(SERIES, "999")  # its extension is gone: no source folder can be named
    world.suwayomi.add_chapter(orphan, "Chapter 1", scanlator="Gone")
    link(world, orphan)
    left = world.mangas / "Gone (EN)" / SERIES / "Gone_Chapter 1.cbz"
    left.parent.mkdir(parents=True)
    left.write_bytes(b"PK")
    ran = main(world, capsys, "source", "retire", "1", str(orphan), "--yes")
    assert ran.code == 2
    assert "CBZ files in its download folder" in ran.err, "the folder of its title under any source folder counts"
    left.unlink()
    ran = main(world, capsys, "source", "retire", "1", str(orphan), "--yes")
    assert ran.code == 0, ran
    assert not world.suwayomi.manga_rows[orphan]["inLibrary"], "the old source's manga leaves Suwayomi's library"
    assert world.rows("SELECT manga_id FROM suwayomi_manga WHERE manga_id = %s", orphan) == []


# ---------------------------------------------------------------- candidates


def better(w):
    """Return the id of the candidates' source, SOURCE, added when missing."""
    found = next((i for i, s in w.suwayomi.source_rows.items() if s["name"] == SOURCE), None)
    return found or w.suwayomi.add_source(SOURCE)


def hit(w, title, numbers, *, in_library=False):
    """Add a manga titled title on SOURCE with chapters "Chapter <n>"; return its id."""
    manga = w.suwayomi.add_manga(title, better(w), in_library=in_library)
    for n in numbers:
        w.suwayomi.add_chapter(manga, f"Chapter {n}", scanlator=SOURCE)
    return manga


def listed_candidates(w, capsys):
    code, lines, err = main(w, capsys, "source", "candidates", "1", "--source", f"{SOURCE} (EN)")
    assert code == 0, err
    return lines


@budget(load="db", seconds=3)
def test_candidates_puts_an_exact_title_before_a_longer_unrelated_hit(world, capsys):
    exact, _ = candidate(world, range(1, 17))
    longer = hit(world, "Alpha Beta Gamma", range(1, 49))  # a title ratio near 0.5, 48 chapters
    lines = listed_candidates(world, capsys)
    assert lines[0].startswith(f"manga {exact} {SERIES}: {SOURCE} (EN), title ratio 100, 16 chapter keys"), lines
    assert "fills 11 (Chapter 6 to Chapter 16)" in lines[0], "the fill counted, first and last"
    assert lines[1] == f"  check its pages first: source sample 1 {exact}", "the sample line under the first"
    assert lines[2].startswith(f"manga {longer} Alpha Beta Gamma:"), "an exact title first, whatever its length"


@budget(load="db", seconds=3)
def test_candidates_puts_a_closer_title_before_more_keys_listed(world, capsys):
    closer = hit(world, "Alpha Kingdom", range(6, 18))  # lists no published key
    more = hit(world, "Alpha Kingdoms", range(1, 81))  # lists all 5
    lines = [line for line in listed_candidates(world, capsys) if line.startswith("manga ")]
    assert [line.split(" ", 2)[1] for line in lines] == [str(closer), str(more)], (
        "title ratio decides before published keys listed"
    )
    assert "lists 0 of 5 published keys" in lines[0]
    assert "lists 5 of 5 published keys" in lines[1]


@budget(load="db", seconds=3)
def test_candidates_keeps_a_sources_other_hits_when_one_cannot_be_served(world, capsys, monkeypatch):
    good, _ = candidate(world)
    dead = hit(world, "Alpha Zero", range(1, 4))
    fetch = world.suwayomi.fetch_manga_and_chapters

    def one_dead(manga_id):
        if manga_id == dead:
            msg = "HTTP 404"
            raise source_review.suwayomi.SourceUnavailableError(msg)
        return fetch(manga_id)

    monkeypatch.setattr(world.suwayomi, "fetch_manga_and_chapters", one_dead)
    lines = listed_candidates(world, capsys)
    assert lines[0].startswith(f"manga {good} {SERIES}:"), lines
    assert lines[2].endswith(": its source cannot serve its chapters: HTTP 404"), lines
    assert lines[2].startswith(f"manga {dead} Alpha Zero:"), lines


@budget(load="db", seconds=6)
def test_candidates_lists_linked_manga_apart_and_marks_one_another_series_links(world, capsys):
    beta = library(world, "Beta")
    ours, _ = candidate(world)
    link(world, ours)
    elsewhere = hit(world, "Alpha X", range(1, 6))  # the closer title
    link(world, elsewhere, beta)
    free = hit(world, "Alpha Zeta", range(1, 6))
    gone = world.suwayomi.add_manga("Delta", "999")
    link(world, gone)
    del world.suwayomi.manga_rows[gone]
    lines = listed_candidates(world, capsys)
    heads = [line.split(" ", 2)[1] for line in lines if line.startswith("manga ")]
    assert heads == [str(free), str(elsewhere)], "a manga another series links last; ours is no candidate"
    assert f"linked to series {beta}: cannot be migrated to" in lines[-3]
    assert lines[-2:] == [
        f"linked: manga {ours} {SERIES}: {SOURCE} (EN), not in Suwayomi's library",
        f"linked: manga {gone} Delta: Suwayomi has none",
    ]


@budget(load="db", seconds=3)
def test_candidates_names_the_library_manga_sharing_the_download_folder_but_not_itself(world, capsys):
    fresh, _ = candidate(world)
    shown = hit(world, SERIES, range(1, 3), in_library=True)  # same source and title: the same download folder
    lines = {line.split(" ", 2)[1]: line for line in listed_candidates(world, capsys) if line.startswith("manga ")}
    assert lines[str(fresh)].endswith(f"library manga with its download folder (--retire): {shown} {SERIES}")
    assert "download folder" not in lines[str(shown)], "a library manga does not share its folder with itself"


@budget(load="db", seconds=3)
def test_candidates_puts_an_unserved_hit_after_the_served_ones_and_samples_a_served_one(world, capsys, monkeypatch):
    dead, _ = candidate(world)  # the exact title
    served = hit(world, "Alpha Kingdom", range(1, 4))
    fetch = world.suwayomi.fetch_manga_and_chapters

    def one_dead(manga_id):
        if manga_id == dead:
            msg = "HTTP 404"
            raise source_review.suwayomi.SourceUnavailableError(msg)
        return fetch(manga_id)

    monkeypatch.setattr(world.suwayomi, "fetch_manga_and_chapters", one_dead)
    lines = listed_candidates(world, capsys)
    assert lines[0].startswith(f"manga {served} Alpha Kingdom:"), "a served candidate before an unserved exact title"
    assert lines[1] == f"  check its pages first: source sample 1 {served}", "the sample line under the served one"
    assert lines[2].startswith(f"manga {dead} {SERIES}:"), lines
    assert len(lines) == 3, lines


@budget(load="db", seconds=3)
def test_candidates_prints_no_sample_line_without_a_served_candidate(world, capsys, monkeypatch):
    dead, _ = candidate(world)

    def down(_manga_id):
        msg = "HTTP 404"
        raise source_review.suwayomi.SourceUnavailableError(msg)

    monkeypatch.setattr(world.suwayomi, "fetch_manga_and_chapters", down)
    assert listed_candidates(world, capsys) == [
        f"manga {dead} {SERIES}: {SOURCE} (EN), title ratio 100: its source cannot serve its chapters: HTTP 404"
    ], "no page sample is offered for a manga whose chapters could not be read"


@budget(load="db", seconds=4)
def test_candidates_searches_the_ranked_sources_and_a_linked_mangas_source_by_default(world, capsys):
    ours = world.manga(SERIES)  # on the world's own source, not ranked
    link(world, ours)
    fresh, _ = candidate(world)
    world.cfg["sources"]["ranking"] = ["Gone (EN)", f"{SOURCE} (EN)"]
    code, lines, err = main(world, capsys, "source", "candidates", "1")
    assert code == 0, err
    assert lines[0] == "Gone (EN): not installed, not searched", lines
    searched = {w[1] for w in world.suwayomi.writes if w[0] == "search_source"}
    assert searched == {better(world), world.source}, "the ranked installed source and the linked manga's"
    assert lines[1].startswith(f"manga {fresh} {SERIES}: {SOURCE} (EN),"), lines


@budget(load="db", seconds=3)
def test_candidates_prints_a_named_uninstalled_source_and_keeps_the_3_closest_titles(world, capsys):
    kept = [hit(world, title, range(1, 3)) for title in ("Alpha A", "Alpha Bb", "Alpha Ccc")]
    hit(world, "Alpha Dddd", range(1, 3))  # the 4th closest
    code, lines, err = main(
        world, capsys, "source", "candidates", "1", "--source", f"{SOURCE} (EN)", "--source", "Gone (EN)"
    )
    assert code == 0, err
    assert lines[0] == "Gone (EN): not installed", lines
    heads = [line.split(" ", 2)[1] for line in lines if line.startswith("manga ")]
    assert heads == [str(m) for m in kept], "at most 3 per source, the closest titles"


@budget(load="db", seconds=3)
def test_candidates_leaves_out_a_hit_below_the_title_ratio(world, capsys):
    exact, _ = candidate(world)
    hit(world, "Alpha Beta Gamma Delta Epsilon", range(1, 3))  # a title ratio of 33
    heads = [line.split(" ", 2)[1] for line in listed_candidates(world, capsys) if line.startswith("manga ")]
    assert heads == [str(exact)], heads


@budget(load="db", seconds=3)
def test_candidates_prints_a_source_that_cannot_answer_and_searches_the_next(world, capsys):
    candidate(world)
    own = world.suwayomi.source_rows[world.source]["displayName"]
    other = world.manga("Alpha Other")
    world.suwayomi.unavailable.add(better(world))
    code, lines, err = main(world, capsys, "source", "candidates", "1", "--source", f"{SOURCE} (EN)", "--source", own)
    assert code == 0, err
    assert lines[0] == f"{SOURCE} (EN): the source cannot answer: No route to host (source {better(world)})", lines
    assert lines[1].startswith(f"manga {other} Alpha Other: {own},"), lines


# ---------------------------------------------------------------- fill


def handled(w, number, outcome):
    w.rows(
        "INSERT INTO handled_chapter (series_id, identity, outcome, handled_at) VALUES (1, %s, %s, 'x') RETURNING id",
        f'["grp", null, "", "{number}", ""]',
        outcome,
    )


def filled(w, manga):
    with closing(db.connect(w.cfg)) as conn:
        queue, skipped = source_review.fill(conn, 1, w.suwayomi.chapters(manga))
    return [c["id"] for c in queue], [(c["name"], why) for c, why in skipped]


@budget(load="db", seconds=3)
def test_fill_skips_published_open_handled_unnumbered_and_new_season_keys(world):
    manga = hit(world, SERIES, ())
    order = [*((n, f"Chapter {n}") for n in (1, 6, 7, 8, 9, 10)), (12, "Notice"), (13, "S2 Chapter 1")]
    order.append((11, "Chapter 11"))
    chapters = {n: world.suwayomi.add_chapter(manga, name, scanlator=SOURCE) for n, name in order}
    second = world.suwayomi.add_chapter(manga, "Chapter 11", scanlator="Other")
    with closing(db.connect(world.cfg)) as conn:
        add_chapter(conn, 1, '["grp", null, "", "6", ""]', "junk")
        add_chapter(conn, 1, '["grp", null, "", "7", ""]', "junk", status="done")
    for number, outcome in ((8, "dropped"), (9, "rejected"), (10, "duplicate")):
        handled(world, number, outcome)
    queue, skipped = filled(world, manga)
    assert queue == [chapters[7], chapters[11]], (
        f"done key 7 (not handled) and missing key 11, once, the first listed (not {second}): {queue}"
    )
    assert skipped == [("Notice", "no number"), ("S2 Chapter 1", "a season or side label no published file has")]


@budget(load="db", seconds=3)
def test_fill_prefers_dominant_scanlator_and_keeps_chapter_order(world):
    """Fill queues the dominant scanlator (consistent on equal-coverage ties) in first-appearance chapter order."""
    manga = hit(world, SERIES, ())
    # Chapter 6 appears first via Minor, while dom6 appears AFTER dom7 (distinguishing key order from winning-row order)
    world.suwayomi.add_chapter(manga, "Chapter 6", scanlator="Minor")
    dom7 = world.suwayomi.add_chapter(manga, "Chapter 7", scanlator="Dominant")
    dom6 = world.suwayomi.add_chapter(manga, "Chapter 6", scanlator="Dominant")
    world.suwayomi.add_chapter(manga, "Chapter 7", scanlator="Minor")
    dom8 = world.suwayomi.add_chapter(manga, "Chapter 8", scanlator="Dominant")
    queue, skipped = filled(world, manga)
    assert queue == [dom6, dom7, dom8], (
        "dominant scanlator wins over earlier minority row while keeping first-appearance chapter key order"
    )
    assert skipped == []

    # Equal-coverage tie: manga-wide first_seen picks GroupA even when GroupB is listed first on Chapter 7
    tied = hit(world, f"{SERIES} Tied", ())
    a6 = world.suwayomi.add_chapter(tied, "Chapter 6", scanlator="GroupA")
    world.suwayomi.add_chapter(tied, "Chapter 6", scanlator="GroupB")
    world.suwayomi.add_chapter(tied, "Chapter 7", scanlator="GroupB")
    a7 = world.suwayomi.add_chapter(tied, "Chapter 7", scanlator="GroupA")
    queue_tied, _ = filled(world, tied)
    assert queue_tied == [a6, a7], "equal-coverage scanlators stay consistent across chapters"


@budget(load="db", seconds=3)
def test_fill_holds_a_seasons_keys_above_its_top_while_a_later_season_is_published(world):
    for file_id, n in ((4, 1), (5, 2)):  # published: 1 to 3, season 2's 1 and 2
        world.rows(
            "UPDATE published_file SET identity = %s WHERE id = %s RETURNING id",
            f'["grp", "2", "", "{n}", ""]',
            file_id,
        )
    manga, chapters = candidate(world, range(1, 21), names={20: "S2 Chapter 3"})
    queue, skipped = filled(world, manga)
    assert queue == [chapters[20]], "season 2, the latest, fills; season 1 holds nothing above its top"
    above = "above its run's highest published number while a later season is published"
    assert ("Chapter 19", above) in skipped, skipped
    assert {why for _, why in skipped} == {above}


@budget(load="db", seconds=3)
def test_fill_holds_each_runs_keys_above_its_own_top(world):
    identities = {
        1: '["grp", null, "", "1", ""]',
        2: '["grp", null, "", "10", ""]',
        3: '["grp", null, "side story", "3", ""]',
        4: '["grp", "2", "", "1", ""]',
        5: '["grp", "2", "", "2", ""]',
    }
    for file_id, identity in identities.items():  # published: main 1 and 10, side story 3, season 2's 1 and 2
        world.rows("UPDATE published_file SET identity = %s WHERE id = %s RETURNING id", identity, file_id)
    manga = hit(world, SERIES, ())
    names = ("Side Story 4", "Side Story 5", "Chapter 11", "Chapter 7", "Side Story 2")
    chapters = {name: world.suwayomi.add_chapter(manga, name, scanlator=SOURCE) for name in names}
    queue, skipped = filled(world, manga)
    assert queue == [chapters["Chapter 7"], chapters["Side Story 2"]], "each run below its own top fills"
    assert [name for name, _ in skipped] == ["Side Story 4", "Side Story 5", "Chapter 11"], (
        "the main run's top never holds the side story's numbers, nor the reverse"
    )


@budget(load="db", seconds=3)
def test_fill_skips_the_part_runs_of_a_chapter_the_series_has(world):
    for file_id in range(1, 5):  # published: chapters 1 to 4 and side story 5
        world.rows(
            "UPDATE published_file SET identity = %s WHERE id = %s RETURNING id",
            f'["grp", null, "", "{file_id}", ""]',
            file_id,
        )
    world.rows(
        "UPDATE published_file SET identity = %s WHERE id = 5 RETURNING id", '["grp", null, "side story", "5", ""]'
    )
    manga = hit(world, SERIES, ())
    names = (
        *("Chapter 1", "Chapter 1.1", "Chapter 1.2"),  # a run listed beside its whole chapter
        "Chapter 2.1",  # a lone part: no run
        *("Chapter 3", "Chapter 3.5"),  # an extra beside the manga's own chapter
        *("Chapter 4.1", "Chapter 4.2", "Chapter 4.5"),  # beside 2 parts, a .5 is an extra
        *("Chapter 6", "Chapter 6.1", "Chapter 6.2"),  # a run of a chapter the series lacks, listed after it
        *("Side Story 1.1", "Side Story 1.2"),  # main chapter 1 holds no side story's run
    )
    chapters = {name: world.suwayomi.add_chapter(manga, name, scanlator=SOURCE) for name in names}
    queue, skipped = filled(world, manga)
    want = (
        *("Chapter 2.1", "Chapter 3.5", "Chapter 4.5", "Chapter 6", "Chapter 6.1", "Chapter 6.2"),
        *("Side Story 1.1", "Side Story 1.2"),
    )
    assert queue == [chapters[name] for name in want], (
        "a lone part, an extra and the parts of a chapter the series lacks are missing"
    )
    assert skipped == [
        ("Chapter 1.1", "a part of chapter 1, which the series has"),
        ("Chapter 1.2", "a part of chapter 1, which the series has"),
        ("Chapter 4.1", "a part of chapter 4, which the series has"),
        ("Chapter 4.2", "a part of chapter 4, which the series has"),
    ], "the part run of a chapter the series has is no missing chapter, listed beside its whole chapter or not"


# ---------------------------------------------------------------- migrate


def migrate(w, capsys, manga, *retire):
    return main(
        w, capsys, "source", "migrate", "1", str(manga), *(a for r in retire for a in ("--retire", str(r))), "--yes"
    )


def library_writes(w):
    return [x for x in w.suwayomi.writes if x[0] in ("set_in_library", "enqueue", "start_downloader")]


@budget(load="db", seconds=3)
def test_migrate_takes_a_manga_behind_the_series(world, capsys):
    manga, _ = candidate(world, range(1, 4))
    code, lines, err = migrate(world, capsys, manga)
    assert code == 0, err
    assert world.rows("SELECT series_id FROM suwayomi_manga WHERE manga_id = %s", manga) == [(1,)]
    assert world.suwayomi.manga_rows[manga]["inLibrary"]
    assert lines[-1] == "passed 0 chapters to Suwayomi's queue", lines
    assert library_writes(world) == [("set_in_library", manga, True)], "no enqueue and no downloader started"


@budget(load="db", seconds=4)
def test_migrate_refuses_when_an_unretired_library_manga_shares_the_folder(world, capsys):
    old = hit(world, SERIES, range(1, 4), in_library=True)
    link(world, old)
    manga, _ = candidate(world)
    ran = migrate(world, capsys, manga)
    assert ran.code == 2, ran
    assert f"library manga {old} {SERIES} has the download folder of manga {manga}" in ran.err
    assert not library_writes(world), "refused before any change"
    ran = migrate(world, capsys, manga, old)
    assert ran.code == 0, ran.err
    assert not world.suwayomi.manga_rows[old]["inLibrary"], "retired, the folder is the new manga's alone"


@budget(load="db", seconds=4)
def test_migrate_checks_every_retire_before_changing_anything(world, capsys):
    first, second = world.manga("Alpha Old"), world.manga("Alpha Older")
    chapter = world.suwayomi.add_chapter(second, "Chapter 1", scanlator="Grp")
    link(world, first)
    link(world, second)
    world.suwayomi.enqueue([chapter])
    manga, _ = candidate(world)
    ran = migrate(world, capsys, manga, first, second)
    assert ran.code == 2, ran
    assert f"manga {second} has 1 chapters in Suwayomi's download queue" in ran.err
    assert world.suwayomi.manga_rows[first]["inLibrary"], "the first retire's manga stays in the library"
    assert world.rows("SELECT manga_id FROM suwayomi_manga ORDER BY manga_id") == [(first,), (second,)]
    assert not [x for x in world.suwayomi.writes if x[0] == "set_in_library"]


@budget(load="db", seconds=3)
def test_migrate_refuses_a_retire_named_twice(world, capsys):
    old = world.manga("Alpha Old")
    link(world, old)
    manga, _ = candidate(world)
    ran = migrate(world, capsys, manga, old, old)
    assert (ran.code, f"--retire {old} named twice" in ran.err) == (2, True), ran
    assert not library_writes(world)


@budget(load="db", seconds=3)
def test_migrate_refuses_a_retire_of_the_manga_migrated_to(world, capsys):
    manga, _ = candidate(world)
    link(world, manga)
    ran = migrate(world, capsys, manga, manga)
    assert (ran.code, f"manga {manga} is the manga migrated to: it cannot be a --retire too" in ran.err) == (2, True)
    assert not library_writes(world)


@budget(load="db", seconds=3)
def test_migrate_refuses_a_source_that_cannot_answer(world, capsys):
    manga, _ = candidate(world)
    world.suwayomi.unavailable.add(better(world))
    ran = migrate(world, capsys, manga)
    assert ran.code == 2, "refused, not an unexpected error"
    assert f"its source {SOURCE} (EN) cannot answer" in ran.err, ran.err
    assert not library_writes(world)
    assert world.rows("SELECT manga_id FROM suwayomi_manga") == []


@budget(load="db", seconds=4)
def test_migrate_retires_switches_and_queues_the_missing_chapters(world, capsys):
    old = world.manga(SERIES)
    for n in range(1, 4):
        world.suwayomi.add_chapter(old, f"Chapter {n}", scanlator="Grp")
    link(world, old)
    manga, chapters = candidate(world, range(1, 9))
    code, lines, err = migrate(world, capsys, manga, old)
    assert code == 0, err
    assert lines[0] == "published keys no other linked manga lists: none", "the new manga's keys count"
    assert not world.suwayomi.manga_rows[old]["inLibrary"]
    assert world.rows("SELECT manga_id FROM suwayomi_manga") == [(manga,)], "the old one unlinked, the new linked"
    assert world.suwayomi.manga_rows[manga]["inLibrary"]
    assert [e["chapter"] for e in world.suwayomi.queue] == [chapters[6], chapters[7], chapters[8]]
    assert world.suwayomi.downloader == "STARTED"
    assert lines[-1] == "passed 3 chapters to Suwayomi's queue (Chapter 6 to Chapter 8)", lines


@budget(load="db", seconds=4)
def test_migrate_again_queues_only_what_is_still_missing(world, capsys):
    manga, chapters = candidate(world, range(1, 9))
    assert migrate(world, capsys, manga).code == 0
    with closing(db.connect(world.cfg)) as conn:
        add_chapter(conn, 1, '["better", null, "", "6", ""]', "junk")  # chapter 6 arrived
    code, lines, err = migrate(world, capsys, manga)
    assert code == 0, err
    assert lines[0] == f"manga {manga} is already linked to series 1 and in Suwayomi's library: nothing changed"
    assert lines[-1] == "passed 2 chapters to Suwayomi's queue (Chapter 7 to Chapter 8)", lines
    assert [e["chapter"] for e in world.suwayomi.queue] == [chapters[6], chapters[7], chapters[8]], "queued once"


# ---------------------------------------------------------------- locks


@budget(load="db", seconds=3)
@pytest.mark.parametrize("command", ["switch", "new", "replace", "retire", "migrate"])
def test_a_changing_command_is_refused_while_intake_runs(world, capsys, command):
    manga, _ = candidate(world, in_library=True)
    link(world, manga)
    extra = {"replace": ["--all"], "new": ["--name", "Alpha (Manhwa)"]}.get(command, [])
    target = [str(manga)] if command == "new" else ["1", str(manga)]
    argv = ["source", command, *target, *extra, "--yes"]
    with running(world.cfg, "intake"):
        assert main(world, capsys, *argv)[0] == 3, "intake's lock is the database's: held on any machine"
    assert world.suwayomi.manga_rows[manga]["inLibrary"]
    assert not [w for w in world.suwayomi.writes if w[0] in ("set_in_library", "enqueue")]


@budget()
def test_every_locked_source_command_holds_the_idle_lock_shared_so_state_reset_waits_for_it():
    locked = {name: c for name, c in cli.COMMANDS.items() if name.startswith("source ") and c.locked}
    assert set(locked) == {
        "source sample",
        "source switch",
        "source new",
        "source replace",
        "source retire",
        "source migrate",
    }, locked
    assert all(c.idle == lock.SHARED for c in locked.values()), {n: c.idle for n, c in locked.items()}
    assert cli.COMMANDS["state reset"].idle == lock.EXCLUSIVE, "state reset waits for every holder of the idle lock"


@budget(load="db", seconds=4)
def test_source_search_disambiguates_exact_title_ties_by_chapter_numbering(world, capsys):
    """M24/R8: source search breaks exact-title ties using chapter numbering (wrong first), else reports ambiguous."""
    src_id = world.suwayomi.add_source("TiedSrc")
    both_id = world.suwayomi.add_source("TiedBoth")
    world.cfg["sources"]["ranking"] = ["TiedSrc (EN)", "TiedBoth (EN)"]
    # Register wrong BEFORE good so returning exact[0] without disambiguation fails.
    wrong = world.suwayomi.add_manga(SERIES.upper(), src_id, in_library=False)
    good = world.suwayomi.add_manga(SERIES, src_id, in_library=False)
    for n in range(100, 110):
        world.suwayomi.add_chapter(wrong, f"Chapter {n}")
    for n in range(1, 10):
        world.suwayomi.add_chapter(good, f"Chapter {n}")
    # Unresolved tie: both exact-title hits match numbering -> reported as ambiguous.
    a = world.suwayomi.add_manga(SERIES, both_id, in_library=False)
    b = world.suwayomi.add_manga(SERIES.upper(), both_id, in_library=False)
    for n in range(1, 10):
        world.suwayomi.add_chapter(a, f"Chapter {n}")
        world.suwayomi.add_chapter(b, f"Chapter {n}")
    code, lines, _ = main(world, capsys, "source", "search", "1")
    assert code == 0, lines
    out = "\n".join(lines)
    assert f"manga {good} {SERIES}" in out, f"expected disambiguated match for manga {good}, got:\n{out}"
    both_line = next(line for line in lines if "TiedBoth (EN)" in line)
    assert "ambiguous" in both_line, f"expected unresolved exact tie to say ambiguous, got: {both_line!r}"
