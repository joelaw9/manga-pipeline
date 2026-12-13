"""scripts/queue_official_copies.py: which published fan files Weeb Central now lists as official."""

import json

from manga_pipeline import db
from manga_pipeline.replies.suwayomi import Chapter
from scripts import queue_official_copies

from tests.timing import budget


def published(file_id, number, source_name, take_chapter=None):
    return db.row(
        id=file_id,
        identity=json.dumps(["unknown", None, "", number, ""]),
        source_name=source_name,
        take_chapter=take_chapter,
    )


def chapter(chapter_id, number, scanlator):
    return Chapter(
        id=chapter_id,
        mangaId=1,
        name=f"Chapter {number}",
        scanlator=scanlator,
        chapterNumber=float(number),
        sourceOrder=chapter_id,
        isDownloaded=False,
        pageCount=-1,
        uploadDate="0",
        url=f"/c/{chapter_id}",
        realUrl=None,
    )


@budget(load="pure")
def test_only_fan_files_with_an_official_match_are_listed():
    names = {
        1: "Unknown_Chapter 1",  # fan, now official: listed
        2: "Unknown_Chapter 2",  # fan, still fan on the source: not listed
        3: "Official_Chapter 3",  # already official: not listed
        4: "Episode 4",  # another source's download: not listed
        5: "Unknown_Chapter 5",  # fan, now official: listed
    }
    rows = [published(n, str(n), name) for n, name in names.items()]
    scanlators = {1: "Official", 2: "Unknown", 3: "Official", 4: "Official", 5: "Official"}
    listed = [chapter(n, n, s) for n, s in scanlators.items()]
    got = queue_official_copies.official_matches(rows, listed, [])
    assert got == [1, 5], "only a fan download whose chapter the source now lists as Official is replaced"


@budget(load="pure")
def test_a_chapter_with_an_official_copy_chapter_is_not_queued_again():
    rows = [published(n, str(n), f"Unknown_Chapter {n}") for n in range(1, 6)]
    listed = [chapter(n, n, "Official") for n in range(1, 6)]
    chapters = [
        json.dumps(["official", None, "", "2", ""]),  # its official copy came (in flight, or put aside): not again
        json.dumps(["unknown", None, "", "3", ""]),  # a fan copy's chapter: no bearing
    ]
    got = queue_official_copies.official_matches(rows, listed, chapters)
    assert got == [1, 3, 4, 5], "a chapter whose official copy has a chapter row is left out"


@budget(load="pure")
def test_a_file_with_a_chosen_copy_is_left_to_the_person():
    rows = [published(n, str(n), f"Unknown_Chapter {n}", take_chapter=99 if n == 2 else None) for n in range(1, 6)]
    listed = [chapter(n, n, "Official") for n in range(1, 6)]
    got = queue_official_copies.official_matches(rows, listed, [])
    assert got == [1, 3, 4, 5], "a replace without --take would clear a person's chosen copy: that file is left out"


def found(series_id):
    return queue_official_copies.Found(series_id, series_id, "s", [1])


@budget(load="pure")
def test_a_replace_that_cannot_run_stops_the_run():
    ran = []

    def run(f):
        ran.append(f.series_id)
        return 3 if f.series_id == 2 else 0

    code = queue_official_copies.queue_all([found(1), found(2), found(3)], run)
    assert (code, ran) == (3, [1, 2]), "a lock held stops the run with its exit code; the rest wait for the next run"


@budget(load="pure")
def test_a_failed_replace_does_not_stop_the_others():
    ran = []

    def run(f):
        ran.append(f.series_id)
        return 1 if f.series_id == 1 else 0

    code = queue_official_copies.queue_all([found(1), found(2)], run)
    assert (code, ran) == (1, [1, 2]), "1 series' failure is reported as exit 1 after the others ran"
