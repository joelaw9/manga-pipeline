"""scripts/queue_official_copies.py: which published fan files Weeb Central now lists as official."""

import json

from manga_pipeline import db
from manga_pipeline.replies.suwayomi import Chapter
from scripts import queue_official_copies

from tests.timing import budget


def published(file_id, number, source_name):
    return db.row(id=file_id, identity=json.dumps(["unknown", None, "", number, ""]), source_name=source_name)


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
def test_a_chapter_whose_official_copy_was_handled_is_not_queued_again():
    rows = [published(n, str(n), f"Unknown_Chapter {n}") for n in range(1, 6)]
    listed = [chapter(n, n, "Official") for n in range(1, 6)]
    tried = [
        json.dumps(["official", None, "", "2", ""]),  # its official copy was judged a duplicate: not again
        json.dumps(["unknown", None, "", "3", ""]),  # a fan copy handled: no bearing
    ]
    got = queue_official_copies.official_matches(rows, listed, tried)
    assert got == [1, 3, 4, 5], "a chapter whose official copy was already handled is left out"
