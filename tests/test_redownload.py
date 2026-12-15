"""The re-download of a bad download through intake (SPEC "Bad downloads").

Validate's state machine and the suwayomi_download wait, against FakeSuwayomi.
"""

import argparse
import io
import json
import zipfile
import zlib
from contextlib import closing
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import chapter_names, cli, config, db, images, intake, measures, redownload, status, workflow

from tests import base_cfg
from tests.timing import budget
from tests.world import World, cbz

if TYPE_CHECKING:
    from manga_pipeline.replies import suwayomi as suwayomi_replies


class RedownloadWorld(World):
    """A World whose series' manga is on its source and, with every chapter, on a 2nd source (Other)."""

    manga_id: int
    other_source: str
    other: int
    other_chapters: dict[int, int]


BAD = b"PK\x03\x04 truncated download"
OTHER = "Other (EN)"


@pytest.fixture
def world(tmp_path):
    w = RedownloadWorld(tmp_path, sources={"ranking": [OTHER], "download_timeout_hours": 24})
    w.kavita_series("Solo Leveling")
    w.manga_id = w.manga("Solo Leveling")
    for n in [*range(1, 12), *range(13, 21)]:  # the original source lists chapters 1-20 (12 is the download)
        w.suwayomi.add_chapter(w.manga_id, f"Chapter {n}")
    w.other_source = w.suwayomi.add_source("Other")
    w.other = w.suwayomi.add_manga("Solo Leveling", w.other_source, in_library=False)
    w.other_chapters = {n: w.suwayomi.add_chapter(w.other, f"Ch. {n}") for n in range(1, 21)}
    return w


def bad_download(world):
    chapter_id, path = world.download(world.manga_id, "Chapter 12", data=BAD)
    world.run(intake)
    return chapter_id, path


def chapter(world):
    (row,) = world.rows("SELECT stage, status, waiting_on, download_path, suwayomi_chapter_id, source FROM chapter")
    return row


def stored_state(world):
    ((text,),) = world.rows("SELECT redownload FROM chapter")
    return None if text is None else json.loads(text)


def state(world):
    got = stored_state(world)
    assert got is not None, "the chapter has a re-download state"
    return got


def writes(world, *kinds):
    return [w for w in world.suwayomi.writes if w[0] in kinds]


def retained(world, path):
    return config.abs_path(world.cfg["paths"]["retention"]) / path.parent.parent.name / path.parent.name / path.name


@budget(load="db")
def test_a_bad_download_is_removed_and_downloaded_again_from_the_same_chapter_first(world):
    chapter_id, path = bad_download(world)
    assert chapter(world)[:3] == ("validate", "waiting", "suwayomi_download")
    assert not path.exists(), "the rejected copy goes the retention way"
    assert retained(world, path).exists(), "the rejected copy goes the retention way"
    assert writes(world, "delete_downloaded", "enqueue", "start_downloader") == [
        ("delete_downloaded", [chapter_id]),
        ("enqueue", [chapter_id]),
        ("start_downloader",),
    ], "then Suwayomi's mark is cleared, and the same chapter queued and the downloader started"
    assert world.rows("SELECT outcome, content_digest FROM handled_chapter WHERE outcome = 'rejected'") == [
        ("rejected", None)
    ], "an unreadable archive has no digest"
    world.suwayomi.finish_downloads(cbz(seed="good"))
    world.run(intake)
    assert chapter(world) == ("junk", "ready", None, config.to_stored(world.cfg, path), chapter_id, "Src (EN)"), (
        "the replacement passes"
    )
    assert stored_state(world) is None, "the re-download state is cleared"
    assert world.rows("SELECT count(*) FROM page") == [(3,)], "the replacement's pages are measured and stored"


@budget(load="db")
def test_a_second_bad_copy_goes_to_the_next_source_and_the_chapter_keeps_its_identity(world):
    _, path = bad_download(world)
    ((identity,),) = world.rows("SELECT identity FROM chapter")
    world.suwayomi.finish_downloads(BAD)  # the same source serves a broken copy again
    world.run(intake)
    expected = state(world)["expected"]
    assert (expected["source"], expected["chapter_id"]) == (OTHER, world.other_chapters[12]), "Ch. 12 of Other"
    assert world.suwayomi.manga_rows[world.other]["inLibrary"] is False, "nothing is added to Suwayomi's library"
    assert not path.exists(), "the second bad copy is removed too"
    world.suwayomi.finish_downloads(cbz(seed="other"))
    world.run(intake)
    other_path = world.suwayomi.path(world.other_chapters[12])
    assert chapter(world) == (
        "junk",
        "ready",
        None,
        config.to_stored(world.cfg, other_path),
        world.other_chapters[12],
        OTHER,
    )
    assert world.rows("SELECT identity FROM chapter") == [(identity,)], "the identity never changes"
    assert world.rows("SELECT count(*) FROM handled_chapter WHERE outcome = 'rejected'") == [(2,)]
    assert world.rows("SELECT source_url FROM chapter") == [
        (world.suwayomi.chapter_rows[world.other_chapters[12]]["realUrl"],)
    ], "the chapter's page is the replacement's, at its source"


@budget(load="db")
def test_a_download_in_error_is_dequeued_and_the_next_source_tried(world):
    chapter_id, _ = bad_download(world)
    world.suwayomi.fail_download(chapter_id)
    world.run(intake)
    assert ("dequeue", [chapter_id]) in world.suwayomi.writes
    assert state(world)["expected"]["source"] == OTHER
    assert state(world)["tried"] == ["Src (EN)"]


@budget(load="db")
def test_a_download_older_than_the_timeout_is_given_up(world):
    bad_download(world)
    with WorldConn(world) as conn:
        old = "2000-01-01T00:00:00+00:00"
        conn.execute(
            "UPDATE chapter SET redownload = jsonb_set(redownload::jsonb, '{expected,enqueued_at}',"
            " to_jsonb(%s::text))::text",
            (old,),
        )
    world.run(intake)
    assert state(world)["expected"]["source"] == OTHER, "still queued, but too old: the next source"


@budget(load="db")
def test_a_download_still_queued_keeps_waiting(world):
    bad_download(world)
    world.run(intake)
    assert chapter(world)[:3] == ("validate", "waiting", "suwayomi_download")
    assert state(world)["expected"]["source"] == "Src (EN)"


@budget(load="db")
def test_no_source_left_needs_a_human_naming_what_was_tried(world):
    world.suwayomi.chapter_rows.pop(world.other_chapters[12])  # Other lacks chapter 12
    chapter_id, _ = bad_download(world)
    world.suwayomi.fail_download(chapter_id)
    world.run(intake)
    ((status, error),) = world.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human"
    assert error == "no source left to re-download from (tried: Src (EN), Other (EN))"


@budget(load="db")
def test_every_remaining_source_down_fails_the_chapter_at_an_attempt(world):
    chapter_id, _ = bad_download(world)
    world.suwayomi.unavailable.add(world.other_source)
    world.suwayomi.fail_download(chapter_id)
    world.run(intake)
    ((status, attempts, error),) = world.rows("SELECT status, attempts, last_error FROM chapter")
    assert (status, attempts) == ("ready", 1)
    assert "could not answer" in error
    assert state(world)["tried"] == ["Src (EN)"], "a source that could not answer is not counted as tried"


@budget(load="db")
@pytest.mark.parametrize("call", ["chapter", "delete_downloaded", "enqueue", "start_downloader"])
def test_suwayomi_unreachable_at_any_step_resumes_on_the_next_run(world, monkeypatch, call):
    chapter_id, _ = world.download(world.manga_id, "Chapter 12", data=BAD)
    original = getattr(world.suwayomi, call)

    def down(*_args):
        monkeypatch.setattr(world.suwayomi, call, original)
        msg = "suwayomi"
        raise workflow.Unreachable(msg)

    monkeypatch.setattr(world.suwayomi, call, down)
    world.run(intake)
    world.run(intake)
    assert chapter(world)[:3] == ("validate", "waiting", "suwayomi_download"), "the next run carries on"
    assert state(world)["expected"]["chapter_id"] == chapter_id, "the same chapter first, even after an interruption"
    assert world.rows("SELECT count(*) FROM handled_chapter WHERE outcome = 'rejected'") == [(1,)], (
        "the rejection is recorded once"
    )


@budget(load="db")
def test_a_replacement_of_an_unknown_format_becomes_the_chapters_download_and_needs_a_human(world):
    _chapter_id, path = bad_download(world)
    world.suwayomi.finish_downloads(_cbz_with(b"\x00\x01 unknown"))
    world.run(intake)
    ((status, download, redownload),) = world.rows("SELECT status, download_path, redownload FROM chapter")
    assert (status, download, redownload) == ("needs_human", config.to_stored(world.cfg, path), None)


def exhausted(world):
    """Make a chapter needs_human at validate with no source left; return its Suwayomi chapter id."""
    world.suwayomi.chapter_rows.pop(world.other_chapters[12])
    chapter_id, _ = bad_download(world)
    world.suwayomi.fail_download(chapter_id)
    world.run(intake)
    assert world.rows("SELECT status FROM chapter") == [("needs_human",)]
    return chapter_id


def command(handler, world, **args):
    handler(world.cfg, argparse.Namespace(**args))


@budget(load="db")
def test_chapter_use_queues_the_chosen_chapter_on_the_next_intake(world):
    exhausted(world)
    chosen = world.suwayomi.add_chapter(world.other, "Chapter 12 (fixed)")
    command(cli.chapter_use, world, chapter=1, suwayomi_chapter=chosen)
    assert world.rows("SELECT status, attempts FROM chapter") == [("ready", 0)]
    world.run(intake)
    assert writes(world, "enqueue")[-1] == ("enqueue", [chosen])
    assert state(world)["expected"]["chapter_id"] == chosen
    world.suwayomi.finish_downloads(cbz(seed="fixed"))
    world.run(intake)
    assert chapter(world)[:2] == ("junk", "ready"), "the chosen replacement is validated like any other"


@budget(load="db")
def test_chapter_use_on_a_chapter_whose_file_is_in_hand_rejects_that_file_first(world):
    _, path = world.download(world.manga_id, "Chapter 12", data=_cbz_with(b"\x00 unknown format"))
    world.run(intake)
    assert world.rows("SELECT status FROM chapter") == [("needs_human",)]
    command(cli.chapter_use, world, chapter=1, suwayomi_chapter=world.other_chapters[12])
    world.run(intake)
    assert not path.exists(), "the file in hand goes the retention way"
    assert retained(world, path).exists(), "the file in hand goes the retention way"
    assert world.rows("SELECT outcome FROM handled_chapter WHERE outcome = 'rejected'") == [("rejected",)]
    assert state(world)["expected"]["chapter_id"] == world.other_chapters[12]


@budget(load="db")
@pytest.mark.parametrize("status", ["ready", "done"])
def test_chapter_use_and_drop_refuse_a_chapter_that_is_not_needs_human(world, status):
    world.download(world.manga_id, "Chapter 12")
    world.run(intake)
    with WorldConn(world) as conn:
        conn.execute("UPDATE chapter SET status = %s", (status,))
    with pytest.raises(workflow.Refused, match="not needs_human"):
        command(cli.chapter_use, world, chapter=1, suwayomi_chapter=5)
    with pytest.raises(workflow.Refused, match="not needs_human"):
        command(cli.chapter_drop, world, chapter=1)
    with pytest.raises(workflow.Refused, match="no chapter 9"):
        command(cli.chapter_drop, world, chapter=9)


@budget(load="db")
def test_chapter_drop_removes_the_download_and_records_it_dropped(world):
    _, path = world.download(world.manga_id, "Chapter 12", data=_cbz_with(b"\x00 unknown format"))
    world.run(intake)
    command(cli.chapter_drop, world, chapter=1)
    assert not path.exists()
    assert retained(world, path).exists()
    assert world.rows("SELECT status, last_error FROM chapter") == [("done", "dropped by a person")]
    assert world.rows("SELECT outcome FROM handled_chapter WHERE outcome = 'dropped'") == [("dropped",)]
    world.run(intake)
    assert world.rows("SELECT count(*) FROM chapter") == [(1,)], "a dropped chapter is not discovered again"


@budget(load="db")
def test_retry_starts_the_source_search_again_from_the_same_chapter(world):
    chapter_id = exhausted(world)
    command(cli.retry, world, chapter=1, series=None)
    world.run(intake)
    assert state(world)["expected"]["chapter_id"] == chapter_id, "the same chapter first again"
    assert state(world)["tried"] == []


@budget(load="db")
def test_an_interrupted_chapter_use_keeps_the_choice(world, monkeypatch):
    exhausted(world)
    chosen = world.suwayomi.add_chapter(world.other, "Chapter 12 (fixed)")
    command(cli.chapter_use, world, chapter=1, suwayomi_chapter=chosen)
    original = world.suwayomi.enqueue

    def down(_ids):
        monkeypatch.setattr(world.suwayomi, "enqueue", original)
        msg = "suwayomi"
        raise workflow.Unreachable(msg)

    monkeypatch.setattr(world.suwayomi, "enqueue", down)
    world.run(intake)
    world.run(intake)
    assert writes(world, "enqueue")[-1] == ("enqueue", [chosen]), "the chosen chapter is queued on the next run"
    assert state(world)["expected"]["chapter_id"] == chosen
    assert state(world)["chosen"] is None


@budget(load="db")
def test_a_download_finished_after_the_timeout_is_still_taken(world):
    _chapter_id, _path = bad_download(world)
    world.suwayomi.finish_downloads(cbz(seed="late"))
    with WorldConn(world) as conn:
        old = "2000-01-01T00:00:00+00:00"
        conn.execute(
            "UPDATE chapter SET redownload = jsonb_set(redownload::jsonb, '{expected,enqueued_at}',"
            " to_jsonb(%s::text))::text",
            (old,),
        )
    world.run(intake)
    assert chapter(world)[:2] == ("junk", "ready"), "a finished download is judged, however late intake looks at it"


@budget(load="db")
def test_a_download_neither_queued_nor_downloaded_is_queued_again(world):
    chapter_id, _ = bad_download(world)
    world.suwayomi.queue.clear()  # Suwayomi dropped it
    world.run(intake)
    assert writes(world, "enqueue")[-1] == ("enqueue", [chapter_id])
    assert chapter(world)[1] == "waiting"
    assert state(world)["tried"] == [], "no source is given up for it"


@budget(load="db")
def test_a_download_flagged_without_its_file_fails_its_source(world):
    _chapter_id, path = bad_download(world)
    world.suwayomi.finish_downloads(cbz(seed="good"))
    path.unlink()
    world.run(intake)
    assert state(world)["tried"] == ["Src (EN)"]
    assert state(world)["expected"]["source"] == OTHER


@budget(load="db")
def test_a_chosen_download_numbered_otherwise_needs_a_human(world):
    exhausted(world)
    other_number = world.suwayomi.add_chapter(world.other, "Chapter 13")
    command(cli.chapter_use, world, chapter=1, suwayomi_chapter=other_number)
    world.run(intake)
    world.suwayomi.finish_downloads(cbz(seed="13"))
    world.run(intake)
    ((status, error, download),) = world.rows("SELECT status, last_error, download_path FROM chapter")
    assert status == "needs_human", "never published under the chapter's number"
    assert "numbered" in error, "never published under the chapter's number"
    assert download == config.to_stored(world.cfg, world.suwayomi.path(other_number)), (
        "it is the chapter's download now: drop removes it"
    )


def _choose_otherwise_numbered(world):
    chapter_id, _ = world.download(world.manga_id, "Chapter 12.1", data=BAD)
    world.run(intake)
    world.suwayomi.fail_download(chapter_id)
    world.run(intake)
    assert world.rows("SELECT status FROM chapter") == [("needs_human",)], "the other source lists no chapter 12.1"
    chosen = world.suwayomi.add_chapter(world.other, "Chapter 12.10")
    command(cli.chapter_use, world, chapter=1, suwayomi_chapter=chosen)
    world.run(intake)
    world.suwayomi.finish_downloads(cbz(seed="12.10"))
    world.run(intake)


@budget(load="db")
def test_a_chosen_download_numbered_12_10_is_never_taken_for_chapter_12_1(world):
    _choose_otherwise_numbered(world)
    ((status, error, identity),) = world.rows("SELECT status, last_error, identity FROM chapter")
    assert status == "needs_human", (
        "a number with 2 readings is numbered otherwise than chapter 12.1: never published as it"
    )
    assert "'12.10'" in error, "a number with 2 readings is numbered otherwise than chapter 12.1: never published as it"
    assert "'12.1')" in error, "a number with 2 readings is numbered otherwise than chapter 12.1: never published as it"
    assert json.loads(identity)[3] == "12.1", "the chapter keeps its own identity"


@budget(load="db")
def test_a_retried_chapter_numbered_otherwise_is_held_again(world):
    _choose_otherwise_numbered(world)
    command(cli.retry, world, chapter=1, series=None)
    world.run(intake)
    ((stage, status),) = world.rows("SELECT stage, status FROM chapter")
    assert (stage, status) == ("validate", "needs_human"), "the numbering is checked on every look, never published"


@budget(load="db")
def test_a_refused_choice_stays_recorded_until_retry(world):
    exhausted(world)
    command(cli.chapter_use, world, chapter=1, suwayomi_chapter=999999)
    world.run(intake)
    assert world.rows("SELECT status FROM chapter") == [("needs_human",)]
    assert state(world)["chosen"] == 999999
    command(cli.retry, world, chapter=1, series=None)
    assert state(world)["chosen"] is None, "retry forgets it and searches again"
    assert state(world)["tried"] == [], "retry forgets it and searches again"


@budget(load="db")
def test_chapter_drop_is_refused_while_re_download_work_is_outstanding(world):
    exhausted(world)
    with WorldConn(world) as conn:
        conn.execute(
            "UPDATE chapter SET redownload = jsonb_set(redownload::jsonb, '{remove}',"
            " jsonb_build_array(jsonb_build_object('path', 'x.cbz')))::text"
        )
    with pytest.raises(workflow.Refused, match="outstanding"):
        command(cli.chapter_drop, world, chapter=1)


@budget(load="db")
def test_chapter_use_with_the_file_already_gone_rejects_nothing(world):
    _, path = world.download(world.manga_id, "Chapter 12", data=_cbz_with(b"\x00 unknown format"))
    world.run(intake)
    path.unlink()
    command(cli.chapter_use, world, chapter=1, suwayomi_chapter=world.other_chapters[12])
    world.run(intake)
    assert world.rows("SELECT count(*) FROM handled_chapter WHERE outcome = 'rejected'") == [(0,)]
    assert state(world)["expected"]["chapter_id"] == world.other_chapters[12]


@budget(load="db")
def test_a_suwayomi_chapter_another_open_chapter_holds_is_never_picked(world):
    _, held = world.download(world.other, "Ch. 12")  # the other source's Ch. 12 is already a chapter in hand
    world.suwayomi.manga_rows[world.other]["inLibrary"] = True
    world.run(intake)
    world.suwayomi.manga_rows[world.other]["inLibrary"] = False
    chapter_id, _ = world.download(world.manga_id, "Chapter 12", data=BAD)
    world.run(intake)
    world.suwayomi.fail_download(chapter_id)
    world.run(intake)
    ((status, error),) = world.rows("SELECT status, last_error FROM chapter WHERE suwayomi_chapter_id = %s", chapter_id)
    assert status == "needs_human", "Other's Ch. 12 belongs to the other chapter"
    assert "Other (EN)" in error, "Other's Ch. 12 belongs to the other chapter"
    assert held.exists(), "the other chapter's download is untouched"


@budget(load="db")
@pytest.mark.parametrize("call", ["dequeue", "sources", "search_source", "fetch_manga_and_chapters"])
def test_suwayomi_unreachable_on_the_way_to_the_next_source_resumes(world, monkeypatch, call):
    chapter_id, _ = bad_download(world)
    world.suwayomi.fail_download(chapter_id)
    original = getattr(world.suwayomi, call)

    def down(*_args):
        monkeypatch.setattr(world.suwayomi, call, original)
        msg = "suwayomi"
        raise workflow.Unreachable(msg)

    monkeypatch.setattr(world.suwayomi, call, down)
    world.run(intake)
    world.run(intake)
    assert state(world)["expected"]["chapter_id"] == world.other_chapters[12], "the next run carries on to Other"
    assert ("dequeue", [chapter_id]) in world.suwayomi.writes


@budget(load="db")
def test_a_replacement_repeating_another_published_chapter_is_mislabelled(world):
    bad_download(world)
    copy = _textured_cbz("a copy of chapter 30")  # the mislabel check compares page pHashes: pages need content
    probe = world.mangas / "probe.cbz"
    probe.write_bytes(copy)
    phashes = measures.summary(images.measure_pages(probe))["page_phashes"]
    probe.unlink()
    with WorldConn(world) as conn:
        for n in (30, 31, 32):
            conn.execute(
                """INSERT INTO published_file (library_path, series_id, identity, state, page_phashes, strip_length,
                    origin) VALUES (%s, 1, %s, 'confirmed', %s, 4500, 'pipeline')""",
                (f"/lib/{n}.cbz", json.dumps(["", None, "", str(n), ""]), json.dumps(phashes)),
            )
    world.suwayomi.finish_downloads(copy)
    world.run(intake)
    ((status, error),) = world.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human"
    assert "mislabelled" in error


@budget(load="db")
def test_status_lists_re_downloads_notes_and_the_commands_that_settle_a_chapter(world):
    bad_download(world)
    world.download(world.manga_id, "Chapter 23", data=_cbz_with(b"\x00 unknown format"))
    page = cbz(seed="dup")
    world.download(world.manga_id, "Chapter 24", data=_cbz_with_pages(page, page))
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn:
        text = "\n".join(status.report(conn, base_cfg()["workflow"]["attempt_limit"]))
    assert "waiting on Src (EN) chapter" in text, text
    assert "tried: none" in text, text
    assert "-> retry 2, chapter use 2 SUWAYOMI_CHAPTER_ID, chapter drop 2" in text
    assert "chapter 3 (Solo Leveling" in text
    assert "duplicate pages: 001.png, 002.png" in text


def _cbz_with_pages(*cbzs):
    """Return a CBZ whose pages are the first page of each of cbzs."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for i, data in enumerate(cbzs, 1):
            with zipfile.ZipFile(io.BytesIO(data)) as src:
                first = src.namelist()[0]
                z.writestr(f"{i:03}{first[first.rfind('.') :]}", src.read(first))
    return out.getvalue()


@budget(load="db")
def test_the_path_rebuilt_for_a_download_is_where_suwayomi_wrote_it(world):
    source = world.suwayomi.add_source("Manga Ball")
    manga = world.suwayomi.add_manga("A Martial Master Wakes Up as a Concubine", source, in_library=False)
    chapter_id = world.suwayomi.add_chapter(manga, "Chapter 141", scanlator="Articuno")
    found = _target(world, chapter_id)
    # Observed on the real Suwayomi 2026-11-13: a non-library download landed exactly here.
    real = "Manga Ball (EN)/A Martial Master Wakes Up as a Concubine/Articuno_Chapter 141.cbz"
    assert found["path"] == config.to_stored(world.cfg, world.mangas / real)
    assert found["source"] == "Manga Ball (EN)"


@budget(load="db")
def test_a_chapter_suwayomi_no_longer_holds_has_no_target(world):
    with closing(db.connect(world.cfg)) as conn:
        found = redownload.target(world.context(conn, "intake"), 999)
    assert found is None, "a chapter Suwayomi does not hold cannot be queued again"


@budget(load="db")
def test_a_chapter_whose_source_is_no_longer_installed_has_no_target(world):
    source = world.suwayomi.add_source("Gone")
    chapter_id = world.suwayomi.add_chapter(world.suwayomi.add_manga("S", source), "Chapter 1")
    del world.suwayomi.source_rows[source]  # its extension uninstalled: Suwayomi reports the manga's source as null
    with closing(db.connect(world.cfg)) as conn:
        found = redownload.target(world.context(conn, "intake"), chapter_id)
    assert found is None, "a chapter with no source to download from cannot be queued again"


def _target(world, chapter_id):
    with closing(db.connect(world.cfg)) as conn:
        found = redownload.target(world.context(conn, "intake"), chapter_id)
    assert found is not None, "the chapter is found"
    return found


def _textured_cbz(seed, pages=3):
    """Return a CBZ of noise pages (16 x 24): unlike the world's 1-colour pages, they have pHashes."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n in range(1, pages + 1):
            rng = np.random.default_rng(zlib.crc32(f"{seed} {n}".encode()))
            im = io.BytesIO()
            Image.fromarray(rng.integers(0, 256, (24, 16, 3), dtype=np.uint8)).save(im, "PNG")
            z.writestr(f"{n:03}.png", im.getvalue())
    return out.getvalue()


def _cbz_with(page):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("001.png", page)
    return out.getvalue()


class WorldConn:
    """A connection with an open transaction, for a test's direct changes."""

    def __init__(self, world):
        """Open a connection to the world's database; the transaction starts on enter."""
        self.conn = db.connect(world.cfg)
        self.tx = db.transaction(self.conn)

    def __enter__(self):
        """Start the transaction and return the connection."""
        self.tx.__enter__()
        return self.conn

    def __exit__(self, *exc):
        """End the transaction and close the connection."""
        self.tx.__exit__(*exc)
        self.conn.close()


@budget(load="db")
@pytest.mark.parametrize(("name", "named"), [("Oneshot", True), ("Chapter 13", False)], ids=["unnumbered", "numbered"])
def test_a_chosen_download_with_a_comicinfo_that_does_not_parse_is_held(world, name, named):
    exhausted(world)
    chosen = world.suwayomi.add_chapter(world.other, name)
    command(cli.chapter_use, world, chapter=1, suwayomi_chapter=chosen)
    world.run(intake)
    world.suwayomi.finish_downloads(cbz(seed="13", comicinfo=b"<ComicInfo><Number>12</Num"))
    world.run(intake)
    ((status, error),) = world.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human", "its number cannot be checked, or is another"
    assert ("ComicInfo.xml does not parse" in error) == named, "named only when the name has no number of its own"


@budget(load="db")
def test_redownload_reuses_source_search_and_fetched_chapters_within_one_run(world, monkeypatch):
    bad_download(world)
    world.download(world.manga_id, "Chapter 14", data=BAD)
    world.run(intake)  # queues same-source retry for Ch. 14 too
    world.suwayomi.finish_downloads(BAD)  # both same-source retries fail -> both fall through to Other
    searches = 0
    fetches = 0
    orig_search = world.suwayomi.search_source
    orig_fetch = world.suwayomi.fetch_manga_and_chapters

    def spy_search(source_id, query):
        nonlocal searches
        searches += 1
        return orig_search(source_id, query)

    def spy_fetch(manga_id):
        nonlocal fetches
        fetches += 1
        return orig_fetch(manga_id)

    monkeypatch.setattr(world.suwayomi, "search_source", spy_search)
    monkeypatch.setattr(world.suwayomi, "fetch_manga_and_chapters", spy_fetch)
    world.run(intake)
    assert searches == 1, "2 bad chapters of the same series reuse the cached source search in 1 run"
    assert fetches == 1, "2 bad chapters of the same series reuse the cached fetched chapters in 1 run"


@budget(load="db")
def test_redownload_updates_persisted_download_comicinfo(world, monkeypatch):
    _, path = bad_download(world)
    world.suwayomi.finish_downloads(
        cbz(seed="good-ci", comicinfo=b"<ComicInfo><Number>12</Number><Title>Replacement Title</Title></ComicInfo>")
    )
    opens = 0
    real_zip = zipfile.ZipFile

    def spy_zip(file, *args, **kwargs):
        nonlocal opens
        if str(file) == str(path):
            opens += 1
        return real_zip(file, *args, **kwargs)

    monkeypatch.setattr(zipfile, "ZipFile", spy_zip)
    world.run(intake)
    assert opens == 1, "validate.run opens the candidate CBZ once (validation, digest, and naming reuse parsed data)"
    ((stored,),) = world.rows("SELECT download_comicinfo FROM chapter WHERE id = 1")
    assert stored == {"Number": "12", "Title": "Replacement Title"}, (
        "adopted re-download persists its own ComicInfo fields on chapter"
    )


@budget(load="db")
def test_rejected_chapter_waiting_for_redownload_ignores_stale_download_comicinfo(world):
    world.download(
        world.manga_id,
        "Chapter 12",
        data=cbz(
            seed="empty", pages=0, comicinfo=b"<ComicInfo><Number>12</Number><Title>Stale Title</Title></ComicInfo>"
        ),
    )
    world.run(intake)  # discover persists Stale Title; validate rejects 0-page CBZ and queues re-download
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        series = db.one_row(conn, "SELECT * FROM series WHERE id = 1", ())
        rows, _, _, _ = chapter_names.inputs(ctx, series)
    open_row = next(r for r in rows if r.key == 1)
    assert open_row.title == "", "waiting re-download uses path.stem, never the rejected download's download_comicinfo"


@budget(load="db", seconds=2)
def test_same_source_refreshes_original_manga_when_original_chapter_id_disappeared(world):
    old_id = exhausted(world)
    del world.suwayomi.chapter_rows[old_id]
    new_id = world.suwayomi.add_chapter(world.manga_id, "Chapter 12", listed=False)
    command(cli.retry, world, chapter=1, series=None)
    world.run(intake)
    assert state(world)["same_source_done"] is True
    assert state(world)["expected"]["chapter_id"] == new_id, "refreshing the original manga recovers the new chapter id"


@budget(load="db")
def test_same_source_refresh_filters_multi_group_ties_by_scanlator(world):
    old_id, _ = world.download(world.manga_id, "Chapter 12", scanlator="AlphaScans", data=BAD)
    world.run(intake)
    world.suwayomi.chapter_rows.pop(world.other_chapters[12])
    world.suwayomi.fail_download(old_id)
    world.run(intake)
    del world.suwayomi.chapter_rows[old_id]
    world.suwayomi.add_chapter(world.manga_id, "Chapter 12", scanlator="OtherGroup", listed=False)
    want_id = world.suwayomi.add_chapter(world.manga_id, "Chapter 12", scanlator="AlphaScans", listed=False)
    command(cli.retry, world, chapter=1, series=None)
    world.run(intake)
    assert state(world)["expected"]["chapter_id"] == want_id, "multi-group tie picks the original scanlator"


@budget(load="db")
def test_same_source_refresh_falls_back_to_dominant_scanlator_when_original_gone(world):
    """When the original scanlator disappears on refresh, same-source refresh picks the dominant remaining group."""
    old_id, _ = world.download(world.manga_id, "Chapter 12", scanlator="AlphaScans", data=BAD)
    world.run(intake)
    world.suwayomi.chapter_rows.pop(world.other_chapters[12])
    world.suwayomi.fail_download(old_id)
    world.run(intake)
    del world.suwayomi.chapter_rows[old_id]
    world.suwayomi.add_chapter(world.manga_id, "Chapter 12", scanlator="MinorGroup", listed=False)
    want_id = world.suwayomi.add_chapter(world.manga_id, "Chapter 12", scanlator="DominantGroup", listed=False)
    for n in (1, 2, 3):
        world.suwayomi.add_chapter(world.manga_id, f"Chapter {n}", scanlator="DominantGroup", listed=False)
    command(cli.retry, world, chapter=1, series=None)
    world.run(intake)
    assert state(world)["expected"]["chapter_id"] == want_id, (
        "same-source refresh falls back to dominant scanlator when original scanlator is absent"
    )


@budget(load="db")
def test_cross_source_redownload_picks_dominant_scanlator_on_multi_scanlator_fallback(world):
    """Bad-download fallback picks the dominant scanlator on a multi-scanlator source instead of skipping it."""
    old_id, _ = world.download(world.manga_id, "Chapter 12", scanlator="OrigGroup", data=BAD)
    for cid in world.other_chapters.values():
        world.suwayomi.chapter_rows[cid]["scanlator"] = "DominantGroup"
    minor_id = world.suwayomi.add_chapter(world.other, "Chapter 12", scanlator="MinorGroup")
    # Put MinorGroup before DominantGroup in FakeSuwayomi's sourceOrder sorting
    world.suwayomi.chapter_rows[minor_id]["sourceOrder"] = 0
    world.run(intake)  # bad download -> queues same source
    world.suwayomi.fail_download(old_id)
    world.run(intake)  # same source fails -> picks fallback source's dominant scanlator
    assert state(world)["expected"]["chapter_id"] == world.other_chapters[12], (
        "cross-source fallback must pick the dominant scanlator on a multi-scanlator manga"
    )


@budget(load="db")
def test_same_source_refresh_source_unavailable_stays_retryable_and_fails(world):
    old_id = exhausted(world)
    del world.suwayomi.chapter_rows[old_id]
    orig_source = world.suwayomi.manga_rows[world.manga_id]["sourceId"]
    world.suwayomi.unavailable.add(orig_source)
    command(cli.retry, world, chapter=1, series=None)
    world.run(intake)
    ((status_, attempts, error),) = world.rows("SELECT status, attempts, last_error FROM chapter")
    assert (status_, attempts) == ("ready", 1), "transient same-source outage fails at 1 attempt instead of needs_human"
    assert "Src (EN)" in error
    assert state(world)["same_source_done"] is False, "same_source stays retryable after transient outage"


@budget(load="db")
def test_a_same_source_outage_with_no_numbering_reference_fails_and_stays_retryable(world):
    old_id = exhausted(world)
    for chapter_id in [i for i, r in world.suwayomi.chapter_rows.items() if r["mangaId"] == world.manga_id]:
        del world.suwayomi.chapter_rows[chapter_id]
    world.suwayomi.unavailable.add(world.suwayomi.manga_rows[world.manga_id]["sourceId"])
    command(cli.retry, world, chapter=1, series=None)
    world.run(intake)
    ((status_, attempts, error),) = world.rows("SELECT status, attempts, last_error FROM chapter")
    assert (status_, attempts) == ("ready", 1), "a source that could not answer is tried again, not left to a person"
    assert "Src (EN)" in error, error
    assert old_id not in world.suwayomi.chapter_rows


@budget(load="db")
def test_same_source_refresh_skips_uninstalled_source_cleanly(world, monkeypatch):
    old_id = exhausted(world)
    del world.suwayomi.chapter_rows[old_id]
    world.suwayomi.manga_rows[world.manga_id]["sourceId"] = "999999"
    fallback_id = world.suwayomi.add_chapter(world.other, "Ch. 12")
    command(cli.retry, world, chapter=1, series=None)
    fetched: list[int] = []
    real_fetch = world.suwayomi.fetch_manga_and_chapters

    def spy_fetch(manga_id):
        fetched.append(manga_id)
        return real_fetch(manga_id)

    monkeypatch.setattr(world.suwayomi, "fetch_manga_and_chapters", spy_fetch)
    world.run(intake)
    assert world.manga_id not in fetched, "uninstalled source is never refreshed"
    assert state(world)["same_source_done"] is True
    assert state(world)["expected"]["chapter_id"] == fallback_id, "falls through to ranked fallback source"


@budget(load="db")
def test_fallback_search_uses_alt_name_and_fetched_synonyms_capped_at_4_queries(world, monkeypatch):
    bad_download(world)
    world.suwayomi.manga_rows[world.other]["title"] = "Only I Level Up"
    world.rows(
        """UPDATE series SET alt_name = 'Only I Level Up', localized_name = 'Ore Dake Level Up',
            original_name = '나 혼자만 레벨업', comicinfo_series = 'Solo Leveling Official'
        WHERE id = 1 RETURNING id"""
    )
    world.rows(
        """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
        VALUES (1, 'anilist', 'media', %s, 'h', '2026-01-01T00:00:00+00:00')
        ON CONFLICT (series_id, source, kind) DO UPDATE SET payload = EXCLUDED.payload
        RETURNING series_id""",
        json.dumps({"id": 105398, "title": {"english": "I Level Up Alone", "romaji": "Ore Dake"}}),
    )
    queries: list[str] = []
    real_search = world.suwayomi.search_source

    def spy_search(source_id, query):
        queries.append(query)
        return real_search(source_id, query)

    monkeypatch.setattr(world.suwayomi, "search_source", spy_search)
    world.suwayomi.finish_downloads(BAD)
    world.run(intake)
    assert len(queries) == redownload.MAX_SEARCH_NAMES, "search queries are capped to prevent scraper explosion"
    assert "나 혼자만 레벨업" not in queries, "non-Latin original_name does not displace Latin titles in top 4 queries"
    assert "Only I Level Up" in queries
    assert state(world)["expected"]["chapter_id"] == world.other_chapters[12]


@budget(load="db")
@pytest.mark.parametrize(
    ("source", "kind", "payload", "expected_title"),
    [
        (
            "mangabaka",
            "series",
            {"id": 5, "secondary_titles": {"unknown": [{"title": "MB Alt Title"}]}},
            "MB Alt Title",
        ),
        (
            "anilist",
            "media",
            {"id": 105398, "title": {"english": "AL English Title", "romaji": None}},
            "AL English Title",
        ),
        (
            "mangadex",
            "manga",
            {"id": "uuid", "attributes": {"title": {"en": "MD English Title"}}},
            "MD English Title",
        ),
        (
            "mangaupdates",
            "series",
            {"title": "MU Main Title"},
            "MU Main Title",
        ),
    ],
    ids=["mangabaka", "anilist", "mangadex", "mangaupdates"],
)
def test_fallback_search_matches_fetched_titles_from_each_source(world, source, kind, payload, expected_title):
    bad_download(world)
    world.suwayomi.manga_rows[world.other]["title"] = expected_title
    world.rows(
        """UPDATE series SET alt_name = NULL, localized_name = NULL, original_name = NULL, comicinfo_series = NULL
        WHERE id = 1 RETURNING id"""
    )
    world.rows("DELETE FROM fetched WHERE series_id = 1 RETURNING series_id")
    world.rows(
        """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
        VALUES (1, %s, %s, %s, 'h', '2026-01-01T00:00:00+00:00') RETURNING series_id""",
        source,
        kind,
        json.dumps(payload),
    )
    world.suwayomi.finish_downloads(BAD)
    world.run(intake)
    assert state(world)["expected"]["chapter_id"] == world.other_chapters[12], (
        f"fallback search queries and matches {source} fetched title"
    )


@budget(load="db")
@pytest.mark.parametrize("both_match", [False, True], ids=["unique-neighbour-match", "ambiguous-both-match"])
def test_exact_title_ties_are_disambiguated_by_chapter_neighbours(world, both_match):
    second_hit = world.suwayomi.add_manga("SOLO LEVELING", world.other_source, in_library=False)
    if both_match:
        for n in range(1, 21):
            world.suwayomi.add_chapter(second_hit, f"Ch. {n}")
    else:
        for n in range(100, 120):
            world.suwayomi.add_chapter(second_hit, f"Ch. {n}")
    bad_download(world)
    world.suwayomi.finish_downloads(BAD)
    world.run(intake)
    if both_match:
        assert chapter(world)[:2] == ("validate", "needs_human"), "2 tied hits matching neighbours stays ambiguous"
    else:
        assert state(world)["expected"]["chapter_id"] == world.other_chapters[12], (
            "1 tied hit matching chapter neighbours wins disambiguation"
        )


@budget(load="db")
def test_missing_original_chapter_falls_back_to_suwayomi_manga_and_reference_manga(world):
    """M20: when suwayomi_chapter_id disappeared before first validate, new_state/pick still find fallback source."""
    orig_cid, _ = world.download(world.manga_id, "Chapter 12", data=BAD)
    # Remove the original chapter from Suwayomi before validate runs
    del world.suwayomi.chapter_rows[orig_cid]
    world.run(intake)
    # Should have resolved manga_id / reference_manga and queued from world.other instead of exhausting with ours=[]
    assert state(world)["expected"]["chapter_id"] == world.other_chapters[12]


@budget(load="pure")
def test_pick_manga_ignores_symbol_only_known_names_and_empty_known_list():
    """M24: symbol-only known names do not match empty-key hits, and empty known returns None."""
    hits: list[suwayomi_replies.Manga] = [
        {
            "id": 1,
            "title": "!!!",
            "status": "ONGOING",
            "url": "/m/1",
            "description": None,
            "inLibrary": False,
            "sourceId": "1",
            "source": None,
            "trackRecords": {"nodes": []},
        }
    ]
    assert redownload.pick_manga(hits, ["\uff01\uff1f"]) is None
    assert redownload.pick_manga(hits, []) is None


@budget(load="db")
def test_held_elsewhere_checks_expected_chapter_id_chosen_and_remove(world):
    """Minor #15: held_elsewhere matches expected.chapter_id, chosen, and remove entries on other open chapters."""
    bad_download(world)
    ((sid,),) = world.rows("SELECT id FROM series")
    with WorldConn(world) as conn:
        ((other_cid,),) = conn.execute(
            """INSERT INTO chapter (series_id, kind, identity, number, stage, status, waiting_on, download_path,
                redownload, discovered_at, updated_at)
            VALUES (%s, 'download', '["",null,null,99,""]', 99, 'validate', 'waiting', 'suwayomi_download',
                'downloads/Src/S/Ch.99.cbz', %s, '2026-01-01', '2026-01-01') RETURNING id""",
            (
                sid,
                json.dumps(
                    {
                        "expected": {"chapter_id": 5001, "path": "downloads/Other/S/Ch.5001.cbz"},
                        "chosen": 5002,
                        "remove": [{"chapter_id": 5003, "path": "downloads/Other/S/Ch.5003.cbz", "dequeue": False}],
                    }
                ),
            ),
        ).fetchall()
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "intake")
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id <> %s LIMIT 1", (other_cid,))
        for target_cid, target_path in (
            (5001, "downloads/Unrelated/a.cbz"),
            (5002, "downloads/Unrelated/b.cbz"),
            (5003, "downloads/Unrelated/c.cbz"),
            (9999, "downloads/Other/S/Ch.5003.cbz"),
        ):
            t: workflow.Target = {
                "source": "Other",
                "manga_id": 1,
                "chapter_id": target_cid,
                "path": target_path,
                "url": None,
            }
            assert redownload.held_elsewhere(ctx, ch, t) is True, f"should detect {t}"
        unrelated: workflow.Target = {
            "source": "Other",
            "manga_id": 1,
            "chapter_id": 9999,
            "path": "downloads/Unrelated/free.cbz",
            "url": None,
        }
        assert redownload.held_elsewhere(ctx, ch, unrelated) is False, "unrelated target is not held elsewhere"
        other_ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (other_cid,))
        own: workflow.Target = {
            "source": "Other",
            "manga_id": 1,
            "chapter_id": 5001,
            "path": "downloads/Other/S/Ch.5001.cbz",
            "url": None,
        }
        assert redownload.held_elsewhere(ctx, other_ch, own) is False, "a chapter does not hold itself"


@budget(load="db")
def test_pick_from_hit_reads_stored_chapters_for_in_library_completed_manga(world, monkeypatch):
    """Minor #15: redownload.pick calls chapters() instead of fetch_manga_and_chapters() for in-library COMPLETED."""
    bad_download(world)
    world.suwayomi.manga_rows[world.other]["inLibrary"] = True
    world.suwayomi.manga_rows[world.other]["status"] = "COMPLETED"
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "intake")
        ch = db.one_row(conn, "SELECT * FROM chapter LIMIT 1")
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (ch["series_id"],))
        st = workflow.read_redownload(ch["redownload"])
        assert st is not None
        assert "original" in st
        called: list[int] = []
        orig_chapters = ctx.suwayomi.chapters

        def spy_chapters(manga_id):
            called.append(manga_id)
            return orig_chapters(manga_id)

        def fail_fetch(_manga_id):
            msg = "fetch_manga_and_chapters should not be called for in-library COMPLETED manga"
            raise AssertionError(msg)

        monkeypatch.setattr(ctx.suwayomi, "chapters", spy_chapters)
        monkeypatch.setattr(ctx.suwayomi, "fetch_manga_and_chapters", fail_fetch)
        picked = redownload.pick(ctx, ch, series, st)
        assert isinstance(picked, dict)
        assert picked["chapter_id"] == world.other_chapters[12]
        assert world.other in called
        assert world.other not in ctx.suwayomi_cache.fetched_chapters, (
            "a stored list is never taken for a fresh fetch, which a same-source refresh reads"
        )


@budget(load="pure")
def test_download_volume_accepts_unnumbered_download(tmp_path):
    """Minor #15: chapter_names.download_volume reads volume from an unnumbered download's ComicInfo."""
    cfg = config.load(None)
    cfg["paths"]["downloads"] = str(tmp_path)
    p = tmp_path / "Src" / "S" / "Oneshot.cbz"
    p.parent.mkdir(parents=True)
    p.write_bytes(cbz())
    stored = config.to_stored(cfg, p)
    assert chapter_names.download_volume(cfg, stored, fields={"Volume": "3"}) == 3


@budget(load="db")
def test_chapter_drop_takes_a_download_at_convert_when_nothing_is_staged(world):
    """A plain download held needs_human at convert with no staged file is droppable and clears its junk_scan."""
    _, path = world.download(world.manga_id, "Chapter 12", data=cbz())
    world.run(intake)
    with WorldConn(world) as conn:
        ch_row = db.one_row(conn, "SELECT series_id, content_digest FROM chapter WHERE id = 1")
        sid, digest = ch_row["series_id"], ch_row["content_digest"]
        conn.execute(
            "UPDATE chapter SET stage = 'convert', status = 'needs_human', last_error = 'drops every page' WHERE id = 1"
        )
        conn.execute(
            "INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at)"
            ' VALUES (1, %s, %s, \'{"layout": "strip", "marks": [], "short": []}\', %s)',
            (sid, digest, db.now(conn)),
        )
    command(cli.chapter_drop, world, chapter=1)
    assert not path.exists(), "download is moved out of downloads"
    assert retained(world, path).exists(), "download is kept in retention"
    assert world.rows("SELECT status, last_error FROM chapter WHERE id = 1") == [("done", "dropped by a person")]
    assert world.rows("SELECT outcome FROM handled_chapter WHERE outcome = 'dropped'") == [("dropped",)]
    assert world.rows("SELECT count(*) FROM junk_scan WHERE chapter_id = 1") == [(0,)], (
        "chapter drop deletes the chapter's junk_scan row"
    )


@budget(load="db")
def test_chapter_drop_refuses_a_download_at_convert_with_a_staged_file(world):
    """A plain download held needs_human at convert with a staged file already set is refused by chapter drop."""
    _, path = world.download(world.manga_id, "Chapter 12", data=cbz())
    world.run(intake)
    staged = config.abs_path(world.cfg["paths"]["staging"]) / "abc-1-1.cbz"
    staged.write_bytes(b"staged")
    with WorldConn(world) as conn:
        conn.execute(
            "UPDATE chapter SET stage = 'convert', status = 'needs_human', staged_path = %s, last_error = 'err'"
            " WHERE id = 1",
            (config.to_stored(world.cfg, staged),),
        )
    with pytest.raises(workflow.Refused, match="staged"):
        command(cli.chapter_drop, world, chapter=1)
    assert path.exists(), "refused drop keeps the download"
    assert staged.exists(), "refused drop keeps the staged file"
    assert world.rows("SELECT status FROM chapter WHERE id = 1") == [("needs_human",)]


@budget(load="db")
def test_chapter_drop_rechecks_staged_path_inside_its_transaction(world, monkeypatch):
    """A chapter given a staged file between droppable() and drop_chapter() is not dropped and keeps its files."""
    _, path = world.download(world.manga_id, "Chapter 12", data=cbz())
    world.run(intake)
    with WorldConn(world) as conn:
        conn.execute(
            "UPDATE chapter SET stage = 'convert', status = 'needs_human', last_error = 'drops every page' WHERE id = 1"
        )
    staged = config.abs_path(world.cfg["paths"]["staging"]) / "race-1-1.cbz"
    real_droppable = workflow.droppable
    raced = False

    def racing_droppable(conn, chapter_id):
        nonlocal raced
        row = real_droppable(conn, chapter_id)
        if not raced:
            raced = True
            staged.write_bytes(b"staged by racing worker")
            with closing(db.connect(world.cfg)) as other, db.transaction(other):
                other.execute(
                    "UPDATE chapter SET staged_path = %s WHERE id = %s",
                    (config.to_stored(world.cfg, staged), chapter_id),
                )
        return row

    monkeypatch.setattr(workflow, "droppable", racing_droppable)
    with pytest.raises(workflow.Refused, match="staged"):
        command(cli.chapter_drop, world, chapter=1)
    assert path.exists(), "download is not moved when the drop re-check refuses"
    assert staged.exists(), "staged file is not unlinked when the drop re-check refuses"
    assert world.rows("SELECT status FROM chapter WHERE id = 1") == [("needs_human",)]
    assert world.rows("SELECT count(*) FROM handled_chapter WHERE outcome = 'dropped'") == [(0,)]


@budget(load="db")
def test_chapter_drop_rechecks_pending_redownload_inside_its_transaction(world, monkeypatch):
    """A chapter that gains pending re-download work between droppable() and drop_chapter() is not dropped."""
    _, path = world.download(world.manga_id, "Chapter 12", data=_cbz_with(b"\x00 unknown format"))
    world.run(intake)
    real_droppable = workflow.droppable
    raced = False

    def racing_droppable(conn, chapter_id):
        nonlocal raced
        row = real_droppable(conn, chapter_id)
        if not raced:
            raced = True
            pending = json.dumps(
                {
                    "defect": "bad",
                    "original": {"source": None, "manga_id": None, "chapter_id": None},
                    "rejected": [],
                    "tried": [],
                    "same_source_done": False,
                    "expected": None,
                    "chosen": None,
                    "remove": [{"path": "downloads/x.cbz", "chapter_id": None, "dequeue": False}],
                }
            )
            with closing(db.connect(world.cfg)) as other, db.transaction(other):
                other.execute("UPDATE chapter SET redownload = %s WHERE id = %s", (pending, chapter_id))
        return row

    monkeypatch.setattr(workflow, "droppable", racing_droppable)
    with pytest.raises(workflow.Refused, match="outstanding"):
        command(cli.chapter_drop, world, chapter=1)
    assert path.exists(), "download is not moved when the re-check finds pending re-download work"
    assert world.rows("SELECT status FROM chapter WHERE id = 1") == [("needs_human",)]
    assert world.rows("SELECT count(*) FROM handled_chapter WHERE outcome = 'dropped'") == [(0,)]
