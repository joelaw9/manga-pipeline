"""clients.suwayomi (SPEC "Services").

GraphQL errors, paging, the reads, the writes' requests, the source-call rules and the download file names. Replies
under tests/fixtures_api were recorded from a real Suwayomi v2.4.2366 by reads only; the replies of the calls that
write are written by hand from its schema. The page list (`suwayomi_chapter_pages.json`) is the reader API's reply for a
chapter of a manga outside the library; that chapter's first page GET answered HTTP 200, image/avif.
"""

import copy
import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from manga_pipeline.clients import http, suwayomi
from manga_pipeline.errors import Unreachable

from tests import base_cfg
from tests.builders import present
from tests.fakes.http import CannedService, Clock, Each, Reply, Transport, http_error
from tests.timing import budget

FIXTURES = Path(__file__).with_name("fixtures_api")
GRAPHQL = "/api/graphql"
PATH_ERROR = {"errors": [{"message": "No route to host", "path": ["fetchSourceManga"]}], "data": None}
PING = {"data": {"mangas": {"totalCount": 758}}}  # the ping reads the library size
MANGA = {"id": 9, "title": "T", "status": "ONGOING", "url": "/t", "inLibrary": False, "sourceId": "7", "source": None}
QUEUED_1 = {"state": "QUEUED", "tries": 0, "progress": 0.0, "position": 0, "chapter": {"id": 1, "mangaId": 9}}
CHAPTER = {"id": 90, "mangaId": 9, "name": "Ch.1", "scanlator": None, "chapterNumber": 1.0, "sourceOrder": 1}


def recorded(name):
    return json.loads((FIXTURES / f"suwayomi_{name}.json").read_text(encoding="utf-8"))


def client(*answers):
    """Return a client answered by `answers`, 1 per request in order."""
    service = CannedService("suwayomi", {GRAPHQL: Each(answers)})
    return suwayomi.Suwayomi("http://suwayomi.invalid/", service), service


def scripted_500s(monkeypatch, count):
    """Answer the next `count` requests with HTTP 500; return the Transport."""
    transport = Transport(*[http_error(500) for _ in range(count)])
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport)
    return transport


def sent_query(service, index=-1):
    method, path, body = service.sent[index]
    assert (method, path) == ("POST", GRAPHQL)
    return body["query"], body["variables"]


# --- GraphQL


@budget(load="pure")
def test_graphql_returns_the_data():
    s, service = client({"data": {"a": 1}})
    assert s.graphql("{ a }", json.loads, {"x": 2}) == {"a": 1}
    assert service.sent == [("POST", GRAPHQL, {"query": "{ a }", "variables": {"x": 2}})]


@budget(load="fs")
@pytest.mark.parametrize("name", ["error_validation", "error_syntax", "error_execution"])
def test_a_reply_with_errors_is_a_failure_though_its_status_is_200(name):
    s, _ = client(recorded(name))
    with pytest.raises(suwayomi.GraphQLError) as e:
        s.graphql("{ anything }", json.loads)
    assert e.value.errors == recorded(name)["errors"], "SPEC 'Services': HTTP 200 with errors is a failure"
    assert recorded(name)["errors"][0]["message"] in str(e.value)


@budget(load="pure")
def test_a_timed_out_query_is_sent_again(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    transport = Transport(TimeoutError("timed out"), Reply({"data": {"mangas": {"totalCount": 758}}}))
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport)
    assert suwayomi.Suwayomi("http://suwayomi.invalid").library_size() == 758, "SPEC 'Services': a timeout is retried"
    assert len(transport.requests) == 2
    assert clock.sleeps == [10], "SPEC 'Services': Suwayomi's own calls wait 10, 20, 60, 180, 300 s"
    assert transport.requests[0].full_url == "http://suwayomi.invalid/api/graphql"


@budget(load="pure")
def test_an_unreachable_suwayomi_is_passed_on():
    s, _ = client(Unreachable("suwayomi", "HTTP 503"))
    with pytest.raises(Unreachable, match="HTTP 503"):
        s.sources()


# --- reads


@budget(load="fs")
def test_library_size():
    s, _ = client(recorded("library_size"))
    assert s.library_size() == 758


@budget(load="fs")
def test_library_manga_follows_pages_until_the_last(monkeypatch):
    monkeypatch.setattr(suwayomi, "PAGE_SIZE", 3)
    last = copy.deepcopy(recorded("library_page_2"))
    last["data"]["mangas"]["pageInfo"]["hasNextPage"] = False
    s, service = client(recorded("library_page_1"), last)
    got = list(s.library_manga())
    assert [m["id"] for m in got] == [23, 31093, 31094, 31148, 31149, 31151], "SPEC 'Services': read page by page"
    assert present(got[0]["source"])["displayName"] == "MangaDex (EN)"
    assert got[0]["title"].startswith("I, Who Have")
    assert [sent_query(service, i)[1] for i in (0, 1)] == [{"first": 3, "after": 0}, {"first": 3, "after": 31094}]
    query = sent_query(service)[0]
    assert "inLibrary: true" in query
    assert "order: [{by: ID}]" in query
    assert "id: {greaterThan: $after}" in query


@budget(load="fs")
def test_library_manga_asks_for_the_next_page_only_when_it_is_read():
    s, service = client(recorded("library_page_1"))
    assert next(s.library_manga())["id"] == 23
    assert len(service.sent) == 1


@budget(load="pure")
def test_library_manga_of_an_empty_library_is_empty():
    s, _ = client({"data": {"mangas": {"nodes": [], "pageInfo": {"hasNextPage": False}}}})
    assert list(s.library_manga()) == []


@budget(load="fs")
def test_manga_by_id():
    s, service = client(recorded("manga"))
    assert present(s.manga(23))["title"].startswith("I, Who Have")
    assert sent_query(service)[1] == {"id": 23}


@budget(load="fs")
def test_manga_suwayomi_does_not_hold_is_none():
    s, _ = client(recorded("manga_absent"))
    assert s.manga(999999999) is None, "SPEC 'Services': an absent manga is not an error"


@budget(load="fs")
def test_chapters_of_a_manga():
    s, service = client(recorded("chapters"))
    got = s.chapters(23)
    assert [(c["id"], c["name"], c["scanlator"], c["isDownloaded"]) for c in got[:2]] == [
        (788, "Ch.0 - Fading Strength", "Uploaded by RedRhetoric", True),
        (787, "Ch.0", "FireScans", True),
    ]
    assert set(got[0]) == set(suwayomi.CHAPTER.split()), "every field asked for is in the reply"
    query, variables = sent_query(service)
    assert variables == {"id": 23}
    assert "mangaId: $id" in query


@budget(load="fs")
def test_download_queue():
    s, _ = client(recorded("download_queue"))
    got = s.download_queue()
    assert got["state"] == "STOPPED"
    assert got["queue"][0] == {
        "state": "ERROR",
        "tries": 3,
        "progress": 0.0,
        "position": 0,
        "chapter": {"id": 541053, "mangaId": 106422},
    }


@budget(load="fs")
def test_sources():
    s, _ = client(recorded("sources"))
    assert s.sources()[0] == {
        "id": "0",
        "name": "Local source",
        "lang": "localsourcelang",
        "displayName": "Local source",
    }


# --- writes (replies written by hand from the schema; not run against a real server)


@budget(load="pure")
def test_enqueue_sends_the_chapter_ids():
    s, service = client({"data": {"enqueueChapterDownloads": {"downloadStatus": {"state": "STOPPED"}}}})
    s.enqueue((5, 6))
    query, variables = sent_query(service)
    assert variables == {"ids": [5, 6]}
    assert "enqueueChapterDownloads(input: {ids: $ids})" in query


@budget(load="pure")
def test_delete_downloaded_sends_the_chapter_ids():
    s, service = client({"data": {"deleteDownloadedChapters": {"chapters": [{"id": 5}]}}})
    s.delete_downloaded([5])
    query, variables = sent_query(service)
    assert variables == {"ids": [5]}
    assert "deleteDownloadedChapters(input: {ids: $ids})" in query


@budget(load="pure")
def test_start_downloader():
    s, service = client({"data": {"startDownloader": {"downloadStatus": {"state": "STARTED"}}}})
    s.start_downloader()
    assert "startDownloader(input: {})" in sent_query(service)[0]


@budget(load="pure")
def test_dequeue_sends_only_the_queued_chapter_ids():
    entry = {"state": "ERROR", "tries": 3, "progress": 0.0, "position": 0, "chapter": {"id": 5, "mangaId": 9}}
    s, service = client(
        {"data": {"downloadStatus": {"state": "STOPPED", "queue": [entry]}}},
        {"data": {"dequeueChapterDownloads": {"downloadStatus": {"state": "STOPPED"}}}},
    )
    s.dequeue([5, 6])
    query, variables = sent_query(service)
    assert variables == {"ids": [5]}, "a chapter not in the queue is not sent: Suwayomi would time out waiting on it"
    assert "dequeueChapterDownloads(input: {ids: $ids})" in query


@budget(load="pure")
def test_dequeue_of_chapters_not_queued_sends_no_mutation():
    s, service = client(
        {"data": {"downloadStatus": {"state": "STARTED", "queue": []}}},
        {"data": {"downloadStatus": {"state": "STARTED", "queue": []}}},
    )
    s.download_queue()
    s.dequeue([5])
    assert len(service.sent) == 2, "the queue is read afresh, not from the cache"
    assert "dequeueChapterDownloads" not in sent_query(service)[0], "nothing queued: no dequeue is sent"


@budget(load="pure")
def test_chapter_by_id_and_an_absent_one():
    s, service = client({"data": {"chapters": {"nodes": [CHAPTER]}}}, {"data": {"chapters": {"nodes": []}}})
    assert s.chapter(90) == CHAPTER, "a chapter is read by its id"
    assert sent_query(service)[1] == {"id": 90}
    assert s.chapter(91) is None, "an id Suwayomi does not hold reads as None"


@budget(load="pure")
@pytest.mark.parametrize("in_library", [True, False])
def test_set_in_library_sends_the_flag(in_library):
    s, service = client({"data": {"updateManga": {"manga": {"id": 9}}}})  # its shape, from introspection
    s.set_in_library(9, in_library=in_library)
    query, variables = sent_query(service)
    assert variables == {"id": 9, "in": in_library}
    assert "updateManga(input: {id: $id, patch: {inLibrary: $in}})" in query


@budget(load="pure")
def test_a_write_that_fails_is_a_failure():
    s, _ = client({"errors": [{"message": "boom", "path": ["enqueueChapterDownloads"]}], "data": None})
    with pytest.raises(suwayomi.GraphQLError, match="boom"):
        s.enqueue([5])


# --- calls that reach a download source


@budget(load="pure")
def test_search_source_returns_its_hits_without_retrying_a_timeout():
    s, service = client({"data": {"fetchSourceManga": {"mangas": [MANGA]}}})
    assert s.search_source("7", "T") == [MANGA]
    query, variables = sent_query(service)
    assert variables == {"source": "7", "query": "T"}
    assert "type: SEARCH, page: 1" in query
    assert service.options == [(suwayomi.SOURCE_TIMEOUT, False)], "SPEC 'Services': its timeout is not retried"


@budget(load="pure")
def test_fetch_manga_and_chapters_returns_both():
    s, service = client({"data": {"fetchMangaAndChapters": {"manga": MANGA, "chapters": [CHAPTER]}}})
    assert s.fetch_manga_and_chapters(9) == {"manga": MANGA, "chapters": [CHAPTER]}
    query, variables = sent_query(service)
    assert variables == {"id": 9}
    assert "fetchManga: false, fetchChapters: true" in query
    assert service.options == [(suwayomi.SOURCE_TIMEOUT, False)]


@budget(load="fs")
def test_chapter_pages_returns_the_page_paths_the_reader_serves():
    s, service = client(recorded("chapter_pages"))  # a chapter of a manga outside the library
    got = s.chapter_pages(814439)
    assert len(got) == 14
    assert got[0] == "/api/v1/manga/131755/chapter/77/page/0", "paths below the base URL, in reading order"
    query, variables = sent_query(service)
    assert variables == {"id": 814439}
    assert "fetchChapterPages(input: {chapterId: $id})" in query
    assert service.options == [(suwayomi.SOURCE_TIMEOUT, False)], "SPEC 'Services': its timeout is not retried"


@budget(load="pure")
@pytest.mark.parametrize(
    "reply",
    [
        {"data": {"fetchChapterPages": {"pages": "/api/v1/manga/1/chapter/1/page/0"}}},
        {"data": {"fetchChapterPages": {"pages": ["http://elsewhere.invalid/page/0"]}}},
        {"data": {"fetchChapterPages": None}},
        {"data": None},
        [],
    ],
    ids=["not-a-list", "not-a-path", "no-call", "no-data", "not-an-object"],
)
def test_a_page_list_reply_of_another_shape_is_refused(reply):
    s, _ = client(reply)
    with pytest.raises(suwayomi.replies.ReplyShapeError, match="no list of page paths"):
        s.chapter_pages(1)


@budget(load="pure")
def test_page_returns_the_bytes_of_its_path_on_the_base_url():
    service = CannedService("suwayomi", {"/api/v1/manga/9/chapter/3/page/0": b"page bytes"})
    s = suwayomi.Suwayomi("http://suwayomi.invalid/", service)
    assert s.page("/api/v1/manga/9/chapter/3/page/0") == b"page bytes"
    assert service.sent == [("GET", "/api/v1/manga/9/chapter/3/page/0", None)]
    assert service.options == [(suwayomi.SOURCE_TIMEOUT, False)], "SPEC 'Services': its timeout is not retried"
    with pytest.raises(ValueError, match="a path below the base URL"):
        s.page("http://elsewhere.invalid/page/0")


@budget(load="pure")
def test_a_page_the_source_cannot_serve_means_the_source_is_unavailable():
    error = http.HttpError(500, "http://suwayomi.invalid/api/v1/manga/9/chapter/3/page/0", b"No route to host")
    s = suwayomi.Suwayomi("http://suwayomi.invalid", CannedService("suwayomi", {"/api/v1/": error}))
    with pytest.raises(suwayomi.SourceUnavailableError, match="No route to host"):
        s.page("/api/v1/manga/9/chapter/3/page/0")
    missing = http.HttpError(404, "http://suwayomi.invalid/api/v1/manga/9/chapter/3/page/9", b"")
    s = suwayomi.Suwayomi("http://suwayomi.invalid", CannedService("suwayomi", {"/api/v1/": missing}))
    with pytest.raises(http.HttpError, match="HTTP 404"):
        s.page("/api/v1/manga/9/chapter/3/page/9")


@budget(load="pure")
def test_a_page_that_times_out_while_suwayomi_answers_means_the_source_is_unavailable():
    timeout = http.HttpTimeoutError("GET timed out after 120 s")
    service = CannedService("suwayomi", {"/api/v1/": timeout, GRAPHQL: PING})
    with pytest.raises(suwayomi.SourceUnavailableError, match="timed out"):
        suwayomi.Suwayomi("http://suwayomi.invalid", service).page("/api/v1/manga/9/chapter/3/page/0")
    assert "totalCount" in sent_query(service)[0], "SPEC 'Services': Suwayomi is asked a query reading its database"


@budget(load="pure")
@pytest.mark.parametrize(
    "call",
    [lambda s: s.search_source("7", "T"), lambda s: s.fetch_manga_and_chapters(9), lambda s: s.chapter_pages(90)],
)
def test_an_error_raised_while_the_query_ran_means_the_source_is_unavailable(call):
    s, _ = client(PATH_ERROR)
    with pytest.raises(suwayomi.SourceUnavailableError, match="No route to host"):
        call(s)


@budget(load="fs")
@pytest.mark.parametrize(
    "call",
    [lambda s: s.search_source("7", "T"), lambda s: s.fetch_manga_and_chapters(9), lambda s: s.chapter_pages(90)],
)
@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("error_http_status", "HTTP error 404"),  # recorded 2026-12-12: a MangaK manga whose site page is gone
        ("error_no_chapters", "No chapters found"),  # recorded 2026-12-12: a Kagane manga listing no chapter
    ],
)
def test_a_path_less_error_of_a_query_that_ran_means_the_source_is_unavailable(call, name, message):
    s, _ = client(recorded(name))
    with pytest.raises(suwayomi.SourceUnavailableError, match=message):
        call(s)


@budget(load="pure")
def test_a_path_less_error_with_null_data_is_a_failure():
    s, _ = client({"errors": [{"message": "HTTP error 404"}], "data": None})
    with pytest.raises(suwayomi.GraphQLError):
        s.search_source("7", "T")


@budget(load="fs")
@pytest.mark.parametrize("name", ["error_validation", "error_syntax"])
def test_a_wrong_query_to_a_source_call_is_a_failure(name):
    s, _ = client(recorded(name))
    with pytest.raises(suwayomi.GraphQLError):
        s.search_source("7", "T")


@budget(load="pure")
def test_errors_with_and_without_a_path_are_a_failure():
    s, _ = client({"errors": [{"message": "a", "path": ["x"]}, {"message": "b"}], "data": None})
    with pytest.raises(suwayomi.GraphQLError):
        s.search_source("7", "T")


@budget(load="pure")
def test_a_source_call_that_times_out_while_suwayomi_answers_means_the_source_is_unavailable():
    s, service = client(http.HttpTimeoutError("POST http://suwayomi.invalid/api/graphql timed out after 120 s"), PING)
    with pytest.raises(suwayomi.SourceUnavailableError, match="timed out"):
        s.search_source("7", "T")
    assert "totalCount" in sent_query(service)[0], "SPEC 'Services': Suwayomi is asked a query reading its database"
    assert service.options[-1] == (60, True), "the ping uses the default timeout"
    assert service.waits[-1] == (0,), "the ping is sent once more at once (waits=(0,))"


@budget(load="pure")
def test_a_source_call_that_times_out_while_suwayomi_does_not_answer_is_unreachable():
    s, _ = client(http.HttpTimeoutError("timed out"), Unreachable("suwayomi", "timed out after 60 s"))
    with pytest.raises(Unreachable) as e:
        s.fetch_manga_and_chapters(9)
    assert e.value.service == "suwayomi"


@budget(load="pure")
@pytest.mark.parametrize(
    "ping",
    [
        {"errors": [{"message": "Connection is not available, request timed out after 45000ms", "path": ["mangas"]}]},
        http.HttpError(500, "http://suwayomi.invalid/api/graphql", b"Internal Server Error"),
    ],
)
def test_a_source_call_that_times_out_while_the_ping_fails_is_unreachable(ping):
    s, service = client(http.HttpTimeoutError("timed out"), ping)
    with pytest.raises(Unreachable) as e:
        s.chapter_pages(90)
    assert e.value.service == "suwayomi", "SPEC 'Services': a ping answered with an error is Suwayomi unreachable"
    with pytest.raises(Unreachable):
        s.library_size()
    assert len(service.sent) == 2, "Suwayomi found unreachable is asked nothing more in the run"


@budget(load="pure")
def test_suwayomi_waits_through_a_starved_pool_then_is_unreachable(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    monkeypatch.setattr(http.urllib3.PoolManager, "request", Transport(*[TimeoutError("timed out")] * 6))
    with pytest.raises(Unreachable):
        suwayomi.Suwayomi("http://suwayomi.invalid").library_size()
    assert clock.sleeps == [10, 20, 60, 180, 300], "SPEC 'Services': Suwayomi's own calls wait 9.5 minutes"


@budget(load="pure")
def test_a_source_call_keeps_the_ordinary_waits(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    urlopen = scripted_500s(monkeypatch, 5)
    with pytest.raises(suwayomi.SourceUnavailableError):
        suwayomi.Suwayomi("http://suwayomi.invalid").page("/api/v1/manga/9/chapter/3/page/0")
    assert len(urlopen.requests) == 5
    assert clock.sleeps == list(http.WAITS), "SPEC 'Services': a call reaching a source keeps the 4 waits"


@budget(load="pure")
def test_a_thumbnail_is_sent_once_more_at_once(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    urlopen = scripted_500s(monkeypatch, 2)
    assert suwayomi.Suwayomi("http://suwayomi.invalid").thumbnail(9) is None, "a 500 thumbnail is none"
    assert len(urlopen.requests) == 2, "a thumbnail is sent once more on a failure"
    assert clock.sleeps == [0], "the 2nd send does not wait"


@budget(load="pure")
@pytest.mark.parametrize("call", ["ping", "thumbnail"])
def test_a_send_once_call_survives_a_stale_keep_alive_socket(monkeypatch, call):
    """SPEC "Services": a socket the server closed fails at once; the 2nd send opens a fresh one."""
    monkeypatch.setattr(http, "time", Clock())
    stale = http.urllib3.exceptions.ProtocolError("Connection aborted.", ConnectionResetError(104, "reset"))
    transport = Transport(stale, Reply(PING if call == "ping" else b"image"))
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport)
    s = suwayomi.Suwayomi("http://suwayomi.invalid")
    if call == "ping":
        s.ping()
    else:
        assert s.thumbnail(9) == b"image", "the 2nd send's image"
    assert len(transport.requests) == 2, "sent once more"


@budget(load="pure")
def test_deleting_downloads_clears_the_chapter_cache():
    s, service = client(
        {"data": {"chapters": {"nodes": [CHAPTER]}}},
        {"data": {"deleteDownloadedChapters": {"chapters": []}}},
        {"data": {"chapters": {"nodes": [CHAPTER]}}},
    )
    s.chapters(MANGA["id"])
    s.delete_downloaded([CHAPTER["id"]])
    s.chapters(MANGA["id"])
    assert len(service.sent) == 3, "a delete changes chapters' downloaded flags: the list is read again"


@budget(load="pure")
def test_from_config_reads_the_url():
    assert suwayomi.from_config(base_cfg()).base == "http://suwayomi.invalid"


# --- download file names


@budget(load="pure")
@pytest.mark.parametrize(
    ("name", "want"),
    [
        (" .a:b*c?d<e>f|g\\h/i. ", "a_b_c_d_e_f_g_h_i"),
        (" ...   . ", "(invalid)"),
        ("", "(invalid)"),
        ("a" * 300, "a" * 240),
        ("a你" * 128, "a你" * 60),
        ('He said "hi"\x7f\x00\x1f', "He said _hi____"),
        ("Re:Zero", "Re_Zero"),
        ("name. ", "name"),
        ("a . b", "a . b"),
        ("\tname", "_name"),
        ("x" * 239 + ". tail", "x" * 239 + "."),
        ("x" * 239 + "\U0001f600" + "y", "x" * 239),
        ("é" * 121, "é" * 120),
        ("\u200b", "\u200b"),
    ],
    ids=[
        "suwayomi-test-1",
        "suwayomi-test-2",
        "empty",
        "suwayomi-test-3",
        "suwayomi-test-4",
        "quotes-and-controls",
        "colon",
        "trailing-dot-space",
        "inner-kept",
        "leading-tab-replaced",
        "no-trim-after-the-cut",
        "no-room-for-4-bytes",
        "2-byte-characters",
        "zero-width-space",
    ],
)
def test_valid_filename_is_suwayomis_rule(name, want):
    assert suwayomi.valid_filename(name) == want, "SPEC 'Services': Suwayomi's own file-name rule"


@budget(load="pure")
def test_folders_and_chapter_file():
    assert suwayomi.source_folder("MangaDex (EN)") == "MangaDex (EN)"
    assert suwayomi.manga_folder("Re:Zero - Starting Life?") == "Re_Zero - Starting Life_"
    assert (
        suwayomi.chapter_file("Easy Going Scans", "Vol.1 Ch.0 - Prologue")
        == "Easy Going Scans_Vol.1 Ch.0 - Prologue.cbz"
    )
    assert suwayomi.chapter_file(None, "Chapter 5: End") == "Chapter 5_ End.cbz"
    assert suwayomi.chapter_file("", "Ch.1") == "_Ch.1.cbz", "an empty scanlator still counts as one"
    assert suwayomi.chapter_file("\u200b", "Ch.1") == "\u200b_Ch.1.cbz"
    assert suwayomi.chapter_file(None, "...") == "(invalid).cbz"
    assert suwayomi.chapter_file(None, "a" * 300) == "a" * 240 + ".cbz", "the extension follows the cut"


@budget(seconds=5, load="pure")
@settings(database=None, derandomize=True, max_examples=500, deadline=None)
@given(st.text())
def test_valid_filename_always_gives_a_name_suwayomi_would_write(name):
    got = suwayomi.valid_filename(name)
    assert got, "never empty"
    assert not any(ord(c) < 0x20 or c in suwayomi.REPLACED for c in got), "no character Suwayomi replaces"
    assert len(got.encode("utf-16-le", "surrogatepass")) // 2 <= 240, "at most 240 UTF-16 units"
    assert len(got.encode("utf-8", "surrogatepass")) <= 240, "at most 240 UTF-8 bytes"
    if len(name.encode("utf-8", "surrogatepass")) <= 240:
        assert suwayomi.valid_filename(got) == got, "a name that needs no cut is changed once, not twice"


@budget(load="pure")
def test_read_caches_hit_deepcopy_and_invalidate_on_writes():
    refreshed = {**CHAPTER, "id": 91, "name": "Ch.2"}
    s, service = client(
        {"data": {"sources": {"nodes": [{"id": "1", "name": "MD", "lang": "en", "displayName": "MD (EN)"}]}}},
        {"data": {"mangas": {"nodes": [MANGA]}}},
        {"data": {"chapters": {"nodes": [CHAPTER]}}},
        {"data": {"downloadStatus": {"state": "STOPPED", "queue": []}}},
        {"data": {"enqueueChapterDownloads": {"downloadStatus": {"state": "STARTED"}}}},
        {"data": {"downloadStatus": {"state": "STARTED", "queue": []}}},
        {"data": {"fetchMangaAndChapters": {"manga": MANGA, "chapters": [CHAPTER, refreshed]}}},
        {"data": {"updateManga": {"manga": {"id": MANGA["id"]}}}},
        {"data": {"mangas": {"nodes": [{**MANGA, "inLibrary": False}]}}},
    )
    src = s.sources()
    src[0]["name"] = "mutated"
    assert s.sources()[0]["name"] == "MD"

    m = s.manga(MANGA["id"])
    assert m is not None
    m["title"] = "mutated"
    m2 = s.manga(MANGA["id"])
    assert m2 is not None
    assert m2["title"] == MANGA["title"]

    assert s.chapters(MANGA["id"]) == [CHAPTER]
    assert s.chapters(MANGA["id"]) == [CHAPTER]

    assert s.download_queue()["state"] == "STOPPED"
    assert s.download_queue()["state"] == "STOPPED"
    assert len(service.sent) == 4, "4 distinct reads hit the network once each"

    s.enqueue([CHAPTER["id"]])
    assert s.download_queue()["state"] == "STARTED", "enqueue invalidates download_queue cache"

    s.fetch_manga_and_chapters(MANGA["id"])
    assert len(s.chapters(MANGA["id"])) == 2, "fetch_manga_and_chapters refreshes the chapters cache"
    assert len(service.sent) == 7

    s.set_in_library(MANGA["id"], in_library=False)
    m3 = s.manga(MANGA["id"])
    assert m3 is not None
    assert m3["inLibrary"] is False, "set_in_library invalidates manga cache"
    assert len(service.sent) == 9


@budget(load="pure")
def test_read_caches_handle_negative_manga_and_queue_write_invalidations():
    s, service = client(
        {"data": {"mangas": {"nodes": []}}},
        {"data": {"downloadStatus": {"state": "STOPPED", "queue": []}}},
        {"data": {"downloadStatus": {"state": "STOPPED", "queue": [QUEUED_1]}}},  # dequeue's own read
        {"data": {"dequeueChapterDownloads": {"downloadStatus": {"state": "STOPPED"}}}},
        {"data": {"downloadStatus": {"state": "STOPPED", "queue": []}}},
        {"data": {"deleteDownloadedChapters": {"chapters": []}}},
        {"data": {"downloadStatus": {"state": "STOPPED", "queue": []}}},
        {"data": {"startDownloader": {"downloadStatus": {"state": "STARTED"}}}},
        {"data": {"downloadStatus": {"state": "STARTED", "queue": []}}},
    )
    assert s.manga(999) is None
    assert s.manga(999) is None
    assert len(service.sent) == 1, "missing manga is negatively cached"

    assert s.download_queue()["state"] == "STOPPED"
    s.dequeue([1])
    assert s.download_queue()["state"] == "STOPPED"
    s.delete_downloaded([1])
    assert s.download_queue()["state"] == "STOPPED"
    s.start_downloader()
    assert s.download_queue()["state"] == "STARTED"
    assert len(service.sent) == 9, "each queue-mutating write invalidates cached download_queue"


@budget(load="pure")
def test_ping_is_sent_once_more_at_once_and_marks_unreachable(monkeypatch):
    """M13/R4: ping() is resent once with no wait, and _from_source + ping 500 twice -> Unreachable."""
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    transport = Transport(TimeoutError("pool starved"), TimeoutError("pool starved"), Reply(PING))
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport)
    s = suwayomi.Suwayomi("http://suwayomi.invalid")
    with pytest.raises(Unreachable, match="suwayomi"):
        s.ping()
    assert len(transport.requests) == 2, "ping is sent once more, no further"
    assert clock.sleeps == [0], "ping never waits"

    # _from_source timeout followed by 2 ping HTTP 500s marks Suwayomi Unreachable with no wait.
    clock2 = Clock()
    monkeypatch.setattr(http, "time", clock2)
    transport2 = Transport(TimeoutError("source hung"), Reply(b"boom", status=500), Reply(b"boom", status=500))
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport2)
    s2 = suwayomi.Suwayomi("http://suwayomi.invalid")
    with pytest.raises(Unreachable, match="suwayomi"):
        s2.search_source("7", "T")
    assert len(transport2.requests) == 3, "1 source timeout + 2 pings"
    assert clock2.sleeps == [0], "the source timeout is not retried, the ping's resend does not wait"


@budget(load="pure")
def test_suwayomi_answering_500_twice_in_a_run_costs_1_wait_cycle(monkeypatch):
    """After a 500 exhausts Suwayomi's waits, the service is marked down so later calls fail fast with no wait."""
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    urlopen = scripted_500s(monkeypatch, 12)
    s = suwayomi.Suwayomi("http://suwayomi.invalid")
    with pytest.raises(http.HttpError) as first:
        s.library_size()
    assert first.value.status == 500, "first call still raises HttpError after exhausting waits"
    with pytest.raises(Unreachable, match="HTTP 500"):
        s.sources()
    assert len(urlopen.requests) == len(suwayomi.WAITS) + 1, "second call sends no HTTP request"
    assert clock.sleeps == list(suwayomi.WAITS), "2 calls against a 500 Suwayomi cost 1 wait cycle, not 2"

    # A thumbnail 500 (even with Retry-After > 0) must not mark Suwayomi down for later calls.
    clock2 = Clock()
    monkeypatch.setattr(http, "time", clock2)
    transport = Transport(http_error(500, header_values={"Retry-After": "5"}), http_error(500), Reply(PING))
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport)
    s2 = suwayomi.Suwayomi("http://suwayomi.invalid")
    assert s2.thumbnail(9) is None, "missing source thumbnail returns None"
    assert s2.library_size() == 758, "a 500 thumbnail never marks Suwayomi unreachable"


@budget(load="pure")
def test_source_page_500_does_not_mark_suwayomi_unreachable(monkeypatch):
    """A source-proxied 500 in page() raises SourceUnavailableError without marking Suwayomi down."""
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    transport = Transport(*[http_error(500) for _ in range(len(http.WAITS) + 1)], Reply(PING))
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport)
    s = suwayomi.Suwayomi("http://suwayomi.invalid")
    with pytest.raises(suwayomi.SourceUnavailableError):
        s.page("/api/v1/manga/9/chapter/3/page/0")
    assert s.library_size() == 758, "a failing download source does not mark Suwayomi unreachable"
