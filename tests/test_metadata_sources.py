"""The metadata sources' clients and title searches on canned replies (SPEC "Source ids", "Metadata checks").

Each client gets a CannedService through its `service=` argument; the replies are shaped as the local library's
`manga-metadata/` notes describe them.
"""

import pytest

from manga_pipeline.clients import http
from manga_pipeline.metadata import search, sources

from tests.fakes.http import CannedService, Clock, Each, Reply, Transport, http_error
from tests.timing import budget

MU_ID = int("04gtb06", 36)  # a MangaUpdates id whose base-36 form starts with 0
MD_ID = "5f6a3e2c-1b4d-4c8e-9a7f-2d3b4c5e6f70"
OTHER_MD_ID = "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"


def gone(path):
    return http.HttpError(404, f"https://source.invalid{path}", b'{"errors":[{"message":"Not Found.","status":404}]}')


def mangaupdates_result(series_id, title, hit_title=None, kind="Manga"):
    return {"record": {"series_id": series_id, "title": title, "type": kind}, "hit_title": hit_title or title}


def mangadex_record(md_id, mu_link):
    return {"id": md_id, "type": "manga", "attributes": {"links": {"mu": mu_link}}}


@budget(load="pure")
def test_anilist_media_is_none_when_anilist_answers_404():
    service = CannedService("anilist", {"": gone("")})  # AniList's endpoint is the host itself: path ""
    assert sources.AniList(service).media(12345) is None, "an AniList 404 for a Media id means AniList no longer has it"


@budget(load="pure")
def test_anilist_graphql_errors_raise_source_error():
    reply = {"data": None, "errors": [{"message": "Too Many Requests.", "status": 429}]}
    service = CannedService("anilist", {"": reply})
    with pytest.raises(sources.SourceError, match="Too Many Requests"):
        sources.AniList(service).media(12345)


@budget(load="pure")
def test_mangabaka_series_is_none_when_mangabaka_answers_404():
    service = CannedService("mangabaka", {"/v1/series/77": gone("/v1/series/77")})
    assert sources.MangaBaka(service).series("77") is None, "a MangaBaka 404 for a series id means it is gone"


@budget(load="pure")
@pytest.mark.parametrize(
    ("states", "want"),
    [
        (["merged", "active", "deleted"], 2),
        (["active", "active"], None),
        (["merged", "deleted"], None),
    ],
)
def test_mangabaka_by_source_takes_the_1_active_series(states, want):
    series = [{"id": i + 1, "state": state, "title": f"T{i}"} for i, state in enumerate(states)]
    service = CannedService("mangabaka", {"/v1/source/anilist/9": {"data": {"series": series}}})
    found = sources.MangaBaka(service).by_source("anilist", "9")
    assert (found["id"] if found else None) == want, "by_source keeps only active series and gives none for several"


@budget(load="pure")
def test_mangabaka_lookup_by_mangaupdates_id_asks_with_7_base36_digits():
    record = {"id": 31, "state": "active", "type": "manga", "title": "Yona"}
    service = CannedService("mangabaka", {"/v1/source/manga-updates/": {"data": {"series": [record]}}})
    found = search.mangabaka(sources.MangaBaka(service), ["Yona"], {"mangaupdates": str(MU_ID)})
    assert service.sent == [("GET", "/v1/source/manga-updates/04gtb06", None)], (
        "MangaBaka is asked with the MangaUpdates id's zero-padded 7-digit base-36 form"
    )
    assert found == "31", "the active series MangaBaka holds for the MangaUpdates id is the series' MangaBaka id"


@budget(load="pure")
def test_mangadex_covers_reads_every_page():
    first = [{"attributes": {"volume": str(v), "locale": "ja", "fileName": f"{v}.jpg"}} for v in range(100)]
    second = [{"attributes": {"volume": str(v), "locale": "ja", "fileName": f"{v}.jpg"}} for v in range(100, 150)]
    pages = Each([{"data": first, "total": 150}, {"data": second, "total": 150}])
    service = CannedService("mangadex", {"/cover?": pages})
    covers = sources.MangaDex(service).covers(MD_ID)
    assert [c["fileName"] for c in covers] == [f"{v}.jpg" for v in range(150)], "covers holds every page's covers"
    offsets = [path.rsplit("offset=", 1)[1] for _, path, _ in service.sent]
    assert offsets == ["0", "100"], "each page is asked from the offset the pages before it reached"


@budget(load="pure")
def test_mangaupdates_search_posts_the_name_and_page_size():
    results = [mangaupdates_result(1, "Yona of the Dawn")]
    service = CannedService("mangaupdates", {"/v1/series/search": {"results": results}})
    found = sources.MangaUpdates(service).search("Yona of the Dawn")
    assert service.sent == [("POST", "/v1/series/search", {"search": "Yona of the Dawn", "perpage": 10})], (
        "the search body is the name and a page of SEARCH_RESULTS"
    )
    assert found == results, "search returns the reply's results"


@budget(load="pure")
@pytest.mark.parametrize(
    "hit",
    [mangaupdates_result(2, "Yona of the Dawn"), mangaupdates_result(2, "Akatsuki no Yona", "Yona of the Dawn")],
    ids=["title", "hit_title"],
)
def test_search_mangaupdates_takes_the_1_exact_hit(hit):
    results = [mangaupdates_result(1, "Yona: Dawn Travels"), hit]
    service = CannedService("mangaupdates", {"/v1/series/search": {"results": results}})
    found = search.mangaupdates(sources.MangaUpdates(service), ["Yona of the Dawn"])
    assert found == "2", "exactly 1 result whose title or hit title is the name is the series"


@budget(load="pure")
def test_search_mangaupdates_tries_the_next_name_when_several_series_share_one():
    shared = {"results": [mangaupdates_result(1, "Leviathan"), mangaupdates_result(2, "Leviathan")]}
    unique = {"results": [mangaupdates_result(2, "Leviathan (Lee Hyunseok)")]}
    service = CannedService("mangaupdates", {"/v1/series/search": Each([shared, unique])})
    found = search.mangaupdates(sources.MangaUpdates(service), ["Leviathan", "Leviathan (Lee Hyunseok)"])
    assert found == "2", "a name several series hold gives no id; the next name's 1 exact hit does"


@budget(load="pure")
def test_search_mangadex_takes_the_entry_whose_mangaupdates_link_is_the_series_id():
    records = [mangadex_record(OTHER_MD_ID, "zzzzzzz"), mangadex_record(MD_ID, "04gtb06")]
    service = CannedService("mangadex", {"/manga?": {"data": records}})
    found = search.mangadex(sources.MangaDex(service), ["Yona"], {"mangaupdates": str(MU_ID)})
    assert found == MD_ID, "the MangaDex entry is the one whose links.mu is the series' MangaUpdates id"


@budget(load="pure")
def test_search_mangadex_without_a_mangaupdates_id_asks_nothing():
    service = CannedService("mangadex")
    assert search.mangadex(sources.MangaDex(service), ["Yona"], {}) is None, "no MangaUpdates id, no MangaDex id"
    assert service.sent == [], "MangaDex is not searched without a MangaUpdates id to confirm a hit"


@budget(load="pure")
def test_mangadex_chapter_list_reads_every_page_keeps_untitled_entries_and_skips_unnumbered_ones():
    first = [{"attributes": {"publishAt": "x", "chapter": "01", "title": "Start"}}] * 499 + [
        {"attributes": {"publishAt": "x", "chapter": "Extra", "title": "Omake"}}
    ]
    second = [{"attributes": {"publishAt": "x", "chapter": "17.50", "title": None}}]
    service = CannedService(
        "mangadex", {f"/manga/{MD_ID}/feed?": Each([{"data": first, "total": 501}, {"data": second, "total": 501}])}
    )
    got = sources.MangaDex(service).chapter_list(MD_ID)
    assert got[0] == ["1", "Start"], "the number as fmt_num gives it"
    assert got[-1] == ["17.5", ""], "an untitled entry is kept: the parts rule counts every number"
    assert len(got) == 500, "a chapter that is no number is left out"
    sent = [path for _, path, _ in service.sent]
    assert all("translatedLanguage%5B%5D=en" in p and "order%5BcreatedAt%5D=asc" in p for p in sent)
    assert [p.rsplit("offset=", 1)[1].split("&")[0] for p in sent] == ["0", "500"]


@budget(load="pure")
def test_sources_gone_returns_none_for_matching_status_and_reraises_others():
    """sources.gone suppresses configured HTTP statuses (default 404) and re-raises others."""
    assert sources.gone(lambda: "ok") == "ok"

    def fail(status):
        raise http.HttpError(status, "https://example.invalid", b"err")

    assert sources.gone(lambda: fail(404)) is None
    assert sources.gone(lambda: fail(410), (404, 410)) is None
    with pytest.raises(http.HttpError) as exc:
        sources.gone(lambda: fail(500))
    assert exc.value.status == 500


@budget(load="pure")
def test_mangabaka_and_mangaupdates_cache_records_by_id():
    mb_rec = {"id": 42, "state": "active", "title": "Yona"}
    mb_svc = CannedService(
        "mangabaka",
        {
            "/v1/series/search?": {"data": [mb_rec]},
            "/v1/series/999": http.HttpError(404, "https://api.mangabaka.dev/v1/series/999", b""),
        },
    )
    mb = sources.MangaBaka(mb_svc)
    assert mb.search("Yona") == [mb_rec]
    got_mb = mb.series("42")
    assert got_mb is not None
    assert got_mb == mb_rec, "search seeds the series cache"
    got_mb["title"] = "mutated"
    got_mb2 = mb.series("42")
    assert got_mb2 is not None
    assert got_mb2.get("title") == "Yona", "cached series returns a deepcopy"
    assert mb.series("999") is None
    assert mb.series("999") is None, "negative lookup is cached"
    assert len(mb_svc.sent) == 2

    mu_rec = {"series_id": MU_ID, "title": "Yona"}
    mu_svc = CannedService(
        "mangaupdates",
        {
            f"/v1/series/{MU_ID}": mu_rec,
            "/v1/series/999": http.HttpError(404, "https://api.mangaupdates.com/v1/series/999", b""),
        },
    )
    mu = sources.MangaUpdates(mu_svc)
    got_mu = mu.series(MU_ID)
    assert got_mu is not None
    assert got_mu == mu_rec
    got_mu["title"] = "mutated"
    got_mu2 = mu.series(str(MU_ID))
    assert got_mu2 is not None
    assert got_mu2.get("title") == "Yona"
    got_mu2["title"] = "mutated-hit"
    got_mu3 = mu.series(MU_ID)
    assert got_mu3 is not None
    assert got_mu3.get("title") == "Yona"
    assert mu.series("999") is None
    assert mu.series("999") is None
    assert len(mu_svc.sent) == 2


@budget(load="pure")
def test_mangadex_and_anilist_cache_records_by_id():
    md_rec = mangadex_record(MD_ID, "04gtb06")
    md_svc = CannedService(
        "mangadex",
        {
            "/manga?": {"data": [md_rec]},
            "/manga/missing": http.HttpError(404, "https://api.mangadex.org/manga/missing", b""),
        },
    )
    md = sources.MangaDex(md_svc)
    assert md.search("Yona") == [md_rec]
    got_md = md.manga(MD_ID)
    assert got_md is not None
    assert got_md == md_rec, "MangaDex search seeds the manga cache"
    got_md["id"] = "mutated"
    got_md2 = md.manga(MD_ID)
    assert got_md2 is not None
    assert got_md2["id"] == MD_ID
    got_md2["id"] = "mutated-hit"
    got_md3 = md.manga(MD_ID)
    assert got_md3 is not None
    assert got_md3["id"] == MD_ID
    assert md.manga("missing") is None
    assert md.manga("missing") is None
    assert len(md_svc.sent) == 2

    al_rec = {"id": 10, "format": "MANGA"}
    al_svc = CannedService("anilist", {"": {"data": {"Media": al_rec}}})
    al = sources.AniList(al_svc)
    got_al = al.media("10")
    assert got_al is not None
    assert got_al == al_rec
    got_al["format"] = "mutated"
    got_al2 = al.media(10)
    assert got_al2 is not None
    assert got_al2.get("format") == "MANGA"
    got_al2["format"] = "mutated-hit"
    got_al3 = al.media("10")
    assert got_al3 is not None
    assert got_al3.get("format") == "MANGA"
    assert len(al_svc.sent) == 1


@budget(load="pure")
def test_new_sources_builds_all_six_clients():
    """Verifies new_sources returns a Sources bundle with all 6 concrete client instances."""
    bundle = sources.new_sources()
    assert isinstance(bundle.mangabaka, sources.MangaBaka)
    assert isinstance(bundle.mangaupdates, sources.MangaUpdates)
    assert isinstance(bundle.mangadex, sources.MangaDex)
    assert isinstance(bundle.anilist, sources.AniList)
    assert isinstance(bundle.tapas, sources.Tapas)
    assert isinstance(bundle.webtoons, sources.Webtoons)


@budget(load="pure")
def test_mangabaka_series_search_query_gap_state_filter_and_deepcopy():
    """Checks MangaBaka series GET + deepcopy and search q param, gap, active filter, and deepcopy."""
    rec = {"id": 77, "state": "active", "title": "Yona", "genres": ["fantasy"]}
    default_active = {"id": 78, "title": "Implicit Active", "genres": ["action"]}
    merged = {"id": 79, "state": "merged", "title": "Old"}
    svc = CannedService(
        "mangabaka",
        {
            "/v1/series/77": {"data": rec},
            "/v1/series/search?": {"data": [default_active, merged]},
        },
    )
    client = sources.MangaBaka(svc)
    got1 = client.series("77")
    assert got1 == rec
    assert got1 is not None
    genres1 = got1.get("genres")
    assert genres1 is not None
    genres1.append("mutated")
    got2 = client.series("77")
    assert got2 is not None
    assert got2.get("genres") == ["fantasy"], "series cache returns deep copies of nested structures"

    found = client.search("Yona Dawn")
    assert [r["id"] for r in found] == [78], "search keeps missing-state entries and drops non-active ones"
    assert svc.sent[1] == ("GET", "/v1/series/search?q=Yona+Dawn", None)
    assert svc.min_gaps[1] == sources.MANGABAKA_SEARCH_GAP
    found_genres = found[0].get("genres")
    assert found_genres is not None
    found_genres.append("mutated")
    cached = client.series("78")
    assert cached is not None
    assert cached.get("genres") == ["action"], "search seeds series cache with deep copies"


@budget(load="pure")
def test_mangaupdates_series_uses_get_and_deepcopies_nested_fields():
    """Verifies MangaUpdates.series sends GET and isolates nested structures across cache hits."""
    rec = {"series_id": MU_ID, "title": "Yona", "genres": [{"genre": "Fantasy"}]}
    svc = CannedService("mangaupdates", {f"/v1/series/{MU_ID}": rec})
    client = sources.MangaUpdates(svc)
    got1 = client.series(MU_ID)
    assert got1 == rec
    assert svc.sent == [("GET", f"/v1/series/{MU_ID}", None)]
    assert got1 is not None
    genres1 = got1.get("genres")
    assert genres1 is not None
    genres1.append({"genre": "Mutated"})
    got2 = client.series(MU_ID)
    assert got2 is not None
    assert got2.get("genres") == [{"genre": "Fantasy"}]


@budget(load="pure")
def test_mangadex_manga_search_covers_chapter_list_and_cover_image_requests():
    """Checks MangaDex query params, nested deepcopy, missing total handling, and cover_image request."""
    rec = {"id": MD_ID, "type": "manga", "attributes": {"links": {"mu": "04gtb06"}}}
    svc = CannedService(
        "mangadex",
        {
            f"/manga/{MD_ID}?": {"data": rec},
            "/manga?": {"data": [rec]},
            "/cover?": {"data": [{"attributes": {"volume": "1", "locale": "ja", "fileName": "1.jpg"}}], "total": 1},
            f"/manga/{MD_ID}/feed?": {
                "data": [
                    {"attributes": {"publishAt": "x", "chapter": None, "title": "No Num"}},
                    {"attributes": {"publishAt": "x", "chapter": "2", "title": "Two"}},
                ]
            },
            f"/covers/{MD_ID}/": b"IMGDATA",
        },
    )
    client = sources.MangaDex(svc)
    got1 = client.manga(MD_ID)
    assert got1 == rec
    assert svc.sent[0] == ("GET", f"/manga/{MD_ID}?includes%5B%5D=cover_art", None)
    assert got1 is not None
    links1 = (got1.get("attributes") or {}).get("links")
    assert links1 is not None
    links1["mu"] = "mutated"
    got2 = client.manga(MD_ID)
    assert got2 is not None
    assert ((got2.get("attributes") or {}).get("links") or {}).get("mu") == "04gtb06"

    searched = client.search("Yona")
    assert "title=Yona" in svc.sent[1][1]
    assert f"limit={sources.SEARCH_RESULTS}" in svc.sent[1][1]
    assert "includes%5B%5D=cover_art" in svc.sent[1][1]
    s_links = (searched[0].get("attributes") or {}).get("links")
    assert s_links is not None
    s_links["mu"] = "mutated2"
    got3 = client.manga(MD_ID)
    assert got3 is not None
    assert ((got3.get("attributes") or {}).get("links") or {}).get("mu") == "04gtb06"

    client.covers(MD_ID)
    covers_path = svc.sent[2][1]
    assert f"manga%5B%5D={MD_ID}" in covers_path
    assert "order%5Bvolume%5D=asc" in covers_path
    assert f"limit={sources.COVER_PAGE}" in covers_path

    chapters = client.chapter_list(MD_ID)
    assert chapters == [["2", "Two"]], "chapter=None skipped and missing total stops after 1 page"
    feed_path = svc.sent[3][1]
    assert f"limit={sources.FEED_PAGE}" in feed_path
    assert "includeFuturePublishAt=0" in feed_path

    img = client.cover_image(MD_ID, "vol 1.jpg")
    assert img == b"IMGDATA"
    assert svc.sent[4] == ("GET", f"/covers/{MD_ID}/vol%201.jpg", None)
    assert svc.headers == {"Accept": "image/*"}
    assert svc.options[4][0] == sources.IMAGE_TIMEOUT


@budget(load="pure")
def test_anilist_media_posts_query_variables_and_deepcopies_nested_fields():
    """Checks AniList.media posts ANILIST_MEDIA + id variable, keys cache by id, and deepcopies."""
    rec10 = {"id": 10, "title": {"romaji": "Ten"}}
    rec20 = {"id": 20, "title": {"romaji": "Twenty"}}
    svc = CannedService(
        "anilist",
        {"": Each([{"data": {"Media": rec10}}, {"data": {"Media": rec20}}])},
    )
    client = sources.AniList(svc)
    got10 = client.media("10")
    assert got10 == rec10
    assert svc.sent[0] == ("POST", "", {"query": sources.ANILIST_MEDIA, "variables": {"id": 10}})
    assert got10 is not None
    title10 = got10.get("title")
    assert title10 is not None
    title10["romaji"] = "mutated"
    got10_again = client.media(10)
    assert got10_again is not None
    assert (got10_again.get("title") or {}).get("romaji") == "Ten"
    assert client.media(20) == rec20


@budget(load="pure")
def test_tapas_series_id_decodes_bad_utf8_and_rejects_non_numeric():
    """Verifies Tapas.series_id handles invalid UTF-8 bytes and returns None for non-numeric or missing meta."""
    html_ok = b'\xff<meta content="tapastic://series/12345/info">'
    html_bad = b'<meta content="tapastic://series/abc/info">'
    html_none = b"<html><body>nothing</body></html>"
    svc = CannedService(
        "tapas",
        {
            "/series/good/info": html_ok,
            "/series/bad/info": html_bad,
            "/series/none/info": html_none,
        },
    )
    client = sources.Tapas(svc)
    assert client.series_id("good") == "12345"
    assert client.series_id("bad") is None
    assert client.series_id("none") is None


@budget(load="pure")
def test_tapas_episodes_deduplicates_truncates_date_handles_empty_and_stops_on_stalled_page():
    """Checks Tapas.episodes date slicing, dedup by id, empty total=0, page 1 404, and stalled pagination."""
    page1 = {
        "data": {
            "episodes": [
                {"id": 1, "scene": 1, "title": "Ep 1", "publish_date": "2026-01-02T12:34:56Z"},
                {"id": 2, "scene": 2, "title": "Ep 2", "publish_date": None},
            ],
            "pagination": {"has_next": True, "page": 2, "total": 2},
        }
    }
    page2_stalled = {
        "data": {
            "episodes": [{"id": 2, "scene": 2, "title": "Ep 2 dup", "publish_date": ""}],
            "pagination": {"has_next": True, "page": 2, "total": 2},
        }
    }
    empty_page = {"data": {"episodes": [], "pagination": {"has_next": True, "page": 2, "total": None}}}
    svc = CannedService(
        "tapas",
        {
            "/series/10/episodes": Each([page1, page2_stalled]),
            "/series/20/episodes": empty_page,
            "/series/404/episodes": gone("/series/404/episodes"),
        },
    )
    client = sources.Tapas(svc)
    items, total = client.episodes("10") or ([], -1)
    assert items == [(1, "Ep 1", "2026-01-02", 1), (2, "Ep 2", None, 2)]
    assert total == 2
    assert svc.sent[0][0] == "GET"

    assert client.episodes("20") == ([], 0)
    assert client.episodes("404") is None


@budget(load="pure")
def test_webtoons_episodes_and_app_only_handle_pagination_utc_dates_canvas_and_missing_marker():
    """Checks Webtoons cursor pagination, UTC date conversion, page>1 404 raising, and app_only paths/markers."""
    # 2024-01-01T00:30:00Z = 1704069000000 ms (UTC date is 2024-01-01; local US time would be 2023-12-31)
    p1 = {
        "success": True,
        "result": {
            "episodeList": [{"episodeNo": 1, "episodeTitle": "One", "exposureDateMillis": 1704069000000}],
            "nextCursor": 2,
        },
    }
    p2 = {
        "success": True,
        "result": {
            "episodeList": [{"episodeNo": 2, "episodeTitle": "Two", "exposureDateMillis": None}],
            "nextCursor": None,
        },
    }
    p_empty_next = {"success": True, "result": {"episodeList": [], "nextCursor": 99}}
    svc = CannedService(
        "webtoons",
        {
            "/api/v1/webtoon/10/episodes": Each([p1, p2]),
            "/api/v1/webtoon/20/episodes": p_empty_next,
            "/api/v1/webtoon/30/episodes": Each([p1, gone("/api/v1/webtoon/30/episodes")]),
            "/api/v1/webtoon/40/episodes": gone("/api/v1/webtoon/40/episodes"),
            "/challenge/episodeList?titleNo=123": b'\xff<div class="detail_install_app"></div>',
            "/episodeList?titleNo=456": b"<html><body>web only</body></html>",
        },
    )
    client = sources.Webtoons(svc)
    assert client.episodes("webtoon:10") == [(1, "One", "2024-01-01", None), (2, "Two", None, None)]
    assert svc.sent[0] == ("GET", f"/api/v1/webtoon/10/episodes?pageSize={sources.WEBTOONS_PAGE}", None)
    assert svc.sent[1] == ("GET", f"/api/v1/webtoon/10/episodes?pageSize={sources.WEBTOONS_PAGE}&cursor=2", None)

    assert client.episodes("webtoon:20") == []
    assert client.episodes("webtoon:40") is None
    with pytest.raises(http.HttpError):
        client.episodes("webtoon:30")

    assert client.app_only("canvas:123") is True
    assert svc.headers == {"Accept": "text/html"}
    assert client.app_only("webtoon:456") is False


@budget(load="pure")
def test_webtoons_app_only_500_does_not_mark_webtoons_unreachable(monkeypatch):
    """A 500 on Webtoons' HTML app_only check returns None without marking Webtoons down for episodes()."""
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    ep_reply = {
        "success": True,
        "result": {
            "episodeList": [{"episodeNo": 1, "episodeTitle": "Ep 1", "exposureDateMillis": None}],
            "nextCursor": None,
        },
    }
    transport = Transport(*[http_error(500) for _ in range(len(http.WAITS) + 1)], Reply(ep_reply))
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport)
    client = sources.Webtoons()
    assert client.app_only("webtoon:456") is None, "app_only 500 returns None"
    assert client.episodes("webtoon:456") == [(1, "Ep 1", None, None)], "episodes() still succeeds after app_only 500"


@budget(load="pure")
def test_per_series_metadata_source_500_does_not_mark_source_unreachable(monkeypatch):
    """A 500 on one series at a metadata source fails that call without marking the source down for other series."""
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    transport = Transport(
        *[http_error(500) for _ in range(len(http.WAITS) + 1)],
        Reply({"data": {"id": 2, "title": "Next Series"}}),
    )
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport)
    client = sources.MangaBaka()
    with pytest.raises(http.HttpError) as err:
        client.series("1")
    assert err.value.status == 500
    assert client.series("2") == {"id": 2, "title": "Next Series"}, "later series still fetched"
