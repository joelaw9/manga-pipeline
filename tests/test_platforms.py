"""Official platform lists (SPEC "Metadata", platform lists; "Publishing").

Which page a series' links name, the Tapas and Webtoons clients on replies recorded from the sites, and the
platform-seasons basis and titles against the bulk converter's records.
"""

import dataclasses
import json
from contextlib import closing
from pathlib import Path

import pytest

from manga_pipeline import db, intake, names
from manga_pipeline.clients import http
from manga_pipeline.metadata import episodes, naming, platforms, sources

from tests.builders import anilist_media, episode_record, platform_list, present
from tests.fakes.http import CannedService, reply
from tests.test_naming_resolver import _rows
from tests.timing import budget
from tests.world import World

WT = "https://www.webtoons.com"
PLATFORMS = Path(__file__).parent / "fixtures_api" / "platforms"
RECORDS = Path(__file__).parent / "fixtures_api" / "records"


def tapas_service(slug):
    """Return a Tapas service answering from the recorded replies of 1 series."""
    html = (PLATFORMS / f"tapas-{slug}-info.html").read_bytes()
    series_id = html.decode().split("tapastic://series/")[1].split("/")[0]
    answers = {f"/series/{slug}/info": reply(html)}
    for path in sorted(PLATFORMS.glob(f"tapas-{slug}-episodes-*.json")):
        page = path.stem.rsplit("-", 1)[1]
        answers[f"/series/{series_id}/episodes?page={page}&"] = json.loads(path.read_text(encoding="utf-8"))
    return CannedService("tapas", answers)


def tapas_client(slug):
    return sources.Tapas(tapas_service(slug))


def webtoons_client(kind, number):
    answers = {
        f"/api/v1/{kind}/{number}/episodes": json.loads(
            (PLATFORMS / f"webtoons-{kind}-{number}-episodes-1.json").read_text(encoding="utf-8")
        ),
        "/episodeList": reply((PLATFORMS / f"webtoons-{kind}-{number}-list.html").read_bytes()),
    }
    return sources.Webtoons(CannedService("webtoons", answers))


def stored_list(platform, ref):
    """Return the platform list a check stores, built through the clients from the recorded replies."""
    if platform == platforms.TAPAS:
        client = tapas_client(ref)
        series_id = client.series_id(ref)
        items, total = present(client.episodes(present(series_id)))
        return platforms.tapas_record(ref, items, total, present(series_id))
    client = webtoons_client(*ref.split(":"))
    app_only = client.app_only(ref)
    return platforms.webtoons_record(ref, present(client.episodes(ref)), app_only=app_only)


@budget(load="pure")
@pytest.mark.parametrize(
    ("url", "want"),
    [
        ("https://tapas.io/series/brother-knows-best/info", "brother-knows-best"),
        ("https://www.tapas.io/series/brother-knows-best/", "brother-knows-best"),
        ("https://tapas.io/episode/123", None),
        ("https://www.mangaupdates.com/series/2c6248h/x", None),
    ],
)
def test_a_tapas_link_gives_its_series_slug(url, want):
    assert platforms.tapas_ref(url) == want


@budget(load="pure")
@pytest.mark.parametrize(
    ("url", "want"),
    [
        ("https://www.webtoons.com/en/fantasy/regina-lena/list%3Ftitle_no=3920", "webtoon:3920"),
        ("https://www.webtoons.com/en/fantasy/x/list?title_no=3920", "webtoon:3920"),
        ("https://www.webtoons.com/en/canvas/x/list?title_no=3164", "canvas:3164"),
        ("https://www.webtoons.com/en/challenge/x/list?title_no=3164", "canvas:3164"),
        ("https://comic.naver.com/webtoon/list%3FtitleId=786910", None),
        ("https://www.webtoons.com/en/fantasy/x/list", None),
    ],
    ids=["encoded", "plain", "canvas", "challenge", "naver", "no-number"],
)
def test_a_webtoons_link_gives_its_type_and_number(url, want):
    assert platforms.webtoons_ref(url) == want, "the same number is another series under webtoon/ and canvas/"


@budget(load="pure")
def test_anilist_links_are_the_english_streaming_ones():
    media = anilist_media(
        externalLinks=[
            {"site": "WEBTOON", "type": "STREAMING", "url": f"{WT}/fr/x/list?title_no=9", "language": "French"},
            {"site": "WEBTOON", "type": "STREAMING", "url": f"{WT}/en/x/list?title_no=8", "language": "English"},
            {"site": "Tapas", "type": "STREAMING", "url": "https://tapas.io/series/x", "language": "English"},
            {"site": "Twitter", "type": "SOCIAL", "url": "https://twitter.com/x", "language": None},
        ]
    )  # fmt: skip
    assert platforms.anilist_links(media) == [
        "https://www.webtoons.com/en/x/list?title_no=8",
        "https://tapas.io/series/x",
    ]


@budget(load="pure")
@pytest.mark.parametrize(
    ("kavita", "anilist", "basis", "want"),
    [
        (["https://tapas.io/series/a/info"], ["https://tapas.io/series/b"], None, [("tapas", "a")]),
        ([], ["https://tapas.io/series/b"], None, [("tapas", "b")]),
        (
            ["https://tapas.io/series/a/info", "https://www.webtoons.com/en/x/list?title_no=7"],
            [],
            None,
            [("tapas", "a"), ("webtoons", "webtoon:7")],
        ),
        (
            ["https://tapas.io/series/a/info", "https://www.webtoons.com/en/x/list?title_no=7"],
            [],
            "webtoons seasons",
            [("webtoons", "webtoon:7")],
        ),
    ],
    ids=["kavita-first", "anilist-when-kavita-names-none", "tapas-then-webtoons", "recorded-basis-names-1"],
)
def test_the_platform_page_follows_the_links_and_the_recorded_basis(kavita, anilist, basis, want):
    assert platforms.candidates(kavita, anilist, basis) == want


@budget(load="pure")
def test_the_tapas_id_needs_the_html_page_and_the_list_is_read_whole():
    service = tapas_service("brother-knows-best")
    client = sources.Tapas(service)
    series_id = client.series_id("brother-knows-best")
    assert present(service.headers)["Accept"] == "text/html", "the JSON form of /info lacks the tapastic meta"
    items, total = present(client.episodes(present(series_id)))
    assert series_id == "255099"
    assert len(items) == len({i[3] for i in items})
    assert total == 91


@budget(load="pure")
@pytest.mark.parametrize("status", [400, 404])
def test_a_gone_tapas_page_is_no_list(status):
    client = sources.Tapas(
        CannedService("tapas", {"/series/gone/info": http.HttpError(status, "https://tapas.io/series/gone/info", b"")})
    )
    assert client.series_id("gone") is None


@budget(load="pure")
def test_tapas_blocking_is_unreachable_for_the_run():
    client = sources.Tapas(
        CannedService("tapas", {"/series/a/info": http.HttpError(403, "https://tapas.io/series/a", b"")})
    )
    with pytest.raises(http.Unreachable):
        client.series_id("a")
    with pytest.raises(http.Unreachable):
        client.series_id("b")  # no request: the run stops calling Tapas


@budget(load="pure")
def test_an_unknown_webtoons_number_is_no_list():
    client = sources.Webtoons(
        CannedService("webtoons", {"/api/v1/": {"result": None, "message": None, "success": False}})
    )
    assert client.episodes("webtoon:1") is None


@budget(load="pure")
def test_the_webtoons_list_reads_its_coverage_from_the_web_page():
    client = sources.Webtoons(
        CannedService(
            "webtoons", {"/episodeList": reply(b'<div class="detail_install_app">Read more on the app!</div>')}
        )
    )
    assert client.app_only("webtoon:1") is True
    client = sources.Webtoons(
        CannedService("webtoons", {"/episodeList": http.HttpError(500, "https://www.webtoons.com/episodeList", b"")})
    )
    assert client.app_only("webtoon:1") is None, "an unread page is unknown coverage, not a failed check"


@budget(load="pure")
def test_a_side_story_title_does_not_depend_on_the_order_chapters_are_named_in():
    platform = platform_list(
        [episode_record(episodes.SPECIAL, "1", "First"), episode_record(episodes.SPECIAL, "2", "Second")]
    )

    def row(key, number, title, *, settled):
        return naming.Row(
            key, settled, names.SIDE, number, None, None, 2 if settled else None, None, "", title, None, key
        )

    rows = [row(0, 1.0, "Side Story 1: First", settled=True), row(1, 2.0, "", settled=False)]
    got = naming.resolve(naming.NONE, rows, None, naming.MangaDex({}), platform)
    assert got[1].title == "Side Story 2: Second", "2 specials, 2 side stories (1 published): titles keyed by n"


@budget(load="pure")
@pytest.mark.parametrize("path", sorted(RECORDS.glob("platform-*.json")), ids=lambda p: p.stem)
def test_a_platform_series_last_chapters_resolve_as_the_bulk_converter_named_them(path):
    fixture = json.loads(path.read_text(encoding="utf-8"))
    platform = stored_list(fixture["platform"]["name"], fixture["platform"]["ref"])
    got = naming.resolve(fixture["basis"], _rows(fixture), None, naming.MangaDex({}), platform)
    open_keys = {k for k, c in enumerate(fixture["chapters"]) if c["open"]}
    assert open_keys, f"{fixture['series']}: fixture must have at least 1 open chapter"
    assert set(got) == open_keys
    for k, c in enumerate(fixture["chapters"]):
        if c["open"]:
            want = (c["kind"], names.to_volume(c["volume"]), float(c["number"]), c["title"])
            have = (got[k].kind, got[k].volume, got[k].number, got[k].title)
            assert have == want, f"{fixture['series']}: {c['file']} named as the record holds it"


@budget(load="pure")
@pytest.mark.parametrize("path", sorted(RECORDS.glob("platform-*.json")), ids=lambda p: p.stem)
def test_a_new_series_whose_volumes_come_from_its_platform_gets_the_platform_basis(path):
    fixture = json.loads(path.read_text(encoding="utf-8"))
    platform = stored_list(fixture["platform"]["name"], fixture["platform"]["ref"])
    rows = [r._replace(settled=False) if hasattr(r, "_replace") else r for r in _rows({**fixture, "chapters": [
        {**c, "open": True} for c in fixture["chapters"]]})]  # fmt: skip
    rows = [r for r in rows if r.src_volume is None and not r.season]  # nothing but the platform volumes them
    assert naming.choose(rows, None, naming.MangaDex({}), platform) == fixture["basis"]


# the check: storing the list, and the wait it holds a platform-basis chapter in


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


ITEMS = [(1, "Episode 1", None, 1), (2, "Episode 2 (Season 1 Finale)", None, 2), (3, "Episode 3", None, 3)]


def tapas_series(world, basis="tapas seasons"):
    kavita_id = world.kavita_series("Solo Leveling", bulk=(("Vol.1 Ch.1.cbz", "Tapas_Chapter 1", "1", 1),), basis=basis)
    world.kavita.metadata_rows[kavita_id] = {"webLinks": "https://tapas.io/series/solo/info"}
    world.sources.tapas.records[("series_id", "solo")] = "11"
    world.sources.tapas.records[("episodes", "11")] = (ITEMS, 3)
    return kavita_id


def stored(world):
    return world.rows("SELECT source, jsonb_array_length(payload -> 'episodes') FROM fetched WHERE kind = 'episodes'")


def due_again(world):
    with closing(db.connect(world.cfg)) as conn:
        conn.execute("UPDATE series_check SET urgent = true")


@budget(load="db", seconds=2)
def test_a_check_stores_the_platform_list_and_a_shorter_one_does_not_replace_it(world):
    tapas_series(world)
    world.run(intake)
    assert stored(world) == [("tapas", 3)], "the list a series' Kavita link names, stored at its check"
    world.sources.tapas.records[("episodes", "11")] = (ITEMS[:1], 1)
    due_again(world)
    world.run(intake)
    assert stored(world) == [("tapas", 3)], "a list with fewer chapters keeps the stored one (cut back to the web)"
    del world.sources.tapas.records[("episodes", "11")]  # the stored series id is reused: its list is gone
    due_again(world)
    world.run(intake)
    assert stored(world) == [], "a page that is gone removes the list"


@budget(load="db", seconds=2)
def test_a_nul_in_an_episode_title_is_removed_from_the_stored_list(world):
    tapas_series(world)
    world.sources.tapas.records[("episodes", "11")] = ([(1, "Episode\x00 1", None, 1), *ITEMS[1:]], 3)
    world.run(intake)
    assert stored(world) == [("tapas", 3)], "the list is stored, and the run goes on"
    ((payload,),) = world.rows("SELECT payload FROM fetched WHERE kind = 'episodes'")
    assert "\x00" not in json.dumps(payload, ensure_ascii=False), "the NUL is removed from the stored list"


@budget(load="db", seconds=2)
def test_a_list_of_another_page_replaces_a_longer_stored_one(world):
    kavita_id = tapas_series(world)
    world.run(intake)
    world.kavita.metadata_rows[kavita_id] = {
        "webLinks": "https://tapas.io/series/right/info"
    }  # a person fixed the link
    world.sources.tapas.records[("series_id", "right")] = "12"
    world.sources.tapas.records[("episodes", "12")] = (ITEMS[:1], 1)
    due_again(world)
    world.run(intake)
    assert stored(world) == [("tapas", 1)], "the guard against a cut-short list holds for the same page only"


@budget(load="db", seconds=3)
def test_a_platform_series_chapter_waits_for_the_check_its_arrival_made_due(world, monkeypatch):
    tapas_series(world)
    world.run(intake)

    def blocked(_series_id):
        msg = "tapas"
        raise http.Unreachable(msg, "HTTP 403: blocked")

    with monkeypatch.context() as m:
        m.setattr(world.sources.tapas, "episodes", blocked)
        world.download(world.manga("Solo Leveling"), "Chapter 4")
        world.run(intake)
    assert world.rows("SELECT stage, status, waiting_on FROM chapter") == [("validate", "waiting", "metadata_check")], (
        "never named from a list older than its arrival"
    )
    world.run(intake)
    assert world.rows("SELECT stage, status FROM chapter") == [("junk", "ready")], "the check completed: it goes on"


@budget(load="pure")
def test_a_list_that_does_not_move_on_ends_instead_of_looping():
    page = {
        "success": True,
        "result": {"episodeList": [{"episodeNo": 1, "episodeTitle": "Episode 1"}], "nextCursor": 5},
    }
    client = sources.Webtoons(CannedService("webtoons", {"/api/v1/": page}))  # every page answers cursor 5 again
    assert len(present(client.episodes("webtoon:1"))) == 1, "a page that does not move on ends the list, adding nothing"


@budget(load="pure")
def test_a_page_gone_after_the_first_is_an_error_not_no_list():
    first = {
        "data": {
            "episodes": [{"id": 1, "scene": 1, "title": "Episode 1"}],
            "pagination": {"page": 2, "has_next": True, "total": 2},
        }
    }
    gone = http.HttpError(404, "https://tapas.io/series/11/episodes", b"")
    client = sources.Tapas(
        CannedService("tapas", {"/series/11/episodes?page=1&": first, "/series/11/episodes?page=2&": gone})
    )
    with pytest.raises(http.HttpError):
        client.episodes("11")  # the check ends and the stored list is kept


@budget(load="pure")
def test_a_titled_episode_past_the_finale_names_its_side_story():
    items = [(1, "1. Start (Main Story Finale)", None, 1), (2, "2. After Story", None, 2)]
    platform = platforms.tapas_record("x", items, 2, "1")

    def row(key, number):
        return naming.Row(
            key=key,
            settled=False,
            kind=names.MAIN,
            number=number,
            season=None,
            src_volume=None,
            volume=None,
            volume_source=None,
            marker_title="",
            title="",
            date=None,
            order=key,
        )

    got = naming.resolve("tapas seasons", [row(0, 1.0), row(1, 2.0)], None, naming.MangaDex({}), platform)
    assert (got[1].kind, got[1].title) == (names.SIDE, "Side Story 1: After Story"), "as the bulk converter named it"


@budget(load="pure")
@pytest.mark.parametrize(
    ("stored", "chapter", "want"),
    [
        ("(S2) Ep. 63 - Megara's Scream", "63", "Megara's Scream"),
        ("(S2) Episode 45", "45", None),
        ("(S2) Episode 73", "74", None),
        ("Episode 7 Begins", "2", "Episode 7 Begins"),
        ("1. The Grand Sorcerer", "1", "The Grand Sorcerer"),
        ("Prologue", "0", "Prologue"),
        ("Day 1", "1", "Day 1"),
        ("Epilogue", "40", "Epilogue"),
        ("A New Beginning (1)", "3", "A New Beginning (1)"),
        ("The Fall [END]", "9", "The Fall"),
    ],
)
def test_a_list_title_drops_a_label_of_its_own_number_and_gives_none_when_only_a_label(stored, chapter, want):
    got = platforms.chapter_titles(platform_list([episode_record(episodes.MAIN, chapter, stored)]))
    assert got.get(chapter) == want, "SPEC 'Publishing': the list title a chapter takes"


@budget(load="pure")
def test_the_first_titled_episode_of_a_number_is_read_even_when_it_gives_no_title():
    eps = [episode_record(episodes.MAIN, "5", "(S2) Episode 5"), episode_record(episodes.MAIN, "5", "Another")]
    assert platforms.chapter_titles(platform_list(eps)) == {}, "a later episode of the number is not read"


def _open_row(number, season=None):
    return naming.Row(
        key=number,
        settled=False,
        kind=names.MAIN,
        number=number,
        season=season,
        src_volume=None,
        volume=None,
        volume_source=None,
        marker_title="",
        title="",
        date=None,
        order=int(number),
    )


@budget(load="pure")
@pytest.mark.parametrize(
    ("season", "overrides", "want"),
    [
        (None, None, "Start"),
        (2, None, ""),
        (None, {"source_titles": False}, ""),
        (None, {"source_titles": True}, "Start"),
    ],
)
def test_an_untitled_chapter_takes_its_list_title_unless_it_has_a_season_or_its_series_turns_them_off(
    season, overrides, want
):
    platform = platform_list([episode_record(episodes.MAIN, "1", "Ep. 1 - Start")])
    got = naming.resolve(None, [_open_row(1.0, season)], overrides, naming.MangaDex({}), platform)
    assert got[1.0].title == want, "SPEC 'Publishing': a seasonal chapter's number is not the list's"


@budget(load="pure")
@pytest.mark.parametrize(
    ("overrides", "want"), [(None, "Side Story 1: Snow Day"), ({"source_titles": False}, "Side Story 1")]
)
def test_source_titles_false_turns_off_a_specials_title_too(overrides, want):
    platform = platform_list([episode_record(episodes.SPECIAL, "1", "Snow Day")])
    side = dataclasses.replace(_open_row(1.0), kind=names.SIDE)
    got = naming.resolve(None, [side], overrides, naming.MangaDex({}), platform)
    assert got[1.0].title == want, (
        "SPEC 'Publishing': source_titles false takes no title from the list, specials included"
    )


@budget(load="pure")
@pytest.mark.parametrize(
    ("chapters", "want"),
    [
        ([["5", "Chapter 5"], ["5", "The Duel"], ["5", "Other Group's Title"]], {"5": "The Duel"}),
        ([["1", ""], ["2", "Two"]], {"2": "Two"}),
        ([["1", "A"], ["1.1", "B"], ["1.2", "C"], ["2.1", "D"], ["2.2", "E"]], {}),
        ([["1", "A"], ["1.5", "Extra"], ["2", "B"]], {"1": "A", "1.5": "Extra", "2": "B"}),
        (None, {}),
    ],
    ids=["first-kept-entry", "untitled-entry", "numbered-in-parts", "extras-are-no-parts", "none-stored"],
)
def test_mangadex_titles_take_each_numbers_first_kept_title_unless_the_series_is_numbered_in_parts(chapters, want):
    assert naming.mangadex_titles(chapters) == want, "SPEC 'Publishing': MangaDex chapter titles"


@budget(load="pure")
@pytest.mark.parametrize(
    ("listed", "season", "overrides", "want"),
    [
        ("List Title", None, None, "List Title"),
        (None, None, None, "MangaDex Title"),
        (None, 2, None, ""),
        (None, None, {"source_titles": False}, ""),
    ],
    ids=["list-first", "mangadex-fills", "seasonal-none", "switched-off"],
)
def test_an_untitled_chapter_takes_its_list_title_else_mangadexs(listed, season, overrides, want):
    eps = [episode_record(episodes.MAIN, "1", listed)] if listed else []
    md = naming.MangaDex({}, {"1": "MangaDex Title"})
    got = naming.resolve(None, [_open_row(1.0, season)], overrides, md, platform_list(eps))
    assert got[1.0].title == want, "SPEC 'Publishing': own title, list title, MangaDex title"


@budget(load="pure")
def test_a_side_story_takes_no_mangadex_title():
    side = dataclasses.replace(_open_row(1.0), kind=names.SIDE)
    got = naming.resolve(None, [side], None, naming.MangaDex({}, {"1": "MangaDex Title"}), None)
    assert got[1.0].title == "Side Story 1", "MangaDex titles main chapters only"


@budget(load="pure")
@pytest.mark.parametrize(
    ("stored", "chapter", "want"),
    [
        ("(S2) The Awakening", "63", "The Awakening"),
        ("(S2) Episode 7 Begins", "2", "Episode 7 Begins"),
        ("(S2)", "63", ""),
    ],
)
def test_entry_title_strips_season_tag_even_without_matching_episode_label(stored, chapter, want):
    """M7: entry_title passes stripped rest to clean_marker_title even when no own-number label matches."""
    assert platforms.entry_title(stored, chapter) == want


@budget(load="pure")
@pytest.mark.parametrize(
    ("raw", "want"),
    [
        (None, None),
        ("", None),
        ("None", None),
        ("01", "1"),
        ("00", "0"),
        ("17.50", "17.5"),
        ("3.0", "3"),
        ("1.05", "1.05"),
        ("Prologue", "Prologue"),
    ],
)
def test_episodes_norm_number_handles_zeros_none_and_non_numeric(raw, want):
    """Checks episodes.norm_number strips leading/trailing zeros, maps empty/None to None, and keeps text."""
    assert episodes.norm_number(raw) == want


@budget(load="pure")
@pytest.mark.parametrize(
    ("raw", "want"),
    [
        (None, (episodes.MAIN, None, "")),
        ("Special Announcement", (episodes.NON_CHAPTER, None, "Special Announcement")),
        ("SE 1. Puppy", (episodes.SPECIAL, "1", "Puppy")),
        ("Bonus: Side", (episodes.SPECIAL, None, "Side")),
        ("Ep. 3 - Title", (episodes.MAIN, "3", "Title")),
        ("4. Numbered", (episodes.MAIN, "4", "Numbered")),
    ],
)
def test_episodes_classify_handles_specials_non_chapter_numbered_and_none(raw, want):
    """Verifies episodes.classify handles None, special+non-chapter overlap, numbered specials, and main labels."""
    assert episodes.classify(raw) == want


@budget(load="pure")
def test_episodes_gaps_handles_number_and_chapter_keys_empty_fractional_and_specials():
    """Checks episodes.gaps for empty input, site-number key with non-chapters, and chapter key."""
    assert episodes.gaps([], "number") == []
    built = episodes.build(
        [
            (2, "Notice: Hiatus", None, None),
            (4, "Ep. 1 - One", None, None),
            (5, "Ep. 1.5 - Half", None, None),
            (6, "SE 2 - Special", None, None),
            (7, "Ep. 3 - Three", None, None),
        ]
    )
    assert episodes.gaps(built, "number") == [1, 3], "site-number gaps include non-chapters in have"
    assert episodes.gaps(built, "chapter") == [2], "chapter gaps count whole main chapters only"


@budget(load="pure")
def test_episodes_build_handles_majority_threshold_titles_specials_and_season_line():
    """Checks 50% numbered threshold, title tidying, unnumbered own-number rejection, specials, and SeasonLine."""
    # Exact 50% numbered (2 of 4): unnumbered_are_chapters is False -> unnumbered posts become NON_CHAPTER
    half = episodes.build(
        [
            (1, "Ep. 1 -  Double   Space  - ", "2026-01-01", 101),
            (2, "Ep. 2 - Chapter 2", "2026-01-02", 102),
            (3, "Unnumbered Interlude", "2026-01-03", 103),
            (4, None, "2026-01-04", 104),
        ]
    )
    assert [e["kind"] for e in half] == [episodes.MAIN, episodes.MAIN, episodes.NON_CHAPTER, episodes.NON_CHAPTER]
    assert half[0]["title"] == "Double Space"
    assert half[0]["raw_title"] == "Ep. 1 -  Double   Space  -"
    assert half[0]["date"] == "2026-01-01"
    assert half[0]["id"] == 101
    assert half[1]["title"] is None, "bare label left over on MAIN carries no title"

    # Unnumbered series (<50% numbered): unnumbered posts are MAIN; bogus label "Episode 7 Begins" keeps raw title
    unnumbered = episodes.build(
        [
            (1, "The Beginning (Season 2 Premiere)", None, None),
            (2, "Episode 7 Begins", None, None),
            (3, "Season Finale!", None, None),
            (4, "SE 02 - Extra", None, None),
            (5, "Main Story Finale", None, None),
        ]
    )
    assert [e["chapter"] for e in unnumbered[:3]] == ["1", "2", "3"]
    assert unnumbered[1]["title"] == "Episode 7 Begins", "non-own label stays in title"
    assert unnumbered[2]["title"] is None, "bare marker leaves no title"
    assert unnumbered[2]["season_marker"] == {"type": "end", "season": 2}, "bare finale closes started season 2"
    assert unnumbered[3]["chapter"] == "2"
    assert unnumbered[4]["season_marker"] == {"type": "main_end", "season": None}


@budget(load="pure")
def test_episodes_season_breaks_handles_ranges_duplicates_main_end_and_side_stories():
    """Checks season_breaks for start-only markers, non-advancing ends, main_end closing, and side ranges."""
    assert episodes.read_markers(None) == []
    assert episodes.season_breaks(episodes.build([(1, "Ep. 1 - Plain", None, None)])) == []

    # Start-only marker produces 1 open range with season 1
    start_only = episodes.build([(1, "Ep. 1 - Start (Season 1 Premiere)", None, None), (2, "Ep. 2 - Next", None, None)])
    assert episodes.season_breaks(start_only) == [{"season": 1, "first": "1", "last": None, "side": False}]

    # Duplicate/non-advancing season end is skipped; subsequent seasons advance cleanly
    dup_ends = episodes.build(
        [
            (1, "Ep. 1", None, None),
            (2, "Ep. 2 (Season 1 Finale)", None, None),
            (3, "Notice (Season 2 Finale)", None, None),
            (4, "Ep. 3 (Season 3 Finale)", None, None),
            (5, "Ep. 4", None, None),
        ]
    )
    assert episodes.season_breaks(dup_ends) == [
        {"season": 1, "first": "1", "last": "2", "side": False},
        {"season": 3, "first": "3", "last": "3", "side": False},
        {"season": 4, "first": "4", "last": None, "side": False},
    ]

    # Main Story Finale without prior end closes season 1; chapters after it are side=True
    main_only = episodes.build(
        [
            (1, "Ep. 1", None, None),
            (2, "Ep. 2 (Main Story Finale)", None, None),
            (3, "Ep. 3 - Aftermath", None, None),
        ]
    )
    assert episodes.season_breaks(main_only) == [
        {"season": 1, "first": "1", "last": "2", "side": False},
        {"season": 2, "first": "3", "last": None, "side": True},
    ]

    # Main Story Finale on same chapter as Season 1 Finale does not add a duplicate season 2 end
    same_end = episodes.build(
        [
            (1, "Ep. 1", None, None),
            (2, "Ep. 2 (Season 1 Finale)", None, None),
            (3, "Notice (Main Story Finale)", None, None),
            (4, "Ep. 3 - Side", None, None),
        ]
    )
    assert episodes.season_breaks(same_end) == [
        {"season": 1, "first": "1", "last": "2", "side": False},
        {"season": 2, "first": "3", "last": None, "side": True},
    ]
