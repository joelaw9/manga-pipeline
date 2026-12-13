"""Series fields from stored records (SPEC "Metadata", Series fields)."""

from typing import TYPE_CHECKING

import pytest

from manga_pipeline.metadata import merge, tags

from tests.builders import anilist_media, series_records
from tests.timing import budget

if TYPE_CHECKING:
    from manga_pipeline.replies.sources import AniListStaffConnection


@pytest.fixture(scope="module")
def rules():
    return tags.load()


@budget()
def test_the_summary_is_the_first_source_that_has_one_as_plain_text(rules):
    records = series_records(
        anilist=anilist_media(description=None),
        mangadex={"id": "uuid", "attributes": {"description": {"en": "**Bold** [link](http://x)\n\n---\nCredits"}}},
        mangabaka={"id": 5, "description": "Third"},
    )
    assert merge.fields(records, {}, rules).summary == "Bold link", "MangaDex next: Markdown read, cut at the rule"
    records["anilist"] = anilist_media(description="A &amp; B<br>\nC<br>\n(Source: X)")
    assert merge.fields(records, {}, rules).summary == "A & B\n\nC", "AniList first: HTML read, source note dropped"


@budget()
@pytest.mark.parametrize(
    ("rating", "comicinfo", "kavita"),
    [
        ("safe", "Everyone", 3),
        ("suggestive", "Teen", 8),
        ("erotica", "Mature 17+", 10),
        ("pornographic", "Adults Only 18+", 13),
    ],
)
def test_the_age_rating_maps_mangabakas_content_rating(rules, rating, comicinfo, kavita):
    got = merge.fields(series_records(mangabaka={"id": 5, "content_rating": rating}), {}, rules)
    assert (got.age_rating, got.age_rating_kavita) == (comicinfo, kavita)


@budget()
def test_people_language_status_and_links(rules):
    staff: AniListStaffConnection = {
        "edges": [
            {"role": "Story & Art", "node": {"name": {"full": "A"}}},
            {"role": "Art", "node": {"name": {"full": "B"}}},
            {"role": "Original Story", "node": {"name": {"full": "C"}}},
        ]
    }
    records = series_records(
        anilist=anilist_media(staff=staff),
        mangadex={"id": "uuid", "attributes": {"originalLanguage": "ko"}},
        mangabaka={"id": 5, "status": "hiatus", "canonical_url": "https://mangabaka.org/manhwa/5/x"},
    )
    agreed = {
        "anilist": "7",
        "mangadex": "uuid",
        "mangabaka": "5",
        "myanimelist": "9",
        "mangaupdates": str(int("4gtb06", 36)),
    }
    got = merge.fields(records, agreed, rules)
    assert (got.writers, got.pencillers) == (("A",), ("A", "B")), "roles exactly Story, Art, Story & Art"
    assert (got.language, got.status) == ("ko", 1)
    assert got.links == (
        "https://anilist.co/manga/7",
        "https://mangadex.org/title/uuid",
        "https://mangabaka.org/manhwa/5/x",
        "https://myanimelist.net/manga/9",
    ), "a source with no record (MangaUpdates here) gets no link"
    assert got.kavita_ids == {"aniListId": 7, "malId": 9, "mangaBakaId": 5}


@budget()
def test_a_markdown_summary_loses_its_closing_source_note(rules):
    records = series_records(mangabaka={"id": 5, "description": "Story here.\n\n*(Source: Yen Press)*"})
    assert merge.fields(records, {}, rules).summary == "Story here.", "the note goes, as from HTML"


@budget()
def test_no_mangabaka_link_without_a_url_or_an_agreed_id(rules):
    assert merge.fields(series_records(mangabaka={"id": 5, "status": "completed"}), {}, rules).links == ()


@budget()
@pytest.mark.parametrize(
    ("al_status", "expected"),
    [("RELEASING", 0), ("NOT_YET_RELEASED", 0), ("HIATUS", 1), ("FINISHED", 2), ("CANCELLED", 3)],
)
def test_status_falls_back_to_anilist_when_mangabaka_lacks_it(rules, al_status, expected):
    records = series_records(anilist=anilist_media(status=al_status))
    assert merge.fields(records, {}, rules).status == expected


@budget()
@pytest.mark.parametrize(
    ("md_status", "expected"),
    [("ongoing", 0), ("hiatus", 1), ("completed", 2), ("cancelled", 3)],
)
def test_status_falls_back_to_mangadex_when_mangabaka_and_anilist_lack_it(rules, md_status, expected):
    records = series_records(
        anilist=anilist_media(status=None),
        mangadex={"id": "uuid", "attributes": {"status": md_status}},
    )
    assert merge.fields(records, {}, rules).status == expected


@budget()
def test_mangabaka_status_and_age_rating_win_over_fallbacks(rules):
    records = series_records(
        mangabaka={"id": 5, "status": "hiatus", "content_rating": "safe"},
        anilist=anilist_media(status="FINISHED"),
        mangadex={"id": "uuid", "attributes": {"status": "completed", "contentRating": "erotica"}},
    )
    got = merge.fields(records, {}, rules)
    assert got.status == 1
    assert (got.age_rating, got.age_rating_kavita) == ("Everyone", 3)


@budget()
@pytest.mark.parametrize(
    ("rating", "comicinfo", "kavita"),
    [
        ("safe", "Everyone", 3),
        ("suggestive", "Teen", 8),
        ("erotica", "Mature 17+", 10),
        ("pornographic", "Adults Only 18+", 13),
    ],
)
def test_age_rating_falls_back_to_mangadex_content_rating(rules, rating, comicinfo, kavita):
    records = series_records(mangadex={"id": "uuid", "attributes": {"contentRating": rating}})
    got = merge.fields(records, {}, rules)
    assert (got.age_rating, got.age_rating_kavita) == (comicinfo, kavita)


@budget()
def test_find_duplicates_strips_rating_tags_before_digit_comparison():
    """Minor #14: [R15] vs [R19] editions are marked Duplicate while Part 1 vs Part 2 stays excluded."""
    entries: list[merge.DuplicateEntry] = [
        {"series_id": 1, "library_id": 1, "name": "My Manga [R15]", "ids": {}},
        {"series_id": 2, "library_id": 1, "name": "My Manga [R19]", "ids": {}},
        {"series_id": 3, "library_id": 1, "name": "Other Part 1", "ids": {"anilist": "77"}},
        {"series_id": 4, "library_id": 1, "name": "Other Part 2", "ids": {"anilist": "77"}},
    ]
    assert merge.find_duplicates(entries) == {1, 2}


@budget(load="pure")
def test_declined_anilist_sets_kavita_anilist_id_to_0(rules):
    """A declined AniList source (human --none) yields aniListId 0 so Kavita clears its stored AniList id and links."""
    got = merge.fields(series_records(), {}, rules, declined={"anilist"})
    assert got.kavita_ids["aniListId"] == 0, "declined AniList maps to aniListId 0"
    assert merge.fields(series_records(), {}, rules).kavita_ids["aniListId"] is None, "unknown AniList stays None"
