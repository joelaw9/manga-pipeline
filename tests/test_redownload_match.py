"""redownload.pick_manga and pick_chapter (SPEC "Bad downloads").

Which search hit is the series and which chapter of another source is ours, over hand-built Suwayomi replies.
"""

import pytest

from manga_pipeline import names, redownload
from manga_pipeline.replies import suwayomi

from tests.builders import present
from tests.timing import budget


def hit(manga_id, title) -> suwayomi.Manga:
    """Return a search hit: a manga of the source, not in the library."""
    return {
        "id": manga_id,
        "title": title,
        "status": "ONGOING",
        "url": f"/manga/{manga_id}",
        "description": None,
        "inLibrary": False,
        "sourceId": "1",
        "source": None,
        "trackRecords": {"nodes": []},
    }


def rows(names_, scanlator=None, start=1):
    """Suwayomi chapter rows named names_ ([name] or [(scanlator, name)])."""
    out = []
    for i, n in enumerate(names_, start):
        group, name = n if isinstance(n, tuple) else (scanlator, n)
        out.append({"id": i, "name": name, "scanlator": group})
    return out


def reference(chapters):
    """Return the numbering reference pick_chapter takes of Suwayomi chapter rows."""
    return [redownload.numbering(row) for row in chapters]


def chapter_of(stem):
    """Return the identity and number pick_chapter takes of our chapter, named stem."""
    item = names.parse(stem)
    return names.identity(item), float(present(item.number))


# --- the series


@budget(load="pure")
def test_the_hit_whose_title_equals_a_known_name_is_the_series():
    hits = [hit(1, "Solo Leveling: Ragnarok"), hit(2, "SOLO LEVELING"), hit(3, "Solo Levelling")]
    assert present(redownload.pick_manga(hits, ["Solo Leveling"]))["id"] == 2, "letters and digits, lower-cased, equal"


@budget(load="pure")
def test_two_exact_hits_are_not_confident():
    assert redownload.pick_manga([hit(1, "Solo Leveling"), hit(2, "solo-leveling")], ["Solo Leveling"]) is None


@budget(load="pure")
def test_a_lone_near_title_is_the_series_when_every_other_hit_is_far_below():
    hits = [hit(1, "The Beginning After the End."), hit(2, "Beginning")]
    assert redownload.pick_manga(hits, ["The Beginning After The End (Official)"]) is None, "ratio below 90"
    hits = [hit(1, "Omniscient Reader Viewpoint"), hit(2, "Omniscient Reader")]
    assert present(redownload.pick_manga(hits, ["Omniscient Reader's Viewpoint"]))["id"] == 1, "ratio 98, runner-up 76"
    close = [hit(1, "Omniscient Reader Viewpoint"), hit(2, "Omniscient Readers Viewpoin")]
    assert redownload.pick_manga(close, ["Omniscient Reader's Viewpoint"]) is None, "a runner-up within 10 is unsure"


@budget(load="pure")
def test_no_hit_no_series():
    assert redownload.pick_manga([], ["Solo Leveling"]) is None


# --- the chapter


ORIGINAL = rows([f"Chapter {n}" for n in range(1, 21)])


@budget(load="pure")
def test_the_chapter_with_our_number_is_ours_when_the_numbering_agrees():
    other = rows([f"Ch. {n}" for n in range(1, 21)], start=100)
    found = present(redownload.pick_chapter(*chapter_of("Chapter 12"), reference(ORIGINAL), other))
    assert found["name"] == "Ch. 12", "the same season, side label and number, whatever the label or title"


@budget(load="pure")
def test_a_chapter_numbered_with_2_readings_is_never_picked_for_the_shorter_decimal():
    ours = rows([f"Chapter {n}" for n in range(1, 21)] + ["Chapter 12.1"])
    other = rows([f"Ch. {n}" for n in range(1, 21)] + ["Ch. 12.10"], start=100)
    assert redownload.pick_chapter(*chapter_of("Chapter 12.1"), reference(ours), other) is None, (
        "12.10 is not chapter 12.1"
    )
    with_ours = rows([f"Ch. {n}" for n in range(1, 21)] + ["Ch. 12.10", "Ch. 12.1"], start=100)
    assert (
        present(redownload.pick_chapter(*chapter_of("Chapter 12.1"), reference(ours), with_ours))["name"] == "Ch. 12.1"
    )


@budget(load="pure")
def test_numbering_that_does_not_agree_is_not_confident():
    other = rows([f"Chapter {n}" for n in range(30, 50)], start=100)  # another numbering (absolute vs per season)
    other += rows(["Chapter 12"], start=500)
    assert redownload.pick_chapter(*chapter_of("Chapter 12"), reference(ORIGINAL), other) is None


@budget(load="pure")
def test_neighbours_with_unlike_titles_disagree():
    ours = rows([f"Chapter {n} - Title {n}" for n in range(1, 21)])
    shifted = rows([f"Chapter {n} - Title {n + 1}" for n in range(1, 21)], start=100)  # off by 1 in content
    assert redownload.pick_chapter(*chapter_of("Chapter 12 - Title 12"), reference(ours), shifted) is None
    same = rows([f"Chapter {n} - Title {n}" for n in range(1, 21)], start=100)
    assert present(redownload.pick_chapter(*chapter_of("Chapter 12 - Title 12"), reference(ours), same))["id"] == 111


@budget(load="pure")
def test_fewer_than_3_neighbours_are_not_enough():
    ours = rows(["Chapter 1", "Chapter 2", "Chapter 3"])
    other = rows(["Chapter 1", "Chapter 2", "Chapter 3"], start=100)
    assert redownload.pick_chapter(*chapter_of("Chapter 2"), reference(ours), other) is None, (
        "only 2 other chapters to compare"
    )


@budget(load="pure")
def test_duplicate_uploads_of_one_neighbour_key_count_as_one_neighbour():
    """3 uploads of 1 neighbour key are deduplicated to 1 neighbour, below MIN_NEIGHBOURS."""
    ours = rows([("GrpA", "Chapter 4"), ("GrpB", "Chapter 4"), ("GrpC", "Chapter 4"), ("GrpA", "Chapter 5")])
    other = rows(["Chapter 4", "Chapter 5"], start=100)
    assert redownload.pick_chapter(*chapter_of("Chapter 5"), reference(ours), other) is None, (
        "3 uploads of 1 neighbour key must not satisfy MIN_NEIGHBOURS"
    )


@budget(load="pure")
def test_untitled_upload_on_neighbour_key_does_not_bypass_conflicting_title():
    """When both sides have a titled upload for a neighbour key, an untitled upload does not force agreement."""
    ours = rows(
        [
            ("GrpA", "Chapter 2 - Dawn"),
            ("GrpB", "Chapter 2"),
            ("GrpA", "Chapter 3 - Noon"),
            ("GrpA", "Chapter 4 - Dusk"),
            ("GrpA", "Chapter 5"),
        ]
    )
    other = rows(
        [
            "Chapter 2 - Completely Different",
            "Chapter 3 - Noon",
            "Chapter 4 - Dusk",
            "Chapter 5",
        ],
        start=100,
    )
    assert redownload.pick_chapter(*chapter_of("Chapter 5"), reference(ours), other) is None, (
        "only 2 of 3 neighbours agree when Chapter 2's titles conflict despite an untitled upload"
    )


@budget(load="pure")
def test_another_season_with_the_same_number_is_not_ours():
    ours = rows([f"S2 Chapter {n}" for n in range(1, 21)])
    other = rows([f"S1 Chapter {n}" for n in range(1, 21)], start=100)
    other += rows([f"S2 Chapter {n}" for n in range(1, 21)], start=200)
    found = present(redownload.pick_chapter(*chapter_of("S2 Chapter 5"), reference(ours), other))
    assert found["name"] == "S2 Chapter 5"


@budget(load="pure")
def test_an_aggregator_row_per_group_prefers_our_scanlator_else_dominant_group():
    groups = [(g, f"Chapter {n}") for n in range(1, 21) for g in ("Official", "Fan Group")]
    other = rows(groups, start=100)
    found = present(
        redownload.pick_chapter(
            *chapter_of("Fan Group_Chapter 12"),
            reference(rows([("Fan Group", f"Chapter {n}") for n in range(1, 21)])),
            other,
        )
    )
    assert (found["scanlator"], found["name"]) == ("Fan Group", "Chapter 12"), "exact non-empty scanlator wins"
    fallback = present(redownload.pick_chapter(*chapter_of("Other_Chapter 12"), reference(ORIGINAL), other))
    assert (fallback["scanlator"], fallback["name"]) == ("Official", "Chapter 12"), (
        "tied coverage breaks by earliest first numbered appearance in source order"
    )


@budget(load="pure")
def test_dominant_scanlator_beats_earlier_minority_and_ignores_unnumbered_rows():
    """A scanlator covering more numbered keys wins over an earlier minority group, and notices do not inflate count."""
    other = rows(
        [
            ("Minor", "Notice 1"),
            ("Minor", "Notice 2"),
            ("Minor", "Notice 3"),
            ("Minor", "Notice 4"),
            ("Minor", "Notice 5"),
            ("Minor", "Chapter 12"),
            *[("Major", f"Chapter {n}") for n in range(1, 21)],
        ],
        start=100,
    )
    found = present(redownload.pick_chapter(*chapter_of("Other_Chapter 12"), reference(ORIGINAL), other))
    assert (found["scanlator"], found["name"]) == ("Major", "Chapter 12"), (
        "dominant scanlator by distinct numbered keys beats earlier minority group despite its unnumbered notices"
    )


@budget(load="pure")
def test_equal_coverage_tie_uses_manga_wide_first_seen_not_per_chapter_order():
    """Two equal-coverage scanlators pick the same winner on every chapter even when upload order flips."""
    chaps = []
    for n in range(1, 21):
        pair = [("Violet", f"Chapter {n}"), ("Valir", f"Chapter {n}")]
        chaps.extend(pair if n % 2 else reversed(pair))
    other = rows(chaps, start=100)
    odd = present(redownload.pick_chapter(*chapter_of("Other_Chapter 11"), reference(ORIGINAL), other))
    even = present(redownload.pick_chapter(*chapter_of("Other_Chapter 12"), reference(ORIGINAL), other))
    assert (odd["scanlator"], even["scanlator"]) == ("Violet", "Violet"), (
        "manga-wide first_seen keeps equal-coverage winner consistent instead of alternating per chapter"
    )


@budget(load="pure")
def test_empty_our_scanlator_uses_dominant_scanlator_not_stray_unattributed_upload():
    """An unattributed source chapter (empty scanlator) picks the dominant group over a 1-chapter None upload."""
    other = rows(
        [(None, "Chapter 12"), *[("Delta", f"Chapter {n}") for n in range(1, 21)]],
        start=100,
    )
    found = present(redownload.pick_chapter(*chapter_of("Chapter 12"), reference(ORIGINAL), other))
    assert (found["scanlator"], found["name"]) == ("Delta", "Chapter 12"), (
        "empty scanlator falls through to dominant scanlator rather than matching a stray scanlator=None row"
    )


@budget(load="pure")
def test_same_scanlator_ambiguity_and_volume_prefixes_are_refused():
    """Multiple rows under 1 scanlator (exact, dominant, or single-scanlator colon prefixes) return None."""
    # Single scanlator with colon-prefixed volume restarts (scanlator=None)
    vol_restarts = rows(
        [
            *[f"Chapter {n}" for n in range(1, 12)],
            "Vol. 1: Chapter 12",
            "Vol. 2: Chapter 12",
            *[f"Chapter {n}" for n in range(13, 21)],
        ],
        start=100,
    )
    assert redownload.pick_chapter(*chapter_of("Other_Chapter 12"), reference(ORIGINAL), vol_restarts) is None, (
        "single-scanlator Vol. 1 / Vol. 2 prefixes must not be mistaken for 2 distinct scanlators"
    )

    # Exact scanlator match with 2 rows (e.g. KSBD pages or split parts)
    same_exact = rows(
        [
            *[("Grp", f"Chapter {n}") for n in range(1, 21)],
            ("Grp", "Chapter 12 - Part B"),
        ],
        start=100,
    )
    assert redownload.pick_chapter(*chapter_of("Grp_Chapter 12"), reference(ORIGINAL), same_exact) is None, (
        "2 rows under our own scanlator stay ambiguous"
    )

    # Winning dominant scanlator itself has 2 rows alongside a minority scanlator
    dominant_dup = rows(
        [
            *[("Lily", f"Chapter {n}") for n in range(1, 21)],
            ("Lily", "Chapter 12 - Extra"),
            ("Other", "Chapter 12"),
        ],
        start=100,
    )
    assert redownload.pick_chapter(*chapter_of("Foreign_Chapter 12"), reference(ORIGINAL), dominant_dup) is None, (
        "2 rows under the winning dominant scanlator stay refused even when a minority group also lists the key"
    )


@budget(load="pure")
def test_unnumbered_multi_row_key_returns_none_without_keyerror():
    """Unnumbered multi-row ties return None even when a scanlator lists only unnumbered rows."""
    other = rows(
        [
            ("NoticeOnly", "Notice"),
            ("Main", "Notice"),
            *[("Main", f"Chapter {n}") for n in range(1, 10)],
        ],
        start=100,
    )
    unnumbered_id = names.identity(names.parse("Notice"))
    assert redownload.pick_chapter(unnumbered_id, 0.0, reference(ORIGINAL), other) is None, (
        "multi-row unnumbered keys must return None without KeyError"
    )


@budget(load="pure")
def test_exact_scanlator_match_handles_colon_prefixed_chapter_names():
    """A non-dominant scanlator with a colon prefix before Chapter N still matches its own identity."""
    other = rows(
        [
            *[("Dominant", f"Chapter {n}") for n in range(1, 21)],
            ("Fan Group", "Arc 1: Chapter 12"),
        ],
        start=100,
    )
    ours_id, ours_num = redownload.numbering(rows([("Fan Group", "Arc 1: Chapter 12")])[0])
    found = present(redownload.pick_chapter(ours_id, present(ours_num), reference(ORIGINAL), other))
    assert (found["scanlator"], found["name"]) == ("Fan Group", "Arc 1: Chapter 12"), (
        "colon-prefixed chapter name still matches its own non-dominant scanlator"
    )


@budget(load="pure")
def test_preferred_by_key_matches_dominant_scanlator_ranking():
    """preferred_by_key applies all 3 tie-breakers (coverage, manga-wide first_seen, first row) and skips notices."""
    chaps = rows(
        [
            ("Minor", "Chapter 1"),
            ("Major", "Chapter 1"),  # id 101: first Major upload for Ch. 1
            ("Major", "Chapter 1"),  # id 102: duplicate Major upload for Ch. 1
            ("Major", "Chapter 2"),
            ("Minor", "Notice"),
        ],
        start=100,
    )
    pref = redownload.preferred_by_key(chaps)
    assert set(pref) == {(None, "", "1"), (None, "", "2")}, "only numbered keys are included"
    assert (pref[(None, "", "1")]["scanlator"], pref[(None, "", "1")]["id"]) == ("Major", 101), (
        "dominant scanlator beats earlier minority row, and duplicate rows under the winner keep first in source order"
    )

    tied = rows(
        [
            ("GroupA", "Chapter 1"),
            ("GroupB", "Chapter 1"),
            ("GroupB", "Chapter 2"),
            ("GroupA", "Chapter 2"),
        ],
        start=200,
    )
    pref_tied = redownload.preferred_by_key(tied)
    assert (pref_tied[(None, "", "1")]["scanlator"], pref_tied[(None, "", "2")]["scanlator"]) == (
        "GroupA",
        "GroupA",
    ), "equal-coverage scanlators break ties consistently by manga-wide first appearance"


@budget(load="pure")
@pytest.mark.parametrize(
    ("titles", "want"),
    [(["Alpha", "alpha!", "Beta", "!!"], [1, 2]), (["Beta", "Gamma"], [])],
    ids=["key-equal-in-order", "none"],
)
def test_exact_hits_are_the_hits_whose_title_keys_to_a_known_name(titles, want):
    hits = [hit(i + 1, t) for i, t in enumerate(titles)]
    got = [h["id"] for h in redownload.exact_hits(hits, ["Alpha", "!"])]
    assert got == want, "a title equal to a known name by names.key, in the hits' order; an empty key matches nothing"
