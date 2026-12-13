"""Phase 10.12: R8 unnumbered download date placement and A5 volume/numbering gap reporting."""

import json
from contextlib import closing

import pytest

from manga_pipeline import chapter_names, db, intake, names, status
from manga_pipeline.metadata import naming

from tests import base_cfg
from tests.timing import budget
from tests.world import World, cbz


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


# ---------------------------------------------------------------- R8: unnumbered date placement


@budget(load="pure")
def test_place_by_date_slots_between_neighbours_before_first_and_after_last():
    existing = [(1.0, "2024-01-01"), (2.0, "2024-01-15"), (3.0, "2024-02-01")]
    assert names.place_by_date(existing, "2024-01-10") == "1.5", "between ch 1 and ch 2 -> 1.5"
    assert names.place_by_date([*existing, (1.5, "2024-01-08")], "2024-01-10") == "1.75", (
        "with 1.5 taken, next decimal slot between 1.5 and 2 is 1.75"
    )
    assert names.place_by_date([*existing, (1.0, None)], "2024-01-10") == "1.5", (
        "duplicate chapter number 1.0 does not collapse hi onto lo"
    )
    assert names.place_by_date(existing, "2024-02-15") == "4", "after last dated chapter -> next integer"
    assert names.place_by_date(existing, "2023-12-01") == "0.5", "before first dated chapter -> 0.5"
    assert names.place_by_date([(1.0, None), (2.0, None)], "2024-01-10") is None, "no dated chapters -> None"


@budget(load="pure")
@pytest.mark.parametrize(
    "existing",
    [
        [(1.0, "2020-01-01"), (2.0, None), (3.0, None)],  # the newest chapters are undated
        [(1.0, "2022-01-01"), (2.0, "2020-01-01"), (3.0, None)],  # dates out of number order
    ],
)
def test_place_by_date_after_every_dated_chapter_is_the_next_integer(existing):
    """SPEC "Validation": dated after all dated chapters -> the next integer after the last chapter, dated or not."""
    assert names.place_by_date(existing, "2023-01-01") == "4", "after every dated chapter -> next integer after 3"


@budget(load="pure")
def test_place_by_date_on_the_newest_dated_chapter_s_day_is_after_it_not_after_all():
    """Dated the same day as the newest dated chapter is not after it: placed after it, before the undated ones."""
    existing = [(1.0, "2020-01-01"), (2.0, "2021-01-01"), (3.0, None)]
    assert names.place_by_date(existing, "2021-01-01") == "2.5", "a tie is placed after its same-day neighbour"


@budget(5.0, load="db")
def test_a_side_labelled_unnumbered_download_placed_by_date_passes_validate(world):
    world.kavita_series(
        "Charlotte Has Five Disciples",
        bulk=(
            ("Ch.188.cbz", "Grp_Chapter 188", "188"),
            ("Ch.189.cbz", "Grp_Chapter 189", "189"),
        ),
    )
    manga_id = world.manga("Charlotte Has Five Disciples")
    world.download(manga_id, "Chapter 190", data=cbz(seed="ch190"))
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE published_file SET comicinfo_date = '2023-08-01' WHERE comicinfo_number = '188'")
        conn.execute("UPDATE published_file SET comicinfo_date = '2023-08-15' WHERE comicinfo_number = '189'")
    epilogue_ci = b"<ComicInfo><Title>Epilogue</Title><Year>2023</Year><Month>8</Month><Day>8</Day></ComicInfo>"
    world.download(manga_id, "Epilogue", data=cbz(seed="epilogue", comicinfo=epilogue_ci))
    world.run(intake)
    assert world.rows("SELECT stage, status, number FROM chapter WHERE download_path LIKE '%Epilogue%'") == [
        ("junk", "ready", 188.5)
    ], "placed as a main chapter, its file's side label is not a different chapter"


@budget(5.0, load="db")
def test_unnumbered_download_with_comicinfo_date_places_between_neighbours_and_resolves(world):
    """Charlotte's 'Main Story Finale' (unnumbered, dated) places at a decimal between neighbours."""
    world.kavita_series(
        "Charlotte Has Five Disciples",
        bulk=(
            ("Ch.188.cbz", "Grp_Chapter 188", "188"),
            ("Ch.189.cbz", "Grp_Chapter 189", "189"),
        ),
    )
    manga_id = world.manga("Charlotte Has Five Disciples")
    # Seed baseline and publish dates on Ch.188 and Ch.189 via an initial numbered download.
    world.download(manga_id, "Chapter 190", data=cbz(seed="ch190"))
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE published_file SET comicinfo_date = '2023-08-01' WHERE comicinfo_number = '188'")
        conn.execute("UPDATE published_file SET comicinfo_date = '2023-08-15' WHERE comicinfo_number = '189'")

    # Unnumbered "Main Story Finale" dated between 188 and 189 -> placed as 188.5, passes validate, resolves in naming.
    finale_ci = b"<ComicInfo><Title>Main Story Finale</Title><Year>2023</Year><Month>8</Month><Day>8</Day></ComicInfo>"
    world.download(manga_id, "Main Story Finale", data=cbz(seed="finale", comicinfo=finale_ci))
    world.run(intake)

    rows = world.rows(
        "SELECT id, stage, status, number, notes FROM chapter WHERE download_path LIKE '%Main Story Finale%'"
    )
    assert len(rows) == 1, "finale chapter created"
    ch_id, stage, ch_status, num, notes = rows[0]
    assert (stage, ch_status) == ("junk", "ready"), "date-placed unnumbered chapter passes discover and validate"
    assert num == 188.5, "placed at 188.5 between dated ch 188 and ch 189"
    assert any("placed as chapter 188.5 by ComicInfo date 2023-08-08" in n for n in json.loads(notes)), (
        "placement recorded in chapter notes"
    )
    with closing(db.connect(world.cfg)) as conn:
        series = db.one_row(conn, "SELECT * FROM series WHERE id = 1")
        resolved = chapter_names.resolve(world.context(conn, "export"), series)
    assert ch_id in resolved, "date-placed chapter resolves cleanly in chapter_names"
    assert resolved[ch_id].number == 188.5, "resolved number keeps 188.5"

    # Unnumbered download WITHOUT a ComicInfo date still goes to needs_human.
    world.download(manga_id, "Mystery Special", data=cbz(seed="mystery"))
    world.run(intake)
    ((m_stage, m_status),) = world.rows(
        "SELECT stage, status FROM chapter WHERE download_path LIKE '%Mystery Special%'"
    )
    assert (m_stage, m_status) == ("discover", "needs_human"), "undated unnumbered download stays needs_human"


@budget(5.0, load="db")
@pytest.mark.parametrize(
    "s1_prefix",
    ["Grp_S1 Chapter", "Grp_Chapter"],
    ids=["tagged-s1", "untagged-s1"],
)
def test_unnumbered_download_date_placement_filters_to_its_season(world, s1_prefix):
    """An unnumbered 'S2 - Interlude' dated between S2 1 and S2 2 places as S2 1.5, ignoring S1 1-3."""
    world.kavita_series(
        "Seasonal Story",
        bulk=(
            ("Vol.1 Ch.1.cbz", f"{s1_prefix} 1", "1"),
            ("Vol.1 Ch.2.cbz", f"{s1_prefix} 2", "2"),
            ("Vol.1 Ch.3.cbz", f"{s1_prefix} 3", "3"),
            ("Vol.2 Ch.1.cbz", "Grp_S2 - Chapter 1", "1"),
            ("Vol.2 Ch.2.cbz", "Grp_S2 - Chapter 2", "2"),
        ),
    )
    manga_id = world.manga("Seasonal Story")
    world.download(manga_id, "S2 - Chapter 3", data=cbz(seed="s2ch3"))
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        for path_part, date in (
            ("Vol.1 Ch.1.cbz", "2024-01-01"),
            ("Vol.1 Ch.2.cbz", "2024-01-08"),
            ("Vol.1 Ch.3.cbz", "2024-01-15"),
            ("Vol.2 Ch.1.cbz", "2024-02-01"),
            ("Vol.2 Ch.2.cbz", "2024-02-15"),
        ):
            conn.execute(
                "UPDATE published_file SET comicinfo_date = %s WHERE library_path LIKE %s",
                (date, f"%{path_part}"),
            )
    interlude_ci = b"<ComicInfo><Title>Interlude</Title><Year>2024</Year><Month>2</Month><Day>8</Day></ComicInfo>"
    world.download(manga_id, "S2 - Interlude", data=cbz(seed="interlude", comicinfo=interlude_ci))
    world.run(intake)
    ((stage, status_val, number, identity),) = world.rows(
        "SELECT stage, status, number, identity FROM chapter WHERE download_path LIKE '%Interlude%'"
    )
    assert (stage, status_val) == ("junk", "ready"), "placed S2 unnumbered chapter passes discover and validate"
    assert number == 1.5, "placed at 1.5 between S2 1 and S2 2, not 4 after S1 3"
    assert names.read_identity(identity)[1] == "2", "placed chapter keeps season 2"


# ---------------------------------------------------------------- A5: volume and numbering gaps


@budget(load="pure")
def test_series_gaps_detects_all_four_gap_kinds_and_skips_volume_restarts():
    chapters: list[naming.GapChapter] = [
        {"number": 1.0, "volume": 1.0, "marker_title": "Ch.1", "season": None},
        {"number": 2.0, "volume": 1.0, "marker_title": "Ch.2", "season": None},
        {"number": 5.0, "volume": None, "marker_title": "Ch.5 (S2 Start)", "season": 2},
        {"number": 6.0, "volume": None, "marker_title": "Ch.6", "season": None},
    ]
    md_vols = {"1": 1.0, "2": 2.0, "3": 1.0}  # vol 1 after vol 2 -> out of order
    gaps = naming.series_gaps(chapters, md_vols)
    assert gaps == [
        "chapters without volume: 5-6",
        "mangadex volumes out of order: ch 3 (vol 1) after ch 2 (vol 2)",
        "season without marker: S1",
        "missing main chapters: 3-4",
    ], f"unexpected gaps: {gaps}"

    # Per-volume numbering restarts (Vol.1 Ch.1, Vol.2 Ch.1) report no false cross-volume gaps,
    # while still catching real gaps inside a volume (Vol.2 Ch.1, Vol.2 Ch.3 -> missing Vol.2 2).
    restarting: list[naming.GapChapter] = [
        {"number": 1.0, "volume": 1.0, "marker_title": "Ch.1", "season": None},
        {"number": 1.0, "volume": 2.0, "marker_title": "Ch.1", "season": None},
    ]
    assert naming.series_gaps(restarting) == [], "contiguous volume-restarting series has no gaps"
    restarting_gap = [*restarting, {"number": 3.0, "volume": 2.0, "marker_title": "Ch.3", "season": None}]
    assert naming.series_gaps(restarting_gap) == ["missing main chapters: Vol.2 2"], (
        "real gap inside a restarting volume is still reported"
    )


@budget(5.0, load="db")
def test_status_reports_numbering_and_volume_gaps(world):
    world.kavita_series(
        "Gappy Series",
        bulk=(
            ("Vol.1 Ch.1.cbz", "Grp_Chapter 1 (S1 END)", "1"),
            ("Ch.4.cbz", "Grp_S2 Chapter 4", "4"),
        ),
    )
    world.download(world.manga("Gappy Series"), "Chapter 5")
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE published_file SET comicinfo_volume = '1', comicinfo_title = 'Title Without Marker' "
            "WHERE comicinfo_number = '1'"
        )
        conn.execute("UPDATE published_file SET comicinfo_volume = NULL WHERE comicinfo_number = '4'")
        # A side story (left out of the gaps) and an out-of-order MD aggregate.
        conn.execute(
            """INSERT INTO published_file
            (library_path, series_id, identity, state, comicinfo_number, comicinfo_volume, kind, origin)
            VALUES ('library/Gappy Series/Side.cbz', 1, '["", null, "side", "1", ""]',
                'confirmed', '1', NULL, 'side', 'bulk')"""
        )
        agg = {
            "volumes": {
                "2": {"volume": "2", "chapters": {"2": {"chapter": "2"}}},
                "1": {"volume": "1", "chapters": {"1": {"chapter": "1"}, "3": {"chapter": "3"}}},
            }
        }
        conn.execute(
            """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
            VALUES (1, 'mangadex', 'aggregate', %s::jsonb, 'h', '2026-01-01T00:00:00+00:00')
            ON CONFLICT (series_id, source, kind) DO UPDATE SET payload = excluded.payload""",
            (json.dumps(agg),),
        )
    with closing(db.connect(world.cfg)) as conn:
        lines = status.report(conn, base_cfg()["workflow"]["attempt_limit"])
    idx = lines.index("Numbering and volume gaps:")
    section = lines[idx + 1]
    assert "Gappy Series" in section, f"expected Gappy Series in gaps section, got {section!r}"
    assert "chapters without volume: 4" in section, "unvolumed chapter reported (the side story left out)"
    assert "mangadex volumes out of order: ch 3 (vol 1) after ch 2 (vol 2)" in section, "MD order anomaly reported"
    assert "season without marker" not in section, "source_name (S1 END) marker kept despite non-empty comicinfo_title"
    assert "missing main chapters: 2-3" in section, "missing main chapters 2-3 reported"
