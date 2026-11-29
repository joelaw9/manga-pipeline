"""`series set-id` (SPEC "Source ids", "CLI")."""

from contextlib import closing

import pytest

from manga_pipeline import db, intake, workflow
from manga_pipeline.metadata import check, human

from tests.timing import budget
from tests.world import World


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def series_id(world, kavita_id):
    return world.rows("SELECT id FROM series WHERE kavita_series_id = %s", kavita_id)[0][0]


@budget(load="db")
@pytest.mark.parametrize(
    ("source", "value", "refusal"),
    [("tvdb", "1", "unknown source"), ("anilist", "abc", "is not a anilist id"), ("anilist", "5", "no series 999")],
)
def test_set_id_refuses_what_it_cannot_store(world, source, value, refusal):
    with closing(db.connect(world.cfg)) as conn, pytest.raises(workflow.Refused, match=refusal):
        human.set_id(conn, 999, source, value)


@budget(load="db")
def test_set_id_replaces_the_series_earlier_human_id(world):
    kavita_id = world.kavita_series("Solo Leveling")
    world.run(intake)
    sid = series_id(world, kavita_id)
    with closing(db.connect(world.cfg)) as conn:
        human.set_id(conn, sid, "mangaupdates", "04gtb06")
        human.set_id(conn, sid, "mangaupdates", "15")
    assert world.rows("SELECT source, origin, source_id FROM series_source_id WHERE origin = 'human'") == [
        ("mangaupdates", "human", "15")
    ]


def mangadex_record(md_id, mu_link):
    return {"id": md_id, "attributes": {"links": {"mu": mu_link}}}


@budget(load="db")
def test_set_id_makes_the_check_due_and_it_finds_again_every_id_a_search_found(world):
    wrong_md, right_md = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
    kavita_id = world.kavita_series("Solo Leveling")
    mb, md = world.sources.mangabaka, world.sources.mangadex
    mb.results["Solo Leveling"] = [{"id": 50, "title": "Solo Leveling"}]
    mb.records[("series", "50")] = {"id": 50, "source": {"anilist": {"id": 111}, "manga_updates": {"id": "aaa1"}}}
    right = {"id": 60, "source": {"anilist": {"id": 222}, "manga_updates": {"id": "bbb2"}}}
    mb.records[("anilist", "222")] = mb.records[("series", "60")] = right
    md.results["Solo Leveling"] = [mangadex_record(wrong_md, "aaa1"), mangadex_record(right_md, "bbb2")]
    world.run(intake)
    sid = series_id(world, kavita_id)
    with closing(db.connect(world.cfg)) as conn:
        human.set_id(conn, sid, "anilist", "222")
        assert sid in check.due(world.context(conn, "intake")), "set-id makes the series' check due at once"
    world.run(intake)
    found = world.rows(
        "SELECT source, origin, source_id FROM series_source_id WHERE source IN ('mangabaka', 'mangadex',"
        " 'mangaupdates') ORDER BY 1"
    )
    assert found == [
        ("mangabaka", "search", "60"),
        ("mangadex", "search", right_md),
        ("mangaupdates", "mangabaka", str(int("bbb2", 36))),
    ], "every search id is found again from the person's AniList id, MangaDex's through the new MangaUpdates link"
