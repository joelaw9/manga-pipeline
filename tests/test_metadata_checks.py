"""Metadata checks (SPEC "Metadata checks", "Source ids", "Series identification", "Suwayomi").

Run by intake for every library series, storing ids, records and covers, holding a series whose ids disagree.
"""

import json
import typing
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from manga_pipeline import db, export, intake
from manga_pipeline.clients import http
from manga_pipeline.metadata import check, human, ids, records, refresh, search

from tests.builders import add_chapter
from tests.fakes.sources import FakeMangaUpdates
from tests.pages import solid_png
from tests.timing import budget
from tests.world import World
from tests.world import cbz as world_cbz

MD = "2bdf5af2-7d55-4c03-8a1b-8b6b1b9a2b4c"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def png(width):
    return solid_png((width, 10))


def checks(world):
    return world.rows("SELECT series_id, data_version, urgent FROM series_check ORDER BY series_id")


def ids_of(world, series_id):
    return world.rows(
        "SELECT source, origin, source_id FROM series_source_id WHERE series_id = %s ORDER BY 1, 2", series_id
    )


def execute(world, sql, *params):
    with closing(db.connect(world.cfg)) as conn:
        conn.execute(sql, params)


def series_id(world, kavita_id):
    return world.rows("SELECT id FROM series WHERE kavita_series_id = %s", kavita_id)[0][0]


@budget(load="db")
def test_every_library_series_gets_a_row_and_a_first_check_finding_nothing_completes(world):
    kavita_id = world.kavita_series("Solo Leveling")
    world.run(intake)
    sid = series_id(world, kavita_id)
    assert checks(world) == [(sid, 1, False)], "a check that found nothing completes: data version 0 -> 1"
    stored = world.rows("SELECT source, kind, payload IS NULL FROM fetched WHERE series_id = %s ORDER BY 1, 2", sid)
    assert all(none for _, _, none in stored), "each source's kinds stored as not found"
    assert len(stored) == 6, "each source's kinds stored as not found"
    names = [c[2] for c in world.sources.calls if c[1] == "search"]
    assert "Solo Leveling" in names, "a source with no id is searched by the series' name"
    world.run(intake)
    assert checks(world) == [(sid, 1, False)], "not due again: no second check"


@budget(load="db")
def test_ids_found_by_search_and_cross_links_are_stored_with_their_origins(world):
    kavita_id = world.kavita_series("Solo Leveling")
    world.sources.mangabaka.results["Solo Leveling"] = [{"id": 50, "title": "Solo Leveling"}]
    world.sources.mangabaka.records[("series", "50")] = {
        "id": 50,
        "title": "Solo Leveling",
        "source": {"anilist": {"id": 105398}, "manga_updates": {"id": "04gtb06"}},
    }
    world.sources.anilist.records[("media", "105398")] = {"id": 105398, "idMal": 121496}
    world.run(intake)
    sid = series_id(world, kavita_id)
    mu = str(int("04gtb06", 36))
    assert ids_of(world, sid) == [
        ("anilist", "mangabaka", "105398"),
        ("mangabaka", "search", "50"),
        ("mangaupdates", "mangabaka", mu),
        ("myanimelist", "anilist", "121496"),
    ]
    found = world.rows("SELECT source FROM fetched WHERE series_id = %s AND payload IS NOT NULL ORDER BY 1", sid)
    assert found == [("anilist",), ("mangabaka",)], "each record fetched by the id it learnt"


@budget(load="db")
def test_ids_that_disagree_hold_the_series_and_store_both(world):
    kavita_id = world.kavita_series("Solo Leveling")
    world.kavita.metadata_rows[kavita_id] = {"webLinks": "https://anilist.co/manga/1"}
    manga = world.manga("Solo Leveling")
    world.suwayomi.add_tracker(manga, 2, 2)
    world.run(intake)
    sid = series_id(world, kavita_id)
    reason = world.rows("SELECT status, status_reason FROM series WHERE id = %s", sid)[0]
    assert reason[0] == "needs_human"
    assert "anilist ids disagree: 1 (kavita), 2 (suwayomi)" in reason[1]
    assert checks(world) == [], "a held check does not complete"
    assert world.sources.calls == [], "no source is asked"


@budget(load="db")
def test_a_human_id_settles_a_disagreement(world):
    kavita_id = world.kavita_series("Solo Leveling")
    world.kavita.metadata_rows[kavita_id] = {"webLinks": "https://anilist.co/manga/1"}
    world.suwayomi.add_tracker(world.manga("Solo Leveling"), 2, 2)
    world.run(intake)
    sid = series_id(world, kavita_id)
    execute(world, "INSERT INTO series_source_id VALUES (%s, 'anilist', 'human', '2')", sid)
    execute(world, "UPDATE series SET status = 'ok', status_reason = NULL WHERE id = %s", sid)
    world.run(intake)
    assert checks(world) == [(sid, 1, False)]
    assert ("media", "2") in {(c[1], c[2]) for c in world.sources.calls}, "AniList fetched by the person's id"


@budget(load="db")
def test_a_library_manga_with_no_download_is_linked_by_the_sweep(world):
    kavita_id = world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.manga("Unknown Title")
    world.run(intake)
    assert world.rows("SELECT manga_id, series_id FROM suwayomi_manga") == [(manga, series_id(world, kavita_id))], (
        "only the manga with exactly 1 strict hit is linked; no row for the other"
    )


@budget(load="db")
def test_a_source_id_2_series_hold_is_a_double_hit_for_a_new_manga(world):
    first, second = world.kavita_series("Alpha"), world.kavita_series("Beta")
    world.run(intake)
    for kavita_id in (first, second):
        execute(
            world, "INSERT INTO series_source_id VALUES (%s, 'anilist', 'import', '7')", series_id(world, kavita_id)
        )
    manga = world.manga("Gamma")
    world.suwayomi.add_tracker(manga, 2, 7)
    world.download(manga, "Chapter 1")
    world.run(intake)
    held = world.rows("SELECT name, status FROM series WHERE kavita_series_id IS NULL")
    assert held == [("Gamma", "needs_human")], "the manga's series is held, naming both series"


@budget(load="db")
def test_a_new_chapter_makes_its_series_check_run_beyond_the_cap(world):
    world.cfg["metadata"]["checks_per_run"] = 1
    a, b = world.kavita_series("Alpha"), world.kavita_series("Beta")
    world.run(intake)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.download(world.manga("Beta"), "Chapter 2")
    world.run(intake)
    dates = dict(world.rows("SELECT series_id, next_check_at > '2001' FROM series_check"))
    assert dates == {series_id(world, a): True, series_id(world, b): True}, (
        "the cap's 1 check went to Alpha; Beta's was made due by its new chapter and ran too"
    )


@budget(load="db")
def test_a_source_that_cannot_be_reached_leaves_the_check_due_with_nothing_stored(world, monkeypatch):
    world.kavita_series("Solo Leveling")

    def down(_name):
        msg = "mangabaka"
        raise http.Unreachable(msg, "down")

    monkeypatch.setattr(world.sources.mangabaka, "search", down)
    world.run(intake)
    assert checks(world) == []
    assert world.rows("SELECT count(*) FROM fetched") == [(0,)]


@budget(load="db")
def test_a_kavita_series_recreated_under_a_new_id_keeps_its_row(world):
    old = world.kavita_series("Solo Leveling")
    world.download(world.manga("Solo Leveling"), "Chapter 2")  # a download gives the row its folder
    world.run(intake)
    sid = series_id(world, old)
    row = world.kavita.series_rows.pop(old)
    world.kavita.series_rows[old + 50] = {**row, "id": old + 50}
    for entry in world.kavita.files.values():
        entry["series"] = old + 50
    world.run(intake)
    assert world.rows("SELECT id, kavita_series_id FROM series WHERE name = 'Solo Leveling'") == [(sid, old + 50)]


@budget(load="db")
def test_the_cover_is_a_wide_thumbnail_else_mangadex_volume_1_in_english(world):
    kavita_id = world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.suwayomi.thumbnails[manga] = png(800)
    world.kavita.metadata_rows[kavita_id] = {"webLinks": f"https://mangadex.org/title/{MD}"}
    md = world.sources.mangadex
    md.records[("manga", MD)] = {"id": MD, "attributes": {"originalLanguage": "ko"}}
    md.records[("covers", MD)] = [
        {"volume": "2", "locale": "en", "fileName": "v2.png"},
        {"volume": "1", "locale": "ko", "fileName": "v1ko.png"},
        {"volume": "1", "locale": "en", "fileName": "v1.png"},
    ]
    md.images[(MD, "v1.png")] = png(1000)
    world.run(intake)
    sid = series_id(world, kavita_id)
    url, path = world.rows("SELECT source_url, path FROM series_cover WHERE series_id = %s", sid)[0]
    assert url == f"mangadex:{MD}/v1.png", "English volume 1 beats a thin thumbnail"
    assert path.startswith("covers/series/"), "English volume 1 beats a thin thumbnail"
    world.suwayomi.thumbnails[manga] = png(1600)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    url = world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid)[0][0]
    assert url == f"suwayomi:manga/{manga}/thumbnail", "a thumbnail at least 1500 px wide is the cover"


@budget(load="db")
def test_a_completed_series_queues_only_the_new_chapters_it_lacks(world):
    world.kavita_series("Solo Leveling", bulk=(("Ch.1.cbz", "Grp_Chapter 1", "1"),))
    manga = world.suwayomi.add_manga("Solo Leveling", world.source, status="COMPLETED")
    world.download(manga, "Chapter 2")
    world.suwayomi.add_chapter(manga, "Chapter 3", listed=False)  # the source has it; Suwayomi lists it on refresh
    world.suwayomi.add_chapter(manga, "Chapter 2", listed=False)  # another copy of a chapter the series has
    world.run(intake)
    queued = [world.suwayomi.chapter_rows[e["chapter"]]["name"] for e in world.suwayomi.queue]
    assert queued == ["Chapter 3"], "only the added chapter the series lacks is downloaded"
    assert json.dumps(world.suwayomi.downloader) == '"STARTED"'


@budget(load="db")
def test_completed_manga_refresh_ignores_done_chapters_keys(world):
    """Completed-manga refresh counts only unfinished chapters, not done ones (SPEC 'Suwayomi')."""
    world.kavita_series("Solo Leveling", bulk=(("Ch.1.cbz", "Grp_Chapter 1", "1"),))
    manga = world.suwayomi.add_manga("Solo Leveling", world.source, status="COMPLETED")
    world.run(intake)
    ((sid,),) = world.rows("SELECT id FROM series")
    # Record a done chapter for Chapter 3 (no published file and no handled_chapter row).
    with closing(db.connect(world.cfg)) as conn:
        add_chapter(conn, sid, '["grp", null, "", "3", ""]', stage="discover", status="done")
        assert (None, "", "3") not in refresh.held_keys(conn, sid), "a done chapter's key is not counted as held"
    world.suwayomi.add_chapter(manga, "Chapter 3", listed=False)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    queued = [world.suwayomi.chapter_rows[e["chapter"]]["name"] for e in world.suwayomi.queue]
    assert queued == ["Chapter 3"], "refresh queues a chapter whose only chapter row is done"


@budget(load="db")
def test_a_library_series_gets_its_folder_from_the_baseline_pass(world):
    world.kavita_series("Solo Leveling")
    world.manga("Solo Leveling")
    world.run(intake)
    assert world.rows("SELECT folder, rules_key, status FROM series") == [
        ("library/Solo Leveling", "Solo Leveling", "ok")
    ], "the daily baseline pass fetches the folder of a series with no baseline (and so its rules key)"


@budget(load="db")
def test_a_check_that_fails_on_a_bad_reply_holds_the_chapter_until_it_completes(world, monkeypatch):
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.suwayomi.thumbnails[manga] = b"<html>challenge</html>"
    world.download(manga, "Chapter 2")
    with monkeypatch.context() as m:
        m.setattr(world.sources.mangaupdates, "search", lambda _name: [{"unexpected": "shape"}])
        world.run(intake)
    assert world.rows("SELECT stage, waiting_on, attempts FROM chapter") == [("validate", "metadata_check", 0)], (
        "a series never checked holds its chapter at validate, at no attempt: its name and covers need the data"
    )
    assert world.rows("SELECT value FROM meta WHERE key LIKE %s", "%intake%last_result")[0][0].startswith("ok")
    assert world.rows("SELECT count(*) FROM series_check WHERE data_version > 0") == [(0,)], "the check stays due"
    world.run(intake)
    assert world.rows("SELECT count(*) FROM series_cover") == [(0,)], "an error page is never a cover"
    assert world.rows("SELECT data_version FROM series_check") == [(1,)]
    assert world.rows("SELECT stage FROM chapter") == [("junk",)], "the completed check ends the wait in that run"


@budget(load="db")
def test_kavita_unreachable_skips_the_metadata_step_not_validation(world, monkeypatch):
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.download(manga, "Chapter 2")
    world.run(intake)
    world.download(manga, "Chapter 3")

    def down(_library_id):
        msg = "kavita"
        raise http.Unreachable(msg, "down")

    monkeypatch.setattr(world.kavita, "series_in_library", down)
    world.run(intake)
    assert world.rows("SELECT stage FROM chapter ORDER BY id") == [("junk",), ("junk",)]
    assert world.rows("SELECT value FROM meta WHERE key = 'intake.last_result'") == [("ok",)], (
        "SPEC 'Metadata checks': an outage met only in the metadata step leaves the run ok (what it skipped stays due)"
    )


@budget(load="db")
def test_a_new_chapter_key_2_manga_list_is_queued_once(world):
    world.kavita_series("Solo Leveling")
    first = world.suwayomi.add_manga("Solo Leveling", world.source, status="COMPLETED")
    other = world.suwayomi.add_source("Other")
    second = world.suwayomi.add_manga("Solo Leveling", other, status="COMPLETED")
    world.download(first, "Chapter 1")
    world.download(second, "Chapter 1")
    world.suwayomi.add_chapter(first, "Chapter 9", listed=False)
    world.suwayomi.add_chapter(second, "Chapter 9", listed=False)
    world.run(intake)
    assert len(world.suwayomi.queue) == 1, "1 copy of the new chapter, from the first manga"


@budget(load="db")
def test_a_recreated_series_keeps_its_row(world):
    old = world.series_without_record("Solo Leveling", bulk=())
    world.run(intake)
    sid = series_id(world, old)
    assert world.rows("SELECT folder FROM series WHERE id = %s", sid) == [(None,)], "folder stays NULL without files"
    row = world.kavita.series_rows.pop(old)
    world.kavita.series_rows[old + 50] = {**row, "id": old + 50}
    world.run(intake)
    assert world.rows("SELECT id, kavita_series_id FROM series") == [(sid, old + 50)], "no ghost row is left"


@budget(load="db")
def test_the_sweep_never_links_a_series_out_of_scope(tmp_path):
    world = World(tmp_path, series={"only": ["Alpha"]})
    world.kavita_series("Alpha")
    world.kavita_series("Beta")
    world.manga("Beta")
    world.run(intake)
    assert world.rows("SELECT count(*) FROM suwayomi_manga") == [(0,)]


@budget()
@pytest.mark.parametrize(
    ("last_days", "complete", "days"),
    [(10, False, 7), (200, False, 30), (200, True, 30), (400, True, 365), (400, False, 30), (None, True, 30)],
)
def test_the_next_check_follows_the_last_published_update(tmp_path, last_days, complete, days):
    cfg = World(tmp_path).cfg
    now = datetime(2026, 11, 1, tzinfo=UTC)
    last = None if last_days is None else now - timedelta(days=last_days)
    got = check.next_check(cfg, now.isoformat(), last, complete=complete)
    assert got == (now + timedelta(days=days)).isoformat(timespec="seconds")


@budget(load="db")
def test_a_series_deleted_from_kavita_never_takes_a_capped_check(world):
    world.cfg["metadata"]["checks_per_run"] = 1
    gone, kept = world.kavita_series("Alpha"), world.kavita_series("Beta")
    world.run(intake)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    del world.kavita.series_rows[gone]
    world.run(intake)
    world.run(intake)
    due = dict(world.rows("SELECT series_id, next_check_at > '2001' FROM series_check"))
    assert due == {series_id(world, gone): True, series_id(world, kept): True}, (
        "the deleted series is pushed back, so the cap's 1 check reaches Beta"
    )


@budget(load="db")
def test_an_id_that_leads_to_a_novel_is_not_used(world):
    kavita_id = world.kavita_series("Solo Leveling")
    world.kavita.metadata_rows[kavita_id] = {"webLinks": "https://anilist.co/manga/5"}
    world.sources.anilist.records[("media", "5")] = {"id": 5, "format": "NOVEL", "idMal": 9}
    world.run(intake)
    sid = series_id(world, kavita_id)
    stored = world.rows("SELECT payload IS NULL FROM fetched WHERE series_id = %s AND source = 'anilist'", sid)
    assert stored == [(True,)], "the light novel's record is not the series' record"
    assert ("myanimelist", "anilist", "9") not in ids_of(world, sid), "nor are its cross-links"


MU_LINK = "04gtb06"  # a MangaUpdates id as links hold it (base 36)
MU = str(int(MU_LINK, 36))


def mangadex_linking_mu(world, kavita_id, mu_link=MU_LINK):
    """Kavita links MangaDex entry MD, whose record links MangaUpdates id mu_link."""
    world.kavita.metadata_rows[kavita_id] = {"webLinks": f"https://mangadex.org/title/{MD}"}
    world.sources.mangadex.records[("manga", MD)] = {"id": MD, "attributes": {"links": {"mu": mu_link}}}


@budget(load="db")
def test_a_mangaupdates_id_only_a_later_record_links_is_fetched_in_the_same_check(world):
    kavita_id = world.kavita_series("Solo Leveling")
    mangadex_linking_mu(world, kavita_id)
    world.sources.mangaupdates.records[("series", MU)] = {"series_id": int(MU), "title": "Solo Leveling"}
    world.run(intake)
    sid = series_id(world, kavita_id)
    found = world.rows("SELECT source FROM fetched WHERE series_id = %s AND payload IS NOT NULL ORDER BY 1", sid)
    assert ("mangaupdates",) in found, "the MangaUpdates record MangaDex links is stored by the first check"
    fetches = [c for c in world.sources.calls if c[0] == "FakeMangaUpdates" and c[1] != "search"]
    assert fetches == [("FakeMangaUpdates", "series", MU)], "it is fetched once, by the id MangaDex links"


@budget(load="db")
def test_no_source_is_fetched_again_when_no_record_links_a_missing_id(world):
    world.kavita_series("Solo Leveling")
    world.sources.anilist.results["Solo Leveling"] = [
        {"id": 7, "title": {"romaji": "Solo Leveling", "english": None, "native": None}}
    ]
    world.sources.anilist.records[("media", "7")] = {"id": 7}
    world.run(intake)
    assert world.sources.calls == [
        ("FakeMangaBaka", "search", "Solo Leveling"),
        ("FakeMangaUpdates", "search", "Solo Leveling"),
        ("FakeAniList", "search", "Solo Leveling"),
        ("FakeAniList", "media", "7"),
    ], "only the first round's calls: no source gained an id after its turn"


@budget(load="db")
def test_a_source_whose_own_id_led_to_a_novel_is_not_fetched_again(world):
    kavita_id = world.kavita_series("Solo Leveling")
    mangadex_linking_mu(world, kavita_id)
    world.kavita.metadata_rows[kavita_id]["webLinks"] += f",https://www.mangaupdates.com/series/{MU_LINK}"
    world.sources.mangaupdates.records[("series", MU)] = {"series_id": int(MU), "type": "Novel"}
    world.run(intake)
    fetches = [c for c in world.sources.calls if c[0] == "FakeMangaUpdates"]
    assert fetches == [("FakeMangaUpdates", "series", MU)], "its own id was tried at its turn: not fetched again"


@budget(load="db")
def test_a_record_cross_link_that_disagrees_with_a_known_id_holds_the_series(world):
    """MangaDex's record links another MangaUpdates id than the one Kavita gives: the series is held."""
    kavita_id = world.kavita_series("Solo Leveling")
    mangadex_linking_mu(world, kavita_id, mu_link="04gtb07")
    world.kavita.metadata_rows[kavita_id]["webLinks"] += f",https://www.mangaupdates.com/series/{MU_LINK}"
    world.run(intake)
    sid = series_id(world, kavita_id)
    status, reason = world.rows("SELECT status, status_reason FROM series WHERE id = %s", sid)[0]
    assert status == "needs_human", "a record's cross-link that disagrees with a known id holds the series"
    assert "mangaupdates ids disagree" in reason, "the reason names the source whose ids disagree"
    assert checks(world) == [], "a held check does not complete"


@budget(load="pure")
def test_every_record_a_check_fetches_has_its_place_in_fetched():
    assert set(records.STORED) == set(typing.get_type_hints(records.Records)), "1 (source, kind) per record name"
    own = set(typing.get_type_hints(records.SeriesRecords))
    assert set(records.SOURCE_RECORDS) == own, "each source's own record is 1 of the records the fields come from"


def due_now(world):
    with closing(db.connect(world.cfg)) as conn:
        return check.due(world.context(conn, "intake"))


def found_on_mangaupdates(world, record):
    """MangaUpdates' title search finds series 5 for "Solo Leveling", whose record is `record`."""
    mu = world.sources.mangaupdates
    mu.results["Solo Leveling"] = [{"record": {"series_id": 5, "title": "Solo Leveling"}}]
    mu.records[("series", "5")] = {"series_id": 5, "title": "Solo Leveling", **record}


@budget(load="db")
@pytest.mark.parametrize("earlier", [None, "1"], ids=["added", "replaced"])
def test_a_set_id_made_while_a_check_fetches_is_never_undone(world, earlier):
    kavita_id = world.kavita_series("Solo Leveling")
    world.run(intake)
    sid = series_id(world, kavita_id)
    with closing(db.connect(world.cfg)) as conn:
        if earlier is not None:
            human.set_id(conn, sid, "anilist", earlier)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    version = world.rows("SELECT data_version FROM series_check")

    def search_during_set_id(_name):
        with closing(db.connect(world.cfg)) as conn:
            human.set_id(conn, sid, "anilist", "2")
        return []

    world.sources.mangaupdates.search = search_during_set_id
    world.run(intake)
    assert ids_of(world, sid) == [("anilist", "human", "2")], (
        "a check whose stored ids changed while it fetched stores no ids: the replaced human id never comes back"
    )
    assert world.rows("SELECT data_version FROM series_check") == [(version[0][0] + 1,)], (
        "only set-id's own rise: that check stores nothing"
    )
    assert sid in due_now(world), "and stays due"


@budget(load="db")
def test_a_set_id_made_while_a_check_finds_a_disagreement_is_never_undone(world, monkeypatch):
    kavita_id = world.kavita_series("Solo Leveling")
    world.kavita.metadata_rows[kavita_id] = {"webLinks": "https://anilist.co/manga/1"}
    world.suwayomi.add_tracker(world.manga("Solo Leveling"), 2, 2)  # its anilist ids disagree: 1 and 2
    resolve = ids.resolve
    settled = []

    def set_id_then_resolve(known):
        if not settled:  # the person settles it once the check has read the ids, before it stores
            settled.append(True)
            with closing(db.connect(world.cfg)) as conn:
                human.set_id(conn, series_id(world, kavita_id), "anilist", "2")
        return resolve(known)

    monkeypatch.setattr(ids, "resolve", set_id_then_resolve)
    world.run(intake)
    sid = series_id(world, kavita_id)
    assert world.rows("SELECT status FROM series WHERE id = %s", sid) == [("ok",)], (
        "a disagreement found on the ids read before a set-id stores nothing: the series is not held"
    )
    assert sid in due_now(world), "and its check stays due"


@budget(load="db")
@pytest.mark.parametrize("bad", ["\x00", "\ud800"], ids=["nul", "lone-surrogate"])
def test_a_character_the_database_cannot_hold_is_removed_from_a_fetched_record(world, bad):
    world.kavita_series("Solo Leveling")
    world.download(world.manga("Solo Leveling"), "Chapter 2")
    found_on_mangaupdates(world, {"description": f"a{bad}b", "associated": [{f"t{bad}itle": f"c{bad}d"}]})
    world.run(intake)
    assert world.rows("SELECT data_version FROM series_check") == [(1,)], "the check completes"
    assert world.rows("SELECT stage FROM chapter") == [("junk",)], "the same intake run goes on to its chapters"
    stored = world.rows("SELECT payload FROM fetched WHERE source = 'mangaupdates' AND kind = 'series'")[0][0]
    assert (stored["description"], stored["associated"]) == ("ab", [{"title": "cd"}]), (
        "the character is removed from every text of the record, keys and nested values included"
    )


@budget(load="db")
def test_only_a_field_the_sources_change_by_their_own_activity_leaves_the_data_version(world):
    world.kavita_series("Solo Leveling")
    found_on_mangaupdates(world, {"description": "one", "rank": {"position": 10}, "categories": [{"votes": 3}]})
    world.run(intake)
    mu = world.sources.mangaupdates.records
    mu[("series", "5")] |= {"rank": {"position": 11}, "categories": [{"votes": 4}]}
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert world.rows("SELECT data_version FROM series_check") == [(1,)], "a new rank or vote count is no data change"
    stored = world.rows("SELECT payload FROM fetched WHERE source = 'mangaupdates' AND kind = 'series'")[0][0]
    assert stored["rank"] == {"position": 11}, "the payload is stored whole"
    mu[("series", "5")]["description"] = "two"
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert world.rows("SELECT data_version FROM series_check") == [(2,)], "a new description is a data change"


@budget(load="db")
def test_a_never_completed_series_kavita_no_longer_holds_is_not_due_on_the_next_run(world, monkeypatch):
    kavita_id = world.kavita_series("Solo Leveling")

    def down(_name):
        msg = "mangabaka"
        raise http.Unreachable(msg, "down")

    with monkeypatch.context() as m:
        m.setattr(world.sources.mangabaka, "search", down)
        world.run(intake)
    sid = series_id(world, kavita_id)
    del world.kavita.series_rows[kavita_id]
    world.run(intake)
    assert sid not in due_now(world), "its next check moved by the quiet interval, completed or not"


@budget(load="db")
def test_a_never_completed_series_kavita_recreates_is_checked_at_the_next_intake(world, monkeypatch):
    kavita_id = world.kavita_series("Solo Leveling")

    def down(_name):
        msg = "mangabaka"
        raise http.Unreachable(msg, "down")

    with monkeypatch.context() as m:
        m.setattr(world.sources.mangabaka, "search", down)
        world.download(world.manga("Solo Leveling"), "Chapter 2")  # a download gives the row its folder
        world.run(intake)
    sid = series_id(world, kavita_id)
    row = world.kavita.series_rows.pop(kavita_id)
    world.run(intake)  # gone: its next check moves by the quiet interval
    world.kavita.series_rows[kavita_id + 50] = {**row, "id": kavita_id + 50}  # Kavita recreated it
    for entry in world.kavita.files.values():
        entry["series"] = kavita_id + 50
    world.run(intake)
    assert world.rows("SELECT data_version > 0 FROM series_check WHERE series_id = %s", sid) == [(True,)], (
        "a series Kavita recreates is checked at the next intake, not after the quiet interval"
    )


@budget(load="db")
def test_a_renamed_kavita_series_is_searched_by_its_new_name(world):
    kavita_id = world.kavita_series("Old Name")
    world.run(intake)
    world.kavita.series_rows[kavita_id] |= {"name": "New Name", "localizedName": "Local", "originalName": "Original"}
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.sources.calls.clear()
    world.run(intake)
    assert world.rows("SELECT name, localized_name, original_name FROM series") == [("New Name", "Local", "Original")]
    searched = {c[2] for c in world.sources.calls if c[1] == "search"}
    assert {"New Name", "Local", "Original"} <= searched, "the check searches the series' current names"


@budget(load="pure")
def test_mangaupdates_accepts_only_exactly_1_associated_hit_of_its_top_3():
    calls = []
    mu = FakeMangaUpdates(calls)
    mu.results = {
        "A": [{"record": {"series_id": 1, "title": "Other 1"}}],
        "B": [{"record": {"series_id": i, "title": f"Other {i}"}} for i in (1, 2, 3)],
        "C": [{"record": {"series_id": i, "title": f"Other {i}"}} for i in (1, 2)],
    }
    mu.records = {("series", "1"): {"title": "Other 1"}}
    mu.records |= {("series", str(i)): {"title": f"Other {i}", "associated": [{"title": "B"}]} for i in (2, 3)}
    assert search.mangaupdates(mu, ["A", "B"]) is None, (
        "2 of the top 3 hold a name: none, though 1 of the 3 was fetched for an earlier name"
    )
    assert calls.count(("FakeMangaUpdates", "series", 1)) == 1, "a record is fetched once, reused across names"
    assert search.mangaupdates(mu, ["C", "B"]) == "2", "exactly 1 of the top 3 holding a name is the series"


@budget(load="db", seconds=3)
def test_the_baseline_pass_runs_after_the_checks_and_adopts_a_series_checked_in_the_same_run(world):
    world.series_without_record("Solo Leveling")
    world.run(intake)
    adopted = world.rows(
        """SELECT k.data_version, s.baseline_at IS NOT NULL,
            (SELECT count(*) FROM published_file WHERE origin = 'library')
        FROM series s JOIN series_check k ON k.series_id = s.id"""
    )
    assert adopted == [(1, 1, 1)], "its first check completed in the run, then the pass adopted its file"


@budget(load="db", seconds=3)
def test_the_baseline_pass_holds_a_series_whose_files_lie_in_2_folders(world):
    kavita_id = world.series_without_record("Solo Leveling")
    other = world.library / "Solo Leveling Extras"
    other.mkdir()
    (other / "Ch.9.cbz").write_bytes(world_cbz(seed="9"))
    world.kavita.files["/kavita/library/Solo Leveling Extras/Ch.9.cbz"] = {
        "series": kavita_id,
        "id": 9001,
        "chapter": 9501,
        "bytes": 1,
        "pages": 3,
        "pagesRead": 0,
        "volume": None,
        "mtime": 0,
        "modified": "2026-01-01T00:00:00.0000000",
    }  # as a scan of the 2 folders indexes it
    world.run(intake)
    ((status, reason, folder),) = world.rows("SELECT status, status_reason, folder FROM series")
    assert status == "needs_human", "a person moves the files into 1 folder"
    assert "2 folders" in reason, "the reason names the folders"
    assert "bulk-converter record" not in reason, "with no folder it is not known whether a record exists"
    assert folder is None, "no folder is stored"
    assert world.rows("SELECT count(*) FROM published_file") == [(0,)]


@budget(load="db", seconds=3)
def test_the_baseline_pass_leaves_a_2_folder_series_unheld_until_it_can_be_adopted(world, monkeypatch):
    kavita_id = world.series_without_record("Solo Leveling")
    other = world.library / "Solo Leveling Extras"
    other.mkdir()
    (other / "Ch.9.cbz").write_bytes(world_cbz(seed="9"))
    world.kavita.files["/kavita/library/Solo Leveling Extras/Ch.9.cbz"] = {
        "series": kavita_id,
        "id": 9001,
        "chapter": 9501,
        "bytes": 1,
        "pages": 3,
        "pagesRead": 0,
        "volume": None,
        "mtime": 0,
        "modified": "2026-01-01T00:00:00.0000000",
    }

    def down(_name):
        msg = "mangabaka"
        raise http.Unreachable(msg, "down")

    monkeypatch.setattr(world.sources.mangabaka, "search", down)
    world.run(intake)
    assert world.rows("SELECT status, folder, baseline_at FROM series") == [("ok", None, None)], (
        "its check has not completed: not adoptable yet, so not held"
    )


@budget(load="db")
def test_recreated_series_loses_its_import_row(world):
    old = world.kavita_series("Solo Leveling")
    world.download(world.manga("Solo Leveling"), "Chapter 2")  # a download gives the row its folder
    world.run(intake)
    sid = series_id(world, old)
    with closing(db.connect(world.cfg)) as conn:
        conn.execute('INSERT INTO series_import (series_id, fields) VALUES (%s, \'["genres", "tags"]\')', (sid,))
    row = world.kavita.series_rows.pop(old)
    world.kavita.series_rows[old + 50] = {**row, "id": old + 50}
    for entry in world.kavita.files.values():
        entry["series"] = old + 50
    world.run(intake)
    assert world.rows("SELECT count(*) FROM series_import") == [(0,)], (
        "a recreated series is a new Kavita entity the old tool never wrote: its locks are no longer the old tool's"
    )


def described(world, title, description):
    """Add a Suwayomi manga titled as a series, its description holding description."""
    manga = world.manga(title)
    world.suwayomi.manga_rows[manga]["description"] = description
    return manga


@budget(load="db")
def test_a_description_link_gives_a_source_with_no_id_its_id_and_mangabaka_through_it(world):
    kavita_id = world.kavita_series("Solo Leveling")
    described(world, "Solo Leveling", "More at [AniList](https://anilist.co/manga/105398).")
    world.sources.anilist.records[("media", "105398")] = {"id": 105398, "format": "MANGA"}
    world.sources.mangabaka.records[("anilist", "105398")] = {"id": 50, "title": "Solo Leveling"}
    world.sources.mangabaka.records[("series", "50")] = {"id": 50, "title": "Solo Leveling"}
    world.run(intake)
    sid = series_id(world, kavita_id)
    assert ("anilist", "search", "105398") in ids_of(world, sid), "the description's id is a search hit"
    assert ("mangabaka", "search", "50") in ids_of(world, sid), "MangaBaka found by id through it, before its turn"
    assert not [c for c in world.sources.calls if c[0] == "FakeAniList" and c[1] == "search"], "AniList not searched"


@budget(load="db")
def test_a_description_link_never_overrides_an_id_an_origin_gives(world):
    kavita_id = world.kavita_series("Solo Leveling")
    world.kavita.metadata_rows[kavita_id] = {"webLinks": "https://anilist.co/manga/1"}
    described(world, "Solo Leveling", "https://anilist.co/manga/2")
    world.run(intake)
    sid = series_id(world, kavita_id)
    assert [r for r in ids_of(world, sid) if r[0] == "anilist"] == [("anilist", "kavita", "1")], "Kavita's id stands"
    assert ("FakeAniList", "media", "2") not in world.sources.calls, "the description's id is not even fetched"


@budget(load="db")
def test_descriptions_giving_2_ids_of_a_source_give_none(world):
    kavita_id = world.kavita_series("Solo Leveling")
    described(world, "Solo Leveling", "https://anilist.co/manga/1")
    world.suwayomi.manga_rows[world.manga("Solo Leveling")]["description"] = "https://anilist.co/manga/2"
    for al_id in ("1", "2"):  # both comics: only the 2-id rule keeps them out
        world.sources.anilist.records[("media", al_id)] = {"id": int(al_id), "format": "MANGA"}
    world.run(intake)
    sid = series_id(world, kavita_id)
    assert world.rows("SELECT count(*) FROM suwayomi_manga WHERE series_id = %s", sid) == [(2,)], "both linked"
    assert not [r for r in ids_of(world, sid) if r[0] == "anilist"], "2 ids of 1 source: neither is used"


@pytest.mark.parametrize("record", [None, {"id": 999, "format": "NOVEL"}], ids=["gone", "novel"])
@budget(load="db")
def test_a_description_id_that_is_a_novels_or_gone_never_joins(world, record):
    kavita_id = world.kavita_series("Solo Leveling")
    described(world, "Solo Leveling", "https://anilist.co/manga/999")
    if record is not None:
        world.sources.anilist.records[("media", "999")] = record
    world.sources.mangabaka.results["Solo Leveling"] = [{"id": 50, "title": "Solo Leveling"}]
    world.sources.mangabaka.records[("series", "50")] = {
        "id": 50,
        "title": "Solo Leveling",
        "source": {"anilist": {"id": 123}},
    }
    world.sources.anilist.records[("media", "123")] = {"id": 123, "format": "MANGA"}
    world.run(intake)
    sid = series_id(world, kavita_id)
    assert world.rows("SELECT status FROM series WHERE id = %s", sid) == [("ok",)], "no disagreement with MangaBaka's"
    assert [r for r in ids_of(world, sid) if r[0] == "anilist"] == [("anilist", "mangabaka", "123")], "999 not stored"
    assert ("FakeMangaBaka", "search", "Solo Leveling") in world.sources.calls, "MangaBaka title-searched"


@budget(load="db")
def test_anilist_is_searched_by_a_mangabaka_title_the_series_names_lack(world):
    kavita_id = world.kavita_series("Ore dake Level Up na Ken")
    world.sources.mangabaka.results["Ore dake Level Up na Ken"] = [
        {"id": 50, "title": "Ore dake Level Up na Ken", "secondary_titles": {"en": [{"title": "Solo Leveling"}]}}
    ]
    world.sources.mangabaka.records[("series", "50")] = world.sources.mangabaka.results["Ore dake Level Up na Ken"][0]
    title: dict[str, str | None] = {"romaji": None, "english": "Solo Leveling", "native": None}
    world.sources.anilist.results["Solo Leveling"] = [{"id": 7, "format": "MANGA", "title": title, "synonyms": None}]
    world.sources.anilist.records[("media", "7")] = {"id": 7, "format": "MANGA"}
    world.run(intake)
    assert ("anilist", "search", "7") in ids_of(world, series_id(world, kavita_id)), "found by MangaBaka's title"


@budget(load="db")
def test_a_suffixed_name_is_also_searched_without_its_suffix(world):
    kavita_id = world.kavita_series("Solo Leveling (Official)")
    world.sources.mangabaka.results["Solo Leveling"] = [{"id": 50, "title": "Solo Leveling"}]
    world.sources.mangabaka.records[("series", "50")] = {"id": 50, "title": "Solo Leveling"}
    world.run(intake)
    assert ("mangabaka", "search", "50") in ids_of(world, series_id(world, kavita_id))


@budget(load="db")
def test_gather_writes_nothing(world):
    kavita_id = world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.run(intake)
    sid = series_id(world, kavita_id)
    world.suwayomi.manga_rows[manga]["status"] = "COMPLETED"  # what refresh.completed acts on
    world.sources.mangabaka.results["Solo Leveling"] = [{"id": 50, "title": "Solo Leveling"}]
    world.sources.mangabaka.records[("series", "50")] = {"id": 50, "title": "Solo Leveling"}
    tables = (
        "SELECT (SELECT count(*) FROM series_source_id), (SELECT count(*) FROM fetched),"
        " (SELECT count(*) FROM series_check)"
    )
    before, writes = world.rows(tables), list(world.suwayomi.writes)
    with closing(db.connect(world.cfg)) as conn:
        gathered = check.gather(world.context(conn, "intake"), world.sources, sid)
    assert gathered is not None
    assert gathered.records["mangabaka"] is not None, "the records are fetched"
    assert (world.rows(tables), world.suwayomi.writes) == (before, writes), "no database row and no Suwayomi write"


@budget(load="db")
def test_ids_that_already_disagree_stop_the_check_before_a_description_id_is_fetched(world):
    kavita_id = world.kavita_series("Solo Leveling")
    world.kavita.metadata_rows[kavita_id] = {"webLinks": "https://anilist.co/manga/1"}
    manga = described(world, "Solo Leveling", f"https://mangadex.org/title/{MD}")
    world.suwayomi.add_tracker(manga, 2, 2)
    world.run(intake)
    sid = series_id(world, kavita_id)
    assert world.rows("SELECT status FROM series WHERE id = %s", sid) == [("needs_human",)]
    assert world.sources.calls == [], "no source is asked, the description's either"
    assert not [r for r in ids_of(world, sid) if r[0] == "mangadex"], "no description id stored"


def on_mangadex(world, chapters):
    """Make Solo Leveling's Kavita links name MangaDex entry MD, whose English feed holds chapters."""
    kavita_id = world.kavita_series("Solo Leveling")
    world.kavita.metadata_rows[kavita_id] = {"webLinks": f"https://mangadex.org/title/{MD}"}
    world.sources.mangadex.records[("manga", MD)] = {"id": MD, "attributes": {}}
    world.sources.mangadex.records[("chapters", MD)] = chapters
    return kavita_id


def stored_list(world):
    return world.rows("SELECT payload FROM fetched WHERE source = 'mangadex' AND kind = 'chapters'")


@budget(load="db")
def test_a_check_stores_the_mangadex_chapter_list_outside_the_data_version(world):
    on_mangadex(world, [["1", "Start"]])
    world.run(intake)
    assert stored_list(world) == [([["1", "Start"]],)], "stored with the check"
    world.sources.mangadex.records[("chapters", MD)] = [["1", "Start"], ["2", "Next"]]
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert stored_list(world) == [([["1", "Start"], ["2", "Next"]],)], "replaced"
    assert world.rows("SELECT data_version FROM series_check") == [(1,)], "a new chapter is no data change"


@budget(load="db")
def test_a_failed_mangadex_feed_ends_the_check_and_no_mangadex_record_removes_the_stored_list(world, monkeypatch):
    on_mangadex(world, [["1", "Start"]])

    def down(_md_id):
        msg = "mangadex"
        raise http.Unreachable(msg, "down")

    with monkeypatch.context() as m:
        m.setattr(world.sources.mangadex, "chapter_list", down)
        world.run(intake)
    assert (checks(world), stored_list(world)) == ([], []), "nothing stored: the check stays due"
    world.run(intake)
    assert stored_list(world) == [([["1", "Start"]],)]
    del world.sources.mangadex.records[("manga", MD)]
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert stored_list(world) == [], "a series MangaDex no longer has keeps no list of it"


@budget(load="db")
def test_intake_reads_kavita_and_suwayomi_libraries_once_per_run(world, monkeypatch):
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.download(manga, "Chapter 1")
    counts = {"series_in_library": 0, "library_manga": 0}
    orig_k = world.kavita.series_in_library
    orig_s = world.suwayomi.library_manga

    def count_k(library_id):
        counts["series_in_library"] += 1
        return orig_k(library_id)

    def count_s():
        counts["library_manga"] += 1
        return orig_s()

    monkeypatch.setattr(world.kavita, "series_in_library", count_k)
    monkeypatch.setattr(world.suwayomi, "library_manga", count_s)
    world.run(intake)
    assert counts == {"series_in_library": 1, "library_manga": 1}, (
        "discovery and metadata step share 1 Kavita and 1 Suwayomi library listing per intake run"
    )


@budget(load="db")
def test_series_cover_cache_skips_mangadex_redownload_and_compares_cached_anilist_width(world, monkeypatch):
    md_fetches = 0
    al_fetches = 0
    orig_md = world.sources.mangadex.cover_image
    orig_al = world.sources.anilist.cover_image

    def spy_md(md_id, file_name):
        nonlocal md_fetches
        md_fetches += 1
        return orig_md(md_id, file_name)

    def spy_al(url):
        nonlocal al_fetches
        al_fetches += 1
        return orig_al(url)

    monkeypatch.setattr(world.sources.mangadex, "cover_image", spy_md)
    monkeypatch.setattr(world.sources.anilist, "cover_image", spy_al)

    kid = world.kavita_series("Solo Leveling")
    world.kavita.metadata_rows[kid] = {"webLinks": f"https://mangadex.org/title/{MD}"}
    world.sources.mangadex.records[("manga", MD)] = {"id": MD, "attributes": {"originalLanguage": "ja"}}
    world.sources.mangadex.records[("covers", MD)] = [{"volume": "1", "locale": "en", "fileName": "v1.png"}]
    world.sources.mangadex.images[(MD, "v1.png")] = png(800)
    world.run(intake)
    assert md_fetches == 1

    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert md_fetches == 1, "cached immutable MangaDex cover on disk is reused without re-downloading"

    kid2 = world.kavita_series("AniList Only")
    manga2 = world.manga("AniList Only")
    world.kavita.metadata_rows[kid2] = {"webLinks": "https://anilist.co/manga/55"}
    world.sources.anilist.records[("media", "55")] = {
        "id": 55,
        "format": "MANGA",
        "coverImage": {"extraLarge": "https://al.invalid/55.png"},
    }
    world.sources.anilist.images["https://al.invalid/55.png"] = png(600)
    world.suwayomi.thumbnails[manga2] = png(400)
    world.run(intake)
    assert al_fetches == 1

    world.suwayomi.thumbnails[manga2] = png(900)  # wider than cached AniList (600), still < 1500
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert al_fetches == 1, "cached AniList cover skips HTTP download"
    sid2 = series_id(world, kid2)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid2) == [
        (f"suwayomi:manga/{manga2}/thumbnail",)
    ], "wider Suwayomi thumbnail still beats the cached AniList cover"


# ---------------------------------------------------------------- Phase 10.13 (A2 lost-cover, A3 cover width rules)


@budget(5.0, load="db")
def test_a_lost_kavita_cover_clears_stored_hash_and_reuploads_without_touching_manual_covers(world):
    kid = world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.suwayomi.thumbnails[manga] = png(1600)
    world.run(intake)
    world.run(export)
    sid = series_id(world, kid)
    ((stored_sha,),) = world.rows("SELECT sha256 FROM series_cover WHERE series_id = %s", sid)
    assert world.rows("SELECT cover_sha256 FROM series_written WHERE series_id = %s", sid) == [(stored_sha,)], (
        "cover hash recorded after upload"
    )
    assert world.kavita.has_uploaded_cover(kid), "Kavita holds the uploaded cover"

    # Force Kavita to lose the uploaded cover (reverted to a scan-generated volume cover).
    world.kavita.series_rows[kid]["coverImage"] = "volume_1.png"
    world.kavita.covers.pop(kid, None)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert world.rows("SELECT cover_sha256 FROM series_written WHERE series_id = %s", sid) == [(None,)], (
        "check clears series_written.cover_sha256 when Kavita lost its uploaded cover"
    )
    world.run(export)
    assert world.kavita.has_uploaded_cover(kid), "next export re-uploads the lost cover"
    assert world.rows("SELECT cover_sha256 FROM series_written WHERE series_id = %s", sid) == [(stored_sha,)], (
        "stored cover hash restored after re-upload"
    )

    # A manual cover uploaded by a person on another series is kept while Kavita still serves it.
    kid_manual = world.kavita_series("Manual Cover Series")
    manga_manual = world.manga("Manual Cover Series")
    manual_bytes = png(1200)
    world.kavita.series_rows[kid_manual]["coverImage"] = f"series{kid_manual}.png"
    world.kavita.covers[kid_manual] = manual_bytes
    world.suwayomi.thumbnails[manga_manual] = png(1600)
    world.run(intake)
    world.run(export)
    assert world.kavita.covers[kid_manual] == manual_bytes, "person's manual cover is not overwritten"


@budget(5.0, load="db")
def test_mangadex_cover_wins_only_when_at_least_as_wide_as_suwayomi_thumbnail(world):
    kid = world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.kavita.metadata_rows[kid] = {"webLinks": f"https://mangadex.org/title/{MD}"}
    world.sources.mangadex.records[("manga", MD)] = {"id": MD, "attributes": {"originalLanguage": "ja"}}
    world.sources.mangadex.records[("covers", MD)] = [{"volume": "1", "locale": "en", "fileName": "v1.png"}]
    world.suwayomi.thumbnails[manga] = png(1000)
    world.sources.mangadex.images[(MD, "v1.png")] = png(800)  # narrower than Suwayomi 1000
    world.run(intake)
    sid = series_id(world, kid)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid) == [
        (f"suwayomi:manga/{manga}/thumbnail",)
    ], "narrower MangaDex cover (800px) loses to wider Suwayomi thumbnail (1000px)"

    # On a tie (1000px vs 1000px), MangaDex's chosen volume cover wins.
    world.sources.mangadex.images[(MD, "v1.png")] = png(1000)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid) == [
        (f"mangadex:{MD}/v1.png",)
    ], "MangaDex cover wins on a width tie with Suwayomi"


@budget(5.0, load="db")
def test_fallback_cover_is_uploaded_only_when_wider_than_kavitas_uploaded_cover(world):
    kid = world.kavita_series("Fallback Series")
    manga = world.manga("Fallback Series")
    world.kavita.series_rows[kid]["coverImage"] = f"series{kid}.png"
    world.kavita.covers[kid] = png(1000)
    world.kavita.metadata_rows[kid] = {"webLinks": "https://anilist.co/manga/77"}
    world.sources.anilist.records[("media", "77")] = {
        "id": 77,
        "format": "MANGA",
        "coverImage": {"extraLarge": "https://al.invalid/77.png"},
    }
    world.sources.anilist.images["https://al.invalid/77.png"] = png(800)
    world.suwayomi.thumbnails[manga] = png(700)
    world.run(intake)
    sid = series_id(world, kid)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid) == [], (
        "fallback covers narrower than Kavita's current 1000px uploaded cover are skipped"
    )

    # A fallback strictly wider than Kavita's current 1000px cover is picked.
    world.sources.anilist.images["https://al.invalid/77.png"] = png(1200)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid) == [
        ("https://al.invalid/77.png",)
    ], "fallback cover wider than Kavita's uploaded cover (1200px > 1000px) is picked"

    # A scan-generated Kavita cover counts as 0px, so even a 600px fallback is picked.
    kid2 = world.kavita_series("Generated Cover Series")
    world.kavita.series_rows[kid2]["coverImage"] = "volume_1.png"
    world.kavita.metadata_rows[kid2] = {"webLinks": "https://anilist.co/manga/78"}
    world.sources.anilist.records[("media", "78")] = {
        "id": 78,
        "format": "MANGA",
        "coverImage": {"extraLarge": "https://al.invalid/78.png"},
    }
    world.sources.anilist.images["https://al.invalid/78.png"] = png(600)
    world.run(intake)
    sid2 = series_id(world, kid2)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid2) == [
        ("https://al.invalid/78.png",)
    ], "scan-generated Kavita cover counts as 0px so fallback is picked"


@budget(5.0, load="db")
def test_fallback_uses_pre_upscale_stored_width_only_when_pipeline_uploaded_and_skips_ties(world):
    # Pipeline uploads an 800px AniList cover, then Kavita upscales its served copy to 1500px.
    kid = world.kavita_series("Upscaled Series")
    manga = world.manga("Upscaled Series")
    world.kavita.metadata_rows[kid] = {"webLinks": "https://anilist.co/manga/80"}
    world.sources.anilist.records[("media", "80")] = {
        "id": 80,
        "format": "MANGA",
        "coverImage": {"extraLarge": "https://al.invalid/80.png"},
    }
    world.sources.anilist.images["https://al.invalid/80.png"] = png(800)
    world.run(intake)
    world.run(export)
    sid = series_id(world, kid)
    world.kavita.covers[kid] = png(1500)  # simulate Kavita upscaling our 800px upload

    # Exact-width tie (800px Suwayomi vs 800px stored pre-upscale) is skipped: AniList stays in series_cover.
    world.suwayomi.thumbnails[manga] = png(800)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid) == [
        ("https://al.invalid/80.png",)
    ], "exact width tie (800px == 800px) does not replace the stored cover"

    # Wider Suwayomi (900px) beats our pre-upscale 800px upload even though Kavita serves 1500px.
    world.suwayomi.thumbnails[manga] = png(900)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid) == [
        (f"suwayomi:manga/{manga}/thumbnail",)
    ], "900px fallback beats pre-upscale 800px pipeline upload despite Kavita serving 1500px"

    # Un-exported series_cover does NOT replace Kavita's wider manual cover:
    # Kavita holds a 1200px manual cover, series_cover holds a 600px un-exported pick, fallback is 900px.
    kid_m = world.kavita_series("Manual Kept Series")
    manga_m = world.manga("Manual Kept Series")
    world.kavita.series_rows[kid_m]["coverImage"] = f"series{kid_m}.png"
    world.kavita.covers[kid_m] = png(1200)
    world.kavita.metadata_rows[kid_m] = {"seriesId": kid_m, "webLinks": f"https://mangadex.org/title/{MD}"}
    world.sources.mangadex.records[("manga", MD)] = {"id": MD, "attributes": {"originalLanguage": "ja"}}
    world.sources.mangadex.records[("covers", MD)] = [{"volume": "1", "locale": "en", "fileName": "small.png"}]
    world.sources.mangadex.images[(MD, "small.png")] = png(600)
    world.run(intake)
    world.run(export)  # keeps manual 1200px cover ("cover" in kept)
    sid_m = series_id(world, kid_m)
    world.sources.mangadex.records[("covers", MD)] = []  # MangaDex cover gone -> falls back to Step 3
    world.suwayomi.thumbnails[manga_m] = png(900)  # wider than 600px stored, narrower than 1200px manual
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    ((next_at,),) = world.rows("SELECT next_check_at FROM series_check WHERE series_id = %s", sid_m)
    assert next_at > "2001", "metadata check completed without error"
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid_m) == [
        (f"mangadex:{MD}/small.png",)
    ], "kept manual cover compares against Kavita's 1200px cover, not the un-uploaded 600px series_cover"

    # A fallback wider than Kavita's 1200px manual cover (1300px) IS picked.
    world.suwayomi.thumbnails[manga_m] = png(1300)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid_m) == [
        (f"suwayomi:manga/{manga_m}/thumbnail",)
    ], "1300px fallback beats Kavita's 1200px manual cover"


@budget(5.0, load="db")
def test_after_set_id_the_check_still_compares_with_the_pre_upscale_width_of_the_pipelines_upload(world):
    kid = world.kavita_series("Upscaled Series")
    manga = world.manga("Upscaled Series")
    world.kavita.metadata_rows[kid] = {"webLinks": "https://anilist.co/manga/80"}
    world.sources.anilist.records[("media", "80")] = {
        "id": 80,
        "format": "MANGA",
        "coverImage": {"extraLarge": "https://al.invalid/80.png"},
    }
    world.sources.anilist.images["https://al.invalid/80.png"] = png(800)
    world.run(intake)
    world.run(export)
    sid = series_id(world, kid)
    world.kavita.covers[kid] = png(1500)  # Kavita upscales the pipeline's 800px upload

    with closing(db.connect(world.cfg)) as conn:
        human.set_id(conn, sid, "anilist", "80")
    world.suwayomi.thumbnails[manga] = png(900)
    world.run(intake)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", sid) == [
        (f"suwayomi:manga/{manga}/thumbnail",)
    ], "set-id leaves the upload recorded: 900px beats its 800px pre-upscale width, not Kavita's 1500px"
    world.run(export)
    assert world.kavita.covers[kid] == png(900), "the write after set-id uploads the new cover"


@budget(load="db")
def test_set_id_deletes_only_overridden_source_fetched_and_leaves_unchecked_data_version_zero(world):
    """M6: human.set_id deletes fetched only for the overridden source and does not bump data_version on unchecked."""
    kid = world.kavita_series("Solo Leveling")
    world.kavita.metadata_rows[kid] = {"webLinks": f"https://mangadex.org/title/{MD}"}
    world.sources.mangabaka.results["Solo Leveling"] = [{"id": 50, "title": "Solo Leveling"}]
    world.sources.mangabaka.records[("series", "50")] = {"id": 50, "title": "Solo Leveling"}
    world.sources.mangadex.records[("manga", MD)] = {"id": MD, "attributes": {}}
    world.run(intake)
    sid = series_id(world, kid)
    with closing(db.connect(world.cfg)) as conn:
        human.set_id(conn, sid, "mangabaka", "51")
    remaining = {r[0] for r in world.rows("SELECT source FROM fetched WHERE series_id = %s", sid)}
    assert "mangabaka" not in remaining, "overridden source fetched payload must be deleted"
    assert "mangadex" in remaining, "other sources' fetched payloads must stay"

    # On an unchecked series (before intake), set_id must leave data_version = 0 and set urgent = true.
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        ((unchecked_sid,),) = conn.execute(
            """INSERT INTO series (kavita_series_id, kavita_library_id, name, origin, status)
            VALUES (9999, %s, 'Unchecked Series', 'kavita', 'ok') RETURNING id""",
            (world.cfg["kavita"]["library_id"],),
        ).fetchall()
    with closing(db.connect(world.cfg)) as conn:
        human.set_id(conn, unchecked_sid, "mangabaka", "52")
    assert world.rows("SELECT data_version, urgent FROM series_check WHERE series_id = %s", unchecked_sid) == [
        (0, True)
    ], "human.set_id on an unchecked series leaves data_version = 0 and sets urgent = true"


@budget(load="db")
def test_the_fallback_cover_compares_with_the_cover_the_client_calls_uploaded(world, monkeypatch):
    kid = world.kavita_series("Fallback Series")
    manga = world.manga("Fallback Series")
    world.kavita.series_rows[kid]["coverImage"] = "volume_1.png"
    monkeypatch.setattr(world.kavita, "uploaded_cover", lambda series_id: png(1000) if series_id == kid else None)
    world.kavita.metadata_rows[kid] = {"webLinks": "https://anilist.co/manga/77"}
    world.sources.anilist.records[("media", "77")] = {
        "id": 77,
        "format": "MANGA",
        "coverImage": {"extraLarge": "https://al.invalid/77.png"},
    }
    world.sources.anilist.images["https://al.invalid/77.png"] = png(800)
    world.suwayomi.thumbnails[manga] = png(700)
    world.run(intake)
    assert world.rows("SELECT source_url FROM series_cover WHERE series_id = %s", series_id(world, kid)) == [], (
        "Kavita's uploaded cover is what the client's uploaded_cover returns: an 800px fallback loses to its 1000px"
    )


@budget(load="db", seconds=4)
def test_a_declined_source_is_never_searched_and_its_wrong_ids_hold_nothing(world):
    kavita_id = world.kavita_series("Solo Leveling")
    world.run(intake)
    sid = series_id(world, kavita_id)
    execute(world, "INSERT INTO series_source_id VALUES (%s, 'anilist', 'import', '188747')", sid)
    execute(world, "INSERT INTO series_source_id VALUES (%s, 'anilist', 'search', '40014')", sid)
    with closing(db.connect(world.cfg)) as conn:
        human.set_id(conn, sid, "anilist", None)
    world.sources.calls.clear()
    world.run(intake)
    assert [c for c in world.sources.calls if c[0] == "FakeAniList"] == [], (
        "a declined source is neither searched nor fetched"
    )
    status, version, urgent = world.rows(
        "SELECT s.status, k.data_version, k.urgent FROM series s JOIN series_check k ON k.series_id = s.id"
        " WHERE s.id = %s",
        sid,
    )[0]
    assert (status, urgent) == ("ok", False), "the check completes: the import id does not disagree"
    assert version > 1, "the check stored its result"
    stored = world.rows("SELECT payload IS NULL FROM fetched WHERE series_id = %s AND source = 'anilist'", sid)
    assert stored == [(True,)], "the declined source is stored as having no record"


@budget(load="db", seconds=4)
def test_set_id_none_then_an_id_replaces_the_none(world):
    kavita_id = world.kavita_series("Solo Leveling")
    world.run(intake)
    sid = series_id(world, kavita_id)
    with closing(db.connect(world.cfg)) as conn:
        assert human.set_id(conn, sid, "anilist", None) == ids.NONE, "None stores none"
        assert human.set_id(conn, sid, "anilist", "2") == "2", "an id replaces it"
    assert ids_of(world, sid) == [("anilist", "human", "2")], "1 human value per source"
