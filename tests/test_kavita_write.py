"""Series fields to Kavita (SPEC "Metadata").

Written locked by export from stored records, only what differs, never over a person's locked edit; a tag-rule change
reaches Kavita with no source request.
"""

import io
from contextlib import closing
from pathlib import Path

import pytest
from PIL import Image

from manga_pipeline import config, db, export, intake
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.metadata import human, kavita_write, merge

from tests.builders import kavita_series
from tests.fakes.http import CannedService, Each
from tests.timing import budget
from tests.world import World

MD = "2bdf5af2-7d55-4c03-8a1b-8b6b1b9a2b4c"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def execute(world, sql, *params):
    with closing(db.connect(world.cfg)) as conn:
        conn.execute(sql, params)


def checked(world, *, language=None, name="Solo Leveling", mb_id=50, **mb):
    """Add a Kavita series checked by intake, its MangaBaka record (mb_id) found by search with the given fields.

    language: also a MangaDex record (by the series' Kavita link) of that original language.
    """
    kavita_id = world.kavita_series(name)
    if language is not None:
        world.kavita.metadata_rows[kavita_id] = {"seriesId": kavita_id, "webLinks": f"https://mangadex.org/title/{MD}"}
        world.sources.mangadex.records[("manga", MD)] = {"id": MD, "attributes": {"originalLanguage": language}}
    record = {"id": mb_id, "title": name, "status": "completed", "content_rating": "suggestive"}
    record |= {"genres": ["action", "fantasy"], "tags_v2": [], "description": "Hunters <b>rise</b>."} | mb
    world.sources.mangabaka.results[name] = [{"id": mb_id, "title": name}]
    world.sources.mangabaka.records[("series", str(mb_id))] = record
    world.run(intake)
    return kavita_id


def series_id(world, kavita_id):
    return world.rows("SELECT id FROM series WHERE kavita_series_id = %s", kavita_id)[0][0]


def due(world):
    """Return the Kavita ids of the series export would write now."""
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        ids = kavita_write.due(ctx, kavita_write.tags.load(), duplicates=kavita_write.duplicate_series(ctx))
    return [world.rows("SELECT kavita_series_id FROM series WHERE id = %s", i)[0][0] for i in ids]


def with_covers(world, *names):
    """Give each named series' Suwayomi manga a cover image of its own, and check every series again."""
    for n, name in enumerate(names):
        out = io.BytesIO()
        Image.new("RGB", (1600, 10 + n)).save(out, "PNG")
        world.suwayomi.thumbnails[world.manga(name)] = out.getvalue()
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)


def cover_path(world, kavita_id):
    path = world.rows("SELECT path FROM series_cover WHERE series_id = %s", series_id(world, kavita_id))[0][0]
    return config.to_local(world.cfg, path)


def meta(world, kavita_id):
    return world.kavita.metadata_rows[kavita_id]


def no_fields(*, ani_list_id):
    """Return series fields with nothing but an AniList id."""
    return merge.SeriesFields(
        summary=None,
        genres=(),
        tags=(),
        status=None,
        age_rating=None,
        age_rating_kavita=None,
        language=None,
        writers=(),
        pencillers=(),
        links=(),
        kavita_ids={"aniListId": ani_list_id, "malId": None, "mangaBakaId": None},
    )


def field_writes(world):
    return [w for w in world.kavita.writes if w[0] in ("metadata", "series", "cover")]


@budget(load="db")
def test_export_writes_the_series_fields_locked_and_then_nothing_while_they_hold(world):
    kavita_id = checked(world, language="ko")
    world.run(export)
    m = meta(world, kavita_id)
    assert (m["summary"], m["publicationStatus"], m["ageRating"], m["language"]) == ("Hunters rise.", 2, 8, "ko"), (
        "summary from MangaBaka, HTML dropped; completed; suggestive is Teen; MangaDex's original language"
    )
    locks = (m["summaryLocked"], m["publicationStatusLocked"], m["ageRatingLocked"], m["languageLocked"])
    assert locks == (True, True, True, True), "each scalar written locks its own field"
    genres = sorted(g["title"] for g in m["genres"])
    assert genres == ["Action", "Completed", "Fantasy"], "MangaBaka's genres and the status rule"
    assert m["genresLocked"], "MangaBaka's genres and the status rule"
    assert "https://mangabaka.org/50" in m["webLinks"]
    before = len(field_writes(world))
    world.run(export)
    assert len(field_writes(world)) == before, "nothing changed: no Kavita write"


@budget(load="db")
def test_a_field_a_person_locked_is_kept_and_reported_once(world, caplog):
    kavita_id = checked(world)
    world.kavita.metadata_rows[kavita_id] |= {"summary": "My own words", "summaryLocked": True}
    world.run(export)
    world.run(export)
    assert meta(world, kavita_id)["summary"] == "My own words", "a hand-locked field is never overwritten"
    assert len([r for r in caplog.records if "locked by hand" in r.getMessage()]) == 1, "reported once"


@budget(load="db")
def test_a_field_the_old_tool_wrote_is_replaced(world):
    kavita_id = checked(world)
    world.kavita.metadata_rows[kavita_id] |= {"summary": "Old tool text", "summaryLocked": True}
    sid = world.rows("SELECT id FROM series WHERE kavita_series_id = %s", kavita_id)[0][0]
    execute(world, "INSERT INTO series_import (series_id, fields) VALUES (%s, '[\"summary\"]')", sid)
    world.run(export)
    assert meta(world, kavita_id)["summary"] == "Hunters rise.", "the old tool's locked value is the pipeline's"


@budget(load="db")
def test_a_tag_rule_change_rewrites_every_series_with_no_source_request(world, monkeypatch):
    tags_v2 = [{"name": "Nobility", "weight": "core"}, {"name": "Revenge", "weight": "core"}]
    kavita_id = checked(world, tags_v2=tags_v2)
    world.run(export)
    assert "nobility" in {t["title"].lower() for t in meta(world, kavita_id)["tags"]}
    calls = len(world.sources.calls)
    real = kavita_write.tags.load

    def edited():
        rules = real()
        table = {**rules.table, ("tag", "nobility"): ("remove", "")}  # as a consolidation.csv row removing it
        return rules.__class__(**{**rules.__dict__, "fingerprint": "edited", "table": table})

    monkeypatch.setattr(kavita_write.tags, "load", edited)
    world.run(export)
    assert {t["title"].lower() for t in meta(world, kavita_id)["tags"]} == {"revenge"}, "recomputed and written"
    assert len(world.sources.calls) == calls, "from stored records alone"


@budget(load="db")
def test_no_series_write_while_a_library_scan_is_awaited(world, monkeypatch):
    checked(world)
    monkeypatch.setattr(export, "scan_awaited", lambda _ctx: "2026-11-15T00:00:00+00:00")
    world.run(export)
    assert field_writes(world) == [], "Kavita holds writes while its scan runs: a later run writes"


@budget(load="db")
def test_the_cover_is_uploaded_once(world):
    kavita_id = checked(world)
    out = io.BytesIO()
    Image.new("RGB", (1600, 10)).save(out, "PNG")
    manga = world.manga("Solo Leveling")
    world.suwayomi.thumbnails[manga] = out.getvalue()
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    world.run(export)
    world.run(export)
    assert [w for w in world.kavita.writes if w[0] == "cover"] == [("cover", kavita_id)]
    assert world.kavita.covers[kavita_id] == out.getvalue()


@budget(load="db")
def test_a_series_never_checked_gets_no_write(world):
    world.kavita_series("Solo Leveling")
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        rules = kavita_write.tags.load()
        assert kavita_write.due(ctx, rules, duplicates=kavita_write.duplicate_series(ctx)) == [], "no data, no write"


@budget(load="db")
def test_a_write_that_fails_partway_keeps_the_fields_already_written_as_the_pipelines(world, monkeypatch):
    kavita_id = checked(world, tags_v2=[{"name": "Nobility", "weight": "core"}])
    real = world.kavita.update_metadata
    calls = []

    def flaky(metadata):
        calls.append(1)
        if len(calls) == 2:  # the genres update fails after the plain fields went through
            raise kavita_write.http.HttpError(500, "http://kavita.invalid/api/Series/metadata", b"Could not update")
        real(metadata)

    with monkeypatch.context() as m:
        m.setattr(world.kavita, "update_metadata", flaky)
        world.run(export)
    world.sources.mangabaka.records[("series", "50")]["description"] = "New words."
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    world.run(export)
    assert meta(world, kavita_id)["summary"] == "New words.", "the summary written before the failure is the pipeline's"


@budget(load="db")
def test_a_series_kavita_recreated_is_written_afresh(world):
    kavita_id = checked(world)
    world.run(export)
    sid = world.rows("SELECT id FROM series WHERE kavita_series_id = %s", kavita_id)[0][0]
    world.kavita.series_rows[kavita_id + 50] = {**world.kavita.series_rows[kavita_id], "id": kavita_id + 50}
    execute(world, "UPDATE series SET kavita_series_id = %s WHERE id = %s", kavita_id + 50, sid)
    world.run(export)
    assert meta(world, kavita_id + 50)["summary"] == "Hunters rise.", "the new Kavita series gets the fields"


@budget(load="db")
def test_a_cover_a_person_uploaded_is_kept(world):
    kavita_id = checked(world)
    out = io.BytesIO()
    Image.new("RGB", (1600, 10)).save(out, "PNG")
    world.suwayomi.thumbnails[world.manga("Solo Leveling")] = out.getvalue()
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    world.kavita.set_cover(kavita_id, f"series{kavita_id}.jpg", b"manual-cover")  # uploaded in Kavita's UI
    world.run(export)
    world.run(export)
    assert [w for w in world.kavita.writes if w[0] == "cover"] == [], "never replaced"
    assert world.kavita.covers[kavita_id] == b"manual-cover", "the person's image stays"


@budget(load="db")
def test_a_cover_replaces_a_scan_made_one_and_is_not_uploaded_again_while_it_holds(world):
    kavita_id = checked(world)
    world.kavita.set_cover(kavita_id, "v70_c7.avif", b"first page")  # made by a scan: the chapter's cover file
    with_covers(world, "Solo Leveling")
    world.run(export)
    assert [w for w in world.kavita.writes if w[0] == "cover"] == [("cover", kavita_id)], "a scan's cover is no one's"
    assert due(world) == [], "Kavita serves the upload: the series is settled"
    execute(world, "UPDATE series_check SET data_version = data_version + 1")  # its fields are due, not its cover
    world.run(export)
    assert [w for w in world.kavita.writes if w[0] == "cover"] == [("cover", kavita_id)], "not uploaded again"


@budget(load="db")
def test_lists_compare_by_kavitas_name_key_and_people_are_written(world):
    kavita_id = checked(world)
    world.kavita.metadata_rows[kavita_id] = {
        "seriesId": kavita_id,
        "webLinks": "",
        "genres": [{"id": 1, "title": "action"}, {"id": 2, "title": "Fant-asy"}],
        "genresLocked": True,
    }
    sid = world.rows("SELECT id FROM series WHERE kavita_series_id = %s", kavita_id)[0][0]
    world.sources.anilist.records[("media", "9")] = {
        "id": 9,
        "staff": {"edges": [{"role": "Story & Art", "node": {"name": {"full": "Chugong"}}}]},
    }
    execute(world, "INSERT INTO series_source_id VALUES (%s, 'anilist', 'human', '9')", sid)
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    world.run(export)
    m = meta(world, kavita_id)
    assert [g["title"] for g in m["genres"]][:2] == ["action", "Fant-asy"], "the same names under Kavita's key"
    assert [p["name"] for p in m["writers"]] == ["Chugong"], "added, locked"
    assert m["writerLocked"], "added, locked"
    assert [p["name"] for p in m["pencillers"]] == ["Chugong"]
    m["writers"].append({"id": 5, "name": "From A File"})  # Kavita keeps file people
    execute(world, "UPDATE series_check SET data_version = data_version + 1")
    world.run(export)
    assert [p["name"] for p in meta(world, kavita_id)["writers"]] == ["Chugong", "From A File"], "only added"


@budget(load="db")
def test_a_list_whose_prune_fails_stays_the_pipelines(world, monkeypatch, caplog):
    kavita_id = checked(world)
    world.kavita.metadata_rows[kavita_id] = {
        "seriesId": kavita_id,
        "webLinks": "",
        "genres": [{"id": 1, "title": "Horror"}],
        "genresLocked": False,
    }
    real = world.kavita.update_metadata

    def prune_fails(metadata):
        titles = {g["title"] for g in metadata.get("genres") or []}
        if "Horror" not in titles and "Action" in titles:  # the prune: Horror dropped
            raise kavita_write.http.HttpError(500, "http://kavita.invalid/api/Series/metadata", b"Could not update")
        real(metadata)

    with monkeypatch.context() as m:
        m.setattr(world.kavita, "update_metadata", prune_fails)
        world.run(export)
    world.run(export)
    genres = sorted(g["title"] for g in meta(world, kavita_id)["genres"])
    assert genres == ["Action", "Completed", "Fantasy"], "the next run prunes: the half-written list is the pipeline's"
    assert not [r for r in caplog.records if "locked by hand" in r.getMessage()]


@budget(load="db")
def test_a_check_committed_between_the_reads_leaves_the_series_due(world, monkeypatch):
    kavita_id = checked(world)
    real = kavita_write.merge.stored

    def then_a_check(conn, sid, rules):
        fields = real(conn, sid, rules)
        execute(world, "UPDATE series_check SET data_version = data_version + 1")  # another part's check commits
        return fields

    monkeypatch.setattr(kavita_write.merge, "stored", then_a_check)
    world.run(export)
    assert due(world) == [kavita_id], "fields read before the check are recorded under the version before it: due"


@budget(load="db")
def test_a_status_lock_on_a_series_the_old_tool_wrote_is_replaced(world):
    kavita_id = checked(world)
    world.kavita.metadata_rows[kavita_id] |= {"publicationStatus": 0, "publicationStatusLocked": True}
    sid = series_id(world, kavita_id)
    execute(world, "INSERT INTO series_import (series_id, fields) VALUES (%s, '[\"summary\"]')", sid)
    world.run(export)
    assert meta(world, kavita_id)["publicationStatus"] == 2, (
        "a locked status on a series the old tool wrote fields of is the old tool's: MangaBaka's Completed replaces it"
    )


@budget(load="db")
def test_a_status_lock_on_a_series_the_old_tool_never_wrote_is_kept_and_reported_once(world, caplog):
    kavita_id = checked(world)
    world.kavita.metadata_rows[kavita_id] |= {"publicationStatus": 0, "publicationStatusLocked": True}
    world.run(export)
    world.run(export)
    assert meta(world, kavita_id)["publicationStatus"] == 0, "no import row: the locked status is a person's"
    reports = [r for r in caplog.records if "status locked by hand" in r.getMessage()]
    assert len(reports) == 1, "a person's locked status is reported once"


@budget(load="db")
def test_a_writers_list_locked_by_hand_gains_the_source_name_and_keeps_the_persons(world):
    kavita_id = checked(world)
    world.kavita.metadata_rows[kavita_id] = {
        "seriesId": kavita_id,
        "webLinks": "",
        "writers": [{"id": 5, "name": "Their Pick"}],
        "writerLocked": True,
    }
    world.sources.anilist.records[("media", "9")] = {
        "id": 9,
        "staff": {"edges": [{"role": "Story", "node": {"name": {"full": "Chugong"}}}]},
    }
    execute(world, "INSERT INTO series_source_id VALUES (%s, 'anilist', 'human', '9')", series_id(world, kavita_id))
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    world.run(export)
    m = meta(world, kavita_id)
    assert [p["name"] for p in m["writers"]] == ["Their Pick", "Chugong"], "people are only added, locked or not"
    assert m["writerLocked"], "the list stays locked"


@budget(load="db")
def test_provider_ids_reach_kavita_through_the_series_update(world):
    kavita_id = checked(world)
    world.run(export)
    updates = [w for w in world.kavita.writes if w[0] == "series"]
    assert updates == [("series", kavita_id, {"mangaBakaId": 50})], "the MangaBaka id is set on the Kavita series"


@budget(load="db")
def test_a_series_kavita_no_longer_holds_is_not_tried_again_until_its_data_changes(world):
    kavita_id = checked(world)
    del world.kavita.series_rows[kavita_id]
    world.run(export)
    assert due(world) == [], "not written, and not due again on the next export"
    execute(world, "UPDATE series_check SET data_version = data_version + 1")
    assert due(world) == [kavita_id], "due again once its data version rises"


@budget(load="db")
def test_a_cover_file_that_cannot_be_read_leaves_the_next_series_written(world, monkeypatch, caplog):
    first = checked(world)
    second = checked(world, name="Tower Of God", mb_id=51)
    with_covers(world, "Solo Leveling", "Tower Of God")
    unreadable = cover_path(world, first)
    real = Path.read_bytes

    def read_bytes(path):
        if path == unreadable:
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    world.run(export)
    assert [w for w in world.kavita.writes if w[0] == "cover"] == [("cover", second)], "the next series' cover goes up"
    assert due(world) == [first], "the series whose cover could not be read stays due"
    assert [r for r in caplog.records if "fields not written" in r.getMessage()], "the failure is logged"


@budget(load="db")
def test_a_cover_kavita_does_not_serve_is_recorded_first_and_the_series_stays_due(world, monkeypatch):
    kavita_id = checked(world)
    with_covers(world, "Solo Leveling")

    def not_served(kid, _image):
        msg = f"Kavita accepted the cover of series {kid} but does not serve it"
        raise kavita_client.CoverError(msg)

    monkeypatch.setattr(world.kavita, "upload_cover", not_served)
    world.run(export)
    sid = series_id(world, kavita_id)
    recorded = world.rows("SELECT cover_sha256 FROM series_written WHERE series_id = %s", sid)
    current = world.rows("SELECT sha256 FROM series_cover WHERE series_id = %s", sid)
    assert recorded == current, "the cover is recorded before its upload: a failed check never makes it a person's"
    assert due(world) == [kavita_id], "the series stays due"


@budget(load="db")
def test_a_series_reply_missing_a_field_leaves_that_series_unwritten_and_the_next_written(world, monkeypatch, caplog):
    first = checked(world)
    second = checked(world, name="Tower Of God", mb_id=51)
    real = world.kavita.update_series

    def missing_field(series, **changes):
        if series["id"] == first:
            msg = f"Kavita's reply for series {first} lacks cbrId"
            raise kavita_client.ReplyError(msg)
        real(series, **changes)

    monkeypatch.setattr(world.kavita, "update_series", missing_field)
    world.run(export)
    assert due(world) == [first], "the series Kavita's reply fails stays due"
    assert ("series", second, {"mangaBakaId": 51}) in world.kavita.writes, "the next series is written"
    assert [r for r in caplog.records if "fields not written" in r.getMessage()], "the failure is logged"


@budget(load="db")
def test_a_lock_only_import_row_takes_over_the_locked_lists_and_status(world):
    kavita_id = checked(world, tags_v2=[{"name": "Nobility", "weight": "core"}])
    world.kavita.metadata_rows[kavita_id] |= {
        "genres": [{"id": 1, "title": "Old Genre"}],
        "genresLocked": True,
        "tags": [{"id": 2, "title": "Old Tag"}],
        "tagsLocked": True,
        "publicationStatus": 0,
        "publicationStatusLocked": True,
    }
    execute(
        world,
        'INSERT INTO series_import (series_id, fields) VALUES (%s, \'["genres", "tags"]\')',
        series_id(world, kavita_id),
    )
    world.run(export)
    m = meta(world, kavita_id)
    assert sorted(g["title"] for g in m["genres"]) == ["Action", "Completed", "Fantasy"], (
        "a list series_import recorded from Kavita's lock is the old tool's: replaced, pruned"
    )
    assert [t["title"] for t in m["tags"]] == ["Nobility"], (
        "a list series_import recorded from Kavita's lock is the old tool's: replaced, pruned"
    )
    assert m["publicationStatus"] == 2, "a lock-only import row makes the locked status the old tool's too"


def anilist_in_kavita(world, kavita_id, al_id):
    """Give the Kavita series an AniList id and a link to its page."""
    world.kavita.series_rows[kavita_id]["aniListId"] = al_id
    world.kavita.metadata_rows[kavita_id] = {"seriesId": kavita_id, "webLinks": f"https://anilist.co/manga/{al_id}"}


def anilist_links(world, kavita_id):
    return [u for u in meta(world, kavita_id)["webLinks"].split(",") if "anilist.co" in u]


@budget(load="db")
def test_a_persons_anilist_id_replaces_the_wrong_id_and_link_in_kavita(world, caplog):
    kavita_id = world.kavita_series("Solo Leveling")
    anilist_in_kavita(world, kavita_id, 1)
    world.sources.anilist.records[("media", "1")] = {"id": 1, "format": "MANGA"}
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn:
        human.set_id(conn, series_id(world, kavita_id), "anilist", "2")
    world.sources.anilist.records[("media", "2")] = {"id": 2, "format": "MANGA"}
    world.run(intake)
    with caplog.at_level("INFO"):
        world.run(export)
    assert world.kavita.series_rows[kavita_id]["aniListId"] == 2, "the person's id"
    assert anilist_links(world, kavita_id) == ["https://anilist.co/manga/2"], "the wrong link removed, the right added"
    assert "web link https://anilist.co/manga/1 removed" in caplog.text, "each removal logged"


@budget(load="db")
def test_an_anilist_id_whose_record_is_a_novels_is_cleared_to_0_with_its_links(world):
    kavita_id = world.kavita_series("Solo Leveling")
    anilist_in_kavita(world, kavita_id, 1)
    world.sources.anilist.records[("media", "1")] = {"id": 1, "format": "NOVEL"}
    world.run(intake)
    world.run(export)
    assert world.kavita.series_rows[kavita_id]["aniListId"] == 0, "0 clears Kavita's AniList id"
    assert anilist_links(world, kavita_id) == [], "no AniList page is the series'"
    before = len(field_writes(world))
    world.run(export)
    assert len(field_writes(world)) == before, "nothing written again"


@budget(load="db")
def test_no_0_is_written_over_an_anilist_id_kavita_does_not_hold(world):
    world.kavita_series("Solo Leveling")
    world.suwayomi.add_tracker(world.manga("Solo Leveling"), 2, 1)
    world.sources.anilist.records[("media", "1")] = {"id": 1, "format": "NOVEL"}
    world.run(intake)
    known = world.rows("SELECT source, origin, source_id FROM series_source_id WHERE source = 'anilist'")
    assert known == [("anilist", "suwayomi", "1")], "the novel's id is the series' AniList id"
    world.run(export)
    assert not [w for w in world.kavita.writes if w[0] == "series" and "aniListId" in w[2]], "Kavita holds none"


@budget(load="db")
def test_a_found_anilist_record_writes_its_id_and_keeps_other_sources_links(world):
    kavita_id = world.kavita_series("Solo Leveling")
    anilist_in_kavita(world, kavita_id, 1)
    world.kavita.metadata_rows[kavita_id]["webLinks"] += ",https://example.com/solo"
    world.sources.anilist.records[("media", "1")] = {"id": 1, "format": "MANGA"}
    world.run(intake)
    world.run(export)
    assert meta(world, kavita_id)["webLinks"] == "https://anilist.co/manga/1,https://example.com/solo", (
        "nothing removed"
    )
    assert not [w for w in world.kavita.writes if w[0] == "series" and "aniListId" in w[2]], "Kavita holds it already"


@budget(load="db")
def test_a_mangaupdates_link_to_another_id_than_the_persons_is_removed(world):
    kavita_id = checked(world)
    wrong, right = str(int("04gtb06", 36)), str(int("04gtb07", 36))
    world.kavita.metadata_rows[kavita_id]["webLinks"] = "https://www.mangaupdates.com/series/04gtb06"
    with closing(db.connect(world.cfg)) as conn:
        execute(
            world,
            "DELETE FROM series_source_id WHERE series_id = %s AND source = 'mangaupdates'",
            series_id(world, kavita_id),
        )
        human.set_id(conn, series_id(world, kavita_id), "mangaupdates", right)
    world.sources.mangaupdates.records[("series", right)] = {"title": "Solo Leveling", "type": "Manhwa"}
    world.run(intake)
    world.run(export)
    links = meta(world, kavita_id)["webLinks"]
    assert "mangaupdates.com/series/4gtb07" in links, "the person's page added"
    assert "04gtb06" not in links, f"the link to {wrong} removed"


@budget(load="db")
def test_a_written_series_gaining_a_wrong_link_gets_only_the_removal(world):
    kavita_id = checked(world)
    world.run(export)
    world.kavita.metadata_rows[kavita_id]["webLinks"] += ",https://mangabaka.org/99"
    execute(world, "UPDATE series_check SET data_version = data_version + 1")  # due again
    before = len(field_writes(world))
    world.run(export)
    assert field_writes(world)[before:] == [("metadata", kavita_id)], "1 metadata write, nothing else"
    assert "mangabaka.org/99" not in meta(world, kavita_id)["webLinks"], "the link to another MangaBaka id removed"


# ---------------------------------------------------------------- provider ids and the Duplicate tag


@budget(load="pure")
def test_provider_ids_are_sent_with_the_series_as_kavita_holds_it_now():
    """The series update resends the whole series: read anew, a name changed since the run's first read is kept."""
    earlier = kavita_series(7, "Old")
    now = kavita_series(7, "New")
    svc = CannedService(
        "kavita",
        {
            "/api/Plugin/authenticate": {"token": "t1"},
            "/api/Series/metadata": {"seriesId": 7, "webLinks": ""},
            "/api/Series/7": Each([earlier, now]),
            "/api/Series/update": {},
        },
    )
    kv = kavita_client.Kavita("http://kavita.invalid/", "secret-key", {"/kavita": "/mnt/share"}, svc)
    assert kv.series(7) == earlier
    kavita_write.links_and_ids(kv, 7, no_fields(ani_list_id=9))
    (update,) = [body for _, path, body in svc.sent if path == "/api/Series/update"]
    assert (update["name"], update["aniListId"]) == ("New", 9), "the ids go out with the series as Kavita holds it"


@budget(load="pure")
def test_no_provider_id_is_sent_for_a_series_kavita_dropped_since_the_runs_first_read():
    svc = CannedService(
        "kavita",
        {
            "/api/Plugin/authenticate": {"token": "t1"},
            "/api/Series/metadata": {"seriesId": 7, "webLinks": ""},
            "/api/Series/7": Each([kavita_series(7, "Old"), http.HttpError(404, "http://kavita.invalid/x", b"")]),
            "/api/Series/update": {},
        },
    )
    kv = kavita_client.Kavita("http://kavita.invalid/", "secret-key", {"/kavita": "/mnt/share"}, svc)
    assert kv.series(7) is not None
    kavita_write.links_and_ids(kv, 7, no_fields(ani_list_id=9))
    assert [c for c in svc.sent if c[1] == "/api/Series/update"] == [], "a series Kavita no longer holds gets no write"


@budget(load="pure")
def test_find_duplicates_matches_ids_and_bracket_stripped_names_and_skips_parts_and_exempt():
    entries: list[merge.DuplicateEntry] = [
        {"series_id": 1, "library_id": 4, "name": "Solo Leveling", "ids": {}},
        {"series_id": 2, "library_id": 4, "name": "Solo Leveling (Official) [Color]", "ids": {}},
        {"series_id": 3, "library_id": 9, "name": "Solo Leveling", "ids": {}},  # other library
        {"series_id": 4, "library_id": 4, "name": "Alpha", "ids": {"anilist": "999"}},
        {"series_id": 5, "library_id": 4, "name": "Beta", "ids": {"anilist": "999"}},
        {"series_id": 6, "library_id": 4, "name": "Tower Part 1", "ids": {"mangadex": MD}},
        {"series_id": 7, "library_id": 4, "name": "Tower Part 2", "ids": {"mangadex": MD}},
        {"series_id": 8, "library_id": 4, "name": "Solo Leveling (Webtoon)", "ids": {}},
    ]
    assert merge.find_duplicates(entries) == {1, 2, 4, 5, 8}, (
        "same-library name/id matches are grouped; other libraries and numbered parts are excluded"
    )
    assert merge.find_duplicates(entries, exempt={2}) == {1, 4, 5, 8}, (
        "exempting 1 member of a 3-way group leaves the other 2 paired"
    )
    assert merge.find_duplicates(entries, exempt={4}) == {1, 2, 8}, "exempting 1 member of a pair clears both members"


@budget(load="db")
def test_a_duplicate_series_write_adds_the_duplicate_tag_to_its_stored_tags(world):
    kavita_id = checked(world, tags_v2=[{"name": "Nobility", "weight": "core"}])
    sid = series_id(world, kavita_id)
    with closing(db.connect(world.cfg)) as conn:
        rules = kavita_write.tags.load()
        ctx = world.context(conn, "export")
        stored = merge.stored(conn, sid, rules).tags
        assert stored, "the stored fields hold tags"
        assert "Duplicate" not in stored, "the stored fields know nothing of duplicates"
        kavita_write.write(ctx, sid, rules, duplicate=True)
    sent = [t["title"] for t in meta(world, kavita_id).get("tags", [])]
    assert sent == [*stored, "Duplicate"], "a duplicate series' tags are its stored tags and Duplicate"


@budget(5.0, load="db")
def test_duplicate_tag_is_added_and_pruned_when_peers_or_not_duplicates_change(world):
    kid_a = checked(world, name="Solo Leveling", mb_id=50)
    world.run(export)
    assert "Duplicate" not in [t["title"] for t in meta(world, kid_a).get("tags", [])], (
        "single series has no Duplicate tag"
    )
    assert due(world) == [], "written series is up to date"

    # Adding a same-library peer with matching bracket-stripped name re-queues series A automatically.
    kid_b = checked(world, name="Solo Leveling (Official)", mb_id=51)
    assert sorted(due(world)) == sorted([kid_a, kid_b]), (
        "adding a duplicate peer makes the already-written series due again without bumping its data_version"
    )
    world.run(export)
    assert "Duplicate" in [t["title"] for t in meta(world, kid_a).get("tags", [])], "series A gets Duplicate tag"
    assert "Duplicate" in [t["title"] for t in meta(world, kid_b).get("tags", [])], "series B gets Duplicate tag"
    assert due(world) == [], "both series are up to date once tagged"

    # Exempting series B via not_duplicates: true re-queues both A and B and prunes Duplicate from both
    # (even when Duplicate was the only tag on the series).
    execute(world, "UPDATE series SET rules_key = name WHERE rules_key IS NULL")
    ((rules_key_b,),) = world.rows("SELECT rules_key FROM series WHERE kavita_series_id = %s", kid_b)
    assert rules_key_b is not None, "rules_key is set on the series"
    overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{rules_key_b}.yaml").write_text("not_duplicates: true\n", encoding="utf-8")
    assert sorted(due(world)) == sorted([kid_a, kid_b]), (
        "setting not_duplicates: true re-queues both peers to prune Duplicate"
    )
    world.run(export)
    assert "Duplicate" not in [t["title"] for t in meta(world, kid_a).get("tags", [])], "Duplicate pruned from series A"
    assert "Duplicate" not in [t["title"] for t in meta(world, kid_b).get("tags", [])], "Duplicate pruned from series B"
    assert due(world) == [], "both series stay up to date after pruning"


@budget(5.0, load="db")
def test_a_malformed_override_leaves_its_groups_duplicate_tags_as_they_are(world):
    kid_a = checked(world, name="Solo Leveling", mb_id=50)
    kid_b = checked(world, name="Solo Leveling (Official)", mb_id=51)
    execute(world, "UPDATE series SET rules_key = name WHERE rules_key IS NULL")
    ((rules_key_b,),) = world.rows("SELECT rules_key FROM series WHERE kavita_series_id = %s", kid_b)
    overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    override = overrides / f"{rules_key_b}.yaml"
    override.write_text("not_duplicates: true\n", encoding="utf-8")
    world.run(export)
    assert due(world) == [], "both series written without the Duplicate tag while B is exempt"

    override.write_text("not_duplicates: [\n", encoding="utf-8")
    assert due(world) == [], "a malformed override changes no Duplicate tag of its group"
    world.run(export)
    for kid in (kid_a, kid_b):
        assert "Duplicate" not in [t["title"] for t in meta(world, kid).get("tags", [])], (
            "a series whose tag depends on a malformed override keeps its last one"
        )


@budget(5.0, load="db")
def test_a_malformed_override_keeps_the_duplicate_tags_of_a_tagged_pair(world):
    kid_a = checked(world, name="Solo Leveling", mb_id=50)
    kid_b = checked(world, name="Solo Leveling (Official)", mb_id=51)
    world.run(export)
    for kid in (kid_a, kid_b):
        assert "Duplicate" in [t["title"] for t in meta(world, kid).get("tags", [])], "the pair starts tagged"

    execute(world, "UPDATE series SET rules_key = name WHERE rules_key IS NULL")
    ((rules_key_b,),) = world.rows("SELECT rules_key FROM series WHERE kavita_series_id = %s", kid_b)
    overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{rules_key_b}.yaml").write_text("not_duplicates: [\n", encoding="utf-8")
    # A's last write did not finish: its inputs say nothing, its recorded tags still hold Duplicate
    execute(world, "UPDATE series_written SET inputs = %s WHERE series_id = %s", "", series_id(world, kid_a))
    world.run(export)
    for kid in (kid_a, kid_b):
        assert "Duplicate" in [t["title"] for t in meta(world, kid).get("tags", [])], (
            "a series whose tag depends on a malformed override keeps its last one: never removed"
        )


@budget(5.0, load="db")
def test_a_malformed_override_does_not_hold_a_tag_its_readable_peer_settles(world):
    kid_a = checked(world, name="Solo Leveling", mb_id=50)
    kid_b = checked(world, name="Solo Leveling (Official)", mb_id=51)
    world.run(export)
    execute(world, "UPDATE series SET rules_key = name WHERE rules_key IS NULL")
    overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    for kid, text in ((kid_a, "not_duplicates: true\n"), (kid_b, "not_duplicates: [\n")):
        ((rules_key,),) = world.rows("SELECT rules_key FROM series WHERE kavita_series_id = %s", kid)
        (overrides / f"{rules_key}.yaml").write_text(text, encoding="utf-8")
    world.run(export)
    for kid in (kid_a, kid_b):
        assert "Duplicate" not in [t["title"] for t in meta(world, kid).get("tags", [])], (
            "B's only peer is exempt by a readable file: B's own malformed file decides nothing"
        )


@budget(5.0, load="db")
def test_an_error_reply_to_the_duplicate_checks_series_list_still_requests_the_scan(world, monkeypatch):
    kid = checked(world, name="Solo Leveling", mb_id=50)
    checked(world, name="Solo Leveling (Official)", mb_id=51)
    execute(world, "UPDATE series SET scan_due = 1")

    def refused(_library_id):
        raise http.HttpError(500, "http://kavita.invalid/api/Series/all-v2", b"")

    monkeypatch.setattr(world.kavita, "series_in_library", refused)
    world.run(export)
    assert ("scan_library", world.cfg["kavita"]["library_id"]) in world.kavita.writes, (
        "an error reply to the series list ends only the field writes; the scan is still requested"
    )
    assert not [w for w in field_writes(world) if w[1] == kid], "no series field is written without the duplicate check"


@budget(5.0, load="db")
def test_deleting_duplicate_peer_in_kavita_prunes_duplicate_from_survivor(world):
    kid_a = checked(world, name="Solo Leveling", mb_id=50)
    kid_b = checked(world, name="Solo Leveling (Official)", mb_id=51)
    world.run(export)
    assert "Duplicate" in [t["title"] for t in meta(world, kid_a).get("tags", [])], "survivor starts tagged Duplicate"

    # Deleting the redundant copy in Kavita leaves its DB row, but live library filtering excludes it.
    del world.kavita.series_rows[kid_b]
    assert kid_a in due(world), "deleting peer in Kavita re-queues survivor even before next library.sync"
    world.run(export)
    assert "Duplicate" not in [t["title"] for t in meta(world, kid_a).get("tags", [])], (
        "Duplicate pruned from survivor after peer deletion"
    )
    assert due(world) == [], "both survivor and deleted peer settle after export"


@budget(5.0, load="db")
def test_duplicate_pruned_from_imported_or_multi_tag_series_when_sources_give_no_tags(world):
    kid = checked(world, name="Solo Leveling", mb_id=50)
    sid = series_id(world, kid)
    # Locked tags `series_import` records, Duplicate among them, while the sources give no tags.
    world.kavita.metadata_rows[kid]["tags"] = [
        {"id": 1, "title": "ImportedTag"},
        {"id": 2, "title": "Duplicate"},
    ]
    world.kavita.metadata_rows[kid]["tagsLocked"] = True
    execute(
        world,
        "INSERT INTO series_import (series_id, fields) VALUES (%s, %s)",
        sid,
        '["tags"]',
    )
    world.run(export)
    titles = [t["title"] for t in meta(world, kid).get("tags", [])]
    assert titles == ["ImportedTag"], (
        "Duplicate is pruned from imported locked tags while non-Duplicate tags stay when sources give none"
    )


@budget(5.0, load="db")
def test_pruning_duplicate_when_sources_give_no_tags_does_not_lock_out_future_tags_and_adding_preserves_existing(
    world,
):
    """_list_key returns [] not None, and adding Duplicate with 0 source tags keeps existing Kavita tags."""
    # Part 1: Adding Duplicate when sources give 0 tags preserves existing Kavita tags.
    kid_a = checked(world, name="Solo Leveling", mb_id=50)
    world.kavita.metadata_rows[kid_a]["tags"] = [{"id": 1, "title": "ExistingTag"}]
    kid_b = checked(world, name="Solo Leveling (Official)", mb_id=51)
    world.run(export)
    tags_a = sorted(t["title"] for t in meta(world, kid_a).get("tags", []))
    assert tags_a == ["Duplicate", "ExistingTag"], "adding Duplicate with 0 source tags must preserve ExistingTag"

    # Part 2: Pruning Duplicate on kid_b (0 existing tags) stores [] and does NOT lock out future tag writes.
    del world.kavita.series_rows[kid_a]
    world.run(export)
    assert meta(world, kid_b).get("tags", []) == [], "Duplicate pruned cleanly leaving empty tag list"

    # Now sources gain a tag on kid_b; next export must write it instead of thinking [] != None is locked by hand.
    world.sources.mangabaka.records[("series", "51")] = {
        "id": 51,
        "title": "Solo Leveling (Official)",
        "tags_v2": [{"name": "Nobility", "weight": "core"}],
    }
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    world.run(intake)
    world.run(export)
    tags_after = [t["title"] for t in meta(world, kid_b).get("tags", [])]
    assert tags_after == ["Nobility"], f"expected future tag write after pruning Duplicate, got {tags_after!r}"


@budget(5.0, load="db")
def test_set_id_myanimelist_urgent_wait_and_novel_anilist_advance_kavita_writes(world):
    """set-id invalidates source fetched + raises data_version + export waits while urgent."""
    kid = checked(world, name="Solo Leveling", mb_id=50)
    sid = series_id(world, kid)
    world.run(export)
    assert world.kavita.series_rows[kid].get("malId") in (None, 0)

    # set-id myanimelist must raise data_version and mark urgent; export must wait until intake checks.
    with closing(db.connect(world.cfg)) as conn:
        human.set_id(conn, sid, "myanimelist", "121496")
    assert due(world) == [], "export must wait while series_check.urgent is true"
    world.run(intake)
    assert kid in due(world), "after urgent check completes, series is due to write malId/webLink"
    world.run(export)
    assert world.kavita.series_rows[kid].get("malId") == 121496
    assert "myanimelist.net/manga/121496" in (meta(world, kid).get("webLinks") or "")

    # Adding a novel aniListId in Kavita after Check 1 must increment data_version and clear aniListId -> 0.
    world.kavita.series_rows[kid]["aniListId"] = 999
    world.sources.anilist.records[("media", "999")] = {"id": 999, "format": "NOVEL"}
    execute(world, "UPDATE series_check SET next_check_at = '2000-01-01T00:00:00+00:00'")
    ((before_ver,),) = world.rows("SELECT data_version FROM series_check WHERE series_id = %s", sid)
    world.run(intake)
    ((after_ver,),) = world.rows("SELECT data_version FROM series_check WHERE series_id = %s", sid)
    assert after_ver > before_ver, "novel aniListId added in Kavita must bump data_version"
    world.run(export)
    assert world.kavita.series_rows[kid].get("aniListId") == 0


@budget(5.0, load="db")
def test_set_id_anilist_none_clears_kavita_anilist_id_to_0_and_removes_links(world):
    """`series set-id anilist --none` writes aniListId 0 to Kavita and removes existing AniList webLinks."""
    kavita_id = world.kavita_series("Solo Leveling")
    anilist_in_kavita(world, kavita_id, 1)
    world.sources.anilist.records[("media", "1")] = {"id": 1, "format": "MANGA"}
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn:
        human.set_id(conn, series_id(world, kavita_id), "anilist", None)
    world.run(intake)
    world.run(export)
    assert world.kavita.series_rows[kavita_id]["aniListId"] == 0, "aniListId cleared to 0 after --none"
    assert anilist_links(world, kavita_id) == [], "AniList links removed after --none"
    before = len(field_writes(world))
    world.run(export)
    assert len(field_writes(world)) == before, "nothing written again once cleared"


@budget(5.0, load="db")
def test_kavita_write_run_fires_threshold_mid_loop_and_continues(world, monkeypatch):
    """run() fires on_threshold mid-loop on failure #5 without aborting and writes higher-ID healthy series."""
    kids = [world.kavita_series(f"Series {i}") for i in range(1, 7)]
    for kid in kids:
        world.kavita.series_rows[kid]["aniListId"] = 0
    world.run(intake)
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        sids = [r[0] for r in conn.execute("SELECT id FROM series ORDER BY id").fetchall()]
        failing = set(sids[:5])
        healthy = sids[5]
        written: list[int] = []
        fired: list[int] = []
        real_write = kavita_write.write

        def fake_write(c, sid, rules, *, duplicate):
            if sid in failing:
                raise http.HttpError(500, "http://kavita/api", b"boom")
            written.append(sid)
            assert fired == [1], "on_threshold must fire mid-loop on failure #5 before reaching series #6"
            return real_write(c, sid, rules, duplicate=duplicate)

        monkeypatch.setattr(kavita_write, "write", fake_write)
        failed = kavita_write.run(ctx, on_threshold=lambda: fired.append(1), threshold=5)
    assert (failed, fired, written) == (5, [1], [healthy])

    # Verify duplicate_series HttpError returns None without writing
    def fail_list(_ctx):
        raise http.HttpError(500, "http://kavita/series", b"down")

    monkeypatch.setattr(kavita_write, "duplicate_series", fail_list)
    with closing(db.connect(world.cfg)) as conn:
        assert kavita_write.run(world.context(conn, "export")) is None


@budget(5.0, load="db")
def test_kavita_write_noop_scalars_skips_intermediate_record(world, monkeypatch):
    """_write_scalars returns False when nothing changed and write() skips its intermediate record()."""
    kid = world.kavita_series("Solo Leveling")
    world.sources.anilist.records[("media", "1")] = {"id": 1, "format": "MANGA"}
    anilist_in_kavita(world, kid, 1)
    world.run(intake)
    world.run(export)
    sid = series_id(world, kid)
    execute(world, "UPDATE series_check SET data_version = data_version + 1 WHERE series_id = %s", sid)
    tx_calls = 0
    real_tx = db.transaction

    def track_tx(conn):
        nonlocal tx_calls
        tx_calls += 1
        return real_tx(conn)

    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        monkeypatch.setattr(kavita_write.db, "transaction", track_tx)
        kavita_write.write(ctx, sid, kavita_write.tags.load(), duplicate=False)
    assert tx_calls == 1, "unchanged scalars must skip intermediate record() transaction"
