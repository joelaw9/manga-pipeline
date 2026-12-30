"""Rebuilds (SPEC "Retroactive updates"): a pipeline file rebuilt from its original in retention."""

import argparse
import os
import shutil
import time
import zipfile
from contextlib import closing

import pytest

from manga_pipeline import (
    archive,
    cli,
    comicinfo,
    config,
    conversions,
    db,
    export,
    intake,
    process,
    restore,
    rewrite,
    status,
    workflow,
)
from manga_pipeline.db import sql
from manga_pipeline.junk import redecide, review

from tests import base_cfg
from tests.builders import config_file
from tests.test_better_copies import SERIES, library, pages, through
from tests.test_conversions import SERIES as ADOPTED
from tests.test_conversions import adopt, archive_of, png, set_cap
from tests.test_junk_offer import pages_cbz
from tests.test_rewrites import scan
from tests.timing import budget
from tests.world import World, cbz, decide_junk


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def manga(world):
    found = next((i for i, m in world.suwayomi.manga_rows.items() if m["title"] == SERIES), None)
    return found or world.manga(SERIES)


def published(world, name="Chapter 3", data=None):
    """Publish and confirm `name` (4 pages unless data) in the bulk series; return its file's row."""
    library(world)
    world.download(manga(world), name, data=data or pages(16, 4, name))
    through(world)
    scan(world)
    world.run(export)  # confirms it
    ((row,),) = world.rows("SELECT to_jsonb(p) FROM published_file p WHERE origin = 'pipeline' AND state = 'confirmed'")
    return row


def file_row(world, file_id):
    ((row,),) = world.rows("SELECT to_jsonb(p) FROM published_file p WHERE id = %s", file_id)
    return row


def rebuild(world, *file_ids):
    """Queue the files' rebuilds; return (how many queued, the listed lines)."""
    queued, listed = rebuild_offering(world, file_ids)
    return len(queued), listed


def rebuild_offering(world, file_ids, offers=()):
    """Queue the files' rebuilds offering `offers`; return (queued lines, listed lines)."""
    with closing(db.connect(world.cfg)) as conn:
        return conversions.rebuild(world.cfg, conn, list(file_ids), list(offers))


def run_rebuild(world):
    for part in (intake, process, export):
        world.run(part)


def fields(world, row):
    with zipfile.ZipFile(config.to_local(world.cfg, row["library_path"])) as z:
        return comicinfo.read_all(z.read(archive.COMICINFO))


KEPT = ("identity", "source", "source_name", "kind", "library_path")


@budget(load="db", seconds=30)
@pytest.mark.parametrize("name", ["Chapter 3", "Season 2 Chapter 3"], ids=["plain", "season-2"])
def test_a_rebuild_replaces_the_file_from_its_original_keeping_its_name_source_and_identity(world, name):
    before = published(world, name)
    xml = fields(world, before)
    assert rebuild(world, before["id"]) == (1, []), "queued: the identity parsed again, its season included"
    ((path,),) = world.rows("SELECT download_path FROM chapter WHERE status <> 'done'")
    assert path == f"staging/adopted/{before['id']}/{name}.cbz", "the link is named as the download was"
    run_rebuild(world)
    after = file_row(world, before["id"])
    assert {k: after[k] for k in KEPT} == {k: before[k] for k in KEPT}, "the row keeps the file's own fields"
    assert after["original"] == before["original"], "rebuild touches original and unlinks the staging link in place"
    assert not (config.abs_path(world.cfg["paths"]["staging"]) / "adopted" / str(before["id"]) / f"{name}.cbz").exists()
    adopted_dir = config.abs_path(world.cfg["paths"]["retention"]) / "adopted" / str(before["id"])
    assert not adopted_dir.exists() or list(adopted_dir.iterdir()) == [], "no duplicate hard link in retention/adopted/"
    assert after["previous"] is not None, "the replaced file is kept"
    now = fields(world, after)
    assert (now.get("Notes"), now.get("Web")) == (xml.get("Notes"), xml.get("Web")), "its source and URL kept"
    assert world.rows("SELECT count(*) FROM chapter WHERE status <> 'done'") == [(0,)], "nothing left open"
    assert "rebuild(s) open" not in "\n".join(_report(world)), "a done rebuild is not counted open"


@budget(load="db", seconds=40)
def test_a_second_rebuild_takes_the_url_and_suwayomi_chapter_of_the_first(world):
    before = published(world)
    ((url, suwayomi_id),) = world.rows("SELECT source_url, suwayomi_chapter_id FROM chapter WHERE id = 1")
    rebuild(world, before["id"])
    run_rebuild(world)
    scan(world)
    world.run(export)  # Kavita re-read the rebuilt file: it is no longer busy
    assert rebuild(world, before["id"]) == (1, []), "the newest download chapter is the first rebuild"
    assert world.rows("SELECT source_url, suwayomi_chapter_id FROM chapter WHERE status <> 'done'") == [
        (url, suwayomi_id)
    ]
    run_rebuild(world)
    after = file_row(world, before["id"])
    assert {k: after[k] for k in KEPT} == {k: before[k] for k in KEPT}, "a second rebuild keeps them too"
    assert after["original"] == before["original"], "a second rebuild keeps original without creating (2).cbz"
    assert "(2)" not in after["original"]


@budget(load="db", seconds=30)
def test_a_decision_changed_after_publish_reaches_the_file_by_its_rebuild(world):
    library(world)
    world.download(manga(world), "Chapter 3", data=cbz(pages=4, seed="3", credit=True))
    for _ in range(3):  # the credit page waits for a decision; a person keeps it
        through(world)
        decide_junk(world.cfg, "keep")
    through(world)
    scan(world)
    world.run(export)
    ((file_id, pages_in),) = world.rows("SELECT id, pages_in FROM published_file WHERE origin = 'pipeline'")
    assert pages_in == 5, "set up: published with its credit page"
    with closing(db.connect(world.cfg)) as conn:
        ((keep,),) = conn.execute(
            "SELECT id FROM decision WHERE nature = 'content' AND determiner = 'human' AND retired_by IS NULL"
        )
        redecide.redecide(conn, [keep], "junk", db.now(conn))
    rebuild(world, file_id)
    run_rebuild(world)
    after = file_row(world, file_id)
    with zipfile.ZipFile(config.to_local(world.cfg, after["library_path"])) as z:
        assert len(archive.archive_pages(z.namelist())) == 4, "the newly decided junk page is gone"


@budget(load="db", seconds=30)
def test_each_file_a_rebuild_cannot_take_is_listed_and_the_rest_queued(world):
    row = published(world)
    bulk = world.rows("SELECT min(id) FROM published_file WHERE origin = 'bulk'")[0][0]
    queued, listed = rebuild(world, 999999, row["id"], row["id"], bulk)
    assert queued == 1
    assert listed == [
        "file 999999: no such published file",
        f"file {row['id']}: named twice",
        f"file {bulk}: no original recorded",
    ]
    assert rebuild(world, row["id"]) == (0, [f"file {row['id']}: queued"]), "its rebuild is open already"


@budget(load="db", seconds=30)
@pytest.mark.parametrize(
    ("change", "why"),
    [
        ("UPDATE published_file SET state = 'unconfirmed' WHERE id = %s", "not confirmed yet"),
        ("UPDATE published_file SET joined_parts = 2 WHERE id = %s", "a joined file: no single original"),
        ("UPDATE published_file SET original = NULL WHERE id = %s", "no original recorded"),
        ("UPDATE published_file SET source_name = NULL WHERE id = %s", "no source name recorded"),
        ("UPDATE published_file SET pending_error = 'stuck' WHERE id = %s", "busy"),
        (
            "UPDATE series SET status = 'needs_human' WHERE id = (SELECT series_id FROM published_file WHERE id = %s)",
            "its series is needs_human",
        ),
        ('UPDATE published_file SET identity = \'["", null, "", "7", ""]\' WHERE id = %s', "would be parsed as"),
    ],
    ids=["unconfirmed", "joined", "no-original", "no-source-name", "busy", "series", "identity"],
)
def test_a_file_a_rebuild_cannot_take_now_is_listed_with_why(world, change, why):
    row = published(world)
    world.rows(change + " RETURNING 1", row["id"])
    queued, listed = rebuild(world, row["id"])
    assert queued == 0
    assert len(listed) == 1
    assert why in listed[0]


@budget(load="db", seconds=30)
def test_an_original_gone_from_retention_is_listed(world):
    row = published(world)
    config.to_local(world.cfg, row["original"]).unlink()
    assert rebuild(world, row["id"]) == (
        0,
        [f"file {row['id']}: its original {row['original']} is no longer in retention"],
    )


@budget(load="db", seconds=30)
def test_an_original_kept_under_a_taken_name_is_parsed_by_the_files_source_name(world):
    row = published(world)
    kept = config.to_local(world.cfg, row["original"])
    taken = kept.with_name(f"{kept.stem} (2){kept.suffix}")
    shutil.move(kept, taken)
    world.rows(
        "UPDATE published_file SET original = %s WHERE id = %s RETURNING 1",
        config.to_stored(world.cfg, taken),
        row["id"],
    )
    assert rebuild(world, row["id"]) == (1, []), "not refused: discover parses the link, named by the source name"


@budget(load="db", seconds=30)
def test_a_rebuild_whose_original_is_gone_at_discover_is_held_and_never_links_the_published_file(world):
    row = published(world)
    rebuild(world, row["id"])
    world.rows("UPDATE published_file SET original = NULL WHERE id = %s RETURNING 1", row["id"])
    world.run(intake)
    ((status_, error),) = world.rows("SELECT status, last_error FROM chapter WHERE status <> 'done'")
    assert status_ == "needs_human"
    assert "never links the published file" in error


@budget(load="db", seconds=30)
def test_the_newest_download_chapter_of_another_source_is_not_taken(world):
    row = published(world)
    world.rows(  # a given-up copy from another source, of the same download name
        """INSERT INTO chapter (series_id, kind, identity, number, download_path, source, source_url, stage, status,
            content_digest, discovered_at, updated_at)
        SELECT series_id, kind, identity, number, download_path, 'Elsewhere', 'https://elsewhere/3', stage, status,
            content_digest, discovered_at, updated_at
        FROM chapter WHERE id = 1 RETURNING id"""
    )
    ((url,),) = world.rows("SELECT source_url FROM chapter WHERE id = 1")
    rebuild(world, row["id"])
    assert world.rows("SELECT source_url FROM chapter WHERE status <> 'done'") == [(url,)]


@budget(load="db", seconds=30)
def test_a_newer_dropped_download_chapter_of_the_same_source_is_not_taken(world):
    row = published(world)
    world.rows(  # a newer copy of the same download name and source, dropped by a person
        """INSERT INTO chapter (series_id, kind, identity, number, download_path, source, source_url, stage, status,
            content_digest, last_error, discovered_at, updated_at)
        SELECT series_id, kind, identity, number, download_path, source, 'https://dropped/3', stage, status,
            content_digest, %s, discovered_at, updated_at
        FROM chapter WHERE id = 1 RETURNING id""",
        workflow.DROPPED_BY_PERSON,
    )
    ((url,),) = world.rows("SELECT source_url FROM chapter WHERE id = 1")
    rebuild(world, row["id"])
    assert world.rows("SELECT source_url FROM chapter WHERE status <> 'done'") == [(url,)], (
        "a dropped download chapter is never the one a rebuild takes its URL from"
    )


@budget(load="db", seconds=30)
def test_a_rebuild_counts_and_claims_with_conversions_and_holds_no_new_download(world):
    row = published(world)
    rebuild(world, row["id"])
    world.download(manga(world), "Chapter 4", data=pages(16, 4, "4"))
    world.run(intake)  # links the rebuild; discovers and validates chapter 4
    assert world.rows("SELECT stage FROM chapter WHERE status = 'ready' ORDER BY id") == [("junk",), ("junk",)]
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "process")
        first = workflow.claim(ctx, ["junk"])
        assert first is not None
        assert first["published_file_id"] is None, "the new download first: the rebuild is claimed last"
    rows = world.rows(
        db.sql.SQL("SELECT c.published_file_id IS NOT NULL FROM chapter c WHERE {} ORDER BY c.id").format(
            workflow.REPLACES_ADOPTED.format(c=sql.Identifier("c"))
        )
    )
    assert rows == [(True,)], "the rebuild counts with the conversions"
    assert "1 rebuild(s) open (0 waiting at junk, 0 needs_human)" in "\n".join(_report(world))


def _report(world):
    with closing(db.read_only(world.cfg)) as conn:
        return status.report(conn, base_cfg()["workflow"]["attempt_limit"])


@budget(load="db", seconds=10)
def test_a_chapter_with_no_download_is_no_conversion_nor_rebuild(world):
    with closing(db.connect(world.cfg)) as conn:
        query = sql.SQL(
            "SELECT NOT {adopted} AS not_adopted, NOT {rebuild} AS not_rebuild"
            " FROM (VALUES (NULL::text, NULL::bigint)) AS c(download_path, published_file_id)"
        ).format(
            adopted=workflow.REPLACES_ADOPTED.format(c=sql.Identifier("c")),
            rebuild=workflow.REBUILD.format(c=sql.Identifier("c")),
        )
        row = db.one_row(conn, query)
        assert (row["not_adopted"], row["not_rebuild"]) == (True, True), (
            "a rewrite or join chapter (no download) stays in OPEN_REWRITES: false, never null"
        )


@budget(load="db", seconds=40)
def test_a_converted_adopted_file_is_rebuilt_from_its_adopted_original(tmp_path):
    world = World(tmp_path)
    data = cbz(seed="a1", pages=4)
    adopt(world, {"Ch.1.cbz": data})
    set_cap(world, 1)
    for part in (intake, process, export):
        world.run(part)
    ((file_id, original),) = world.rows("SELECT id, original FROM published_file")
    assert original is not None, "set up: the conversion recorded the adopted bytes as its original"
    world.kavita.run_scans()
    scan(world)
    world.run(export)  # Kavita re-read the converted file: it is no longer busy
    assert rebuild(world, file_id) == (1, [])
    for part in (intake, process, export):
        world.run(part)
    after = file_row(world, file_id)
    assert after["library_path"] == f"library/{ADOPTED}/Ch.1.cbz"
    assert after["original"] == original, "rebuilt from the adopted bytes without creating a duplicate in retention"


@budget(load="db", seconds=20)
def test_rewrite_rebuild_lists_and_exits_1_and_needs_the_share(world, tmp_path, capsys):
    row = published(world)
    path = str(config_file(tmp_path, world.cfg))
    assert cli.main(["--config", path, "rewrite", "rebuild", str(row["id"]), "999999"]) == 1
    out = capsys.readouterr().out
    assert "rebuilds queued 1, listed 1" in out
    assert "file 999999: no such published file" in out
    shutil.rmtree(config.abs_path(world.cfg["paths"]["retention"]))
    assert cli.main(["--config", path, "rewrite", "rebuild", str(row["id"])]) == 4, "the share folders are checked"


@budget(load="db", seconds=30)
def test_a_file_of_a_series_out_of_scope_is_listed(world):
    row = published(world)
    world.cfg["series"]["only"] = ["Another Series"]
    assert rebuild(world, row["id"]) == (0, [f"file {row['id']}: its series is out of scope"])


@budget(load="db", seconds=30)
@pytest.mark.parametrize(
    ("change", "why"),
    [
        (
            (
                "UPDATE chapter SET published_file_id = NULL WHERE published_file_id = %(id)s",
                "DELETE FROM published_file WHERE id = %(id)s",
            ),
            "no such published file",
        ),
        (("UPDATE published_file SET pending_error = 'stuck' WHERE id = %(id)s",), "busy"),
    ],
    ids=["removed-by-a-join", "busy"],
)
def test_a_file_changed_while_its_original_is_read_is_listed(world, monkeypatch, change, why):
    row = published(world)
    read = comicinfo.download_number

    def changing(path):
        with closing(db.connect(world.cfg)) as other:
            for statement in change:
                other.execute(statement, {"id": row["id"]})
        return read(path)

    monkeypatch.setattr(comicinfo, "download_number", changing)
    assert rebuild(world, row["id"]) == (0, [f"file {row['id']}: {why}"]), "re-checked in its own transaction"


@budget(load="db", seconds=30)
def test_a_rebuild_downloaded_again_at_validate_tries_its_own_suwayomi_chapter_and_is_a_better_copy_then(world):
    row = published(world)
    ((suwayomi_id,),) = world.rows("SELECT suwayomi_chapter_id FROM chapter WHERE id = 1")
    pages_ = {f"{i:03}.png": png((40 * i, 90, 120)) for i in range(1, 5)}
    config.to_local(world.cfg, row["original"]).write_bytes(archive_of({**pages_, "005.png": b""}))
    assert rebuild(world, row["id"]) == (1, [])
    world.run(intake)
    ((chapter_id, stage_, waiting),) = world.rows(
        "SELECT id, stage, waiting_on FROM chapter WHERE status <> 'done' AND published_file_id = %s", row["id"]
    )
    assert (stage_, waiting) == ("validate", "suwayomi_download"), "set up: its original is rejected"
    assert [e["chapter"] for e in world.suwayomi.queue] == [suwayomi_id], "its own Suwayomi chapter first"
    world.suwayomi.finish_downloads(pages(16, 4, "Chapter 3"))
    world.run(intake)
    rows = world.rows(
        sql.SQL("SELECT {adopted}, {rebuild} FROM chapter c WHERE id = %s").format(
            adopted=workflow.REPLACES_ADOPTED.format(c=sql.Identifier("c")),
            rebuild=workflow.REBUILD.format(c=sql.Identifier("c")),
        ),
        chapter_id,
    )
    assert rows == [(False, False)], "its new download makes it a better copy: no longer a rebuild"


@budget(load="db", seconds=30)
def test_rebuild_touches_original_and_export_purge_protects_it_while_open(world):
    row = published(world)
    original = config.to_local(world.cfg, row["original"])
    old = time.time() - 30 * 86400
    os.utime(original, (old, old))
    assert rebuild(world, row["id"]) == (1, [])
    assert original.stat().st_mtime > time.time() - 60, "queuing a rebuild refreshes its original's mtime"
    os.utime(original, (old, old))
    unprotected = config.abs_path(world.cfg["paths"]["retention"]) / "unprotected" / "expired.cbz"
    unprotected.parent.mkdir(parents=True, exist_ok=True)
    unprotected.write_bytes(b"expired")
    os.utime(unprotected, (old, old))
    world.rows("DELETE FROM meta WHERE key = %s RETURNING key", export.RETENTION_PURGED_AT)
    world.run(export)
    assert not unprotected.exists(), "confirm retention.purge actually ran"
    assert original.exists(), "export's retention purge protects an open rebuild's original even past retention_days"


@budget(load="db", seconds=30)
def test_keep_copy_download_recovers_after_unlink_crash(world, monkeypatch):
    """If the staging link was already unlinked before commit, rebuild publish keeps the recorded original."""
    before = published(world)
    assert rebuild(world, before["id"]) == (1, [])
    for part in (intake, process):
        world.run(part)
    real_publish = rewrite.publish_run

    def unlink_then_publish(ctx, ch):
        config.to_local(ctx.cfg, ch["download_path"]).unlink(missing_ok=True)
        return real_publish(ctx, ch)

    orig = config.to_local(world.cfg, before["original"])
    old_mtime = time.time() - 3600
    os.utime(orig, (old_mtime, old_mtime))
    monkeypatch.setattr(rewrite, "publish_run", unlink_then_publish)
    world.run(export)
    after = file_row(world, before["id"])
    assert after["original"] == before["original"]
    assert after["previous"] is not None, "publish actually settled"
    assert orig.stat().st_mtime > old_mtime, "os.utime refreshed original mtime"


# ---------------------------------------------------------------- --offer (SPEC "Junk decisions", Decision commands)


def offers_of(world):
    return world.rows("SELECT chapter_id, page, content_digest FROM offer ORDER BY page")


@budget(load="db", seconds=60)
def test_a_rebuild_offers_pages_of_its_original_and_its_junk_holds_the_page_for_a_person(world):
    """The offers are written with the chapter, holding the original's digest; the scan offers the page."""
    row = published(world, data=pages_cbz(1))
    queued, listed = rebuild_offering(world, [row["id"]], [1, 0])
    ((chapter_id,),) = world.rows("SELECT id FROM chapter WHERE published_file_id = %s AND status <> 'done'", row["id"])
    assert (queued, listed) == ([f"file {row['id']}: rebuild chapter {chapter_id}, offered pages 0, 1"], [])
    digest = archive.pages_digest(config.to_local(world.cfg, row["original"]))
    assert offers_of(world) == [(chapter_id, 0, digest), (chapter_id, 1, digest)], (
        "each page is offered on the rebuild chapter with its original's content digest, before discover"
    )
    for part in (intake, process):
        world.run(part)
    ((stage, status, waits),) = world.rows("SELECT stage, status, waiting_on FROM chapter WHERE id = %s", chapter_id)
    assert (stage, status, waits) == ("junk", "waiting", "junk_decision"), "the rebuild waits on its offered pages"
    with closing(db.connect(world.cfg)) as conn:
        rows = review.listing(conn, world.cfg, everything=True)
    assert sorted((q.meta.unit_kind, q.offered) for q in rows) == [("leaf", True), ("leaf", True)], (
        "each offered page is an offered leaf question"
    )


@budget(load="db", seconds=30)
@pytest.mark.parametrize(
    ("page", "why"),
    [(8, "offered page 8 is out of range (0..7)"), (0, "offered page 0 is a cover page")],
    ids=["out-of-range", "cover"],
)
def test_a_page_the_original_cannot_offer_lists_the_file_and_queues_nothing(world, page, why):
    row = published(world, data=pages_cbz(1, cover=page == 0))
    queued, listed = rebuild_offering(world, [row["id"]], [page])
    assert queued == []
    assert len(listed) == 1
    assert why in listed[0], listed
    assert world.rows("SELECT 1 FROM chapter WHERE status <> 'done'") == [], "nothing is queued"


@budget(load="db", seconds=30)
def test_an_offer_on_a_strip_series_queues_a_whole_page_offer(world):
    row = published(world, data=pages_cbz(1))
    world.rows("UPDATE series_conversion SET layout = 'strip' RETURNING 1")
    queued, listed = rebuild_offering(world, [row["id"]], [0])
    ((chapter_id,),) = world.rows("SELECT id FROM chapter WHERE published_file_id = %s AND status <> 'done'", row["id"])
    assert (queued, listed) == ([f"file {row['id']}: rebuild chapter {chapter_id}, offered pages 0"], [])
    digest = archive.pages_digest(config.to_local(world.cfg, row["original"]))
    assert world.rows("SELECT chapter_id, page, content_digest, region FROM offer ORDER BY page") == [
        (chapter_id, 0, digest, '{"kind": "page"}')
    ], "rebuild writes whole-page offer rows for strip series too"


@budget(load="db", seconds=30)
def test_an_offer_on_a_file_whose_rebuild_is_open_names_the_chapter(world):
    row = published(world, data=pages_cbz(1))
    assert rebuild(world, row["id"]) == (1, [])
    ((chapter_id,),) = world.rows("SELECT id FROM chapter WHERE published_file_id = %s AND status <> 'done'", row["id"])
    queued, listed = rebuild_offering(world, [row["id"]], [0])
    assert queued == []
    want = f"a rebuild is open: chapter {chapter_id} (junk offer {chapter_id} PAGE once discover read it)"
    assert listed == [f"file {row['id']}: {want}"]
    assert offers_of(world) == [], "no offer is written on a rebuild already open"


@budget(load="db", seconds=30)
@pytest.mark.parametrize("pages", [["-1"], ["0", "0"]], ids=["negative", "repeated"])
def test_rewrite_rebuild_refuses_a_bad_offer_before_reading(world, tmp_path, capsys, pages):
    row = published(world, data=pages_cbz(1))
    path = str(config_file(tmp_path, world.cfg))
    argv = ["--config", path, "rewrite", "rebuild", str(row["id"])]
    for p in pages:
        argv += ["--offer", p]
    assert cli.main(argv) == 2, "a negative or repeated page is refused"
    assert "--offer pages must be distinct and count from 0" in capsys.readouterr().err
    assert world.rows("SELECT 1 FROM chapter WHERE status <> 'done'") == [], "nothing is queued"


@budget(load="db", seconds=30)
def test_rewrite_rebuild_prints_each_queued_files_chapter_and_offers(world, tmp_path, capsys):
    row = published(world, data=pages_cbz(1))
    path = str(config_file(tmp_path, world.cfg))
    assert cli.main(["--config", path, "rewrite", "rebuild", str(row["id"]), "--offer", "2"]) == 0
    ((chapter_id,),) = world.rows("SELECT id FROM chapter WHERE published_file_id = %s AND status <> 'done'", row["id"])
    out = capsys.readouterr().out
    assert "rebuilds queued 1, listed 0" in out, out
    assert f"file {row['id']}: rebuild chapter {chapter_id}, offered pages 2" in out, out


@budget(load="db", seconds=30)
def test_an_unreadable_original_with_an_offer_lists_the_file_and_the_rest_are_queued(world):
    row = published(world, data=pages_cbz(1))
    config.to_local(world.cfg, row["original"]).write_bytes(b"not a zip")
    queued, listed = rebuild_offering(world, [row["id"], 999999], [0])
    assert queued == []
    assert listed[0].startswith(f"file {row['id']}: its original cannot be read"), listed
    assert listed[1] == "file 999999: no such published file", "the files after it are still tried"


@budget(load="db", seconds=30)
def test_an_offer_on_a_file_whose_rebuild_is_past_junk_says_to_rebuild_again(world):
    row = published(world, data=pages_cbz(1))
    assert rebuild(world, row["id"]) == (1, [])
    for part in (intake, process):
        world.run(part)
    ((chapter_id, stage),) = world.rows(
        "SELECT id, stage FROM chapter WHERE published_file_id = %s AND status <> 'done'", row["id"]
    )
    assert stage not in ("discover", "validate", "junk"), "process takes the rebuild past junk"
    queued, listed = rebuild_offering(world, [row["id"]], [0])
    want = f"a rebuild is open past junk: chapter {chapter_id} (rebuild again with --offer once it is done)"
    assert (queued, listed) == ([], [f"file {row['id']}: {want}"])


# ---------------------------------------------------------------- dropped adopted files (SPEC "Retroactive updates")


def drop_open(world, file_id):
    """Hold the file's open conversion chapter and drop it as a person (`chapter drop`)."""
    ((chapter_id,),) = world.rows(
        "SELECT id FROM chapter WHERE published_file_id = %s AND status <> 'done'",
        file_id,
    )
    world.rows(
        "UPDATE chapter SET status = 'needs_human', last_error = 'held' WHERE id = %s RETURNING id",
        chapter_id,
    )
    cli.chapter_drop(world.cfg, argparse.Namespace(chapter=chapter_id))
    return chapter_id


def dropped_adopted(world, name="Ch.1.cbz", data=None):
    """Adopt 1 file, queue its conversion and drop it via `chapter drop`; return its published_file row."""
    adopt(world, {name: data or cbz(seed="a1", pages=4)})
    set_cap(world, 1)
    with closing(db.connect(world.cfg)) as conn:
        assert conversions.queue(world.cfg, conn).queued == 1, "set up: queued"
    ((file_id,),) = world.rows("SELECT id FROM published_file")
    drop_open(world, file_id)
    return file_row(world, file_id)


@budget(load="db", seconds=40)
def test_a_dropped_adopted_file_is_rebuilt_and_converted_end_to_end(world):
    before = dropped_adopted(world)
    assert rebuild(world, before["id"]) == (1, []), "a dropped adopted file is accepted"
    ((path, suwayomi_id, source, source_url),) = world.rows(
        "SELECT download_path, suwayomi_chapter_id, source, source_url FROM chapter WHERE status <> 'done'"
    )
    assert path == f"staging/adopted/{before['id']}/Ch.1.cbz", "linked under staging/adopted/<id>/<filename>"
    assert (suwayomi_id, source, source_url) == (None, None, None), "queued as conversions._insert queues it"
    run_rebuild(world)
    after = file_row(world, before["id"])
    assert after["origin"] == "pipeline", "converted end-to-end into a pipeline file"
    assert after["previous"] is not None, "the replaced library file is kept in retention"
    assert after["original"] is not None, "the adopted bytes are recorded as its original"
    assert after["library_path"] == before["library_path"], "same library path"
    assert world.rows("SELECT count(*) FROM chapter WHERE status <> 'done'") == [(0,)], "nothing left open"


@budget(load="db", seconds=20)
def test_an_adopted_file_dropped_twice_is_still_rebuilt(world):
    before = dropped_adopted(world)
    assert rebuild(world, before["id"]) == (1, []), "first rebuild accepted"
    drop_open(world, before["id"])
    rows = world.rows("SELECT status, last_error FROM chapter WHERE published_file_id = %s ORDER BY id", before["id"])
    assert rows == [("done", workflow.DROPPED_BY_PERSON), ("done", workflow.DROPPED_BY_PERSON)], (
        "set up: 2 chapters both dropped by a person"
    )
    assert rebuild(world, before["id"]) == (1, []), "every chapter ended dropped by a person: accepted again"


@budget(load="db", seconds=20)
def test_an_untouched_adopted_file_is_refused_by_rebuild(world, tmp_path, capsys):
    adopt(world, {"Ch.1.cbz": cbz(seed="a1", pages=4)})
    ((file_id,),) = world.rows("SELECT id FROM published_file")
    path = str(config_file(tmp_path, world.cfg))
    assert cli.main(["--config", path, "rewrite", "rebuild", str(file_id)]) == 1, "untouched adopted file is refused"
    out = capsys.readouterr().out
    assert "rebuilds queued 0, listed 1" in out, out
    assert f"file {file_id}: an adopted file not dropped before: intake queues its conversion" in out, out
    assert world.rows("SELECT count(*) FROM chapter") == [(0,)], "no chapter queued"


@budget(load="db", seconds=45)
def test_a_restored_adopted_file_is_refused_even_if_an_earlier_chapter_was_dropped(world):
    before = dropped_adopted(world)
    assert rebuild(world, before["id"]) == (1, []), "set up: convert after first drop"
    run_rebuild(world)
    world.kavita.run_scans()
    scan(world)
    world.run(export)  # Kavita re-read the converted file: no longer busy
    with closing(db.connect(world.cfg)) as conn:
        queued, listed = restore.run(world.context(conn, "export"), [before["id"]])
    assert (queued, listed) == (1, []), "set up: restore back to adopted"
    world.run(export)
    world.kavita.run_scans()
    scan(world)
    world.run(export)  # Kavita re-read the restored file: no longer busy
    restored = file_row(world, before["id"])
    assert restored["origin"] == "library", "set up: restored back to library origin"
    assert restored["indexed_since"] is None, "set up: not busy"
    assert world.rows(
        "SELECT status, last_error FROM chapter WHERE published_file_id = %s ORDER BY id", before["id"]
    ) == [("done", workflow.DROPPED_BY_PERSON), ("done", None)], "set up: 1 dropped chapter and 1 published chapter"
    assert rebuild(world, before["id"]) == (0, [f"file {before['id']}: a restored adopted file: not rebuilt"]), (
        "a restored adopted file has a non-dropped done chapter and is refused"
    )


@budget(load="db", seconds=20)
def test_an_adopted_file_with_a_non_person_dropped_chapter_is_refused(world):
    before = dropped_adopted(world)
    world.rows(
        "UPDATE chapter SET last_error = 'dropped: a duplicate' WHERE published_file_id = %s RETURNING id",
        before["id"],
    )
    assert rebuild(world, before["id"]) == (
        0,
        [f"file {before['id']}: an adopted file with a chapter not dropped by a person"],
    ), "only chapters dropped by a person qualify"


@budget(load="db", seconds=20)
@pytest.mark.parametrize("status_", ["ready", "needs_human"])
def test_an_adopted_file_with_an_open_conversion_is_refused_and_names_it_with_offer(world, status_):
    adopt(world, {"Ch.1.cbz": pages_cbz(1)})
    set_cap(world, 1)
    with closing(db.connect(world.cfg)) as conn:
        assert conversions.queue(world.cfg, conn).queued == 1
    ((file_id,),) = world.rows("SELECT id FROM published_file")
    ((chapter_id,),) = world.rows("SELECT id FROM chapter WHERE published_file_id = %s", file_id)
    if status_ == "needs_human":
        world.rows(
            "UPDATE chapter SET status = 'needs_human', last_error = 'held' WHERE id = %s RETURNING id", chapter_id
        )
    assert rebuild(world, file_id) == (0, [f"file {file_id}: queued"]), "an open conversion is not queued again"
    queued, listed = rebuild_offering(world, [file_id], [0])
    want = f"a rebuild is open: chapter {chapter_id} (junk offer {chapter_id} PAGE once discover read it)"
    assert (queued, listed) == ([], [f"file {file_id}: {want}"]), "names the open conversion chapter for --offer"
    assert offers_of(world) == [], "no offer written on an already-open conversion"
    assert world.rows("SELECT count(*) FROM chapter") == [(1,)], "no second chapter inserted"


@budget(load="db", seconds=20)
def test_a_dropped_adopted_file_missing_on_disk_is_refused(world):
    before = dropped_adopted(world)
    config.to_local(world.cfg, before["library_path"]).unlink()
    assert rebuild(world, before["id"]) == (
        0,
        [f"file {before['id']}: its library file {before['library_path']} is missing"],
    ), "a missing library file is refused before queuing"


@budget(load="db", seconds=45)
def test_an_offer_on_a_dropped_adopted_file_uses_the_library_files_digest(world):
    before = dropped_adopted(world, data=pages_cbz(1))
    queued, listed = rebuild_offering(world, [before["id"]], [1, 0])
    ((chapter_id,),) = world.rows(
        "SELECT id FROM chapter WHERE published_file_id = %s AND status <> 'done'", before["id"]
    )
    assert (queued, listed) == ([f"file {before['id']}: rebuild chapter {chapter_id}, offered pages 0, 1"], [])
    digest = archive.pages_digest(config.to_local(world.cfg, before["library_path"]))
    assert offers_of(world) == [(chapter_id, 0, digest), (chapter_id, 1, digest)], (
        "each offered page records the library file's content digest"
    )
    for part in (intake, process):
        world.run(part)
    ((stage, status_, waits),) = world.rows("SELECT stage, status, waiting_on FROM chapter WHERE id = %s", chapter_id)
    assert (stage, status_, waits) == ("junk", "waiting", "junk_decision"), "waits on its offered pages"
    with closing(db.connect(world.cfg)) as conn:
        rows = review.listing(conn, world.cfg, everything=True)
    assert sorted((q.meta.unit_kind, q.offered) for q in rows) == [("leaf", True), ("leaf", True)], (
        "each offered page becomes an offered leaf question"
    )


@budget(load="db", seconds=20)
@pytest.mark.parametrize(
    ("page", "cover", "why"),
    [
        (8, False, "offered page 8 is out of range (0..7)"),
        (0, True, "offered page 0 is a cover page"),
    ],
    ids=["out-of-range", "cover"],
)
def test_an_invalid_offer_on_a_dropped_adopted_file_is_refused(world, page, cover, why):
    before = dropped_adopted(world, data=pages_cbz(1, cover=cover))
    queued, listed = rebuild_offering(world, [before["id"]], [page])
    assert queued == []
    assert len(listed) == 1
    assert why in listed[0], listed
    assert world.rows("SELECT 1 FROM chapter WHERE status <> 'done'") == [], "nothing is queued"
    assert offers_of(world) == [], "nothing is offered"


@budget(load="db", seconds=20)
@pytest.mark.parametrize("layout", ["pages", "strip"])
def test_rebuild_with_offers_writes_redesigned_offer_rows_for_both_layouts(world, layout):
    """`conversions.rebuild(..., offers=...)` writes `offer` rows with `page` region on both `pages` and `strip`."""
    row = published(world, data=pages_cbz(1))
    world.rows("UPDATE series_conversion SET layout = %s RETURNING 1", layout)
    queued, listed = rebuild_offering(world, [row["id"]], [2, 0])
    ((chapter_id,),) = world.rows("SELECT id FROM chapter WHERE published_file_id = %s AND status <> 'done'", row["id"])
    assert (queued, listed) == ([f"file {row['id']}: rebuild chapter {chapter_id}, offered pages 0, 2"], [])
    digest = archive.pages_digest(config.to_local(world.cfg, row["original"]))
    assert world.rows("SELECT chapter_id, page, content_digest, region FROM offer ORDER BY page") == [
        (chapter_id, 0, digest, '{"kind": "page"}'),
        (chapter_id, 2, digest, '{"kind": "page"}'),
    ]


@budget(load="db", seconds=20)
def test_rebuild_does_not_touch_a_dropped_adopted_files_mtime(world, monkeypatch):
    before = dropped_adopted(world)
    library_file = config.to_local(world.cfg, before["library_path"])
    old = time.time() - 30 * 86400
    os.utime(library_file, (old, old))

    def no_utime(*_args, **_kwargs):
        pytest.fail("rebuild must not call os.utime on an adopted library file")

    monkeypatch.setattr(conversions.os, "utime", no_utime)
    assert rebuild(world, before["id"]) == (1, [])
    assert abs(library_file.stat().st_mtime - old) < 2, "library file mtime is unchanged"


@budget(load="db", seconds=20)
def test_a_dropped_adopted_file_changed_while_read_is_listed(world, monkeypatch):
    before = dropped_adopted(world)
    exists = conversions.errors.exists

    def renaming(path):
        with closing(db.connect(world.cfg)) as other:
            other.execute(
                "UPDATE published_file SET library_path = %s WHERE id = %s",
                (before["library_path"].replace("Ch.1", "Ch.1-moved"), before["id"]),
            )
        return exists(path)

    monkeypatch.setattr(conversions.errors, "exists", renaming)
    assert rebuild(world, before["id"]) == (
        0,
        [f"file {before['id']}: changed since it was read: name it again"],
    ), "re-checks library_path inside the queuing transaction"


@budget(load="db", seconds=20)
def test_a_dropped_adopted_file_with_an_open_rebuild_is_not_never_converted(world):
    before = dropped_adopted(world)
    with closing(db.connect(world.cfg)) as conn:
        assert rewrite.never_converted(conn, before["series_id"]) == {before["id"]}, (
            "set up: a dropped adopted file with no open chapter is treated as never converted"
        )
    assert rebuild(world, before["id"]) == (1, [])
    with closing(db.connect(world.cfg)) as conn:
        assert rewrite.never_converted(conn, before["series_id"]) == set(), (
            "once its rebuild is open, the adopted file is still being converted"
        )


@budget(load="db", seconds=45)
def test_an_adopted_file_dropped_after_discover_is_rebuilt_end_to_end_despite_handled_digest(world):
    adopt(world, {"Ch.1.cbz": cbz(seed="a1", pages=4)})
    set_cap(world, 1)
    world.run(intake)  # queues, links, discovers and validates the adopted file
    ((file_id,),) = world.rows("SELECT id FROM published_file")
    library_file = config.to_local(world.cfg, file_row(world, file_id)["library_path"])
    link = config.abs_path(world.cfg["paths"]["staging"]) / "adopted" / str(file_id) / "Ch.1.cbz"
    assert link.exists(), "set up: discover made the link"
    drop_open(world, file_id)
    assert not link.exists(), "set up: chapter drop moved the link into retention"
    assert world.rows("SELECT outcome, content_digest FROM handled_chapter") == [
        ("dropped", archive.pages_digest(library_file))
    ], "set up: handled_chapter holds the dropped digest"
    assert rebuild(world, file_id) == (1, []), "rebuilt despite handled_chapter recording the dropped digest"
    run_rebuild(world)
    after = file_row(world, file_id)
    assert after["origin"] == "pipeline", "converted end-to-end without discover putting it aside as handled"
    assert after["previous"] is not None, "the replaced library file is kept"
    assert after["original"] is not None, "the adopted bytes are recorded as original"
    assert world.rows("SELECT count(*) FROM chapter WHERE status <> 'done'") == [(0,)], "nothing left open"


@budget(load="db", seconds=20)
def test_an_unreadable_adopted_file_with_an_offer_is_refused(world):
    before = dropped_adopted(world)
    config.to_local(world.cfg, before["library_path"]).write_bytes(b"not a zip")
    queued, listed = rebuild_offering(world, [before["id"]], [0])
    assert queued == []
    assert len(listed) == 1
    assert listed[0].startswith(f"file {before['id']}: its library file cannot be read"), listed
    assert world.rows("SELECT 1 FROM chapter WHERE status <> 'done'") == [], "nothing is queued"
    assert offers_of(world) == [], "nothing is offered"


@budget(load="db", seconds=20)
def test_a_zero_page_adopted_file_with_an_offer_is_refused(world):
    before = dropped_adopted(world)
    config.to_local(world.cfg, before["library_path"]).write_bytes(archive_of({"ComicInfo.xml": b"<ComicInfo/>"}))
    queued, listed = rebuild_offering(world, [before["id"]], [0])
    assert (queued, listed) == ([], [f"file {before['id']}: its library file holds no pages: nothing queued"])
    assert world.rows("SELECT 1 FROM chapter WHERE status <> 'done'") == [], "nothing is queued"
    assert offers_of(world) == [], "nothing is offered"
