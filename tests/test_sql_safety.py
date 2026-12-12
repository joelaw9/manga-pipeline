"""Regression tests for SQL audit Batches 1-4 (data safety, schema 0085, efficiency, simplicity)."""

import json
import shutil
from contextlib import closing

import pytest

from manga_pipeline import (
    calibration_spread,
    config,
    db,
    handled,
    identify,
    images,
    page_store,
    redownload,
    rewrite,
    source_review,
    workflow,
)
from manga_pipeline.junk import candidates, review, store
from manga_pipeline.metadata import admit, check, covers, library
from manga_pipeline.stages import confirm

from tests.builders import add_chapter, add_series, site_cfg
from tests.timing import budget
from tests.world import LIBRARY_ID, World, cbz


@budget(load="db")
def test_review_waiting_counts_count_only_waiting_junk_scans(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, name="Alpha")
        c_waiting = add_chapter(
            conn, sid, identity='["",null,null,1,""]', stage="junk", status="waiting", waiting_on="junk_decision"
        )
        c_convert = add_chapter(conn, sid, identity='["",null,null,2,""]', stage="convert", status="ready")
        c_done = add_chapter(conn, sid, identity='["",null,null,3,""]', stage="junk", status="done")
        c_human = add_chapter(conn, sid, identity='["",null,null,4,""]', stage="junk", status="needs_human")
        with db.transaction(conn):
            now = db.now(conn)
            cid = db.one_row(
                conn,
                """INSERT INTO junk_candidate (series_key, kind, key, reason, folder, created_at)
                VALUES ('Alpha', 'page', 'k1', 'r', 'f1', %s) RETURNING id""",
                (now,),
            )[0]
            for ch in (c_waiting, c_convert, c_done, c_human):
                conn.execute(
                    """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at, candidates)
                    VALUES (%s, %s, 'd', '{}', %s, %s)""",
                    (ch, sid, now, json.dumps([cid])),
                )
        got = review.waiting_counts(conn, [cid, cid + 1])
        assert got == {cid: 2}, "only not-done junk-stage chapters are counted, needs_human ones included"


@budget(load="db")
def test_store_restore_refuses_active_and_superseded_decisions(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            now = db.now(conn)
            act = store.new_act(conn, "redecide", now)
            (active_id,) = store.write(
                conn,
                [
                    {
                        "series_key": "Alpha",
                        "kind": "page",
                        "key": "1111111111111111|1.0",
                        "verdict": "junk",
                        "decider": "human",
                        "decided_at": now,
                        "source": "test",
                    }
                ],
                act,
            )
            with pytest.raises(ValueError, match="not retired"):
                store.restore(conn, [active_id], act)
            superseded_id = db.one_row(
                conn,
                """INSERT INTO junk_decision
                    (series_key, kind, key, verdict, decider, decided_at, source, superseded_by)
                VALUES ('Alpha', 'page', '2222222222222222|1.0', 'junk', 'import', %s, 'old', %s) RETURNING id""",
                (now, active_id),
            )[0]
            with pytest.raises(ValueError, match="not retired"):
                store.restore(conn, [superseded_id], act)
        assert conn.execute("SELECT 1 FROM junk_act_row WHERE change = 'restored'").fetchone() is None


@budget(load="db")
def test_confirm_raises_when_published_file_missing(tmp_path):
    world = World(tmp_path)
    kseries_id = world.kavita_series("Alpha")
    dl = config.abs_path(world.cfg["paths"]["downloads"]) / "src" / "Alpha" / "Ch.1.cbz"
    dl.parent.mkdir(parents=True, exist_ok=True)
    dl.write_bytes(cbz(pages=2))
    lib = world.library / "Alpha" / "Ch.1.cbz"
    lib.write_bytes(cbz(pages=2))
    world.kavita.scan_library(LIBRARY_ID)
    world.kavita.run_scans()
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, name="Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = %s WHERE id = %s", (kseries_id, sid))
        cid = add_chapter(
            conn,
            sid,
            identity='["",null,null,1,""]',
            stage="confirm",
            status="claimed",
            claimed_by="export",
            download_path=config.to_stored(world.cfg, dl),
            library_path=config.to_stored(world.cfg, lib),
            content_digest="abc",
        )
        chapter = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        outcome = confirm.run(world.context(conn, "export"), chapter)
        assert isinstance(outcome, workflow.Done)
        assert outcome.record is not None
        with db.transaction(conn), pytest.raises(db.MissingRowError):
            outcome.record(conn)


@budget(load="db")
def test_rewrite_publish_run_record_rejects_concurrent_pending_path(tmp_path):
    world = World(tmp_path)
    kseries_id = world.kavita_series("Alpha")
    old_file = world.library / "Alpha" / "Ch.1.cbz"
    old_file.write_bytes(cbz(pages=2, seed="old"))
    staged = config.abs_path(world.cfg["paths"]["staging"]) / "new.cbz"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(cbz(pages=2, seed="new"))
    world.kavita.scan_library(LIBRARY_ID)
    world.kavita.run_scans()
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, name="Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = %s WHERE id = %s", (kseries_id, sid))
        with db.transaction(conn):
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES (%s, %s, '["",null,null,1,""]', 'confirmed', 'pipeline') RETURNING id""",
                (config.to_stored(world.cfg, old_file), sid),
            )[0]
        cid = add_chapter(
            conn,
            sid,
            kind="rewrite",
            identity='["",null,null,1,""]',
            stage="publish",
            status="claimed",
            claimed_by="export",
            published_file_id=fid,
            staged_path=config.to_stored(world.cfg, staged),
            staged_size=staged.stat().st_size,
            library_path=config.to_stored(world.cfg, old_file.with_name("Vol.1 Ch.1.cbz")),
            comicinfo_volume="1",
            comicinfo_title="",
        )
        chapter = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        outcome = rewrite.publish_run(world.context(conn, "export"), chapter)
        assert isinstance(outcome, workflow.Done)
        assert outcome.record is not None
        with db.transaction(conn):
            conn.execute(
                """UPDATE published_file SET pending_path = %s, pending_staged = 'staging/restore-1.cbz',
                    pending_step = 0 WHERE id = %s""",
                (config.to_stored(world.cfg, old_file), fid),
            )
        with db.transaction(conn), pytest.raises(db.MissingRowError):
            outcome.record(conn)
        assert conn.execute("SELECT 1 FROM handled_chapter").fetchone() is None


@budget(load="db")
def test_admit_skips_series_made_urgent_concurrently(tmp_path, monkeypatch):
    world = World(tmp_path)
    with closing(db.connect(world.cfg)) as conn:
        with db.transaction(conn):
            sid = db.one_row(
                conn,
                "INSERT INTO series (name, origin, kavita_library_id) VALUES ('NewOne', 'new', %s) RETURNING id",
                (LIBRARY_ID,),
            )[0]
            conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (901, '1', 'NewOne', %s)",
                (sid,),
            )
            conn.execute("INSERT INTO series_check (series_id, data_version, urgent) VALUES (%s, 1, false)", (sid,))
        orig_name_for = admit.name_for

        def race_name_for(c, series):  # before admission's transaction: another run makes it urgent meanwhile
            with db.transaction(c):
                check.make_urgent(c, series["id"])
            return orig_name_for(c, series)

        monkeypatch.setattr(admit, "name_for", race_name_for)
        admit.run(world.context(conn, "intake"), [])
        after = db.one_row(conn, "SELECT admitted_at, status FROM series WHERE id = %s", (sid,))
        assert after["admitted_at"] is None, "series made urgent mid-admission is skipped"
        assert after["status"] == "ok", "skipped series is not marked needs_human"


@budget(load="db")
def test_identify_reuses_concurrent_kavita_series_and_keeps_existing_folder(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.kavita_series("Alpha")
    manga_id = world.suwayomi.add_manga("Alpha", world.source)
    orig_folder = world.kavita.series_folder
    with closing(db.connect(world.cfg)) as conn:

        def race_folder(kid):
            with db.transaction(conn):
                conn.execute(
                    """INSERT INTO series (name, kavita_series_id, kavita_library_id, folder, origin)
                    VALUES ('Alpha', %s, %s, 'library/Manual', 'kavita') ON CONFLICT DO NOTHING""",
                    (kid, LIBRARY_ID),
                )
            return orig_folder(kid)

        monkeypatch.setattr(world.kavita, "series_folder", race_folder)
        ctx = world.context(conn, "intake")
        manga = ctx.suwayomi.manga(manga_id)
        assert manga is not None
        series = identify.series_for(ctx, manga, identify.KavitaSeries(ctx))
        assert isinstance(series, db.Row)
        assert series["folder"] == "library/Manual", "concurrently inserted series and folder are reused"


@budget(load="db")
def test_library_sync_ignores_concurrent_kavita_series_conflict(tmp_path, monkeypatch):
    """T3: concurrent INSERT between library.sync's SELECT and INSERT hits ON CONFLICT (kavita_series_id) DO NOTHING."""
    world = World(tmp_path)
    kseries_id = world.kavita_series("Alpha")
    listing = world.kavita.series_in_library(LIBRARY_ID)
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "intake")
        orig_executemany = db.executemany

        def race_executemany(c, query, rows):
            if "ON CONFLICT (kavita_series_id) DO NOTHING" in str(query):
                c.execute(
                    """INSERT INTO series (name, kavita_series_id, kavita_library_id, origin)
                    VALUES ('Alpha', %s, %s, 'kavita')""",
                    (kseries_id, LIBRARY_ID),
                )
            return orig_executemany(c, query, rows)

        monkeypatch.setattr(db, "executemany", race_executemany)
        library.sync(ctx, listing)
        assert db.one_row(conn, "SELECT count(*) FROM series WHERE kavita_series_id = %s", (kseries_id,))[0] == 1


@budget(load="db")
def test_source_review_switch_refuses_manga_linked_to_other_series(tmp_path):
    world = World(tmp_path)
    manga_id = world.suwayomi.add_manga("Alpha", world.source, in_library=False)
    with closing(db.connect(world.cfg)) as conn:
        s1 = add_series(conn, name="Alpha", kavita_library_id=LIBRARY_ID)
        s2 = add_series(conn, name="Beta", kavita_library_id=LIBRARY_ID)
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = 1 WHERE id = %s", (s1,))
            conn.execute("UPDATE series SET kavita_series_id = 2 WHERE id = %s", (s2,))
            conn.execute(
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES ('library/Alpha/Ch.1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'pipeline')""",
                (s1,),
            )
            conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, %s, 'Alpha', %s)",
                (manga_id, str(world.source), s2),
            )
        with pytest.raises(workflow.Refused, match=f"series {s2}"):
            source_review.switch(world.context(conn, "source"), s1, manga_id)


@budget(load="db")
def test_calibration_spread_files_query_orders_files_and_open_chapters_by_number(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, name="Alpha")
        ids = {}
        with db.transaction(conn):
            for path, num in (
                ("library/Alpha/Ch.10.cbz", "10"),
                ("library/Alpha/Ch.2.cbz", "2"),
                ("library/Alpha/Extra.cbz", "Extra"),
                ("library/Alpha/Null.cbz", None),
            ):
                ids[path] = db.one_row(
                    conn,
                    """INSERT INTO published_file (library_path, series_id, identity, state, comicinfo_number, origin)
                    VALUES (%s, %s, '[]', 'confirmed', %s, 'library') RETURNING id""",
                    (path, sid, num),
                )["id"]
        add_chapter(conn, sid, '["",null,null,2,""]', stage="junk", download_path="downloads/A/2.cbz")
        add_chapter(conn, sid, '["",null,null,5,""]', stage="convert", download_path="downloads/A/5.cbz")
        add_chapter(conn, sid, '["",null,null,3,""]', stage="validate", download_path="downloads/A/3.cbz")
        add_chapter(conn, sid, '["",null,null,4,""]', stage="junk", status="done", download_path="downloads/A/4.cbz")
        add_chapter(conn, sid, '["",null,null,6,""]', stage="junk")
        add_chapter(
            conn,
            sid,
            '["",null,null,10,""]',
            stage="convert",
            download_path="downloads/A/10.cbz",
            published_file_id=ids["library/Alpha/Ch.10.cbz"],
        )
        paths = [r["path"] for r in conn.execute(calibration_spread.FILES, {"series": sid}).fetchall()]
        assert paths == [
            "library/Alpha/Ch.2.cbz",
            "downloads/A/2.cbz",
            "downloads/A/5.cbz",
            "library/Alpha/Ch.10.cbz",
            "library/Alpha/Extra.cbz",
            "library/Alpha/Null.cbz",
        ], (
            "by number, an adopted file before a chapter of its number, non-numeric last; only open download chapters"
            " at junk or convert with a download and no published file"
        )


@budget(load="db")
@pytest.mark.parametrize(
    "call",
    [
        lambda conn, _cfg: workflow.move_chapters(conn, 1, 2),
        lambda conn, _cfg: workflow.layout_changed(conn, 1),
        lambda conn, _cfg: workflow.replace_notes(conn, 1, "convert:", []),
        lambda conn, _cfg: handled.record(conn, 1, "[]", "dropped", None),
        lambda conn, cfg: redownload.save_in(workflow.context(cfg, conn, "intake"), db.row(id=1, claim_count=0), None),
        lambda conn, _cfg: identify.link_manga(
            conn,
            {
                "id": 1,
                "title": "A",
                "sourceId": "1",
                "inLibrary": True,
                "url": "/m/1",
                "status": "ONGOING",
                "description": "",
                "source": None,
                "trackRecords": {"nodes": []},
            },
            1,
        ),
        lambda conn, _cfg: store.upsert(conn, []),
        lambda conn, _cfg: store.new_act(conn, "redecide", "2026-01-01T00:00:00+00:00"),
        lambda conn, _cfg: store.retire(conn, [1], 1),
        lambda conn, _cfg: store.write(conn, [], 1),
        lambda conn, _cfg: store.restore(conn, [1], 1),
        lambda conn, _cfg: candidates.write_seen(conn, []),
        lambda conn, _cfg: candidates.join(conn, "Alpha", [], "2026-01-01T00:00:00+00:00"),
        lambda conn, _cfg: check.make_urgent(conn, 1),
        lambda conn, _cfg: covers.store(conn, 1, covers.Cover("https://x", "covers/a.jpg", "abc")),
    ],
)
def test_in_transaction_helpers_refuse_autocommit_calls(tmp_path, call):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn, pytest.raises(RuntimeError, match="transaction"):
        call(conn, cfg)


@budget(load="db")
def test_schema_0085_indexes_types_and_constraints(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        found = {r[0] for r in conn.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")}
        expected = {
            "chapter_open_status_stage",
            "chapter_open_library_path",
            "published_file_pending",
            "published_file_indexed_since",
            "junk_act_row_decision",
            "junk_scan_series",
            "series_rules_key",
            "junk_candidate_review_open",
            "suwayomi_manga_series",
            "download_folder_series",
        }
        assert expected <= found, f"missing expected indexes: {sorted(expected - found)}"
        col_type = db.one_row(
            conn,
            "SELECT data_type FROM information_schema.columns"
            " WHERE table_name = 'naming_edit' AND column_name = 'series_id'",
        )[0]
        assert col_type == "bigint", "naming_edit.series_id matches series.id (BIGINT)"
        sid = add_series(conn, name="Alpha")
        with db.transaction(conn):
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES ('library/Alpha/Ch.1.cbz', %s, '[]', 'confirmed', 'pipeline') RETURNING id""",
                (sid,),
            )[0]
        with pytest.raises(db.Error, match="published_file_pending_whole"), db.transaction(conn):
            conn.execute("UPDATE published_file SET pending_previous = 'retention/a.cbz' WHERE id = %s", (fid,))
        cid = add_chapter(conn, sid, identity='["",null,null,1,""]', stage="junk", status="ready")
        with pytest.raises(db.Error, match="junk_scan_series_id_fkey"), db.transaction(conn):
            conn.execute(
                """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at)
                VALUES (%s, 999999, 'd', '{}', %s)""",
                (cid, db.now(conn)),
            )


@budget(3.0, load="db")
def test_schema_0085_refuses_partial_pending_and_cleans_orphan_junk_scans(tmp_path, monkeypatch):
    pre = tmp_path / "pre_0085"
    shutil.copytree(db.SCHEMA, pre, ignore=lambda _, names: [n for n in names if n >= "0085"])  # the steps before 0085
    cfg = site_cfg(tmp_path, built=False)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", pre)
        with closing(db.connect(cfg)) as conn:
            sid = add_series(conn, name="Alpha")
            cid = add_chapter(conn, sid, identity='["",null,null,1,""]', stage="junk", status="ready")
            with db.transaction(conn):
                fid = db.one_row(
                    conn,
                    """INSERT INTO published_file
                        (library_path, series_id, identity, state, origin, pending_previous)
                    VALUES ('library/Alpha/Ch.1.cbz', %s, '[]', 'confirmed', 'pipeline', 'retention/a.cbz')
                    RETURNING id""",
                    (sid,),
                )[0]
                conn.execute(
                    """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at)
                    VALUES (%s, 999999, 'd', '{}', %s)""",
                    (cid, db.now(conn)),
                )
    with closing(db.open_database(cfg, builds=False)) as conn:
        with pytest.raises(db.SchemaError, match=str(fid)):
            db.apply_steps(conn)
        with db.transaction(conn):
            conn.execute("UPDATE published_file SET pending_previous = NULL WHERE id = %s", (fid,))
        db.apply_steps(conn)
        assert conn.execute("SELECT 1 FROM junk_scan WHERE chapter_id = %s", (cid,)).fetchone() is None, (
            "orphan junk_scan rows are cleaned before adding junk_scan_series_id_fkey"
        )


@budget(load="db")
def test_series_link_merge_held_and_cascade_clean_up_junk_scan(tmp_path):
    world = World(tmp_path)
    kseries_id = world.kavita_series("Alpha")
    manga_id = world.suwayomi.add_manga("Alpha", world.source)
    with closing(db.connect(world.cfg)) as conn:
        target_sid = add_series(conn, name="Alpha", kavita_library_id=LIBRARY_ID)
        held_sid = add_series(conn, name="AlphaHeld", origin="new", kavita_library_id=LIBRARY_ID)
        cid = add_chapter(conn, held_sid, identity='["",null,null,1,""]', stage="junk", status="ready")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = %s WHERE id = %s", (kseries_id, target_sid))
            conn.execute("UPDATE series SET admitted_at = NULL WHERE id = %s", (held_sid,))
            conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, %s, 'Alpha', %s)",
                (manga_id, str(world.source), held_sid),
            )
            conn.execute(
                """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at)
                VALUES (%s, %s, 'd', '{}', %s)""",
                (cid, held_sid, db.now(conn)),
            )
        ctx = world.context(conn, "intake")
        identify.link(world.cfg, conn, ctx.kavita, kseries_id, identify.manga_link_subject(ctx.suwayomi, manga_id))
        assert conn.execute("SELECT 1 FROM series WHERE id = %s", (held_sid,)).fetchone() is None
        assert conn.execute("SELECT 1 FROM junk_scan WHERE chapter_id = %s", (cid,)).fetchone() is None, (
            "merging a held series removes its stale junk_scan rows"
        )


@budget(load="db")
def test_db_row_lookup_is_case_insensitive_first_column_wins_and_raises_index_error(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        row = db.one_row(conn, "SELECT 1 AS Alpha, 2 AS alpha, 3 AS Beta")
        assert row["alpha"] == 1, "first column of repeated name wins"
        assert row["ALPHA"] == 1, "lookup is case-insensitive"
        assert row["beta"] == 3
        with pytest.raises(IndexError, match="missing"):
            _ = row["missing"]


@budget(load="db")
def test_page_store_load_many_matches_load_for_multiple_chapters(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, name="Alpha")
        c1 = add_chapter(conn, sid, identity='["",null,null,1,""]', stage="junk", status="ready")
        c2 = add_chapter(conn, sid, identity='["",null,null,2,""]', stage="junk", status="ready")
        c3 = add_chapter(conn, sid, identity='["",null,null,3,""]', stage="junk", status="ready")
        sample: images.MeasuredPage = {
            "index": 0,
            "name": "001.png",
            "bytes": 100,
            "sha1": "a" * 40,
            "width": 800,
            "height": 1200,
            "format": "png",
            "blank": False,
            "phash": "0" * 16,
            "junk_signature": None,
            "colour_class": "colour",
            "chroma": "444",
        }
        p0: images.MeasuredPage = {**sample, "index": 0, "blank": True}
        p1: images.MeasuredPage = {**sample, "index": 1, "name": "002.png"}
        with db.transaction(conn):
            page_store.save(conn, c1, [sample])
            page_store.save(conn, c2, [p0, p1])
        loaded = page_store.load_many(conn, [c1, c2, c3])
        assert loaded[c1] == page_store.load(conn, c1)
        assert loaded[c2] == page_store.load(conn, c2)
        assert loaded[c3] == {}
        assert page_store.load_many(conn, []) == {}


@budget(load="db")
def test_admit_id_clash_respects_candidate_human_override(tmp_path):
    world = World(tmp_path)
    kseries_id = world.kavita_series("Existing")
    manga_id = world.suwayomi.add_manga("NewSeries", world.source)
    with closing(db.connect(world.cfg)) as conn:
        existing_sid = add_series(conn, name="Existing", kavita_library_id=LIBRARY_ID)
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = %s WHERE id = %s", (kseries_id, existing_sid))
            # Existing has search id 100 overridden by human id 200
            conn.execute(
                "INSERT INTO series_source_id (series_id, source, origin, source_id)"
                " VALUES (%s, 'anilist', 'search', '100'), (%s, 'anilist', 'human', '200')",
                (existing_sid, existing_sid),
            )
            new_sid = db.one_row(
                conn,
                "INSERT INTO series (name, origin, kavita_library_id) VALUES ('NewSeries', 'new', %s) RETURNING id",
                (LIBRARY_ID,),
            )[0]
            conn.execute("INSERT INTO series_check (series_id, data_version, urgent) VALUES (%s, 1, false)", (new_sid,))
            conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, %s, 'NewSeries', %s)",
                (manga_id, str(world.source), new_sid),
            )
            conn.execute(
                "INSERT INTO series_source_id (series_id, source, origin, source_id)"
                " VALUES (%s, 'anilist', 'search', '100')",
                (new_sid,),
            )
        admit.run(world.context(conn, "intake"), world.kavita.series_in_library(LIBRARY_ID))
        after = db.one_row(conn, "SELECT admitted_at, status FROM series WHERE id = %s", (new_sid,))
        assert after["admitted_at"] is not None, "overridden search id 100 on existing series must not false-clash"
        assert after["status"] == "ok"


@budget(load="db")
def test_candidates_open_rows_cte_ordering_dedup_and_adopted_priority(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, name="Alpha")
        with db.transaction(conn):
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES ('library/Alpha/Ch.1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'library') RETURNING id""",
                (sid,),
            )[0]
        c_adopted = add_chapter(
            conn,
            sid,
            identity='["",null,null,1,""]',
            stage="junk",
            status="waiting",
            waiting_on="junk_decision",
            published_file_id=fid,
        )
        c_plain = add_chapter(
            conn, sid, identity='["",null,null,2,""]', stage="junk", status="waiting", waiting_on="junk_decision"
        )
        c_done = add_chapter(conn, sid, identity='["",null,null,3,""]', stage="junk", status="done")
        with db.transaction(conn):
            now = db.now(conn)
            k_adopted_only = db.one_row(
                conn,
                """INSERT INTO junk_candidate (series_key, kind, key, reason, folder, created_at)
                VALUES ('Alpha', 'page', '1111111111111111|1.0', 'r', 'f1', %s) RETURNING id""",
                (now,),
            )[0]
            k_both = db.one_row(
                conn,
                """INSERT INTO junk_candidate (series_key, kind, key, reason, folder, created_at)
                VALUES ('Alpha', 'page', '2222222222222222|1.0', 'r', 'f2', %s) RETURNING id""",
                (now,),
            )[0]
            k_done_only = db.one_row(
                conn,
                """INSERT INTO junk_candidate (series_key, kind, key, reason, folder, created_at)
                VALUES ('Alpha', 'page', '3333333333333333|1.0', 'r', 'f3', %s) RETURNING id""",
                (now,),
            )[0]
            conn.execute(
                """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at, candidates)
                VALUES (%s, %s, 'd1', '{}', %s, %s), (%s, %s, 'd2', '{}', %s, %s), (%s, %s, 'd3', '{}', %s, %s)""",
                (
                    c_adopted,
                    sid,
                    now,
                    json.dumps([k_adopted_only, k_both, k_both]),
                    c_plain,
                    sid,
                    now,
                    json.dumps([k_both]),
                    c_done,
                    sid,
                    now,
                    json.dumps([k_done_only]),
                ),
            )
        ids = [r["id"] for r in candidates.open_rows(conn)]
        assert ids == [k_both, k_adopted_only], (
            "non-adopted candidate sorts before adopted-only, duplicates collapse, done chapter excluded"
        )


@budget(load="db")
def test_store_retire_and_restore_batch_reject_duplicates_and_report_missing_first(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            now = db.now(conn)
            act = store.new_act(conn, "redecide", now)
            (d1,) = store.write(
                conn,
                [
                    {
                        "series_key": "Alpha",
                        "kind": "page",
                        "key": "1111111111111111|1.0",
                        "verdict": "junk",
                        "decider": "human",
                        "decided_at": now,
                        "source": "test",
                    }
                ],
                act,
            )
        with pytest.raises(ValueError, match="decision 999 is not active: it cannot be retired"), db.transaction(conn):
            store.retire(conn, [999, d1, d1], act)
        with (
            pytest.raises(ValueError, match=f"decision {d1} is not active: it cannot be retired"),
            db.transaction(conn),
        ):
            store.retire(conn, [d1, d1], act)
        with db.transaction(conn):
            store.retire(conn, [d1], act)
            act2 = store.new_act(conn, "undo", now, undoes=act)
        with (
            pytest.raises(ValueError, match=f"decision {d1} is not retired: it cannot be restored"),
            db.transaction(conn),
        ):
            store.restore(conn, [d1, d1], act2)
