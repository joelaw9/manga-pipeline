"""Compatibility tests for additive schema step 0113_junk_redesign on main (Phase 8a)."""

import json
import os
from contextlib import closing

import psycopg
import pytest

from manga_pipeline import config, db, retention, rewrite, workflow

from tests import pg
from tests.builders import add_chapter, add_series, one
from tests.timing import budget
from tests.world import World, cbz, comicinfo

NEW_TABLES = frozenset(
    {
        "scan",
        "dossier",
        "judged_unit",
        "reach",
        "infill_audit",
        "act",
        "decision",
        "decision_key",
        "act_row",
        "sighting",
        "repeating_key",
        "question",
        "offer",
        "resolver_attempt",
        "embedding",
        "ml_prediction",
    }
)


def _db_cfg(tmp_path):
    return pg.cfg_for(pg.current().database(tmp_path.resolve(), built=True))


def _insert_published_file(conn, series_id, path, identity='["",null,null,1,""]', number="1"):
    return one(
        conn,
        """INSERT INTO published_file (series_id, library_path, identity, state, comicinfo_series,
            comicinfo_number, origin)
        VALUES (%s, %s, %s, 'confirmed', 'Test Series', %s, 'pipeline') RETURNING id""",
        (series_id, path, identity, number),
    )


def _seed_all_new_tables(conn, series_id, chapter_id, file_id, tag="a"):
    """Populate every table added by 0113_junk_redesign, including all FK links to main tables."""
    sk = f"test-series-{tag}"
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO scan (chapter_id, series_id, series_key, layout, content_digest,
                segment_version, scanned_at, questions, document)
            VALUES (%s, %s, %s, 'pages', 'digest-1', 1, '2026-12-24T00:00:00Z', '[]', '{}')""",
            (chapter_id, series_id, sk),
        )
        dossier_id = one(
            conn,
            """INSERT INTO dossier (series_key, chapter_id, published_file_id, content_digest, decided_at,
                rounds, units, proposals, natures, resolutions, segment_version, document)
            VALUES (%s, %s, %s, 'digest-1', '2026-12-24T00:00:00Z', 1, 2, 1, '{}', '{}', 1, '{}')
            RETURNING id""",
            (sk, chapter_id, file_id),
        )
        conn.execute(
            """INSERT INTO judged_unit (dossier_id, unit_no, series_key, key_kind, key_value, nature, determiner,
                resolution)
            VALUES (%s, 0, %s, 'signature', 'sig-1', 'junk', 'human', 'removed')""",
            (dossier_id, sk),
        )
        conn.execute(
            "INSERT INTO reach (published_file_id, decision_id, listed_at) VALUES (%s, 1, '2026-12-24T00:00:00Z')",
            (file_id,),
        )
        conn.execute(
            """INSERT INTO infill_audit (dossier_id, unit_no, decision_id, images)
            VALUES (%s, 0, 1, 'infill-1')""",
            (dossier_id,),
        )
        act_id = one(
            conn,
            "INSERT INTO act (command, at) VALUES ('test', '2026-12-24T00:00:00Z') RETURNING id",
        )
        decision_id = one(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, decided_at, written_by)
            VALUES (%s, 'junk', 'human', '2026-12-24T00:00:00Z', %s) RETURNING id""",
            (sk, act_id),
        )
        conn.execute(
            """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value)
            VALUES (%s, %s, true, 'signature', 'sig-1')""",
            (decision_id, sk),
        )
        conn.execute(
            "INSERT INTO act_row (act, decision, change) VALUES (%s, %s, 'wrote')",
            (act_id, decision_id),
        )
        conn.execute(
            """INSERT INTO sighting (series_key, identity, key_kind, key_value)
            VALUES (%s, '["",null,null,1,""]', 'signature', 'sig-1')""",
            (sk,),
        )
        conn.execute(
            """INSERT INTO repeating_key (series_key, key_kind, key_value)
            VALUES (%s, 'signature', 'sig-1')""",
            (sk,),
        )
        conn.execute(
            """INSERT INTO question (series_key, key_kind, key_value, reasons, folder, created_at)
            VALUES (%s, 'signature', 'sig-q', '[]', 'q-1-1-0', '2026-12-24T00:00:00Z')""",
            (sk,),
        )
        conn.execute(
            """INSERT INTO offer (chapter_id, content_digest, page, region, offered_at)
            VALUES (%s, 'digest-1', 0, '{}', '2026-12-24T00:00:00Z')""",
            (chapter_id,),
        )
        conn.execute(
            """INSERT INTO offer (published_file_id, content_digest, page, region, offered_at)
            VALUES (%s, 'digest-1', 0, '{}', '2026-12-24T00:00:00Z')""",
            (file_id,),
        )
        conn.execute(
            """INSERT INTO resolver_attempt (series_key, key_kind, key_value, method_version, result, tried_at)
            VALUES (%s, 'signature', 'sig-1', 1, 'ok', '2026-12-24T00:00:00Z')""",
            (sk,),
        )
        conn.execute(
            """INSERT INTO embedding (images, model_sha, embedding)
            VALUES (%s, 'sha-1', %s)""",
            (f"img-{tag}", b"\x00\x01\x02\x03"),
        )
        conn.execute(
            """INSERT INTO ml_prediction (series_key, key_kind, key_value, model_id, prob, nature, outcome,
                chapter, predicted_at)
            VALUES (%s, 'signature', 'sig-1', 'm1', 0.9, 'junk', 'acted', %s, '2026-12-24T00:00:00Z')""",
            (sk, chapter_id),
        )
    return dossier_id


@budget(load="db")
def test_step_0113_creates_tables_and_enforces_defaults(tmp_path):
    with closing(db.connect(_db_cfg(tmp_path))) as conn:
        steps = {r[0] for r in conn.execute("SELECT name FROM schema_step")}
        assert "0113_junk_redesign" in steps
        tables = {r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
        assert tables >= NEW_TABLES
        sid = add_series(conn, "Defaults")
        fid = _insert_published_file(conn, sid, "library/Defaults/Ch.1.cbz")
        assert one(conn, "SELECT junk_dossier FROM published_file WHERE id = %s", (fid,)) is None
        with db.transaction(conn):
            qid = one(
                conn,
                """INSERT INTO question (series_key, key_kind, key_value, reasons, folder, created_at)
                VALUES ('defaults', 'signature', 's1', '[]', 'q-1-0-0', '2026-12-24T00:00:00Z') RETURNING id""",
            )
        assert one(conn, "SELECT meta FROM question WHERE id = %s", (qid,)) == "{}"
        for bad_meta in ("[]", "123"):
            with pytest.raises(psycopg.errors.CheckViolation), db.transaction(conn):
                conn.execute(
                    """INSERT INTO question (series_key, key_kind, key_value, reasons, folder, created_at, meta)
                    VALUES ('defaults', 'signature', 's2', '[]', 'q-2-0-0', '2026-12-24T00:00:00Z', %s)""",
                    (bad_meta,),
                )


@budget(load="db")
def test_main_deletes_and_state_reset_succeed_with_populated_0113_tables(tmp_path):
    with closing(db.connect(_db_cfg(tmp_path))) as conn:
        sid = add_series(conn, "Populated")
        cid = add_chapter(conn, sid, '["",null,null,1,""]', stage="discover")
        fid = _insert_published_file(conn, sid, "library/Populated/Ch.1.cbz")
        dossier_id = _seed_all_new_tables(conn, sid, cid, fid)

        # DELETE FROM chapter cascades scan/offer and nulls dossier.chapter_id; dossier children survive.
        with db.transaction(conn):
            conn.execute("DELETE FROM chapter WHERE id = %s", (cid,))
        assert one(conn, "SELECT count(*) FROM scan WHERE chapter_id = %s", (cid,)) == 0
        assert one(conn, "SELECT count(*) FROM offer WHERE chapter_id = %s", (cid,)) == 0
        assert one(conn, "SELECT chapter_id FROM dossier WHERE id = %s", (dossier_id,)) is None
        assert one(conn, "SELECT count(*) FROM judged_unit WHERE dossier_id = %s", (dossier_id,)) == 1
        assert one(conn, "SELECT count(*) FROM infill_audit WHERE dossier_id = %s", (dossier_id,)) == 1

        # DELETE FROM published_file (file_remove.py / rewrite._joined) cascades reach/offer; dossier survives.
        with db.transaction(conn):
            conn.execute("DELETE FROM published_file WHERE id = %s", (fid,))
        assert one(conn, "SELECT count(*) FROM reach WHERE published_file_id = %s", (fid,)) == 0
        assert one(conn, "SELECT count(*) FROM offer WHERE published_file_id = %s", (fid,)) == 0
        assert one(conn, "SELECT count(*) FROM dossier WHERE id = %s", (dossier_id,)) == 1

        # DELETE FROM series (identify._merge_held) cascades scan even after chapters move to another series.
        sid_keep = add_series(conn, "Keep")
        cid2 = add_chapter(conn, sid, '["",null,null,2,""]', stage="discover")
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO scan (chapter_id, series_id, series_key, layout, content_digest,
                    segment_version, scanned_at, questions, document)
                VALUES (%s, %s, 'populated', 'pages', 'digest-2', 1, '2026-12-24T00:00:00Z', '[]', '{}')""",
                (cid2, sid),
            )
            conn.execute("UPDATE chapter SET series_id = %s WHERE id = %s", (sid_keep, cid2))
        assert one(conn, "SELECT count(*) FROM scan WHERE series_id = %s", (sid,)) == 1
        with db.transaction(conn):
            conn.execute("DELETE FROM series WHERE id = %s", (sid,))
        assert one(conn, "SELECT count(*) FROM scan WHERE series_id = %s", (sid,)) == 0

        # workflow.reset (state reset) succeeds with rows present in all FK-bearing 0113 tables.
        sid3 = add_series(conn, "ResetMe")
        cid3 = add_chapter(conn, sid3, '["",null,null,3,""]', stage="discover")
        fid3 = _insert_published_file(conn, sid3, "library/ResetMe/Ch.3.cbz")
        _seed_all_new_tables(conn, sid3, cid3, fid3, tag="b")
        workflow.reset(conn)
        assert one(conn, "SELECT count(*) FROM scan") == 0
        assert one(conn, "SELECT count(*) FROM offer WHERE chapter_id IS NOT NULL") == 0
        assert one(conn, "SELECT count(*) FROM offer WHERE published_file_id = %s", (fid3,)) == 1
        assert one(conn, "SELECT count(*) FROM reach WHERE published_file_id = %s", (fid3,)) == 1


@budget(load="db")
def test_settle_restore_ignores_extra_junk_dossier_key_on_main(tmp_path):
    world = World(tmp_path)
    series = "Restore Compat"
    folder = world.library / series
    folder.mkdir(parents=True, exist_ok=True)
    xml = comicinfo(Series=series, Number=1, Translator="Grp")
    target = folder / "Ch.1.cbz"
    target.write_bytes(cbz(pages=3, seed="restore-compat", comicinfo=xml))

    lib_path = config.to_stored(world.cfg, target)
    prev = retention.put_library(world.cfg, target)
    assert prev is not None
    staged = config.abs_path(world.cfg["paths"]["staging"]) / "restore-compat.cbz"
    os.link(prev, staged)
    size = staged.stat().st_size

    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, series)
        fid = _insert_published_file(conn, sid, lib_path)
        current = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (fid,))
        restored_values = {c: current[c] for c in rewrite.VERSION} | {
            "junk_chapter": 12,
            "junk_dossier": None,
        }
        pending_copy = {"restore": True, "values": restored_values}
        with db.transaction(conn):
            conn.execute(
                """UPDATE published_file
                SET pending_path = %s, pending_staged = %s, pending_size = %s,
                    pending_cover = cover_state, pending_previous = %s,
                    pending_copy = %s, pending_step = 0
                WHERE id = %s""",
                (
                    lib_path,
                    config.to_stored(world.cfg, staged),
                    size,
                    config.to_stored(world.cfg, prev),
                    json.dumps(pending_copy),
                    fid,
                ),
            )
        finished = rewrite.finish_all(world.context(conn, "export"))
        assert finished == {fid}
        updated = db.one_row(
            conn,
            "SELECT junk_chapter, pending_path, previous_values FROM published_file WHERE id = %s",
            (fid,),
        )
    assert updated["junk_chapter"] == 12
    assert updated["pending_path"] is None
    assert updated["previous_values"] is not None
