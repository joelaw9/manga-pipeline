"""scripts/drop_library6_series.py (plan phase-10-25-flat-folders, D4 (a)): series deleted with their rows."""

from contextlib import closing

import pytest

from manga_pipeline import db, incidents
from manga_pipeline.db import sql
from scripts import drop_library6_series

from tests.builders import add_chapter, add_series, adopted, config_file, running
from tests.timing import budget
from tests.world import LIBRARY_ID

OUTSIDE = 6  # a Kavita library the pipeline does not sync
IDENTITY = '["", null, "", "1", ""]'
NOTES = 5  # a series' notifications: kinds series, title and chapter, a failed-cover and a stuck-rewrite incident

# Every table that may hold a row of the series, its chapters or its published files, with the column that names it
HELD = {
    "series": "id",
    "chapter": "series_id",
    "published_file": "series_id",
    "page": "chapter_id",
    "chapter_edit": "chapter_id",
    "handled_chapter": "series_id",
    "suwayomi_manga": "series_id",
    "download_folder": "series_id",
    "series_conversion": "series_id",
    "series_calibration": "series_id",
    "fetched": "series_id",
}


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        yield cfg, conn


def full_series(conn, name, library_id):
    """Add a series with a published file, a done chapter naming it, and a row in each table HELD names; return ids."""
    series_id = add_series(conn, name, origin="kavita", kavita_library_id=library_id)
    with db.transaction(conn):
        file_id = db.one_row(
            conn,
            """INSERT INTO published_file (library_path, series_id, identity, state, origin)
            VALUES (%s, %s, %s, 'confirmed', 'library') RETURNING id""",
            (f"library/{name}/Ch.1.cbz", series_id, IDENTITY),
        )[0]
    chapter_id = add_chapter(conn, series_id, IDENTITY, stage="confirm", status="done", published_file_id=file_id)
    with db.transaction(conn):
        for query, params in [
            ("INSERT INTO page (chapter_id, page_index, name) VALUES (%s, 0, 'p0')", (chapter_id,)),
            ("INSERT INTO chapter_edit (chapter_id, edit) VALUES (%s, '{}')", (chapter_id,)),
            (
                """INSERT INTO handled_chapter (series_id, identity, outcome, handled_at)
                VALUES (%s, %s, 'published', '2026-01-01')""",
                (series_id, IDENTITY),
            ),
            (
                "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, '1', %s, %s)",
                (900 + series_id, name, series_id),
            ),
            ("INSERT INTO download_folder (folder, series_id) VALUES (%s, %s)", (f"Local/{name}", series_id)),
            (
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'computed')",
                (series_id,),
            ),
            (
                """INSERT INTO series_calibration (series_id, grp, q, fixed, origin, why)
                VALUES (%s, 'colour', 70, 1, 'computed', 'x')""",
                (series_id,),
            ),
            (
                """INSERT INTO fetched (series_id, source, kind, payload_hash, fetched_at)
                VALUES (%s, 'anilist', 'media', 'h', '2026-01-01')""",
                (series_id,),
            ),
        ]:
            conn.execute(query, params)
        fix = f"fix {series_id}"  # marks the series' notifications
        db.executemany(
            conn,
            "INSERT INTO notification (kind, item_id, text, fix, queued_at) VALUES (%s, %s, %s, %s, '2026-01-01')",
            [
                ("series", series_id, "held", fix),
                ("title", series_id, "name waiting", fix),
                ("chapter", chapter_id, "held", fix),
                ("incident", series_id, f"{incidents.FAILED_COVER}{series_id}", fix),
                ("incident", file_id, f"{incidents.STUCK_REWRITE}{file_id}", fix),
            ],
        )
    return series_id, chapter_id


def held(conn, series_id, chapter_id):
    """Return the tables HELD names that still hold a row of the series or its chapter, and its notifications."""
    left = [
        table
        for table, column in HELD.items()
        if conn.execute(
            sql.SQL("SELECT count(*) FROM {} WHERE {} = %s").format(sql.Identifier(table), sql.Identifier(column)),
            (chapter_id if column == "chapter_id" else series_id,),
        ).fetchone()[0]
    ]
    notes = conn.execute("SELECT count(*) FROM notification WHERE fix = %s", (f"fix {series_id}",)).fetchone()[0]
    return left, notes


def drop(cfg, tmp_path, *args):
    return drop_library6_series.main([*args, "--config", str(config_file(tmp_path, cfg))])


@budget(load="db", seconds=10)
def test_the_series_go_with_every_row_that_names_them_and_an_in_scope_series_is_untouched(site, tmp_path, capsys):
    cfg, conn = site
    a, a_chapter = full_series(conn, "Gone A", OUTSIDE)
    b, b_chapter = full_series(conn, "Gone B", OUTSIDE)
    kept, kept_chapter = full_series(conn, "Kept", LIBRARY_ID)
    assert drop(cfg, tmp_path, str(a), str(b), "--dry-run") == 0
    out = capsys.readouterr().out
    assert "published_file: 2" in out, "the counts"
    assert "dry run: nothing deleted" in out
    assert held(conn, a, a_chapter) == (list(HELD), NOTES), "a dry run writes nothing"
    assert drop(cfg, tmp_path, str(a), str(b)) == 0
    assert "deleted" in capsys.readouterr().out
    assert held(conn, a, a_chapter) == ([], 0), "every row of the series, its chapters and files is gone"
    assert held(conn, b, b_chapter) == ([], 0), "every row of the series, its chapters and files is gone"
    assert held(conn, kept, kept_chapter) == (list(HELD), NOTES), "an in-scope series keeps every row"


@budget(load="db", seconds=10)
@pytest.mark.parametrize("why", ["missing", "in-scope", "unsynced", "open-chapter"])
def test_it_is_refused_and_deletes_nothing_unless_every_series_may_go(site, tmp_path, capsys, why):
    cfg, conn = site
    a, a_chapter = full_series(conn, "Gone A", OUTSIDE)
    other = {
        "missing": 999_999,
        "in-scope": add_series(conn, "In", origin="kavita", kavita_library_id=LIBRARY_ID),
        "unsynced": add_series(conn, "Unsynced", origin="new", kavita_library_id=None),
        "open-chapter": add_series(conn, "Open", origin="kavita", kavita_library_id=OUTSIDE),
    }[why]
    if why == "open-chapter":
        add_chapter(conn, other, IDENTITY, stage="junk", status="ready")
    assert drop(cfg, tmp_path, str(a), str(other)) == 2
    err = capsys.readouterr().err
    expected = {
        "missing": "no such series",
        "in-scope": "in scope",
        "unsynced": "in scope",
        "open-chapter": "it has an open chapter",
    }[why]
    assert f"refused: series {other}: {expected}" in err, "the refusal names the series and why"
    assert held(conn, a, a_chapter) == (list(HELD), NOTES), "nothing deleted, not even the series that may go"


@budget(load="db", seconds=10)
def test_it_is_refused_while_a_part_runs(site, tmp_path):
    cfg, conn = site
    a, a_chapter = full_series(conn, "Gone A", OUTSIDE)
    with running(cfg, "export"):
        assert drop(cfg, tmp_path, str(a)) == 3, "lock.IDLE exclusive"
    assert held(conn, a, a_chapter) == (list(HELD), NOTES), "nothing deleted"


@budget(load="db", seconds=5)
def test_every_foreign_key_to_a_series_chapter_or_file_cascades_or_is_deleted_by_the_script(site):
    _cfg, conn = site
    keys = conn.execute(
        """SELECT conrelid::regclass::text, confrelid::regclass::text, confdeltype FROM pg_constraint
        WHERE contype = 'f' AND confrelid::regclass::text IN ('series', 'chapter', 'published_file')"""
    ).fetchall()
    assert keys, "set up: the catalog lists the foreign keys"
    loose = [(t, ref) for t, ref, rule in keys if rule != "c" and t not in drop_library6_series.NON_CASCADING]
    assert loose == [], "a new table naming a series must cascade or be in NON_CASCADING, or the delete fails"
