"""The person's commands: status, retry, state reset; and the share sentinel stopping a part before any work.

SPEC "CLI", "Needs human", "State", "Preflight".
"""

import shutil
import sys
from contextlib import closing
from pathlib import Path

import psycopg
import pytest
from psycopg import sql

from manga_pipeline import cli, config, db, intake, preflight, process, status, workflow
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.junk import backup
from manga_pipeline.metadata import sources

from tests import base_cfg, pg
from tests.builders import add_chapter, add_series, adopted, config_file, download, one, run_part, running, site_cfg
from tests.timing import budget
from tests.world import World, cbz

if sys.platform == "win32":
    import _winapi

PARTS = ("intake", "process", "export", "junk-review", "junk-resolve")


def main(tmp_path, cfg, *argv):
    return cli.main(["--config", str(config_file(tmp_path, cfg)), *argv])


def rows(cfg, sql, *params):
    with closing(db.connect(cfg)) as conn:
        return [tuple(r) for r in conn.execute(sql, params)]


@pytest.fixture
def seeded(tmp_path):
    """Provide an adopted site with a needs_human series, a needs_human chapter, a waiting chapter and 2 ready ones."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        ok = add_series(conn, "Alpha")
        held = add_series(conn, "Beta", status="needs_human")
        with db.transaction(conn):
            conn.execute("UPDATE series SET status_reason = 'source ids disagree' WHERE id = %s", (held,))
        ids = {
            "stuck": add_chapter(
                conn, ok, "c1", "convert", status="needs_human", attempts=3, last_error="bad page 3", number=1
            ),
            "waiting": add_chapter(conn, ok, "c2", "junk", status="waiting", waiting_on="baseline", number=1),
            "ready": add_chapter(conn, ok, "c3", "junk", number=1),
            "held": add_chapter(conn, held, "c1", "validate", number=1),
        }
    return cfg, ids, ok, held


@budget(load="db")
def test_status_reports_while_every_part_runs(tmp_path, seeded, capsys):
    cfg, ids, ok, held = seeded
    with running(cfg, *PARTS):
        assert main(tmp_path, cfg, "status") == 0, "status takes no lock"
    out = capsys.readouterr().out
    for line in (
        "  validate   ready        1",
        "  junk       ready        1",
        "  junk       waiting      1",
        "  convert    needs_human  1",
        "  baseline           1",
        f"  Alpha (series {ok}): 1 chapter(s)",
        f"  series {held} (Beta): source ids disagree -> retry --series {held}",
        (
            f"  chapter {ids['stuck']} (Alpha / c1, at convert): bad page 3"
            f" -> retry {ids['stuck']}, chapter drop {ids['stuck']}"
        ),
    ):
        assert line in out.splitlines(), f"status shows {line!r}"


@budget(load="fs")
def test_status_without_a_database_says_so_and_creates_none(tmp_path, capsys):
    cfg = site_cfg(tmp_path, built=False)
    assert main(tmp_path, cfg, "status") == 4
    assert "no database" in capsys.readouterr().err
    assert not pg.built(cfg), "status builds nothing"


@budget(load="db")
def test_retry_chapter_while_every_part_runs(tmp_path, seeded):
    cfg, ids, _, _ = seeded
    with running(cfg, *PARTS):
        assert main(tmp_path, cfg, "retry", str(ids["stuck"])) == 0, "retry takes no lock"
    got = rows(cfg, "SELECT stage, status, attempts FROM chapter WHERE id = %s", ids["stuck"])
    assert got == [("convert", "ready", 0)], "ready again at the stage where it stopped, attempts 0"


@budget(load="db")
def test_retry_series_clears_it_and_its_needs_human_chapters(tmp_path, seeded):
    cfg, ids, ok, held = seeded
    assert main(tmp_path, cfg, "retry", "--series", str(held)) == 0
    assert rows(cfg, "SELECT status, status_reason FROM series WHERE id = %s", held) == [("ok", None)]
    assert main(tmp_path, cfg, "retry", "--series", str(ok)) == 0, "an ok series with a needs_human chapter"
    assert rows(cfg, "SELECT status, attempts FROM chapter WHERE id = %s", ids["stuck"]) == [("ready", 0)]
    assert rows(cfg, "SELECT status FROM chapter WHERE id = %s", ids["waiting"]) == [("waiting",)]


@budget(load="db")
@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("missing-chapter", "no chapter 999"),
        ("ready", "is ready, not needs_human"),
        ("claimed", "is claimed, not needs_human"),
        ("missing-series", "no series 999"),
        ("ok-series", "has no needs_human chapter"),
    ],
)
def test_retry_refuses_what_is_not_needs_human(tmp_path, seeded, capsys, target, message):
    cfg, ids, ok, _ = seeded
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'claimed', claimed_by = 'process' WHERE id = %s", (ids["ready"],))
            conn.execute("UPDATE chapter SET status = 'ready', attempts = 0 WHERE id = %s", (ids["stuck"],))
        claimed_id = ids["ready"]
        ready_id = add_chapter(conn, ok, "c4", "junk", number=1)
    argv = {
        "missing-chapter": ["999"],
        "ready": [str(ready_id)],
        "claimed": [str(claimed_id)],
        "missing-series": ["--series", "999"],
        "ok-series": ["--series", str(ok)],
    }[target]
    before = rows(cfg, "SELECT * FROM chapter ORDER BY id") + rows(cfg, "SELECT * FROM series ORDER BY id")
    assert main(tmp_path, cfg, "retry", *argv) == 2
    assert message in capsys.readouterr().err
    assert rows(cfg, "SELECT * FROM chapter ORDER BY id") + rows(cfg, "SELECT * FROM series ORDER BY id") == before


@budget(load="db")
@pytest.mark.parametrize("held", PARTS)
def test_state_reset_waits_for_no_part(tmp_path, seeded, held):
    cfg = seeded[0]
    with running(cfg, held):
        assert main(tmp_path, cfg, "state", "reset", "--yes") == 3
    assert rows(cfg, "SELECT count(*) FROM chapter") == [(4,)], "a refused reset changes nothing"


@budget(load="db", seconds=2)
def test_state_reset_clears_workflow_state_and_keeps_the_rest(tmp_path, monkeypatch):
    world = World(tmp_path)
    monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: world.suwayomi)
    monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: world.kavita)
    monkeypatch.setattr(sources, "new_sources", lambda: world.sources)
    cfg = world.cfg
    world.kavita_series("Alpha")
    manga = world.manga("Alpha")
    _, kept_download = world.download(manga, "Chapter 2", data=cbz(credit=True))
    _, published_download = world.download(manga, "Chapter 3")
    for part in ("intake", "process", "export"):
        assert main(tmp_path, cfg, part) == 0
    with closing(db.connect(cfg)) as conn:
        database_id = db.database_id(conn)
        with db.transaction(conn):
            conn.execute("UPDATE series SET status = 'needs_human', status_reason = 'x'")
    staging = config.abs_path(cfg["paths"]["staging"])
    scratch = config.abs_path(cfg["paths"]["scratch"])
    (staging / "7.cbz").write_bytes(b"left by a run")
    (scratch / "7").mkdir(parents=True)
    (scratch / "7" / "page.png").write_bytes(b"")
    library = sorted(p.name for p in config.abs_path(cfg["paths"]["library"]).rglob("*.cbz"))

    assert main(tmp_path, cfg, "state", "reset", "--yes") == 0
    assert rows(cfg, "SELECT count(*) FROM chapter") == [(0,)]
    assert rows(cfg, "SELECT count(*) FROM page") == [(0,)]
    assert rows(cfg, "SELECT status, status_reason FROM series") == [("ok", None)]
    assert rows(cfg, "SELECT count(*) FROM handled_chapter") == [(2,)], "knowledge is kept (bulk + published)"
    assert rows(cfg, "SELECT count(*) FROM published_file") == [(2,)], "sync records are kept"
    with closing(db.connect(cfg)) as conn:
        assert db.database_id(conn) == database_id
    assert [p.name for p in staging.iterdir()] == [preflight.OWNER_FILE], "staging keeps only the owner file"
    assert not list(scratch.iterdir())
    assert kept_download.exists(), "downloads are never touched"
    assert published_download.exists(), "downloads are never touched"
    assert sorted(p.name for p in config.abs_path(cfg["paths"]["library"]).rglob("*.cbz")) == library

    run_part(cfg, intake)
    got = rows(cfg, "SELECT download_path, stage, status FROM chapter ORDER BY id")
    assert got == [
        (config.to_stored(cfg, kept_download), "junk", "ready"),
        (config.to_stored(cfg, published_download), "discover", "done"),
    ], "the next intake rediscovers the downloads, and puts aside the one already published"


@budget(load="db")
def test_state_reset_without_a_scratch_folder(tmp_path):
    cfg = adopted(tmp_path)
    assert main(tmp_path, cfg, "state", "reset", "--yes") == 0


@budget(load="db")
@pytest.mark.parametrize("owner", [None, "another-database"], ids=["missing", "another-id"])
def test_share_sentinel_stops_a_part_before_any_work(tmp_path, owner):
    cfg = adopted(tmp_path)
    download(cfg, "Alpha", "ch1")
    with closing(db.connect(cfg)) as conn:
        add_chapter(conn, add_series(conn, "Beta"), "c1", "junk", number=1)
    sentinel = preflight.owner_file(cfg)
    if owner is None:
        sentinel.unlink()
    else:
        sentinel.write_text(owner, encoding="utf-8")
    before = rows(cfg, "SELECT * FROM chapter")
    for part in ("intake", "process", "export"):
        assert main(tmp_path, cfg, part) == 4
    assert rows(cfg, "SELECT * FROM chapter") == before, "no chapter row is added or touched"


def dir_link(link, target):
    """Make a link to a folder that needs no privilege: a junction on Windows, a symlink elsewhere."""
    if sys.platform == "win32":
        _winapi.CreateJunction(str(target), str(link))
    else:
        Path(link).symlink_to(target, target_is_directory=True)


@budget(load="db")
def test_state_reset_removes_links_without_following_them(tmp_path):
    cfg = adopted(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.cbz").write_bytes(b"")
    staging = config.abs_path(cfg["paths"]["staging"])
    dir_link(staging / "link", outside)
    (staging / "sub").mkdir()
    dir_link(staging / "sub" / "nested", outside)
    assert main(tmp_path, cfg, "state", "reset", "--yes") == 0
    assert [p.name for p in staging.iterdir()] == [preflight.OWNER_FILE]
    assert (outside / "keep.cbz").exists(), "a link in staging is removed, its target never emptied"


@budget(load="db")
def test_chapter_ids_are_never_reused(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        series = add_series(conn, "Alpha")
        first = add_chapter(conn, series, "c1")
    assert main(tmp_path, cfg, "state", "reset", "--yes") == 0
    with closing(db.connect(cfg)) as conn:
        assert add_chapter(conn, series, "c1") > first, "an id names files on the share; reset must not reuse it"


@budget(load="fs")
def test_retry_without_a_database_is_refused_and_creates_none(tmp_path, capsys):
    cfg = site_cfg(tmp_path, built=False)
    assert main(tmp_path, cfg, "retry", "1") == 4
    assert "no database" in capsys.readouterr().err
    assert not pg.built(cfg), "retry builds nothing"


@pytest.fixture
def missing(tmp_path):
    """site_cfg naming a database the server does not have; dropped afterwards if a command created it."""
    cfg = site_cfg(tmp_path)
    cfg = {**cfg, "database": {**cfg["database"], "name": f"{cfg['database']['name']}_never"}}
    yield cfg
    with closing(pg.connect(db.MAINTENANCE_DATABASE)) as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(pg.owned(cfg["database"]["name"])))


def created(cfg):
    """Whether the server has the database cfg names, with or without a schema."""
    try:
        db.peek_id(cfg)
    except db.NoDatabaseError:
        return False
    except db.Error:
        return True  # it exists, holding no meta table
    return True


@budget(load="db")
@pytest.mark.parametrize("argv", [["state", "version", "--yes"], ["state", "reset", "--yes"], ["process"]])
def test_a_command_with_locks_on_an_empty_database_exits_4_and_builds_nothing(tmp_path, capsys, argv):
    cfg = site_cfg(tmp_path, built=False)
    assert main(tmp_path, cfg, *argv) == 4
    assert f"no database {cfg['database']['name']}" in capsys.readouterr().err, "an empty database is no database"
    assert not pg.built(cfg), "only state adopt and junk restore build a database"


@budget(load="db", seconds=3)  # a build from no schema
def test_state_adopt_builds_an_existing_empty_database(tmp_path):
    cfg = site_cfg(tmp_path, built=False)
    assert main(tmp_path, cfg, "state", "adopt", "--yes") == 0
    assert pg.built(cfg), "a database created by hand is adopted and built"


@budget(load="db")
def test_junk_review_on_a_missing_database_exits_4_and_creates_none(tmp_path, missing, capsys):
    assert main(tmp_path, missing, "junk", "review") == 4
    assert f"no database {missing['database']['name']}" in capsys.readouterr().err
    assert not created(missing), "junk review builds no database"


@budget(load="db")
@pytest.mark.parametrize(
    "argv",
    [
        ["junk", "list"],
        ["junk", "show", "1"],
        ["junk", "decide", "1", "junk"],
        ["junk", "rows"],
        ["junk", "rows", "1"],
        ["junk", "redecide", "1", "content"],
        ["junk", "undo", "1"],
        ["junk", "backup", "backups"],
        ["junk", "offer", "1", "3"],
    ],
)
def test_junk_commands_on_a_missing_database_are_refused_and_create_none(tmp_path, missing, capsys, argv):
    assert main(tmp_path, missing, *argv) == 4
    assert "no database" in capsys.readouterr().err
    assert not created(missing), "the junk commands build no database"


@budget(load="db", seconds=5)  # a build from no database
def test_junk_restore_creates_and_builds_a_database_that_is_not_there(tmp_path, missing):
    folder = backup.backup(site_cfg(tmp_path / "a"), tmp_path / "backups")
    assert main(tmp_path, missing, "junk", "restore", str(folder)) == 0
    assert pg.built(missing), "restore creates and builds the database it restores into"


@budget(load="db")
def test_junk_restore_while_a_part_runs_exits_3(tmp_path):
    cfg = site_cfg(tmp_path)
    folder = backup.backup(cfg, tmp_path / "backups")
    with running(cfg, "process"):
        assert main(tmp_path, cfg, "junk", "restore", str(folder)) == 3, "restore holds the idle lock exclusive"


@budget(load="db")
def test_a_builder_whose_role_cannot_create_the_database_exits_4(tmp_path, missing, monkeypatch, capsys):
    real = db.open_connection

    class NoCreate:
        """The maintenance connection of a role without the right to create a database."""

        def __init__(self, conn):
            self.conn = conn

        def execute(self, statement, *params):
            if isinstance(statement, sql.Composable):
                msg = "permission denied to create database"
                raise psycopg.errors.InsufficientPrivilege(msg)
            return self.conn.execute(statement, *params)

        def close(self):
            self.conn.close()

    def opened(cfg, dbname=None):
        conn = real(cfg, dbname)
        return NoCreate(conn) if dbname == db.MAINTENANCE_DATABASE else conn

    monkeypatch.setattr(db, "open_connection", opened)
    assert main(tmp_path, missing, "state", "adopt", "--yes") == 4
    err = capsys.readouterr().err
    assert missing["database"]["name"] in err, "named on stderr"
    assert "permission denied to create database" in err, "named on stderr"


@budget(load="db", seconds=5)
def test_a_connection_the_server_ends_mid_run_exits_1_with_its_traceback(tmp_path, monkeypatch):
    cfg = adopted(tmp_path, logging={**base_cfg()["logging"], "dir": str(tmp_path / "logs")})

    def ended_mid_run(cfg, conn, *, scheduled=False, series_ids=None, chapter_ids=None):
        assert not scheduled
        assert series_ids is None
        assert chapter_ids is None
        with closing(db.connect(cfg)) as server:
            server.execute("SELECT pg_terminate_backend(%s, 5000)", (conn.info.backend_pid,))
        conn.execute("SELECT 1")

    monkeypatch.setattr(process, "run", ended_mid_run)
    assert main(tmp_path, cfg, "process") == 1
    text = (config.abs_path(cfg["logging"]["dir"]) / "process.log").read_text(encoding="utf-8")
    assert text.count("Traceback") == 1, "logged with its traceback, once"
    assert "process: failed" in text, "logged with its traceback, once"
    assert "OperationalError" in text or "AdminShutdown" in text, (
        "the backend termination error is logged, not a wrapper mismatch"
    )


@budget(load="db")
def test_process_stops_at_start_on_a_paired_term_that_is_no_keyword(tmp_path, capsys):
    cfg = adopted(tmp_path)
    cfg = {**cfg, "junk": {**cfg["junk"], "paired": [*cfg["junk"]["paired"], "nonsense"]}}
    assert main(tmp_path, cfg, "process") == 4
    err = capsys.readouterr().err
    assert "junk word lists" in err, "the check and the stray term are named"
    assert "['nonsense']" in err, "the check and the stray term are named"


@budget(load="db")
@pytest.mark.parametrize("argv", [["status"], ["retry", "1"]])
def test_database_from_a_newer_version_exits_4(tmp_path, capsys, argv):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute("INSERT INTO schema_step (name, applied_at) VALUES ('9999_newer', 'x')")
    assert main(tmp_path, cfg, *argv) == 4
    assert "9999_newer" in capsys.readouterr().err


@budget(load="db")
def test_state_reset_on_a_bad_folder_layout_exits_4_and_deletes_nothing(tmp_path):
    cfg = adopted(tmp_path)
    kept = [download(cfg, "Alpha", "ch1"), config.abs_path(cfg["paths"]["library"]) / "Alpha" / "ch0.cbz"]
    kept[1].parent.mkdir(parents=True)
    kept[1].write_bytes(b"published")
    with closing(db.connect(cfg)) as conn:
        add_chapter(conn, add_series(conn, "Alpha"), "c1", "junk", number=1)
    share = config.abs_path(cfg["paths"]["staging"]).parent
    shutil.move(preflight.owner_file(cfg), share / preflight.OWNER_FILE)
    bad = {**cfg, "paths": {**cfg["paths"], "staging": str(share)}}  # the share root holds downloads and library
    assert main(tmp_path, bad, "state", "reset", "--yes") == 4
    assert all(p.exists() for p in kept), "a reset refused by preflight deletes nothing"
    assert rows(cfg, "SELECT count(*) FROM chapter") == [(1,)]


def steps_with(tmp_path, monkeypatch, name):
    """Provide the program's schema steps plus an empty step `name`."""
    folder = tmp_path / "schema"
    shutil.copytree(db.SCHEMA, folder)
    (folder / f"{name}.sql").write_text("SELECT 1;", encoding="utf-8")
    monkeypatch.setattr(db, "SCHEMA", folder)


@budget(load="db")
def test_status_on_a_database_lacking_a_step_exits_4(tmp_path, monkeypatch, capsys):
    cfg = adopted(tmp_path)
    steps_with(tmp_path, monkeypatch, "0002_newer")
    assert main(tmp_path, cfg, "status") == 4
    assert "not applied yet: 0002_newer" in capsys.readouterr().err


@budget(load="db")
@pytest.mark.parametrize(
    "argv",
    [
        ["junk", "list"],
        ["junk", "show", "1"],
        ["junk", "rows"],
        ["junk", "rows", "1"],
    ],
)
def test_read_only_junk_commands_on_a_database_lacking_a_step_exit_4(tmp_path, monkeypatch, capsys, argv):
    cfg = adopted(tmp_path)
    monkeypatch.delenv("MANGA_JUNK_REVIEW_ID", raising=False)
    steps_with(tmp_path, monkeypatch, "0002_newer")
    assert main(tmp_path, cfg, *argv) == 4
    assert "not applied yet: 0002_newer" in capsys.readouterr().err
    with closing(db.open_database(cfg, builds=False)) as conn:
        assert conn.execute("SELECT 1 FROM schema_step WHERE name = '0002_newer'").fetchall() == []


@budget(load="db")
def test_part_on_a_database_from_a_newer_version_exits_4(tmp_path, capsys):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute("INSERT INTO schema_step (name, applied_at) VALUES ('9999_newer', 'x')")
    assert main(tmp_path, cfg, "intake") == 4
    assert "does not have: 9999_newer" in capsys.readouterr().err


@budget(load="db")
def test_part_without_its_downloads_folder_exits_4(tmp_path, capsys):
    cfg = adopted(tmp_path)
    shutil.rmtree(config.abs_path(cfg["paths"]["downloads"]))
    assert main(tmp_path, cfg, "intake") == 4
    assert "share folders: paths.downloads" in capsys.readouterr().err


@budget(load="db")
def test_status_sections_come_from_1_snapshot(tmp_path, monkeypatch):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as writer:
        series = add_series(writer, "Alpha")
        with closing(db.read_only(cfg)) as conn:
            read, reads = conn.execute, []

            def execute(query, *params):
                """Run the report's query; a part writes through another connection after its first read."""
                cursor = read(query, *params)
                text = query.as_string(conn) if isinstance(query, sql.Composable) else query
                if text.lstrip().upper().startswith("SELECT"):
                    reads.append(text)
                    if len(reads) == 1:
                        cursor = list(cursor)
                        add_chapter(writer, series, "c1", "junk", status="needs_human", last_error="x", number=1)
                        return _Rows(cursor)
                return cursor

            monkeypatch.setattr(conn, "execute", execute)
            lines = status.report(conn, base_cfg()["workflow"]["attempt_limit"])
        assert len(reads) > 1, "the report read through execute, so the part's write fell between its reads"
        assert one(writer, "SELECT count(*) FROM chapter WHERE identity = 'c1'") == 1, "the part wrote mid-report"
    entries = [line for line in lines if line.startswith("  ")]
    assert entries, "a chapter written mid-report shows in no section"
    assert all(line == "  none" for line in entries), "a chapter written mid-report shows in no section"


class _Rows(list):
    def fetchall(self):
        return list(self)

    def fetchone(self):
        return self[0] if self else None


@budget(load="db")
def test_series_set_id_none_stores_a_human_none(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha", origin="kavita")
    assert main(tmp_path, cfg, "series", "set-id", str(sid), "anilist", "--none") == 0, "the command succeeds"
    assert rows(cfg, "SELECT source, origin, source_id FROM series_source_id WHERE series_id = %s", sid) == [
        ("anilist", "human", "none")
    ], "a human none is stored for the source"


# --- retry on a lost staged file


@budget(load="db")
def test_retry_at_comicinfo_with_missing_staged_file_sends_chapter_back_to_convert(tmp_path):
    """A needs_human chapter at comicinfo with missing staged file goes back to convert with staged columns cleared."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        cid = add_chapter(
            conn,
            sid,
            '["", null, "", "1", ""]',
            "comicinfo",
            status="needs_human",
            attempts=3,
            last_error="FileNotFoundError: missing staged",
            staged_path="staging/gone-1-1.cbz",
            staged_size=1234,
            convert_result='{"outcome": "avif"}',
            output_pages='[{"index": 0}]',
            number=1,
        )
    assert main(tmp_path, cfg, "retry", str(cid)) == 0
    got = rows(
        cfg,
        "SELECT stage, status, attempts, staged_path, staged_size, convert_result, output_pages"
        " FROM chapter WHERE id = %s",
        cid,
    )
    assert got == [("convert", "ready", 0, None, None, None, None)], (
        "missing staged file at comicinfo rewinds to convert and clears staged columns"
    )


@budget(load="db")
def test_retry_at_publish_with_missing_staged_file_sends_chapter_back_to_convert(tmp_path):
    """A needs_human download at publish with missing staged file and no published file rewinds to convert."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        cid = add_chapter(
            conn,
            sid,
            '["", null, "", "1", ""]',
            "publish",
            status="needs_human",
            attempts=3,
            last_error="FileNotFoundError: missing staged",
            staged_path="staging/gone-1-1.cbz",
            staged_size=1234,
            convert_result='{"outcome": "avif"}',
            output_pages='[{"index": 0}]',
            library_path="library/Alpha/Ch.1.cbz",
            comicinfo_series="Alpha",
            comicinfo_volume="1",
            comicinfo_number="1",
            comicinfo_title="Chapter 1",
            comicinfo_date="2026-01-01",
            naming_kind="main",
            naming_volume_source="filename",
            number=1,
        )
    assert main(tmp_path, cfg, "retry", str(cid)) == 0
    got = rows(
        cfg,
        "SELECT stage, status, attempts, staged_path, staged_size, convert_result, output_pages,"
        " library_path, comicinfo_series, comicinfo_volume, comicinfo_number, comicinfo_title,"
        " comicinfo_date, naming_kind, naming_volume_source FROM chapter WHERE id = %s",
        cid,
    )
    assert got == [("convert", "ready", 0, None, None, None, None, None, None, None, None, None, None, None, None)], (
        "missing staged file at publish rewinds to convert and clears staged and comicinfo columns"
    )


@budget(load="db")
@pytest.mark.parametrize("stage", ["comicinfo", "publish"])
def test_retry_at_comicinfo_or_publish_with_present_staged_file_stays_at_stage(tmp_path, stage):
    """When the staged file is present on disk, retry keeps the chapter at comicinfo or publish."""
    cfg = adopted(tmp_path)
    staged_file = config.abs_path(cfg["paths"]["staging"]) / "present-1-1.cbz"
    staged_file.write_bytes(b"zip-bytes")
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        cid = add_chapter(
            conn,
            sid,
            '["", null, "", "1", ""]',
            stage,
            status="needs_human",
            attempts=3,
            last_error="transient error",
            staged_path="staging/present-1-1.cbz",
            staged_size=9,
            convert_result='{"outcome": "avif"}',
            output_pages='[{"index": 0}]',
            number=1,
        )
    assert main(tmp_path, cfg, "retry", str(cid)) == 0
    got = rows(cfg, "SELECT stage, status, attempts, staged_path FROM chapter WHERE id = %s", cid)
    assert got == [(stage, "ready", 0, "staging/present-1-1.cbz")], "present staged file stays at its stage on retry"


@budget(load="db")
@pytest.mark.parametrize("reason_case", ["queued-replace", "junk-chapter-replace", "new-file-published"])
def test_retry_at_publish_with_lost_staged_file_refused_when_publish_already_happened(tmp_path, capsys, reason_case):
    """Retry at publish with lost staged file is refused when its published_file row shows it published."""
    cfg = adopted(tmp_path)
    staged_rel = "staging/gone-1-1.cbz"
    lib_rel = "library/Alpha/Ch.1.cbz"
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        pf_id = None
        if reason_case in ("queued-replace", "junk-chapter-replace"):
            with db.transaction(conn):
                pf_id = one(
                    conn,
                    """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                    VALUES (%s, %s, '["", null, "", "1", ""]', 'confirmed', 'library') RETURNING id""",
                    (lib_rel, sid),
                )
        cid = add_chapter(
            conn,
            sid,
            '["", null, "", "1", ""]',
            "publish",
            status="needs_human",
            attempts=3,
            last_error="staged missing",
            staged_path=staged_rel,
            staged_size=9,
            convert_result='{"outcome": "avif"}',
            library_path=lib_rel,
            published_file_id=pf_id,
            number=1,
        )
        with db.transaction(conn):
            if reason_case == "queued-replace":
                conn.execute(
                    "UPDATE published_file SET pending_path = %s, pending_staged = %s, pending_step = 0 WHERE id = %s",
                    (lib_rel, staged_rel, pf_id),
                )
            elif reason_case == "junk-chapter-replace":
                did = one(
                    conn,
                    """INSERT INTO dossier (series_key, chapter_id, content_digest, decided_at, rounds, units,
                        proposals, natures, resolutions, segment_version, ocr_version, document)
                    VALUES ('S', %s, 'd', '2026-01-01T00:00:00Z', 1, 0, 0, '{}', '{}', 1, 'v', '{"version":1,"ops":[]}')
                    RETURNING id""",
                    (cid,),
                )
                conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (did, pf_id))
            elif reason_case == "new-file-published":
                did = one(
                    conn,
                    """INSERT INTO dossier (series_key, chapter_id, content_digest, decided_at, rounds, units,
                        proposals, natures, resolutions, segment_version, ocr_version, document)
                    VALUES ('S', %s, 'd', '2026-01-01T00:00:00Z', 1, 0, 0, '{}', '{}', 1, 'v', '{"version":1,"ops":[]}')
                    RETURNING id""",
                    (cid,),
                )
                conn.execute(
                    """INSERT INTO published_file (library_path, series_id, identity, state, origin, junk_dossier)
                    VALUES (%s, %s, '["", null, "", "1", ""]', 'unconfirmed', 'pipeline', %s)""",
                    (lib_rel, sid, did),
                )
    before = rows(cfg, "SELECT stage, status, staged_path FROM chapter WHERE id = %s", cid)
    assert main(tmp_path, cfg, "retry", str(cid)) == 2, f"{reason_case}: must refuse when publish already happened"
    assert "already" in capsys.readouterr().err
    assert rows(cfg, "SELECT stage, status, staged_path FROM chapter WHERE id = %s", cid) == before, (
        "refused retry leaves chapter untouched"
    )


@budget(load="db")
@pytest.mark.parametrize("folder_case", ["target-already-renamed", "relocated-folder"])
def test_retry_at_publish_with_lost_staged_file_stays_ready_when_target_already_placed(tmp_path, folder_case):
    """When staged is gone and target is placed at staged_size with no file row yet, retry stays ready at publish."""
    cfg = adopted(tmp_path)
    staged_rel = "staging/gone-1-1.cbz"
    lib_rel = "library/Alpha/Ch.1.cbz"
    folder = "library/Alpha Moved" if folder_case == "relocated-folder" else "library/Alpha"
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET folder = %s WHERE id = %s", (folder, sid))
        cid = add_chapter(
            conn,
            sid,
            '["", null, "", "1", ""]',
            "publish",
            status="needs_human",
            attempts=3,
            last_error="crash after rename",
            staged_path=staged_rel,
            staged_size=9,
            convert_result='{"outcome": "avif"}',
            library_path=lib_rel,
            number=1,
        )
    target = config.to_local(cfg, f"{folder}/Ch.1.cbz")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"123456789")
    assert main(tmp_path, cfg, "retry", str(cid)) == 0, f"{folder_case}: must stay ready so publish finishes recording"
    assert rows(cfg, "SELECT stage, status, attempts, staged_path FROM chapter WHERE id = %s", cid) == [
        ("publish", "ready", 0, staged_rel)
    ], "staged_path is preserved so stages/publish.py can recover and record the placed library file"


@budget(load="db")
def test_retry_at_comicinfo_with_empty_staging_mount_lacking_owner_file_is_refused(tmp_path, capsys):
    """When paths.staging exists as an empty directory lacking .pipeline-owner, retry refuses without rewinding."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        cid = add_chapter(
            conn,
            sid,
            '["", null, "", "1", ""]',
            "comicinfo",
            status="needs_human",
            attempts=3,
            staged_path="staging/x-1-1.cbz",
            staged_size=10,
            number=1,
        )
    preflight.owner_file(cfg).unlink()
    assert config.abs_path(cfg["paths"]["staging"]).is_dir(), "empty mount point still exists"
    assert main(tmp_path, cfg, "retry", str(cid)) == 2
    assert "not mounted" in capsys.readouterr().err
    assert rows(cfg, "SELECT stage, status FROM chapter WHERE id = %s", cid) == [("comicinfo", "needs_human")]


@budget(load="db")
def test_retry_lost_staged_same_size_metadata_rewrite_rewinds_without_false_refusal(tmp_path):
    """Equal-size same-path metadata rewrite (even with unrelated indexed_since) rewinds to comicinfo."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            pf_id = one(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin, size, indexed_since)
                VALUES ('library/Alpha/Ch.1.cbz', %s, '["", null, "", "1", ""]', 'confirmed', 'pipeline', 99,
                    '2026-01-01T00:00:00+00:00')
                RETURNING id""",
                (sid,),
            )
            cid = one(
                conn,
                """INSERT INTO chapter (series_id, kind, identity, stage, status, attempts, published_file_id,
                    staged_path, staged_size, library_path, comicinfo_series, comicinfo_number,
                    discovered_at, updated_at)
                VALUES (%s, 'rewrite', '["", null, "", "1", ""]', 'publish', 'needs_human', 3, %s,
                    'staging/gone-rw.cbz', 99, 'library/Alpha/Ch.1.cbz', 'Alpha', '1', 't', 't')
                RETURNING id""",
                (sid, pf_id),
            )
    assert main(tmp_path, cfg, "retry", str(cid)) == 0
    assert rows(cfg, "SELECT stage, status, staged_path FROM chapter WHERE id = %s", cid) == [
        ("comicinfo", "ready", None)
    ], "equal-size same-path metadata rewrite with lost staged file is rewound, not falsely refused"


@budget(load="db")
def test_retry_at_publish_with_windows_unusable_library_path_refuses_cleanly(tmp_path, monkeypatch, capsys):
    """On Windows, a lost-staged chapter at publish whose library_path is unusable here refuses instead of rewinding."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET folder = 'library/Alpha?' WHERE id = %s", (sid,))
        cid = add_chapter(
            conn,
            sid,
            '["", null, "", "1", ""]',
            "publish",
            status="needs_human",
            attempts=3,
            staged_path="staging/gone-1-1.cbz",
            staged_size=99,
            library_path="library/Alpha?/Ch.1.cbz",
            number=1,
        )
    monkeypatch.setattr(workflow, "_is_windows", lambda: True)
    assert main(tmp_path, cfg, "retry", str(cid)) == 2
    assert "cannot verify" in capsys.readouterr().err
    assert rows(cfg, "SELECT stage, status FROM chapter WHERE id = %s", cid) == [("publish", "needs_human")]


@budget(load="db")
def test_retry_series_rewinds_lost_staged_chapter_and_clears_series(tmp_path):
    """`retry --series` rewinds a needs_human chapter with a lost staged file and marks the series ok."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha", status="needs_human")
        cid = add_chapter(
            conn,
            sid,
            '["", null, "", "1", ""]',
            "comicinfo",
            status="needs_human",
            attempts=3,
            staged_path="staging/gone-1-1.cbz",
            staged_size=100,
            convert_result='{"outcome": "avif"}',
            number=1,
        )
    assert main(tmp_path, cfg, "retry", "--series", str(sid)) == 0
    assert rows(cfg, "SELECT status FROM series WHERE id = %s", sid) == [("ok",)]
    assert rows(cfg, "SELECT stage, status, staged_path, convert_result FROM chapter WHERE id = %s", cid) == [
        ("convert", "ready", None, None)
    ]


@budget(load="db")
def test_retry_series_refuses_atomically_when_one_chapter_was_already_published(tmp_path, capsys):
    """`retry --series` refuses atomically when any chapter's lost staged file was already published."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha", status="needs_human")
        other = add_chapter(conn, sid, '["", null, "", "1", ""]', "junk", status="needs_human", attempts=3, number=1)
        published = add_chapter(
            conn,
            sid,
            '["", null, "", "2", ""]',
            "publish",
            status="needs_human",
            attempts=3,
            staged_path="staging/gone-2-1.cbz",
            staged_size=9,
            library_path="library/Alpha/Ch.2.cbz",
            number=2,
        )
        with db.transaction(conn):
            did = one(
                conn,
                """INSERT INTO dossier (series_key, chapter_id, content_digest, decided_at, rounds, units,
                    proposals, natures, resolutions, segment_version, ocr_version, document)
                VALUES ('S', %s, 'd', '2026-01-01T00:00:00Z', 1, 0, 0, '{}', '{}', 1, 'v', '{"version":1,"ops":[]}')
                RETURNING id""",
                (published,),
            )
            conn.execute(
                """INSERT INTO published_file (library_path, series_id, identity, state, origin, junk_dossier)
                VALUES ('library/Alpha/Ch.2.cbz', %s, '["", null, "", "2", ""]', 'unconfirmed', 'pipeline', %s)""",
                (sid, did),
            )
    assert main(tmp_path, cfg, "retry", "--series", str(sid)) == 2
    assert "already" in capsys.readouterr().err
    assert rows(cfg, "SELECT status FROM series WHERE id = %s", sid) == [("needs_human",)], "series untouched"
    assert rows(cfg, "SELECT id, stage, status FROM chapter ORDER BY id") == [
        (other, "junk", "needs_human"),
        (published, "publish", "needs_human"),
    ], "refusal rolls back atomically; no sibling chapter is changed"


@budget(load="db")
@pytest.mark.parametrize(
    ("stage", "convert_result", "want_stage"),
    [
        ("comicinfo", '{"cover": null, "cover_state": "none"}', "convert"),
        ("publish", None, "comicinfo"),
    ],
    ids=["cover-rewrite-to-convert", "metadata-rewrite-to-comicinfo"],
)
def test_retry_lost_staged_rewrite_keeps_its_naming_columns(tmp_path, stage, convert_result, want_stage):
    """A rewrite chapter with missing staged file rewinds to convert (if converted) or comicinfo, keeping naming."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            pf_id = one(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES ('library/Alpha/Ch.1.cbz', %s, '["", null, "", "1", ""]', 'confirmed', 'pipeline')
                RETURNING id""",
                (sid,),
            )
            cid = one(
                conn,
                """INSERT INTO chapter (series_id, kind, identity, stage, status, attempts, published_file_id,
                    staged_path, staged_size, convert_result, library_path, comicinfo_series, comicinfo_number,
                    discovered_at, updated_at)
                VALUES (%s, 'rewrite', '["", null, "", "1", ""]', %s, 'needs_human', 3, %s,
                    'staging/gone-rw.cbz', 99, %s, 'library/Alpha/Vol.1 Ch.1.cbz', 'Alpha', '1', 't', 't')
                RETURNING id""",
                (sid, stage, pf_id, convert_result),
            )
    assert main(tmp_path, cfg, "retry", str(cid)) == 0
    got = rows(
        cfg,
        "SELECT stage, status, attempts, staged_path, staged_size, convert_result, library_path, comicinfo_series"
        " FROM chapter WHERE id = %s",
        cid,
    )
    assert got == [(want_stage, "ready", 0, None, None, None, "library/Alpha/Vol.1 Ch.1.cbz", "Alpha")], (
        "rewrite keeps pre-populated library_path and comicinfo columns while clearing staged columns"
    )


@budget(load="db")
@pytest.mark.parametrize("mutation", ["staged_path", "series_folder"])
def test_retry_refuses_when_staged_row_changes_between_disk_check_and_transaction(tmp_path, monkeypatch, mutation):
    """If staged_path or series_folder changes after the pre-tx disk check, retry refuses without modifying the row."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET folder = 'library/Alpha' WHERE id = %s", (sid,))
        cid = add_chapter(
            conn,
            sid,
            '["", null, "", "1", ""]',
            "publish",
            status="needs_human",
            attempts=3,
            staged_path="staging/gone-1-1.cbz",
            staged_size=9,
            library_path="library/Alpha/Ch.1.cbz",
            number=1,
        )
        real_to_local = config.to_local
        mutated = False

        def to_local_then_mutate(check_cfg, stored):
            nonlocal mutated
            result = real_to_local(check_cfg, stored)
            if not mutated and stored == "staging/gone-1-1.cbz":
                mutated = True
                with closing(db.connect(cfg)) as other, db.transaction(other):
                    if mutation == "staged_path":
                        other.execute("UPDATE chapter SET staged_path = 'staging/new-1-1.cbz' WHERE id = %s", (cid,))
                    else:
                        other.execute("UPDATE series SET folder = 'library/Alpha Moved' WHERE id = %s", (sid,))
            return result

        monkeypatch.setattr(config, "to_local", to_local_then_mutate)
        with pytest.raises(workflow.Refused, match="changed during retry; run retry again"):
            workflow.retry_chapter(cfg, conn, cid)
    assert rows(cfg, "SELECT stage, status FROM chapter WHERE id = %s", cid) == [("publish", "needs_human")], (
        "staleness guard refuses before modifying the chapter"
    )
