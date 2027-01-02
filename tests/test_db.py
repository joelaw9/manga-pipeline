"""db and the test harness's databases (SPEC "State", "Config", "Tests").

The login and its settings, schema steps applied once each in name order, an unknown step refused, the write lock,
read_only's 1 snapshot, rows that read as sqlite3.Row does (SPEC "State", "Config"); and the test harness's databases
(SPEC "Tests").
"""

import json
import logging
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import psycopg
import pytest
import yaml

from manga_pipeline import cli, config, db, rewrite, workflow

from tests import base_cfg, pg
from tests.builders import add_chapter, add_series, one, present, site_cfg
from tests.timing import budget

SHIPPED = db.SCHEMA
SHIPPED_STEPS = sorted(p.stem for p in SHIPPED.glob("*.sql"))
BADGES = {"badge_keys": [], "badges": [], "badge_skipped": []}  # what steps 0111 and 0112 give every stored scan
BUILD = 3.0  # budget of a test that builds a database from no schema (8 steps), in its body or its teardown


def db_cfg(tmp_path, *, built=True):
    return pg.cfg_for(pg.current().database(tmp_path.resolve(), built))


def steps_folder(tmp_path, *extra):
    """Write a schema folder holding the shipped steps plus extra (name, sql) steps."""
    folder = tmp_path / "schema"
    shutil.copytree(SHIPPED, folder, dirs_exist_ok=True)
    for name, sql in extra:
        (folder / f"{name}.sql").write_text(sql, encoding="utf-8")
    return folder


def step_names(conn):
    return [row[0] for row in conn.execute("SELECT name FROM schema_step ORDER BY name")]


def tables(conn):
    return {row[0] for row in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}


@budget(load="db")
def test_new_database_has_every_table_and_an_id(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        want = {"schema_step", "meta", "series", "chapter", "page", "handled_chapter", "published_file"}
        assert want <= tables(conn), "step 0001 builds the skeleton's tables"
        assert set(db.WORKFLOW_TABLES) <= tables(conn), "state reset empties tables that exist"
        identity = db.database_id(conn)
        assert len(identity) == 32, "the id is 32 hex characters"
        assert set(identity) <= set("0123456789abcdef"), "the id is 32 hex characters"
        assert not db.in_transaction(conn), "no transaction is left open after connect"


@budget(load="db")
def test_chapter_and_published_file_are_indexed_by_series(tmp_path):
    """The per-series lookups (claim, naming comparison, validation) read through an index on series_id."""
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        found = {row[0] for row in conn.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")}
        assert {"chapter_series", "published_file_series"} <= found, "step 0071 indexes both tables by series_id"


@budget(load="db")
def test_settings_are_in_effect(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        assert conn.autocommit, "every write goes in an explicit transaction()"
        encoding, collate, ctype = present(
            conn.execute(
                "SELECT pg_encoding_to_char(encoding), datcollate, datctype FROM pg_database WHERE datname = %s",
                (conn.info.dbname,),
            ).fetchone()
        )
        assert (encoding, collate, ctype) == ("UTF8", "C", "C"), "UTF-8 with bytewise text order"
        isolation = one(conn, "SHOW default_transaction_isolation")
        assert isolation == "read committed", "a write transaction sees what committed before its write lock"
        assert "default_transaction_isolation" in conn.info.options, "set by the connection, not left to the server"


@budget(load="db")
def test_a_database_that_opens_at_once_needs_no_login_to_postgres(tmp_path, monkeypatch):
    cfg = db_cfg(tmp_path)
    real, logins = psycopg.Connection.connect.__func__, []

    def spy(cls, *args, **kwargs):
        logins.append(kwargs["dbname"])
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(psycopg.Connection, "connect", classmethod(spy))
    db.connect(cfg).close()
    db.open_database(cfg, builds=False).close()
    assert logins, "the spy sees every login"
    assert db.MAINTENANCE_DATABASE not in logins, f"only the configured database is logged in to: {logins}"


@budget(load="db")
def test_a_password_file_named_in_the_environment_is_not_read(tmp_path, monkeypatch, capfd):
    passfile = tmp_path / "pgpass"
    passfile.write_text("*:*:*:*:from-the-file\n", encoding="utf-8")
    passfile.chmod(0o600)  # libpq on POSIX ignores a password file others can read
    monkeypatch.setenv("PGPASSFILE", str(passfile))
    cfg = db_cfg(tmp_path)
    cfg["database"]["password"] = None  # libpq looks for a password file only when the login has no password
    with closing(db.connect(cfg)) as conn:
        used = {o.keyword: o.val for o in conn.pgconn.info}[b"passfile"]
        password = conn.info.password
    assert used == db.NO_PASSWORD_FILE.encode(), "the login names its own password file, not PGPASSFILE"
    assert not password, "no password is read from a file: the login's password is database.password alone"
    assert not Path(db.NO_PASSWORD_FILE).exists(), "the password file the login names cannot exist"
    # libpq writes to stderr itself; on Linux it warns of a password file that exists but is not a plain file
    assert "password file" not in capfd.readouterr().err, "the login logs no password-file warning"


@budget(load="db")
def test_text_orders_bytewise(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        with db.transaction(conn):
            db.executemany(conn, "INSERT INTO meta (key, value) VALUES (%s, 'x')", [("a",), ("B",), ("_",), ("é",)])
        keys = [r[0] for r in conn.execute("SELECT key FROM meta WHERE key <> 'database_id' ORDER BY key")]
    assert keys == ["B", "_", "a", "é"], "text compares by its UTF-8 bytes, as in SQLite"


@budget(load="db")
def test_reopen_keeps_data_and_id(tmp_path):
    cfg = db_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        first_id = db.database_id(conn)
        with db.transaction(conn):
            conn.execute("INSERT INTO meta (key, value) VALUES ('probe', 'kept')")
    with closing(db.connect(cfg)) as conn:
        assert db.database_id(conn) == first_id, "re-opening must not rebuild the database"
        assert one(conn, "SELECT value FROM meta WHERE key = 'probe'") == "kept"
        assert step_names(conn) == SHIPPED_STEPS


@budget(load="db")
def test_transaction_rolls_back_when_the_block_raises(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:

        def failing_block():
            with db.transaction(conn):
                conn.execute("INSERT INTO meta (key, value) VALUES ('probe', 'x')")
                msg = "stage failed"
                raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match="stage failed"):
            failing_block()
        assert conn.execute("SELECT 1 FROM meta WHERE key = 'probe'").fetchone() is None
        assert not db.in_transaction(conn)


@budget(load="db")
def test_a_transaction_inside_a_transaction_is_refused(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn, db.transaction(conn):
        assert db.in_transaction(conn)
        with pytest.raises(RuntimeError, match="already open"), db.transaction(conn):
            pass


@budget(load="db")
def test_a_row_that_must_exist_and_does_not_is_an_error_naming_the_query(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        assert db.one_row(conn, "SELECT count(*) FROM series")[0] == 0, "an aggregate always has its row"
        with pytest.raises(db.MissingRowError, match="FROM series WHERE id"):
            db.one_row(conn, "SELECT * FROM series WHERE id = %s", (1,))


@budget(1.5, load="db")
def test_2_write_transactions_never_overlap(tmp_path):
    cfg = db_cfg(tmp_path)
    spans = []

    def writer():
        with closing(db.connect(cfg)) as conn, db.transaction(conn):
            start = time.perf_counter()
            time.sleep(0.2)
            spans.append((start, time.perf_counter()))

    threads = [threading.Thread(target=writer) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    (_, end1), (start2, _) = sorted(spans)
    assert start2 >= end1, "the write lock makes the 2nd write transaction wait for the 1st to end"


@budget(BUILD, load="db")
def test_2_runs_opening_a_new_database_at_once_apply_each_step_once(tmp_path):
    cfg = db_cfg(tmp_path, built=False)
    errors = []

    def opener():
        try:
            db.connect(cfg).close()
        except Exception as e:  # noqa: BLE001  # reported by the assert below
            errors.append(e)

    threads = [threading.Thread(target=opener) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"both opens succeed: {errors}"
    with closing(db.connect(cfg)) as conn:
        assert step_names(conn) == SHIPPED_STEPS, "each step applied and recorded once"
        assert one(conn, "SELECT count(*) FROM meta WHERE key = 'database_id'") == 1


@budget(BUILD, load="db")
@pytest.mark.parametrize(("first", "second"), [("9998_a", "9999_b"), ("9999_b", "9998_a")])
def test_steps_from_2_branches_both_apply_whatever_merges_first(tmp_path, monkeypatch, first, second):
    cfg = db_cfg(tmp_path)
    sql = {"9998_a": "CREATE TABLE a (x BIGINT);", "9999_b": "CREATE TABLE b (x BIGINT);"}
    monkeypatch.setattr(db, "SCHEMA", steps_folder(tmp_path, (first, sql[first])))
    db.connect(cfg).close()
    monkeypatch.setattr(db, "SCHEMA", steps_folder(tmp_path, (second, sql[second])))
    with closing(db.connect(cfg)) as conn:
        assert step_names(conn) == [*SHIPPED_STEPS, "9998_a", "9999_b"]
        conn.execute("SELECT x FROM a UNION ALL SELECT x FROM b")


@budget(BUILD, load="db")
def test_database_with_an_unknown_step_is_refused(tmp_path, monkeypatch):
    cfg = db_cfg(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", steps_folder(tmp_path, ("0099_newer", "CREATE TABLE n (x BIGINT);")))
        db.connect(cfg).close()
    with pytest.raises(db.SchemaError, match="does not have: 0099_newer"):
        db.connect(cfg)


@budget(BUILD, load="db")
def test_failed_step_leaves_no_trace(tmp_path, monkeypatch):
    cfg = db_cfg(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", steps_folder(tmp_path, ("0099_bad", "CREATE TABLE ok (x BIGINT); NOT SQL;")))
        with pytest.raises(psycopg.errors.SyntaxError):
            db.connect(cfg)
    with closing(db.connect(cfg)) as conn:
        assert step_names(conn) == SHIPPED_STEPS
        assert "ok" not in tables(conn)


@budget(load="db")
def test_read_only_reads_and_never_writes(tmp_path):
    with closing(db.read_only(db_cfg(tmp_path))) as conn:
        assert len(db.database_id(conn)) == 32
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            conn.execute("INSERT INTO meta (key, value) VALUES ('probe', 'x')")


@budget(load="db")
def test_read_only_reads_1_snapshot_while_another_connection_commits(tmp_path):
    cfg = db_cfg(tmp_path)
    with closing(db.connect(cfg)) as writer, closing(db.read_only(cfg)) as reader:
        with reader.transaction():
            before = one(reader, "SELECT count(*) FROM meta")
            with db.transaction(writer):
                writer.execute("INSERT INTO meta (key, value) VALUES ('probe', 'x')")
            assert one(reader, "SELECT count(*) FROM meta") == before, "1 transaction, 1 snapshot"
        assert one(reader, "SELECT count(*) FROM meta") == before + 1


@budget(BUILD, load="db")
def test_read_only_refuses_a_database_with_other_steps_or_none(tmp_path, monkeypatch):
    cfg = db_cfg(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", steps_folder(tmp_path, ("0099_newer", "CREATE TABLE n (x BIGINT);")))
        with pytest.raises(db.SchemaError, match="not applied yet: 0099_newer"):
            db.read_only(cfg)
    with pytest.raises(db.SchemaError, match="holds no schema record"):
        db.read_only(db_cfg(tmp_path / "empty", built=False))


@budget(load="db")
def test_a_missing_database_is_no_database_and_nothing_creates_it_but_connect():
    cfg = pg.cfg_for(f"{pg.PREFIX}missing_{secrets.token_hex(4)}")
    with pytest.raises(db.NoDatabaseError, match="no database"):
        db.read_only(cfg)
    with pytest.raises(db.NoDatabaseError):
        db.peek_id(cfg)
    assert not pg.built(cfg), "a database that does not exist is not built"
    with pytest.raises(db.NoDatabaseError):
        db.peek_id(cfg)  # built() created nothing


@budget(BUILD, load="db")
def test_an_empty_database_is_built_once_connected(tmp_path):
    cfg = db_cfg(tmp_path, built=False)
    assert not pg.built(cfg), "a database holding no schema record is not built"
    db.connect(cfg).close()
    assert pg.built(cfg)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"host": ""}, "database.host must be a non-empty string"),
        ({"name": None}, "database.name must be a non-empty string"),
        ({"port": 0}, "database.port must be a whole number from 1 to 65535"),
        ({"port": 65536}, "database.port must be a whole number from 1 to 65535"),
        ({"password": 5}, "database.password must be null or a non-empty string"),
        ({"password": ""}, "database.password must be null or a non-empty string"),
    ],
)
@budget(load="pure")
def test_bad_database_settings_are_config_errors(change, error):
    cfg: config.Config = {**base_cfg(), "database": base_cfg()["database"] | change}
    with pytest.raises(config.ConfigError, match=error):
        db.connect(cfg)


@budget(load="db")
def test_a_refused_login_cannot_connect_and_never_shows_the_password():
    login: config.DatabaseConfig = {
        **base_cfg()["database"],
        "user": "mp_test_no_such_role",  # a role the test server does not have
        "password": "wrong-secret",
    }
    cfg: config.Config = {**base_cfg(), "database": login}
    with pytest.raises(db.CannotConnectError) as e:
        db.connect(cfg)
    assert "localhost:5432" in str(e.value)
    assert "mp_test_no_such_role" in str(e.value)
    assert "wrong-secret" not in str(e.value), "the message never holds the password"


@budget(load="db")
def test_a_socket_folder_needs_no_password():
    cfg: config.Config = {
        **base_cfg(),
        "database": {**base_cfg()["database"], "host": "/nowhere", "password": None},
    }
    with pytest.raises(db.CannotConnectError, match="/nowhere"):  # not a config error: the login is tried
        db.connect(cfg)


# Rows: every sqlite3.Row behaviour the code relies on (SPEC "State"), compared with sqlite3.Row itself.


@pytest.fixture
def rows(tmp_path):
    query = """SELECT 1 AS a, 'x' AS "B", 3 AS a"""
    lite = sqlite3.connect(":memory:")
    lite.row_factory = sqlite3.Row
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        yield conn.execute(query).fetchone(), lite.execute(query).fetchone()
    lite.close()


@budget(load="db")
def test_a_row_reads_by_position_and_name_as_sqlite3_row_does(rows):
    row, lite = rows
    for key in (0, 1, 2, -1, -3, "a", "A", "b", "B", slice(0, 2), slice(None, None, -1)):
        assert row[key] == lite[key], f"row[{key!r}]"
    assert row["a"] == 1, "a repeated name reads its first column"
    with pytest.raises(IndexError):
        row["missing"]
    with pytest.raises(IndexError):
        row[3]


@budget(load="db")
def test_a_row_is_a_sequence_with_keys_as_sqlite3_row_is(rows):
    row, lite = rows
    assert tuple(row) == tuple(lite)
    assert list(row) == list(lite)
    assert len(row) == len(lite)
    assert row.keys() == lite.keys()
    a, b, c = row
    assert (a, b, c) == (1, "x", 3), "a row unpacks to its values"
    assert list(zip(["p", "q", "r"], row, strict=True)) == [("p", 1), ("q", "x"), ("r", 3)]
    assert bool(row), "a row with columns is true"


@budget(load="db")
def test_rows_build_a_dict_as_sqlite3_rows_do(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        pairs = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        row = present(conn.execute("SELECT key, value FROM meta").fetchone())
    assert set(pairs) == {"database_id"}, "dict(rows) of 2-column rows maps the 1st column to the 2nd"
    assert dict(row) == {"key": "database_id", "value": row["value"]}, "dict(row) maps names to values"


@budget(load="db")
def test_rows_are_equal_as_sqlite3_rows_are(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        one, same = (conn.execute("SELECT 1 AS a, 2 AS b").fetchone() for _ in range(2))
        renamed = conn.execute("SELECT 1 AS a, 2 AS c").fetchone()
    assert one == same, "same columns and values: equal"
    assert hash(one) == hash(same), "same columns and values: equal"
    assert one != renamed, "other column names: not equal"
    assert one != (1, 2), "a row is not equal to a tuple"


# The test harness (SPEC "Tests").


@budget(load="db")
def test_2_databases_of_1_test_have_different_ids(tmp_path):
    with closing(db.connect(db_cfg(tmp_path / "lxc"))) as lxc, closing(db.connect(db_cfg(tmp_path / "win"))) as win:
        assert lxc.info.dbname != win.info.dbname
        assert db.database_id(lxc) != db.database_id(win)
        assert db_cfg(tmp_path / "lxc")["database"]["name"] == lxc.info.dbname, "1 folder, 1 database"


def _fill(cfg):
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            conn.execute("INSERT INTO series (name, origin) VALUES ('Alpha', 'new')")
            conn.execute(
                "INSERT INTO chapter (series_id, kind, identity, stage, status, discovered_at, updated_at)"
                " VALUES (1, 'download', 'c1', 'discover', 'ready', 't', 't')"
            )
        return db.database_id(conn)


@budget(1.0, load="db")
def test_a_reset_database_equals_a_new_one(tmp_path):
    cfg = db_cfg(tmp_path)
    old_id = _fill(cfg)
    pg.current().end_test()  # what the test's teardown does
    with closing(db.connect(cfg)) as conn:
        assert one(conn, "SELECT count(*) FROM series") == 0, "every table is emptied"
        assert step_names(conn) == SHIPPED_STEPS, "the schema record is kept"
        assert db.database_id(conn) != old_id, "a reset database has a new id"
        conn.execute("INSERT INTO series (name, origin) VALUES ('Beta', 'new')")
        assert one(conn, "SELECT id FROM series") == 1, "identities start at 1 again"


@budget(BUILD, load="db")
def test_a_database_left_with_a_fake_step_or_table_is_rebuilt(tmp_path, monkeypatch):
    cfg = db_cfg(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", steps_folder(tmp_path, ("0099_fake", "CREATE TABLE fake (x BIGINT);")))
        db.connect(cfg).close()
    pg.current().end_test()
    cfg = db_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        assert step_names(conn) == SHIPPED_STEPS
        assert "fake" not in tables(conn)
        conn.execute("CREATE TABLE stray (x BIGINT)")
    pg.current().end_test()
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        assert "stray" not in tables(conn), "a table no build makes is gone after the reset"


@budget(pg.LEAK_GRACE_S + 1.0, load="db")  # it waits out the grace a closed connection gets
def test_a_leaked_connection_fails_the_reset_and_is_ended(tmp_path):
    cfg = db_cfg(tmp_path)
    leaked = db.connect(cfg)
    with pytest.raises(pg.LeakedConnectionError, match=cfg["database"]["name"]):
        pg.current().end_test()
    with pytest.raises(psycopg.OperationalError):
        leaked.execute("SELECT 1")
    leaked.close()


POOL_BUDGET = 10.0  # a pool of its own: CREATE DATABASE and a build per database, slower while 32 workers run


@pytest.fixture
def own_pool():
    """Provide a pool name and lock space of the test's own: it races no worker and leaves nothing in the run's pool."""
    pool, space = f"{pg.PREFIX}pooltest_{secrets.token_hex(4)}_", secrets.randbits(30)
    yield pool, space
    pg.drop_pool(pool)


@budget(POOL_BUDGET, load="db")
def test_a_held_pool_database_is_not_taken_by_another_process(own_pool):
    pool, space = own_pool
    first = pg.Process(pool, space, take=1)
    second = pg.Process(pool, space, take=1)
    try:
        assert first.slots != second.slots, "a database a live process holds goes to no other"
    finally:
        first.close()
        second.close()


@budget(POOL_BUDGET, load="db")
def test_a_database_left_dirty_by_a_dead_process_is_made_right_by_the_next(own_pool):
    pool, space = own_pool
    dead = pg.Process(pool, space, take=1)
    name = dead.slots[0]
    old_id = _fill(pg.cfg_for(name))
    with closing(pg.connect(name)) as conn:
        conn.execute("CREATE TABLE stray (x BIGINT)")
    dead.close()  # dies: its lock is freed, its database stays as it left it
    nxt = pg.Process(pool, space, take=1)
    try:
        assert nxt.slots == [name], "the freed database is taken again"
        with closing(db.connect(pg.cfg_for(name))) as conn:
            assert "stray" not in tables(conn), "rebuilt"
            assert step_names(conn) == SHIPPED_STEPS, "rebuilt"
            assert one(conn, "SELECT count(*) FROM series") == 0
            assert db.database_id(conn) != old_id
    finally:
        nxt.close()


@budget(POOL_BUDGET, load="db")
def test_a_database_with_rows_is_emptied_when_taken_and_stays_after_its_process_ends(own_pool):
    pool, space = own_pool
    first = pg.Process(pool, space, take=1)
    name = first.slots[0]
    _fill(pg.cfg_for(name))
    first.close()
    second = pg.Process(pool, space, take=1)
    try:
        with closing(db.connect(pg.cfg_for(name))) as conn:
            assert one(conn, "SELECT count(*) FROM chapter") == 0, "emptied when taken"
        with closing(pg.connect(db.MAINTENANCE_DATABASE)) as conn:
            assert conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
    finally:
        second.close()


@budget(POOL_BUDGET, load="db")
def test_a_database_built_from_other_step_files_is_rebuilt_when_taken(own_pool):
    pool, space = own_pool
    first = pg.Process(pool, space, take=1)
    name = first.slots[0]
    with closing(pg.connect(name)) as conn:
        pg.set_print(first.owner, name, "other step files:" + pg.relations(conn))
        conn.execute("INSERT INTO meta (key, value) VALUES ('marker', 'from the other branch')")
    first.close()
    second = pg.Process(pool, space, take=1)
    try:
        with closing(pg.connect(name)) as conn:
            assert conn.execute("SELECT 1 FROM meta WHERE key = 'marker'").fetchone() is None
        assert pg.print_of(second.owner, name).startswith(pg.STEPS_PRINT), "rebuilt from these step files"
    finally:
        second.close()


@budget(POOL_BUDGET, load="db")
def test_a_database_whose_reset_failed_is_rebuilt_by_its_next_taker(own_pool, tmp_path, monkeypatch):
    pool, space = own_pool
    first = pg.Process(pool, space, take=1)
    try:
        name = first.database(tmp_path, built=True)
        _fill(pg.cfg_for(name))
        real = pg.Process.reset

        def failing(self, db_name, rebuild):
            if db_name == name:
                msg = "this reset fails"
                raise RuntimeError(msg)
            return real(self, db_name, rebuild)

        with monkeypatch.context() as m:
            m.setattr(pg.Process, "reset", failing)
            with pytest.raises(RuntimeError, match="this reset fails"):
                first.end_test()
        assert first.slots != [name], "the failed database is retired: its slot takes another"
        assert not pg.print_of(first.owner, name), "its fingerprint is cleared: the next taker rebuilds it"
    finally:
        first.close()
    second = pg.Process(pool, space, take=1)
    try:
        assert second.slots == [name], "the freed database is taken again"
        assert pg.print_of(second.owner, name).startswith(pg.STEPS_PRINT), "rebuilt from these step files"
        with closing(db.connect(pg.cfg_for(name))) as conn:
            assert one(conn, "SELECT count(*) FROM series") == 0
    finally:
        second.close()


@budget(POOL_BUDGET, load="db")
def test_pool_databases_that_cannot_be_made_right_stop_the_run_after_max_failed_takes(own_pool, monkeypatch):
    pool, space = own_pool
    real, owners = pg.connect, []

    def connect(dbname):
        conn = real(dbname)
        owners.append(conn)
        return conn

    def failing(self, name, rebuild):
        del self, name, rebuild  # Process._reset's parameters, rebuild passed by keyword
        msg = "this reset fails"
        raise RuntimeError(msg)

    monkeypatch.setattr(pg, "connect", connect)
    monkeypatch.setattr(pg.Process, "reset", failing)
    try:
        with pytest.raises(RuntimeError, match=f"{pg.MAX_FAILED_TAKES} pool databases in a row"):
            pg.Process(pool, space, take=1)
    finally:
        for conn in owners:
            conn.close()
    with closing(real(db.MAINTENANCE_DATABASE)) as conn:
        made = one(conn, "SELECT count(*) FROM pg_database WHERE starts_with(datname, %s)", (pool,))
    assert made == pg.MAX_FAILED_TAKES, "it stops at the limit instead of trying every database"


# The offline rule for the database is the server's (SPEC "Tests"): only the test role logs in.


def _cli_status(tmp_path, cfg):
    path = tmp_path / "config.yaml"
    if cfg is not None:
        path.write_text(yaml.safe_dump(config.only_machine(cfg)), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "manga_pipeline.cli", "--config", str(path), "status"],
        cwd=config.ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


@budget(load="subprocess")
def test_a_cli_run_with_no_config_reaches_no_database(tmp_path):
    done = _cli_status(tmp_path, None)
    assert done.returncode == 2, "no config: a config error before any login"
    assert "config" in done.stderr, "no config: a config error before any login"


@budget(load="subprocess")
@pytest.mark.parametrize(
    "login",
    [
        {"host": "localhost", "port": 5432, "name": "manga_pipeline", "user": "root", "password": "not-a-test-secret"},
        {"host": "/var/run/postgresql", "port": 5432, "name": "manga_pipeline", "user": "root", "password": None},
    ],
)
def test_a_cli_run_with_a_production_config_fails_to_log_in(tmp_path, login):
    done = _cli_status(tmp_path, {**base_cfg(), "database": login})
    assert done.returncode == 4, f"the server refuses the pipeline's own login to tests: {done.stderr}"
    assert "cannot use the database server" in done.stderr
    assert "not-a-test-secret" not in done.stderr


@budget(load="db")
def test_a_bad_database_setting_exits_2_and_a_refused_login_exits_4(tmp_path, capsys):
    base = config.only_machine(base_cfg())

    def status(login):
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({**base, "database": {**base["database"], **login}}))
        return cli.main(["--config", str(path), "status"])

    with pytest.raises(SystemExit) as exit_:
        status({"port": 0})
    assert exit_.value.code == 2, "a bad database setting is a config error"
    assert "database.port" in capsys.readouterr().err
    assert status({"user": "mp_test_no_such_role", "password": "wrong-secret"}) == 4, "a refused login exits 4"
    err = capsys.readouterr().err
    assert "cannot use the database server localhost:5432" in err
    assert "wrong-secret" not in err


@budget(load="db")
def test_a_wait_on_the_write_lock_longer_than_lock_timeout_raises(tmp_path, monkeypatch):
    cfg = db_cfg(tmp_path)
    monkeypatch.setattr(db, "LOCK_TIMEOUT", "200ms")  # the shipped 30 s, shortened for the test
    with (
        closing(db.connect(cfg)) as holder,
        closing(db.connect(cfg)) as waiter,
        db.transaction(holder),
        pytest.raises(psycopg.errors.LockNotAvailable),
        db.transaction(waiter),
    ):
        pass


@budget(load="db")
def test_a_failed_reset_still_resets_the_tests_other_databases(tmp_path, monkeypatch):
    first, second = db_cfg(tmp_path / "a"), db_cfg(tmp_path / "b")
    _fill(second)
    real = pg.Process.reset

    def failing(self, name, rebuild):
        if name == first["database"]["name"]:
            msg = "this reset fails"
            raise RuntimeError(msg)
        return real(self, name, rebuild)

    with monkeypatch.context() as m:
        m.setattr(pg.Process, "reset", failing)
        with pytest.raises(RuntimeError, match="this reset fails"):
            pg.current().end_test()
    with closing(db.connect(second)) as conn:
        assert one(conn, "SELECT count(*) FROM series") == 0, "the other database is emptied too"


# ---------------------------------------------------------------- step 0061: a download's number


@budget(load="db")
def test_a_download_past_discover_has_its_number_by_commit(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        series = add_series(conn, "S")
        found = add_chapter(conn, series, '["", null, "", "5", ""]')  # at discover: no number yet
        with db.transaction(conn):  # as workflow finishes discover: the stage moves, then its record writes the number
            conn.execute("UPDATE chapter SET stage = 'validate' WHERE id = %s", (found,))
            conn.execute("UPDATE chapter SET number = 5 WHERE id = %s", (found,))
        broken = add_chapter(conn, series, '["", null, "", "6", ""]')
        with (
            pytest.raises(
                psycopg.errors.CheckViolation, match=f"chapter {broken}: a download past discover has no number"
            ),
            db.transaction(conn),
        ):
            conn.execute("UPDATE chapter SET stage = 'validate' WHERE id = %s", (broken,))  # a record that wrote none
        assert one(conn, "SELECT stage FROM chapter WHERE id = %s", (broken,)) == "discover", (
            "the transaction is undone"
        )


def built_to_0060(tmp_path, monkeypatch, chapters):
    """Return the config of a database built with the steps before 0061, holding chapters [(identity, stage)]."""
    older = tmp_path / "schema"
    older.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0061":
            shutil.copy(step, older)
    cfg = db_cfg(tmp_path, built=False)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", older)
        with closing(db.connect(cfg)) as conn, db.transaction(conn):
            conn.execute("INSERT INTO series (name, origin) VALUES ('S', 'new')")
            for identity, stage in chapters:
                conn.execute(
                    """INSERT INTO chapter (series_id, kind, identity, stage, status, discovered_at, updated_at)
                    VALUES (1, 'download', %s, %s, 'ready', 't', 't')""",
                    (identity, stage),
                )
    return cfg


@budget(BUILD, load="db")
def test_step_0061_fills_each_downloads_number_past_discover_from_its_identity(tmp_path, monkeypatch):
    cfg = built_to_0060(
        tmp_path, monkeypatch, [('["", null, "", "12.5", ""]', "junk"), ('["", null, "", "7", ""]', "discover")]
    )
    with closing(db.connect(cfg)) as conn:
        numbers = [tuple(r) for r in conn.execute("SELECT stage, number FROM chapter ORDER BY id")]
    assert numbers == [("junk", 12.5), ("discover", None)], (
        "the identity's number past discover; discover writes its own"
    )


@budget(BUILD, load="db")
def test_step_0061_refuses_a_download_past_discover_whose_identity_has_no_number(tmp_path, monkeypatch):
    cfg = built_to_0060(tmp_path, monkeypatch, [('["", null, "", null, "notice"]', "validate")])
    with pytest.raises(db.SchemaError, match="step 0061_chapter_number: 1 download"):
        db.connect(cfg).close()


def built_to_0079(tmp_path, monkeypatch, rows):
    """Return the config of a database built with the steps before 0080, holding series_conversion rows.

    rows: [(origin, layout, page_aspect JSON text or None)], 1 series each.
    """
    older = tmp_path / "schema"
    older.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0080":
            shutil.copy(step, older)
    cfg = db_cfg(tmp_path, built=False)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", older)
        with closing(db.connect(cfg)) as conn, db.transaction(conn):
            for n, (origin, layout, aspect) in enumerate(rows, 1):
                conn.execute("INSERT INTO series (name, origin) VALUES (%s, 'new')", (f"S{n}",))
                conn.execute(
                    "INSERT INTO series_conversion (series_id, layout, page_aspect, origin) VALUES (%s, %s, %s, %s)",
                    (n, layout, aspect, origin),
                )
    return cfg


@budget(BUILD, load="db")
def test_step_0080_marks_a_records_page_aspect_and_a_computed_one(tmp_path, monkeypatch):
    rows = [("record", "pages", "[1.5]"), ("computed", "pages", "[1.42]"), ("record", "strip", None)]
    cfg = built_to_0079(tmp_path, monkeypatch, rows)
    with closing(db.connect(cfg)) as conn:
        marks = [r[0] for r in conn.execute("SELECT aspect_origin FROM series_conversion ORDER BY series_id")]
    assert marks == ["record", "computed", None], (
        "by the layout's origin, where it is the aspect's too; none with no aspect"
    )


@budget(BUILD, load="db")
def test_step_0081_gives_stored_split_scans_and_every_edit_their_null_page_count(tmp_path, monkeypatch):
    older = tmp_path / "schema"
    older.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0081":
            shutil.copy(step, older)
    cfg = db_cfg(tmp_path, built=False)
    scans = ['{"layout": "pages", "split": true, "marks": []}', '{"layout": "pages", "split": false, "content": []}']
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", older)
        with closing(db.connect(cfg)) as conn, db.transaction(conn):
            conn.execute("INSERT INTO series (name, origin) VALUES ('S', 'new')")
            for n, scan in enumerate(scans, 1):
                conn.execute(
                    """INSERT INTO chapter (series_id, kind, identity, number, stage, status, discovered_at, updated_at)
                    VALUES (1, 'download', %s, %s, 'junk', 'ready', 't', 't')""",
                    (f'["", null, "", "{n}", ""]', n),
                )
                conn.execute(
                    """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at)
                    VALUES (%s, 1, 'd', %s, 't')""",
                    (n, scan),
                )
                conn.execute("INSERT INTO chapter_edit (chapter_id, edit) VALUES (%s, '{\"split\": false}')", (n,))
    pre_0118 = tmp_path / "pre_0118"
    pre_0118.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0118":
            shutil.copy(step, pre_0118)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", pre_0118)
        with closing(db.connect(cfg)) as conn:
            got = [json.loads(r[0]) for r in conn.execute("SELECT scan FROM junk_scan ORDER BY chapter_id")]
            edits = [json.loads(r[0]) for r in conn.execute("SELECT edit FROM chapter_edit ORDER BY chapter_id")]
    assert got == [
        {"layout": "pages", "split": True, "marks": [], "pages": None, **BADGES},
        {**json.loads(scans[1]), **BADGES},
    ], "a split scan gains its null page count (a stitched chapter's); any other scan is unchanged"
    assert edits == [{"split": False, "split_pages": None}] * 2, "every edit gains its null"


@budget(BUILD, load="db")
def test_step_0091_gives_kept_unsplit_page_scans_no_halved_pairs_and_leaves_junk_scans(tmp_path, monkeypatch):
    older = tmp_path / "schema"
    older.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0091":
            shutil.copy(step, older)
    cfg = db_cfg(tmp_path, built=False)
    scans = [
        '{"layout": "pages", "split": false, "marks": []}',
        '{"layout": "pages", "split": true, "pages": null, "marks": []}',
        '{"layout": "strip", "marks": []}',
    ]
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", older)
        with closing(db.connect(cfg)) as conn, db.transaction(conn):
            conn.execute("INSERT INTO series (name, origin) VALUES ('S', 'new')")
            for n, scan in enumerate(scans, 1):
                conn.execute(
                    """INSERT INTO chapter (series_id, kind, identity, number, stage, status, discovered_at, updated_at)
                    VALUES (1, 'download', %s, %s, 'junk', 'ready', 't', 't')""",
                    (f'["", null, "", "{n}", ""]', n),
                )
                conn.execute(
                    """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at)
                    VALUES (%s, 1, 'd', %s, 't')""",
                    (n, scan),
                )
                conn.execute("INSERT INTO chapter_edit (chapter_id, edit, scan) VALUES (%s, '{}', %s)", (n, scan))
            conn.execute(
                """INSERT INTO chapter (series_id, kind, identity, number, stage, status, discovered_at, updated_at)
                VALUES (1, 'download', '["", null, "", "4", ""]', 4, 'junk', 'ready', 't', 't')"""
            )
            conn.execute("INSERT INTO chapter_edit (chapter_id, edit) VALUES (4, '{}')")
    pre_0118 = tmp_path / "pre_0118"
    pre_0118.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0118":
            shutil.copy(step, pre_0118)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", pre_0118)
        with closing(db.connect(cfg)) as conn:
            kept = [r[0] for r in conn.execute("SELECT scan FROM chapter_edit ORDER BY chapter_id")]
            live = [json.loads(r[0]) for r in conn.execute("SELECT scan FROM junk_scan ORDER BY chapter_id")]
    assert [None if k is None else json.loads(k) for k in kept] == [
        {**json.loads(scans[0]), "halves": [], **BADGES},
        {**json.loads(scans[1]), **BADGES},
        {**json.loads(scans[2]), "short": [], **BADGES},
        None,
    ], "a kept unsplit page scan gains no halved pairs (a strip one no short blocks: 0092); split, absent unchanged"
    assert live == [{**json.loads(s), **BADGES} for s in scans], (
        "junk_scan rows are left as they are (0111 and 0112 aside)"
    )


@budget(BUILD, load="db")
def test_step_0092_gives_kept_strip_scans_no_short_blocks_and_leaves_junk_scans(tmp_path, monkeypatch):
    older = tmp_path / "schema"
    older.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0092":
            shutil.copy(step, older)
    cfg = db_cfg(tmp_path, built=False)
    scans = ['{"layout": "strip", "marks": []}', '{"layout": "pages", "split": false, "halves": [], "marks": []}']
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", older)
        with closing(db.connect(cfg)) as conn, db.transaction(conn):
            conn.execute("INSERT INTO series (name, origin) VALUES ('S', 'new')")
            for n, scan in enumerate(scans, 1):
                conn.execute(
                    """INSERT INTO chapter (series_id, kind, identity, number, stage, status, discovered_at, updated_at)
                    VALUES (1, 'download', %s, %s, 'junk', 'ready', 't', 't')""",
                    (f'["", null, "", "{n}", ""]', n),
                )
                conn.execute(
                    """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at)
                    VALUES (%s, 1, 'd', %s, 't')""",
                    (n, scan),
                )
                conn.execute("INSERT INTO chapter_edit (chapter_id, edit, scan) VALUES (%s, '{}', %s)", (n, scan))
    pre_0118 = tmp_path / "pre_0118"
    pre_0118.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0118":
            shutil.copy(step, pre_0118)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", pre_0118)
        with closing(db.connect(cfg)) as conn:
            kept = [json.loads(r[0]) for r in conn.execute("SELECT scan FROM chapter_edit ORDER BY chapter_id")]
            live = [json.loads(r[0]) for r in conn.execute("SELECT scan FROM junk_scan ORDER BY chapter_id")]
    assert kept == [{**json.loads(scans[0]), "short": [], **BADGES}, {**json.loads(scans[1]), **BADGES}], (
        "a kept strip scan gains no short blocks; a page scan is unchanged"
    )
    assert live == [{**json.loads(s), **BADGES} for s in scans], (
        "junk_scan rows are left as they are (0111 and 0112 aside)"
    )


@budget(BUILD, load="db")
def test_step_0112_gives_every_stored_scan_no_skipped_shapes_and_its_badge_matches_flat_false(tmp_path, monkeypatch):
    older = tmp_path / "schema"
    older.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0112":
            shutil.copy(step, older)
    cfg = db_cfg(tmp_path, built=False)
    match = {"id": "b", "page": 0, "tight": [1, 1, 5, 5], "box": [0, 0, 8, 8], "fill": [0, 0, 0], "ring_frac": 1}
    scans = [
        json.dumps({"layout": "strip", "marks": [], "badge_keys": ["b"], "badges": [match, {**match, "page": 1}]}),
        json.dumps({"layout": "pages", "split": True, "marks": [], "badge_keys": [], "badges": []}),
    ]
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", older)
        with closing(db.connect(cfg)) as conn, db.transaction(conn):
            conn.execute("INSERT INTO series (name, origin) VALUES ('S', 'new')")
            for n, scan in enumerate(scans, 1):
                conn.execute(
                    """INSERT INTO chapter (series_id, kind, identity, number, stage, status, discovered_at, updated_at)
                    VALUES (1, 'download', %s, %s, 'junk', 'ready', 't', 't')""",
                    (f'["", null, "", "{n}", ""]', n),
                )
                conn.execute(
                    """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at)
                    VALUES (%s, 1, 'd', %s, 't')""",
                    (n, scan),
                )
                conn.execute("INSERT INTO chapter_edit (chapter_id, edit, scan) VALUES (%s, '{}', %s)", (n, scan))
    pre_0118 = tmp_path / "pre_0118"
    pre_0118.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0118":
            shutil.copy(step, pre_0118)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", pre_0118)
        with closing(db.connect(cfg)) as conn:
            kept = [json.loads(r[0]) for r in conn.execute("SELECT scan FROM chapter_edit ORDER BY chapter_id")]
            live = [json.loads(r[0]) for r in conn.execute("SELECT scan FROM junk_scan ORDER BY chapter_id")]
    want = [json.loads(s) for s in scans]
    want[0]["badges"] = [{**match, "flat": False}, {**match, "page": 1, "flat": False}]
    want = [{**w, "badge_skipped": []} for w in want]
    assert live == want, "a live scan gains no skipped shapes, and each badge match flat false, in order"
    assert kept == want, "so does a kept scan"


@budget(BUILD, load="db")
def test_step_0106_adds_to_a_kept_scan_the_keys_its_own_done_wrote(tmp_path, monkeypatch):
    older = tmp_path / "schema"
    older.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0106":
            shutil.copy(step, older)
    cfg = db_cfg(tmp_path, built=False)
    scan = '{"layout": "strip", "marks": []}'
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", older)
        with closing(db.connect(cfg)) as conn:
            with db.transaction(conn):
                conn.execute(
                    "INSERT INTO series (name, origin, folder) VALUES ('S', 'new', 'lib/S'), ('T', 'new', 'lib/T')"
                )
                for n in (1, 2):
                    conn.execute(
                        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, discovered_at,
                            updated_at) VALUES (1, 'download', %s, %s, 'convert', 'ready', 't', 't')""",
                        (f'["", null, "", "{n}", ""]', n),
                    )
            ((s, t),) = conn.execute("SELECT min(rules_key), max(rules_key) FROM series").fetchall()
            with db.transaction(conn):  # another chapter's Done, earlier: a key chapter 1's decide was given
                conn.execute("INSERT INTO junk_watermark VALUES (%s, 'given')", (s,))
            with db.transaction(conn):  # chapter 1's Done: the key it found, and its edit row
                conn.execute("INSERT INTO junk_watermark VALUES (%s, 'found'), (%s, 'other series')", (s, t))
                conn.execute(
                    """INSERT INTO chapter_edit (chapter_id, edit, scan, scan_watermarks, scan_at)
                    VALUES (1, '{}', %s, '["given"]', 't')""",
                    (scan,),
                )
            with db.transaction(conn):  # chapter 2's Done, then a key learned later
                conn.execute(
                    """INSERT INTO chapter_edit (chapter_id, edit, scan, scan_watermarks, scan_at)
                    VALUES (2, '{}', %s, '["given"]', 't')""",
                    (scan,),
                )
            with db.transaction(conn):
                conn.execute("INSERT INTO junk_watermark VALUES (%s, 'later')", (s,))
    pre_0118 = tmp_path / "pre_0118"
    pre_0118.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0118":
            shutil.copy(step, pre_0118)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", pre_0118)
        with closing(db.connect(cfg)) as conn:
            got = [r[0] for r in conn.execute("SELECT scan_watermarks FROM chapter_edit ORDER BY chapter_id")]
            with db.transaction(conn):  # its record gone: applied again
                conn.execute("DELETE FROM schema_step WHERE name = '0106_scan_watermarks_own'")
            db.apply_steps(conn)
            again = [r[0] for r in conn.execute("SELECT scan_watermarks FROM chapter_edit ORDER BY chapter_id")]
    assert got == [["found", "given"], ["given"]], (
        "a key its own Done wrote is added; another series' key and a key learned later are left out"
    )
    assert again == got, "applied again: no duplicate key"


@budget(BUILD, load="db")
def test_step_0080_refuses_an_override_layout_holding_a_page_aspect(tmp_path, monkeypatch):
    rows = [("record", "pages", "[1.5]"), ("override", "pages", "[1.5]"), ("override", "strip", None)]
    cfg = built_to_0079(tmp_path, monkeypatch, rows)
    with pytest.raises(db.SchemaError, match=r"step 0080_aspect_origin: series 2 hold a page aspect under an override"):
        db.connect(cfg).close()


@budget(load="pure")
def test_row_reads_as_a_query_row():
    row = db.row(id=4, key="k")
    assert (row["id"], row["KEY"], row[1], row.keys()) == (4, "k", "k", ["id", "key"]), "by name, any case, or position"


@budget(load="db")
def test_require_transaction_refuses_autocommit_and_allows_open_transaction(tmp_path):
    """require_transaction raises RuntimeError naming caller outside a transaction and passes inside one."""
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        with pytest.raises(RuntimeError, match=r"my_writer runs inside the caller's transaction"):
            db.require_transaction(conn, "my_writer")
        with db.transaction(conn):
            db.require_transaction(conn, "my_writer")


@budget(load="db")
def test_open_connection_sets_keepalives_and_idle_in_transaction_timeout(tmp_path, monkeypatch):
    """open_connection configures libpq TCP keepalives and a 5-minute idle_in_transaction_session_timeout."""
    cfg = db_cfg(tmp_path)
    real, seen = psycopg.Connection.connect.__func__, []

    def spy(cls, *args, **kwargs):
        seen.append(kwargs)
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(psycopg.Connection, "connect", classmethod(spy))
    with closing(db.open_connection(cfg)) as conn:
        idle_timeout = one(conn, "SHOW idle_in_transaction_session_timeout")
    assert len(seen) == 1
    assert {
        k: seen[0].get(k) for k in ("keepalives", "keepalives_idle", "keepalives_interval", "keepalives_count")
    } == {
        "keepalives": 1,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 3,
    }
    assert f"idle_in_transaction_session_timeout={db.IDLE_IN_TRANSACTION_TIMEOUT}" in seen[0]["options"]
    assert f"tcp_keepalives_idle={db.KEEPALIVES_IDLE_S}" in seen[0]["options"]
    assert f"tcp_keepalives_interval={db.KEEPALIVES_INTERVAL_S}" in seen[0]["options"]
    assert f"tcp_keepalives_count={db.KEEPALIVES_COUNT}" in seen[0]["options"]
    assert idle_timeout == "5min"


def _columns(conn, table):
    return {
        r[0]
        for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = %s",
            (table,),
        )
    }


@budget(load="db")
def test_step_0088_fresh_build_omits_dropped_columns(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        assert "parse_fields" not in _columns(conn, "published_file")
        assert "drop_cover" not in _columns(conn, "chapter")


@budget(BUILD, load="db")
def test_step_0088_upgrade_strips_parse_fields_and_settle_succeeds(tmp_path, monkeypatch):
    older = tmp_path / "schema"
    older.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0088":
            shutil.copy(step, older)
    cfg = db_cfg(tmp_path, built=False)
    pending_copy = {
        "values": {
            "series_id": 1,
            "identity": '["", null, "", "1", ""]',
            "source": "s",
            "size": 10,
            "median_page_width": 800,
            "strip_length": None,
            "page_phashes": None,
            "pages_in": 4,
            "bpp": 0.5,
            "junk": 0.0,
            "pages_out": None,
            "parse_fields": None,
            "comicinfo_series": "S",
            "comicinfo_volume": None,
            "comicinfo_number": "1",
            "comicinfo_title": None,
            "comicinfo_date": None,
            "origin": "pipeline",
            "source_name": "Ch.1",
            "kind": "main",
            "volume_source": "none",
            "cover_state": "none",
            "junk_chapter": 1,
        },
        "digest": "d",
        "original": None,
    }
    previous_values = {"before": {"parse_fields": None, "size": 5}, "after": {}}
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", older)
        with closing(db.connect(cfg)) as conn, db.transaction(conn):
            conn.execute("INSERT INTO series (name, origin) VALUES ('S', 'new')")
            conn.execute(
                """INSERT INTO published_file (
                    series_id, identity, library_path, state, size, origin, kind, cover_state, volume_source,
                    comicinfo_series, comicinfo_number,
                    pending_staged, pending_path, pending_size, pending_cover, pending_volume_source,
                    pending_step, pending_copy, previous_values
                ) VALUES (
                    1, '["", null, "", "1", ""]', 'library/S/Ch.1.cbz', 'confirmed', 5, 'pipeline', 'main', 'none',
                    'none', 'S', '1',
                    'staging/s.cbz', 'library/S/Ch.1.cbz', 10, 'none', 'none',
                    %s, %s::jsonb, %s::jsonb
                )""",
                (rewrite.STEP_OLD_REMOVED, json.dumps(pending_copy), json.dumps(previous_values)),
            )
    with closing(db.connect(cfg)) as conn:
        assert "parse_fields" not in _columns(conn, "published_file")
        assert "drop_cover" not in _columns(conn, "chapter")
        row = db.one_row(conn, "SELECT * FROM published_file WHERE id = 1")
        assert "parse_fields" not in row["pending_copy"]["values"]
        assert "parse_fields" not in row["previous_values"]["before"]
        rewrite.finish(workflow.context(cfg, conn, "export"), row)
        settled = db.one_row(conn, "SELECT size, pending_copy FROM published_file WHERE id = 1")
        assert (settled["size"], settled["pending_copy"]) == (10, None)


@budget(load="db")
def test_chapter_published_file_index_exists(tmp_path):
    """Schema step 0090 creates chapter_published_file index on chapter(published_file_id, id DESC)."""
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        rows = conn.execute(
            "SELECT indexdef FROM pg_indexes WHERE tablename = 'chapter' AND indexname = 'chapter_published_file'"
        ).fetchall()
    assert len(rows) == 1
    assert "published_file_id" in rows[0][0]
    assert "id DESC" in rows[0][0]


@budget(load="db")
def test_a_read_only_snapshot_reads_1_snapshot_and_is_closed_after(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, name="Alpha")
        with db.read_only_snapshot(cfg) as snap:
            before = one(snap, "SELECT count(*) FROM chapter WHERE series_id = %s", (sid,))
            add_chapter(conn, sid, '["",null,null,1,""]')
            after = one(snap, "SELECT count(*) FROM chapter WHERE series_id = %s", (sid,))
    assert before == after == 0, "a write committed meanwhile is not seen: 1 snapshot"
    assert snap.closed, "the connection is closed at the end"


@budget(BUILD, load="db")
def test_step_0101_fills_each_stored_page_counts_reshape_from_its_junk_chapters_conversion(tmp_path, monkeypatch):
    """A row, a queued copy and a stored version get their junk chapter's reshape.

    0 where its conversion rendered nothing; NULL where no page count is stored or its junk chapter is not known
    (compared as served).
    """
    older = tmp_path / "schema"
    older.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0101":
            shutil.copy(step, older)
    cfg = db_cfg(tmp_path, built=False)
    joined = {"pages_in": 8, "junk_chapter": 1}  # a version of chapter 1: 8 images, 4 joined slivers
    bulk = {"pages_in": None, "junk_chapter": None}  # a version measured from the library: no page count stored
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", older)
        with closing(db.connect(cfg)) as conn, db.transaction(conn):
            conn.execute("INSERT INTO series (name, origin) VALUES ('S', 'new')")
            for result in ({"reshape": {"kind": "rejoin", "pages_in": 8, "pages_out": 4}}, {"reshape": None}):
                conn.execute(
                    """INSERT INTO chapter (series_id, kind, identity, number, stage, status, convert_result,
                        discovered_at, updated_at)
                    VALUES (1, 'download', '["", null, "", "1", ""]', 1, 'confirm', 'done', %s, 't', 't')""",
                    (json.dumps(result),),
                )
            for n, (pages_in, chapter, before) in enumerate(
                ((8, 1, joined), (3, 2, joined), (5, None, joined), (None, None, bulk)), 1
            ):
                conn.execute(
                    """INSERT INTO published_file (series_id, identity, library_path, state, origin, kind,
                        cover_state, volume_source, comicinfo_series, comicinfo_number, pages_in, junk_chapter,
                        previous_values)
                    VALUES (1, '["", null, "", "1", ""]', %s, 'confirmed', 'pipeline', 'main', 'none', 'none', 'S',
                        '1', %s, %s, %s::jsonb)""",
                    (f"library/S/Ch.{n}.cbz", pages_in, chapter, json.dumps({"before": before, "after": {}})),
                )
            conn.execute(  # file 4 with a better copy of chapter 1 queued
                """UPDATE published_file SET pending_staged = 'staging/s.cbz', pending_path = library_path,
                    pending_size = 10, pending_cover = 'none', pending_volume_source = 'none', pending_step = %s,
                    pending_copy = %s::jsonb WHERE id = 4""",
                (rewrite.STEP_OLD_REMOVED, json.dumps({"values": joined, "digest": "d", "original": None})),
            )
    with closing(db.connect(cfg)) as conn:
        rows = [tuple(r) for r in conn.execute("SELECT pages_in, reshaped FROM published_file ORDER BY id")]
        versions = [
            r[0] for r in conn.execute("SELECT previous_values #> '{before,reshaped}' FROM published_file ORDER BY id")
        ]
        queued = one(conn, "SELECT pending_copy #> '{values,reshaped}' FROM published_file WHERE id = 4")
    assert rows == [(8, 4), (3, 0), (5, None), (None, None)], (
        "SPEC 'Library copies': how many fewer pages its conversion made, recorded beside its page count"
    )
    assert versions == [4, 4, 4, None], "a stored version gets its own junk chapter's, so a restore brings it back"
    assert queued == 4, "a queued copy gets its junk chapter's, so its settle records it"


@budget(load="db")
def test_in_transaction_and_transaction_on_closed_connection_raise_operational_error(tmp_path):
    """Closed connection raises OperationalError in in_transaction, transaction, snapshot and require_transaction."""
    conn = db.connect(db_cfg(tmp_path))
    conn.close()
    with pytest.raises(psycopg.OperationalError, match="closed"):
        db.in_transaction(conn)
    with pytest.raises(psycopg.OperationalError, match="closed"), db.transaction(conn):
        pass
    with pytest.raises(psycopg.OperationalError, match="closed"), db.snapshot(conn):
        pass
    with pytest.raises(psycopg.OperationalError, match="closed"):
        db.require_transaction(conn, "caller")


@budget(load="db")
def test_in_transaction_on_broken_connection_raises_operational_error(tmp_path):
    """A server-terminated (broken) connection raises OperationalError from in_transaction and transaction."""
    cfg = db_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn, closing(db.connect(cfg)) as admin:
        pid = one(conn, "SELECT pg_backend_pid()")
        admin.execute("SELECT pg_terminate_backend(%s)", (pid,))
        with pytest.raises(psycopg.OperationalError):
            conn.execute("SELECT 1")
        with pytest.raises(psycopg.OperationalError):
            db.in_transaction(conn)
        with pytest.raises(psycopg.OperationalError), db.transaction(conn):
            pass


@budget(load="db")
def test_transaction_logs_warning_with_caller_only_when_held_over_10s(tmp_path, monkeypatch, caplog):
    """A write transaction held past 10 s logs 1 warning naming its caller; one within 10 s logs nothing."""
    ticks = iter([100.0, 112.5, 200.0, 209.5, 300.0, 310.0])

    def slow_writer(conn):
        with db.transaction(conn):
            conn.execute("SELECT 1")

    def fast_writer(conn):
        with db.transaction(conn):
            conn.execute("SELECT 1")

    with (
        closing(db.connect(db_cfg(tmp_path))) as conn,
        caplog.at_level(logging.WARNING, logger="manga_pipeline.db"),
        monkeypatch.context() as mp,
    ):
        mp.setattr(time, "monotonic", lambda: next(ticks))
        slow_writer(conn)
        fast_writer(conn)
        fast_writer(conn)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1, f"only the transaction held over 10 s logs a warning: {warnings}"
    assert "slow_writer" in warnings[0], f"warning must name its caller: {warnings[0]}"
    assert "12.5s" in warnings[0], f"warning must report the held duration: {warnings[0]}"


# ---------------------------------------------------------------- the junk tables (schema step 0113)

REDESIGN_TABLES = {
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


@budget(load="db")
def test_junk_redesign_tables_and_junk_dossier_column_exist(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        assert tables(conn) >= REDESIGN_TABLES
        assert "question" in db.WORKFLOW_TABLES
        col = conn.execute(
            """SELECT data_type FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'published_file' AND column_name = 'junk_dossier'"""
        ).fetchone()
        assert col is not None
        assert col[0] == "bigint"


@budget(load="db")
def test_decision_active_cascades_to_decision_key_and_supports_multi_signature(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn, db.transaction(conn):
        act_id = one(
            conn,
            "INSERT INTO act (command, at) VALUES ('decide', '2026-12-20T00:00:00+00:00') RETURNING id",
        )
        d1 = one(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, decided_at, written_by)
            VALUES ('S', 'junk', 'human', '2026-12-20T00:00:00+00:00', %s) RETURNING id""",
            (act_id,),
        )
        # 2 distinct signature keys + 1 wording key on 1 decision
        db.executemany(
            conn,
            """INSERT INTO decision_key (decision_id, series_key, key_kind, key_value, unit_height)
            VALUES (%s, 'S', %s, %s, %s)""",
            [
                (d1, "signature", "aaaa|1.0", None),
                (d1, "signature", "bbbb|0.5", None),
                (d1, "wording", "read at example scans", 120),
            ],
        )
        d2 = one(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, decided_at)
            VALUES ('S', 'content', 'human', '2026-12-20T00:00:00+00:00') RETURNING id""",
        )
        # Second active decision in same series cannot hold the same signature
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(
                """INSERT INTO decision_key (decision_id, series_key, key_kind, key_value)
                VALUES (%s, 'S', 'signature', 'aaaa|1.0')""",
                (d2,),
            )
        # Retiring d1 cascades active=FALSE to all its decision_key rows, freeing 'aaaa|1.0'
        conn.execute("UPDATE decision SET retired_by = %s, active = FALSE WHERE id = %s", (act_id, d1))
        states = {r[0] for r in conn.execute("SELECT active FROM decision_key WHERE decision_id = %s", (d1,))}
        assert states == {False}
        conn.execute(
            """INSERT INTO decision_key (decision_id, series_key, key_kind, key_value)
            VALUES (%s, 'S', 'signature', 'aaaa|1.0')""",
            (d2,),
        )
        # Restoring d1 while d2 holds 'aaaa|1.0' fails via partial unique index
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute("UPDATE decision SET retired_by = NULL, active = TRUE WHERE id = %s", (d1,))


@budget(load="db")
def test_decision_key_unit_height_and_judged_unit_checks(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn, db.transaction(conn):
        d1 = one(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, decided_at)
            VALUES ('S', 'junk', 'claude', '2026-12-20T00:00:00+00:00') RETURNING id""",
        )
        for bad_kind, bad_h in [("wording", None), ("wording", 0), ("wording", -5), ("signature", 10)]:
            with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
                conn.execute(
                    """INSERT INTO decision_key (decision_id, series_key, key_kind, key_value, unit_height)
                    VALUES (%s, 'S', %s, 'k', %s)""",
                    (d1, bad_kind, bad_h),
                )
        dos = one(
            conn,
            """INSERT INTO dossier (series_key, content_digest, decided_at, rounds, units, proposals,
                natures, resolutions, segment_version, document)
            VALUES ('S', 'd', '2026-12-20T00:00:00+00:00', 1, 1, 1, '{}', '{}', 2, '{}') RETURNING id""",
        )
        # contains junk allows NULL (resolved) or 'kept', but rejects 'removed'
        conn.execute(
            """INSERT INTO judged_unit (dossier_id, unit_no, series_key, key_kind, key_value, nature,
                determiner, resolution)
            VALUES (%s, 0, 'S', 'signature', 'k0', 'contains junk', 'claude', NULL),
                   (%s, 1, 'S', 'signature', 'k1', 'contains junk', 'claude', 'kept')""",
            (dos, dos),
        )
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                """INSERT INTO judged_unit (dossier_id, unit_no, series_key, key_kind, key_value, nature,
                    determiner, resolution)
                VALUES (%s, 2, 'S', 'signature', 'k2', 'contains junk', 'claude', 'removed')""",
                (dos,),
            )


@budget(load="db")
def test_phase8a_deletes_and_state_reset_with_redesign_tables(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        sid = add_series(conn, name="Alpha")
        cid = add_chapter(conn, sid, identity='["",null,null,1,""]')
        with db.transaction(conn):
            pf_id = one(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES ('library/Alpha/Ch.1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'pipeline') RETURNING id""",
                (sid,),
            )
            conn.execute(
                """INSERT INTO scan (chapter_id, series_id, series_key, layout, content_digest, segment_version,
                    scanned_at, document)
                VALUES (%s, %s, 'Alpha', 'pages', 'd', 2, '2026-12-20T00:00:00+00:00', '{}')""",
                (cid, sid),
            )
            dos = one(
                conn,
                """INSERT INTO dossier (series_key, chapter_id, content_digest, decided_at,
                    rounds, units, proposals, natures, resolutions, segment_version, document)
                VALUES ('Alpha', %s, 'd', '2026-12-20T00:00:00+00:00', 1, 0, 0, '{}', '{}', 2, '{}')
                RETURNING id""",
                (cid,),
            )
            conn.execute(
                """INSERT INTO question (series_key, key_kind, key_value, reasons, folder, created_at)
                VALUES ('Alpha', 'signature', 'q1', '[]', 'f1', '2026-12-20T00:00:00+00:00')"""
            )
            conn.execute(
                """INSERT INTO offer (chapter_id, content_digest, page, region, offered_at)
                VALUES (%s, 'd', 0, '{}', '2026-12-20T00:00:00+00:00')""",
                (cid,),
            )
            conn.execute(
                """INSERT INTO offer (published_file_id, content_digest, page, region, offered_at)
                VALUES (%s, 'd', 0, '{}', '2026-12-20T00:00:00+00:00')""",
                (pf_id,),
            )
            conn.execute(
                """INSERT INTO reach (published_file_id, decision_id, listed_at)
                VALUES (%s, 1, '2026-12-20T00:00:00+00:00')""",
                (pf_id,),
            )
        # state reset clears question, cascades scan & chapter offer, nulls dossier.chapter_id, keeps pf offer
        workflow.reset(conn)
        assert one(conn, "SELECT count(*) FROM question") == 0
        assert one(conn, "SELECT count(*) FROM scan") == 0
        assert one(conn, "SELECT count(*) FROM offer WHERE chapter_id IS NOT NULL") == 0
        assert one(conn, "SELECT count(*) FROM offer WHERE published_file_id IS NOT NULL") == 1
        assert one(conn, "SELECT chapter_id FROM dossier WHERE id = %s", (dos,)) is None
        # deleting published_file cascades reach & pf offer; dossier remains
        with db.transaction(conn):
            conn.execute("DELETE FROM published_file WHERE id = %s", (pf_id,))
        assert one(conn, "SELECT count(*) FROM reach") == 0
        assert one(conn, "SELECT count(*) FROM offer") == 0
        assert one(conn, "SELECT count(*) FROM dossier WHERE id = %s", (dos,)) == 1
        # deleting a series after moving its chapters (as identify._merge_held does) cascades scan.series_id
        sid2 = add_series(conn, name="Beta")
        cid2 = add_chapter(conn, sid, identity='["",null,null,2,""]')
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO scan (chapter_id, series_id, series_key, layout, content_digest, segment_version,
                    scanned_at, document)
                VALUES (%s, %s, 'Alpha', 'pages', 'd', 2, '2026-12-20T00:00:00+00:00', '{}')""",
                (cid2, sid),
            )
            conn.execute("UPDATE chapter SET series_id = %s WHERE id = %s", (sid2, cid2))
            conn.execute("DELETE FROM series WHERE id = %s", (sid,))
        assert one(conn, "SELECT count(*) FROM scan") == 0
        assert one(conn, "SELECT count(*) FROM chapter WHERE id = %s", (cid2,)) == 1


@budget(load="db")
def test_redesign_schema_check_constraints_and_single_wording_key(tmp_path):
    with closing(db.connect(db_cfg(tmp_path))) as conn, db.transaction(conn):
        d1 = one(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, decided_at)
            VALUES ('S', 'junk', 'claude', '2026-12-20T00:00:00+00:00') RETURNING id""",
        )
        # decision: active mismatch, ml non-junk, ml + no-train, unknown tag, self-supersede
        bad_decisions = (
            (
                "INSERT INTO decision (series_key, nature, determiner, decided_at, active) "
                "VALUES ('S', 'junk', 'claude', '2026-12-20T00:00:00+00:00', FALSE)"
            ),
            (
                "INSERT INTO decision (series_key, nature, determiner, decided_at) "
                "VALUES ('S', 'content', 'ml', '2026-12-20T00:00:00+00:00')"
            ),
            (
                "INSERT INTO decision (series_key, nature, determiner, decided_at, tags) "
                "VALUES ('S', 'junk', 'ml', '2026-12-20T00:00:00+00:00', ARRAY['no-train'])"
            ),
            (
                "INSERT INTO decision (series_key, nature, determiner, decided_at, tags) "
                "VALUES ('S', 'junk', 'human', '2026-12-20T00:00:00+00:00', ARRAY['blanked'])"
            ),
        )
        for query in bad_decisions:
            with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
                conn.execute(query)
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute("UPDATE decision SET superseded_by = id, active = FALSE WHERE id = %s", (d1,))
        # At most 1 wording key per decision
        conn.execute(
            """INSERT INTO decision_key (decision_id, series_key, key_kind, key_value, unit_height)
            VALUES (%s, 'S', 'wording', 'first wording text', 100)""",
            (d1,),
        )
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(
                """INSERT INTO decision_key (decision_id, series_key, key_kind, key_value, unit_height)
                VALUES (%s, 'S', 'wording', 'second wording text', 100)""",
                (d1,),
            )
        # offer: requires exactly 1 of chapter_id / published_file_id
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                """INSERT INTO offer (content_digest, page, region, offered_at)
                VALUES ('d', 0, '{}', '2026-12-20T00:00:00+00:00')"""
            )
        # infill_audit: answer and audited_at must be set together
        dos = one(
            conn,
            """INSERT INTO dossier (series_key, content_digest, decided_at, rounds, units, proposals,
                natures, resolutions, segment_version, document)
            VALUES ('S', 'd', '2026-12-20T00:00:00+00:00', 1, 1, 1, '{}', '{}', 2, '{}') RETURNING id""",
        )
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                """INSERT INTO infill_audit (dossier_id, unit_no, decision_id, images, answer)
                VALUES (%s, 0, %s, 'img', 'ok')""",
                (dos, d1),
            )
        # judged_unit: content has no resolution; decision_id and rule mutually exclusive; rule <-> determiner='rule'
        bad_judged = (
            (0, "content", "claude", d1, None, "removed"),
            (1, "junk", "rule", d1, "domain", "removed"),
            (2, "junk", "rule", None, None, "removed"),
            (3, "junk", "claude", None, "domain", "removed"),
        )
        for unit_no, nature, determiner, dec_id, rule, resolution in bad_judged:
            with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
                conn.execute(
                    """INSERT INTO judged_unit (dossier_id, unit_no, series_key, key_kind, key_value, nature,
                        determiner, decision_id, rule, resolution)
                    VALUES (%s, %s, 'S', 'signature', 'k', %s, %s, %s, %s, %s)""",
                    (dos, unit_no, nature, determiner, dec_id, rule, resolution),
                )


@budget(load="db")
def test_step_0117_adds_partial_indexes_used_by_planner(tmp_path):
    """Step 0117 adds published_file_junk_dossier and published_file_carry_cover, both usable by PG planner."""
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = 'public' AND tablename = 'published_file'"
            )
        }
        assert {"published_file_junk_dossier", "published_file_carry_cover"} <= indexes
        with conn.transaction():
            conn.execute("SET LOCAL enable_seqscan = off")
            plan_dossier = "\n".join(
                r[0] for r in conn.execute("EXPLAIN SELECT id FROM published_file WHERE junk_dossier = 1")
            )
            plan_cover = "\n".join(
                r[0]
                for r in conn.execute(
                    "EXPLAIN SELECT series_id FROM published_file WHERE carry_cover AND indexed_since IS NULL"
                )
            )
        assert "published_file_junk_dossier" in plan_dossier, plan_dossier
        assert "published_file_carry_cover" in plan_cover, plan_cover


@budget(load="db")
def test_step_0118_drops_legacy_junk_tables_chapter_edit_and_dossier_published_file_id(tmp_path):
    """Step 0118 removes chapter_edit, dossier.published_file_id, and all 10 pre-0113 junk_* tables."""
    dropped_tables = {
        "chapter_edit",
        "junk_act",
        "junk_act_row",
        "junk_candidate",
        "junk_decision",
        "junk_decision_embedding",
        "junk_ml_prediction",
        "junk_offer",
        "junk_scan",
        "junk_seen",
        "junk_watermark",
    }
    with closing(db.connect(db_cfg(tmp_path))) as conn:
        assert dropped_tables.isdisjoint(tables(conn))
        dossier_cols = {
            r[0]
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns"
                " WHERE table_schema = 'public' AND table_name = 'dossier'"
            )
        }
        assert "published_file_id" not in dossier_cols


FAN, OFFICIAL, OLD = '["Src", "fan"]', '["Src", "official"]', '[null, ""]'
BEFORE, TAKEN, AFTER = "2026-12-01T00:00:00+00:00", "2026-12-10T00:00:00+00:00", "2026-12-20T00:00:00+00:00"
BETWEEN, LATER = "2026-12-15T00:00:00+00:00", "2026-12-25T00:00:00+00:00"


def _copy_columns(copy):
    """Return a copy's (source, identity) as a chapter or file row holds them."""
    source, group = json.loads(copy)
    return source, json.dumps([group, None, "", "1", ""])


def _file_0118(conn, copy, *, before=None, pending=None, origin="pipeline"):
    """Add a published file; before: the copy of its stored previous version; pending: the copy queued over it."""
    source, identity = _copy_columns(copy)
    stored = (
        None if before is None else {"before": dict(zip(("source", "identity"), _copy_columns(before), strict=True))}
    )
    queued = None
    if pending is not None:
        queued = {"values": dict(zip(("source", "identity"), _copy_columns(pending), strict=True)), "digest": "d"}
    return db.one_row(
        conn,
        """INSERT INTO published_file (series_id, library_path, identity, source, state, origin, previous_values,
            pending_copy, pending_path, pending_staged, pending_size, pending_step)
        VALUES (1, 'library/S/' || (SELECT count(*) FROM published_file), %s, %s, 'confirmed', %s, %s, %s,
            %s, %s, %s, %s)
        RETURNING id""",
        (
            identity,
            source,
            origin,
            stored and json.dumps(stored),
            queued and json.dumps(queued),
            *((None,) * 4 if queued is None else ("library/S/q.cbz", "staging/q.cbz", 1, 0)),
        ),
    )[0]


def _chapter_0118(conn, copy, file_id, *, path="downloads/a.cbz", at=TAKEN):
    source, identity = _copy_columns(copy)
    return db.one_row(
        conn,
        """INSERT INTO chapter (series_id, kind, identity, source, number, stage, status, published_file_id,
            download_path, content_digest, discovered_at, updated_at)
        VALUES (1, 'download', %s, %s, 1, 'confirm', 'done', %s, %s, 'd', %s, %s) RETURNING id""",
        (identity, source, file_id, path, at, at),
    )[0]


def _seed_marks_0118(conn):
    """Add files and chapters in each state a mark's target can be in.

    Returns ({marks' images: (decided_at, the copy it was learned on)},
    {file id: (replaced, its queued copy's, its previous version's)}).
    """
    untouched, converted = _file_0118(conn, OLD, origin="library"), _file_0118(conn, OLD)
    _chapter_0118(conn, OLD, converted, path="staging/adopted/2/a.cbz")
    dropped = _chapter_0118(conn, FAN, converted)
    conn.execute("UPDATE chapter SET last_error = 'dropped by a person' WHERE id = %s", (dropped,))
    taken = _file_0118(conn, FAN, before=OLD)
    chapter = _chapter_0118(conn, FAN, taken)
    lost = _file_0118(conn, FAN)
    _chapter_0118(conn, FAN, lost)
    same = _file_0118(conn, FAN, before=FAN)
    _chapter_0118(conn, FAN, same)
    rebuilt = _file_0118(conn, FAN, before=FAN)
    _chapter_0118(conn, FAN, rebuilt)
    _chapter_0118(conn, FAN, rebuilt, path="staging/adopted/6/a.cbz", at=AFTER)
    restored = _file_0118(conn, OLD, before=FAN)
    _chapter_0118(conn, FAN, restored)
    queued = _file_0118(conn, FAN, pending=OFFICIAL)
    _chapter_0118(conn, OFFICIAL, queued)
    twice = _file_0118(conn, FAN, before=OFFICIAL)
    _chapter_0118(conn, OFFICIAL, twice)
    _chapter_0118(conn, FAN, twice, at=AFTER)
    twice_same = _file_0118(conn, FAN, before=FAN)
    _chapter_0118(conn, FAN, twice_same)
    _chapter_0118(conn, FAN, twice_same, at=AFTER)
    swap_back = _file_0118(conn, OLD, before=FAN, pending=FAN)
    _chapter_0118(conn, FAN, swap_back)
    swap_old = _file_0118(conn, FAN, before=OLD, pending=OLD)
    _chapter_0118(conn, FAN, swap_old)
    conn.execute(
        """UPDATE published_file SET pending_copy = pending_copy || '{"restore": true}' WHERE id IN (%s, %s)""",
        (swap_back, swap_old),
    )
    rebuild_queued = _file_0118(conn, FAN, before=FAN, pending=FAN)
    _chapter_0118(conn, FAN, rebuild_queued)
    _chapter_0118(conn, FAN, rebuild_queued, path="staging/adopted/13/a.cbz", at=AFTER)
    rebuild_dropped = _file_0118(conn, FAN, before=FAN)
    _chapter_0118(conn, FAN, rebuild_dropped)
    dropped = _chapter_0118(conn, FAN, rebuild_dropped, path="staging/adopted/14/a.cbz", at=AFTER)
    conn.execute("UPDATE chapter SET last_error = 'dropped by a person' WHERE id = %s", (dropped,))
    rework_empty = _file_0118(conn, FAN, before=FAN)
    _chapter_0118(conn, FAN, rework_empty)
    unchanged = _chapter_0118(conn, FAN, rework_empty, at=AFTER)
    conn.execute("UPDATE chapter SET kind = 'rewrite', stage = 'junk' WHERE id = %s", (unchanged,))
    marks = {
        f"d-template-f{untouched}-aa-1": (BEFORE, OLD),
        f"d-template-f{converted}-aa-1": (BEFORE, OLD),
        f"d-template-f{taken}-aa-1": (BEFORE, OLD),
        f"d-template-f{taken}-bb-1": (AFTER, FAN),
        f"d-template-f{lost}-aa-1": (BEFORE, None),
        f"d-template-f{lost}-bb-1": (AFTER, FAN),
        f"d-template-f{same}-aa-1": (BEFORE, FAN),
        f"d-template-f{rebuilt}-aa-1": (BEFORE, None),
        f"d-template-f{restored}-aa-1": (BEFORE, OLD),
        f"d-template-f{queued}-aa-1": (BEFORE, FAN),
        f"d-template-f{twice}-aa-1": (BEFORE, None),
        f"d-template-f{twice}-bb-1": (BETWEEN, OFFICIAL),
        f"d-template-f{twice}-cc-1": (LATER, FAN),
        f"d-template-f{twice_same}-aa-1": (BEFORE, None),
        f"d-template-f{twice_same}-bb-1": (BETWEEN, FAN),
        f"d-template-f{rebuild_dropped}-aa-1": (BEFORE, FAN),
        f"d-template-f{rework_empty}-aa-1": (BEFORE, FAN),
        f"d-template-c{chapter}-aa-1": (BEFORE, FAN),
        f"0a1b2c-c{chapter}-aa-1": (BEFORE, FAN),
        f"0a1b2c-{chapter}-aa-1": (BEFORE, FAN),
        "d-template-f9999-aa-1": (BEFORE, None),
        "d-template-f1x-aa-1": (BEFORE, None),
        f"Alpha-{chapter}-aa-1": (BEFORE, None),
        "f1": (BEFORE, None),
    }
    files = {
        untouched: (False, None, None),
        converted: (False, None, None),
        taken: (True, None, None),
        lost: (True, None, None),
        same: (True, None, None),
        rebuilt: (True, None, True),
        restored: (False, None, True),
        queued: (False, True, None),
        twice: (True, None, True),
        twice_same: (True, None, True),
        swap_back: (False, True, True),
        swap_old: (True, None, None),
        rebuild_queued: (True, True, None),
        rebuild_dropped: (True, None, None),
        rework_empty: (True, None, None),
    }
    return marks, files


@budget(BUILD, load="db")
def test_step_0119_fills_the_copy_each_mark_was_made_on_and_the_replaced_files(tmp_path, monkeypatch):
    older = tmp_path / "schema"
    older.mkdir()
    for step in SHIPPED.glob("*.sql"):
        if step.stem < "0119":
            shutil.copy(step, older)
    cfg = db_cfg(tmp_path, built=False)
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", older)
        with closing(db.connect(cfg)) as conn, db.transaction(conn):
            conn.execute("INSERT INTO series (name, origin) VALUES ('S', 'new')")
            marks, files = _seed_marks_0118(conn)
            rows = [(at, images) for images, (at, _) in marks.items()]
            # the mark re-decided later keeps the time it was made
            rows.append(
                (AFTER, next(i for i, (_, copy) in marks.items() if i.startswith("d-template-f3-") and copy == OLD))
            )
            db.executemany(
                conn,
                """INSERT INTO decision (series_key, nature, determiner, decided_at, found_by, geometry, images)
                VALUES ('S', 'junk', 'human', %s, 'search', '{"kind":"cut","pad_top":0,"pad_bottom":0}', %s)""",
                rows,
            )
            conn.execute(
                "INSERT INTO decision (series_key, nature, determiner, decided_at, images) VALUES"
                " ('S', 'junk', 'human', %s, 'd-template-f1-cc-1')",
                (BEFORE,),
            )
    with closing(db.connect(cfg)) as conn:
        got = [tuple(r) for r in conn.execute("SELECT images, learned_on FROM decision WHERE found_by = 'search'")]
        unit = db.one_row(conn, "SELECT learned_on FROM decision WHERE found_by IS DISTINCT FROM 'search'")[0]
        held = conn.execute(
            """SELECT id, replaced, pending_copy #> '{values,replaced}', previous_values #> '{before,replaced}'
            FROM published_file"""
        ).fetchall()
    assert {(i, c) for i, c in got} == {(i, copy) for i, (_, copy) in marks.items()}
    assert len(got) == len(marks) + 1
    assert unit is None, "a unit's verdict is learned on no copy"
    assert {r[0]: (r[1], r[2], r[3]) for r in held} == files
