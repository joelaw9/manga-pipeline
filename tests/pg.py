"""Test databases (SPEC "Tests"): a pool of databases mp_test_pool_<n> kept on the test server between runs.

Each test process takes 2 when it starts (a 3rd when a test asks for a 3rd folder), holding a session advisory lock
per database on its 1 connection to the server's maintenance database, so no other process uses them meanwhile; a
process that dies frees its locks with its connection. Taking a database makes it right (emptied, or rebuilt when it
is not exactly what a build of these step files makes), and every database a test used is emptied in that test's
teardown.

Only mp_test_* databases are ever created; none is dropped but by the pool's own tests.
"""

import gc
import hashlib
import json
import time
from contextlib import closing

import psycopg
from psycopg import sql

from manga_pipeline import config, db

from tests import TEST_SETTINGS, base_cfg

PREFIX = "mp_test_"
POOL = f"{PREFIX}pool_"
LOCK_SPACE = 0x6D70  # the first key of a pool database's advisory lock; the second is its number
TAKEN_AT_START = 2  # tests with 1 or 2 folders find their databases ready
MAX_FAILED_TAKES = 3
TEST_VALUES = config.read_shared(TEST_SETTINGS)
SHIPPED = db.SCHEMA  # the program's steps; a test may patch db.SCHEMA, and its patch can outlive it into a reset
SHIPPED_STEPS = {p.stem for p in SHIPPED.glob("*.sql")}
STEPS_PRINT = hashlib.sha256(
    b"".join(p.name.encode() + b"\0" + p.read_bytes() for p in sorted(SHIPPED.glob("*.sql")))
).hexdigest()
# Step 0001's id, made again: an emptied database has a new id, as a new one does.
NEW_ID = "INSERT INTO meta (key, value) VALUES ('database_id', replace(gen_random_uuid()::text, '-', ''))"
# The test role's client connections to a database (an autovacuum worker is not one).
OTHERS = (
    "SELECT pid, application_name FROM pg_stat_activity WHERE datname = %s AND usename = current_user"
    " AND backend_type = 'client backend'"
)
LEAK_GRACE_S = 1.0
UNASSIGNED = "mp_test_unassigned"  # tests/test_config.yaml's database.name: no test may build it

process = None  # this test process's Process, made by tests/conftest.py when the process starts


def current():
    """Return this test process's Process: conftest makes it when the process starts."""
    if process is None:
        msg = "no test database pool: tests/conftest.py makes it when the process starts"
        raise RuntimeError(msg)
    return process


class LeakedConnectionError(AssertionError):
    """A test left a connection to its database open (raised by Process.end_test after the reset)."""


def _login():
    return base_cfg()["database"]


def connect(dbname):
    """Open an autocommit connection to database `dbname` as the test role."""
    login = _login()
    return psycopg.connect(
        host=login["host"],
        port=login["port"],
        dbname=dbname,
        user=login["user"],
        password=login["password"],
        connect_timeout=db.CONNECT_TIMEOUT_S,
        application_name="manga_pipeline tests",
        autocommit=True,
    )


def cfg_for(name) -> config.Config:
    """Return the test config with its database section naming database `name`."""
    return {**base_cfg(), "database": {**_login(), "name": name}}


def owned(name):
    """`name` as an identifier; ValueError unless it is a test database (PREFIX)."""
    if not name.startswith(PREFIX):
        msg = f"the test harness touches only {PREFIX}* databases, not {name!r}"
        raise ValueError(msg)
    return sql.Identifier(name)


def relations(conn):
    """Return the schema public structure (relations, columns, constraints, triggers) as 1 fingerprint."""
    rows = conn.execute(
        """SELECT 'rel:' || relkind::text || ':' || relname
           FROM pg_class WHERE relnamespace = 'public'::regnamespace
        UNION ALL
        SELECT 'col:' || c.relname || '.' || a.attname || ':' || a.atttypid::regtype::text || ':' || a.attnotnull::text
           FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
           WHERE c.relnamespace = 'public'::regnamespace AND a.attnum > 0 AND NOT a.attisdropped
        UNION ALL
        SELECT 'con:' || c.relname || ':' || con.conname || ':' || pg_get_constraintdef(con.oid)
           FROM pg_constraint con JOIN pg_class c ON c.oid = con.conrelid
           WHERE c.relnamespace = 'public'::regnamespace
        UNION ALL
        SELECT 'trg:' || c.relname || ':' || t.tgname || ':' || pg_get_triggerdef(t.oid)
           FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid
           WHERE c.relnamespace = 'public'::regnamespace AND NOT t.tgisinternal
        ORDER BY 1"""
    ).fetchall()
    return hashlib.sha256("\n".join(r[0] for r in rows).encode()).hexdigest()


def _value(conn, sql, params=()):
    """Return the first column of the query's 1st row; the query always returns 1."""
    row = conn.execute(sql, params).fetchone()
    if row is None:
        msg = f"no row from: {sql}"
        raise RuntimeError(msg)
    return row[0]


def print_of(conn, name):
    """Return the fingerprint stored on database `name` (its comment)."""
    return _value(conn, "SELECT shobj_description(oid, 'pg_database') FROM pg_database WHERE datname = %s", (name,))


def set_print(conn, name, value):
    """Store fingerprint `value` on database `name` (its comment)."""
    conn.execute(sql.SQL("COMMENT ON DATABASE {} IS {}").format(owned(name), sql.Literal(value)))


def store_settings(name, values):
    """Make values ({dotted key: value}) the shared settings database `name` holds."""
    with closing(connect(name)) as conn, conn.transaction():
        _store_settings(conn, values)


def _store_settings(conn, values):
    conn.execute("DELETE FROM setting")
    conn.execute("INSERT INTO setting SELECT key, value FROM jsonb_each(%s::jsonb)", (json.dumps(values),))


def built(cfg):
    """Whether cfg's database exists and holds a schema."""
    try:
        db.open_database(cfg, builds=False).close()
    except db.NoDatabaseError:
        return False
    return True


class Process:
    """The pool databases of this test process. slots[n] is the database the (n+1)-th folder of a test gets."""

    def __init__(self, pool=POOL, lock_space=LOCK_SPACE, take=TAKEN_AT_START):
        """Open the lock-holding connection to the maintenance database and take `take` pool databases."""
        self.pool, self.lock_space = pool, lock_space
        self.owner = connect(db.MAINTENANCE_DATABASE)
        self.held = set()  # numbers whose lock this process holds, retired ones included
        self.slots = []  # names, by slot
        self.used = {}  # this test: folder -> slot
        self.unbuilt = set()  # this test's names handed out with no schema
        self.order = None  # (tables in delete order, identity sequences), read once from an intact database
        for _ in range(take):
            self.slots.append(self._take())

    def _take(self):
        """Take the lowest-numbered pool database no process holds, made right.

        Made right: created if missing, its orphaned connections ended, emptied or rebuilt. A database that cannot be
        made right stays held, unused.
        """
        n, failures = 0, []
        while True:
            n += 1
            if n in self.held:  # a session lock is re-entrant: the numbers held are skipped here, not by the lock
                continue
            if not _value(self.owner, "SELECT pg_try_advisory_lock(%s, %s)", (self.lock_space, n)):
                continue
            self.held.add(n)
            name = f"{self.pool}{n}"
            if not self.owner.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone():
                self.owner.execute(
                    sql.SQL("CREATE DATABASE {} TEMPLATE template0 ENCODING 'UTF8' LC_COLLATE 'C' LC_CTYPE 'C'").format(
                        owned(name)
                    )
                )
            try:
                self._end_others(name)
                self.reset(name, rebuild=False)
            except Exception as e:
                set_print(self.owner, name, "")  # whoever takes it next rebuilds it
                failures.append(e)
                if len(failures) == MAX_FAILED_TAKES:  # a fault in the harness, not 1 bad database: stop here
                    msg = f"{MAX_FAILED_TAKES} pool databases in a row could not be made right"
                    raise RuntimeError(msg) from e
                continue
            return name

    def database(self, folder, built):
        """Return the database name for `folder` in the running test (SPEC "Tests": same folder, same database)."""
        if folder in self.used:
            return self.slots[self.used[folder]]
        n = len(self.used)
        while len(self.slots) <= n:
            self.slots.append(self._take())
        name = self.slots[n]
        self.used[folder] = n
        if not built:
            with closing(connect(name)) as conn:
                conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
            set_print(self.owner, name, "")
            self.unbuilt.add(name)
        return name

    def took_built(self, name):
        """Whether the running test took database `name`, and took it built."""
        return name in {self.slots[n] for n in self.used.values()} - self.unbuilt

    def end_test(self):
        """Empty every database the test used.

        Raises LeakedConnectionError after the reset when the test left a connection open; a database whose reset
        fails is retired (held, unused) and its slot takes another.
        """
        used, unbuilt = sorted(set(self.used.values())), self.unbuilt
        self.used, self.unbuilt = {}, set()
        leaks, failed = [], None
        for n in used:  # every database is reset, whichever fails
            name = self.slots[n]
            try:
                leaks += self._end_leaks(name)
                self.reset(name, rebuild=name in unbuilt)
            except Exception as e:  # noqa: BLE001  # whatever a reset raises retires that database; the first failure is raised after the loop
                set_print(self.owner, name, "")
                self.slots[n] = self._take()
                failed = failed or e
        if failed:
            raise failed
        if leaks:
            msg = f"the test left database connections open (ended now): {', '.join(leaks)}"
            raise LeakedConnectionError(msg)

    def _end_leaks(self, name):
        """End and return the test's connections still open.

        A connection dropped but not yet collected closes with a collection, and a closed one's server process may
        outlive it for a moment, so only those still there after both count.
        """
        if not self._others(name):
            return []
        gc.collect()
        deadline = time.monotonic() + LEAK_GRACE_S
        while self._others(name) and time.monotonic() < deadline:
            time.sleep(0.05)
        return self._end_others(name)

    def _others(self, name):
        return self.owner.execute(OTHERS, (name,)).fetchall()

    def _end_others(self, name):
        """End every client connection of the test role to the database; returns them."""
        ended = []
        for pid, app in self._others(name):
            self.owner.execute("SELECT pg_terminate_backend(%s)", (pid,))
            ended.append(f"{name} ({app or 'no name'}, pid {pid})")
        return ended

    def reset(self, name, rebuild):
        """Empty database `name`.

        Its rows are deleted and ids restarted, or it is rebuilt from the step files when `rebuild` or it is not
        intact. Either way it then holds the test settings (tests/test_settings.yaml).
        """
        with closing(connect(name)) as conn:
            if rebuild or not self._intact(conn, name):
                conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
                rebuild = True
            else:
                self.order = self.order or _order(conn)
                tables, sequences = self.order
                with conn.transaction():
                    for table in tables:
                        conn.execute(sql.SQL("DELETE FROM {}").format(sql.Identifier(table)))
                    for sequence in sequences:
                        conn.execute("SELECT setval(%s, 1, false)", (sequence,))
                    conn.execute(NEW_ID)
                    _store_settings(conn, TEST_VALUES)
        if rebuild:
            self._build(name)

    def _intact(self, conn, name):
        """Built from these step files, holding exactly their steps and the relations its build made."""
        if not _value(conn, "SELECT to_regclass('schema_step') IS NOT NULL"):
            return False
        steps = {row[0] for row in conn.execute("SELECT name FROM schema_step")}
        return steps == SHIPPED_STEPS and print_of(self.owner, name) == f"{STEPS_PRINT}:{relations(conn)}"

    def _build(self, name):
        patched, db.SCHEMA = db.SCHEMA, SHIPPED
        try:
            db.connect(cfg_for(name)).close()
        finally:
            db.SCHEMA = patched
        with closing(connect(name)) as conn:
            _store_settings(conn, TEST_VALUES)
            set_print(self.owner, name, f"{STEPS_PRINT}:{relations(conn)}")

    def close(self):
        """Free this process's databases for the next run: they stay on the server."""
        self.owner.close()


def _order(conn):
    """Return the tables but schema_step, children before parents, and the identity sequences."""
    tables = {row[0] for row in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    tables.discard("schema_step")
    parents = {t: set() for t in tables}
    for child, parent in conn.execute(
        "SELECT conrelid::regclass::text, confrelid::regclass::text FROM pg_constraint WHERE contype = 'f'"
    ).fetchall():
        if child != parent:
            parents[child].add(parent)
    order = []
    while parents:
        leaves = sorted(t for t in parents if not any(t in ps for ps in parents.values()))
        if not leaves:
            msg = f"foreign keys form a cycle among {sorted(parents)}"
            raise RuntimeError(msg)
        order += leaves
        for t in leaves:
            del parents[t]
    sequences = [
        row[0]
        for row in conn.execute(
            "SELECT pg_get_serial_sequence(attrelid::regclass::text, attname) FROM pg_attribute"
            " WHERE attidentity <> '' AND attrelid::regclass::text = ANY(%s)",
            (sorted(tables),),
        )
    ]
    return order, sorted(sequences)


def drop_pool(pool):
    """Drop every database of `pool` (the pool's own tests clean up after themselves; the run's pool stays)."""
    if pool == POOL:
        msg = "the run's pool is never dropped by the harness"
        raise ValueError(msg)
    with closing(connect(db.MAINTENANCE_DATABASE)) as conn:
        names = [r[0] for r in conn.execute("SELECT datname FROM pg_database WHERE starts_with(datname, %s)", (pool,))]
        for name in names:
            conn.execute(sql.SQL("DROP DATABASE {}").format(owned(name)))


def unassigned_built():
    """Whether a test built the database the test config names (dropped here when it did)."""
    with closing(connect(db.MAINTENANCE_DATABASE)) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (UNASSIGNED,)).fetchone():
            return False
        conn.execute(sql.SQL("DROP DATABASE {}").format(owned(UNASSIGNED)))
        return True
