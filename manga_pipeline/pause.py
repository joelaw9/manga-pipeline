"""The automation's pause (SPEC "Parts", "Run lock"): 1 row of meta, read by every scheduled run before any work.

The row's key and value keep their meaning in every version: a deploy is paused by the old program and the new alike.
"""

import socket

from manga_pipeline import config, db, errors, lock
from manga_pipeline.db import sql

KEY = "automation_paused"  # meta key; its value is "<server time> <host>", the pause's start and where it was set
STOP_TIMEOUT_MS = 5000  # milliseconds pg_terminate_backend waits for each terminated session to exit


def check_locks(cfg: config.Config) -> None:
    """errors.Refused when lock.enabled is false: with no locks, no one can tell when the scheduled runs have ended."""
    if not cfg["lock"]["enabled"]:
        msg = "lock.enabled is false: with no locks, state pause cannot tell when the scheduled runs have ended"
        raise errors.Refused(msg)


def resume(conn: db.Connection) -> None:
    """End the pause; errors.Refused when the automation is not paused."""
    if not clear(conn):
        msg = "the automation is not paused"
        raise errors.Refused(msg)


def paused(conn: db.Connection) -> str | None:
    """Return the pause ("<server time> <host>") when the automation is paused, else None."""
    row = conn.execute("SELECT value FROM meta WHERE key = %s", (KEY,)).fetchone()
    return None if row is None else row["value"]


def set_pause(conn: db.Connection) -> str:
    """Pause the automation from this host; a pause already set is kept as it is. Return the pause."""
    with db.transaction(conn):  # the read too: a state resume elsewhere cannot clear it between
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (%s, %s) ON CONFLICT (key) DO NOTHING",
            (KEY, f"{db.now(conn)} {socket.gethostname()}"),
        )
        return db.one_row(conn, "SELECT value FROM meta WHERE key = %s", (KEY,))["value"]


def clear(conn: db.Connection) -> bool:
    """End the pause; return whether one was set."""
    with db.transaction(conn):
        return conn.execute("DELETE FROM meta WHERE key = %s", (KEY,)).rowcount == 1


def waiting(conn: db.Connection) -> int:
    """Return how many other sessions hold lock.AUTOMATION: the scheduled runs still running."""
    return db.one_row(conn, sql.SQL("SELECT {}").format(lock.holders_sql(sql.Literal(lock.AUTOMATION))))[0]


def is_part_owner(name: str) -> bool:
    """Whether a run owner name is a part's: intake, export, junk-review or process@<host>."""
    return name in lock.PART_LOCKS or name.startswith("process@")


def _known_owners(conn: db.Connection) -> list[str]:
    """Return known part/automated run owner names so held lock objids map back to meta keys."""
    owners: list[str] = [*lock.PART_LOCKS, f"process@{socket.gethostname()}"]
    owners.extend(
        owner
        for row in conn.execute("SELECT key FROM meta WHERE key LIKE '%%.last_start'")
        if is_part_owner(owner := str(row["key"]).removesuffix(".last_start"))
    )
    owners.extend(
        owner
        for row in conn.execute(
            "SELECT DISTINCT claimed_by FROM chapter WHERE status = 'claimed' AND claimed_by IS NOT NULL"
        )
        if is_part_owner(owner := str(row["claimed_by"]))
    )
    return list(dict.fromkeys(owners))


def _record_stopped(conn: db.Connection, owners: list[str]) -> None:
    with db.transaction(conn):
        end = db.now(conn)
        for owner in owners:
            for suffix, value in (("last_end", end), ("last_result", "stopped")):
                conn.execute(
                    """INSERT INTO meta (key, value) VALUES (%s, %s)
                    ON CONFLICT (key) DO UPDATE SET value = excluded.value""",
                    (f"{owner}.{suffix}", value),
                )
        if "junk-review" in owners:
            conn.execute("UPDATE junk_candidate SET review_open = 0 WHERE review_open = 1")


def stop_runs(conn: db.Connection) -> list[str]:
    """Terminate database sessions holding a part's run lock and record each stopped run as `stopped` in meta.

    Never terminates this session. Returns the stopped owner names.
    """
    holders = lock.run_lock_holders(conn, _known_owners(conn))
    if not holders:
        return []
    by_pid: dict[int, list[str]] = {}
    for pid, owner in holders:
        by_pid.setdefault(pid, []).append(owner)
    stopped_owners: list[str] = []
    for pid, owners in by_pid.items():
        terminated = bool(db.one_row(conn, "SELECT pg_terminate_backend(%s, %s)", (pid, STOP_TIMEOUT_MS))[0])
        if not terminated and conn.execute("SELECT 1 FROM pg_stat_activity WHERE pid = %s", (pid,)).fetchone() is None:
            continue
        stopped_owners.extend(owners)
    unique_owners = list(dict.fromkeys(stopped_owners))
    if unique_owners:
        _record_stopped(conn, unique_owners)
    return unique_owners
