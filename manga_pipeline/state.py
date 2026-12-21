"""The state commands (SPEC "State"): `state reset`, `state adopt`, `state version`, and `state retire-owner`.

`state reset` clears the workflow state, `state adopt` makes this database the share's owner, `state version` records
the fleet digest (those 3 run under every part's lock in cli's command table), and `state retire-owner` removes a
retired host/part owner's run records from `meta`.
"""

import logging
import shutil

from manga_pipeline import config, db, fleet, lock, preflight, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import candidates, question_store

log = logging.getLogger(__name__)
OWNER_KEYS = ("last_start", "last_end", "last_result", "last_success", "first_start")


def reset(cfg: config.Config, conn: db.Connection) -> None:
    """Empty the workflow tables and set every series ok, then empty the staging, scratch and junk candidates folders.

    The staging folder keeps the owner file and the staged files of queued rewrites (SPEC "Retroactive updates").
    Downloads, the library, knowledge and sync records are never touched.
    """
    workflow.reset(conn)
    queued = {
        config.to_local(cfg, r[0])
        for r in conn.execute("SELECT pending_staged FROM published_file WHERE pending_path IS NOT NULL")
    }
    owner = preflight.owner_file(cfg)
    candidates.keep_decided(cfg, conn)  # decisions are knowledge: their images stay, in decided/
    question_store.keep_decided(cfg, conn)
    cand_root = config.abs_path(cfg["paths"]["candidates"])
    reserved = {cand_root / name for name in question_store.RESERVED_DIRS}
    for key in ("staging", "scratch", "candidates"):
        folder = config.abs_path(cfg["paths"][key])
        if not folder.exists():
            continue
        for entry in folder.iterdir():
            if entry == owner or entry in reserved or entry in queued:
                continue
            # A symlink or junction is removed itself, never followed; rmtree does the same for those inside a folder.
            if entry.is_dir() and not entry.is_symlink() and not entry.is_junction():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    log.info("workflow state reset; staging, scratch and candidates (but decided and infill-audit images) emptied")


def adopt(cfg: config.Config, conn: db.Connection) -> None:
    """Write this database's id to the owner file.

    The staging folder is never created (preflight requires it), so an unmounted share is never written under its mount
    point.
    """
    database_id = db.database_id(conn)
    path = preflight.owner_file(cfg)
    path.write_text(database_id, encoding="utf-8")
    log.info("%s now holds database id %s", path, database_id)


def version(cfg: config.Config, conn: db.Connection) -> None:
    """Store this machine's digest as the fleet's version (SPEC "State").

    Run once per deploy or change of a shared setting, while nothing else runs (the exclusive lock).
    """
    built = fleet.digest(cfg)
    with db.transaction(conn):
        fleet.store(conn, cfg, built)
    log.info("this machine's program, shared settings, packages and tools are now the fleet's version")


def retire_owner(conn: db.Connection, owner: str) -> int:
    """Remove a retired machine/part owner's run-record keys from `meta`; return how many rows were deleted.

    Refuses (workflow.Refused) if `owner` has no run records, currently holds a run lock, holds active chapter claims,
    or (for junk-review) has an open review.
    """
    keys = [f"{owner}.{suffix}" for suffix in OWNER_KEYS]
    with db.transaction(conn):
        if db.one_row(conn, sql.SQL("SELECT {}").format(lock.held_sql(sql.Literal(owner))))[0]:
            msg = f"owner {owner!r} currently holds a run lock"
            raise workflow.Refused(msg)
        if conn.execute(
            "SELECT 1 FROM chapter WHERE status = 'claimed' AND claimed_by = %s LIMIT 1", (owner,)
        ).fetchone():
            msg = f"owner {owner!r} still holds active chapter claims"
            raise workflow.Refused(msg)
        if (
            owner == "junk-review"
            and conn.execute("SELECT 1 FROM junk_candidate WHERE review_open = 1 LIMIT 1").fetchone()
        ):
            msg = "junk-review has an open review"
            raise workflow.Refused(msg)
        deleted = conn.execute("DELETE FROM meta WHERE key = ANY(%s)", (keys,)).rowcount
        if not deleted:
            msg = f"no run records for owner {owner!r}"
            raise workflow.Refused(msg)
    log.info("retired owner %s (%d meta key(s) removed)", owner, deleted)
    return deleted
