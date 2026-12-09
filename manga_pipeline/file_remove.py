"""`file remove` (SPEC "Publishing", removing a published file): a person takes published files out of the library.

Per file, 1 transaction (the database-wide write lock: publish's record, junk's take and rewrite queueing wait on it):
the checks, the file's own conversion ended, the library file kept the retention way and unlinked, its row deleted and
its series due a Kavita scan. A failure after the unlink rolls the rows back with the file kept: a rerun finds the
file gone and removes the row.
"""

import logging
from collections.abc import Sequence

from manga_pipeline import config, db, errors, preflight, retention, workflow
from manga_pipeline.db import sql

log = logging.getLogger(__name__)

# An open chapter {c} that is file {p}'s own conversion held for a person: a download naming the adopted file, its
# download a link of it, not a better copy that took it, with no re-download (SPEC "Publishing", removing a file).
OWN_CONVERSION = sql.SQL(
    """({c}.kind = 'download' AND {c}.status = 'needs_human' AND {c}.published_file_id = {p}.id
    AND {p}.origin = 'library' AND starts_with(coalesce({c}.download_path, ''), {linked})
    AND NOT {c}.took_file AND {c}.redownload IS NULL)"""
)


class NotRemovedError(Exception):
    """A file `file remove` named was not removed (exit 1); each is listed with why."""


class _ListedError(Exception):
    """Why a file is not removed, raised inside its transaction to roll it back."""


def run(cfg: config.Config, conn: db.Connection, file_ids: Sequence[int]) -> tuple[list[str], list[str]]:
    """Remove each named file; return ([removed file: its retention copy], [listed file: why]).

    workflow.Refused at export.retention_days 0 (the file would go with no copy kept).
    """
    if cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: a removed file would not be kept"
        raise workflow.Refused(msg)
    removed, listed, seen = list[str](), list[str](), set[int]()
    for file_id in file_ids:
        if file_id in seen:
            listed.append(f"file {file_id}: named twice")
            continue
        seen.add(file_id)
        try:
            removed.append(f"file {file_id}: {_remove(cfg, conn, file_id)}")
        except _ListedError as e:
            listed.append(f"file {file_id}: {e}")
    return removed, listed


def series_of(conn: db.Connection, file_ids: Sequence[int]) -> list[int]:
    """Return the series ids of the named files (read before their rows go)."""
    rows = conn.execute(
        "SELECT DISTINCT series_id FROM published_file WHERE id = ANY(%s) ORDER BY series_id", (list(file_ids),)
    ).fetchall()
    return [r["series_id"] for r in rows]


def held(conn: db.Connection, series_ids: Sequence[int]) -> list[str]:
    """Return the needs_human chapters of the series (after a removal: for retry or chapter drop)."""
    rows = conn.execute(
        """SELECT c.id, c.stage, c.last_error, s.name FROM chapter c JOIN series s ON s.id = c.series_id
        WHERE c.status = 'needs_human' AND c.series_id = ANY(%s) ORDER BY s.name, c.id""",
        (list(series_ids),),
    ).fetchall()
    return [f"chapter {r['id']} ({r['name']}, {r['stage']}): {r['last_error']}" for r in rows]


def _remove(cfg: config.Config, conn: db.Connection, file_id: int) -> str:
    """Remove 1 file in 1 transaction; return where its library file is kept. _ListedError when it is not removed."""
    with db.transaction(conn):
        file = _read(conn, file_id)
        _check(conn, file)
        conn.execute(
            sql.SQL("""UPDATE chapter c SET status = 'done', last_error = %s, notes = NULL, updated_at = %s
                FROM published_file f WHERE f.id = %s AND {own}""").format(own=_own()),
            (workflow.DROPPED_BY_PERSON, workflow.now(conn), file_id),
        )
        busy = conn.execute(
            sql.SQL("SELECT {busy} AS busy FROM published_file p WHERE p.id = %s").format(
                busy=workflow.FILE_BUSY.format(p=sql.Identifier("p"))
            ),
            (file_id,),
        ).fetchone()
        if busy is not None and busy["busy"]:
            msg = "busy with a change (an open chapter, a rewrite, join or copy, a Kavita wait or a cover refresh)"
            raise _ListedError(msg)
        kept = _take_out(cfg, file)
        conn.execute("UPDATE chapter SET published_file_id = NULL WHERE published_file_id = %s", (file_id,))
        conn.execute("DELETE FROM published_file WHERE id = %s", (file_id,))
        conn.execute("UPDATE series SET scan_due = 1 WHERE id = %s", (file["series_id"],))
    log.info("file %s removed: %s, kept as %s", file_id, file["library_path"], kept)
    return f"{file['library_path']} removed, kept as {kept}"


def _read(conn: db.Connection, file_id: int) -> db.Row:
    """Return the file's row; _ListedError when there is none."""
    file = conn.execute("SELECT * FROM published_file WHERE id = %s", (file_id,)).fetchone()
    if file is None:
        msg = "no such published file"
        raise _ListedError(msg)
    return file


def _check(conn: db.Connection, file: db.Row) -> None:
    """Raise _ListedError when the file may not be removed, before its busy test (SPEC "Publishing")."""
    if file["state"] != "confirmed":
        msg = "not confirmed yet"
        raise _ListedError(msg)
    if workflow.unusable_here(file["library_path"]):
        msg = "its library path cannot be used on this machine"
        raise _ListedError(msg)
    other = conn.execute(
        sql.SQL("""SELECT c.id FROM chapter c JOIN published_file f ON f.id = %s
            WHERE c.status <> 'done' AND (c.library_path = f.library_path OR c.take_file = f.id) AND NOT {own}
            ORDER BY c.id LIMIT 1""").format(own=_own()),
        (file["id"],),
    ).fetchone()
    if other is not None:
        msg = f"open chapter {other['id']} carries it (at publish or confirm, or chose it by chapter take)"
        raise _ListedError(msg)


def _take_out(cfg: config.Config, file: db.Row) -> str:
    """Keep the library file the retention way and unlink it; return where it is kept.

    A file already gone is gone on only while the share is mounted (preflight.share_present); else _ListedError.
    """
    local = config.to_local(cfg, file["library_path"])
    with workflow.share_errors():
        if not errors.exists(local):
            if not preflight.share_present(cfg):
                msg = "its library file is missing and the share is not mounted"
                raise _ListedError(msg)
            return "nothing (already gone from the library)"
        kept = retention.put_library(cfg, local)
        local.unlink()
    return str(kept)


def _own() -> sql.Composable:
    """Return OWN_CONVERSION for chapter c and file f."""
    return OWN_CONVERSION.format(
        c=sql.Identifier("c"),
        p=sql.Identifier("f"),
        linked=sql.Literal(f"staging/{config.LINK_FOLDER}/"),
    )
