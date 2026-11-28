"""The library's series as rows (SPEC "Metadata checks").

Each series of `kavita.library_id` in scope has a row, so it is checked whether or not anything downloads it.
"""

import logging
from collections.abc import Sequence

from manga_pipeline import config, db, kavita_link, workflow
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients.kavita_match import normalize, series_names
from manga_pipeline.metadata import check
from manga_pipeline.replies.kavita import Series

log = logging.getLogger(__name__)


def sync(ctx: workflow.Context, listing: Sequence[Series]) -> None:
    """Store each listed series (the library's listing, `Kavita.series_in_library`) the database does not hold.

    A listed series no row holds the id of takes the row of a series Kavita no longer lists whose names match and whose
    folder is the listed one's (Kavita recreated the series: what `metadata import` recorded for it is dropped); else
    it is a new row, its folder fetched when first needed. Every row of a listed series then takes the names Kavita
    lists for it.
    """
    conn, cfg = ctx.conn, ctx.cfg
    # An admitted new series is matched first; a listed series named as one still unmatched gets no row of its own
    claimed = kavita_link.attach_all(ctx, listing)
    listed = {
        s["id"]: s
        for s in listing
        if workflow.in_scope(cfg, series_names(s), s["libraryId"])
        and not claimed & {normalize(n) for n in series_names(s)}
    }
    rows = conn.execute(
        "SELECT id, name, localized_name, original_name, comicinfo_series, kavita_series_id, folder FROM series"
        " WHERE kavita_series_id IS NOT NULL AND kavita_library_id = %s",
        (cfg["kavita"]["library_id"],),
    ).fetchall()
    held = {r["kavita_series_id"] for r in rows}
    gone = [r for r in rows if r["kavita_series_id"] not in listed]
    holding = [(r, listed[r["kavita_series_id"]]) for r in rows if r["kavita_series_id"] in listed]
    to_insert: list[tuple[object, ...]] = []
    for kseries in (s for s in listed.values() if s["id"] not in held):
        row = _recreated(ctx, kseries, gone)
        if row is None:
            to_insert.append(
                (
                    kseries["name"],
                    kseries["id"],
                    kseries["libraryId"],
                    kseries.get("localizedName") or None,
                    kseries.get("originalName") or None,
                )
            )
            continue
        with db.transaction(conn):
            gone.remove(row)
            db.one_row(
                conn, "UPDATE series SET kavita_series_id = %s WHERE id = %s RETURNING id", (kseries["id"], row["id"])
            )
            # A new Kavita entity the old metadata tool never wrote: a lock on it is no longer the old tool's
            conn.execute("DELETE FROM series_import WHERE series_id = %s", (row["id"],))
            check.make_urgent(conn, row["id"])  # its check was put off while Kavita held no series
        holding.append((row, kseries))
        log.warning(
            "series %s (%s): Kavita series %s is now %s (Kavita recreated it)",
            row["id"],
            row["name"],
            row["kavita_series_id"],
            kseries["id"],
        )
    if to_insert:
        with db.transaction(conn):
            db.executemany(
                conn,
                """INSERT INTO series (name, kavita_series_id, kavita_library_id, origin, localized_name,
                    original_name) VALUES (%s, %s, %s, 'kavita', %s, %s)
                ON CONFLICT (kavita_series_id) DO NOTHING""",
                to_insert,
            )
    _rename(conn, holding)


def _rename(conn: db.Connection, holding: Sequence[tuple[db.Row, Series]]) -> None:
    """Give each row the names Kavita now lists for its series, in 1 transaction; each renamed series is logged."""
    renamed = [
        (row, listed_names)
        for row, kseries in holding
        if (listed_names := _listed_names(kseries)) != (row["name"], row["localized_name"], row["original_name"])
    ]
    if not renamed:
        return
    with db.transaction(conn):
        db.executemany(
            conn,
            "UPDATE series SET name = %s, localized_name = %s, original_name = %s WHERE id = %s",
            [(*listed_names, row["id"]) for row, listed_names in renamed],
        )
    for row, listed_names in renamed:
        log.info(
            "series %s (%s): Kavita now names it %s", row["id"], row["name"], " / ".join(n or "-" for n in listed_names)
        )


def _listed_names(kseries: Series) -> tuple[str, str | None, str | None]:
    """Return a listed series' name, localized name and original name as a row stores them (an empty one None)."""
    return kseries["name"], kseries.get("localizedName") or None, kseries.get("originalName") or None


def _recreated(ctx: workflow.Context, kseries: Series, gone: list[db.Row]) -> db.Row | None:
    """Return the row of gone matching the listed series.

    It matches by names, and by folder when the row has one; a row with no folder (nothing published or downloaded)
    matches by names alone, when exactly 1 does.
    """
    keys = {normalize(n) for n in series_names(kseries)}
    names = ("name", "localized_name", "original_name", "comicinfo_series")
    named = [r for r in gone if keys & {normalize(r[n]) for n in names if r[n]}]
    folderless = [r for r in named if r["folder"] is None]
    if len(folderless) == 1 and len(named) == 1:
        return folderless[0]
    for row in named:
        if row["folder"] is None:
            continue
        try:
            folder = kavita_link.library_folder(ctx.cfg, ctx.kavita.series_folder(kseries["id"]))
        except (kavita_client.FolderError, config.PathError, ValueError):  # ValueError: a path under no map prefix
            return None
        if folder == row["folder"]:
            return row
    return None
