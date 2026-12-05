"""Admission of new series (SPEC "Series identification").

A new series whose first metadata check completed gets its name and folder, once, before any of its chapters is taken.
Its folder is `<library root>/<source folder>/<safe name>`, the source folder that of its first link (`source_folder`).

The name is the series name rule's (metadata/series_name.py: a person's name, the override file's `name` then
`series new --name`; else AniList's English title or a fallback; else the names the series arrived under, a folder's
ComicInfo Series before its title folder, a manga's title), and its romanized name, when free, its localized name. The
name must be free (series_name.taken, series_name.folder_taken) among the library's series, the other new series Kavita
does not hold yet and the folders in its source folder, and must leave a folder name once made safe; and none of its
agreed ids may be one a series the library holds or an admitted new series holds (a double hit), unless a person
confirmed it (`series new` after a completed check); and the source of its first link must be installed; else the
series is needs_human.
"""

import logging
from collections.abc import Iterable, Sequence

from manga_pipeline import config, db, errors, names, preflight, workflow
from manga_pipeline.clients import suwayomi
from manga_pipeline.clients.kavita_match import series_names
from manga_pipeline.db import sql
from manga_pipeline.metadata import ids, merge, series_name
from manga_pipeline.replies.kavita import Series
from manga_pipeline.replies.suwayomi import Source

log = logging.getLogger(__name__)
SOURCE_FIX = "install the source; then series new {series_id}"  # a series with no source folder: the fix


def run(ctx: workflow.Context, listing: Sequence[Series]) -> set[int]:
    """Admit every in-scope pending new series whose check completed and is not due again at once.

    `series new` makes it due at once: the check runs first. listing: the library's series (Kavita's
    `series_in_library`, unfiltered). Suwayomi's sources are listed once, only when a series is pending.
    Returns the ids of the series admitted in this run.
    """
    conn, cfg = ctx.conn, ctx.cfg
    pending = conn.execute(
        sql.SQL("""SELECT s.* FROM series s JOIN series_check k ON k.series_id = s.id
        WHERE s.origin = 'new' AND s.admitted_at IS NULL AND s.status = 'ok' AND k.data_version > 0 AND NOT k.urgent
            AND {scope}
        ORDER BY s.id""").format(scope=workflow.SCOPE),
        workflow.scope_params(cfg),
    ).fetchall()
    if not pending:
        return set()
    library = _Library(listing, cfg)
    sources = ctx.suwayomi.sources()
    return {series["id"] for series in pending if _admit(ctx, series, library, sources)}


def source_folder(
    conn: db.Connection, series_id: int, sources: Sequence[Source]
) -> tuple[str, None] | tuple[None, str]:
    """Return (the series' source folder, None), or (None, why it has none) (SPEC "Publishing").

    That of its first link: its Suwayomi manga with the lowest id, its source's download folder name (sources:
    Suwayomi's `sources()`; a source not listed gives none), else its hand-placed download folder's first part.
    """
    manga = conn.execute(
        "SELECT manga_id, source_id FROM suwayomi_manga WHERE series_id = %s ORDER BY manga_id LIMIT 1", (series_id,)
    ).fetchone()
    if manga is not None:
        shown = {s["id"]: s["displayName"] for s in sources}
        if manga["source_id"] not in shown:
            return None, f"the source {manga['source_id']} of its manga {manga['manga_id']} is not installed"
        return suwayomi.source_folder(shown[manga["source_id"]]), None
    row = conn.execute(
        "SELECT folder FROM download_folder WHERE series_id = %s ORDER BY folder LIMIT 1", (series_id,)
    ).fetchone()
    if row is None:
        return None, "it has no link"
    return row["folder"].split("/", 1)[0], None


class _Library:
    """The names in the library a new series' name must not clash with.

    Its series' names as Kavita normalises them, and the folders in each source folder (each read once per admission
    run; a source folder the library lacks holds none, unless the share is not mounted: preflight.share_present,
    paths.library can be the mount point itself; then Unreachable("share")).
    """

    def __init__(self, listing: Iterable[Series], cfg: config.Config) -> None:
        self.cfg = cfg
        self.root = config.abs_path(cfg["paths"]["library"])
        self.holders = kavita_index(listing)
        self._on_disk: dict[str, list[str]] = {}

    def read(self, source: str) -> None:
        """List the source folder, once: a share read, so made outside any transaction."""
        if source not in self._on_disk:
            parent = self.root / source
            if errors.exists(parent):
                self._on_disk[source] = [p.name for p in parent.iterdir()]
            elif preflight.share_present(self.cfg):
                self._on_disk[source] = []
            else:  # checked at the miss: the share can drop between 2 series
                raise workflow.Unreachable(workflow.SHARE, "share not mounted")

    def folder_clash(self, source: str, name: str) -> str | None:
        """Why a folder in the source folder (read first) holds the name, or None."""
        folder = series_name.folder_taken(name, self._on_disk[source])
        return None if folder is None else f"the library already has a folder {f'{source}/{folder}'!r}"


def kavita_index(listing: Iterable[Series]) -> series_name.Holders:
    """Return the names of the listed Kavita series (holder: series_name.kavita_key)."""
    return series_name.index(
        (series_name.kavita_key(s["id"]), series_names(s), f"Kavita series {s['id']} ({s['name']}) has that name")
        for s in listing
    )


def new_series_index(conn: db.Connection) -> series_name.Holders:
    """Return the ComicInfo and localized names of the new series Kavita does not hold yet (series_name.series_key)."""
    return series_name.index(
        (
            series_name.series_key(r["id"]),
            (r["comicinfo_series"], r["localized_name"]),
            f"new series {r['id']} ({r['comicinfo_series']}) has that name",
        )
        for r in conn.execute(
            """SELECT id, comicinfo_series, localized_name FROM series
            WHERE origin = 'new' AND kavita_series_id IS NULL AND comicinfo_series IS NOT NULL"""
        )
    )


def name_for(conn: db.Connection, series: db.Row) -> series_name.Chosen:
    """Return the series' name and romanized name by SPEC "Series identification".

    The rule's (a person's `--name`, AniList's English title or a fallback), else the names it arrived under. A series
    not admitted yet has no rules key, so no override file: an override name applies at `series rename`.
    """
    own = series_name.Own(series["name"], series["localized_name"], series["original_name"], None)
    chosen = series_name.chosen(own, merge.stored_records(conn, series["id"]), series["admit_name"])
    if chosen.name:
        return chosen
    name = series["alt_name"] or series["name"]
    return series_name.Chosen(name, series_name.romaji_beside(name, chosen.romaji), "arrived")


def _admit(ctx: workflow.Context, series: db.Row, library: _Library, sources: Sequence[Source]) -> bool:
    conn = ctx.conn
    chosen = name_for(conn, series)
    name = chosen.name
    # Before the transaction: its links do not change meanwhile, and the share is not read under the write lock
    source, clash = source_folder(conn, series["id"], sources)
    if source is not None:
        library.read(source)
    with db.transaction(conn):
        fresh = conn.execute(
            """SELECT s.* FROM series s JOIN series_check k ON k.series_id = s.id
            WHERE s.id = %s AND s.origin = 'new' AND s.admitted_at IS NULL AND s.status = 'ok'
                AND k.data_version > 0 AND NOT k.urgent""",
            (series["id"],),
        ).fetchone()
        if fresh is None:
            return False
        if fresh["admit_name"] != series["admit_name"]:
            chosen = name_for(conn, fresh)
            name = chosen.name
        double = _id_clash(conn, fresh)
        if double:
            clash = double
            workflow.needs_human(
                conn,
                "series",
                fresh["id"],
                f"new series {name!r}: {double}, a double hit -> series link (MANGA_ID, or --folder FOLDER)"
                f" KAVITA_SERIES_ID if it is that series, else series new {fresh['id']}",
            )
        elif source is None:
            workflow.needs_human(
                conn,
                "series",
                fresh["id"],
                f"new series {name!r}: {clash} -> {SOURCE_FIX.format(series_id=fresh['id'])}",
            )
        elif clash := _clash(conn, fresh, name, library, source):
            workflow.needs_human(
                conn, "series", fresh["id"], f"new series {name!r}: {clash} -> series new {fresh['id']} --name NAME"
            )
        else:
            folder = library.root / source / names.folder_name(name)
            romaji = chosen.romaji and not _held(conn, fresh, chosen.romaji, library)
            if chosen.romaji and not romaji:
                log.info("series %s: its romanized name %r is taken: left out", fresh["id"], chosen.romaji)
            db.one_row(
                conn,
                """UPDATE series SET comicinfo_series = %s, localized_name = %s, folder = %s, admitted_at = %s
                WHERE id = %s AND origin = 'new' AND admitted_at IS NULL AND status = 'ok' RETURNING id""",
                (
                    name,
                    chosen.romaji if romaji else None,
                    config.to_stored(ctx.cfg, folder),
                    workflow.now(conn),
                    fresh["id"],
                ),
            )
    if clash:
        log.warning("series %s (%s): not admitted: %s", series["id"], series["name"], clash)
        return False
    log.info("series %s (%s): admitted as new series %r in %r", series["id"], series["name"], name, source)
    return True


def _id_clash(conn: db.Connection, series: db.Row) -> str | None:
    """Return which series holds one of the series' agreed ids (SPEC "Source ids", a human id winning), or None.

    The series compared are those the library holds: a Kavita id, or admitted (in this run too: inside the admission's
    transaction). None for a series a person confirmed (`series new` after its check completed).
    """
    if series["admit_confirmed"]:
        return None
    own_rows = conn.execute(
        "SELECT source, origin, source_id FROM series_source_id WHERE series_id = %s", (series["id"],)
    ).fetchall()
    own, _ = ids.resolve([(r["source"], r["origin"], r["source_id"]) for r in own_rows])
    if not own:
        return None
    sources_, values = list(own.keys()), list(own.values())
    rows = conn.execute(
        """SELECT s.id, s.name, i.source, i.origin, i.source_id
        FROM series_source_id i JOIN series s ON s.id = i.series_id
        WHERE i.series_id IN (
            SELECT DISTINCT m.series_id FROM series_source_id m
            WHERE (m.source, m.source_id) IN (SELECT * FROM unnest(%s::text[], %s::text[]))
        )
            AND (s.kavita_series_id IS NOT NULL OR s.admitted_at IS NOT NULL)
            AND s.id <> %s
        ORDER BY s.id""",
        (sources_, values, series["id"]),
    ).fetchall()
    known: dict[int, list[ids.Known]] = {}
    series_names: dict[int, str] = {}
    for r in rows:
        known.setdefault(r["id"], []).append((r["source"], r["origin"], r["source_id"]))
        series_names[r["id"]] = r["name"]
    for other, held in known.items():
        agreed, _ = ids.resolve(held)
        for source, value in sorted(own.items()):
            if agreed.get(source) == value:
                return f"series {other} ({series_names[other]}) holds its {source} id {value}"
    return None


def _clash(conn: db.Connection, series: db.Row, name: str, library: _Library, source: str) -> str | None:
    """Return why the name cannot be the series' in its source folder, or None.

    Runs inside the admission's transaction, so 2 admissions never both take a name.
    """
    if not names.folder_name(name):
        return "its name leaves no folder name once made safe"
    return _held(conn, series, name, library) or library.folder_clash(source, name)


def _held(conn: db.Connection, series: db.Row, name: str, library: _Library) -> str | None:
    """Why a Kavita series, or another new series Kavita does not hold yet, has the name; or None."""
    return series_name.taken(name, (new_series_index(conn), library.holders), {series_name.series_key(series["id"])})
