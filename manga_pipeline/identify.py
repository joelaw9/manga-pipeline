"""Series identification (SPEC "Series identification").

Which series a Suwayomi manga's downloads, or a hand-placed download folder's, belong to.

`series_for` (a manga) and `series_for_folder` (a folder no library manga maps to) work through the order the spec
gives and write what they settle (a series row and the manga's or folder's link) in 1 transaction; a match outside
series.only writes nothing. A new series gets its row (origin new, not admitted) and link, and its downloads are not
taken until it is admitted (metadata/admit.py). `link` is `series link`.
"""

import logging
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from manga_pipeline import archive, comicinfo, config, db, errors, kavita_link, names, workflow
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.clients.kavita_match import normalize, series_names
from manga_pipeline.db import sql
from manga_pipeline.metadata import ids as metadata_ids
from manga_pipeline.metadata import search
from manga_pipeline.replies import kavita as kavita_replies
from manga_pipeline.replies import suwayomi as suwayomi_replies

log = logging.getLogger(__name__)
FOLDER_LINK_PARTS = 2  # SOURCE_FOLDER/TITLE_FOLDER


@dataclass(frozen=True)
class NotTaken:
    """The manga's downloads are not processed: out of scope (listed nowhere) or a new series (listed by status)."""

    reason: str
    listed: bool
    series_id: int | None = None


OUT_OF_SCOPE = NotTaken("out of scope", listed=False)


def not_admitted(series_id: int) -> NotTaken:
    """Return the NotTaken marker for a pending new series, carrying its series_id for same-run admission intake."""
    return NotTaken("new series, metadata not fetched yet", listed=True, series_id=series_id)


class KavitaSeries:
    """The library's series, read from Kavita once per run and only when a manga needs them."""

    def __init__(self, ctx: workflow.Context) -> None:
        """Keep the run's context; Kavita is not read until rows() is first called."""
        self._ctx = ctx

    def rows(self) -> list[kavita_replies.Series]:
        """Return the series of kavita.library_id, read from Kavita on the first call only."""
        return kavita_link.listing(self._ctx)


ALL_COLUMNS = sql.SQL("s.*")  # every series column: what _Subject.linked reads by default


@dataclass(frozen=True)
class _Subject:
    """What is linked to a series: a Suwayomi manga or a hand-placed download folder."""

    label: str  # how messages name it
    held_name: str  # a held row's series name
    command: str  # `series link` naming it, before KAVITA_SERIES_ID
    find: sql.SQL  # SQL of its linked series' row: 1 parameter, the key; {columns} picks the series columns
    key: int | str  # the SQL parameter of find: a manga id or a download folder
    # (conn, series_id): store its link, inside the caller's transaction
    write_link: Callable[[db.Connection, int], None]

    def linked(self, conn: db.Connection, columns: sql.Composable = ALL_COLUMNS) -> db.Row | None:
        return conn.execute(self.find.format(columns=columns), (self.key,)).fetchone()


def _manga_subject(manga: suwayomi_replies.Manga) -> _Subject:
    def write(conn: db.Connection, series_id: int) -> None:
        conn.execute(
            """INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, %s, %s, %s)
            ON CONFLICT (manga_id) DO UPDATE SET series_id = excluded.series_id, title = excluded.title""",
            (manga["id"], str(manga["sourceId"]), manga["title"], series_id),
        )

    return _Subject(
        label=f"Suwayomi manga {manga['id']}",
        held_name=manga["title"],
        command=f"series link {manga['id']}",
        find=sql.SQL(
            "SELECT {columns} FROM suwayomi_manga m JOIN series s ON s.id = m.series_id WHERE m.manga_id = %s"
        ),
        key=manga["id"],
        write_link=write,
    )


def _folder_subject(folder: str) -> _Subject:
    def write(conn: db.Connection, series_id: int) -> None:
        conn.execute(
            """INSERT INTO download_folder (folder, series_id) VALUES (%s, %s)
            ON CONFLICT (folder) DO UPDATE SET series_id = excluded.series_id""",
            (folder, series_id),
        )

    return _Subject(
        label=f"download folder {folder!r}",
        held_name=folder.split("/")[1],
        command=f'series link --folder "{folder}"',
        find=sql.SQL("SELECT {columns} FROM download_folder f JOIN series s ON s.id = f.series_id WHERE f.folder = %s"),
        key=folder,
        write_link=write,
    )


def series_for(ctx: workflow.Context, manga: suwayomi_replies.Manga, kavita_series: KavitaSeries) -> db.Row | NotTaken:
    """Return the series row of a library manga, or NotTaken.

    A series row may be needs_human (near or double hit, no usable folder): its chapters are recorded and held.
    """
    conn, cfg = ctx.conn, ctx.cfg
    subject = _manga_subject(manga)
    row = subject.linked(conn)
    by_source_id = row is None
    if by_source_id:
        rows = _by_source_id(conn, source_ids(manga))
        if len(rows) > 1:
            candidates = ", ".join(f"{r['name']} (series {r['id']})" for r in rows)
            return _store_held_series(
                conn, subject, f"{subject.label} has a source id of 2 or more series: {candidates}"
            )
        row = rows[0] if rows else None
    if row is not None:
        if not workflow.row_in_scope(cfg, row):
            return OUT_OF_SCOPE
        if by_source_id:
            with db.transaction(conn):
                subject.write_link(conn, row["id"])
        return _taken(ctx, row)
    return _by_names(ctx, subject, [manga["title"]], kavita_series)


def series_for_folder(
    ctx: workflow.Context, folder: str, paths: Iterable[Path], kavita_series: KavitaSeries
) -> db.Row | NotTaken:
    """Return the series row of a hand-placed download folder ("<source folder>/<title folder>", holding paths).

    Or NotTaken. Found by its stored link, else its title folder's name, else (read only then) the ComicInfo Series its
    files agree on.
    """
    subject = _folder_subject(folder)
    row = subject.linked(ctx.conn)
    if row is not None:
        return _taken(ctx, row) if workflow.row_in_scope(ctx.cfg, row) else OUT_OF_SCOPE
    title = subject.held_name

    def titles() -> Iterator[str]:
        yield title
        series = comicinfo_series(paths)
        if series and series != title:
            yield series

    return _by_names(ctx, subject, titles(), kavita_series)


def link_manga(conn: db.Connection, manga: suwayomi_replies.Manga, series_id: int) -> None:
    """Store a manga's link to a series; inside the caller's transaction."""
    db.require_transaction(conn, "link_manga")
    _manga_subject(manga).write_link(conn, series_id)


def sweep(
    ctx: workflow.Context, library: Iterable[suwayomi_replies.Manga], kavita_series: KavitaSeries
) -> list[suwayomi_replies.Manga]:
    """Link each library manga with no link to its series when steps 2 or 3 find exactly 1.

    SPEC "Series identification"; a near, double or missing hit writes nothing. Returns the manga left unlinked.
    """
    conn = ctx.conn
    linked = {row[0] for row in conn.execute("SELECT manga_id FROM suwayomi_manga")}
    by_key: dict[str, dict[int, kavita_replies.Series]] = {}
    for kseries in kavita_series.rows():
        for key in _strict_keys(kseries):
            by_key.setdefault(key, {})[kseries["id"]] = kseries
    left: list[suwayomi_replies.Manga] = []
    for manga in library:
        if manga["id"] in linked:
            continue
        rows = _by_source_id(conn, source_ids(manga))
        if not rows:
            strict = list(by_key.get(_strict_key(manga["title"]), {}).values()) if _strict_key(manga["title"]) else []
            if len(strict) == 1:
                rows = conn.execute("SELECT * FROM series WHERE kavita_series_id = %s", (strict[0]["id"],)).fetchall()
        if len(rows) == 1 and workflow.row_in_scope(ctx.cfg, rows[0]):
            with db.transaction(conn):
                link_manga(conn, manga, rows[0]["id"])
            log.info(
                "Suwayomi manga %s %r linked to series %s (%s)",
                manga["id"],
                manga["title"],
                rows[0]["id"],
                rows[0]["name"],
            )
        else:
            left.append(manga)
    return left


def comicinfo_series(paths: Iterable[Path]) -> str | None:
    """Return the ComicInfo.xml Series every download that carries a non-empty one and can be read agrees on.

    Else None. A dropped share raises.
    """
    found: set[str] = set()
    for path in paths:
        try:
            xml = archive.read_comicinfo(path)
            name = comicinfo.valid_fields(xml).get("Series", "") if xml else ""
        except (*archive.UNREADABLE, *comicinfo.UNPARSEABLE, OSError) as e:
            # A file this machine cannot read (permissions, held open, gone) says nothing; a failing share ends the run
            if errors.is_share_error(e):
                raise
            continue
        if name:
            found.add(name)
    return found.pop() if len(found) == 1 else None


def _by_names(
    ctx: workflow.Context, subject: _Subject, titles: Iterable[str], kavita_series: KavitaSeries
) -> db.Row | NotTaken:
    """Run step 3 over each title in turn.

    The first with exactly 1 strict hit is the series; else the first near or double hit holds the subject's series
    (needs_human); else a new series (pending: its row and link are stored, its downloads not taken). A held or new
    series is in scope when any title is; its row keeps a second title (a folder's ComicInfo Series) as its alt_name.
    """
    cfg = ctx.cfg
    tried: list[str] = []
    held: str | None = None
    for title in titles:
        tried.append(title)
        strict = [s for s in kavita_series.rows() if _strict_key(title) and _strict_key(title) in _strict_keys(s)]
        if len(strict) == 1:
            found = strict[0]
            if not workflow.in_scope(cfg, series_names(found), found["libraryId"]):
                return OUT_OF_SCOPE
            # An admitted new series Kavita lists now is matched first (it may be this subject's second source); one
            # it lists under a name a still unmatched new series is admitted as is held, not made a second series
            if _strict_keys(found) & kavita_link.attach_all(ctx, kavita_series.rows()):
                reason = (
                    f"{subject.label} {title!r} matches Kavita series {found['name']} ({found['id']}), named as an"
                    " admitted new series not found in Kavita yet"
                )
                return _store_held_series(ctx.conn, subject, reason, tried[1] if len(tried) > 1 else None)
            return _store_kavita_series(ctx, subject, found)
        near = [s for s in kavita_series.rows() if _near(title, s)]
        if held is None and (strict or near):
            kind = "matches 2 or more Kavita series" if strict else "nearly matches"
            candidates = ", ".join(f"{s['name']} (Kavita {s['id']})" for s in strict or near)
            held = f"{subject.label} {title!r} {kind}: {candidates}"
    if not workflow.in_scope(cfg, tried, None):
        return OUT_OF_SCOPE
    alt_name = tried[1] if len(tried) > 1 else None
    if held:
        return _store_held_series(ctx.conn, subject, held, alt_name)
    return not_admitted(_store_new_series(ctx.conn, subject, alt_name))


def _near(title: str, kseries: kavita_replies.Series) -> bool:
    """Return whether a Kavita series is a near hit of the title (D7.18).

    A Kavita name equal to the title under the lenient key, or within search.close's fuzzy ratio of it.
    """
    key = names.key(title)
    return bool(key) and any(key == names.key(n) or search.close(title, n) for n in series_names(kseries))


def _taken(ctx: workflow.Context, row: db.Row) -> db.Row | NotTaken:
    """Return the linked row of a manga or folder, with its folder.

    NotTaken for a pending new series (a held one is returned: its chapters are recorded and held).
    """
    if row["origin"] == "new" and row["admitted_at"] is None and row["status"] == "ok":
        return not_admitted(row["id"])
    return _with_folder(ctx, row)


def source_ids(manga: suwayomi_replies.Manga) -> list[metadata_ids.Pair]:
    """Return the (source, id) pairs a manga carries (SPEC "Source ids": its trackers and its MangaDex URL)."""
    return metadata_ids.suwayomi_ids(manga)


def _by_source_id(conn: db.Connection, pairs: Collection[metadata_ids.Pair]) -> list[db.Row]:
    """Return the series rows holding any of the ids, from any origin; 2 or more is a double hit.

    An id counts as held as metadata_ids.counted says: not when the series holds a differing `human` value for that
    source (an id or metadata_ids.NONE).
    """
    if not pairs:
        return []
    wanted = set(pairs)
    known: dict[int, list[metadata_ids.Known]] = {}
    for r in conn.execute(
        """SELECT series_id, source, origin, source_id FROM series_source_id WHERE series_id IN (
            SELECT series_id FROM series_source_id
            WHERE (source, source_id) IN (SELECT * FROM unnest(%s::text[], %s::text[])))""",
        ([p[0] for p in pairs], [p[1] for p in pairs]),
    ):
        known.setdefault(r["series_id"], []).append((r["source"], r["origin"], r["source_id"]))
    held = sorted(
        sid
        for sid, rows in known.items()
        if any((source, value) in wanted for source, values in metadata_ids.counted(rows).items() for value in values)
    )
    if not held:
        return []
    return conn.execute("SELECT * FROM series WHERE id = ANY(%s) ORDER BY id", (held,)).fetchall()


def _strict_key(name: str) -> str:
    return normalize(name)


def _strict_keys(series: kavita_replies.Series) -> set[str]:
    return {normalize(n) for n in series_names(series)}


def _store_kavita_series(ctx: workflow.Context, subject: _Subject, found: kavita_replies.Series) -> db.Row:
    """Return the series row of a strict Kavita hit.

    The row already holding its Kavita id (another source's manga of the same series), else a new one with its names
    and folder; a series with no usable folder is needs_human.
    """
    conn = ctx.conn
    existing = conn.execute("SELECT id FROM series WHERE kavita_series_id = %s", (found["id"],)).fetchone()
    folder, problem = _folder(ctx, found["id"]) if existing is None else (None, None)
    with db.transaction(conn):
        if existing is None:
            existing = conn.execute("SELECT id FROM series WHERE kavita_series_id = %s", (found["id"],)).fetchone()
        if existing is None:
            series_id = db.one_row(
                conn,
                """INSERT INTO series (name, kavita_series_id, kavita_library_id, folder, origin, localized_name,
                    original_name)
                VALUES (%s, %s, %s, %s, 'kavita', %s, %s) RETURNING id""",
                (
                    found["name"],
                    found["id"],
                    found["libraryId"],
                    folder,
                    found.get("localizedName") or None,
                    found.get("originalName") or None,
                ),
            )[0]
            if problem:
                workflow.needs_human(conn, "series", series_id, problem)
        else:
            series_id = existing[0]
        subject.write_link(conn, series_id)
    return _with_folder(ctx, db.one_row(conn, "SELECT * FROM series WHERE id = %s", (series_id,)))


def _with_folder(ctx: workflow.Context, row: db.Row) -> db.Row:
    """Return the row with its folder.

    A Kavita series' row the library listing stored has none until a download needs it (SPEC "Metadata checks"); one
    Kavita gives no usable folder is needs_human.
    """
    if row["kavita_series_id"] is None or row["folder"] is not None:
        return row
    folder, problem = _folder(ctx, row["kavita_series_id"])
    with db.transaction(ctx.conn):
        if problem is None:
            updated = ctx.conn.execute(
                "UPDATE series SET folder = %s WHERE id = %s AND folder IS NULL RETURNING *", (folder, row["id"])
            ).fetchone()
            return updated or db.one_row(ctx.conn, "SELECT * FROM series WHERE id = %s", (row["id"],))
        workflow.needs_human(ctx.conn, "series", row["id"], problem)
    return db.one_row(ctx.conn, "SELECT * FROM series WHERE id = %s", (row["id"],))


def _folder(ctx: workflow.Context, kavita_series_id: int) -> tuple[str, None] | tuple[None, str]:
    """Return (the series folder in stored form, None) or (None, why it has none)."""
    try:
        return kavita_link.library_folder(ctx.cfg, ctx.kavita.series_folder(kavita_series_id)), None
    except (kavita_client.FolderError, config.PathError, ValueError) as e:
        return None, str(e)


def _store_new_series(conn: db.Connection, subject: _Subject, alt_name: str | None) -> int:
    """Store a pending new series' row (origin new, status ok, not admitted) and the subject's link; return its id."""
    with db.transaction(conn):
        series_id = db.one_row(
            conn,
            "INSERT INTO series (name, alt_name, origin) VALUES (%s, %s, 'new') RETURNING id",
            (subject.held_name, alt_name),
        )[0]
        subject.write_link(conn, series_id)
    log.info(
        "%s: new series %s (%s): admitted after its first metadata check", subject.label, series_id, subject.held_name
    )
    return series_id


def _store_held_series(conn: db.Connection, subject: _Subject, reason: str, alt_name: str | None = None) -> db.Row:
    """Store a needs_human series row for a manga or folder a person must link.

    No Kavita id: in scope as not yet known.
    """
    with db.transaction(conn):
        series_id = db.one_row(
            conn,
            "INSERT INTO series (name, alt_name, origin) VALUES (%s, %s, 'new') RETURNING id",
            (subject.held_name, alt_name),
        )[0]
        workflow.needs_human(
            conn,
            "series",
            series_id,
            f"{reason} -> {subject.command} KAVITA_SERIES_ID, or series new {series_id} [--name NAME]",
        )
        subject.write_link(conn, series_id)
    return db.one_row(conn, "SELECT * FROM series WHERE id = %s", (series_id,))


def _names(folder: Path) -> set[str]:
    """Return the entry names of a folder, spelt as listed."""
    return {p.name for p in folder.iterdir()}


def folder_key(cfg: config.Config, suwayomi: suwayomi_client.Suwayomi, text: str) -> str:
    """Return a hand-placed folder named on the command line ("SOURCE_FOLDER/TITLE_FOLDER") as stored.

    workflow.Refused unless it is 2 folder names that exist under <downloads>/mangas, spelt as listed (a
    case-insensitive share would find another spelling, which discovery never keys by), and no library manga maps to it
    (discovery would never read the link).
    """
    parts = text.split("/")
    if len(parts) != FOLDER_LINK_PARTS or any(part in ("", ".", "..") or "\\" in part for part in parts):
        msg = f"--folder takes SOURCE_FOLDER/TITLE_FOLDER under the downloads' mangas folder: {text}"
        raise workflow.Refused(msg)
    root = config.abs_path(cfg["paths"]["downloads"]) / suwayomi_client.MANGAS_FOLDER
    if not ((root / parts[0]).is_dir() and parts[0] in _names(root) and parts[1] in _names(root / parts[0])):
        msg = f"no download folder {parts[1]!r} in {root / parts[0]} (names are exact)"
        raise workflow.Refused(msg)
    if any(
        (source := m["source"]) is not None and suwayomi_client.download_folders(source, m["title"]) == tuple(parts)
        for m in suwayomi.library_manga()
    ):
        msg = f"a library manga maps to {text}: link that manga (series link MANGA_ID KAVITA_SERIES_ID)"
        raise workflow.Refused(msg)
    return text


def folder_link_subject(cfg: config.Config, suwayomi: suwayomi_client.Suwayomi, folder: str) -> _Subject:
    """Return the hand-placed folder `series link` links, as the command line gives it (folder_key).

    workflow.Refused when the folder does not exist.
    """
    return _folder_subject(folder_key(cfg, suwayomi, folder))


def manga_link_subject(suwayomi: suwayomi_client.Suwayomi, manga_id: int) -> _Subject:
    """Return the manga `series link` links. workflow.Refused when it does not exist."""
    manga = suwayomi.manga(manga_id)
    if manga is None:
        msg = f"Suwayomi holds no manga {manga_id}"
        raise workflow.Refused(msg)
    return _manga_subject(manga)


def link(
    cfg: config.Config, conn: db.Connection, kavita: kavita_client.Kavita, kavita_series_id: int, subject: _Subject
) -> int:
    """Link the subject's downloads to the Kavita series: `series link` (SPEC "Series identification").

    The downloads of the subject (a manga or a hand-placed folder: manga_link_subject, folder_link_subject) belong to
    the Kavita series. The row holding that Kavita id, else the subject's held row, else a new row gets its Kavita id,
    names and folder (refreshed when run again); the subject is linked to it. A held row of the subject (no Kavita id)
    is merged into the Kavita series' row: its chapters and links move there and it is deleted. workflow.Refused when
    the series does not exist, is outside kavita.library_id or has no folder, the subject's row is another Kavita
    series' row that holds chapters, or the subject's row is an admitted new series (its rows, published files included,
    are its own). needs_human is left for `retry --series` to clear. Returns the series id.
    """
    found = _kavita_series(cfg, kavita, kavita_series_id)
    try:
        series_dir = kavita_link.library_folder(cfg, kavita.series_folder(kavita_series_id))
    except (kavita_client.FolderError, config.PathError, ValueError) as e:
        raise workflow.Refused(str(e)) from None
    with db.transaction(conn):
        series_id, converting_held_new = _link_row(conn, subject, kavita_series_id)
        values = (
            found["name"],
            kavita_series_id,
            found["libraryId"],
            series_dir,
            found.get("localizedName") or None,
            found.get("originalName") or None,
        )
        if series_id is None:
            series_id = db.one_row(
                conn,
                """INSERT INTO series (name, kavita_series_id, kavita_library_id, folder, localized_name, original_name,
                    origin)
                VALUES (%s, %s, %s, %s, %s, %s, 'kavita') RETURNING id""",
                values,
            )[0]
        else:
            conn.execute(
                """UPDATE series SET name = %s, kavita_series_id = %s, kavita_library_id = %s, folder = %s,
                    localized_name = %s, original_name = %s, origin = 'kavita',
                    admit_name = NULL, admit_confirmed = false
                WHERE id = %s""",
                (*values, series_id),
            )
            if converting_held_new:
                workflow.move_chapters(conn, series_id, series_id)
                conn.execute("DELETE FROM junk_scan WHERE series_id = %s", (series_id,))
                conn.execute("DELETE FROM series_conversion WHERE series_id = %s", (series_id,))
                conn.execute("DELETE FROM series_calibration WHERE series_id = %s", (series_id,))
        subject.write_link(conn, series_id)
    log.info("%s linked to series %s (Kavita %s)", subject.label, series_id, kavita_series_id)
    return series_id


def _kavita_series(cfg: config.Config, kavita: kavita_client.Kavita, kavita_series_id: int) -> kavita_replies.Series:
    """Return the Kavita series link names.

    workflow.Refused when Kavita holds none or it is outside kavita.library_id.
    """
    found = kavita.series(kavita_series_id)
    if found is None:
        msg = f"Kavita holds no series {kavita_series_id}"
        raise workflow.Refused(msg)
    if found["libraryId"] != cfg["kavita"]["library_id"]:
        msg = (
            f"Kavita series {kavita_series_id} is in library {found['libraryId']}, not kavita.library_id "
            f"{cfg['kavita']['library_id']}"
        )
        raise workflow.Refused(msg)
    return found


def _link_row(conn: db.Connection, subject: _Subject, kavita_series_id: int) -> tuple[int | None, bool]:
    """Return (series_id, converting_held_new) for the series row the link takes (inside link's transaction).

    The row holding the Kavita id (a held row of the subject merged into it), else the subject's row, else None (a new
    row). converting_held_new is True only when a held row without a Kavita id is converted in place. workflow.Refused
    for an admitted new series, or another Kavita series' row that holds chapters.
    """
    by_kavita = conn.execute("SELECT id FROM series WHERE kavita_series_id = %s", (kavita_series_id,)).fetchone()
    by_manga = subject.linked(conn, sql.SQL("s.id, s.kavita_series_id, s.origin, s.admitted_at"))
    if by_manga and by_manga["origin"] == "new" and by_manga["admitted_at"] is not None:
        msg = (
            f"{subject.label} is linked to series {by_manga['id']}, a new series admitted under its own name: "
            f"it is not moved to another series"
        )
        raise workflow.Refused(msg)
    # the subject's row when it is another Kavita series' row
    other = by_manga if by_manga and by_manga["kavita_series_id"] not in (None, kavita_series_id) else None
    if other and conn.execute("SELECT 1 FROM chapter WHERE series_id = %s", (other["id"],)).fetchone():
        msg = (
            f"{subject.label} is linked to series {other['id']} (Kavita {other['kavita_series_id']}), "
            f"which has chapters: they are not moved to another Kavita series"
        )
        raise workflow.Refused(msg)
    if by_kavita and by_manga and by_manga["kavita_series_id"] is None:
        _merge_held(conn, by_manga["id"], by_kavita[0])
    if other:
        by_manga = None  # its row stays the other series'; the manga or folder alone moves
    converting_held_new = by_kavita is None and by_manga is not None
    return (by_kavita or by_manga or [None])[0], converting_held_new


def _merge_held(conn: db.Connection, held_id: int, series_id: int) -> None:
    """Move a held row's chapters, links and human ids to the series row, and delete it (inside link's transaction).

    Its chapters (workflow.move_chapters), handled chapters, manga and folder links and the ids a person set move; its
    other Phase 7 rows go with it (ON DELETE CASCADE). A held row is never admitted, so it publishes nothing; its
    stale junk scans, layout and calibration are dropped. A human id the series row already holds is kept once; a
    different one is then a disagreement (SPEC "Source ids").
    """
    workflow.move_chapters(conn, held_id, series_id)
    conn.execute("UPDATE handled_chapter SET series_id = %s WHERE series_id = %s", (series_id, held_id))
    conn.execute("UPDATE suwayomi_manga SET series_id = %s WHERE series_id = %s", (series_id, held_id))
    conn.execute("UPDATE download_folder SET series_id = %s WHERE series_id = %s", (series_id, held_id))
    conn.execute(
        """INSERT INTO series_source_id (series_id, source, origin, source_id)
        SELECT %s, source, origin, source_id FROM series_source_id WHERE series_id = %s AND origin = 'human'
        ON CONFLICT DO NOTHING""",
        (series_id, held_id),
    )
    conn.execute("DELETE FROM junk_scan WHERE series_id = %s", (held_id,))
    conn.execute("DELETE FROM series_conversion WHERE series_id = %s", (held_id,))
    conn.execute("DELETE FROM series_calibration WHERE series_id = %s", (held_id,))
    conn.execute("DELETE FROM series WHERE id = %s", (held_id,))
    log.info("held series %s merged into series %s", held_id, series_id)
