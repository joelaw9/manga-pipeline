"""`rewrite remove-pages` (SPEC "Retroactive updates", page removal): named pages taken out of a published file.

A person names pages of a pipeline or bulk file of a page-layout series (from 0, the library file's archive order).
The database checks first; then the library file is read (the pages, its ComicInfo.xml) and Kavita's entry for it;
then the copy without those pages is written to staging (`rewrite.copy_replacing`: every other member byte for byte,
its Page entries renumbered, PageCount set) and queued on the file's row in 1 transaction that checks the file again,
as a restore is queued (`restore`). `rewrite.finish` swaps it in and `rewrite._settle` records it as a replace, so
`rewrite restore` puts the pages back. `--dry-run` (`preview`) writes the named pages and their neighbours as PNG.
"""

import contextlib
import logging
import shutil
import uuid
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from manga_pipeline import archive, comicinfo, config, db, errors, images, rewrite, rewrite_covers, workflow
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.db import sql

log = logging.getLogger(__name__)

ORIGINS = ("pipeline", "bulk")  # an adopted file (origin library) is replaced by its conversion
# What a replace or rewrite settled between the command's reads changes (a store-mode rewrite may keep the size)
UNCHANGED = (
    "library_path",
    "size",
    "comicinfo_volume",
    "comicinfo_title",
    "cover_state",
    "unedited",
    "previous",
)


class NotQueuedError(Exception):
    """A removal `rewrite remove-pages` was asked for was not queued (exit 1), with why."""


class _Queued(NamedTuple):
    """A removal as queued on its file's row: the staged file, its size, Kavita's entry, the pages and the new count.

    new_cover: Kavita's cover image changes (page 0 or a page named as Kavita's cover goes); a library scan keeps a
    re-read chapter's old one (rewrite.refresh_covers).
    """

    staged: str
    size: int
    seen: kavita_client.SeriesFile
    removed: list[int]
    new_pages: int
    new_cover: bool


class _Plan(NamedTuple):
    """What the library file says of a removal: its page names, the removed ones, and the new ComicInfo.xml."""

    pages: list[str]
    removed: list[str]
    xml: bytes


def run(ctx: workflow.Context, file_id: int, pages: Sequence[int]) -> str:
    """Queue the removal of pages from a published file; return the line saying what was queued.

    workflow.Refused at export.retention_days 0 (the version a removal replaces would not be kept); NotQueuedError
    with why when it is not queued; Unreachable from the share or Kavita stops it with nothing queued.
    """
    if ctx.cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: the version a removal replaces would not be kept"
        raise workflow.Refused(msg)
    cfg, conn = ctx.cfg, ctx.conn
    first = _checked(cfg, conn, file_id)
    source = config.to_local(cfg, first["library_path"])
    with workflow.share_errors():
        plan = _plan(source, pages)
    seen = _listed(ctx, first, source)
    if seen["pages"] != len(plan.pages):
        msg = f"Kavita lists {seen['pages']} pages, the library file holds {len(plan.pages)}: let Kavita read it first"
        raise NotQueuedError(msg)
    staged = config.abs_path(cfg["paths"]["staging"]) / f"remove-{file_id}-{uuid.uuid4().hex}.cbz"
    removed = sorted(pages)
    try:
        with workflow.share_errors():
            size = rewrite.copy_replacing(source, staged, archive.COMICINFO, plan.xml, omit=set(plan.removed))
        with db.transaction(conn):
            now = _rechecked(cfg, conn, first)
            new_cover = 0 in removed or any(archive.is_cover_name(n) for n in plan.removed)
            queued = _Queued(
                config.to_stored(cfg, staged), size, seen, removed, len(plan.pages) - len(removed), new_cover
            )
            _queue(conn, now["id"], queued)
    except BaseException:
        with contextlib.suppress(OSError):  # a share that dropped: the orphan goes at clean_staging's 24 h
            staged.unlink(missing_ok=True)
        raise
    log.info("remove-pages: %s: pages %s queued for removal", first["library_path"], removed)
    return f"file {file_id}: removing {len(removed)} page(s): {', '.join(plan.removed)}"


def preview(cfg: config.Config, conn: db.Connection, file_id: int, pages: Sequence[int]) -> list[str]:
    """Write each named page and its neighbours as PNG under <paths.scratch>/remove-pages/<file id>/; return the lines.

    1 line per page written: its index, member name and PNG path, a named page marked `*`. Queues nothing.
    """
    file = _checked(cfg, conn, file_id)
    source = config.to_local(cfg, file["library_path"])
    out = config.abs_path(cfg["paths"]["scratch"]) / "remove-pages" / str(file_id)
    with workflow.share_errors():  # the share's reads; the PNGs go to the local scratch folder
        plan = _plan(source, pages)
        shown = sorted({i for p in pages for i in (p - 1, p, p + 1) if 0 <= i < len(plan.pages)})
        with zipfile.ZipFile(source) as z:
            data = {i: z.read(plan.pages[i]) for i in shown}
    shutil.rmtree(out, ignore_errors=True)  # an earlier preview's pages go once these are known good
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i in shown:
        png = out / f"{i:04d}.png"
        images.save_png(images.open_image(data[i])[0], png)
        lines.append(f"{'*' if i in pages else ' '} {i} {plan.pages[i]} {png}")
    return lines


def _checked(cfg: config.Config, conn: db.Connection, file_id: int) -> db.Row:
    """Return the file's row with its series' fields once the database checks pass, else raise NotQueuedError."""
    file = conn.execute(
        sql.SQL("""SELECT f.*, s.status AS series_status, s.kavita_series_id AS kid, {scope} AS in_scope,
            c.layout, {busy} AS busy
        FROM published_file f JOIN series s ON s.id = f.series_id
            LEFT JOIN series_conversion c ON c.series_id = f.series_id
        WHERE f.id = %(file)s""").format(scope=workflow.SCOPE, busy=rewrite.BUSY.format(p=sql.Identifier("f"))),
        {**workflow.scope_params(cfg), "file": file_id},
    ).fetchone()
    if file is None:
        msg = "no such published file"
        raise NotQueuedError(msg)
    why = _why(file)
    if why is not None:
        raise NotQueuedError(why)
    return file


def _rechecked(cfg: config.Config, conn: db.Connection, first: db.Row) -> db.Row:
    """Return the file's row read again inside the queuing transaction, checked as at first and unchanged since.

    A replace settled meanwhile leaves the file busy (its Kavita wait, rewrite.BUSY); the size is a backstop. The idle
    lock keeps series rename and state reset out meanwhile.
    """
    now = _checked(cfg, conn, first["id"])
    if any(now[c] != first[c] for c in UNCHANGED):
        msg = "changed since it was read (a rewrite settled meanwhile): name it again"
        raise NotQueuedError(msg)
    return now


def _why(file: db.Row) -> str | None:
    """Return why the file's pages cannot be removed now, from the database alone; None when they can."""
    return _file_why(file) or _series_why(file)


def _file_why(file: db.Row) -> str | None:
    """Return why the file itself stops a removal now, else None."""
    if file["state"] != "confirmed":
        return "not confirmed yet"
    if file["origin"] not in ORIGINS:
        return f"origin {file['origin']}: an adopted file is replaced by its conversion"
    if file["busy"]:
        return "busy with a change (an open chapter, a rewrite, join or copy, a Kavita wait or a cover refresh)"
    return None


def _series_why(file: db.Row) -> str | None:
    """Return why the file's series stops a removal now, else None."""
    if file["series_status"] != "ok" or not file["in_scope"]:
        return f"its series is {file['series_status']}" if file["in_scope"] else "its series is out of scope"
    if file["kid"] is None:
        return "its series is not in Kavita"
    if file["layout"] != "pages":
        return f"its series' layout is {file['layout']}, not pages: junk cut cuts strips"
    return None


def _plan(source: Path, pages: Sequence[int]) -> _Plan:
    """Read the library file: its page names, the removed ones and the ComicInfo.xml without them. NotQueuedError."""
    if not errors.exists(source):
        msg = f"its library file {source} is missing"
        raise NotQueuedError(msg)
    try:
        with zipfile.ZipFile(source) as z:
            names = archive.archive_pages(z.namelist())
            old = archive.read_comicinfo_zip(z)
    except archive.UNREADABLE as e:
        msg = f"its library file {source} cannot be read: {e}"
        raise NotQueuedError(msg) from e
    bad = _bad_pages(names, pages)
    if bad is not None:
        raise NotQueuedError(bad)
    if old is None:
        msg = f"its library file {source} holds no ComicInfo.xml"
        raise NotQueuedError(msg)
    gone = set(pages)
    try:
        fields = comicinfo.valid_fields(old)
        entries = renumbered(comicinfo.read_pages(old), gone)
        xml = comicinfo.build(fields | {"PageCount": str(len(names) - len(gone))}, entries)
    except comicinfo.UNPARSEABLE as e:
        msg = f"its ComicInfo.xml cannot be rebuilt: {e}"
        raise NotQueuedError(msg) from e
    return _Plan(names, [names[i] for i in sorted(gone)], xml)


def _bad_pages(names: list[str], pages: Sequence[int]) -> str | None:
    """Return why the named pages cannot be removed from a file holding these page names; None when they can."""
    if not pages:
        return "no page named"
    if len(set(pages)) != len(pages):
        return f"a page named twice: {list(pages)}"
    outside = [p for p in pages if not 0 <= p < len(names)]
    if outside:
        return f"page(s) {outside} outside 0..{len(names) - 1}"
    covers = [p for p in pages if rewrite_covers.is_cover(names[p])]
    if covers:
        named = ", ".join(names[p] for p in covers)
        return f"page(s) {covers} are volume covers ({named}): covers are the cover rewrite's"
    if all(i in pages or rewrite_covers.is_cover(n) for i, n in enumerate(names)):
        return "no content page would remain"
    return None


def renumbered(entries: list[dict[str, str]], gone: set[int]) -> list[dict[str, str]]:
    """Return a file's Page entries without the removed pages' (gone), each later index less those removed before it.

    ValueError for an entry whose Image is not a page index.
    """
    out: list[dict[str, str]] = []
    for e in entries:
        index = int(e["Image"])
        if index in gone:
            continue
        out.append(e | {"Image": str(index - sum(1 for g in gone if g < index))})
    return out


def _listed(ctx: workflow.Context, file: db.Row, source: Path) -> kavita_client.SeriesFile:
    """Return Kavita's entry of the file, else raise NotQueuedError. Unreachable stops the command."""
    try:
        listing = ctx.kavita.series_files(file["kid"])
    except http.HttpError as e:
        msg = f"Kavita refused its series {file['kid']}: {e}"
        raise NotQueuedError(msg) from e
    seen = next((f for f in listing if f["path"] == source), None)
    if seen is None:
        msg = "Kavita does not list it"
        raise NotQueuedError(msg)
    return seen


def _queue(conn: db.Connection, file_id: int, q: _Queued) -> None:
    """Write the queued removal on the file's row (rewrite.publish_run's columns), inside the caller's transaction."""
    read = q.seen["pages_read"]
    db.one_row(
        conn,
        """UPDATE published_file SET pending_path = library_path, pending_staged = %s, pending_size = %s,
            pending_volume = comicinfo_volume, pending_volume_source = volume_source, pending_cover = NULL,
            pending_step = 0, pending_attempts = 0, carry_pages_read = %s, carry_old_pages = %s,
            carry_new_pages = %s, carry_page_shift = %s, carry_kavita_modified = %s, carry_cover = %s,
            pending_title = comicinfo_title, pending_unedited = unedited, pending_removed = %s
        WHERE id = %s AND pending_path IS NULL RETURNING id""",
        (
            q.staged,
            q.size,
            read,
            q.seen["pages"],
            q.new_pages,
            -sum(1 for p in q.removed if p < read),
            q.seen["modified"],
            q.new_cover,
            q.removed,
            file_id,
        ),
    )
