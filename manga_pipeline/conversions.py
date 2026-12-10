"""Adopted files' conversions (SPEC "State") and rebuilds (SPEC "Retroactive updates"): their chapters and links.

`queue` gives a download chapter to each adopted file that is confirmed, in an ok series in scope, not busy and named
by no chapter, in order of series and number, while fewer than export.rewrites_open chapters that replace an adopted
file are open (counted apart from the rewrites; needs_human ones count). It only inserts chapters.

A conversion's download is a hard link to its library file, <paths.staging>/adopted/<published file id>/<file name>:
`link` makes it for the discover stage, before the download is read; `clean_links` removes the link folders no open
chapter's download is in. Only `intake` runs them, on the LXC, where staging and the library are 1 filesystem.

`rebuild` gives a pipeline file (or a converted adopted one) a rebuild: the same chapter, whose download is a hard link
to the file's original in retention, named as that download was (<source name><suffix>), so discover parses the
identity its first publish had. `download_chapters` finds a file's download chapters by name.
"""

import logging
import os
import shutil
import stat
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from manga_pipeline import archive, comicinfo, config, db, errors, names, rewrite, strip, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import offer

log = logging.getLogger(__name__)

FOLDER = workflow.LINK_FOLDER  # below paths.staging: the link folders
# The chapters that replace an adopted file and are not done (needs_human ones included): the count the cap compares.
OPEN = sql.SQL("status <> 'done' AND {}").format(workflow.REPLACES_ADOPTED.format(c=sql.Identifier("chapter")))
# An adopted file p of series s that gets a conversion: confirmed, not busy, named by no chapter, its series ok and in
# scope (workflow.SCOPE's parameters).
CANDIDATE = sql.SQL("""p.origin = 'library' AND p.state = 'confirmed' AND NOT {busy}
    AND NOT EXISTS (SELECT 1 FROM chapter n WHERE n.published_file_id = p.id)
    AND s.status = 'ok' AND {scope}""").format(busy=rewrite.BUSY.format(p=sql.Identifier("p")), scope=workflow.SCOPE)


@dataclass
class Queued:
    """What queue did, per series id: conversions queued, and files left because the cap was full."""

    queued: Counter[int] = field(default_factory=Counter)
    left: Counter[int] = field(default_factory=Counter)


def queue(cfg: config.Config, conn: db.Connection, series: Sequence[int] | None = None) -> Queued:
    """Give a conversion chapter to each candidate adopted file (CANDIDATE), while the cap has room.

    In order of series id, then chapter number; with `series` (series ids), only those series, in that order, then by
    number. Each file gets 1 short transaction (the database-wide write lock), touching no share: it re-checks the file
    and that fewer than export.rewrites_open chapters are OPEN, then inserts the chapter, ready at discover, its
    download its link (discover makes it). It stops at the first file the cap refuses.
    """
    cap = cfg["export"]["rewrites_open"]
    params: dict[str, object] = {**workflow.scope_params(cfg), "series": None if series is None else list(series)}
    files = conn.execute(
        sql.SQL("""SELECT p.id, p.series_id FROM published_file p JOIN series s ON s.id = p.series_id
        WHERE {candidate} AND (%(series)s::bigint[] IS NULL OR p.series_id = ANY(%(series)s::bigint[]))
        ORDER BY array_position(%(series)s::bigint[], p.series_id), p.series_id,
            p.comicinfo_number::double precision, p.id""").format(candidate=CANDIDATE),
        params,
    ).fetchall()
    done = Queued()
    for i, file in enumerate(files):
        with db.transaction(conn):
            full = db.one_row(conn, sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(OPEN))[0] >= cap
            if not full:
                done.queued[file["series_id"]] += _insert(cfg, conn, file["id"], params)
        if full:
            done.left.update(f["series_id"] for f in files[i:])
            break
    if done.queued or done.left:
        opened = db.one_row(conn, sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(OPEN))[0]
        log.info(
            "conversions: %d queued; %d adopted file(s) left: %d conversions and rebuilds are open, the cap "
            "is %d (export.rewrites_open)",
            done.queued.total(),
            done.left.total(),
            opened,
            cap,
        )
    return done


def _insert(cfg: config.Config, conn: db.Connection, file_id: int, params: dict[str, object]) -> int:
    """Insert the file's conversion chapter if it is still a candidate; return 1 when inserted, else 0."""
    row = conn.execute(
        sql.SQL("""SELECT p.* FROM published_file p JOIN series s ON s.id = p.series_id
        WHERE p.id = %(file)s AND {candidate}""").format(candidate=CANDIDATE),
        {**params, "file": file_id},
    ).fetchone()
    if row is None:  # taken, converted or held meanwhile
        return 0
    new = workflow.NewChapter(
        row["series_id"],
        row["identity"],
        config.to_stored(cfg, link_path(cfg, row)),
        suwayomi_chapter_id=None,
        source=None,
        source_url=None,
        published_file_id=row["id"],
    )
    return int(workflow.add_chapter(conn, new) is not None)


def link_path(cfg: config.Config, file: db.Row) -> Path:
    """Return a published file's link: <paths.staging>/adopted/<its id>/<its file name>."""
    name = PurePosixPath(file["library_path"]).name
    return config.abs_path(cfg["paths"]["staging"]) / FOLDER / str(file["id"]) / name


def link(ctx: workflow.Context, chapter: db.Row) -> str | None:
    """Make the chapter's download, a hard link; return None once linked, else why it cannot be.

    An adopted file's conversion links the library file; any other file's (a rebuild) links its original, never the
    published file. A file at the link path that is the source is kept; any other file there is removed unread;
    anything that is not a file is a link error, never removed. A missing source, or a link that cannot be made, gives
    the reason. A dropped share raises Unreachable("share").
    """
    file_id = chapter["published_file_id"]
    file = db.one_row(ctx.conn, "SELECT library_path, origin, original FROM published_file WHERE id = %s", (file_id,))
    if file["origin"] == "library":
        what, stored = "the adopted file", file["library_path"]
    elif file["original"] is None:
        return f"published file {file_id} records no original: a rebuild never links the published file"
    else:
        what, stored = "the original", file["original"]
    source = config.to_local(ctx.cfg, stored)
    target = config.to_local(ctx.cfg, chapter["download_path"])
    try:
        with workflow.share_errors():
            if not errors.exists(source):
                return f"{what} {stored} is missing"
            return _link(ctx, chapter, source, target)
    except OSError as e:
        return f"{what} {stored} cannot be linked as {chapter['download_path']}: {e}"


def _link(ctx: workflow.Context, chapter: db.Row, source: Path, target: Path) -> str | None:
    try:
        mode = target.lstat().st_mode
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        mode = None
    if mode is not None:
        if not stat.S_ISREG(mode):
            return f"{chapter['download_path']} is not a file: a link error (nothing there was removed)"
        if target.samefile(source):
            return None
    workflow.holds_claim(ctx, chapter)
    if mode is not None:
        target.unlink()  # another file: never read
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)
    return None


def clean_links(cfg: config.Config, conn: db.Connection) -> None:
    """Remove the link folders that no open chapter's download is in, outside any transaction.

    A folder is removed with what it holds; an entry that cannot be removed is logged and left for the next run. A
    dropped share raises Unreachable("share").
    """
    root = config.abs_path(cfg["paths"]["staging"]) / FOLDER
    with workflow.share_errors():
        if not errors.exists(root):
            return
        entries = sorted(root.iterdir())
    downloads = conn.execute("SELECT download_path FROM chapter WHERE status <> 'done' AND download_path IS NOT NULL")
    kept = {str(PurePosixPath(row[0]).parent) for row in downloads}
    for entry in entries:
        if config.to_stored(cfg, entry) in kept:
            continue
        try:
            with workflow.share_errors():
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)  # a link is a name: removing it leaves the library file
                else:
                    entry.unlink()
        except OSError as e:
            log.warning("conversions: %s not removed, tried again next run: %s", entry, e)
        else:
            log.info("conversions: removed %s: no open chapter's download is in it", entry)


class NotQueuedError(Exception):
    """A file `rewrite rebuild` named was not queued (exit 1); each is listed with why."""


def download_chapters(conn: db.Connection, series_id: int) -> dict[str, list[db.Row]]:
    """Return the series' done download chapters, not dropped, by their download's stem, newest first."""
    query = sql.SQL(
        """SELECT id, download_path, content_digest, source, source_url, suwayomi_chapter_id FROM chapter
        WHERE series_id = %s AND kind = 'download' AND status = 'done' AND download_path IS NOT NULL
            AND content_digest IS NOT NULL AND {not_dropped}
        ORDER BY id DESC"""
    ).format(not_dropped=workflow.NOT_DROPPED)
    rows = conn.execute(query, (series_id,)).fetchall()
    by_stem: dict[str, list[db.Row]] = {}
    for r in rows:
        by_stem.setdefault(PurePosixPath(r["download_path"]).stem, []).append(r)
    return by_stem


def rebuild_link_path(cfg: config.Config, file: db.Row) -> Path:
    """Return a rebuild's link: <paths.staging>/adopted/<file id>/<its source name><its original's suffix>."""
    suffix = PurePosixPath(file["original"]).suffix
    return config.abs_path(cfg["paths"]["staging"]) / FOLDER / str(file["id"]) / f"{file['source_name']}{suffix}"


# A file f of series s a rebuild may take now but for its original (workflow.SCOPE's parameters).
REBUILD_TAKES = sql.SQL("""f.origin = 'pipeline' AND f.state = 'confirmed' AND f.joined_parts IS NULL
    AND NOT {busy} AND s.status = 'ok' AND {scope}""").format(
    busy=rewrite.BUSY.format(p=sql.Identifier("f")), scope=workflow.SCOPE
)
# A file f of series s a rebuild may take now (SPEC "Retroactive updates").
REBUILDABLE = sql.SQL("f.original IS NOT NULL AND {}").format(REBUILD_TAKES)


def rebuild(
    cfg: config.Config, conn: db.Connection, file_ids: Sequence[int], offers: Sequence[int] = ()
) -> tuple[list[str], list[str]]:
    """Give each named file a rebuild; return ([queued file: its chapter], [listed file: why]).

    Each file's share reads come first, outside any transaction; then 1 transaction re-checks it and inserts its
    chapter. offers: pages of the original (archive order, from 0) recorded as `junk offer`s of each rebuild chapter in
    that transaction (SPEC "Junk decisions", Decision commands). A dropped share raises Unreachable("share");
    ValueError for a negative or repeated page.
    """
    if any(p < 0 for p in offers) or len(set(offers)) != len(offers):
        msg = f"offered pages must be distinct and count from 0: {list(offers)}"
        raise ValueError(msg)
    queued, listed, seen = list[str](), list[str](), set[int]()
    chapters_cache: dict[int, dict[str, list[db.Row]]] = {}
    for file_id in file_ids:
        if file_id in seen:
            listed.append(f"file {file_id}: named twice")
            continue
        seen.add(file_id)
        chapter_id, why = _rebuild_one(cfg, conn, file_id, sorted(offers), chapters_cache)
        if chapter_id is not None:
            pages = f", offered pages {', '.join(map(str, sorted(offers)))}" if offers else ""
            queued.append(f"file {file_id}: rebuild chapter {chapter_id}{pages}")
        else:
            listed.append(f"file {file_id}: {why}")
    if queued:
        log.info("rebuilds: %d queued", len(queued))
    return queued, listed


def _rebuild_one(
    cfg: config.Config,
    conn: db.Connection,
    file_id: int,
    offers: Sequence[int],
    chapters_cache: dict[int, dict[str, list[db.Row]]],
) -> tuple[int | None, str]:
    """Queue 1 file's rebuild with its offers; return (its chapter, "") when queued, else (None, why not)."""
    file = conn.execute("SELECT * FROM published_file WHERE id = %s", (file_id,)).fetchone()
    why = None if file is None else _lasting(file)
    if file is None or why is not None:
        return None, why or "no such published file"
    original = config.to_local(cfg, file["original"])
    digest, why = _read_original(original, file, offers)
    if why is not None:
        return None, why
    sid = file["series_id"]
    if sid not in chapters_cache:
        chapters_cache[sid] = download_chapters(conn, sid)
    named = [c for c in chapters_cache[sid].get(file["source_name"], []) if c["source"] == file["source"]]
    chapter = named[0] if named else None
    params: dict[str, object] = {**workflow.scope_params(cfg), "file": file_id, "original": file["original"]}
    with db.transaction(conn):
        ok = conn.execute(
            sql.SQL("""SELECT 1 FROM published_file f JOIN series s ON s.id = f.series_id
            WHERE f.id = %(file)s AND f.original = %(original)s AND {rebuildable}""").format(rebuildable=REBUILDABLE),
            params,
        ).fetchone()
        if ok is None:
            return None, _passing(cfg, conn, file_id, offers)
        if offers and offer.series_layout(conn, file["series_id"]) == "strip":
            return None, "its series is a strip: junk cut cuts strips (no page is offered)"
        new = workflow.NewChapter(
            file["series_id"],
            file["identity"],
            config.to_stored(cfg, rebuild_link_path(cfg, file)),
            suwayomi_chapter_id=None if chapter is None else chapter["suwayomi_chapter_id"],
            source=file["source"],
            source_url=None if chapter is None else chapter["source_url"],
            published_file_id=file_id,
        )
        chapter_id = workflow.add_chapter(conn, new)
        if chapter_id is None:
            return None, "queued"
        for page in offers:  # a new chapter: no junk scan to delete
            offer.write_page_offer(conn, chapter_id, digest, page, None)
    try:
        with workflow.share_errors():
            os.utime(original)
    except OSError as e:
        log.warning("rebuild: could not refresh retention mtime of %s: %s", original, e)
    return chapter_id, ""


def _read_original(original: Path, file: db.Row, offers: Sequence[int]) -> tuple[str, str | None]:
    """Read a file's original for its rebuild; return (its content digest when offers, else "", why not or None)."""
    digest = ""
    with workflow.share_errors():
        if not errors.exists(original):
            return digest, f"its original {file['original']} is no longer in retention"
        number = comicinfo.download_number(original)
        parsed = names.identity(names.parse(file["source_name"], number))
        if parsed != file["identity"]:
            why = f"its identity {file['identity']} would be parsed as {parsed} (first published from a re-download)"
            return digest, why
        if offers:
            try:
                digest, bad = _offered_pages(original, offers)
            except archive.UNREADABLE as e:
                return digest, f"its original cannot be read ({e}): nothing queued"
            if bad:
                return digest, bad
    return digest, None


def _offered_pages(original: Path, offers: Sequence[int]) -> tuple[str, str | None]:
    """Return (the original's content digest, why an offered page can be no unit (out of range, cover-named) or None).

    The digest is the rebuild's own (its download is a link of the original), as discover will store it.
    archive.UNREADABLE for an archive that cannot be read.
    """
    with zipfile.ZipFile(original) as z:
        pages = archive.archive_pages(z.namelist())
        content = set(strip.content_indexes(pages))
        for p in offers:
            if p >= len(pages):
                return "", f"offered page {p} is out of range (0..{len(pages) - 1}): nothing queued"
            if p not in content:
                return "", f"offered page {p} is a cover page, never junk-checked: nothing queued"
        return archive.sha1s_digest([archive.sha1(z.read(n)) for n in pages]), None


def _lasting(file: db.Row) -> str | None:
    """Return why a file can never be rebuilt as it is, else None."""
    if file["origin"] != "pipeline":
        return f"origin {file['origin']}: only a pipeline file is rebuilt"
    if file["state"] != "confirmed":
        return "not confirmed yet"
    if file["joined_parts"] is not None:
        return "a joined file: no single original"
    if file["original"] is None:
        return "no original recorded"
    if file["source_name"] is None:
        return "no source name recorded: its download's name is unknown"
    return None


def _passing(cfg: config.Config, conn: db.Connection, file_id: int, offers: Sequence[int]) -> str:
    """Return why a file a rebuild could take is not taken now (its row re-read in the caller's transaction).

    With offers, an open rebuild is named: its offers are made with `junk offer` once discover read it.
    """
    row = conn.execute(
        sql.SQL("""SELECT f.*, s.status AS series_status, {scope} AS in_scope,
            (SELECT min(c.id) FROM chapter c WHERE c.published_file_id = f.id AND c.status <> 'done'
                AND {rebuild}) AS rebuilding,
            (SELECT c.stage FROM chapter c WHERE c.published_file_id = f.id AND c.status <> 'done'
                AND {rebuild} ORDER BY c.id LIMIT 1) AS rebuilding_stage,
            {busy} AS busy
        FROM published_file f JOIN series s ON s.id = f.series_id WHERE f.id = %(file)s""").format(
            scope=workflow.SCOPE,
            rebuild=workflow.REBUILD.format(c=sql.Identifier("c")),
            busy=rewrite.BUSY.format(p=sql.Identifier("f")),
        ),
        {**workflow.scope_params(cfg), "file": file_id},
    ).fetchone()
    if row is None:  # a join removed it since it was read
        return "no such published file"
    if row["rebuilding"] is not None:
        return _open_rebuild(row) if offers else "queued"
    if row["series_status"] != "ok" or not row["in_scope"]:
        return f"its series is {row['series_status']}" if row["in_scope"] else "its series is out of scope"
    if row["busy"]:
        return "busy"
    return _lasting(row) or "changed since it was read: name it again"


def _open_rebuild(row: db.Row) -> str:
    """Return how an offer reaches a file's open rebuild: `junk offer` before junk, else a rebuild once it is done."""
    open_ = row["rebuilding"]
    if row["rebuilding_stage"] not in offer.STAGES:
        return f"a rebuild is open past junk: chapter {open_} (rebuild again with --offer once it is done)"
    return f"a rebuild is open: chapter {open_} (junk offer {open_} PAGE once discover read it)"
