"""Adopted files' conversions (SPEC "State") and rebuilds (SPEC "Retroactive updates"): their chapters and links.

`queue` gives a download chapter to each adopted file that is confirmed, in an ok series in scope, not busy and named
by no chapter, in order of series and number, while fewer than export.rewrites_open chapters that replace an adopted
file are open (counted apart from the rewrites; needs_human ones count). It only inserts chapters.

A conversion's download is a hard link to its library file, <paths.staging>/adopted/<published file id>/<file name>:
`link` makes it for the discover stage, before the download is read; `clean_links` removes the link folders no open
chapter's download is in. Only `intake` runs them, on the LXC, where staging and the library are 1 filesystem.

`rebuild` gives a pipeline or bulk file (or a converted adopted one) a rebuild, or an adopted file whose every chapter
ended "dropped by a person" another conversion: a download chapter whose download is a hard link to the file's original
in retention named as that download was (<source name><suffix>), or (for an adopted file) to its library file under its
own name. `download_chapters` finds a file's download chapters by name.
"""

import logging
import os
import shutil
import stat
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple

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


class Queued(NamedTuple):
    """What queue did: conversions queued, and files left because the cap was full."""

    queued: int
    left: int


def queue(cfg: config.Config, conn: db.Connection) -> Queued:
    """Give a conversion chapter to each candidate adopted file (CANDIDATE), while the cap has room.

    In order of series id, then chapter number. Each file gets 1 short transaction (the database-wide write lock),
    touching no share: it re-checks the file and that fewer than export.rewrites_open chapters are OPEN, then inserts
    the chapter, ready at discover, its download its link (discover makes it). It stops at the first file the cap
    refuses.
    """
    cap = cfg["export"]["rewrites_open"]
    params: dict[str, object] = {**workflow.scope_params(cfg)}
    files = conn.execute(
        sql.SQL("""SELECT p.id FROM published_file p JOIN series s ON s.id = p.series_id
        WHERE {candidate}
        ORDER BY p.series_id, p.comicinfo_number::double precision, p.id""").format(candidate=CANDIDATE),
        params,
    ).fetchall()
    queued = left = 0
    for i, file in enumerate(files):
        with db.transaction(conn):
            full = db.one_row(conn, sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(OPEN))[0] >= cap
            if not full:
                queued += _insert(cfg, conn, file["id"], params)
        if full:
            left = len(files) - i
            break
    if queued or left:
        opened = db.one_row(conn, sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(OPEN))[0]
        log.info(
            "conversions: %d queued; %d adopted file(s) left: %d conversions and rebuilds are open, the cap "
            "is %d (export.rewrites_open)",
            queued,
            left,
            opened,
            cap,
        )
    return Queued(queued, left)


def _conversion_chapter(cfg: config.Config, file: db.Row) -> workflow.NewChapter:
    """Build the download chapter for an adopted file's conversion."""
    return workflow.NewChapter(
        file["series_id"],
        file["identity"],
        config.to_stored(cfg, link_path(cfg, file)),
        suwayomi_chapter_id=None,
        source=None,
        source_url=None,
        published_file_id=file["id"],
    )


def _insert(cfg: config.Config, conn: db.Connection, file_id: int, params: dict[str, object]) -> int:
    """Insert the file's conversion chapter if it is still a candidate; return 1 when inserted, else 0."""
    row = conn.execute(
        sql.SQL("""SELECT p.* FROM published_file p JOIN series s ON s.id = p.series_id
        WHERE p.id = %(file)s AND {candidate}""").format(candidate=CANDIDATE),
        {**params, "file": file_id},
    ).fetchone()
    if row is None:  # taken, converted or held meanwhile
        return 0
    return int(workflow.add_chapter(conn, _conversion_chapter(cfg, row)) is not None)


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
    removed = 0
    try:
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
                removed += 1
    finally:
        if removed:
            log.info("conversions: removed %d unused link folder(s)", removed)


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
REBUILD_TAKES = sql.SQL("""f.origin IN ('pipeline', 'bulk') AND f.state = 'confirmed' AND f.joined_parts IS NULL
    AND NOT {busy} AND s.status = 'ok' AND {scope}""").format(
    busy=rewrite.BUSY.format(p=sql.Identifier("f")), scope=workflow.SCOPE
)
# An adopted file f of series s whose every chapter ended "dropped by a person" (SPEC "Retroactive updates").
_DROPPED_ADOPTED = sql.SQL("""f.origin = 'library' AND f.state = 'confirmed' AND f.joined_parts IS NULL
    AND NOT {busy} AND s.status = 'ok' AND {scope}
    AND EXISTS (SELECT 1 FROM chapter c WHERE c.published_file_id = f.id)
    AND NOT EXISTS (SELECT 1 FROM chapter c WHERE c.published_file_id = f.id
        AND (c.status <> 'done' OR c.last_error IS DISTINCT FROM {dropped}))""").format(
    busy=rewrite.BUSY.format(p=sql.Identifier("f")),
    scope=workflow.SCOPE,
    dropped=sql.Literal(workflow.DROPPED_BY_PERSON),
)
# A file f of series s a rebuild may take now (SPEC "Retroactive updates").
REBUILDABLE = sql.SQL("((f.original IS NOT NULL AND {takes}) OR ({adopted}))").format(
    takes=REBUILD_TAKES, adopted=_DROPPED_ADOPTED
)


type RebuildStatus = Literal["queued", "cap", "skip", "unrebuildable"]


class _RebuildOpts(NamedTuple):
    cap: int | None = None
    after_insert: Callable[[db.Connection, int], object] | None = None


def rebuild(
    cfg: config.Config,
    conn: db.Connection,
    file_ids: Sequence[int],
    offers: Sequence[int] = (),
    *,
    after_insert: Callable[[db.Connection, int], object] | None = None,
) -> tuple[list[str], list[str]]:
    """Give each named file a rebuild; return ([queued file: its chapter], [listed file: why]).

    Each file's share reads come first, outside any transaction; then 1 transaction re-checks it and inserts its
    chapter. offers: pages of the original (archive order, from 0) recorded as `junk offer`s of each rebuild chapter in
    that transaction (SPEC "Junk decisions", Decision commands). after_insert: optional hook run inside that same
    transaction right after the chapter and offers are inserted. A dropped share raises Unreachable("share");
    ValueError for a negative or repeated page.
    """
    if any(p < 0 for p in offers) or len(set(offers)) != len(offers):
        msg = f"offered pages must be distinct and count from 0: {list(offers)}"
        raise ValueError(msg)
    queued, listed, seen = list[str](), list[str](), set[int]()
    chapters_cache: dict[int, dict[str, list[db.Row]]] = {}
    opts = _RebuildOpts(after_insert=after_insert)
    for file_id in file_ids:
        if file_id in seen:
            listed.append(f"file {file_id}: named twice")
            continue
        seen.add(file_id)
        chapter_id, _status, why = _rebuild_one(cfg, conn, file_id, (sorted(offers), chapters_cache), opts)
        if chapter_id is not None:
            pages = f", offered pages {', '.join(map(str, sorted(offers)))}" if offers else ""
            queued.append(f"file {file_id}: rebuild chapter {chapter_id}{pages}")
        else:
            listed.append(f"file {file_id}: {why}")
    if queued:
        log.info("rebuilds: %d queued", len(queued))
    return queued, listed


class ReachRebuildOpts(NamedTuple):
    """Options for `rebuild_for_reach`: cap, atomic `after_insert` hook, and optional shared chapter cache."""

    cap: int
    after_insert: Callable[[db.Connection, int], object]
    chapters_cache: dict[int, dict[str, list[db.Row]]] | None = None


def rebuild_for_reach(
    cfg: config.Config,
    conn: db.Connection,
    file_id: int,
    opts: ReachRebuildOpts,
) -> tuple[RebuildStatus, str]:
    """Queue 1 `reach`-driven rebuild under `cap` (OPEN) with `after_insert` in the same tx; classify any refusal."""
    cache = {} if opts.chapters_cache is None else opts.chapters_cache
    _chapter_id, status, why = _rebuild_one(cfg, conn, file_id, ((), cache), _RebuildOpts(opts.cap, opts.after_insert))
    return status, why


def _insert_rebuild_tx(
    cfg: config.Config,
    conn: db.Connection,
    file: db.Row,
    insert_ctx: tuple[Sequence[int], str, workflow.NewChapter],
    opts: _RebuildOpts,
) -> tuple[int | None, RebuildStatus, str]:
    offers, digest, new = insert_ctx
    file_id = int(file["id"])
    params: dict[str, object] = {
        **workflow.scope_params(cfg),
        "file": file_id,
        "origin": file["origin"],
        "original": file["original"],
        "library_path": file["library_path"],
    }
    with db.transaction(conn):
        if (
            opts.cap is not None
            and db.one_row(conn, sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(OPEN))[0] >= opts.cap
        ):
            return None, "cap", "rebuild cap reached"
        ok = conn.execute(
            sql.SQL("""SELECT 1 FROM published_file f JOIN series s ON s.id = f.series_id
            WHERE f.id = %(file)s AND f.origin = %(origin)s
                AND f.original IS NOT DISTINCT FROM %(original)s
                AND f.library_path = %(library_path)s
                AND {rebuildable}""").format(rebuildable=REBUILDABLE),
            params,
        ).fetchone()
        if ok is None:
            return None, "skip", _passing(cfg, conn, file_id, offers)
        chapter_id = workflow.add_chapter(conn, new)
        if chapter_id is None:
            return None, "skip", "queued"
        for page in offers:  # a new chapter: no open scan to delete
            offer.write_page_offer(conn, chapter_id, digest, page, offer.OfferRegion("page"))
        if opts.after_insert is not None:
            opts.after_insert(conn, file_id)
    return chapter_id, "queued", ""


def _rebuild_one(
    cfg: config.Config,
    conn: db.Connection,
    file_id: int,
    read_ctx: tuple[Sequence[int], dict[int, dict[str, list[db.Row]]]],
    opts: _RebuildOpts,
) -> tuple[int | None, RebuildStatus, str]:
    """Queue 1 file's rebuild with its offers; return (chapter_id or None, structured status, reason)."""
    offers, chapters_cache = read_ctx
    if (
        opts.cap is not None
        and db.one_row(conn, sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(OPEN))[0] >= opts.cap
    ):
        return None, "cap", "rebuild cap reached"
    file = conn.execute("SELECT * FROM published_file WHERE id = %s", (file_id,)).fetchone()
    if file is None:
        return None, "skip", "no such published file"
    why, lasting_status = _lasting_status(file)
    if why is not None:
        return None, lasting_status, why
    adopted = file["origin"] == "library"
    source = config.to_local(cfg, file["library_path"] if adopted else file["original"])
    digest, why = _read_adopted(source, file, offers) if adopted else _read_original(source, file, offers)
    if why is not None:
        return None, "unrebuildable", why
    new = _rebuild_chapter(cfg, conn, file, chapters_cache)
    chapter_id, status, why = _insert_rebuild_tx(cfg, conn, file, (offers, digest, new), opts)
    if chapter_id is not None and not adopted:
        _touch_original(source)
    return chapter_id, status, why


def _rebuild_chapter(
    cfg: config.Config,
    conn: db.Connection,
    file: db.Row,
    chapters_cache: dict[int, dict[str, list[db.Row]]],
) -> workflow.NewChapter:
    """Build the chapter to queue for a rebuild from an original or a dropped adopted file's conversion."""
    if file["origin"] == "library":
        return _conversion_chapter(cfg, file)
    sid = file["series_id"]
    if sid not in chapters_cache:
        chapters_cache[sid] = download_chapters(conn, sid)
    named = [c for c in chapters_cache[sid].get(file["source_name"], []) if c["source"] == file["source"]]
    chapter = named[0] if named else None
    return workflow.NewChapter(
        file["series_id"],
        file["identity"],
        config.to_stored(cfg, rebuild_link_path(cfg, file)),
        suwayomi_chapter_id=None if chapter is None else chapter["suwayomi_chapter_id"],
        source=file["source"],
        source_url=None if chapter is None else chapter["source_url"],
        published_file_id=file["id"],
    )


def _touch_original(original: Path) -> None:
    """Refresh a retained original's modified time so its retention period restarts."""
    try:
        with workflow.share_errors():
            os.utime(original)
    except OSError as e:
        log.warning("rebuild: could not refresh retention mtime of %s: %s", original, e)


def _read_adopted(source: Path, file: db.Row, offers: Sequence[int]) -> tuple[str, str | None]:
    """Read an adopted file for its rebuild; return (its content digest when offers, else "", why not or None)."""
    digest = ""
    with workflow.share_errors():
        if not errors.exists(source):
            return digest, f"its library file {file['library_path']} is missing"
        if offers:
            try:
                digest, bad = _offered_pages(source, offers, "its library file")
            except archive.UNREADABLE as e:
                return digest, f"its library file cannot be read ({e}): nothing queued"
            if bad:
                return digest, bad
    return digest, None


def _read_original(original: Path, file: db.Row, offers: Sequence[int]) -> tuple[str, str | None]:
    """Read a file's original for its rebuild; return (its content digest when offers, else "", why not or None)."""
    digest = ""
    with workflow.share_errors():
        if not errors.exists(original):
            return digest, f"its original {file['original']} is no longer in retention"
        if (why := identity_problem(original, file)) is not None:
            return digest, why
        if offers:
            try:
                digest, bad = _offered_pages(original, offers)
            except archive.UNREADABLE as e:
                return digest, f"its original cannot be read ({e}): nothing queued"
            if bad:
                return digest, bad
    return digest, None


def identity_problem(original: Path, file: db.Row) -> str | None:
    """Return why discover would parse another identity than the file's from its original, else None."""
    parsed = names.identity(names.parse(file["source_name"], comicinfo.download_number(original)))
    if parsed == file["identity"]:
        return None
    return f"its identity {file['identity']} would be parsed as {parsed} from its original"


def _offered_pages(source: Path, offers: Sequence[int], what: str = "its original") -> tuple[str, str | None]:
    """Return (the archive's content digest, why an offered page can be no unit (out of range, cover-named) or None).

    The digest is the rebuild's own (its download is a link of the archive), as discover will store it.
    archive.UNREADABLE for an archive that cannot be read.
    """
    with zipfile.ZipFile(source) as z:
        pages = archive.archive_pages(z.namelist())
        if not pages:
            return "", f"{what} holds no pages: nothing queued"
        content = set(strip.content_indexes(pages))
        for p in offers:
            if p >= len(pages):
                return "", f"offered page {p} is out of range (0..{len(pages) - 1}): nothing queued"
            if p not in content:
                return "", f"offered page {p} is a cover page, never junk-checked: nothing queued"
        digest = archive.sha1s_digest([archive.sha1(z.read(n)) for n in pages])
        if digest is None:
            return "", f"{what} holds no pages: nothing queued"
        return digest, None


def _lasting_status(file: db.Row) -> tuple[str | None, RebuildStatus]:
    """Return (reason, status) for why a file can never be rebuilt (or temporarily skipped); (None, 'queued') if ok."""
    if file["state"] != "confirmed":
        return "not confirmed yet", "skip"
    if file["joined_parts"] is not None:
        return "a joined file: no single original", "unrebuildable"
    if file["origin"] != "library":
        if file["original"] is None:
            return "no original recorded", "unrebuildable"
        if file["source_name"] is None:
            return "no source name recorded: its download's name is unknown", "unrebuildable"
    return None, "queued"


def _lasting(file: db.Row) -> str | None:
    """Return why a file can never be rebuilt as it is, else None."""
    return _lasting_status(file)[0]


def _passing(cfg: config.Config, conn: db.Connection, file_id: int, offers: Sequence[int]) -> str:
    """Return why a file a rebuild could take is not taken now (its row re-read in the caller's transaction).

    With offers, an open rebuild or conversion is named: its offers are made with `junk offer` once discover read it.
    """
    linked = workflow.LINKED.format(c=sql.Identifier("c"))
    row = conn.execute(
        sql.SQL("""SELECT f.*, s.status AS series_status, {scope} AS in_scope,
            (SELECT min(c.id) FROM chapter c WHERE c.published_file_id = f.id AND c.status <> 'done'
                AND {linked}) AS rebuilding,
            (SELECT c.stage FROM chapter c WHERE c.published_file_id = f.id AND c.status <> 'done'
                AND {linked} ORDER BY c.id LIMIT 1) AS rebuilding_stage,
            (SELECT count(*) FROM chapter c WHERE c.published_file_id = f.id) AS chapters,
            EXISTS (SELECT 1 FROM chapter c WHERE c.published_file_id = f.id
                AND (c.status <> 'done' OR c.last_error IS DISTINCT FROM {dropped})) AS not_all_dropped,
            {busy} AS busy
        FROM published_file f JOIN series s ON s.id = f.series_id WHERE f.id = %(file)s""").format(
            scope=workflow.SCOPE,
            linked=linked,
            dropped=sql.Literal(workflow.DROPPED_BY_PERSON),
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
    return _lasting(row) or _adopted_why(row) or "changed since it was read: name it again"


def _adopted_why(row: db.Row) -> str | None:
    """Return why an adopted file is not eligible for rebuild, else None."""
    if row["origin"] != "library":
        return None
    if row["chapters"] == 0:
        return "an adopted file not dropped before: intake queues its conversion"
    if row["not_all_dropped"]:
        if row["previous"] is not None:
            return "a restored adopted file: not rebuilt"
        return "an adopted file with a chapter not dropped by a person"
    return None


def _open_rebuild(row: db.Row) -> str:
    """Return how an offer reaches a file's open rebuild: `junk offer` before junk, else a rebuild once it is done."""
    open_ = row["rebuilding"]
    if row["rebuilding_stage"] not in offer.STAGES:
        return f"a rebuild is open past junk: chapter {open_} (rebuild again with --offer once it is done)"
    return f"a rebuild is open: chapter {open_} (junk offer {open_} PAGE once discover read it)"
