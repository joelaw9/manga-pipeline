"""Stage discover (SPEC "Chapter stages", "Bad downloads"): the first look inside a download.

It settles the chapter's identity (the ComicInfo Number numbers a chapter whose name has none) and content digest,
drops an unnumbered notice or hiatus page (a numbered one is judged at junk: notices.py) and a download a handled
chapter already had, and makes a chapter with no number, or a number with 2 readings (names.two_readings),
needs_human. An archive it cannot read gets no digest and goes on to validate, which judges it. Finding the downloads
is discovery.py's.

An adopted file's conversion (it names its published file: SPEC "State") first gets its download, the link to its
file (conversions.link), and is never put aside as a handled chapter: its pages are already published.
"""

import json
import math
from pathlib import Path

from manga_pipeline import (
    archive,
    baseline,
    comicinfo,
    config,
    conversions,
    db,
    errors,
    handled,
    library_copy,
    names,
    notices,
    workflow,
)
from manga_pipeline.db import sql


def run(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    """Settle the chapter's identity and digest from its download, or drop it or make it needs_human.

    Dropped: a gone download, an unnumbered notice, a download a handled chapter already had. Needs_human: no number,
    a number with 2 readings, or a conversion whose file is missing or cannot be linked.
    """
    if chapter["published_file_id"] is not None and (why := conversions.link(ctx, chapter)):
        return workflow.NeedsHuman(why)
    return _settle(ctx, chapter)


def _existing_dated(
    conn: db.Connection, series_id: int, exclude_chapter_id: int, season: str | None
) -> list[tuple[float, str | None]]:
    """Return [(chapter number, ISO date or None)] of a series' published and open main chapters in `season`."""
    out: list[tuple[float, str | None]] = []
    for r in conn.execute(
        """SELECT identity, comicinfo_number, comicinfo_date FROM published_file
        WHERE series_id = %s AND comicinfo_number IS NOT NULL AND kind = 'main'""",
        (series_id,),
    ):
        if names.read_identity(r["identity"])[1] != season:
            continue
        try:
            num = float(r["comicinfo_number"])
        except ValueError:
            continue
        if math.isfinite(num) and num >= 0:
            out.append((num, r["comicinfo_date"] or None))
    for r in conn.execute(
        """SELECT number, download_comicinfo, identity FROM chapter
        WHERE series_id = %s AND id <> %s AND kind = 'download' AND status <> 'done'
            AND published_file_id IS NULL AND number IS NOT NULL
            AND (redownload IS NULL OR NOT (redownload::jsonb ? 'original'))
            AND (naming_kind IS NULL OR naming_kind <> 'side')""",
        (series_id, exclude_chapter_id),
    ):
        ident = names.read_identity(r["identity"])
        if ident[1] != season or ident[2]:
            continue
        ci = r["download_comicinfo"] if isinstance(r["download_comicinfo"], dict) else None
        out.append((float(r["number"]), names.ci_date(ci)))
    return out


def _wait_for_r8_context(ctx: workflow.Context, chapter: db.Row) -> workflow.Waiting | None:
    """Wait if baseline or sibling discover chapters are not yet ready for R8 date placement."""
    series = db.one_row(ctx.conn, "SELECT * FROM series WHERE id = %s", (chapter["series_id"],))
    if baseline.needed(series):
        why = baseline.take(ctx, series)
        if why:
            return workflow.Waiting("bulk_conversion", {"why": why})
    if sibling_at_discover(ctx.conn, chapter["series_id"], chapter["id"]):
        return workflow.Waiting("bulk_conversion", {"why": "waiting for sibling chapters to finish discover"})
    return None


def sibling_at_discover(conn: db.Connection, series_id: int, chapter_id: int) -> bool:
    """Return whether another chapter of the series is still to finish discover (ready or claimed there)."""
    query = sql.SQL("SELECT 1 FROM chapter WHERE series_id = %s AND id <> %s AND {} LIMIT 1").format(
        workflow.AT_DISCOVER.format(c=sql.Identifier("chapter"))
    )
    sibling = conn.execute(query, (series_id, chapter_id)).fetchone()
    return sibling is not None


def _place_unnumbered(
    ctx: workflow.Context, chapter: db.Row, item: names.Item, fields: dict[str, str], problem: str | None
) -> workflow.Waiting | workflow.NeedsHuman | tuple[str, str]:
    """Place an unnumbered story download by its ComicInfo date (R8), returning (number, note) or a stop outcome."""
    date = names.ci_date(fields)
    if date is not None:
        wait = _wait_for_r8_context(ctx, chapter)
        if wait is not None:
            return wait
        season = names.fmt_num(item.season) if item.season is not None else None
        placed = names.place_by_date(_existing_dated(ctx.conn, chapter["series_id"], chapter["id"], season), date)
    else:
        placed = None
    if placed is None:
        why = f"; {problem}" if problem else ""
        name = Path(chapter["download_path"]).name
        return workflow.NeedsHuman(f"{name}: no chapter number in its name or its ComicInfo Number{why}")
    item.number = placed
    item.kind = names.MAIN
    item.label = ""
    return placed, f"{names.PLACED_NOTE}as chapter {placed} by ComicInfo date {date}"


def _settle(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    download = config.to_local(ctx.cfg, chapter["download_path"])
    if not errors.exists(download):
        # Moved away after discovery listed it, or put aside by a run that crashed before its outcome.
        return workflow.Dropped("the download is gone")
    digest, ci_bytes, ci_error = archive.inspect_discover(download)
    why = digest and chapter["published_file_id"] is None and handled.put_aside(ctx, chapter, digest)
    if why:
        return workflow.Dropped(why)
    fields, problem = comicinfo.parse_download_xml(ci_bytes, ci_error)
    number = fields.get("Number", "")
    title = notices.title(ctx.cfg, download, number)
    if title.kind == names.NON_CHAPTER and title.number is None:
        return notices.drop(ctx, chapter, download, digest=digest)
    item = names.parse(download.stem, number)
    placed_note: str | None = None
    item_num = item.number
    if item_num is None:
        outcome = _place_unnumbered(ctx, chapter, item, fields, problem)
        if not isinstance(outcome, tuple):
            return outcome
        item_num, placed_note = outcome
    chapter_number = float(item_num)
    stop = _stop(ctx, chapter, item, digest, fields)
    if stop is not None:
        return stop

    def record(conn: db.Connection) -> None:
        notes = workflow.read_notes(chapter["notes"] or "[]")
        if placed_note is not None and placed_note not in notes:
            notes = [*notes, placed_note]
        stored_notes = json.dumps(notes) if notes else None
        conn.execute(
            """UPDATE chapter
            SET identity = %s, number = %s, content_digest = %s, download_comicinfo = %s, notes = %s
            WHERE id = %s""",
            (names.identity(item), chapter_number, digest, json.dumps(fields), stored_notes, chapter["id"]),
        )

    return workflow.Done(record)


def _stop(
    ctx: workflow.Context, chapter: db.Row, item: names.Item, digest: str | None, fields: dict[str, str]
) -> workflow.NeedsHuman | workflow.Dropped | None:
    """Return what holds or drops a numbered download before it is recorded, else None.

    A number with 2 readings is held for a person; a part a joined file holds is dropped (SPEC "Split chapters").
    """
    unclear = names.two_readings(item.number)
    if unclear:
        return workflow.NeedsHuman(f"{Path(chapter['download_path']).name}: {unclear}")
    return library_copy.held_part(ctx, chapter, names.identity(item), digest, fields=fields)
