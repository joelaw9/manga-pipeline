"""Stage publish (SPEC "Chapter stages", "Publishing"): renames the staged CBZ into the series folder.

It never renames over a library file, and records the published file, the handled chapter and the series' due scan
with the rename's outcome. The scan itself is `export`'s 1 library scan, after all its publishes.
"""

import json
from pathlib import Path, PurePosixPath
from typing import Literal, TypedDict

from manga_pipeline import (
    archive,
    config,
    db,
    edit,
    errors,
    handled,
    measures,
    page_store,
    rewrite_covers,
    strip,
    workflow,
)
from manga_pipeline.db import sql
from manga_pipeline.junk import dossier_store
from manga_pipeline.stages import convert


class FileValues(TypedDict):
    """The published_file columns publish records of a chapter's download (row_values)."""

    series_id: int
    identity: str
    source: str | None
    size: int
    median_page_width: int | None
    strip_length: int | None
    page_phashes: str | None  # JSON text
    pages_in: int | None
    reshaped: int | None  # how many fewer pages convert's reshape made than its images (SPEC "Library copies")
    bpp: float | None
    junk: float | None
    pages_out: None
    comicinfo_series: str
    comicinfo_volume: str | None
    comicinfo_number: str
    comicinfo_title: str | None
    comicinfo_date: str | None
    origin: str
    source_name: str
    kind: str
    volume_source: str
    cover_state: str
    junk_dossier: int | None  # the dossier whose edit its pages carry (SPEC "Publishing")


ROW_VALUES = tuple(FileValues.__annotations__)  # row_values' columns, in order


def row_values(conn: db.Connection, chapter: db.Row) -> FileValues:
    """Return {published_file column: value} of a chapter's download as publish records it.

    A better copy's are applied to its file's row (SPEC "Retroactive updates"). The values: its identity, source, names
    and the original measurements a later copy of the chapter is judged against (SPEC "Library copies": none for a
    chapter with no page rows; its lengths, page count and strip length, leave a 000_cover page out; reshaped, how many
    fewer pages convert made of its images, from convert_result's reshape).
    """
    pages = list(page_store.load(conn, chapter["id"]).values())
    m = measures.summary(pages)
    lengths = measures.summary(rewrite_covers.content_pages(pages))
    result = convert.read_result(chapter["convert_result"])
    cover, reshape = result["cover"], result["reshape"]
    dossier = dossier_store.latest_for_chapter(conn, chapter["id"])
    layout = conn.execute(
        "SELECT layout FROM series_conversion WHERE series_id = %s", (chapter["series_id"],)
    ).fetchone()
    junk = None
    if pages and dossier is not None and layout is not None:
        if "edit" not in dossier.document:
            msg = f"dossier {dossier.id} for chapter {chapter['id']} has no 'edit' key"
            raise edit.EditError(msg)
        junk = strip.junk_of(edit.validate_edit(dossier.document["edit"]), layout["layout"], pages)
    return {
        "series_id": chapter["series_id"],
        "identity": chapter["identity"],
        "source": chapter["source"],
        "size": chapter["staged_size"],
        "median_page_width": m["median_page_width"],
        "strip_length": lengths["strip_length"],
        "page_phashes": None if m["page_phashes"] is None else json.dumps(m["page_phashes"]),
        "pages_in": lengths["pages_in"],
        "reshaped": None
        if lengths["pages_in"] is None
        else reshape["pages_in"] - reshape["pages_out"]
        if reshape
        else 0,
        "bpp": measures.bits_per_pixel(pages) if pages else None,
        "junk": junk,
        "pages_out": None,
        "comicinfo_series": chapter["comicinfo_series"],
        "comicinfo_volume": chapter["comicinfo_volume"],
        "comicinfo_number": chapter["comicinfo_number"],
        "comicinfo_title": chapter["comicinfo_title"],
        "comicinfo_date": chapter["comicinfo_date"],
        "origin": "pipeline",
        "source_name": PurePosixPath(chapter["download_path"]).stem,
        "kind": chapter["naming_kind"],
        "volume_source": chapter["naming_volume_source"],
        # the volume cover convert inserted; stale when MangaDex has a new image of that volume since
        "cover_state": rewrite_covers.current_state(
            conn, chapter["id"], chapter["series_id"], f"volume:{cover['volume']}" if cover else "none"
        ),
        "junk_dossier": None if dossier is None else dossier.id,
    }


def queued(conn: db.Connection, series_id: int, stored_path: str, file_id: int | None = None) -> bool:
    """Return whether another file of the series has a rewrite or a better copy queued to stored_path.

    file_id: the file renamed, whose own queued path does not count (None: a new file).
    """
    return (
        conn.execute(
            "SELECT 1 FROM published_file WHERE series_id = %s AND pending_path = %s AND id IS DISTINCT FROM %s",
            (series_id, stored_path, file_id),
        ).fetchone()
        is not None
    )


def path_clash(
    conn: db.Connection, series_id: int, stored_path: str, file_id: int
) -> Literal["library", "queued"] | None:
    """Return why stored_path is taken by another published_file ('library' or 'queued'), or None when free."""
    if conn.execute(
        "SELECT 1 FROM published_file WHERE library_path = %s AND id <> %s", (stored_path, file_id)
    ).fetchone():
        return "library"
    if queued(conn, series_id, stored_path, file_id):
        return "queued"
    return None


def _row_busy(conn: db.Connection, library_path: str, chapter_id: int) -> bool:
    """Return whether an existing published_file at library_path is busy or another open chapter targets it."""
    return (
        conn.execute(
            sql.SQL(
                """SELECT 1 FROM published_file p WHERE p.library_path = %s AND {busy}
                UNION ALL
                SELECT 1 FROM chapter c WHERE c.library_path = %s AND c.id <> %s AND c.status <> 'done'
                LIMIT 1"""
            ).format(busy=workflow.FILE_BUSY.format(p=sql.Identifier("p"))),
            (library_path, library_path, chapter_id),
        ).fetchone()
        is not None
    )


def require_staged_file(staged: Path, expected_size: int | None) -> None:
    """Raise FileNotFoundError unless `staged` exists on disk at `expected_size`."""
    with workflow.share_errors():
        try:
            actual_size = staged.stat().st_size
        except FileNotFoundError as e:
            if errors.dropped_share(e):
                raise
            msg = f"staged file {staged} is missing"
            raise FileNotFoundError(msg) from e
        if actual_size != expected_size:
            msg = f"staged file {staged} size {actual_size} != expected {expected_size}"
            raise FileNotFoundError(msg)


def run(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    """Rename the staged CBZ into the series' folder as it is now, never over a library file, and record the result.

    A target already in the library or queued for another file (queued), or one left at another size by a lost
    staged file, is needs_human; a placement done before a crash carries on. The record: the published file
    (unconfirmed), the handled chapter, the series' due scan.
    """
    # The series' folder as it is now (a person may have linked it again since comicinfo named the file): the name
    # comicinfo settled, in that folder.
    folder = db.one_row(ctx.conn, "SELECT folder FROM series WHERE id = %s", (chapter["series_id"],))[0]
    staged = config.to_local(ctx.cfg, chapter["staged_path"])
    target = config.to_local(ctx.cfg, folder) / PurePosixPath(chapter["library_path"]).name
    library_path = config.to_stored(ctx.cfg, target)
    if not errors.exists(target.parent):
        msg = f"series folder {target.parent} does not exist"
        raise FileNotFoundError(msg)
    if queued(ctx.conn, chapter["series_id"], library_path):
        return workflow.NeedsHuman(f"{target} is queued for another file; a library file is never overwritten")
    if _row_busy(ctx.conn, library_path, chapter["id"]):
        return workflow.NeedsHuman(f"{target} has open work on its gone file's row; settle it first")
    file_values = row_values(ctx.conn, chapter)
    if errors.exists(staged):
        require_staged_file(staged, chapter["staged_size"])
        workflow.holds_claim(ctx, chapter)
        try:
            archive.place_new(staged, target)
        except FileExistsError:
            return workflow.NeedsHuman(f"{target} is already in the library; a library file is never overwritten")
    elif not errors.exists(target):
        msg = f"neither the staged {staged} nor the published {target} exists"
        raise FileNotFoundError(msg)
    elif target.stat().st_size != chapter["staged_size"]:
        return workflow.NeedsHuman(f"{target} is already in the library at another size; the staged file is gone")
    # else: the placement happened before a crash; carry on

    def record(conn: db.Connection) -> None:
        if _row_busy(conn, library_path, chapter["id"]):
            msg = f"{target} gained open work on its gone file's row during publish"
            raise RuntimeError(msg)
        values: dict[str, object] = {
            "library_path": library_path,
            "state": "unconfirmed",
            **file_values,
            "cover_state": rewrite_covers.current_state(
                conn, chapter["id"], chapter["series_id"], file_values["cover_state"]
            ),
            # a reused row's are a gone file's: reset every non-PK column cleanly
            "junk_chapter": None,
            "original": None,
            "previous": None,
            "previous_values": None,
            "joined_parts": None,
            "indexed_since": None,
            "wait_charges": 0,
            "pending_error": None,
            "pending_attempts": 0,
            "take_chapter": None,
            **dict.fromkeys((*workflow.FILE_PENDING, *workflow.FILE_CARRY)),
            "unedited": None if chapter["naming_unedited"] is None else json.dumps(chapter["naming_unedited"]),
        }
        # A row already at the target describes a file that is gone (the target was free): the new file replaces it.
        conn.execute(
            sql.SQL("""INSERT INTO published_file ({columns}) VALUES ({places})
            ON CONFLICT (library_path) DO UPDATE SET
                {updates}""").format(
                columns=sql.SQL(", ").join(map(sql.Identifier, values)),
                places=sql.SQL(", ").join([sql.Placeholder()] * len(values)),
                updates=sql.SQL(", ").join(
                    sql.SQL("{c} = excluded.{c}").format(c=sql.Identifier(c)) for c in values if c != "library_path"
                ),
            ),
            tuple(values.values()),
        )
        handled.record(conn, chapter["series_id"], chapter["identity"], "published", chapter["content_digest"])
        conn.execute("UPDATE series SET scan_due = 1 WHERE id = %s", (chapter["series_id"],))
        conn.execute("UPDATE chapter SET library_path = %s WHERE id = %s", (library_path, chapter["id"]))

    return workflow.Done(record)
