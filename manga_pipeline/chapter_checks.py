"""Non-junk checks run around the junk stage (SPEC "Chapter stages", "Bad downloads", "Library copies", "Validation").

Moves the renamed, put-aside, open-copy, library-copy and notice checks out of `stages/junk.py` while keeping them at
the same points of a chapter's flow with unchanged outcomes (called by `process.py`).
"""

import dataclasses
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from manga_pipeline import db, edit, handled, library_copy, notices, workflow


def before_junk(
    ctx: workflow.Context, chapter: db.Row
) -> workflow.Dropped | workflow.Waiting | workflow.NeedsHuman | None:
    """Run the digest guard and renamed, put-aside, open-copy, library-copy and notice checks before junk."""
    if not chapter["content_digest"]:
        msg = f"chapter {chapter['id']} has no content digest: discovery sets it before junk"
        raise ValueError(msg)
    if why := handled.renamed(ctx.cfg, ctx.conn, chapter):
        return workflow.Dropped(why)
    names_file = chapter["published_file_id"] is not None
    if not names_file and (why := handled.put_aside(ctx, chapter, chapter["content_digest"])):
        return workflow.Dropped(why)
    if library_copy.earlier_copy(ctx.conn, chapter):
        return workflow.Waiting("open_copy")
    return library_copy.judge(ctx, chapter) or (None if names_file else notices.judge(ctx, chapter))


class JunkHooks(NamedTuple):
    """Junk-stage hooks passed to `after_junk` alongside its edit."""

    done: workflow.Done
    closed: Callable[[db.Connection], None]
    claim_dir: Path | None = None


def after_junk(
    ctx: workflow.Context,
    chapter: db.Row,
    ch_edit: edit.Edit,
    hooks: JunkHooks,
) -> workflow.OUTCOMES:
    """Run the library-copy check after junk finishes deciding; pair its record hook with junk's in 1 transaction.

    On Dropped or NeedsHuman, `closed(conn)` runs before `copy.record(conn)` (no edit written). On Take,
    `copy.record(conn)` runs before `done.record(conn)`. On None, `done` is returned as is.
    """
    done, closed, claim_dir = hooks
    try:
        copy = library_copy.after_junk(ctx, chapter, ch_edit)
    except BaseException:
        if claim_dir is not None:
            shutil.rmtree(claim_dir, ignore_errors=True)
        raise
    if isinstance(copy, (workflow.Dropped, workflow.NeedsHuman)):
        if claim_dir is not None:
            shutil.rmtree(claim_dir, ignore_errors=True)
        copy_record = copy.record

        def closed_record(conn: db.Connection) -> None:
            closed(conn)
            if copy_record is not None:
                copy_record(conn)

        return dataclasses.replace(copy, record=closed_record)
    if copy is None:
        return done
    base = done.record

    def take_record(conn: db.Connection) -> None:
        copy.record(conn)
        if base is not None:
            base(conn)

    return dataclasses.replace(done, record=take_record)


def open_copy_over(ctx: workflow.Context, chapter: db.Row) -> bool:
    """Return whether the open_copy wait is over (SPEC "Library copies"): no earlier open copy is ahead of it now.

    Nor does the adopted file it waits on (library_copy.judge) still await its conversion. Database only.
    """
    return not library_copy.earlier_copy(ctx.conn, chapter) and not library_copy.conversion_awaited(
        ctx.cfg, ctx.conn, chapter["id"]
    )
