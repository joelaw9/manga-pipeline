"""Stage validate (SPEC "Chapter stages", "Validation", "Bad downloads"): reads and measures every download page.

A sound download goes on with its page rows and notes; another defect needs a human; a bad download is removed and
downloaded again (redownload.py), and the replacement is validated here, in place.

The stage is a state machine over chapter.redownload; every step can run again after a crash or an unreachable
Suwayomi, because each lands in the database before the next call. Before any of it, a series Kavita holds gets its
baseline (waiting on baseline until it has one; a record that does not parse makes it needs_human), and a
series that has never completed a metadata check waits on metadata_check (a platform-basis series also until the check
its new chapter made due completes: check.completed): its chapters' names and volume covers need both.
"""

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, ReadOnly, TypedDict

from manga_pipeline import (
    archive,
    baseline,
    chapter_names,
    config,
    db,
    errors,
    handled,
    images,
    measures,
    names,
    page_store,
    redownload,
    rewrite_covers,
    validation,
    volumes,
    workflow,
)
from manga_pipeline.db import sql
from manga_pipeline.metadata import check, covers
from manga_pipeline.stages import discover

log = logging.getLogger(__name__)
MEASURE_BATCH = 25  # published files persisted per DB transaction when stored ones lack measurements


class PublishedFile(validation.Published):
    """A published file of the series as the checks read it, with the volume its same-chapter test reads."""

    volume: str | None
    volume_source: str | None


class Copy(TypedDict):
    """A copy of the chapter that is rejected: its source, Suwayomi chapter (None: hand-placed) and stored path."""

    source: ReadOnly[str | None]
    chapter_id: ReadOnly[int | None]
    path: ReadOnly[str]


class Adopted(TypedDict):
    """The chapter columns a judged re-download sets: it becomes the chapter's own download."""

    download_path: str
    suwayomi_chapter_id: int
    source: str
    source_url: str | None
    content_digest: str | None
    download_comicinfo: str


def run(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    """Validate the chapter's download, or step its re-download state machine (chapter.redownload) on.

    A download renamed away is dropped first (handled.renamed); then the series' prerequisites wait. A sound download
    is done; another defect is needs_human; a bad one is
    rejected, removed and the next download queued, and a re-download's candidate is judged when it arrives.
    """
    why = handled.renamed(ctx.cfg, ctx.conn, chapter)
    if why:
        return workflow.Dropped(why)
    waits = _prerequisites(ctx, chapter)
    if waits is not None:
        return waits
    state = redownload.load(chapter)
    if state is None:
        verdict = _check(ctx, chapter, chapter["download_path"], allow_date_placed=True)
        if verdict.kind == "ok":
            return _done(ctx, chapter, verdict)
        if verdict.kind == "human":
            return _held(ctx, chapter, verdict)
        state = _reject(ctx, chapter, redownload.new_state(ctx, chapter, None), _own(chapter), verdict.reason)
    elif "original" not in state:
        state = _first_choice(ctx, chapter, state)
    if (expected := state["expected"]) is not None:
        outcome = _candidate(ctx, chapter, state, expected)
        if outcome is not None:
            return outcome
    redownload.remove(ctx, chapter, state)
    return _next_download(ctx, chapter, state)


def _prerequisites(ctx: workflow.Context, chapter: db.Row) -> workflow.Waiting | None:
    """Return the wait of a chapter whose series lacks what its names and covers need, else None.

    The baseline of a series Kavita holds (baseline until it has one), then a completed metadata check.
    """
    series = _series(ctx, chapter)
    if baseline.needed(series):
        why = baseline.take(ctx, series)
        if why:
            return workflow.Waiting("baseline", {"why": why})
    if not check.completed(ctx, chapter):
        return workflow.Waiting("metadata_check")
    return None


def _first_choice(ctx: workflow.Context, chapter: db.Row, state: workflow.PersonChoice) -> workflow.Redownload:
    """Return the re-download state of `chapter use` on a chapter never rejected.

    Its file in hand, if any, gives way.
    """
    started = redownload.new_state(ctx, chapter, state["chosen"])
    if errors.exists(config.to_local(ctx.cfg, chapter["download_path"])):
        return _reject(ctx, chapter, started, _own(chapter), "replaced by the download a person chose")
    redownload.save(ctx, chapter, started)
    return started


def _next_download(ctx: workflow.Context, chapter: db.Row, state: workflow.Redownload) -> workflow.OUTCOMES:
    """Queue the next download, the one chosen with chapter use else the next pick, and wait on it.

    The pick's outcome when it gives none, needs_human for a refused choice.
    """
    if state["chosen"] is not None:
        found = _chosen(ctx, chapter, state["chosen"])
    else:
        found = redownload.pick(ctx, chapter, _series(ctx, chapter), state)
    if not isinstance(found, dict):
        return found
    redownload.enqueue(ctx, chapter, state, found)
    return _waiting(found)


def _chosen(ctx: workflow.Context, chapter: db.Row, chapter_id: int) -> workflow.Chosen | workflow.NeedsHuman:
    """Return the Suwayomi chapter chosen with chapter use as a target, marked chosen.

    needs_human when it does not exist or is another open chapter's download (a refused choice stays recorded: retry
    clears it, another chapter use replaces it).
    """
    found = redownload.target(ctx, chapter_id)
    if found is None:
        return workflow.NeedsHuman("the Suwayomi chapter chosen with chapter use does not exist")
    if redownload.held_elsewhere(ctx, chapter, found):
        return workflow.NeedsHuman("the Suwayomi chapter chosen with chapter use is another open chapter's download")
    return {**found, "chosen": True}  # enqueue clears it with the expected download: an interruption keeps the choice


def _waiting(expected: workflow.Target | workflow.Expected) -> workflow.Waiting:
    return workflow.Waiting("suwayomi_download", {"source": expected["source"], "chapter_id": expected["chapter_id"]})


def _own(chapter: db.Row) -> Copy:
    """Return the chapter's download in hand, shaped as a target."""
    return {"source": chapter["source"], "chapter_id": chapter["suwayomi_chapter_id"], "path": chapter["download_path"]}


def _phashes(text: str) -> list[str]:
    """Return a published file's page_phashes (JSON text): its non-blank pages' pHashes. Unchecked."""
    return json.loads(text)


def store_measures(conn: db.Connection, batch: Sequence[tuple[str, int, int]]) -> None:
    """Persist measured (page_phashes JSON, strip_length, file id) without overwriting existing values."""
    with db.transaction(conn):
        db.executemany(
            conn,
            """UPDATE published_file
            SET page_phashes = COALESCE(page_phashes, %s), strip_length = COALESCE(strip_length, %s)
            WHERE id = %s AND (page_phashes IS NULL OR strip_length IS NULL)""",
            batch,
        )


def _published_local_path(
    cfg: config.Config, library_path: str | None, pending_path: str | None
) -> tuple[Path, str] | None:
    """Return (local path, stored path) of a published file on disk (pending_path fallback), or None."""
    for stored in (library_path, pending_path):
        if not stored or workflow.unusable_here(stored):
            continue
        try:
            local = config.to_local(cfg, stored)
        except config.PathError:
            continue
        if errors.exists(local):
            return local, stored
    return None


class MeasureSkip(NamedTuple):
    """A skipped published file's warning text and the stored path read if corrupt (`archive.UNREADABLE`)."""

    message: str
    corrupt_path: str | None = None


def measure_file(
    cfg: config.Config, file_id: int, library_path: str | None, pending_path: str | None
) -> tuple[list[str], int] | MeasureSkip:
    """Return a published file's (page pHashes, strip length) as validation stores them, or why it was skipped.

    Plain arguments, so a spawned worker can run it. A file with no content page gives ([], 0). A file missing,
    unusable here or unreadable gives a MeasureSkip; a share error (including one wrapped by zipfile) is raised.
    """
    stored: str | None = library_path
    try:
        found = _published_local_path(cfg, library_path, pending_path)
        if found is None:
            return MeasureSkip(
                f"published file {file_id} missing or unusable on disk ({library_path}): "
                "skipped for validation measures",
            )
        local, stored = found
        pages = images.measure_published(local, skip=rewrite_covers.is_cover)
    except archive.UNREADABLE as e:
        cause = e.__cause__ or e.__context__
        if isinstance(cause, OSError) and errors.is_share_error(cause):
            raise cause from None
        return MeasureSkip(f"published file {file_id} unreadable ({stored}): {e}", corrupt_path=stored)
    except OSError as e:
        if errors.is_share_error(e):
            raise
        return MeasureSkip(f"published file {file_id} cannot be read ({stored}): {e}")
    summary = measures.summary(pages)
    return summary["page_phashes"] or [], summary["strip_length"] or 0  # no content page: none


def _fill_published_measures(ctx: workflow.Context, rows: Sequence[db.Row]) -> dict[int, tuple[list[str], int]]:
    """Measure any published files lacking page_phashes or strip_length and persist them once (SPEC "Validation").

    Reads library CBZs outside any DB transaction and persists in batches of MEASURE_BATCH so progress survives
    interruption. Missing or unreadable library files are skipped once per run with a warning (corrupt ones recorded
    on ctx for intake to queue as incidents); share errors propagate.
    """
    filled: dict[int, tuple[list[str], int]] = {}
    batch: list[tuple[str, int, int]] = []
    for row in rows:
        if row["page_phashes"] is not None and row["strip_length"] is not None:
            continue
        if row["id"] in ctx.unmeasured_skipped:
            continue
        result = measure_file(ctx.cfg, row["id"], row["library_path"], row["pending_path"])
        if isinstance(result, MeasureSkip):
            ctx.unmeasured_skipped.add(row["id"])
            if result.corrupt_path is not None:
                ctx.corrupt_published[row["id"]] = result.corrupt_path
            log.warning("%s", result.message)
            continue
        filled[row["id"]] = result
        batch.append((json.dumps(result[0]), result[1], row["id"]))
        if len(batch) >= MEASURE_BATCH:
            store_measures(ctx.conn, batch)
            batch.clear()
    if batch:
        store_measures(ctx.conn, batch)
    return filled


def _check(ctx: workflow.Context, chapter: db.Row, path: str, *, allow_date_placed: bool = False) -> validation.Verdict:
    rows = ctx.conn.execute(
        """SELECT id, library_path, pending_path, identity, page_phashes, strip_length, comicinfo_volume, volume_source
        FROM published_file
        WHERE series_id = %s""",
        (chapter["series_id"],),
    ).fetchall()
    filled = _fill_published_measures(ctx, rows)
    published: list[PublishedFile] = []
    for row in rows:
        extra = filled.get(row["id"])
        phashes = (
            _phashes(row["page_phashes"])
            if row["page_phashes"] is not None
            else (extra[0] if extra is not None else None)
        )
        length = row["strip_length"] if row["strip_length"] is not None else (extra[1] if extra is not None else None)
        published.append(
            {
                "key": validation.chapter_key(row["identity"]),
                "page_phashes": phashes,
                "strip_length": length,
                "file": row["library_path"],
                "volume": row["comicinfo_volume"],
                "volume_source": row["volume_source"],
            }
        )
    ours = validation.chapter_key(chapter["identity"])
    local = config.to_local(ctx.cfg, path)  # path: a stored download path
    verdict = validation.check(
        local,
        ours,
        published,
        lambda p, ci: chapter_names.same_chapter(
            lambda: chapter_names.download_volume(ctx.cfg, path, fields=ci), p["volume"], p["volume_source"]
        ),
    )
    if verdict.kind != "bad":
        theirs = _file_key(local, verdict.comicinfo_fields)
        date_placed = allow_date_placed and any(
            n.startswith(names.PLACED_NOTE) for n in workflow.read_notes(chapter["notes"] or "[]")
        )
        if theirs != ours and not (date_placed and theirs[0] == ours[0] and theirs[2] is None):
            # A file numbered otherwise (only a person's choice can bring one) would be published under its own number
            # (comicinfo reads the file's name) while the chapter's identity and records say ours. Checked on every
            # look, so a retry of such a chapter is held again.
            problem = verdict.comicinfo_problem
            why = f"; {problem}" if problem and names.parse(local.stem).number is None else ""
            return validation.Verdict(
                "human",
                f"it is numbered {theirs}, not {ours} (season, side label, number){why}",
                pages=verdict.pages,
                comicinfo_fields=verdict.comicinfo_fields,
                comicinfo_problem=problem,
            )
    return verdict


def _file_key(path: Path, fields: Mapping[str, str]) -> validation.ChapterKey:
    """Return (season, side label, number) of a download as discover reads it.

    Its name, numbered by its ComicInfo Number when the name has none.
    """
    return validation.chapter_key(names.identity(names.parse(Path(path).stem, fields.get("Number", ""))))


def _series(ctx: workflow.Context, chapter: db.Row) -> db.Row:
    return db.one_row(ctx.conn, "SELECT * FROM series WHERE id = %s", (chapter["series_id"],))


def _reject(
    ctx: workflow.Context, chapter: db.Row, state: workflow.Redownload, copy: Copy, why: str
) -> workflow.Redownload:
    """Record a rejected copy (a target: {source, chapter_id, path}) and queue its removal.

    The state and the handled chapter land in 1 transaction.
    """
    digest = archive.digest_or_none(config.to_local(ctx.cfg, copy["path"]))
    queued = copy["path"] != chapter["download_path"]  # an expected download, not the file discovered
    state["defect"] = state["defect"] or why
    state["rejected"].append({"source": copy["source"], "chapter_id": copy["chapter_id"], "digest": digest, "why": why})
    state["remove"].append({"path": copy["path"], "chapter_id": copy["chapter_id"], "dequeue": queued})
    with db.transaction(ctx.conn):
        handled.record(ctx.conn, chapter["series_id"], chapter["identity"], "rejected", digest)
        redownload.save_in(ctx, chapter, state)
    return state


def _candidate(
    ctx: workflow.Context, chapter: db.Row, state: workflow.Redownload, expected: workflow.Expected
) -> workflow.OUTCOMES | None:
    """Judge the expected download (the state's). Returns the stage's outcome, or None once the state moved on."""
    status = redownload.download_state(ctx, expected)
    if status == "waiting":
        return _waiting(expected)
    if (
        status == "lost"
    ):  # neither queued nor downloaded, within the timeout: Suwayomi dropped it, or it never got there
        redownload.queue(ctx, expected)
        return _waiting(expected)
    state["tried"].append(expected["source"])
    state["expected"] = None
    if status == "failed":
        state["remove"].append({"path": expected["path"], "chapter_id": expected["chapter_id"], "dequeue": True})
        redownload.save(ctx, chapter, state)
        return None
    verdict = _check(ctx, chapter, expected["path"])
    if verdict.kind == "bad":
        _reject(ctx, chapter, state, expected, verdict.reason)
        return None
    digest = _verdict_digest(ctx.cfg, expected["path"], verdict)
    adopted: Adopted = {
        "download_path": expected["path"],
        "suwayomi_chapter_id": expected["chapter_id"],
        "source": expected["source"],
        "source_url": expected["url"],
        "content_digest": digest,
        "download_comicinfo": json.dumps(verdict.comicinfo_fields),
    }
    if verdict.kind == "human":
        # The replacement becomes the chapter's own download: chapter drop removes it, retry judges it again.
        with db.transaction(ctx.conn):
            redownload.save_in(ctx, chapter, None, notes=None, **adopted)
        return workflow.NeedsHuman(f"the re-download from {expected['source']}: {verdict.reason}")
    return _done(ctx, chapter, verdict, adopted)


def _verdict_digest(cfg: config.Config, path: str, verdict: validation.Verdict) -> str | None:
    """Return the content digest of the download validated as `verdict`."""
    return (
        archive.sha1s_digest([p["sha1"] for p in verdict.pages])
        if verdict.pages
        else archive.digest_or_none(config.to_local(cfg, path))
    )


def _held(
    ctx: workflow.Context, chapter: db.Row, verdict: validation.Verdict, reason: str | None = None
) -> workflow.NeedsHuman:
    """Return NeedsHuman recording validate's content_digest and download_comicinfo for the download in hand."""
    digest = _verdict_digest(ctx.cfg, chapter["download_path"], verdict)
    comicinfo_json = json.dumps(verdict.comicinfo_fields)

    def record(conn: db.Connection) -> None:
        conn.execute(
            "UPDATE chapter SET content_digest = %s, download_comicinfo = %s WHERE id = %s",
            (digest, comicinfo_json, chapter["id"]),
        )

    return workflow.NeedsHuman(verdict.reason if reason is None else reason, record)


def _done(
    ctx: workflow.Context, chapter: db.Row, verdict: validation.Verdict, adopted: Adopted | None = None
) -> workflow.Done | workflow.NeedsHuman:
    """Return Done with the verdict's pages and notes (and the adopted re-download), and the chapter's volume cover.

    The volume cover is that of a chapter that opens a covered volume (SPEC "Metadata", Volume covers).
    """
    download = chapter["download_path"] if adopted is None else adopted["download_path"]
    override: dict[int, chapter_names.DownloadOverride] = {chapter["id"]: (download, verdict.comicinfo_fields)}
    try:
        series = _series(ctx, chapter)
        if series["origin"] == "new" and series["naming_basis"] is None:  # the claim waited for the whole batch
            chapter_names.choose_basis(ctx, series, override)
        cover = _volume_cover(ctx, chapter, override)
    except volumes.VolumeError as e:
        if adopted:  # the replacement becomes the chapter's own download, as for a held verdict
            with db.transaction(ctx.conn):
                redownload.save_in(ctx, chapter, None, notes=None, **adopted)
            return workflow.NeedsHuman(str(e))
        return _held(ctx, chapter, verdict, str(e))
    digest = _verdict_digest(ctx.cfg, chapter["download_path"], verdict) if adopted is None else None
    comicinfo_json = json.dumps(verdict.comicinfo_fields) if adopted is None else None

    def record(conn: db.Connection) -> None:
        kept = (
            [n for n in workflow.read_notes(chapter["notes"] or "[]") if n.startswith(names.PLACED_NOTE)]
            if adopted is None
            else []
        )
        merged = [*kept, *verdict.notes]
        notes = json.dumps(merged) if merged else None
        columns: dict[str, object] = (
            {"content_digest": digest, "download_comicinfo": comicinfo_json, "notes": notes}
            if adopted is None
            else {**adopted, "notes": notes, "redownload": None}
        )
        conn.execute(
            sql.SQL("UPDATE chapter SET {} WHERE id = %s").format(
                sql.SQL(", ").join(sql.SQL("{} = %s").format(sql.Identifier(name)) for name in columns)
            ),
            (*columns.values(), chapter["id"]),
        )
        page_store.save(conn, chapter["id"], verdict.pages)
        if cover and (
            chapter["published_file_id"] is not None or not _cover_taken(conn, chapter["series_id"], cover[2])
        ):
            conn.execute(
                """INSERT INTO volume_cover (chapter_id, path, sha256, volume) VALUES (%s, %s, %s, %s)
                ON CONFLICT (chapter_id) DO NOTHING""",
                (chapter["id"], *cover),
            )

    return workflow.Done(record)


def baseline_over(ctx: workflow.Context, chapter: db.Row) -> bool:
    """Return whether the baseline wait ends: the series has its baseline.

    The baseline is taken here when its record can be read, so a chapter waiting past validate, left by an older
    version, goes on with one.
    """
    series = _series(ctx, chapter)
    if baseline.needed(series) and baseline.take(ctx, series) is not None:
        return False
    if chapter["stage"] == "discover":
        return not discover.sibling_at_discover(ctx.conn, chapter["series_id"], chapter["id"])
    return True


def _cover_taken(conn: db.Connection, series_id: int, volume: str) -> bool:
    """Return whether an open chapter or published file of the series already holds `volume`'s cover."""
    taken = conn.execute(
        """SELECT 1 FROM volume_cover v JOIN chapter c ON c.id = v.chapter_id
        WHERE c.series_id = %(series)s AND v.volume = %(volume)s AND c.status != 'done'
        UNION ALL SELECT 1 FROM published_file WHERE series_id = %(series)s
            AND (cover_state IN ('volume:' || %(volume)s, 'stale:' || %(volume)s)
                OR pending_cover IN ('volume:' || %(volume)s, 'stale:' || %(volume)s))
        LIMIT 1""",
        {"series": series_id, "volume": volume},
    ).fetchone()
    return taken is not None


def _volume_cover(
    ctx: workflow.Context, chapter: db.Row, override: Mapping[int, chapter_names.DownloadOverride]
) -> tuple[str, str, str] | None:
    """Return (path, sha256, volume) of the cover the chapter takes, else None.

    It takes one when it opens a covered volume and MangaDex has that volume's cover. A chapter that already has its
    cover keeps it. A chapter that names its published file (an adopted file's conversion) takes the cover its file
    holds (rewrite_covers.held_cover), and none is resolved.
    """
    if ctx.conn.execute("SELECT 1 FROM volume_cover WHERE chapter_id = %s", (chapter["id"],)).fetchone():
        return None
    if chapter["published_file_id"] is not None:
        file = db.one_row(ctx.conn, "SELECT * FROM published_file WHERE id = %s", (chapter["published_file_id"],))
        return rewrite_covers.held_cover(ctx, file)
    named = chapter_names.resolve(ctx, _series(ctx, chapter), override).get(chapter["id"])
    if named is None or (covered := named.covered_volume) is None:
        return None
    volume = names.fmt_num(covered)  # the chapter's volume
    if _cover_taken(ctx.conn, chapter["series_id"], volume):
        return None
    found = covers.volume_cover(ctx, chapter["series_id"], covered)
    return found and (*found, volume)
