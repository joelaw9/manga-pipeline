"""Library copies (SPEC "Library copies"): a chapter the series already has published dropped, swapped in or held.

A chapter whose season, side label and number the series already has published is a duplicate (dropped), a better
copy (it takes the file: SPEC "Retroactive updates"), or held for a person (a doubtful one, or a better copy of a busy
file). Judged at junk, once the series' baseline has recorded what the library holds: at junk's start only what no
junk can change (judge), the rest once its junk is decided, on the lengths after junk (after_junk). A copy a person
took (`chapter take`: take) takes its file without the rule.
"""

import dataclasses
import functools
import json
import logging
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from manga_pipeline import (
    archive,
    art_match,
    chapter_names,
    config,
    conversions,
    db,
    edit,
    errors,
    handled,
    images,
    measures,
    names,
    page_store,
    retention,
    rewrite_covers,
    strip,
    validation,
    volumes,
    workflow,
)
from manga_pipeline.convert import plan
from manga_pipeline.db import sql
from manga_pipeline.metadata import parts

log = logging.getLogger(__name__)

SAME_CHAPTER = 0.15  # page count or strip length within this share: the same chapter, if of the same art
SAME_ART = {"strip": 0.55, "pages": 0.45}  # art match (art_match.match) of at least this, by layout: the same art
NOT_WORSE = 0.95  # page width and bits per pixel at least this many times the published copy's: not worse
WIDER = 1.05  # median page width this many times the published copy's: better
BPP_BETTER = 1.2  # bits per pixel this many times the published copy's: better
JUNK_ROWS = 500  # strip junk (rows per 1000 px of width) differing by more than this: more or less junk
# edition ratings (names.rating), higher is better
RATINGS: dict[str | None, int] = {"censored": 0, None: 1, "uncensored": 2}


@dataclass(frozen=True)
class Take:
    """Record hook returned by after_junk when a better copy takes a published file inside Done.record."""

    record: Callable[[db.Connection], None]


def _file_path(cfg: config.Config, published: db.Row) -> Path:
    """Return the existing local path of a confirmed published file, falling back to pending_path past rename."""
    primary = config.to_local(cfg, published["library_path"])
    if errors.exists(primary) or not published["pending_path"]:
        return primary
    pending = config.to_local(cfg, published["pending_path"])
    return pending if errors.exists(pending) else primary


def awaits_conversion(cfg: config.Config, conn: db.Connection, file_id: int) -> bool:
    """Return whether published file file_id is an adopted file still to be converted (SPEC "Library copies").

    Confirmed, origin library, and busy (workflow.FILE_BUSY: its conversion or a better copy open, its replace queued,
    failed or waiting for Kavita, a join or a cover refresh; a conversion is done at publish before its replace settles
    the file's origin), or a file intake will give a conversion (conversions.CANDIDATE, whatever export.rewrites_open
    allows now: at 0 conversions are paused, not given up). A file named only by done chapters and not busy (a
    dropped or given-up conversion, a restore) is not. Database only: no share read.
    """
    return _awaits(cfg, conn, sql.SQL("%(file)s"), {"file": file_id})


def conversion_awaited(cfg: config.Config, conn: db.Connection, chapter_id: int) -> bool:
    """Return whether the file a chapter waits open_copy on (its wait data's file_id, set by judge) awaits_conversion.

    False for a chapter whose wait data names no file (it waits on an earlier copy alone). Database only.
    """
    file_id = sql.SQL("(SELECT (c.wait_data::jsonb ->> 'file_id')::bigint FROM chapter c WHERE c.id = %(chapter)s)")
    return _awaits(cfg, conn, file_id, {"chapter": chapter_id})


def _awaits(cfg: config.Config, conn: db.Connection, file_id: sql.Composable, params: dict[str, int]) -> bool:
    """Run awaits_conversion's test on the file whose id the SQL `file_id` gives, its parameters in `params`."""
    query = sql.SQL("""SELECT 1 FROM published_file p JOIN series s ON s.id = p.series_id WHERE p.id = {file_id}
        AND ({candidate} OR (p.origin = 'library' AND p.state = 'confirmed' AND {busy}))""").format(
        file_id=file_id, candidate=conversions.CANDIDATE, busy=workflow.FILE_BUSY.format(p=sql.Identifier("p"))
    )
    return conn.execute(query, {**params, **workflow.scope_params(cfg)}).fetchone() is not None


def judge(ctx: workflow.Context, chapter: db.Row) -> workflow.Dropped | workflow.NeedsHuman | workflow.Waiting | None:
    """Judge the chapter as a library copy at junk's start, before its scan; return None or the outcome.

    Only what no junk can change is decided here: NeedsHuman for 2 or more confirmed published files of the chapter
    (its key, and its resolved volume: chapter_names.same_chapter) or a volume that cannot be read; Dropped for a
    download holding the published file's own pages (their digest); Waiting open_copy, its wait data the file's id,
    while the copy is an adopted file whose conversion is still to come (awaits_conversion; not for a chapter a person
    took), so that it is compared after junk once converted. None otherwise: no copy, a chapter that already names its
    file, or a copy after_junk judges once its junk is decided.
    """
    if chapter["published_file_id"] is not None:
        return None
    held = held_part(ctx, chapter, chapter["identity"], chapter["content_digest"])
    if held is not None:  # a part joined while this download was past discover
        return held
    published = copy_file(ctx.cfg, ctx.conn, chapter)
    if published is None or isinstance(published, workflow.NeedsHuman):
        return published
    # only a file measured from the library gives its pages' digest (a stored original's file was re-encoded)
    path = _file_path(ctx.cfg, published)
    if (
        published["pages_in"] is None
        and chapter["content_digest"] is not None
        and archive.pages_digest(path) == chapter["content_digest"]
    ):
        return _duplicate(ctx, chapter, published, "the same pages")
    if chapter["take_file"] is None and awaits_conversion(ctx.cfg, ctx.conn, published["id"]):
        return workflow.Waiting("open_copy", {"file_id": published["id"]})
    return None


def after_junk(
    ctx: workflow.Context, chapter: db.Row, ch_edit: edit.Edit
) -> workflow.Dropped | workflow.NeedsHuman | Take | None:
    """Apply the better-copy rule once junk has decided the chapter (SPEC "Library copies").

    ch_edit: its `edit.Edit`. None when it is no copy (or names its file), Take when it is a better copy (whose record
    hook writes published_file_id, took_file, and volume_cover inside Done.record's transaction); else the outcome: a
    duplicate's Dropped, or NeedsHuman (2 files, a volume that cannot be read, not the same chapter, or a better copy
    of a busy file, or an edit that drops every image: convert's reason). A chapter a person took (take_file) is judged
    by _taken, nothing measured.
    """
    if chapter["published_file_id"] is not None:
        return None
    published = copy_file(ctx.cfg, ctx.conn, chapter)
    if chapter["take_file"] is not None:
        return _taken(ctx, chapter, published)
    if published is None or isinstance(published, workflow.NeedsHuman):
        return published
    try:
        ours, theirs, layout = _copy_of(ctx, chapter, published, ch_edit)
    except plan.NeedsHuman as e:
        return workflow.NeedsHuman(str(e))
    download = config.to_local(ctx.cfg, chapter["download_path"])
    verdict = decide(ours, theirs, layout, lambda: other_art(ctx.cfg, download, published, layout))
    return _outcome(ctx, chapter, published, verdict)


def _taken(
    ctx: workflow.Context, chapter: db.Row, published: db.Row | workflow.NeedsHuman | None
) -> workflow.NeedsHuman | Take | None:
    """Judge a chapter a person took (SPEC "Library copies"): it takes the file it took when that is still its copy.

    published: copy_file's answer. Its NeedsHuman stands; another file is held naming both (a copy hold, which
    `chapter take` settles again); no copy is held while the file taken is still a confirmed file in the library (a
    volume or its chapter now tells them apart: no copy hold, as `chapter take` finds no copy), else the chapter is no
    copy.
    """
    if isinstance(published, workflow.NeedsHuman):
        return published
    chosen, cid = chapter["take_file"], chapter["id"]
    if published is not None and published["id"] == chosen:
        return _take(ctx, chapter, published)
    if published is not None:
        return workflow.NeedsHuman(
            f"{workflow.COPY_HELD}{published['library_path']} (file {published['id']}), not file {chosen}, which "
            f"chapter take chose: chapter take {cid} again, or chapter drop {cid}"
        )
    row = ctx.conn.execute("SELECT * FROM published_file WHERE id = %s AND state = 'confirmed'", (chosen,)).fetchone()
    if row is not None and _in_library(ctx.cfg, row):
        return workflow.NeedsHuman(
            f"chapter take chose the published {row['library_path']} (file {chosen}), which is no longer this "
            f"download's copy (a volume or its chapter now tells them apart): chapter drop {cid}, or retry {cid} once "
            "they agree"
        )
    return None


def take(cfg: config.Config, conn: db.Connection, chapter_id: int) -> db.Row:
    """Record a person's take of a chapter held as not the same chapter (`chapter take`); return the file it takes.

    The chapter must be takeable (workflow.takeable) and have 1 published copy (copy_file, read outside any
    transaction: it may read the download's ComicInfo.xml); workflow.take_chapter checks the chapter again and records
    the file. workflow.Refused otherwise.
    """
    row = workflow.takeable(conn, chapter_id)
    published = copy_file(cfg, conn, row)
    if published is None:
        msg = f"chapter {chapter_id}: no published file of this chapter is in the library"
        raise workflow.Refused(msg)
    if isinstance(published, workflow.NeedsHuman):
        msg = f"chapter {chapter_id}: {published.reason}"
        raise workflow.Refused(msg)
    workflow.take_chapter(conn, chapter_id, published["id"])
    return published


def earlier_copy(conn: db.Connection, chapter: db.Row) -> bool:
    """Return whether another download of the chapter's series that is not done has its chapter key and is ahead of it.

    Ahead: past junk (convert to confirm); or at junk, naming no published file, and before it by (discovery time, id).
    A chapter at junk that names its file is never ahead and never waits. A download at discover or validate is never
    ahead, and a rewrite chapter is no download. Reads only.
    """
    if chapter["published_file_id"] is not None:
        return False
    key = validation.chapter_key(chapter["identity"])
    ours = (chapter["discovered_at"], chapter["id"])
    rows = conn.execute(
        """SELECT id, identity, stage, published_file_id, discovered_at FROM chapter
        WHERE series_id = %s AND id <> %s AND kind = 'download' AND status <> 'done'
            AND stage IN ('junk', 'convert', 'comicinfo', 'publish', 'confirm')""",
        (chapter["series_id"], chapter["id"]),
    )
    return any(
        validation.chapter_key(r["identity"]) == key
        and (r["stage"] != "junk" or (r["published_file_id"] is None and (r["discovered_at"], r["id"]) < ours))
        for r in rows
    )


def rating(name: str) -> int:
    """Return the edition rating (RATINGS) of a download's or a published file's source name."""
    return RATINGS[names.rating(name)]


@dataclass(frozen=True)
class Measures[B: float | None]:
    """A copy's measurements the check compares: our copy's bits per pixel is always measured (B float).

    pages_in: its page count (SPEC "Library copies": the pages its junk edit makes of its images, 000_cover out).
    """

    pages_in: int
    median_page_width: int
    strip_length: int
    bpp: B  # bits per pixel; None when not known (a bulk file's pages are re-encoded)


@dataclass(frozen=True)
class Copy[B: float | None]:
    """A copy as the better-copy rule compares it: its measures, edition rating (rating) and junk removed.

    junk: `edit.junk_measure` of what its download lost; None when not known (our copy's: not decided yet; a published
    file's: none stored on the row). served: its page count as served (000_cover out), what a junk-in comparison
    counts.
    """

    measures: Measures[B]
    rating: int
    junk: float | None
    served: int


@dataclass(frozen=True)
class PublishedCopy(Copy[float | None]):
    """A published file as the better-copy rule compares a copy with it (published_copy).

    length: what the same-chapter test compares our length with (a page count, layout pages, or a strip length, layout
    strip); junk_out: whether our length is compared less our junk; shaped: whether its page count is after its
    conversion's joins and splits (its measures' pages_in; else as served, and ours is compared as served).
    """

    length: float
    junk_out: bool
    shaped: bool


@dataclass(frozen=True)
class Better:
    """Our copy is better: it replaces the published file."""


@dataclass(frozen=True)
class Duplicate:
    """Our copy is not better: a duplicate, dropped; reason says why."""

    reason: str


@dataclass(frozen=True)
class NotSameChapter:
    """Our copy's length or art is not the published copy's: not the same chapter, a person decides; reason says why."""

    reason: str


def _pages(cbz: Path) -> list[bytes]:
    """Return the bytes of a CBZ's pages in reading order, a cover page left out."""
    return [data for name, data in archive.pages(cbz) if not rewrite_covers.is_cover(name)]


def other_art(cfg: config.Config, cbz: Path, published: db.Row, layout: str) -> NotSameChapter | None:
    """Return why the download at cbz has not the published file's art (SPEC "Library copies"), None when it has.

    An art match below the layout's SAME_ART, copies that cannot be compared, or a published file that cannot be read.
    An error of the machine or the share (an OSError with an errno: a missing file too) is raised, as is a download
    that cannot be read, which validate has read.
    """
    ours = art_match.strip(_pages(cbz))
    try:
        theirs = art_match.strip(_pages(_file_path(cfg, published)))
    except images.DECODE_ERRORS as e:
        if isinstance(e, OSError) and e.errno is not None:
            raise
        return NotSameChapter(f"the published file cannot be read: {type(e).__name__}: {e}")
    score = art_match.match(ours, theirs)
    if score is None:
        return NotSameChapter("too little art to compare")
    if score < SAME_ART[layout]:
        return NotSameChapter(f"art match {score:.3f}, below {SAME_ART[layout]}")
    return None


def _other_chapter(
    ours: Copy[float], theirs: PublishedCopy, junk: float, layout: str, art: Callable[[], NotSameChapter | None]
) -> NotSameChapter | None:
    """Return why our copy, which lost junk, is not the published file's chapter, None when it is.

    Its length: our strip length, or our page count where theirs.shaped and else our served one, less junk where
    theirs.junk_out, beyond SAME_CHAPTER of theirs.length. Else its art: art's answer, asked only when the lengths
    agree, as it decodes both files.
    """
    strip = layout == "strip"
    shaped = strip or theirs.shaped
    length: float = ours.measures.strip_length if strip else ours.measures.pages_in if shaped else ours.served
    if theirs.junk_out:
        length -= junk
    if abs(length - theirs.length) <= SAME_CHAPTER * theirs.length:
        return art()
    measure = ("strip_length" if strip else "pages_in") + ("" if shaped else " as served")
    measure += " after junk" if theirs.junk_out else ""
    return NotSameChapter(f"{measure} {length:.0f} against {theirs.length:.0f}")


def decide(
    ours: Copy[float], theirs: PublishedCopy, layout: str, art: Callable[[], NotSameChapter | None]
) -> Better | Duplicate | NotSameChapter:
    """Apply the better-copy rule (SPEC "Library copies") to our copy, its junk decided, against the published file.

    In order: not the same chapter (_other_chapter: the length, then the art, art giving other_art's answer); a higher
    edition rating is Better, a lower one a Duplicate; a page width, or bits per pixel where theirs is known, below
    NOT_WORSE of theirs is a Duplicate. Else Better when no more junk (strip: by more than JUNK_ROWS; only where theirs
    is known) and at least 1 of: width WIDER, bits per pixel BPP_BETTER, less junk; else a Duplicate. Reads nothing
    itself; ValueError when our junk is not known.
    """
    if ours.junk is None:
        msg = "our copy's junk is not decided: the better-copy rule judges a copy after its junk"
        raise ValueError(msg)
    if (other := _other_chapter(ours, theirs, ours.junk, layout, art)) is not None:
        return other
    mine, its = ours.measures, theirs.measures
    if ours.rating != theirs.rating:
        return Better() if ours.rating > theirs.rating else Duplicate("a lower edition rating")
    if mine.median_page_width < NOT_WORSE * its.median_page_width:
        return Duplicate(f"median page width {mine.median_page_width} against {its.median_page_width}")
    if _bpp_compared(mine, its, lambda a, b: a < NOT_WORSE * b):
        return Duplicate(f"bits per pixel {mine.bpp:.2f} against {its.bpp:.2f}")
    more = less = False
    if theirs.junk is not None:
        margin = 0 if layout == "pages" else JUNK_ROWS
        more, less = ours.junk > theirs.junk + margin, ours.junk < theirs.junk - margin
    if more:
        return Duplicate(f"more junk removed: {ours.junk:g} against {theirs.junk:g}")
    better = (
        mine.median_page_width >= WIDER * its.median_page_width
        or _bpp_compared(mine, its, lambda a, b: a >= BPP_BETTER * b)
        or less
    )
    return Better() if better else Duplicate("no better in width, bits per pixel or junk")


def _outcome(
    ctx: workflow.Context, chapter: db.Row, published: db.Row, verdict: Better | Duplicate | NotSameChapter
) -> workflow.Dropped | workflow.NeedsHuman | Take:
    """Act on decide's verdict: a better copy takes its file, a duplicate is dropped, another chapter is held.

    A duplicate of a file whose chosen copy (take_chapter, source replace --take) is the chapter's Suwayomi chapter
    is taken as a better copy.
    """
    match verdict:
        case Better():
            return _take(ctx, chapter, published)
        case Duplicate(reason):
            chosen = published["take_chapter"]
            if chosen is not None and chosen == chapter["suwayomi_chapter_id"]:
                log.info("chapter %s: %s, but chosen with source replace --take: taken", chapter["id"], reason)
                return _take(ctx, chapter, published)
            return _duplicate(ctx, chapter, published, reason)
        case NotSameChapter(reason):
            return workflow.NeedsHuman(f"{workflow.COPY_HELD}{published['library_path']}: {reason}")


def _copy_of(
    ctx: workflow.Context, chapter: db.Row, published: db.Row, ch_edit: edit.Edit
) -> tuple[Copy[float], PublishedCopy, str]:
    """Return (our copy, the published copy, the series' layout) of the chapter's copy of published (copy_file's).

    Our copy: its page rows' measures and junk edit (our_copy). plan.NeedsHuman for an edit that drops every image.
    """
    pages = list(page_store.load(ctx.conn, chapter["id"]).values())
    if not pages:
        msg = f"chapter {chapter['id']} has no page rows: validate stores them"
        raise ValueError(msg)
    layout = plan.series_layout(ctx.conn, chapter["series_id"])
    ours = our_copy(f"chapter {chapter['id']}", pages, ch_edit, layout, PurePosixPath(chapter["download_path"]).stem)
    return ours, published_copy(ctx, published, layout.kind), layout.kind


def our_copy(
    what: str, pages: list[images.MeasuredPage], ch_edit: edit.Edit, layout: plan.SeriesLayout, name: str
) -> Copy[float]:
    """Return a download's copy as the better-copy rule compares it, its junk decided (SPEC "Library copies").

    pages: its measured pages; ch_edit: its `edit.Edit`; name: its file name's stem (its edition rating). Its lengths
    leave a 000_cover page out (rewrite_covers.content_pages; width and bits per pixel over every page, as
    publish.row_values stores them); its page count (layout pages) is the pages its edit's joins and split make
    (plan.reshaped), its served count beside it; its junk what the edit removes (`strip.junk_of`). plan.NeedsHuman for
    an edit that drops every image.
    """
    bpp = measures.bits_per_pixel(pages)
    lengths = measured(what, measures.summary(rewrite_covers.content_pages(pages)), bpp)
    shape = plan.reshaped(pages, ch_edit, layout.page_aspect) if layout.kind == "pages" else 0
    m = dataclasses.replace(
        measured(what, measures.summary(pages), bpp),
        pages_in=lengths.pages_in - shape,
        strip_length=lengths.strip_length,
    )
    return Copy(m, rating(name), strip.junk_of(ch_edit, layout.kind, pages), lengths.pages_in)


def copy_file(cfg: config.Config, conn: db.Connection, chapter: db.Row) -> db.Row | workflow.NeedsHuman | None:
    """Return the published file of the chapter's copy: the 1 lookup of it (the copy check and `chapter take`).

    Returned when the series has 1 confirmed published file of the chapter, still in the library; None when it has
    none; NeedsHuman for 2 or more, or a volume that cannot be read.
    """
    return _copy_among(cfg, chapter, confirmed_files(conn, chapter["series_id"]))


def confirmed_files(conn: db.Connection, series_id: int) -> list[db.Row]:
    """Return a series' confirmed published files, by id."""
    return conn.execute(
        "SELECT * FROM published_file WHERE series_id = %s AND state = 'confirmed' ORDER BY id", (series_id,)
    ).fetchall()


def copy_of(row: db.Row) -> str:
    """Return the copy a chapter or published file holds, as `decision.learned_on` names it.

    The JSON text [source, scanlator group key], the source null for a library file.
    """
    return json.dumps([row["source"], names.read_identity(row["identity"])[0]], ensure_ascii=False)


def file_copy_limit(file: db.Row) -> str | None:
    """Return the only copy whose search templates apply to a published file, None when every template does.

    A file a download took over (published_file.replaced) holds a replacement copy (SPEC "Junk decisions", Decisions).
    """
    return copy_of(file) if file["replaced"] else None


def copy_limit(cfg: config.Config, chapter: db.Row, files: Sequence[db.Row]) -> str | None:
    """Return the only copy whose search templates apply to a chapter, None when every template does.

    files: the series' confirmed published files. A conversion, rebuild or rework is the same copy as its file. Another
    download whose chapter the library holds is a replacement copy, and so is one of which that cannot be told (2 or
    more files, a volume that cannot be read, a download that is gone).
    """
    own = copy_of(chapter)
    if chapter["kind"] == "rewrite" or workflow.is_linked(chapter):
        file = next((f for f in files if f["id"] == chapter["published_file_id"]), None)
        return None if file is None else file_copy_limit(file)
    # A download naming a file took it, or was downloaded again in its conversion's place.
    path = chapter["download_path"]
    if chapter["published_file_id"] is not None or not path or workflow.unusable_here(path):
        return own
    try:
        held = _copy_among(cfg, chapter, files)
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        return own
    if held is None:
        return None
    if chapter["status"] == "done" and not isinstance(held, workflow.NeedsHuman) and copy_of(held) == own:
        return file_copy_limit(held)  # the file it was published as
    return own


def _copy_among(cfg: config.Config, chapter: db.Row, files: Sequence[db.Row]) -> db.Row | workflow.NeedsHuman | None:
    """Return copy_file's answer among the series' confirmed published files."""
    key = validation.chapter_key(chapter["identity"])
    rows = [r for r in files if validation.chapter_key(r["identity"]) == key and _in_library(cfg, r)]
    if rows:
        ours = functools.cache(
            lambda: chapter_names.download_volume(cfg, chapter["download_path"], fields=chapter["download_comicinfo"])
        )
        try:
            rows = [r for r in rows if chapter_names.same_chapter(ours, r["comicinfo_volume"], r["volume_source"])]
        except volumes.VolumeError as e:
            return workflow.NeedsHuman(str(e))
    if not rows:
        return None
    if len(rows) > 1:
        return workflow.NeedsHuman(
            f"the series has {len(rows)} published files of this chapter: {', '.join(r['library_path'] for r in rows)}"
        )
    return rows[0]


def _in_library(cfg: config.Config, published: db.Row) -> bool:
    """Return whether a published file is in the library, under its path or its queued one.

    A published file gone from the library is no copy: publishing replaces its record (SPEC "Publishing"); a file
    whose queued rewrite renamed it is in the library under its queued name (SPEC "Retroactive updates").
    """
    paths = (published["library_path"], published["pending_path"])
    return any(errors.exists(config.to_local(cfg, p)) for p in paths if p)


def published_copy(ctx: workflow.Context, published: db.Row, layout: str) -> PublishedCopy:
    """Return a published file as the better-copy rule compares a copy with it (SPEC "Library copies").

    Its original's measures (original), its edition rating, the junk its download lost (stored on the row), and the
    length the same-chapter test compares (a 000_cover page never counted), less its junk where known (junk_out):
    - a stored original: its page count less the pages its conversion's reshape took (layout pages: the row's
      reshaped), against ours; where reshaped is not known (published before it was recorded), as served, against
      ours as served;
    - measured from the library file of a bulk or pipeline file (its junk removed, its pages reshaped already): as
      measured, against ours less ours;
    - measured from an adopted file (origin library; its junk not known): as measured and as served, against ours as
      served with its junk in (judge makes a download wait while the file is still to be converted: this is a file
      whose conversion ended without converting it, or in source sample).
    """
    m = original(ctx, published)
    junk, stars, served = published["junk"], rating(published["source_name"]), m.pages_in
    length: float
    if published["pages_in"] is not None:  # a stored original: its junk is in it
        reshaped = published["reshaped"] if layout == "pages" else 0
        shaped, junk_out = reshaped is not None, junk is not None
        if reshaped is not None:
            m = dataclasses.replace(m, pages_in=served - reshaped)
        length = (m.strip_length if layout == "strip" else m.pages_in) - (junk if junk is not None else 0)
    else:  # measured from the library file: a bulk or pipeline file's junk is out of it already
        shaped = junk_out = published["origin"] != "library"
        length = m.strip_length if layout == "strip" else m.pages_in
    return PublishedCopy(m, stars, junk, served, length, junk_out=junk_out, shaped=shaped)


def _bpp_compared(
    ours: "Measures[float]", theirs: "Measures[float | None]", test: Callable[[float, float], bool]
) -> bool:
    """test(our bits per pixel, theirs), False where the published file's is not known; ours is always measured."""
    return theirs.bpp is not None and test(ours.bpp, theirs.bpp)


def measured[B: float | None](what: str, summary: measures.Summary | db.Row, bpp: B) -> Measures[B]:
    """Build the measures from a measures.summary of a copy's pages and its bits per pixel.

    The summary may instead be a stored published row, which holds the same 3 measures. ValueError for a summary of no
    pages.
    """
    pages_in, width, length = summary["pages_in"], summary["median_page_width"], summary["strip_length"]
    if pages_in is None or width is None or length is None:
        msg = f"{what}: no page measurements"
        raise ValueError(msg)
    return Measures(pages_in, width, length, bpp)


def held_part(
    ctx: workflow.Context,
    chapter: db.Row,
    identity: str,
    digest: str | None,
    *,
    fields: Mapping[str, str] | None = None,
) -> workflow.Dropped | workflow.NeedsHuman | None:
    """Drop a new download of a part N.j that a joined file of its series holds (SPEC "Split chapters").

    identity, digest: the download's (discover passes what it read; junk the chapter's). The joined file must be in the
    library (its path or its queued one) and of the same chapter (chapter_names.same_chapter: a volume that is not
    whole is NeedsHuman). The download is put aside the retention way and recorded handled `duplicate`.
    """
    if chapter["published_file_id"] is not None:
        return None
    key = validation.chapter_key(identity)
    number = names.number_key(key[2])
    if key[1] or number is None or not number[1]:
        return None
    rows = [
        r
        for r in ctx.conn.execute(
            "SELECT * FROM published_file WHERE series_id = %s AND joined_parts IS NOT NULL", (chapter["series_id"],)
        )
        if key in _held_by(r)
        and any(errors.exists(config.to_local(ctx.cfg, p)) for p in (r["library_path"], r["pending_path"]) if p)
    ]
    if not rows:
        return None
    stored_fields = chapter["download_comicinfo"] if fields is None else fields
    ours = functools.cache(
        lambda: chapter_names.download_volume(ctx.cfg, chapter["download_path"], fields=stored_fields)
    )
    try:
        rows = [r for r in rows if chapter_names.same_chapter(ours, r["comicinfo_volume"], r["volume_source"])]
    except volumes.VolumeError as e:
        return workflow.NeedsHuman(str(e))
    if not rows:
        return None
    workflow.holds_claim(ctx, chapter)
    retention.put(ctx.cfg, config.to_local(ctx.cfg, chapter["download_path"]))

    def record(conn: db.Connection) -> None:
        handled.record(conn, chapter["series_id"], identity, "duplicate", digest)

    return workflow.Dropped(f"part {key[2]} is held in the joined file {rows[0]['library_path']}", record)


def _held_by(file: db.Row) -> set[parts.Key]:
    """Return the part keys a joined published file holds."""
    season, _, number = validation.chapter_key(file["identity"])
    return parts.held(season, number, file["joined_parts"])


def _duplicate(ctx: workflow.Context, chapter: db.Row, published: db.Row, reason: str) -> workflow.Dropped:
    workflow.holds_claim(ctx, chapter)
    retention.put(ctx.cfg, config.to_local(ctx.cfg, chapter["download_path"]))

    def record(conn: db.Connection) -> None:
        handled.record(conn, chapter["series_id"], chapter["identity"], "duplicate", chapter["content_digest"])

    return workflow.Dropped(f"a duplicate of the published {published['library_path']}: {reason}", record)


def original(ctx: workflow.Context, published: db.Row) -> Measures[float | None]:
    """Return the published copy's original measurements.

    As stored when the pipeline published it, else measured from the library file (a bulk file, an adopted one, or one
    published before they were stored), its cover page left out. Each page is read whole and not decoded: an AVIF page
    gives no size from its first bytes. bpp: the original's bits per pixel; None when not stored, except for an adopted
    file (origin library), whose pages are its download's (a bulk file's pages are re-encoded).
    """
    if published["pages_in"] is not None:  # publish stores the 3 measures together
        return measured(published["library_path"], published, published["bpp"])
    sizes: list[tuple[int, int] | None] = []
    lengths: list[int] = []
    with zipfile.ZipFile(_file_path(ctx.cfg, published)) as z:
        for n in archive.archive_pages(z.namelist()):  # 1 page in memory at a time
            data = z.read(n)
            if not rewrite_covers.is_cover(n):
                sizes.append(images.dimensions(data))
                lengths.append(len(data))
    known = [s for s in sizes if s is not None]
    if not sizes or len(known) < len(sizes):
        msg = f"{published['library_path']}: page sizes cannot be read"
        raise ValueError(msg)
    pages: list[measures.SummaryPage] = [{"width": w, "height": h, "phash": None} for w, h in known]
    bpp = None
    if published["origin"] == "library":
        bpp = measures.bits_per_pixel(
            [{"width": w, "height": h, "bytes": n} for (w, h), n in zip(known, lengths, strict=True)]
        )
    return measured(published["library_path"], measures.summary(pages), bpp)


def _file_free(conn: db.Connection, file_id: int) -> bool:
    return (
        conn.execute(
            sql.SQL("SELECT 1 FROM published_file p WHERE p.id = %s AND NOT {}").format(
                workflow.FILE_BUSY.format(p=sql.Identifier("p"))
            ),
            (file_id,),
        ).fetchone()
        is not None
    )


def _take(ctx: workflow.Context, chapter: db.Row, published: db.Row) -> Take | workflow.NeedsHuman:
    """Prepare the better copy to take its file (its 1 open chapter) and the file's volume cover inside Done.record.

    Checks NOT FILE_BUSY before reading the cover, returning NeedsHuman immediately for a busy file, and re-checks
    NOT FILE_BUSY inside Done.record's transaction so published_file_id, took_file, volume_cover, and stage='convert'
    commit atomically.
    """
    if not _file_free(ctx.conn, published["id"]):
        return workflow.NeedsHuman(
            f"a better copy of the published {published['library_path']}, which is busy with a change (status "
            "lists it): retry once its rewrite has finished"
        )
    cover = rewrite_covers.held_cover(ctx, published)

    def record(conn: db.Connection) -> None:
        if not _file_free(conn, published["id"]):
            msg = f"published file {published['id']} ({published['library_path']}) became busy before junk finished"
            raise RuntimeError(msg)
        conn.execute(
            "UPDATE chapter SET published_file_id = %s, took_file = true WHERE id = %s",
            (published["id"], chapter["id"]),
        )
        if cover is None:
            conn.execute("DELETE FROM volume_cover WHERE chapter_id = %s", (chapter["id"],))
        else:
            conn.execute(
                """INSERT INTO volume_cover (chapter_id, path, sha256, volume) VALUES (%s, %s, %s, %s)
                ON CONFLICT (chapter_id) DO UPDATE SET path = excluded.path, sha256 = excluded.sha256,
                    volume = excluded.volume""",
                (chapter["id"], *cover),
            )

    return Take(record=record)
