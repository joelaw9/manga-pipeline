"""Workflow rules (SPEC "Parts", "State", "Chapter stages", "Needs human").

Scope, claims, outcomes, waits, attempts, needs_human and priority.

The only module that writes chapter.stage, status, waiting_on, wait_data, attempts and claimed_by, and series.status.
A part claims a chapter in 1 short transaction, runs its stage with no transaction open, and records the outcome in
another, guarded so a row a person changed meanwhile keeps their change.
"""

import json
import logging
import os
import re
import socket
import time
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple, TypedDict, final

from manga_pipeline import config, db, errors, lock, notify, pause, strip
from manga_pipeline.clients import discord as discord_client
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.db import sql
from manga_pipeline.errors import Refused, Unreachable, is_share_error
from manga_pipeline.junk import ocr, scan_store, segment
from manga_pipeline.metadata import sources as metadata_sources
from manga_pipeline.replies import Json
from manga_pipeline.replies import kavita as kavita_replies
from manga_pipeline.replies import suwayomi as suwayomi_replies

log = logging.getLogger(__name__)
HEARTBEAT_INTERVAL_S = 60.0  # minimum seconds between standalone `<owner>.last_heartbeat` writes
_hb_clock = time.monotonic  # Heartbeat's monotonic clock (patched in tests)
STAGES = ("discover", "validate", "junk", "convert", "comicinfo", "publish", "confirm")
PART_STAGES: dict[str, tuple[str, ...]] = {
    "intake": ("discover", "validate"),
    "process": ("junk", "convert"),
    "export": ("comicinfo", "publish", "confirm"),
}
# The scope filter of every work-picking query, on series s: in_scope's rule in SQL, with the named parameters of
# scope_params. tests/test_workflow.py runs both forms over 1 table of cases.
SCOPE = sql.SQL("""(s.kavita_library_id IS NULL OR s.kavita_library_id = %(scope_library)s::bigint)
    AND (cardinality(%(scope_only)s::text[]) = 0 OR s.name = ANY(%(scope_only)s::text[])
        OR s.alt_name = ANY(%(scope_only)s::text[]) OR s.comicinfo_series = ANY(%(scope_only)s::text[])
        OR s.localized_name = ANY(%(scope_only)s::text[]) OR s.original_name = ANY(%(scope_only)s::text[]))""")
# A series s whose chapters may be worked: not a new series waiting to be admitted (SPEC "Series identification": a
# held one's chapters are recorded and wait for its name and folder).
ADMITTED = sql.SQL("NOT (s.origin = 'new' AND s.admitted_at IS NULL)")
# Below paths.staging: the folders of the links that are conversions' and rebuilds' downloads (SPEC "State").
LINK_FOLDER = config.LINK_FOLDER
# A chapter {c} whose download is such a link (stored paths are fixed text: "staging/<folder>/..."); a chapter with no
# download (a rewrite, a join) is not one: false, never null.
_LINKED = f"starts_with(coalesce({{c}}.download_path, ''), 'staging/{LINK_FOLDER}/')"
LINKED = sql.SQL(_LINKED)
_ADOPTED_FILE = """EXISTS (SELECT 1 FROM published_file adopted_file
    WHERE adopted_file.id = {c}.published_file_id AND adopted_file.origin = 'library')"""
# A chapter {c} that replaces an adopted file, or a rebuild (SPEC "State"): it names a published file of origin
# library (its conversion, or a better copy that took it), or its download is a link of its file (a rebuild). Picked
# after every other chapter; it holds back only other such chapters in the claim gates. Fill {c} with
# sql.Identifier(alias).
REPLACES_ADOPTED = sql.SQL(f"({_ADOPTED_FILE} OR {_LINKED})")
# A chapter {c} still to finish discover: ready or claimed there (a waiting one has stopped to wait). Fill {c} with
# sql.Identifier(alias).
AT_DISCOVER = sql.SQL("({c}.stage = 'discover' AND {c}.status IN ('ready', 'claimed'))")
# A rebuild {c} (SPEC "Retroactive updates"): its download is a link of a file not of origin library. A done
# conversion matches too (its file is of origin pipeline once replaced): read it with an open-chapter filter.
REBUILD = sql.SQL(f"({_LINKED} AND NOT {_ADOPTED_FILE})")
# Chapter {c}, the own conversion of published file {p} held for a person (SPEC "Publishing", removing a file): a
# needs_human download naming the adopted file, its download a link of it, not a better copy that took it, with no
# re-download. Fill {c} and {p} with sql.Identifier(alias).
OWN_CONVERSION = sql.SQL(
    f"""({{c}}.kind = 'download' AND {{c}}.status = 'needs_human' AND {{c}}.published_file_id = {{p}}.id
    AND {{p}}.origin = 'library' AND {_LINKED} AND NOT {{c}}.took_file AND {{c}}.redownload IS NULL)"""
)
# A chapter {c} that failed less than RETRY_PAUSE ago is claimed by no machine (SPEC "Chapter stages"). Fill {c} with
# sql.Identifier(alias).
RETRY_PAUSE = timedelta(minutes=5)
NOT_PAUSED = sql.SQL("({c}.retry_after IS NULL OR {c}.retry_after <= %(now)s)")
# A stored path holding a name Windows cannot use over the share (SPEC "Parts"): a Windows machine skips it.
WINDOWS_UNUSABLE = r"""([<>:"|?*]|[. ](/|$))"""
# Columns of a queued rewrite on its published_file row, cleared together (aliased by rewrite.py).
FILE_PENDING = (
    "pending_path",
    "pending_staged",
    "pending_size",
    "pending_volume",
    "pending_volume_source",
    "pending_step",
    "pending_cover",
    "pending_copy",
    "pending_title",
    "pending_unedited",
    "pending_parts",
    "pending_previous",
    "pending_removed",
    "pending_junk",
)
FILE_CARRY = (
    "carry_pages_read",
    "carry_old_pages",
    "carry_new_pages",
    "carry_page_shift",
    "carry_kavita_modified",
    "carry_cover",
)
# A published file busy with a change, {p} its alias (fill it with sql.Identifier(alias)): an open chapter names it (a
# rewrite or a copy) or joins it, a queued rewrite or a queued join holds it, a wait for Kavita, a cover refresh due, or
# a failed rewrite. No new rewrite, copy, join or gone-row reuse takes it meanwhile.
FILE_BUSY = sql.SQL("""({p}.pending_path IS NOT NULL OR {p}.indexed_since IS NOT NULL OR {p}.pending_error IS NOT NULL
    OR {p}.carry_cover IS TRUE OR EXISTS (
        SELECT 1 FROM chapter b WHERE b.published_file_id = {p}.id AND b.status <> 'done')
    OR EXISTS (SELECT 1 FROM chapter j WHERE j.join_parts IS NOT NULL AND j.status <> 'done'
        AND {p}.id = ANY(j.join_parts))
    OR EXISTS (SELECT 1 FROM published_file q WHERE q.pending_parts IS NOT NULL AND {p}.id = ANY(q.pending_parts)))""")


def _is_windows() -> bool:
    """Return whether this host is Windows (isolated for testing without mutating os.name)."""
    return os.name == "nt"


def unusable_here(stored: str) -> bool:
    """Return whether this machine cannot open a stored path: on Windows, one WINDOWS_UNUSABLE matches.

    The claim query tests the same in SQL (its `unusable` parameter).
    """
    return _is_windows() and re.search(WINDOWS_UNUSABLE, stored) is not None


def owner(part: str) -> str:
    """Return who a part's claims and run lock name (SPEC "State", "Run lock").

    process runs once per machine, so its owner carries the host name; intake and export run once in the fleet.
    """
    return f"{part}@{socket.gethostname()}" if part == "process" else part


def claim_name(chapter: db.Row) -> str:
    """Return <chapter id>-<claim count>: the name a claimed chapter's scratch folder and staged file carry.

    So 2 claims of 1 chapter never share a file (SPEC "State").
    """
    return f"{chapter['id']}-{chapter['claim_count']}"


CLAIM_NAME = r"\d+-\d+"  # what claim_name gives, for the start-of-run clean-ups


class ClaimLost(RuntimeError):  # noqa: N818  # a signal, not an error (PEP 8: the Error suffix is for errors)
    """The run no longer holds the chapter's claim (it was freed while the run slept or lost its connection).

    The chapter ends with no outcome and no attempt (SPEC "State").
    """


@dataclass
class KavitaCache:
    """What a run learnt from Kavita once (SPEC "Publishing"): the library listing, each new series' id search."""

    listing: list[kavita_replies.Series] | None = None  # the library's series (kavita_link.listing), None: not read yet
    attach: dict[int, int | None] = field(default_factory=dict)  # {series id: its Kavita id once searched for}


@dataclass
class SuwayomiCache:
    """What a run learnt from Suwayomi once: library manga and re-download search/chapter hits."""

    library: list[suwayomi_replies.Manga] | None = None
    searches: dict[tuple[str, str], list[suwayomi_replies.Manga]] = field(default_factory=dict)
    fetched_chapters: dict[int, list[suwayomi_replies.Chapter]] = field(default_factory=dict)


class Heartbeat:
    """Throttled cooperative check-ins writing `meta["<owner>.last_heartbeat"]` on the run's own connection."""

    def __init__(self, conn: db.Connection, owner: str, *, interval_s: float = HEARTBEAT_INTERVAL_S) -> None:
        """Create a heartbeat writer for `owner` on `conn`, writing at most once every `interval_s` seconds."""
        self._conn = conn
        self._owner = owner
        self._interval_s = interval_s
        self._last: float | None = None

    def in_tx(self, stamp: str) -> None:
        """Record `stamp` as `last_heartbeat` inside the caller's open write transaction and reset the throttle."""
        db.meta_set(self._conn, f"{self._owner}.last_heartbeat", stamp)
        self._last = _hb_clock()

    def beat(self) -> bool:
        """Write `last_heartbeat` if `interval_s` elapsed; skip on `LockNotAvailable`, propagate other `db.Error`."""
        now_m = _hb_clock()
        if self._last is not None and now_m - self._last < self._interval_s:
            return False
        try:
            with db.transaction(self._conn):
                stamp = db.now(self._conn)
                db.meta_set(self._conn, f"{self._owner}.last_heartbeat", stamp)
        except db.LockNotAvailable as e:
            log.warning("%s: heartbeat skipped (write lock busy): %s", self._owner, e)
            self._last = _hb_clock()
            return False
        self._last = _hb_clock()
        return True


@dataclass(frozen=True)
class Context:
    """A run's state: context builds it from the config.

    A caller that holds its clients (a test's fakes) gives every field.
    """

    cfg: config.Config
    conn: db.Connection  # the command's connection (cli.main), holding its run lock
    part: str
    owner: str  # who this run's claims name
    # The run's 1 client of each service (SPEC "Services"): what it learns holds for the run.
    suwayomi: suwayomi_client.Suwayomi
    kavita: kavita_client.Kavita
    # The metadata sources' clients: intake's check and validate's volume covers.
    sources: metadata_sources.Sources
    # Discord, None when off: export sends the queued reports through it (SPEC "Needs human").
    discord: discord_client.Discord | None
    # Chapters that failed in this run: tried again by a later run, so 1 run never spends all their attempts.
    failed: set[int] = field(default_factory=set)
    # Chapters left ready for the next run (RecordRetryError): not claimed again in this run.
    deferred: set[int] = field(default_factory=set)
    # {stage: service} for the stages whose service was unreachable, or failed on this machine (MachineFaultError), in
    # this run: not claimed again until a later run.
    unreachable: dict[str, str] = field(default_factory=dict)
    # Published file ids skipped as missing or unreadable during validate in this run (avoid repeat reads).
    unmeasured_skipped: set[int] = field(default_factory=set)
    # {published_file_id: library_path} for corrupt archives / undecodable pages seen at validate (queued by intake).
    corrupt_published: dict[int, str] = field(default_factory=dict)
    # Outcomes of this run by kind: done, waiting, failed.
    counts: Counter[str] = field(default_factory=Counter)
    # What the run learnt from Kavita once: the library listing, each new series' id search (SPEC "Publishing").
    kavita_cache: KavitaCache = field(default_factory=KavitaCache)
    # What the run learnt from Suwayomi once: shared across discovery, metadata step, and re-downloads.
    suwayomi_cache: SuwayomiCache = field(default_factory=SuwayomiCache)
    # True for a --scheduled part run: drain stops before the next claim once the automation is paused.
    scheduled: bool = False
    # Optional target filter for manual process runs (SPEC "Parts"): mutually exclusive.
    target_series: tuple[int, ...] | None = None
    target_chapters: tuple[int, ...] | None = None
    # Cooperative progress heartbeat for non-targeted part runs (None in targeted runs and direct test Contexts).
    heartbeat: Heartbeat | None = None

    def __post_init__(self) -> None:
        """Reject conflicting target_series and target_chapters on one Context."""
        if self.target_series is not None and self.target_chapters is not None:
            msg = "Context cannot set both target_series and target_chapters"
            raise ValueError(msg)

    @property
    def targeted(self) -> bool:
        """Return whether this run targets specific series or chapters."""
        return self.target_series is not None or self.target_chapters is not None

    def beat(self) -> bool:
        """Record a throttled check-in when this Context carries a Heartbeat."""
        return False if self.heartbeat is None else self.heartbeat.beat()


def suwayomi_library(ctx: Context) -> list[suwayomi_replies.Manga]:
    """Return Suwayomi's library manga list, read once per run."""
    if ctx.suwayomi_cache.library is None:
        ctx.suwayomi_cache.library = list(ctx.suwayomi.library_manga())
    return ctx.suwayomi_cache.library


def context(cfg: config.Config, conn: db.Connection, part: str, *, scheduled: bool = False) -> Context:
    """Build the part's run state from cfg: its owner and its 1 client of each service and metadata source."""
    return Context(
        cfg,
        conn,
        part,
        owner=owner(part),
        suwayomi=suwayomi_client.from_config(cfg),
        kavita=kavita_client.from_config(cfg),
        sources=metadata_sources.new_sources(),
        discord=discord_client.from_config(cfg),
        scheduled=scheduled,
    )


def paused(ctx: Context) -> bool:
    """Return whether this scheduled run should stop because the automation is paused."""
    return ctx.scheduled and pause.paused(ctx.conn) is not None


def _stop_if_paused(ctx: Context, stages: Collection[str]) -> bool:
    if not ctx.scheduled:
        return False
    since = pause.paused(ctx.conn)
    if since is None:
        return False
    log.info(
        "%s: automation paused since %s: stopping before the next %s claim",
        ctx.owner,
        since,
        "/".join(stages),
    )
    return True


@dataclass(frozen=True)
class Done:
    """The stage is done: the chapter is ready at its next stage, attempts 0, or done after its last stage."""

    # Writes that belong with the outcome (e.g. the published_file row of a rename): run in the outcome's transaction.
    record: Callable[[db.Connection], object] | None = None  # its result is ignored
    # Side effects that must run only after the outcome's transaction commits (e.g. moving ML decisions' pictures).
    after_commit: Callable[[], object] | None = None  # its result is ignored
    # End the chapter at its current stage (status='done', last_error=NULL, preserving notes).
    finish: bool = False


@dataclass(frozen=True)
class Waiting:
    """The chapter waits on `on`, with its wait data; end_waits ends the wait."""

    on: str
    data: dict[str, Json] = field(default_factory=dict)
    record: Callable[[db.Connection], object] | None = None  # its result is ignored
    # Side effects that must run only after the outcome's transaction commits (e.g. moving ML decided/ PNGs).
    after_commit: Callable[[], object] | None = None  # its result is ignored


@dataclass(frozen=True)
class Ready:
    """The chapter stays ready at its stage, with no attempt.

    When `reclaim` is true (the junk stage after a scan), it may be claimed again in this run; when false (an outcome's
    record raised RecordRetryError), it waits for the next run so a repeating conflict cannot loop (SPEC "Chapter
    stages").
    """

    record: Callable[[db.Connection], object] | None = None  # its result is ignored
    reason: str = "scanned"
    reclaim: bool = True


@dataclass(frozen=True)
class Failed:
    """The stage failed: 1 attempt and its error recorded.

    The chapter is ready again after RETRY_PAUSE, or needs_human once it reaches workflow.attempt_limit.
    """

    error: str


@dataclass(frozen=True)
class Dropped:
    """The chapter leaves the pipeline where it stands, never published (status done at its stage)."""

    reason: str
    record: Callable[[db.Connection], object] | None = None  # its result is ignored


@dataclass(frozen=True)
class NeedsHuman:
    """No further attempt can change the result: the chapter is needs_human at once."""

    reason: str
    record: Callable[[db.Connection], object] | None = None  # its result is ignored
    # Side effects that must run only after the outcome's transaction commits (e.g. moving ML decided/ PNGs).
    after_commit: Callable[[], object] | None = None  # its result is ignored


OUTCOMES = Done | Waiting | Failed | Dropped | NeedsHuman | Ready
RECORDED = Done | Dropped | Waiting | Ready | NeedsHuman  # outcomes that may carry a record
type Stage = Callable[[Context, db.Row], OUTCOMES]  # a stage's run(ctx, chapter)
type WaitCheck = Callable[[Context, db.Row], bool | NeedsHuman]  # whether a chapter's wait is over (end_waits)


class ScopeParams(TypedDict):
    """The parameters SCOPE names: the Kavita library and series.only."""

    scope_library: int
    scope_only: list[str]


def in_scope(cfg: config.Config, series_names: Iterable[str], kavita_library_id: int | None) -> bool:
    """Return whether a series is worked.

    Kavita holds it in the library kavita.library_id or does not hold it yet (kavita_library_id None: a new series),
    and series.only is empty or names it by any of series_names. SQL's form is SCOPE.
    """
    if kavita_library_id is not None and kavita_library_id != cfg["kavita"]["library_id"]:
        return False
    only = cfg["series"]["only"]
    return not only or any(name in only for name in series_names)


def row_names(row: db.Row) -> list[str]:
    """Return the names series.only may give a series row by (SCOPE's columns).

    Its name, a hand-placed folder's ComicInfo Series, its ComicInfo Series name and its Kavita localized and original
    names.
    """
    names = ("name", "alt_name", "comicinfo_series", "localized_name", "original_name")
    return [row[n] for n in names if row[n]]


def row_in_scope(cfg: config.Config, row: db.Row) -> bool:
    """Return whether a series row is worked: in_scope over its row_names and its Kavita library id."""
    return in_scope(cfg, row_names(row), row["kavita_library_id"])


def scope_params(cfg: config.Config) -> ScopeParams:
    """Return the parameters SCOPE names (series.only holds text: preflight's workflow settings check)."""
    return {"scope_library": cfg["kavita"]["library_id"], "scope_only": list(cfg["series"]["only"])}


def after(stamp: str, delta: timedelta) -> str:
    """Return a stored time plus delta, in the stored form."""
    return (datetime.fromisoformat(stamp) + delta).isoformat(timespec="seconds")


@dataclass(frozen=True)
class NewChapter:
    """A discovered download, as add_chapter records it. The Suwayomi fields are None for a hand-placed one."""

    series_id: int
    identity: str  # names.identity's JSON
    download_path: str  # stored form
    suwayomi_chapter_id: int | None
    source: str | None  # the Suwayomi source's display name
    source_url: str | None  # the chapter's page at its source
    published_file_id: int | None = None  # the published file it replaces: an adopted file's conversion (SPEC "State")


def add_chapter(conn: db.Connection, new: NewChapter) -> int | None:
    """Record a discovered download as a chapter ready at the first stage; runs inside the caller's transaction.

    Returns its id; None when it names a published file another open chapter already names (nothing inserted).
    """
    db.require_transaction(conn, "add_chapter")
    stamp = db.now(conn)
    row = conn.execute(
        """INSERT INTO chapter (series_id, kind, identity, download_path, suwayomi_chapter_id, source, source_url,
            published_file_id, stage, status, discovered_at, updated_at)
        VALUES (%s, 'download', %s, %s, %s, %s, %s, %s, %s, 'ready', %s, %s)
        ON CONFLICT (published_file_id) WHERE published_file_id IS NOT NULL AND status != 'done' DO NOTHING
        RETURNING id""",
        (
            new.series_id,
            new.identity,
            new.download_path,
            new.suwayomi_chapter_id,
            new.source,
            new.source_url,
            new.published_file_id,
            STAGES[0],
            stamp,
            stamp,
        ),
    ).fetchone()
    return None if row is None else row[0]


def claim(ctx: Context, stages: Iterable[str], series_id: int | None = None, *, clip_sha: str = "") -> db.Row | None:
    """Claim the next ready chapter at one of stages, by priority.

    A chapter that replaces an adopted file (REPLACES_ADOPTED) after every other, then series Kavita knows before new
    series, then the oldest discovery, then id. Chapters of a needs_human series, out of scope, failed or deferred in
    this run, or
    at a stage in ctx.unreachable are not picked; nor is a convert-stage chapter while its
    series has a ready junk-stage chapter (a series' junk is decided before any of it converts), nor a scanned
    junk-stage chapter while its series has a ready junk-stage chapter not yet scanned (every one is scanned before any
    is decided; a scan is current while its series and content digest are the chapter's). In both of those gates a
    chapter that does not replace an adopted file ignores those that do: a download is decided and converted without
    waiting for its series' conversions to be scanned, while a conversion waits for every chapter of its series. When
    ctx.target_series or ctx.target_chapters is set, only matching series or chapters are claimed; with
    ctx.target_chapters set, both gates check only the targeted chapters (SPEC "Parts"). A
    new series' chapter waits at validate while its series has no naming basis and any of its chapters is at discover
    (the basis is chosen over the whole batch), and at junk while its series has no layout, fewer than
    strip.SAMPLE_CHAPTERS of its chapters past validate (with a download path this machine can use) and any chapter
    still at discover or validate (SPEC "State"). Nor is a chapter of a series in which any chapter is claimed at this
    part's stages, or of a series sharing that series' rules key (machines work different series), nor one that failed
    less than RETRY_PAUSE ago. In the same transaction the claims of every other owner of this part whose run lock is no
    longer held are freed first (SPEC "State"). Returns the claimed row (its claim_count is this claim's), or None when
    nothing is ready.
    """
    if series_id is not None and ctx.targeted:
        msg = "claim cannot combine series_id with a targeted Context"
        raise ValueError(msg)
    series_ids = (
        [series_id] if series_id is not None else (list(ctx.target_series) if ctx.target_series is not None else None)
    )
    chapter_ids = list(ctx.target_chapters) if ctx.target_chapters is not None else None
    stages = [s for s in stages if s not in ctx.unreachable]
    with db.transaction(ctx.conn):
        free_dead_claims(ctx.conn, part=ctx.part, owner=ctx.owner)  # other owners' dead claims: ready again
        params = _params(
            ctx,
            stages=stages,
            series_ids=series_ids,
            chapter_ids=chapter_ids,
            failed=sorted(ctx.failed | ctx.deferred),
            part_stages=list(PART_STAGES[ctx.part]),
            windows=_is_windows(),
            unusable=WINDOWS_UNUSABLE,
            sample_chapters=strip.SAMPLE_CHAPTERS,
        )
        row = ctx.conn.execute(
            sql.SQL("""UPDATE chapter SET status = 'claimed', claimed_by = %(owner)s, claim_count = claim_count + 1,
                updated_at = %(now)s
            WHERE id = (
                WITH unscanned AS MATERIALIZED (
                    SELECT u.series_id, bool_or(NOT {u_adopted}) AS plain
                    FROM chapter u
                    WHERE u.stage = 'junk' AND u.status = 'ready' AND u.id <> ALL(%(failed)s::bigint[])
                        AND {u_not_paused}
                        AND (%(series_ids)s::bigint[] IS NULL OR u.series_id = ANY(%(series_ids)s::bigint[]))
                        AND (%(chapter_ids)s::bigint[] IS NULL OR u.id = ANY(%(chapter_ids)s::bigint[]))
                        AND NOT {u_scanned}
                    GROUP BY u.series_id)
                SELECT c.id FROM chapter c JOIN series s ON s.id = c.series_id
                WHERE c.status = 'ready' AND c.stage = ANY(%(stages)s::text[])
                    AND s.status = 'ok' AND {scope} AND {admitted}
                    AND (%(series_ids)s::bigint[] IS NULL OR c.series_id = ANY(%(series_ids)s::bigint[]))
                    AND (%(chapter_ids)s::bigint[] IS NULL OR c.id = ANY(%(chapter_ids)s::bigint[]))
                    AND c.id <> ALL(%(failed)s::bigint[]) AND {c_not_paused}
                    AND NOT (%(windows)s AND (coalesce(c.download_path, (
                            SELECT f.library_path FROM published_file f WHERE f.id = c.published_file_id), '')
                            ~ %(unusable)s
                        OR coalesce(s.folder, '') ~ %(unusable)s))
                    AND NOT EXISTS (
                        SELECT 1 FROM chapter o JOIN series os ON os.id = o.series_id
                        WHERE o.status = 'claimed' AND o.stage = ANY(%(part_stages)s::text[])
                            AND (o.series_id = c.series_id OR os.rules_key = s.rules_key))
                    AND NOT (c.stage = 'convert' AND EXISTS (
                        SELECT 1 FROM chapter j
                        WHERE j.series_id = c.series_id AND j.stage = 'junk' AND j.status = 'ready'
                            AND (%(chapter_ids)s::bigint[] IS NULL OR j.id = ANY(%(chapter_ids)s::bigint[]))
                            AND j.id <> ALL(%(failed)s::bigint[]) AND {j_not_paused}
                            AND ({c_adopted} OR NOT {j_adopted})))
                    AND NOT (c.stage = 'junk' AND {c_scanned} AND EXISTS (
                        SELECT 1 FROM unscanned x WHERE x.series_id = c.series_id AND ({c_adopted} OR x.plain)))
                AND NOT (c.stage = 'validate' AND s.origin = 'new' AND s.naming_basis IS NULL AND EXISTS (
                    SELECT 1 FROM chapter d WHERE d.series_id = c.series_id AND {d_at_discover}))
                AND NOT (c.stage = 'junk' AND s.origin = 'new'
                    AND NOT EXISTS (SELECT 1 FROM series_conversion sc WHERE sc.series_id = s.id)
                    AND (SELECT count(*) FROM chapter p
                        WHERE p.series_id = c.series_id AND p.kind = 'download' AND p.status <> 'done'
                            AND p.stage NOT IN ('discover', 'validate')
                            AND NOT (%(windows)s AND coalesce(p.download_path, '') ~ %(unusable)s))
                        < %(sample_chapters)s
                    AND EXISTS (
                        SELECT 1 FROM chapter d WHERE d.series_id = c.series_id
                            AND d.stage IN ('discover', 'validate') AND d.status IN ('ready', 'claimed')))
                ORDER BY {c_adopted}, s.origin = 'new' AND s.kavita_series_id IS NULL, c.discovered_at, c.id
                LIMIT 1)
            RETURNING *""").format(
                c_adopted=REPLACES_ADOPTED.format(c=sql.Identifier("c")),
                j_adopted=REPLACES_ADOPTED.format(c=sql.Identifier("j")),
                u_adopted=REPLACES_ADOPTED.format(c=sql.Identifier("u")),
                scope=SCOPE,
                admitted=ADMITTED,
                c_not_paused=NOT_PAUSED.format(c=sql.Identifier("c")),
                j_not_paused=NOT_PAUSED.format(c=sql.Identifier("j")),
                d_at_discover=AT_DISCOVER.format(c=sql.Identifier("d")),
                u_not_paused=NOT_PAUSED.format(c=sql.Identifier("u")),
                c_scanned=scan_store.scanned_sql(
                    sql.Identifier("c"),
                    segment_version=segment.SEGMENT_VERSION,
                    ocr_version=ocr.OCR_VERSION,
                    embedding_version=clip_sha or None,
                ),
                u_scanned=scan_store.scanned_sql(
                    sql.Identifier("u"),
                    segment_version=segment.SEGMENT_VERSION,
                    ocr_version=ocr.OCR_VERSION,
                    embedding_version=clip_sha or None,
                ),
            ),
            params,
        ).fetchone()
        if row is not None and ctx.heartbeat is not None:
            ctx.heartbeat.in_tx(str(params["now"]))
        return row


def free_dead_claims(conn: db.Connection, *, part: str | None = None, owner: str | None = None) -> int:
    """Free claims whose owner holds no run lock; return how many were freed.

    With part set, restricts to that part's owners; with owner set, skips that owner. Safe inside or outside a
    transaction (SPEC "State").
    """
    if db.in_transaction(conn):
        return _free_dead_claims_tx(conn, part=part, owner=owner)
    with db.transaction(conn):
        return _free_dead_claims_tx(conn, part=part, owner=owner)


def _free_dead_claims_tx(conn: db.Connection, *, part: str | None, owner: str | None) -> int:
    clauses = [
        sql.SQL("c.status = 'claimed'"),
        sql.SQL("NOT {}").format(lock.held_sql(sql.Identifier("c", "claimed_by"))),
    ]
    params: dict[str, object] = {"now": db.now(conn)}
    if owner is not None:
        clauses.append(sql.SQL("c.claimed_by <> %(owner)s"))
        params["owner"] = owner
    if part is not None:
        clauses.append(sql.SQL("(c.claimed_by = %(part)s OR starts_with(c.claimed_by, %(part)s || '@'))"))
        params["part"] = part
    freed = conn.execute(
        sql.SQL("""UPDATE chapter c SET status = 'ready', claimed_by = NULL, updated_at = %(now)s
        WHERE {where}
        RETURNING c.id, c.claimed_by""").format(where=sql.SQL(" AND ").join(clauses)),
        params,
    ).fetchall()
    who = owner or "pipeline"
    for row in freed:
        log.info("%s: freed chapter %s: its owner %s holds no run lock", who, row["id"], row["claimed_by"])
    return len(freed)


def series_with_ready(ctx: Context, stages: Iterable[str]) -> list[int]:
    """Ids of the in-scope, not needs_human series with a ready chapter at one of stages, in priority order.

    A series whose ready chapters all replace an adopted file after every other, then claim's order.
    """
    rows = ctx.conn.execute(
        sql.SQL("""SELECT c.series_id FROM chapter c JOIN series s ON s.id = c.series_id
        WHERE c.status = 'ready' AND c.stage = ANY(%(stages)s::text[]) AND s.status = 'ok' AND {scope}
            AND {admitted} AND {not_paused}
        GROUP BY c.series_id, s.origin, s.kavita_series_id
        ORDER BY bool_and({adopted}), s.origin = 'new' AND s.kavita_series_id IS NULL, MIN(c.discovered_at),
            MIN(c.id)""").format(
            scope=SCOPE,
            admitted=ADMITTED,
            not_paused=NOT_PAUSED.format(c=sql.Identifier("c")),
            adopted=REPLACES_ADOPTED.format(c=sql.Identifier("c")),
        ),
        _params(ctx, stages=list(stages)),
    )
    return [row[0] for row in rows]


def work(ctx: Context, chapter: db.Row, stage: Stage) -> OUTCOMES | ClaimLost | Unreachable:
    """Run stage(ctx, chapter) on a claimed chapter, record its outcome and log it.

    Any exception from the stage is Failed, except Unreachable (and a share error, a full disk included, which is
    Unreachable("share"): share_errors): that leaves the chapter ready with its attempts unchanged, and the chapter's
    stage is not claimed again in this run; and except database lock timeouts and broken connections
    (db.LockNotAvailable, db.OperationalError), which propagate so the run ends without charging an attempt. After a
    MachineFaultError, which is Failed too, the chapter's stage is not claimed again in this run. Returns the outcome
    (the Unreachable for that case). An outcome dropped because a person changed the row meanwhile is neither
    logged as an outcome nor counted.
    """
    if db.in_transaction(ctx.conn):
        msg = "a stage must run with no transaction open"
        raise RuntimeError(msg)
    start = time.monotonic()
    try:
        with share_errors():
            outcome = stage(ctx, chapter)
    except ClaimLost as e:
        log.warning("%s: %s: %s; nothing recorded", ctx.owner, _name(chapter), e)
        return e
    except Unreachable as e:
        _finish(ctx, chapter, e)
        ctx.unreachable[chapter["stage"]] = e.service
        log.warning(
            "%s: %s: unreachable (%s); stage %s skipped for this run",
            ctx.part,
            _name(chapter),
            e,
            chapter["stage"],
        )
        return e
    except (db.LockNotAvailable, db.OperationalError):
        raise
    except Exception as e:  # noqa: BLE001  # the stage boundary: whatever a stage raises is its chapter's failure
        outcome = Failed(f"{type(e).__name__}: {e}")
        if isinstance(e, errors.MachineFaultError):
            ctx.unreachable[chapter["stage"]] = e.service
            log.warning("%s: %s failed; stage %s skipped for this run", ctx.part, e.service, chapter["stage"])
    checked = _checked_outcome(outcome, stage)
    outcome, recorded = _record_outcome(ctx, chapter, checked)
    if recorded:  # else _finish logged that it was dropped
        _count(ctx, chapter, outcome, time.monotonic() - start)
    return outcome


def _checked_outcome(outcome: object, stage: Stage) -> OUTCOMES:
    """Validate a stage's return value at runtime (untyped callers or tests may return non-outcomes)."""
    if not isinstance(outcome, OUTCOMES):
        msg = f"stage {stage.__module__}.{stage.__name__} returned {outcome!r}, not an outcome"
        raise TypeError(msg)
    return outcome


def _record_outcome(ctx: Context, chapter: db.Row, outcome: OUTCOMES) -> tuple[OUTCOMES, bool]:
    """Record the outcome; return (the outcome recorded, whether it was: false when dropped).

    Lock timeouts and broken connections propagate so the run ends without charging an attempt; RecordRetryError from an
    outcome's own writes leaves the chapter ready with no attempt; any other error from an outcome's own writes is
    recorded as Failed in its place.
    """
    try:
        return outcome, _finish(ctx, chapter, outcome)
    except (db.LockNotAvailable, db.OperationalError):
        raise
    except errors.RecordRetryError as e:
        if not (isinstance(outcome, RECORDED) and outcome.record):
            raise
        ready = Ready(reason=e.reason, reclaim=False)
        return ready, _finish(ctx, chapter, ready)
    except Exception as e:
        if not (isinstance(outcome, RECORDED) and outcome.record):
            raise
        failed = Failed(f"recording the outcome: {type(e).__name__}: {e}")
        return failed, _finish(ctx, chapter, failed)


def _count(ctx: Context, chapter: db.Row, outcome: OUTCOMES, elapsed: float) -> None:
    """Count a recorded outcome in the run and log its 1 line (needs_human logged its own reason)."""
    if isinstance(outcome, Failed):
        ctx.failed.add(chapter["id"])
        ctx.counts["failed"] += 1
        log.warning("%s: %s failed: %s elapsed=%.2fs", ctx.part, _name(chapter), outcome.error, elapsed)
    elif isinstance(outcome, Waiting):
        ctx.counts["waiting"] += 1
        log.info("%s: %s waits on %s elapsed=%.2fs", ctx.part, _name(chapter), outcome.on, elapsed)
    elif isinstance(outcome, Dropped):
        ctx.counts["dropped"] += 1
        log.info("%s: %s dropped: %s elapsed=%.2fs", ctx.part, _name(chapter), outcome.reason, elapsed)
    elif isinstance(outcome, NeedsHuman):
        ctx.counts["needs_human"] += 1
        log.info("%s: %s needs_human elapsed=%.2fs", ctx.part, _name(chapter), elapsed)
    elif isinstance(outcome, Ready):
        if not outcome.reclaim:
            ctx.deferred.add(chapter["id"])
        ctx.counts["ready"] += 1
        log.info("%s: %s %s, ready again elapsed=%.2fs", ctx.part, _name(chapter), outcome.reason, elapsed)
    else:
        ctx.counts["done"] += 1
        log.info("%s: %s done elapsed=%.2fs", ctx.part, _name(chapter), elapsed)


def _name(chapter: db.Row) -> str:
    """How a log line names a chapter: id, series, identity and stage."""
    return f"chapter {chapter['id']} (series {chapter['series_id']}, {chapter['identity']}, at {chapter['stage']})"


def drain(
    ctx: Context,
    stages: Mapping[str, Stage],
    series_id: int | None = None,
    *,
    between: Callable[[], bool] | None = None,
    clip_sha: str = "",
) -> int:
    """Work chapters until none is ready at the stages of `stages` ({stage: stage function}).

    Claims again by priority after each one; a scheduled run (`ctx.scheduled`) stops before `between` and the next
    claim once the automation is paused. `between`, when given, runs before every claim and ends the drain when it
    returns False. Returns how many ended Done.
    """
    done = 0
    while True:
        if _stop_if_paused(ctx, stages):
            return done
        if between is not None and not between():
            return done
        if not (chapter := claim(ctx, tuple(stages), series_id, clip_sha=clip_sha)):
            return done
        done += isinstance(work(ctx, chapter, stages[chapter["stage"]]), Done)


def end_waits(
    ctx: Context,
    on: str,
    holds: WaitCheck,
    *,
    transient: tuple[type[BaseException], ...] = (),
    stop_on: tuple[type[BaseException], ...] = (),
) -> int:
    """Make every in-scope chapter waiting on `on` ready again at its stage when holds(ctx, chapter) is true.

    When ctx.target_series or ctx.target_chapters is set, only matching series or chapters are checked.
    Or needs_human when it returns a NeedsHuman (no further wait can help). Transient errors and Unreachable
    propagate without charging an attempt; any other exception records 1 attempt, adds the chapter to the run's failed
    set (a later check in the same run skips it) and escalates to needs_human at workflow.attempt_limit. An exception
    of a `stop_on` type is charged so too, then ends the check for this run. The chapters of a needs_human series keep
    waiting. Returns how many chapters it made ready.
    """
    series_ids = list(ctx.target_series) if ctx.target_series is not None else None
    chapter_ids = list(ctx.target_chapters) if ctx.target_chapters is not None else None
    rows = ctx.conn.execute(
        sql.SQL("""SELECT c.* FROM chapter c JOIN series s ON s.id = c.series_id
        WHERE c.status = 'waiting' AND c.waiting_on = %(on)s AND s.status = 'ok' AND {scope}
            AND (%(series_ids)s::bigint[] IS NULL OR c.series_id = ANY(%(series_ids)s::bigint[]))
            AND (%(chapter_ids)s::bigint[] IS NULL OR c.id = ANY(%(chapter_ids)s::bigint[]))
            AND c.id <> ALL(%(failed)s::bigint[]) ORDER BY c.id""").format(scope=SCOPE),
        _params(ctx, on=on, failed=sorted(ctx.failed), series_ids=series_ids, chapter_ids=chapter_ids),
    ).fetchall()
    limit = ctx.cfg["workflow"]["attempt_limit"]
    made_ready = 0
    for chapter in rows:
        ctx.beat()
        try:
            with share_errors():
                ended = holds(ctx, chapter)
        except (Unreachable, db.Error, *transient):
            raise
        except Exception as e:
            log.exception("%s: checking the %s wait of %s failed", ctx.part, on, _name(chapter))
            ctx.failed.add(chapter["id"])
            error = f"{type(e).__name__}: {e}"
            with db.transaction(ctx.conn):
                updated = ctx.conn.execute(
                    """UPDATE chapter SET attempts = attempts + 1, last_error = %s, updated_at = %s
                    WHERE id = %s AND status = 'waiting' AND waiting_on = %s RETURNING attempts""",
                    (error, db.now(ctx.conn), chapter["id"], on),
                ).fetchone()
                if updated is not None and updated["attempts"] >= limit:
                    needs_human(ctx.conn, "chapter", chapter["id"], f"{error} (attempt limit {limit} reached)")
            if isinstance(e, stop_on):
                return made_ready
            continue
        if isinstance(ended, NeedsHuman):
            with db.transaction(ctx.conn):
                still = ctx.conn.execute(
                    "SELECT 1 FROM chapter WHERE id = %s AND status = 'waiting' AND waiting_on = %s",
                    (chapter["id"], on),
                ).fetchone()
                if still:
                    needs_human(ctx.conn, "chapter", chapter["id"], ended.reason)
        elif ended:
            with db.transaction(ctx.conn):
                made_ready += ctx.conn.execute(
                    """UPDATE chapter SET status = 'ready', waiting_on = NULL, wait_data = NULL, updated_at = %s
                    WHERE id = %s AND status = 'waiting' AND waiting_on = %s""",
                    (db.now(ctx.conn), chapter["id"], on),
                ).rowcount
    return made_ready


def charge_waits(ctx: Context, on: str, reason: str, waited_since: str, at: str) -> int:
    """Charge 1 attempt to each in-scope chapter of an ok series waiting on `on` whose wait began by waited_since.

    The wait was recorded at or before waited_since (a wait renewed at a cost, SPEC "Publishing"); the charge stamps
    updated_at with `at`, so a charged chapter's wait counts from then. A chapter reaching the attempt limit becomes
    needs_human. Runs inside the caller's transaction; returns how many were charged.
    """
    db.require_transaction(ctx.conn, "charge_waits")
    limit = ctx.cfg["workflow"]["attempt_limit"]
    rows = ctx.conn.execute(
        sql.SQL("""UPDATE chapter SET attempts = attempts + 1, last_error = %(reason)s, updated_at = %(at)s
        WHERE status = 'waiting' AND waiting_on = %(on)s AND updated_at <= %(since)s
            AND series_id IN (SELECT s.id FROM series s WHERE s.status = 'ok' AND {scope})
        RETURNING id, attempts""").format(scope=SCOPE),
        _params(ctx, reason=reason, on=on, since=waited_since, at=at),
    ).fetchall()
    for row in rows:
        if row["attempts"] >= limit:
            needs_human(ctx.conn, "chapter", row["id"], f"{reason} (attempt limit {limit} reached)")
    return len(rows)


def release_own_claims(ctx: Context) -> None:
    """Free the claims a killed run of this owner left, in scope or not.

    They go back to ready at their stage, attempts unchanged (this run holds the owner's lock, so they are dead).
    """
    with db.transaction(ctx.conn):
        released = ctx.conn.execute(
            """UPDATE chapter SET status = 'ready', claimed_by = NULL, updated_at = %(now)s
            WHERE status = 'claimed' AND claimed_by = %(owner)s""",
            _params(ctx),
        ).rowcount
    if released:
        log.info("%s: released %d claim(s) left by an earlier run", ctx.owner, released)


def holds_claim(ctx: Context, chapter: db.Row) -> None:
    """Raise ClaimLost unless this run still holds the chapter's claim; inside the caller's transaction or alone.

    Called immediately before an act that cannot be undone outside the database (SPEC "State").
    """
    held = ctx.conn.execute(
        "SELECT 1 FROM chapter WHERE id = %s AND status = 'claimed' AND claimed_by = %s AND claim_count = %s",
        (chapter["id"], ctx.owner, chapter["claim_count"]),
    ).fetchone()
    if held is None:
        msg = f"the claim on chapter {chapter['id']} was freed or taken by another run"
        raise ClaimLost(msg)


def needs_human(conn: db.Connection, kind: Literal["chapter", "series"], item_id: int, reason: str) -> None:
    """Make a chapter or a series needs_human (kind "chapter" or "series"): the single place it happens.

    Runs inside the caller's transaction, and queues its Discord report there (SPEC "Needs human").
    """
    db.require_transaction(conn, "needs_human")
    row: db.Row
    if kind == "chapter":
        row = db.one_row(
            conn,
            """UPDATE chapter c SET status = 'needs_human', claimed_by = NULL, waiting_on = NULL, wait_data = NULL,
                last_error = %s, updated_at = %s
            FROM series s WHERE c.id = %s AND s.id = c.series_id
            RETURNING c.id, c.identity, c.stage, c.published_file_id, c.staged_path, s.name""",
            (reason, db.now(conn), item_id),
        )
    else:
        row = db.one_row(
            conn,
            "UPDATE series SET status = 'needs_human', status_reason = %s WHERE id = %s"
            " RETURNING id, name, origin, admitted_at",
            (reason, item_id),
        )
    notify.queue(conn, kind, item_id, *human_line(kind, row, reason))
    log.warning("needs human: %s %s: %s", kind, item_id, reason)


def human_line(kind: Literal["chapter", "series"], row: db.Row, reason: str) -> tuple[str, str]:
    """Return how a needs_human chapter or series is reported (SPEC "Needs human"): (what and why, the fix).

    The fix is the command that clears it, and the others that settle a chapter at its stage (SPEC "Bad downloads");
    empty for a new series whose reason already names it. row: a chapter's id, identity, stage, optional
    published_file_id, optional staged_path and series name, or a series' id, name, origin and admitted_at.
    """
    if kind == "chapter":
        fix = f"retry {row['id']}"
        if row["stage"] == "validate":
            fix += f", chapter use {row['id']} SUWAYOMI_CHAPTER_ID"
        if row["stage"] == "junk" and reason.startswith(COPY_HELD):
            fix += f", chapter take {row['id']}"
        cols = row.keys()
        if may_drop(
            row["stage"],
            row["published_file_id"] if "published_file_id" in cols else None,
            row["staged_path"] if "staged_path" in cols else None,
        ):
            fix += f", chapter drop {row['id']}"
        return f"chapter {row['id']} ({row['name']} / {row['identity']}, at {row['stage']}): {reason}", fix
    fix = f"retry --series {row['id']}"
    if row["origin"] == "new" and row["admitted_at"] is None:
        fix = "" if "series new" in reason else f"series link or series new {row['id']}"
    return f"series {row['id']} ({row['name']}): {reason}", fix


_STAGED_COLUMNS = ("staged_path", "staged_size", "convert_result", "output_pages")
_COMICINFO_COLUMNS = (
    "library_path",
    "comicinfo_series",
    "comicinfo_volume",
    "comicinfo_number",
    "comicinfo_title",
    "comicinfo_date",
    "naming_kind",
    "naming_volume_source",
    "naming_unedited",
)
_RETRY_CHAPTER_QUERY = (
    "SELECT c.id, c.kind, c.stage, c.status, c.staged_path, c.staged_size, c.library_path,"
    " c.published_file_id, c.convert_result, s.folder AS series_folder"
    " FROM chapter c JOIN series s ON s.id = c.series_id WHERE c.id = %s"
)
_RETRY_SERIES_QUERY = (
    "SELECT c.id, c.kind, c.stage, c.status, c.staged_path, c.staged_size, c.library_path,"
    " c.published_file_id, c.convert_result, s.folder AS series_folder"
    " FROM chapter c JOIN series s ON s.id = c.series_id"
    " WHERE c.series_id = %s AND c.status = 'needs_human' ORDER BY c.id"
)


def _staged_missing(staged: Path, row: db.Row) -> bool:
    """Return True if `staged` is missing, or (at publish only) differs from `row['staged_size']`."""
    try:
        staged_size = staged.stat().st_size
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        return True
    # At comicinfo, an interrupted append_member legitimately alters staged size before recovery runs.
    return row["stage"] == "publish" and row["staged_size"] is not None and staged_size != row["staged_size"]


def _staged_disk_state(cfg: config.Config, row: db.Row) -> tuple[bool, bool]:
    """Return (staged_missing, target_placed) on disk; Refused when the share is unmounted or unreadable."""
    try:
        if not config.share_present(cfg, suwayomi_client.MANGAS_FOLDER):
            msg = (
                f"the share is not mounted (share folders or {config.OWNER_FILE} missing):"
                f" cannot check staged file for chapter {row['id']}"
            )
            raise Refused(msg)
        staged = config.to_local(cfg, row["staged_path"])
        staged_missing = _staged_missing(staged, row)
        target_placed = False
        if (
            staged_missing
            and row["stage"] == "publish"
            and row["published_file_id"] is None
            and row["library_path"] is not None
        ):
            target_stored = (
                f"{row['series_folder']}/{PurePosixPath(row['library_path']).name}"
                if row["series_folder"] is not None
                else row["library_path"]
            )
            if unusable_here(target_stored):
                msg = (
                    f"chapter {row['id']}: cannot verify whether the library file {target_stored} was already"
                    " placed from this machine"
                )
                raise Refused(msg)
            target = config.to_local(cfg, target_stored)
            try:
                target_placed = target.stat().st_size == row["staged_size"]
            except FileNotFoundError as e:
                if errors.dropped_share(e):
                    raise
                target_placed = False
    except OSError as e:
        if is_share_error(e):
            msg = f"cannot check staged file for chapter {row['id']}: {e}"
            raise Refused(msg) from e
        raise
    return staged_missing, target_placed


class _StagedCheck(NamedTuple):
    stage: str
    staged_path: str | None
    staged_size: int | None
    library_path: str | None
    series_folder: str | None
    staged_missing: bool
    target_placed: bool


def _check_staged(cfg: config.Config, row: db.Row) -> _StagedCheck:
    staged_missing, target_placed = _staged_disk_state(cfg, row)
    return _StagedCheck(
        row["stage"],
        row["staged_path"],
        row["staged_size"],
        row["library_path"],
        row["series_folder"],
        staged_missing,
        target_placed,
    )


def _same_staged_row(row: db.Row, checked: _StagedCheck) -> bool:
    return (
        row["stage"] == checked.stage
        and row["staged_path"] == checked.staged_path
        and row["staged_size"] == checked.staged_size
        and row["library_path"] == checked.library_path
        and row["series_folder"] == checked.series_folder
    )


def _publish_already_happened(conn: db.Connection, row: db.Row) -> str | None:
    """Return why a chapter at publish whose staged file is missing or not its recorded size was already published."""
    if row["published_file_id"] is not None:
        pf = conn.execute(
            """SELECT p.pending_path, p.pending_staged, d.chapter_id AS dossier_chapter
            FROM published_file p LEFT JOIN dossier d ON d.id = p.junk_dossier
            WHERE p.id = %s""",
            (row["published_file_id"],),
        ).fetchone()
        if pf is not None:
            if pf["pending_staged"] == row["staged_path"] and pf["pending_path"] == row["library_path"]:
                return (
                    f"chapter {row['id']}: staged file is missing or not its recorded size, but published file"
                    f" {row['published_file_id']} already has it queued"
                )
            if pf["dossier_chapter"] == row["id"]:
                return (
                    f"chapter {row['id']}: staged file is missing or not its recorded size, but published file"
                    f" {row['published_file_id']} was already replaced"
                )
        return None
    pf = conn.execute(
        """SELECT p.id FROM published_file p JOIN dossier d ON d.id = p.junk_dossier
        WHERE d.chapter_id = %s LIMIT 1""",
        (row["id"],),
    ).fetchone()
    if pf is not None:
        return (
            f"chapter {row['id']}: staged file is missing or not its recorded size, but published file {pf['id']}"
            " was already published"
        )
    return None


def _rewind_lost_staged(conn: db.Connection, row: db.Row) -> None:
    """Send a chapter whose staged file is missing or not its recorded size back to convert (or comicinfo)."""
    if row["kind"] == "rewrite" and row["convert_result"] is None:
        target_stage = "comicinfo"
        clear_cols: tuple[str, ...] = ("staged_path", "staged_size")
    else:
        target_stage = "convert"
        clear_cols = (*_STAGED_COLUMNS, *_COMICINFO_COLUMNS) if row["kind"] == "download" else _STAGED_COLUMNS
    clears = sql.SQL(", ").join(sql.SQL("{} = NULL").format(sql.Identifier(c)) for c in clear_cols)
    conn.execute(
        sql.SQL("""UPDATE chapter SET stage = %s, status = 'ready', attempts = 0, retry_after = NULL,
            updated_at = %s, {clears}
        WHERE id = %s""").format(clears=clears),
        (target_stage, db.now(conn), row["id"]),
    )
    log.info(
        "chapter %s: staged file %s is missing or not its recorded size; returning to %s",
        row["id"],
        row["staged_path"],
        target_stage,
    )


def _needs_staged_check(row: db.Row) -> bool:
    return row["stage"] in ("comicinfo", "publish") and row["staged_path"] is not None


def _retry_one(conn: db.Connection, row: db.Row, checked: _StagedCheck | None) -> None:
    """Make 1 needs_human chapter ready (or rewind if staged is missing or not its recorded size); in a tx."""
    if _needs_staged_check(row):
        if checked is None or not _same_staged_row(row, checked):
            msg = f"chapter {row['id']} changed during retry; run retry again"
            raise Refused(msg)
        if checked.staged_missing:
            if row["stage"] == "publish":
                if why := _publish_already_happened(conn, row):
                    raise Refused(why)
                if checked.target_placed:
                    _ready_again(conn, sql.SQL("id = %s"), int(row["id"]))
                    return
            _rewind_lost_staged(conn, row)
            return
    _ready_again(conn, sql.SQL("id = %s"), int(row["id"]))


def retry_chapter(cfg: config.Config, conn: db.Connection, chapter_id: int) -> None:
    """Make a needs_human chapter ready again at the stage where it stopped, with its attempts at 0.

    A chapter at comicinfo or publish whose staged file is missing or not its recorded size on disk goes back to convert
    (or comicinfo for a non-converted rewrite) with its staged columns cleared, unless its published file row shows the
    publish already happened (Refused) or its library file is already in place at the staged size (stays ready at
    publish).
    """
    pre = conn.execute(_RETRY_CHAPTER_QUERY, (chapter_id,)).fetchone()
    if pre is None:
        msg = f"no chapter {chapter_id}"
        raise Refused(msg)
    if pre["status"] != "needs_human":
        msg = f"chapter {chapter_id} is {pre['status']}, not needs_human"
        raise Refused(msg)
    checked = _check_staged(cfg, pre) if _needs_staged_check(pre) else None
    with db.transaction(conn):
        row = conn.execute(_RETRY_CHAPTER_QUERY, (chapter_id,)).fetchone()
        if row is None:
            msg = f"no chapter {chapter_id}"
            raise Refused(msg)
        if row["status"] != "needs_human":
            msg = f"chapter {chapter_id} is {row['status']}, not needs_human"
            raise Refused(msg)
        _retry_one(conn, row, checked)


def ready_junk(conn: db.Connection, chapter_ids: Sequence[int]) -> list[int]:
    """Make the junk-stage chapters among chapter_ids ready again, in the caller's transaction; return their ids.

    A needs_human one as retry_chapter does; one waiting on junk_decision as a wait that ends (end_waits). Any other
    is left (a ready or running one decides anyway).
    """
    db.require_transaction(conn, "ready_junk")
    held = conn.execute(
        "SELECT id FROM chapter WHERE id = ANY(%s) AND stage = 'junk' AND status = 'needs_human'", (list(chapter_ids),)
    ).fetchall()
    for r in held:
        _ready_again(conn, sql.SQL("id = %s"), r["id"])
    waited = conn.execute(
        """UPDATE chapter SET status = 'ready', waiting_on = NULL, wait_data = NULL, updated_at = %s
        WHERE id = ANY(%s) AND stage = 'junk' AND status = 'waiting' AND waiting_on = 'junk_decision' RETURNING id""",
        (db.now(conn), list(chapter_ids)),
    ).fetchall()
    return sorted([r["id"] for r in held] + [r["id"] for r in waited])


def _check_series_retryable(row: db.Row | None, series_id: int) -> db.Row:
    if row is None:
        msg = f"no series {series_id}"
        raise Refused(msg)
    if row["origin"] == "new" and row["admitted_at"] is None:
        msg = (
            f"series {series_id} is a new series not yet admitted: series link {series_id}'s manga or folder to a "
            f"Kavita series, or series new {series_id} [--name NAME]"
        )
        raise Refused(msg)
    return row


def retry_series(cfg: config.Config, conn: db.Connection, series_id: int) -> None:
    """Make a series ok (reason cleared), and its needs_human chapters ready again at their stages, attempts 0.

    Each needs_human chapter at comicinfo or publish is checked for a staged file missing or not its recorded size as
    retry_chapter checks it: rewound when missing or resized, or refusing the whole command atomically when already
    published or the share is unmounted.
    Refused when neither the series nor any of its chapters is needs_human, and for a new series not yet admitted
    (SPEC "Series identification": `series link` or `series new` settles it).
    """
    pre_series = _check_series_retryable(
        conn.execute("SELECT status, origin, admitted_at FROM series WHERE id = %s", (series_id,)).fetchone(),
        series_id,
    )
    pre_chapters = conn.execute(_RETRY_SERIES_QUERY, (series_id,)).fetchall()
    if pre_series["status"] != "needs_human" and not pre_chapters:
        msg = f"series {series_id} is {pre_series['status']} and has no needs_human chapter"
        raise Refused(msg)
    checked: dict[int, _StagedCheck] = {
        int(ch["id"]): _check_staged(cfg, ch) for ch in pre_chapters if _needs_staged_check(ch)
    }
    with db.transaction(conn):
        row = _check_series_retryable(
            conn.execute("SELECT status, origin, admitted_at FROM series WHERE id = %s", (series_id,)).fetchone(),
            series_id,
        )
        chapters = conn.execute(_RETRY_SERIES_QUERY, (series_id,)).fetchall()
        if row["status"] != "needs_human" and not chapters:
            msg = f"series {series_id} is {row['status']} and has no needs_human chapter"
            raise Refused(msg)
        for ch in chapters:
            _retry_one(conn, ch, checked.get(int(ch["id"])))
        conn.execute("UPDATE series SET status = 'ok', status_reason = NULL WHERE id = %s", (series_id,))
        db.meta_delete(conn, "intake.baseline_pass_at")


def move_chapters(conn: db.Connection, from_series: int, to_series: int) -> None:
    """Move a series' chapters to another (series link merging a held row; inside the caller's transaction).

    An open chapter past junk goes back to junk, ready, attempts 0, so the new series' baseline and handled-digest
    check apply; a part holding its claim then drops its outcome.
    """
    db.require_transaction(conn, "move_chapters")
    junk = STAGES.index("junk")
    later = STAGES[junk + 1 :]
    _back_to_junk(
        conn,
        sql.SQL("series_id = %s AND status NOT IN ('done', 'needs_human') AND stage = ANY(%s)"),
        (from_series, list(later)),
    )
    conn.execute("UPDATE chapter SET series_id = %s WHERE series_id = %s", (to_series, from_series))


# A rework chapter: kind='rewrite', no join_parts, non-null content_digest (0 schema changes).
REWORK = sql.SQL("({c}.kind = 'rewrite' AND {c}.join_parts IS NULL AND {c}.content_digest IS NOT NULL)")


def is_linked(row: db.Row) -> bool:
    """Return whether a chapter's download is a conversion's or rebuild's link to its own published file (LINKED)."""
    return (row["download_path"] or "").startswith(f"staging/{LINK_FOLDER}/")


def is_rework(row: db.Row) -> bool:
    """Return whether a chapter row is a junk rework chapter (kind='rewrite', no join_parts, non-null digest)."""
    return bool(row["kind"] == "rewrite" and row["join_parts"] is None and row["content_digest"] is not None)


def layout_changed(conn: db.Connection, series_id: int) -> None:
    """Rescan a series' open downloads and reworks under its changed layout (SPEC "State"; inside caller's tx).

    Those at convert go back to junk, ready, attempts 0; those waiting at junk become ready. Their scans are stale
    (scan_store.scanned_sql compares the layout) and are kept, so the candidates a needs_human junk chapter waits on
    stay open. A chapter past convert is published as converted. Cover rewrites and joins are untouched.
    """
    db.require_transaction(conn, "layout_changed")
    conn.execute(
        """DELETE FROM volume_cover WHERE chapter_id IN (
            SELECT id FROM chapter
            WHERE series_id = %s AND kind = 'download' AND stage = 'convert' AND status <> 'done' AND took_file
        )""",
        (series_id,),
    )
    conn.execute(
        """UPDATE chapter SET published_file_id = NULL, took_file = false
        WHERE series_id = %s AND kind = 'download' AND stage = 'convert' AND status <> 'done' AND took_file""",
        (series_id,),
    )
    rescan = sql.SQL("series_id = %s AND (kind = 'download' OR {rework})").format(
        rework=REWORK.format(c=sql.Identifier("chapter"))
    )
    _back_to_junk(
        conn,
        sql.SQL("{rescan} AND stage = 'convert' AND status <> 'done'").format(rescan=rescan),
        (series_id,),
    )
    conn.execute(
        sql.SQL("""UPDATE chapter SET status = 'ready', waiting_on = NULL, wait_data = NULL, updated_at = %s
        WHERE {rescan} AND stage = 'junk' AND status = 'waiting'""").format(rescan=rescan),
        (db.now(conn), series_id),
    )


def _back_to_junk(conn: db.Connection, where: sql.Composable, params: tuple[object, ...]) -> None:
    """Send the chapters matching `where` back to junk: ready, attempts 0, wait and claim cleared."""
    conn.execute(
        sql.SQL("""UPDATE chapter SET stage = 'junk', status = 'ready', waiting_on = NULL, wait_data = NULL,
            claimed_by = NULL, attempts = 0, retry_after = NULL, updated_at = %s
        WHERE {where}""").format(where=where),
        (db.now(conn), *params),
    )


def rewind_publish(conn: db.Connection, series_id: int) -> list[str]:
    """Move a series' ready chapters at publish back to comicinfo (inside the caller's transaction).

    Rewinds chapters at publish so they neither block `series rename` (RENAME_BUSY) nor carry the old series name in
    their staged `ComicInfo.xml`. Clears the naming columns `stages/comicinfo` wrote on download chapters so
    `chapter_names.resolve` names them anew, and returns the staged paths cleared from rewrite chapters without a
    convert result (metadata rewrites and joins, whose comicinfo stage writes a fresh staged file) so the caller can
    remove them.
    """
    db.require_transaction(conn, "rewind_publish")
    stale = [
        r[0]
        for r in conn.execute(
            """SELECT staged_path FROM chapter
            WHERE series_id = %s AND stage = 'publish' AND status = 'ready'
                AND kind = 'rewrite' AND convert_result IS NULL AND staged_path IS NOT NULL""",
            (series_id,),
        )
    ]
    conn.execute(
        """UPDATE chapter SET stage = 'comicinfo', attempts = 0, retry_after = NULL, updated_at = %s,
            library_path = CASE WHEN kind = 'download' THEN NULL ELSE library_path END,
            comicinfo_series = CASE WHEN kind = 'download' THEN NULL ELSE comicinfo_series END,
            comicinfo_volume = CASE WHEN kind = 'download' THEN NULL ELSE comicinfo_volume END,
            comicinfo_number = CASE WHEN kind = 'download' THEN NULL ELSE comicinfo_number END,
            comicinfo_title = CASE WHEN kind = 'download' THEN NULL ELSE comicinfo_title END,
            comicinfo_date = CASE WHEN kind = 'download' THEN NULL ELSE comicinfo_date END,
            naming_kind = CASE WHEN kind = 'download' THEN NULL ELSE naming_kind END,
            naming_volume_source = CASE WHEN kind = 'download' THEN NULL ELSE naming_volume_source END,
            naming_unedited = CASE WHEN kind = 'download' THEN NULL ELSE naming_unedited END,
            staged_path = CASE WHEN kind = 'rewrite' AND convert_result IS NULL THEN NULL ELSE staged_path END,
            staged_size = CASE WHEN kind = 'rewrite' AND convert_result IS NULL THEN NULL ELSE staged_size END
        WHERE series_id = %s AND stage = 'publish' AND status = 'ready'""",
        (db.now(conn), series_id),
    )
    return stale


def reset(conn: db.Connection) -> None:
    """Empty the workflow state (SPEC "State"): every WORKFLOW_TABLES table, and the series' statuses.

    Every series goes back to ok but one held for want of a Kavita series or a folder, which only `series link` (or
    `series new` for a new series not yet admitted) settles (identification never runs again).
    """
    with db.transaction(conn):
        for table in db.WORKFLOW_TABLES:
            conn.execute(sql.SQL("DELETE FROM {}").format(sql.Identifier(table)))
        db.meta_delete(conn, "naming_code", "naming_overrides_stat", "intake.baseline_pass_at")
        conn.execute(
            """UPDATE series SET status = 'ok', status_reason = NULL
            WHERE folder IS NOT NULL AND (kavita_series_id IS NOT NULL OR admitted_at IS NOT NULL)"""
        )


def _ready_again(conn: db.Connection, where: sql.SQL, value: int) -> int:
    """Ready again at its stage, attempts 0.

    A re-download's source search starts again from the top, and a person's choice (chapter use) is forgotten (SPEC
    "Bad downloads").
    """
    return conn.execute(
        sql.SQL("""UPDATE chapter SET status = 'ready', attempts = 0, retry_after = NULL, updated_at = %s,
            redownload = CASE WHEN redownload::jsonb ->> 'original' IS NULL THEN NULL
                ELSE jsonb_set(jsonb_set(jsonb_set(redownload::jsonb, '{{tried}}', '[]'), '{{same_source_done}}',
                    'false'), '{{chosen}}', 'null')::text END
        WHERE {where}""").format(where=where),
        (db.now(conn), value),
    ).rowcount


class Original(TypedDict):
    """A re-download's original copy: its Suwayomi source's display name, manga and chapter (None: hand-placed)."""

    source: str | None
    manga_id: int | None
    chapter_id: int | None


class Rejection(TypedDict):
    """A rejected copy: its source, Suwayomi chapter (None: hand-placed), content digest (None: unreadable), why."""

    source: str | None
    chapter_id: int | None
    digest: str | None
    why: str


class Removal(TypedDict):
    """A copy to remove: its stored path, Suwayomi chapter (None: hand-placed), whether it comes off the queue."""

    path: str
    chapter_id: int | None
    dequeue: bool


class Target(TypedDict):
    """A Suwayomi chapter to download (redownload.target): source display name, manga, chapter, stored path, page."""

    source: str
    manga_id: int
    chapter_id: int
    path: str
    url: str | None  # the chapter's page at its source


class SameSource(Target):
    """The original chapter, picked to download once more (redownload.pick); enqueue records it as done."""

    same_source: Literal[True]


class Chosen(Target):
    """The Suwayomi chapter a person chose with chapter use, picked to download; enqueue clears the choice."""

    chosen: Literal[True]


class Expected(TypedDict):
    """The download a re-download waits on: its target and when it was queued."""

    source: str
    manga_id: int
    chapter_id: int
    path: str
    url: str | None
    enqueued_at: str


@final
class PersonChoice(TypedDict):
    """The re-download state of a chapter never rejected that a person chose a replacement for (use_chapter)."""

    chosen: int


@final
class Redownload(TypedDict):
    """A chapter's re-download state once it was rejected (SPEC "Bad downloads"; redownload.py's docstring)."""

    defect: str | None
    original: Original
    rejected: list[Rejection]
    tried: list[str]
    same_source_done: bool
    expected: Expected | None
    chosen: int | None
    remove: list[Removal]


type RedownloadState = PersonChoice | Redownload  # chapter.redownload, told apart by "original"


def read_redownload(text: str) -> RedownloadState:
    """Return a chapter's re-download state (chapter.redownload, JSON text). Unchecked."""
    return json.loads(text)


def read_notes(text: str) -> list[str]:
    """Return a chapter's notes (chapter.notes, JSON text: a list of notes). Unchecked."""
    return json.loads(text)


def replace_notes(conn: db.Connection, chapter_id: int, prefix: str, notes: Iterable[str]) -> None:
    """Replace the chapter's notes that start with prefix by notes (each must start with it); keep the others.

    In the caller's transaction (a stage's Done record).
    """
    db.require_transaction(conn, "replace_notes")
    new = list(notes)
    wrong = [n for n in new if not n.startswith(prefix)]
    if wrong:
        msg = f"notes not starting with {prefix!r}: {wrong}"
        raise ValueError(msg)
    text = db.one_row(conn, "SELECT notes FROM chapter WHERE id = %s", (chapter_id,))["notes"]
    kept = [n for n in (read_notes(text) if text else []) if not n.startswith(prefix)]
    merged = kept + new
    conn.execute("UPDATE chapter SET notes = %s WHERE id = %s", (json.dumps(merged) if merged else None, chapter_id))


DROPPED_BY_PERSON = "dropped by a person"  # the last_error of a chapter `chapter drop` ended
DROPPED_PREFIX = "dropped: "  # the last_error of a chapter a stage dropped, before the stage's reason
# A chapter row (its last_error) that is not dropped; NULL is not dropped.
NOT_DROPPED = sql.SQL("(last_error IS NULL OR (last_error <> {} AND NOT starts_with(last_error, {})))").format(
    sql.Literal(DROPPED_BY_PERSON), sql.Literal(DROPPED_PREFIX)
)


def is_dropped(last_error: str | None) -> bool:
    """Return whether a chapter's last_error says it was dropped, by a person or by a stage (NOT_DROPPED's rule)."""
    return last_error is not None and (last_error == DROPPED_BY_PERSON or last_error.startswith(DROPPED_PREFIX))


def live_page_sizes(conn: db.Connection, series_id: int) -> list[tuple[int, int]]:
    """Return the page sizes ((width, height), from the page rows, 1 per page) of the series' live chapters.

    Live: open, or published and not dropped by a person: done at publish (a conversion or a better copy ends there)
    or at confirm (a download). A chapter dropped or closed before publishing is not. Read as 1 row per size.
    """
    rows = conn.execute(
        """SELECT p.width, p.height, count(*) FROM page p JOIN chapter c ON c.id = p.chapter_id
        WHERE c.series_id = %s AND p.width > 0 AND p.height > 0
        AND (c.status <> 'done' OR (c.stage IN ('publish', 'confirm') AND c.last_error IS DISTINCT FROM %s))
        GROUP BY p.width, p.height ORDER BY p.width, p.height""",
        (series_id, DROPPED_BY_PERSON),
    ).fetchall()
    return [(r["width"], r["height"]) for r in rows for _ in range(r["count"])]


# The stages at which a person may drop a needs_human chapter: nothing of it is staged or published yet.
DROPPABLE = ("discover", "validate", "junk")


def use_chapter(conn: db.Connection, chapter_id: int, suwayomi_chapter_id: int) -> None:
    """Record a person's chosen replacement (chapter use).

    A needs_human chapter at validate becomes ready with the Suwayomi chapter to download as its replacement (SPEC "Bad
    downloads").
    """
    with db.transaction(conn):
        _refuse_unless_human(conn, chapter_id, ("validate",))
        conn.execute(
            """UPDATE chapter SET status = 'ready', attempts = 0, retry_after = NULL, updated_at = %s,
                redownload = jsonb_set(coalesce(redownload, '{}')::jsonb, '{chosen}', to_jsonb(%s::bigint))::text
            WHERE id = %s""",
            (db.now(conn), suwayomi_chapter_id, chapter_id),
        )


# The last_error of a download held at junk as not the same chapter as its published copy (SPEC "Library copies"),
# before the file's path: `chapter take` settles only such a hold.
COPY_HELD = "not the same chapter as the published "


def takeable(conn: db.Connection, chapter_id: int) -> db.Row:
    """Return the row of a chapter `chapter take` may take; Refused otherwise.

    A download needs_human at junk, naming no published file, held as not the same chapter (COPY_HELD).
    """
    row = _refuse_unless_human(conn, chapter_id, ("junk",))
    if row["kind"] != "download":
        msg = f"chapter {chapter_id} is a {row['kind']} chapter, not a download"
        raise Refused(msg)
    if row["published_file_id"] is not None:
        msg = f"chapter {chapter_id} already names published file {row['published_file_id']}"
        raise Refused(msg)
    if not (row["last_error"] or "").startswith(COPY_HELD):
        msg = f"chapter {chapter_id} is not held as not the same chapter as its published file: {row['last_error']}"
        raise Refused(msg)
    return row


def take_chapter(conn: db.Connection, chapter_id: int, file_id: int) -> None:
    """Record a person's take (chapter take): the chapter, still takeable, is ready with file_id as its take_file.

    SPEC "Library copies": junk then takes that file as a better copy without the better-copy rule.
    """
    with db.transaction(conn):
        takeable(conn, chapter_id)
        conn.execute(
            """UPDATE chapter SET take_file = %s, status = 'ready', attempts = 0, retry_after = NULL, updated_at = %s
            WHERE id = %s""",
            (file_id, db.now(conn), chapter_id),
        )


def droppable(conn: db.Connection, chapter_id: int) -> db.Row:
    """Return the row of a chapter a person may drop; Refused otherwise.

    It may be dropped when needs_human at a DROPPABLE stage, at convert with nothing staged, or at any stage when it
    names its file, with no removal or download of its re-download outstanding.
    """
    row = conn.execute("SELECT * FROM chapter WHERE id = %s", (chapter_id,)).fetchone()
    if row is None:
        msg = f"no chapter {chapter_id}"
        raise Refused(msg)
    if row["status"] != "needs_human":
        stages = tuple(s for s in STAGES if may_drop(s, row["published_file_id"], row["staged_path"]))
        msg = f"chapter {chapter_id} is {row['status']} at {row['stage']}, not needs_human at {' or '.join(stages)}"
        raise Refused(msg)
    if not may_drop(row["stage"], row["published_file_id"], row["staged_path"]):
        if row["stage"] == "convert" and row["staged_path"] is not None:
            msg = (
                f"chapter {chapter_id} at convert has a staged file ({row['staged_path']}); "
                "cannot drop a download once staged"
            )
        else:
            stages = tuple(s for s in STAGES if may_drop(s, row["published_file_id"], None))
            msg = f"chapter {chapter_id} is {row['status']} at {row['stage']}, not needs_human at {' or '.join(stages)}"
        raise Refused(msg)
    state = None if row["redownload"] is None else read_redownload(row["redownload"])
    pending = (
        []
        if state is None or "original" not in state
        else [r["path"] for r in state["remove"]] + ([state["expected"]["path"]] if state["expected"] else [])
    )
    if pending:
        msg = (
            f"chapter {chapter_id} still has re-download work outstanding ({', '.join(pending)}): "
            f"retry {chapter_id} lets intake finish it"
        )
        raise Refused(msg)
    return row


def drop_chapter(conn: db.Connection, chapter_id: int, record: Callable[[db.Connection, db.Row], object]) -> None:
    """Drop a needs_human chapter for a person (chapter drop): done where it stands.

    Re-reads the chapter and re-runs every droppable check inside the transaction before calling record(conn, row)
    (which performs file acts and records any handled row), marking the chapter done and deleting its scan row.
    """
    with db.transaction(conn):
        row = droppable(conn, chapter_id)
        record(conn, row)
        conn.execute(
            sql.SQL("UPDATE chapter SET {drop} WHERE id = %s").format(drop=_DROPPED),
            (DROPPED_BY_PERSON, db.now(conn), chapter_id),
        )
        conn.execute("DELETE FROM scan WHERE chapter_id = %s", (chapter_id,))


def drop_own_conversion(conn: db.Connection, file_id: int) -> list[str]:
    """End published file file_id's own conversion held for a person (OWN_CONVERSION) as chapter drop ends a chapter.

    Runs in the caller's transaction, deleting its scan row and recording nothing as handled; returns its staged
    paths, for the caller to remove.
    """
    db.require_transaction(conn, "drop_own_conversion")
    rows = conn.execute(
        sql.SQL(
            """UPDATE chapter c SET {drop} FROM published_file f WHERE f.id = %s AND {own}
            RETURNING c.id, c.staged_path"""
        ).format(drop=_DROPPED, own=OWN_CONVERSION.format(c=sql.Identifier("c"), p=sql.Identifier("f"))),
        (DROPPED_BY_PERSON, db.now(conn), file_id),
    ).fetchall()
    if rows:
        conn.execute("DELETE FROM scan WHERE chapter_id = ANY(%s)", ([r["id"] for r in rows],))
    return [r["staged_path"] for r in rows if r["staged_path"]]


# A chapter dropped for a person: done where it stands (parameters: the reason, the time).
_DROPPED = sql.SQL("status = 'done', last_error = %s, redownload = NULL, notes = NULL, updated_at = %s")


def may_drop(stage: str, published_file_id: int | None, staged_path: str | None) -> bool:
    """Return whether `chapter drop` may drop a needs_human chapter at stage.

    It may at a DROPPABLE stage, at convert when nothing is staged (staged_path is None), and at any stage when it names
    its file: a chapter naming its file is a rewrite, or a better copy (SPEC "Retroactive updates"), and holds the
    file's 1 open-chapter place.
    """
    return stage in DROPPABLE or (stage == "convert" and staged_path is None) or published_file_id is not None


def _refuse_unless_human(conn: db.Connection, chapter_id: int, stages: Collection[str]) -> db.Row:
    row = conn.execute("SELECT * FROM chapter WHERE id = %s", (chapter_id,)).fetchone()
    if row is None:
        msg = f"no chapter {chapter_id}"
        raise Refused(msg)
    if row["status"] != "needs_human" or row["stage"] not in stages:
        msg = f"chapter {chapter_id} is {row['status']} at {row['stage']}, not needs_human at {' or '.join(stages)}"
        raise Refused(msg)
    return row


def run_part(ctx: Context, body: Callable[[Context], object]) -> None:
    """Run a part (SPEC "Parts"): record its start, release its own stale claims, run body(ctx), record its end.

    The end records its result ("ok", "unreachable: <service>, …" or "error"), and its last success when the result is
    ok. Targeted runs (`ctx.targeted`) skip `<owner>.*` meta run-record writes so they do not mask stalls or register
    ad-hoc hosts. Unreachable raised outside a stage (discovery, a wait check) ends the run; either way the exit code
    stays 0. Any other exception is recorded as "error" and left to the caller, unlogged.
    """
    if not ctx.targeted:
        hb = ctx.heartbeat or Heartbeat(ctx.conn, ctx.owner)
        ctx = replace(ctx, heartbeat=hb)
        start = db.now(ctx.conn)
        with db.transaction(ctx.conn):
            db.meta_set(ctx.conn, f"{ctx.owner}.last_start", start)
            db.meta_set_if_absent(ctx.conn, f"{ctx.owner}.first_start", start)
            hb.in_tx(start)
    result = "error"
    services: set[str] = set()
    terminated = False
    try:
        release_own_claims(ctx)
        body(ctx)
    except Unreachable as e:
        services.add(e.service)
        log.warning("%s: unreachable (%s), run ended", ctx.owner, e)
        result = "unreachable"
    except SystemExit:
        terminated = True
        raise
    else:
        result = "ok"
    finally:
        if not terminated:
            _finish_run_part(ctx, result, services)


def _finish_run_part(ctx: Context, result: str, services: set[str]) -> None:
    if result != "error":
        services |= set(ctx.unreachable.values())
        if services:
            result = f"unreachable: {', '.join(sorted(services))}"
        if not ctx.targeted:
            _record_run_end(ctx, result)
    elif not ctx.targeted:
        try:
            _record_run_end(ctx, result)
        except db.Error as e:
            log.warning("%s: could not record run end (%s): %s", ctx.owner, result, e)
    counts = ", ".join(f"{ctx.counts[kind]} {kind}" for kind in ("done", "waiting", "failed"))
    log.info("%s: run ended: %s (%s)", ctx.owner, result, counts)


def _record_run_end(ctx: Context, result: str) -> None:
    with db.transaction(ctx.conn):
        end = db.now(ctx.conn)
        pairs = [(f"{ctx.owner}.last_end", end), (f"{ctx.owner}.last_result", result)]
        if result == "ok":
            pairs.append((f"{ctx.owner}.last_success", end))
            db.meta_delete(ctx.conn, f"{ctx.owner}.first_start")
        db.meta_set_many(ctx.conn, pairs)
        if ctx.heartbeat is not None:
            ctx.heartbeat.in_tx(end)


def _finish(ctx: Context, chapter: db.Row, outcome: OUTCOMES | Unreachable) -> bool:
    """Record outcome for a chapter this run claimed (its owner and claim count).

    Not when a person changed the row meanwhile or the claim was freed. Returns whether it was recorded.
    """
    limit = ctx.cfg["workflow"]["attempt_limit"]
    with db.transaction(ctx.conn):
        stamp = db.now(ctx.conn)
        set_, values, limit_reason = _outcome_columns(chapter, outcome, limit, stamp)
        changed = ctx.conn.execute(
            sql.SQL(
                "UPDATE chapter SET {set_}, claimed_by = NULL, updated_at = %s "
                "WHERE id = %s AND claimed_by = %s AND claim_count = %s AND status = 'claimed'"
            ).format(set_=set_),
            (*values, stamp, chapter["id"], ctx.owner, chapter["claim_count"]),
        ).rowcount
        if not changed:
            log.warning(
                "chapter %s changed while %s worked on it, or its claim was freed; its outcome is dropped",
                chapter["id"],
                ctx.owner,
            )
            return False
        if isinstance(outcome, NeedsHuman):
            needs_human(ctx.conn, "chapter", chapter["id"], outcome.reason)
        elif limit_reason is not None:
            needs_human(ctx.conn, "chapter", chapter["id"], limit_reason)
        if isinstance(outcome, Dropped):
            ctx.conn.execute("DELETE FROM scan WHERE chapter_id = %s", (chapter["id"],))
        if isinstance(outcome, RECORDED) and outcome.record:
            outcome.record(ctx.conn)
        if ctx.heartbeat is not None:
            ctx.heartbeat.in_tx(stamp)
    if isinstance(outcome, (Done, Waiting, NeedsHuman)) and outcome.after_commit is not None:
        try:
            outcome.after_commit()
        except Exception:
            log.exception(
                "chapter %s: after_commit hook failed after %s committed",
                chapter["id"],
                type(outcome).__name__,
            )
    return True


def _outcome_columns(
    chapter: db.Row, outcome: OUTCOMES | Unreachable, limit: int, stamp: str
) -> tuple[sql.Composable, tuple[object, ...], str | None]:
    """Return (SET clause, its values, the needs_human reason once the attempt limit is reached) for an outcome.

    Recorded at stamp. Only a failure sets retry_after; every other outcome clears it.
    """
    if isinstance(outcome, Failed):
        attempts = chapter["attempts"] + 1
        return (
            sql.SQL("status = 'ready', attempts = %s, last_error = %s, retry_after = %s"),
            (attempts, outcome.error, after(stamp, RETRY_PAUSE)),
            f"{outcome.error} (attempt limit {limit} reached)" if attempts >= limit else None,
        )
    set_: sql.SQL
    values: tuple[object, ...]
    if isinstance(outcome, Done):
        # a rewrite or a better copy ends at publish: its file's row carries the rest (SPEC "Retroactive updates")
        last = (
            outcome.finish
            or chapter["stage"] == STAGES[-1]
            or (chapter["published_file_id"] is not None and chapter["stage"] == "publish")
        )
        stage = chapter["stage"] if last else STAGES[STAGES.index(chapter["stage"]) + 1]
        if outcome.finish:
            set_, values = (
                sql.SQL("stage = %s, status = %s, attempts = 0, last_error = NULL"),
                (stage, "done"),
            )
        else:
            set_, values = sql.SQL("stage = %s, status = %s, attempts = 0"), (stage, "done" if last else "ready")
    elif isinstance(outcome, Waiting):
        set_, values = (
            sql.SQL("status = 'waiting', waiting_on = %s, wait_data = %s"),
            (outcome.on, json.dumps(outcome.data)),
        )
    elif isinstance(outcome, Dropped):  # not listed
        set_, values = sql.SQL("status = 'done', last_error = %s, notes = NULL"), (f"{DROPPED_PREFIX}{outcome.reason}",)
    else:  # Unreachable: no attempt; NeedsHuman: needs_human sets the status
        set_, values = sql.SQL("status = 'ready'"), ()
    return set_ + sql.SQL(", retry_after = NULL"), values, None


SHARE = "share"  # the service an Unreachable of the share names


@contextmanager
def share_errors() -> Generator[None]:
    """Turn a share error into Unreachable("share", the error's text); other errors pass unchanged.

    A share error is an OSError with a SHARE_ERRNOS errno, or on Windows a SHARE_WINERRORS winerror (a full disk is
    one).
    """
    try:
        yield
    except OSError as e:
        if not is_share_error(e):
            raise
        raise Unreachable(SHARE, str(e)) from e


def _params(ctx: Context, **extra: object) -> dict[str, object]:
    return {"part": ctx.part, "owner": ctx.owner, "now": db.now(ctx.conn), **scope_params(ctx.cfg), **extra}
