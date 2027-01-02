"""The review tool's Status tab: the Now panel, worker and stage health, the charts.

Its controls (Controls) each stand for a CLI line: Pause, Stop runs and Resume call the pause
module in-process, as `state pause [--stop-runs]` and `state resume` do, without waiting (the Now panel's waiting count
shows the scheduled runs still running); Rebuild runs `rewrite rebuild ID...`
through the shared runner (commands.py), at most REBUILD_MAX ids a request, and reads which files now have an open
rebuild chapter from the database. 1 Rebuild at a time.

The rest is read only, each request in 1 snapshot. The Now panel is status.py's sections as data. Worker
colours: worker_colour. A chart table is read in 1 pass grouped by its time's UTC hour (the ISO text's first 13
characters), then bucketed here in this machine's local zone: hour (24 h), day (7, 30, 90 days) or week (all). A chart
that fails shows its error; the others draw (each runs in a savepoint).
"""

import logging
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from datetime import UTC, datetime, timedelta
from typing import Literal, LiteralString, NamedTuple, NotRequired, TypedDict

from manga_pipeline import config, conversions, db, errors, lock, pause, status, workflow
from manga_pipeline.junk import decision_store, ml_scorer, reach
from scripts.human_review import commands

log = logging.getLogger("manga_pipeline.human_review")

type Bucket = Literal["hour", "day", "week"]
type Colour = Literal["grey", "green", "amber", "red"]


class Worker(TypedDict):
    """1 part owner's health row."""

    owner: str
    running: bool
    last_start: str | None
    last_end: str | None
    last_heartbeat: str | None
    heartbeat_age_min: int | None
    last_result: str | None
    last_success: str | None
    success_age_min: int | None
    claims: int
    oldest_claim_min: int | None
    colour: Colour
    label: str


class Stage(TypedDict):
    """1 stage's open chapters: by status (but waiting), waiting by waiting_on, attempts > 0, oldest updated_at."""

    stage: str
    status: dict[str, int]
    waiting: dict[str, int]
    tried: int
    oldest: str


class Claimed(TypedDict):
    """A claimed chapter (status.Claim) as the page shows it."""

    owner: str
    chapter: int
    series: str
    stage: str
    minutes: int


class NowPanel(TypedDict):
    """status.py's Now sections as data."""

    paused: str | None
    waiting: int  # scheduled runs still running (pause.waiting)
    chapters: list[tuple[str, str, int]]
    runs: dict[str, dict[str, str]]
    claims: list[Claimed]
    waits: list[tuple[str, int]]
    needs_human: list[tuple[str, str]]


class Snapshot(TypedDict):
    """The Status tab's top: read time, Now panel, workers, stages."""

    at: str
    now: NowPanel
    workers: list[Worker]
    stages: list[Stage]


class Chart(TypedDict):
    """1 chart: rows of (bucket, dim..., n) summed, or its error."""

    title: str
    note: str
    dims: list[str]
    error: NotRequired[str]
    rows: NotRequired[list[list[str | int]]]
    first: NotRequired[str | None]


class Active(TypedDict):
    """Active decisions now by decider and verdict, with their tag counts."""

    decider: str
    verdict: str
    n: int
    no_train: int
    reviewed: int


class Charts(TypedDict):
    """Every chart over a range, its bucket axis and the current counts."""

    range: str
    bucket: Bucket
    buckets: list[str]
    charts: dict[str, Chart]
    active: list[Active]


class ReachItem(TypedDict):
    """1 confirmed published file waiting on `reach`."""

    published_file_id: int
    series_id: int
    series_key: str
    series_name: str
    library_path: str
    has_original: bool
    decision_ids: list[int]
    earliest_listed_at: str


class ReachSummary(TypedDict):
    """Open `reach` list summary for the Status tab."""

    count: int
    with_original: int
    without_original: int
    rebuild_max: int
    items: list[ReachItem]


RANGES: dict[str, tuple[timedelta | None, Bucket]] = {
    "24h": (timedelta(hours=24), "hour"),
    "7d": (timedelta(days=7), "day"),
    "30d": (timedelta(days=30), "day"),
    "90d": (timedelta(days=90), "day"),
    "all": (None, "week"),
}
STALE = timedelta(minutes=30)  # every part's timer fires every 10 minutes (deploy/systemd)
IDLE = timedelta(days=7)  # not seen this long: a retired owner or a machine off by design, grey
HEARTBEAT_STALE = timedelta(minutes=15)  # running with no check-in this long: stalled
ML_ACT = "ml auto-junk"  # stages/junk.py's act command for ML auto-junk


class _LiveLocks(NamedTuple):
    runs: dict[str, dict[str, str]]
    held: set[str]
    starts: dict[str, datetime]


def _parse_ts(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def _lock_starts(conn: db.Connection, holders: Sequence[tuple[int, str]]) -> dict[str, datetime]:
    if not holders:
        return {}
    rows = conn.execute(
        """SELECT pid,
                  to_char(date_trunc('second', backend_start AT TIME ZONE 'UTC'), 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"')
                      AS started
           FROM pg_stat_activity WHERE pid = ANY(%s) AND backend_start IS NOT NULL""",
        ([pid for pid, _ in holders],),
    ).fetchall()
    by_pid = {int(r["pid"]): datetime.fromisoformat(str(r["started"])) for r in rows}
    return {owner: by_pid[pid] for pid, owner in holders if pid in by_pid}


def _live_locks(conn: db.Connection) -> _LiveLocks:
    runs = {who: dict(r) for who, r in status.runs(conn).items() if pause.is_part_owner(who)}
    for name in lock.PART_LOCKS:
        runs.setdefault(name, {})
    holders = lock.run_lock_holders(conn, list(runs))
    return _LiveLocks(runs, {owner for _, owner in holders}, _lock_starts(conn, holders))


def _running_colour(
    run: Mapping[str, str],
    *,
    backend_start: datetime | None,
    now: datetime,
) -> tuple[Colour, str]:
    start = _parse_ts(run.get("last_start"))
    if start is None:
        return "green", "running"
    hb = _parse_ts(run.get("last_heartbeat"))
    end = _parse_ts(run.get("last_end"))
    if backend_start is not None:
        backend_s = backend_start.replace(microsecond=0)
        if start < backend_s and not (hb is not None and (end is None or hb > end) and hb >= backend_s):
            return "green", "running"
    latest = max(hb, start) if hb is not None else start
    return ("red", "stalled") if now - latest > HEARTBEAT_STALE else ("green", "running")


def _stopped_colour(run: Mapping[str, str], now: datetime) -> tuple[Colour, str]:
    start = _parse_ts(run.get("last_start"))
    end = _parse_ts(run.get("last_end"))
    hb = _parse_ts(run.get("last_heartbeat"))
    seen = [t for t in (end, hb, start) if t is not None]
    if not seen or now - max(seen) > IDLE:
        return "grey", "idle"
    if now - max(seen) > STALE:
        return "red", "stale"
    if start is not None and (end is None or end < start):
        return "amber", "interrupted"
    end_s, success = run.get("last_end"), run.get("last_success")
    if end_s is not None and (success is None or success < end_s):
        return "amber", "last run failed"
    return "green", "ok"


def worker_colour(
    run: Mapping[str, str],
    *,
    paused: bool,
    running: bool,
    backend_start: datetime | None = None,
    now: datetime,
) -> tuple[Colour, str]:
    """Return a worker's colour and label (first match wins) from its meta last_* values and lock session."""
    if paused:
        return "grey", "paused"
    if running:
        return _running_colour(run, backend_start=backend_start, now=now)
    return _stopped_colour(run, now)


def _age_min(now: datetime, at: str | None) -> int | None:
    return None if at is None else int((now - datetime.fromisoformat(at)).total_seconds() // 60)


def workers(conn: db.Connection, now: datetime, *, live: _LiveLocks | None = None) -> list[Worker]:
    """Return 1 row per part owner: running now, its meta last_* values, check-in/success ages, claims and colour."""
    snap_locks = _live_locks(conn) if live is None else live
    claims: dict[str, list[int]] = defaultdict(list)
    for c in status.claims(conn, now):
        claims[c.owner].append(c.minutes)
    paused = pause.paused(conn) is not None
    out: list[Worker] = []
    for who, r in sorted(snap_locks.runs.items()):
        colour, label = worker_colour(
            r,
            paused=paused,
            running=who in snap_locks.held,
            backend_start=snap_locks.starts.get(who),
            now=now,
        )
        hb = r.get("last_heartbeat")
        out.append(
            {
                "owner": who,
                "running": who in snap_locks.held,
                "last_start": r.get("last_start"),
                "last_end": r.get("last_end"),
                "last_heartbeat": hb,
                "heartbeat_age_min": _age_min(now, hb),
                "last_result": r.get("last_result"),
                "last_success": r.get("last_success"),
                "success_age_min": _age_min(now, r.get("last_success")),
                "claims": len(claims[who]),
                "oldest_claim_min": max(claims[who], default=None),
                "colour": colour,
                "label": label,
            }
        )
    return out


STAGES = """SELECT stage, status, waiting_on, count(*) AS n, count(*) FILTER (WHERE attempts > 0) AS tried,
    min(updated_at) AS oldest FROM chapter WHERE status <> 'done' GROUP BY stage, status, waiting_on"""


def stages(conn: db.Connection) -> list[Stage]:
    """Return 1 row per stage with open chapters, in stage order."""
    by: dict[str, Stage] = {}
    for r in conn.execute(STAGES):
        s = by.setdefault(
            r["stage"], {"stage": r["stage"], "status": {}, "waiting": {}, "tried": 0, "oldest": r["oldest"]}
        )
        if r["status"] == "waiting":
            s["waiting"][r["waiting_on"] or "-"] = r["n"]
        else:
            s["status"][r["status"]] = r["n"]
        s["tried"] += r["tried"]
        s["oldest"] = min(s["oldest"], r["oldest"])
    return [by[k] for k in workflow.STAGES if k in by]


def now_panel(conn: db.Connection, now: datetime) -> NowPanel:
    """Return status.py's Now sections as data."""
    return {
        "paused": pause.paused(conn),
        "waiting": pause.waiting(conn),
        "chapters": status.chapter_counts(conn),
        "runs": {who: dict(r) for who, r in status.runs(conn).items()},
        "claims": [
            {"owner": c.owner, "chapter": c.chapter, "series": c.series, "stage": c.stage, "minutes": c.minutes}
            for c in status.claims(conn, now)
        ],
        "waits": status.waits(conn),
        "needs_human": status.needs_human(conn),
    }


def snapshot(cfg: config.Config) -> Snapshot:
    """Return the Now panel, worker and stage health, read in 1 snapshot."""
    with db.read_only_snapshot(cfg) as conn:
        now = datetime.fromisoformat(db.now(conn))
        live = _live_locks(conn)
        return {
            "at": now.isoformat(),
            "now": now_panel(conn, now),
            "workers": workers(conn, now, live=live),
            "stages": stages(conn),
        }


# Each chart: (title, note, dims, query or reader). A query takes the range's start (ISO UTC text) and returns
# (hour, dim..., n) rows; a reader takes the connection and the start and returns the same rows.
type Row = tuple[object, ...]
type Reader = Callable[[db.Connection, str], Iterable[Row]]

# A conversion or rebuild is a chapter of kind download whose download is a link of a library file (workflow.LINKED).
DOWNLOADS = db.sql.SQL("""SELECT substr(discovered_at, 1, 13),
        CASE WHEN {linked} THEN 'conversion or rebuild' ELSE 'download' END, count(*) FROM chapter
    WHERE kind = 'download' AND discovered_at >= %(start)s GROUP BY 1, 2""").format(
    linked=workflow.LINKED.format(c=db.sql.Identifier("chapter"))
)
HANDLED = """SELECT substr(handled_at, 1, 13), outcome, count(*) FROM handled_chapter
    WHERE handled_at >= %(start)s GROUP BY 1, 2"""
FIRST_DECIDE = """SELECT substr(junk_decided_at, 1, 13), count(*) FROM chapter
    WHERE junk_decided_at >= %(start)s GROUP BY 1"""
# Omit `dk.active` intentionally: decision_key.active mirrors decision.active via ON UPDATE CASCADE, so historical
# superseded/retired decisions have active=FALSE on every key and would otherwise report '-'.
STAGE_WRITES = """SELECT substr(d.decided_at, 1, 13), d.determiner, d.nature, coalesce(pk.key_kind, '-'), count(*)
    FROM decision d
    LEFT JOIN LATERAL (
        SELECT dk.key_kind FROM decision_key dk
        WHERE dk.decision_id = d.id
        ORDER BY CASE dk.key_kind WHEN 'signature' THEN 0 WHEN 'template' THEN 1 ELSE 2 END, dk.key_value
        LIMIT 1
    ) pk ON TRUE
    WHERE d.written_by IS NULL AND d.decided_at >= %(start)s
    GROUP BY 1, 2, 3, 4"""
ACTS = """SELECT substr(a.at, 1, 13) AS h, a.command, a.undoes IS NOT NULL AS undo,
        coalesce(bool_or(d.determiner = 'claude' AND d.decided_at = a.at), false) AS claude,
        count(*) FILTER (WHERE r.change = 'wrote') AS wrote,
        count(*) FILTER (WHERE r.change = 'retired') AS retired,
        count(*) FILTER (WHERE r.change = 'restored') AS restored
    FROM act a JOIN act_row r ON r.act = a.id
    LEFT JOIN decision d ON d.id = r.decision AND r.change = 'wrote'
    WHERE a.at >= %(start)s GROUP BY a.id"""
PREDICTIONS = """SELECT substr(predicted_at, 1, 13), model_id, outcome, count(*) FROM ml_prediction
    WHERE predicted_at >= %(start)s GROUP BY 1, 2, 3"""
NOTIFICATIONS = """SELECT substr(queued_at, 1, 13), 'queued', kind, count(*) FROM notification
        WHERE kind <> 'incident' AND queued_at >= %(start)s GROUP BY 1, 3
    UNION ALL SELECT substr(sent_at, 1, 13), 'sent', kind, count(*) FROM notification
        WHERE kind <> 'incident' AND sent_at >= %(start)s GROUP BY 1, 3"""
ACTIVE = db.sql.SQL("""SELECT determiner, nature, count(*) AS n,
        count(*) FILTER (WHERE %s = ANY(tags)) AS no_train, count(*) FILTER (WHERE %s = ANY(tags)) AS reviewed
    FROM decision WHERE {} GROUP BY 1, 2 ORDER BY 1, 2""").format(decision_store.ACTIVE)


def act_group(command: str, *, undo: bool, claude: bool) -> str:
    """Return an act's group: ml (ML auto-junk), undo, claude (it wrote a fresh Claude row), else human.

    A fresh row is dated at its act (junk cut's write); an act's exact copy keeps its row's decider and time, so a
    person's no-train or retire over Claude's rows stays the person's.
    """
    if command.startswith(ML_ACT):
        return "ml"
    if undo:
        return "undo"
    return "claude" if claude else "human"


def _acts(conn: db.Connection, start: str) -> Iterable[Row]:
    """Return (hour, group, command, change, rows) per act and change: an act's copies counted once, at its time."""
    for r in conn.execute(ACTS, {"start": start}):
        group = act_group(r["command"], undo=r["undo"], claude=r["claude"])
        command = " ".join(r["command"].split(maxsplit=2)[:2])
        for change in ("wrote", "retired", "restored"):
            if r[change]:
                yield (r["h"], group, command, change, r[change])


def query(sql: LiteralString | db.sql.Composed) -> Reader:
    """Return a chart reader running sql with the range's start as %(start)s."""

    def read(conn: db.Connection, start: str) -> Iterable[Row]:
        return [tuple(r) for r in conn.execute(sql, {"start": start})]

    return read


CHARTS: dict[str, tuple[str, str, tuple[str, ...], Reader]] = {
    "downloads": (
        "Downloads discovered",
        (
            "chapters of kind download, by source: a download, or a conversion or rebuild of a library file (its"
            " download a link under staging/adopted/); state reset deletes them"
        ),
        ("source",),
        query(DOWNLOADS),
    ),
    "handled": (
        "Chapters handled by outcome",
        (
            "every publish (conversions and rebuilds too), reject, duplicate and drop, better-copy replaces and"
            " baseline imports; not joins or metadata rewrites"
        ),
        ("outcome",),
        query(HANDLED),
    ),
    "first_decide": (
        "First junk decide after scan",
        "a chapter's first decide after its last scan, also when it stays held; state reset deletes chapters",
        (),
        query(FIRST_DECIDE),
    ),
    "stage_writes": (
        "Junk decisions written by the stage, review and import",
        "rows not written by an act, by decided_at",
        ("decider", "verdict", "kind"),
        query(STAGE_WRITES),
    ),
    "acts": (
        "Junk acts: rows written, retired, restored",
        "by the act's time; ml = ML auto-junk, claude = acts writing fresh Claude rows (review cuts), undo apart",
        ("who", "command", "change"),
        _acts,
    ),
    "predictions": (
        "ML first predictions by outcome",
        "the first prediction per unit and model only",
        ("model", "outcome"),
        query(PREDICTIONS),
    ),
    "notifications": (
        "Discord notifications queued and sent",
        "incidents left out (a cleared incident is deleted); sent = claimed for or done by a post",
        ("event", "kind"),
        query(NOTIFICATIONS),
    ),
}


def bucket_of(hour: str, size: Bucket) -> str:
    """Return the local bucket of a UTC hour ('YYYY-MM-DDTHH'): its local hour, day or week's Monday."""
    # ponytail: whole-hour zone offsets only (a UTC hour maps to 1 local hour)
    local = datetime.fromisoformat(f"{hour}:00:00+00:00").astimezone()
    if size == "hour":
        return local.strftime("%Y-%m-%d %H:00")
    day = local.date()
    return (day - timedelta(days=day.weekday()) if size == "week" else day).isoformat()


def buckets(first: str, now: datetime, size: Bucket) -> list[str]:
    """Return every bucket from the UTC hour first through now, in order."""
    out: list[str] = []
    at = datetime.fromisoformat(f"{first}:00:00+00:00")
    while at <= now:
        b = bucket_of(at.strftime("%Y-%m-%dT%H"), size)
        if not out or out[-1] != b:
            out.append(b)
        at += timedelta(hours=1)
    return out


def chart(conn: db.Connection, name: str, start: str, size: Bucket) -> Chart:
    """Return 1 chart: its rows summed by bucket and dims, or its error."""
    title, note, dims, read = CHARTS[name]
    try:
        with conn.transaction():  # a savepoint: a failed chart leaves the snapshot usable
            rows = list(read(conn, start))
    except db.Error as e:
        return {"title": title, "note": note, "dims": list(dims), "error": f"{type(e).__name__}: {e}"}
    summed: dict[tuple[str, ...], int] = defaultdict(int)
    for row in rows:
        hour, *keys, n = row
        summed[(bucket_of(str(hour), size), *(str(k) for k in keys))] += int(str(n))
    return {
        "title": title,
        "note": note,
        "dims": list(dims),
        "rows": [[*k, n] for k, n in sorted(summed.items())],
        "first": min((str(r[0]) for r in rows), default=None),
    }


def charts(cfg: config.Config, range_name: str) -> Charts:
    """Return every chart over a range (RANGES) and the current counts; ValueError for an unknown range."""
    if range_name not in RANGES:
        msg = f"range: one of {', '.join(RANGES)}"
        raise ValueError(msg)
    span, size = RANGES[range_name]
    with db.read_only_snapshot(cfg) as conn:
        now = datetime.fromisoformat(db.now(conn))
        start = "" if span is None else (now - span).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S+00:00")
        out = {name: chart(conn, name, start, size) for name in CHARTS}
        active: list[Active] = [
            {
                "decider": r["determiner"],
                "verdict": r["nature"],
                "n": r["n"],
                "no_train": r["no_train"],
                "reviewed": r["reviewed"],
            }
            for r in conn.execute(ACTIVE, (decision_store.NO_TRAIN, decision_store.REVIEWED))
        ]
    firsts = [f for c in out.values() if (f := c.get("first"))]
    first = start[:13] if span is not None else min(firsts, default=now.strftime("%Y-%m-%dT%H"))
    return {
        "range": range_name,
        "bucket": size,
        "buckets": buckets(first, now, size),
        "charts": out,
        "active": active,
    }


def reach_listing(cfg: config.Config) -> ReachSummary:
    """Return open `reach` entries and rebuild/rework counts in 1 read-only snapshot."""
    with db.read_only_snapshot(cfg) as conn:
        entries = reach.list_open(conn)
        names = {int(r[0]): str(r[1]) for r in conn.execute("SELECT id, name FROM series").fetchall()}
    items: list[ReachItem] = [
        {
            "published_file_id": e.published_file_id,
            "series_id": e.series_id,
            "series_key": e.series_key,
            "series_name": names.get(e.series_id, e.series_key),
            "library_path": e.library_path,
            "has_original": e.has_original,
            "decision_ids": list(e.decision_ids),
            "earliest_listed_at": e.earliest_listed_at,
        }
        for e in entries
    ]
    with_original = sum(1 for it in items if it["has_original"])
    return {
        "count": len(items),
        "with_original": with_original,
        "without_original": len(items) - with_original,
        "rebuild_max": REBUILD_MAX,
        "items": items,
    }


def ml_status(cfg: config.Config) -> status.MlModelStatus | None:
    """Return the active ML junk model's freshness and audit groups, or None when disabled.

    Reads the manifest on the share outside the database snapshot.
    """
    meta = ml_scorer.read_meta(cfg)
    with db.read_only_snapshot(cfg) as conn:
        return status.ml_model_status(cfg, conn, meta)


# ---------------------------------------------------------------- the controls

# A chunk of rebuilds: about 2 min at Celestia's 0.3 s a file over SMB (not measured
# on the LXC), inside a browser's reply timeout.
REBUILD_MAX = 400
# The files of ids that have an open rebuild chapter now (workflow.REBUILD).
REBUILT = db.sql.SQL(
    "SELECT DISTINCT c.published_file_id FROM chapter c WHERE c.published_file_id = ANY(%s) AND c.status <> 'done'"
    " AND {} ORDER BY 1"
).format(workflow.REBUILD.format(c=db.sql.Identifier("c")))
OPEN_COUNT = db.sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(conversions.OPEN)


class Paused(TypedDict):
    """Pause or Stop runs: the pause, the owners stopped (Stop runs), the scheduled runs still running."""

    paused: str
    stopped: list[str]
    waiting: int


class Opened(TypedDict):
    """The open conversions and rebuilds (conversions.OPEN) against export.rewrites_open."""

    open: int
    cap: int


class Rebuilt(TypedDict):
    """A Rebuild chunk: the command's exit (None: timed out) and output, the ids with an open rebuild chapter now."""

    exit: int | None
    output: str
    rebuilt: list[int]
    opened: Opened


class Controls:
    """The Status tab's buttons (module docstring); writer opens a write connection behind the stale-code guard."""

    def __init__(
        self,
        cfg: config.Config,
        config_path: str | None,
        writer: Callable[[], db.Connection],
        run: commands.Command = commands.run_command,
    ) -> None:
        """Serve cfg's database; Rebuild runs its command with --config config_path (None: none) by run."""
        self.cfg = cfg
        self._config = config_path
        self._writer = writer
        self._run = run
        self._rebuild = threading.Lock()  # held while a Rebuild chunk runs

    def pause(self, *, stop: bool) -> Paused:
        """Pause the automation (`state pause`); with stop, end the runs holding a run lock once (--stop-runs)."""
        with closing(self._writer()) as conn:
            since = pause.set_pause(conn)
            stopped = pause.stop_runs(conn) if stop else []
            waiting = pause.waiting(conn)
        log.info("review tool: automation paused since %s; stopped %s", since, stopped)
        return {"paused": since, "stopped": stopped, "waiting": waiting}

    def resume(self) -> None:
        """End the pause (`state resume`); errors.Refused when the automation is not paused."""
        with closing(self._writer()) as conn:
            pause.resume(conn)
        log.info("review tool: automation resumed")

    def rebuild(self, ids: list[int]) -> Rebuilt:
        """Run `rewrite rebuild ID...` over 1 chunk; errors.Refused over REBUILD_MAX ids or while another chunk runs."""
        if not ids or len(ids) > REBUILD_MAX:
            msg = f"a chunk is 1 to {REBUILD_MAX} file ids, not {len(ids)}"
            raise errors.Refused(msg)
        if len(set(ids)) != len(ids):
            msg = "a chunk names a file twice"
            raise errors.Refused(msg)
        with closing(self._writer()):
            pass
        if not self._rebuild.acquire(blocking=False):
            msg = "a rebuild runs now: wait for it"
            raise errors.Refused(msg)
        try:
            argv = commands.cli(self._config, "rewrite", "rebuild", *map(str, ids))
            log.info("review tool: rewrite rebuild of %d file(s)", len(ids))
            code, output = self._run(argv)
            log.info("review tool: rewrite rebuild: exit %s", code)
        finally:
            self._rebuild.release()
        with db.read_only_snapshot(self.cfg) as conn:
            rebuilt = [r[0] for r in conn.execute(REBUILT, (ids,))]
            opened = self._opened(conn)
        return {"exit": code, "output": output, "rebuilt": rebuilt, "opened": opened}

    def _opened(self, conn: db.Connection) -> Opened:
        return {"open": db.one_row(conn, OPEN_COUNT)[0], "cap": self.cfg["export"]["rewrites_open"]}
