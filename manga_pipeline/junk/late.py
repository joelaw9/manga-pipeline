"""`junk late` (SPEC "Junk decisions", decision commands): the published files decided under decisions changed since.

A file is listed when a decision of its series or global whose activity at its kept scan's time differs from now
(active_at) matches a unit of its kept scan or a tail piece its edit removed, when a strip's tail pieces measured at
decide may meet a changed piece decision, when a cut decision its strip edit names is gone, when a watermark key
learned since matches a strip unit, or when its series' layout changed (reasons, pure). Its files are those `rewrite
rebuild` takes but for the original (conversions.REBUILD_TAKES) whose junk_chapter has a kept scan. 1 snapshot reads it
all, from the database alone: no file is read, no pixel decoded, no decide run. Read only: it writes nothing and queues
nothing.
"""

from collections.abc import Collection, Iterable, Sequence
from datetime import timedelta
from typing import NamedTuple

from manga_pipeline import config, conversions, db, errors, images, workflow
from manga_pipeline.convert import plan
from manga_pipeline.db import sql
from manga_pipeline.junk import anchored, chapter_scan, store
from manga_pipeline.stages import junk as junk_stage

MARGIN = timedelta(seconds=10)  # a decide reads its decisions this long at most before Done stamps scan_at
SHOWN = 5  # changed decisions a line names; the rest are counted

# The candidate files f of series s, with their deciding chapter's edit row e holding a kept scan
CANDIDATES = sql.SQL("""FROM published_file f JOIN series s ON s.id = f.series_id
    JOIN chapter_edit e ON e.chapter_id = f.junk_chapter
    WHERE e.scan IS NOT NULL AND {takes}""").format(takes=conversions.REBUILD_TAKES)

# Every decision whose state may differ between %(since)s and now: written, superseded, retired or restored after it
CHANGED = """SELECT d.id, d.series_key, d.kind, d.key, d.verdict, d.decider, d.chain IS NOT NULL AS chained,
    d.decided_at, d.superseded_by IS NULL AND d.retired_by IS NULL AS active,
    (SELECT n.decided_at FROM junk_decision n WHERE n.id = d.superseded_by) AS superseded_at,
    (SELECT coalesce(jsonb_agg(jsonb_build_array(a.at, r.change) ORDER BY a.at, a.id), '[]'::jsonb)
        FROM junk_act_row r JOIN junk_act a ON a.id = r.act
        WHERE r.decision = d.id AND r.change IN ('retired', 'restored')) AS events
    FROM junk_decision d WHERE d.decided_at > %(since)s
    OR EXISTS (SELECT 1 FROM junk_act_row r JOIN junk_act a ON a.id = r.act
        WHERE r.decision = d.id AND a.at > %(since)s)
    OR EXISTS (SELECT 1 FROM junk_decision n WHERE n.id = d.superseded_by AND n.decided_at > %(since)s)"""

# The key and chain of every decision a candidate edit's match range names
NAMED = sql.SQL("""SELECT d.id, d.key, d.chain IS NOT NULL AS chained FROM junk_decision d WHERE d.id IN (
    SELECT (x->>'decision')::bigint FROM (SELECT e.edit {}) c,
        jsonb_array_elements(c.edit::jsonb->'strip_removed') x WHERE x->>'why' = 'match')""").format(CANDIDATES)

FILES = sql.SQL("""SELECT f.id, f.series_id, s.name, f.library_path, f.original, s.rules_key, e.scan, e.edit, e.scan_at,
    e.scan_watermarks, (SELECT c.layout FROM series_conversion c WHERE c.series_id = s.id) AS layout
    {} ORDER BY f.series_id, f.id""").format(CANDIDATES)


class Change(NamedTuple):
    """A decision whose state may have changed since a scan: what the rule reads of it.

    Its id, series key, kind, key text, verdict, decider, whether it has a chain, when it was written, when the decision
    superseding it was written (None: not superseded), its retirements and restorations [(act time, "retired" |
    "restored")] in order, and whether it is active now.
    """

    id: int
    series_key: str
    kind: str
    key: str
    verdict: str
    decider: str
    chained: bool
    decided_at: str
    superseded_at: str | None
    events: tuple[tuple[str, str], ...]
    active: bool


def active_at(change: Change, t: str) -> bool:
    """Return whether a decision was active at stored time t: written by then, not superseded, not retired then."""
    if change.decided_at > t:
        return False
    if change.superseded_at is not None and change.superseded_at <= t:
        return False
    active = True
    for at, what in change.events:
        if at <= t:
            active = what == "restored"
    return active


class Facts(NamedTuple):
    """A candidate file as reasons reads it.

    Its units (chapter_scan.unit_keys, then the tail pieces its edit removed), each with the changes matching it; its
    strip_removed rows and whys; the changed cut decisions its edit names; the (key, chained) of the decisions its
    match ranges name; its scan's time and layout, and the series' watermark keys as its Done left them; the series'
    layout now.
    """

    units: list[tuple[chapter_scan.Unit, list[Change]]]
    removed: list[tuple[int, int]]
    whys: set[str]
    named_cuts: list[Change]
    named_matches: list[tuple[str, bool]]
    scan_at: str
    layout_then: str
    watermarks: list[str]
    layout_now: str | None


def reasons(kept: Facts, pieces: Sequence[Change], marks: Collection[str]) -> list[str]:
    """Return what changed since a file's scan, worded; [] when nothing did.

    pieces: the changes of the series' and global piece decisions and of the series' block and probe keeps; marks: the
    series' watermark keys now. Changes count from MARGIN before scan_at.
    """
    strip = kept.layout_then == "strip"
    changed = _changed(kept, pieces)
    out: list[str] = []
    if changed:
        ids = sorted(changed)
        more = f" (+{len(ids) - SHOWN} more)" if len(ids) > SHOWN else ""
        out.append(f"decisions {', '.join(f'{i} {changed[i]}' for i in ids[:SHOWN])}{more}")
    gone = sorted(c.id for c in kept.named_cuts if not c.active) if strip else []
    if gone:
        out.append(f"cut decisions gone {' '.join(map(str, gone))}")
    learned = _learned(kept, marks) if strip else 0
    if learned:
        out.append(f"watermark keys {learned}")
    if kept.layout_then != kept.layout_now:
        out.append(f"layout {kept.layout_then} -> {kept.layout_now}")
    return out


def _changed(kept: Facts, pieces: Sequence[Change]) -> dict[int, str]:
    """Return {decision id: "new" | "gone" | "back"} of the changes that count for a file (reasons)."""
    at = workflow.after(kept.scan_at, -MARGIN)
    strip = kept.layout_then == "strip"
    changed: dict[int, str] = {}

    def count(c: Change) -> None:
        then = active_at(c, at)
        if then != c.active:
            changed[c.id] = "gone" if then else "new" if c.decided_at > at else "back"

    for unit, hits in kept.units:
        for c in hits:
            if (
                strip
                and unit.rows is not None
                and c.active
                and c.verdict == "keep"
                and not c.chained
                and not anchored.hits(*unit.rows, kept.removed)
            ):
                continue  # a keep on a unit the edit removed no row of: its rows stay kept
            count(c)
    if strip and (kept.whys & {"card", "cut"} or any(chained for _, chained in kept.named_matches)):
        for c in pieces:  # the decide may have measured tail pieces the kept scan does not hold
            count(c)
    return changed


def _learned(kept: Facts, marks: Collection[str]) -> int:
    """Return how many watermark keys learned since the scan match a strip unit or a decision a match range names."""
    keys = [u.key for u, _ in kept.units if u.kind != "logo"] + [k for k, _ in kept.named_matches]
    sigs = [s for s in map(images.sig_from_str, keys) if not images.unsignable(s)]
    added = [images.sig_from_str(k) for k in sorted(set(marks) - set(kept.watermarks))]
    return sum(1 for k in added if any(images.matches(k, s) for s in sigs))


# ---------------------------------------------------------------- the run


class Late(NamedTuple):
    """A listed file: its id, its series' id and name, its library path, what changed, whether it has an original."""

    id: int
    series_id: int
    series: str
    library_path: str
    reasons: list[str]
    original: bool


class Listing(NamedTuple):
    """`junk late`'s result: the listed files, by series then id, and how many files with a kept scan were read."""

    files: list[Late]
    seen: int


class _Series(NamedTuple):
    """1 series' changes as the run matches them: indexed, by id, the pieces rule's, its watermark keys."""

    idx: store.Index
    by_id: dict[int, Change]
    pieces: list[Change]
    marks: set[str]


def run(cfg: config.Config, conn: db.Connection) -> list[str]:
    """Return `junk late`'s lines: each listed file, then the count. conn: a read-only connection (db.read_only).

    errors.CommandError for a kept scan, an edit or a changed decision's key that cannot be read.
    """
    found = listed(cfg, conn)
    lines = [
        f"file {f.id} {f.library_path}: {'; '.join(f.reasons)}{'' if f.original else '; no original recorded'}"
        for f in found.files
    ]
    return [*lines, f"files with a kept scan {found.seen}, listed {len(lines)} (rewrite rebuild takes their ids)"]


def listed(cfg: config.Config, conn: db.Connection) -> Listing:
    """Return the listed files and how many were read, in 1 snapshot. conn: a read-only connection (db.read_only).

    errors.CommandError for a kept scan, an edit or a changed decision's key that cannot be read.
    """
    params = workflow.scope_params(cfg)
    out: list[Late] = []
    seen = 0
    with conn.transaction():  # 1 snapshot
        earliest = db.one_row(conn, sql.SQL("SELECT min(e.scan_at) {}").format(CANDIDATES), params)[0]
        if earliest is not None:
            rows = conn.execute(CHANGED, {"since": workflow.after(earliest, -MARGIN)}).fetchall()
            by_key: dict[str, list[db.Row]] = {}
            for r in rows:
                by_key.setdefault(r["series_key"], []).append(r)
            named = {r["id"]: (r["key"], bool(r["chained"])) for r in conn.execute(NAMED, params)}
            marks: dict[str, set[str]] = {}
            for r in conn.execute("SELECT series_key, key FROM junk_watermark"):
                marks.setdefault(r["series_key"], set()).add(r["key"])
            series: tuple[int, _Series] | None = None
            with conn.cursor(name="junk_late_files") as cur:
                cur.execute(FILES, params)
                for f in cur:
                    if series is None or series[0] != f["series_id"]:
                        own = by_key.get(f["rules_key"], [])
                        series = (f["series_id"], _series([*own, *by_key.get(store.GLOBAL, [])], own, marks, f))
                    seen += 1
                    late = _judge(f, series[1], named)
                    if late is not None:
                        out.append(late)
    return Listing(out, seen)


def _series(rows: Sequence[db.Row], own: Iterable[db.Row], marks: dict[str, set[str]], f: db.Row) -> _Series:
    """Return a series' changes (its own and the global ones) as the run matches them."""
    by_id = {r["id"]: _change(r) for r in rows}
    own_ids = {r["id"] for r in own}
    pieces = [
        c
        for c in by_id.values()
        if c.kind == "piece" or (c.id in own_ids and c.kind in {"block", "probe"} and c.verdict == "keep")
    ]
    return _Series(store.index_of(rows), by_id, pieces, marks.get(f["rules_key"], set()))


def _change(r: db.Row) -> Change:
    """Return a changed decision row as a Change; errors.CommandError naming it when its key cannot be read."""
    try:
        if r["kind"] != "badge":  # a badge is looked up whole: no unit's key, and late reads no badge
            store.parse_key(r["kind"], r["key"])
    except Exception as e:
        msg = f"junk decision {r['id']}: its key cannot be read: {e!r}"
        raise errors.CommandError(msg) from e
    events = tuple((str(at), str(what)) for at, what in r["events"])
    return Change(
        r["id"],
        r["series_key"],
        r["kind"],
        r["key"],
        r["verdict"],
        r["decider"],
        bool(r["chained"]),
        r["decided_at"],
        r["superseded_at"],
        events,
        bool(r["active"]),
    )


def _judge(f: db.Row, series: _Series, named: dict[int, tuple[str, bool]]) -> Late | None:
    """Return a candidate file as listed, else None; errors.CommandError for its edit or kept scan unread."""
    try:
        edit = plan.check_edit(f["edit"])
    except plan.EditError as e:
        msg = f"file {f['id']}: its edit cannot be read: {e}"
        raise errors.CommandError(msg) from e
    removed = edit["strip_removed"]
    try:  # the kept scan is unchecked JSON: a missing or mistyped field fails here
        sc = junk_stage.read_scan(f["scan"])
        scanned = [(u, store.parse_key(u.kind, u.key)) for u in chapter_scan.unit_keys(sc)]
        layout = sc["layout"]
    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
        msg = f"file {f['id']}: its kept scan cannot be read: {e!r}"
        raise errors.CommandError(msg) from e
    pieces = [
        chapter_scan.Unit("piece", r["hash"], (r["start"], r["end"]))
        for r in removed
        if r["why"] == "piece" and "hash" in r
    ]
    units = scanned + [(u, store.parse_key(u.kind, u.key)) for u in pieces]
    matched = [(u, _matching(series, u, parsed)) for u, parsed in units]
    kept = Facts(
        matched,
        [(r["start"], r["end"]) for r in removed],
        {r["why"] for r in removed},
        [
            series.by_id[r["decision"]]
            for r in removed
            if r["why"] == "cut" and "decision" in r and r["decision"] in series.by_id
        ],
        [_named(f, named, r["decision"]) for r in removed if r["why"] == "match" and "decision" in r],
        f["scan_at"],
        layout,
        list(f["scan_watermarks"] or []),
        f["layout"],
    )
    found = reasons(kept, series.pieces, series.marks)
    if not found:
        return None
    return Late(f["id"], f["series_id"], f["name"], f["library_path"], found, f["original"] is not None)


def _named(f: db.Row, named: dict[int, tuple[str, bool]], decision: int) -> tuple[str, bool]:
    """Return (key, chained) of the decision a file's match range names; errors.CommandError when there is none."""
    if decision not in named:
        msg = f"file {f['id']}: its edit names junk decision {decision}, which does not exist"
        raise errors.CommandError(msg)
    return named[decision]


def _matching(series: _Series, unit: chapter_scan.Unit, parsed: store.ParsedKey) -> list[Change]:
    """Return the series' and global changes matching a unit's parsed key (store.Index.rows_matching)."""
    if store.is_signature(parsed) and images.unsignable(parsed):
        return []
    return [series.by_id[r["id"]] for r in series.idx.rows_matching(store.AGREE_KINDS[unit.kind], parsed)]
