"""The junk commands Claude and a person use (SPEC "Junk decisions", review; "CLI").

`junk list`, `junk show`, `junk decide`. No lock; 1 short transaction each. `junk review` (the command that starts
Claude) is review_run. A frame junk decision's overriding page keeps (A24: page_keeps_over), which `junk decide` and
`junk row` print.
"""

from collections.abc import Sequence
from typing import Literal, NamedTuple

from manga_pipeline import config, db
from manga_pipeline.db import sql
from manga_pipeline.errors import Refused
from manga_pipeline.junk import candidates, chapter_scan, groups, store
from manga_pipeline.stages import junk as junk_stage

REVIEW_ID_VARIABLE = "MANGA_JUNK_REVIEW_ID"  # set by junk review in Claude's environment
VERDICTS = ("junk", "keep", "unsure")


def reviewable(conn: db.Connection, cfg: config.Config) -> list[db.Row]:
    """Return the open candidates a review may show: neither unsure nor stuck nor offered, in open_rows order.

    An offered candidate (`junk offer`) is a person's to decide: a page the rules missed, which Claude might keep.
    """
    limit = cfg["junk"]["review_limit"]
    return [r for r in candidates.open_rows(conn) if r["verdict"] is None and r["reviews"] < limit and not r["offered"]]


def listable(conn: db.Connection, cfg: config.Config) -> list[db.Row]:
    """Return the open candidates Claude may be shown, a series at a time, at most junk.review_batch.

    The reviewable ones, grouped by series in the order of each series' first candidate. A series that fits the room
    left is taken whole; one larger than the whole batch is cut to the room left (_cut: never inside a bundle); one
    that does not fit but is not larger than the batch waits for a later review, and the listing goes on until the
    batch is full.
    """
    batch = cfg["junk"]["review_batch"]
    by_series: dict[str, list[db.Row]] = {}
    for r in reviewable(conn, cfg):
        by_series.setdefault(r["series_key"], []).append(r)
    bundles = candidates.bundles(conn)
    out: list[db.Row] = []
    for rows in by_series.values():
        room = batch - len(out)
        if room <= 0:
            break
        if len(rows) <= room:
            out += rows
        elif len(rows) > batch and _cut(rows, bundles, out, batch):
            break
    return out


def _cut(rows: Sequence[db.Row], bundles: Sequence[Sequence[int]], out: list[db.Row], batch: int) -> bool:
    """List a series larger than the batch into out up to the batch, its bundles kept whole; return whether to stop.

    Its rows are taken in order, each with the other rows of every bundle it belongs to (its bundles' own ids, no
    closure over the members they share with other bundles). The series is cut before a set that does not fit the
    room left, which waits for a later review; but when nothing is listed yet that set alone exceeds the batch: it is
    listed whole and the listing stops.
    """
    taken: set[int] = set()
    for r in rows:
        if r["id"] in taken:
            continue
        ids = {r["id"]}.union(*(b for b in bundles if r["id"] in b))
        chunk = [x for x in rows if x["id"] in ids and x["id"] not in taken]
        taken.update(x["id"] for x in chunk)
        if len(chunk) <= batch - len(out):
            out += chunk
        elif not out:
            out += chunk
            return True
        else:
            return False
    return False


def listed_bundles(rows: Sequence[db.Row], bundles: Sequence[Sequence[int]]) -> list[list[db.Row]]:
    """Return the bundles (candidates.bundles) a listing shows, each as its listed members in listing order.

    A bundle shown in part (its other members unsure, stuck or past the batch) holds only those listed; one with none
    listed is left out. In order of each bundle's first listed member.
    """
    order = {r["id"]: n for n, r in enumerate(rows)}
    shown = [[r for r in rows if r["id"] in b] for b in bundles]
    return sorted((s for s in shown if s), key=lambda s: order[s[0]["id"]])


def listing(
    conn: db.Connection,
    cfg: config.Config,
    review_id: str | None = None,
    *,
    everything: bool = False,
    unsure: bool = False,
) -> list[db.Row]:
    """Return the candidates `junk list` prints: listable, every open (`everything`), or open unsure (`unsure`).

    With a review id, each listed candidate records it (counted once when that review ends), and a review lists once:
    a later list under its id returns what it listed that is still open and not unsure, and marks nothing new, so what
    --keep-rest keeps is what the review was shown. `everything` and `unsure` are refused in a review and together.
    """
    if everything and unsure:
        msg = "junk list takes --all or --unsure, not both"
        raise Refused(msg)
    if everything and review_id:
        msg = "junk list --all is for a person; it is refused inside a review"
        raise Refused(msg)
    if unsure and review_id:
        msg = "junk list --unsure is for a person; it is refused inside a review"
        raise Refused(msg)
    if not review_id:
        if everything:
            return candidates.open_rows(conn)
        if unsure:
            return [r for r in candidates.open_rows(conn) if r["verdict"] == "unsure"]
        return listable(conn, cfg)
    with db.transaction(conn):  # read and mark together: cleanup cannot delete a candidate in between
        shown = {
            r[0]
            for r in conn.execute(
                "SELECT id FROM junk_candidate WHERE review_id = %s AND review_open = 1", (review_id,)
            )
        }
        if shown:
            return [r for r in candidates.open_rows(conn) if r["id"] in shown and r["verdict"] is None]
        if conn.execute(
            "SELECT 1 FROM junk_candidate WHERE review_id = %s AND review_open = 0 LIMIT 1", (review_id,)
        ).fetchone():
            msg = "this review has ended"
            raise Refused(msg)
        rows = listable(conn, cfg)
        if rows:
            conn.execute(
                "UPDATE junk_candidate SET review_id = %s, review_open = 1 WHERE id = ANY(%s)",
                (review_id, [r["id"] for r in rows]),
            )
    return rows


def format_listing(
    cfg: config.Config,
    conn: db.Connection,
    rows: Sequence[db.Row],
    review_id: str | None,
    *,
    mode: Literal["default", "all", "unsure"] = "default",
) -> list[str]:
    """Format `junk list` lines for `rows` and, under a review id, write group and bundle sheets."""
    near = groups.near_groups(rows) if review_id else []
    bundled = listed_bundles(rows, candidates.bundles(conn))
    labels: dict[int, list[str]] = {}
    for n, members in enumerate(near, 1):
        for r in members:
            labels.setdefault(r["id"], []).append(f"group {n}")
    for n, members in enumerate(bundled, 1):
        for r in members:
            labels.setdefault(r["id"], []).append(f"bundle {n}")
    cids = [int(r["id"]) for r in rows]
    held_by = waiting_chapters(conn, cids) if mode == "unsure" else {}
    counts = {cid: len(ch) for cid, ch in held_by.items()} if mode == "unsure" else waiting_counts(conn, cids)
    out: list[str] = []
    for r in rows:
        cid = int(r["id"])
        folder = candidates.folder(cfg, r["folder"])
        fields: list[str] = [str(r["id"]), r["series_key"], r["kind"], f"chapters {counts.get(cid, 0)}"]
        if mode == "all":
            fields += [f"reviews {r['reviews']}", f"verdict {r['verdict'] or '-'}"]
        elif mode == "unsure":
            fields.append(f"held {','.join(map(str, held_by.get(cid, ()))) or '-'}")
        fields += labels.get(r["id"], [])
        out.append("\t".join([*fields, str(folder / "unit.png"), str(folder / "context.png")]))
    if review_id:
        named: Sequence[tuple[str, Sequence[db.Row], str]] = [
            *((f"group-{n}", g, "unit.png") for n, g in enumerate(near, 1)),
            *((f"bundle-{n}", b, "context.png") for n, b in enumerate(bundled, 1)),
        ]
        for (name, _, _), (members, sheet_paths) in zip(named, groups.write_sheets(cfg, review_id, named), strict=True):
            ids = ",".join(str(r["id"]) for r in members)
            out.append("\t".join([name.replace("-", " "), f"ids {ids}", *(str(s) for s in sheet_paths)]))
    return out


def waiting_chapters(conn: db.Connection, candidate_ids: Sequence[int]) -> dict[int, list[int]]:
    """Return {candidate_id: sorted waiting chapter ids} for all candidate_ids in 1 query."""
    if not candidate_ids:
        return {}
    query = sql.SQL(
        """SELECT cid::bigint, array_agg(DISTINCT w.chapter_id ORDER BY w.chapter_id)
        FROM (SELECT js.chapter_id, js.candidates FROM {}) w
        CROSS JOIN LATERAL jsonb_array_elements_text(w.candidates::jsonb) AS cid
        WHERE cid::bigint = ANY(%s)
        GROUP BY cid::bigint"""
    ).format(candidates.WAITING_SCANS)
    rows = conn.execute(query, (list(candidate_ids),)).fetchall()
    return {int(cid): [int(c) for c in cids] for cid, cids in rows}


def waiting_counts(conn: db.Connection, candidate_ids: Sequence[int]) -> dict[int, int]:
    """Return {candidate_id: waiting chapter count} for all candidate_ids in 1 query."""
    return {cid: len(chapters) for cid, chapters in waiting_chapters(conn, candidate_ids).items()}


def get_open(conn: db.Connection, candidate_id: int, review_id: str | None) -> db.Row:
    """Return the candidate row of candidate_id; Refused unless it is open.

    With a review id, Refused too unless that review listed it and is still open on it; None (a person) takes any. A
    candidate a decision covers is refused naming that decision.
    """
    row = conn.execute("SELECT * FROM junk_candidate WHERE id = %s", (candidate_id,)).fetchone()
    if row is None:
        msg = f"junk candidate {candidate_id} is not open: no such candidate"
        raise Refused(msg)
    if not candidates.is_open(conn, row):
        covering = candidates.covering(store.by_series(conn), row)
        why = "no chapter waits on it" if covering is None else store.covered_text(covering, row["series_key"])
        msg = f"junk candidate {candidate_id} is not open: {why}"
        raise Refused(msg)
    if review_id and (row["review_id"] != review_id or row["review_open"] != 1):
        msg = f"junk candidate {candidate_id} was not listed by this review"
        raise Refused(msg)
    return row


def check_series_in_scope(conn: db.Connection, series: db.Row, label: str, review_id: str | None) -> db.Row:
    """Return series; under a review id, Refused unless that review listed a candidate of it and still holds it open.

    As get_open refuses a candidate the review did not list; outside a review nothing is checked.
    """
    if not review_id:
        return series
    if series["rules_key"] is None:
        msg = f"{label}: this review listed no candidate of its series (no rules key)"
        raise Refused(msg)
    key = store.series_key(series)
    listed = conn.execute(
        "SELECT 1 FROM junk_candidate WHERE review_id = %s AND review_open = 1 AND series_key = %s LIMIT 1",
        (review_id, key),
    ).fetchone()
    if listed is None:
        msg = f"{label}: this review listed no candidate of its series ({key})"
        raise Refused(msg)
    return series


class Override(NamedTuple):
    """A page keep ranking first on an edge page whose frame a frame junk decision matches (A24).

    The frame junk decision's id, the page keep's id, and where: the series key, chapter id and page of a stored page
    scan's edge page; for an agreed keep (a stand-in), its agreeing decisions' ids, else ().
    """

    frame: int
    keep: int
    series_key: str
    chapter: int
    page: int
    agreeing: tuple[int, ...]


def override_text(o: Override) -> str:
    """Return the line naming an overriding page keep, as `junk decide` and `junk row` print it, and how to lift it."""
    where = f"series {o.series_key!r} chapter {o.chapter} page {o.page}, whose frame junk decision {o.frame} matches"
    if not o.agreeing:
        return f"page keep {o.keep} keeps {where}: it ranks first there (junk redecide {o.keep} junk lifts it)"
    ids = ", ".join(map(str, o.agreeing))
    return (
        f"page keeps {ids} of other series agree to keep {where}: the agreed keep ranks first there"
        f" (junk redecide {o.agreeing[0]} junk --series {o.series_key} opts this series out)"
    )


PAGE_SCANS = """SELECT js.chapter_id, js.scan, s.rules_key FROM junk_scan js JOIN series s ON s.id = js.series_id
    WHERE s.rules_key IS NOT NULL AND js.scan::jsonb ->> 'layout' = 'pages' AND js.scan::jsonb ->> 'split' = 'false'"""


def page_keeps_over(conn: db.Connection, frames: Sequence[db.Row]) -> list[Override]:
    """Return the page keeps that keep an edge page of a stored page scan whose frame a frame junk decision matches.

    For each of frames (active frame junk decisions), over its series' stored page scans for a series decision, every
    series' for a global one: an edge page whose frame the decision's key matches and whose page signature a page keep
    decides that ranks before the decision (store.in_lookup_order). By decision, then chapter, then page; 1 read of
    the scans and 1 lookup for all.
    """
    if not frames:
        return []
    keys = {f["series_key"] for f in frames}
    query = PAGE_SCANS
    params: tuple[list[str], ...] = ()
    if store.GLOBAL not in keys:
        query, params = PAGE_SCANS + " AND s.rules_key = ANY(%s)", (sorted(keys),)
    scans = conn.execute(query + " ORDER BY js.chapter_id", params).fetchall()
    if not scans:
        return []
    lookup = store.decisions_of(conn, {r["rules_key"] for r in scans})
    read = [(r, junk_stage.read_scan(r["scan"])) for r in scans]
    return [
        o
        for frame in frames
        for r, sc in read
        if frame["series_key"] in (store.GLOBAL, r["rules_key"])
        for o in _edge_overrides(frame, r, sc, lookup(r["rules_key"]))
    ]


def _edge_overrides(
    frame: db.Row, scan_row: db.Row, sc: chapter_scan.Scan, decisions: store.Decisions
) -> list[Override]:
    """Return the page keeps overriding frame junk decision frame on the edge pages of 1 stored page scan."""
    if sc["layout"] == "strip" or sc["split"] is True:
        return []
    stored = store.parse_key("frame", frame["key"])
    found: list[Override] = []
    for u in sc["edges"]:
        if not (u["frame"] and u["sig"]) or not store.matches(stored, store.parse_key("frame", u["frame"])):
            continue
        page = decisions.decide("page", store.parse_key("page", u["sig"]))
        if page is not None and page["verdict"] == "keep" and store.in_lookup_order([frame, page])[0] is page:
            where = (scan_row["rules_key"], scan_row["chapter_id"], u["page"])
            found.append(Override(frame["id"], page["id"], *where, store.agreeing(page)))
    return found


def overrides_of(conn: db.Connection, written: Sequence[store.Decision]) -> list[Override]:
    """Return the page keeps overriding the frame junk decisions active on the keys of decisions written (A24)."""
    active = [store.active_on(conn, d["series_key"], d["kind"], d["key"]) for d in written if d["kind"] == "frame"]
    return page_keeps_over(conn, [row for row in active if row is not None and row["verdict"] == "junk"])


def decision(row: db.Row, verdict: str, decider: str, at: str) -> store.Decision:
    """Return the decision a verdict on a candidate row writes: its key, kind, source and images, series-scoped."""
    return {
        "series_key": row["series_key"],
        "kind": row["kind"],
        "key": row["key"],
        "verdict": verdict,
        "decider": decider,
        "decided_at": at,
        "source": f"candidate {row['id']}",
        "images": row["folder"],
    }


def _open_all(conn: db.Connection, candidate_ids: Sequence[int], review_id: str | None) -> list[db.Row]:
    """Return the open candidate rows of candidate_ids (get_open each), refusing a candidate named twice."""
    if len(set(candidate_ids)) != len(candidate_ids):
        msg = f"a candidate is named twice: {list(candidate_ids)}"
        raise Refused(msg)
    return [get_open(conn, i, review_id) for i in candidate_ids]


def _record(
    conn: db.Connection, rows: Sequence[db.Row], verdict: str, review_id: str | None, at: str
) -> list[store.Decision]:
    """Record verdict on rows in the caller's transaction: a decision on each key, or the unsure mark.

    A decision on a candidate of a waiting chapter's bundle of more than 1 member (candidates.bundles) carries the
    bundle mark (SPEC "Junk decisions": a marked keep protects no gap). Returns the decisions written ([] for unsure).
    """
    if verdict == "unsure":
        if rows:
            conn.execute("UPDATE junk_candidate SET verdict = 'unsure' WHERE id = ANY(%s)", ([r["id"] for r in rows],))
        return []
    decider = "claude" if review_id else "human"
    bundled = {i for ids in candidates.bundles(conn) for i in ids}
    written: list[store.Decision] = []
    for r in rows:
        d = decision(r, verdict, decider, at)
        d["bundle"] = r["id"] in bundled
        written.append(d)
    store.upsert(conn, written)
    return written


def decide(
    conn: db.Connection, candidate_ids: Sequence[int], verdict: str, review_id: str | None, at: str
) -> list[Override]:
    """Record a verdict on open candidates in 1 transaction, all or none; return the page keeps overriding it.

    By claude under a review id (only candidates that review listed), else a human. junk / keep become series-scoped
    decisions on their keys; unsure marks them (their chapters become needs_human at the next process run).
    """
    if verdict not in VERDICTS:
        msg = f"verdict must be one of {VERDICTS}, got {verdict!r}"
        raise Refused(msg)
    with db.transaction(conn):
        rows = _open_all(conn, candidate_ids, review_id)
        written = _record(conn, rows, verdict, review_id, at)
    return overrides_of(conn, written)


def parse_batch_item(token: str) -> tuple[int, str]:
    """Parse 1 `ID:VERDICT` token for `junk decide --batch`; Refused on bad syntax or verdict."""
    id_s, sep, verdict = token.partition(":")
    if not (sep and id_s.isdecimal() and verdict in VERDICTS):
        msg = f"bad --batch item {token!r}: expected ID:VERDICT with verdict in {VERDICTS}"
        raise Refused(msg)
    return int(id_s), verdict


def _check_batch_conflicts(
    rows: Sequence[db.Row], items: Sequence[tuple[int, str]], new_rows: Sequence[db.Row]
) -> None:
    """Refuse when any candidate in a batch is covered by a different verdict written for the same series."""
    lookups: dict[tuple[str, str], store.Decisions | None] = {}
    for row, (_, verdict) in zip(rows, items, strict=True):
        key = (row["series_key"], verdict)
        if key not in lookups:
            other_rows = [nr for nr in new_rows if nr["series_key"] == row["series_key"] and nr["verdict"] != verdict]
            lookups[key] = (
                store.Decisions.of_rows(store.index_of(other_rows), row["series_key"], []) if other_rows else None
            )
        decisions = lookups[key]
        if decisions is None:
            continue
        if (cov := candidates.covering(lambda _k, d=decisions: d, row)) is not None:
            msg = (
                f"junk candidate {row['id']} conflicts with another verdict in this batch:"
                f" {store.covered_text(cov, row['series_key'])}"
            )
            raise Refused(msg)


def decide_batch(
    conn: db.Connection, items: Sequence[tuple[int, str]], review_id: str | None, at: str
) -> list[Override]:
    """Record mixed verdicts `(candidate_id, verdict)` in 1 atomic transaction, all or none; return frame overrides."""
    if not items:
        msg = "--batch requires at least 1 ID:VERDICT pair"
        raise Refused(msg)
    for _, verdict in items:
        if verdict not in VERDICTS:
            msg = f"verdict must be one of {VERDICTS}, got {verdict!r}"
            raise Refused(msg)
    with db.transaction(conn):
        rows = _open_all(conn, [cid for cid, _ in items], review_id)
        by_verdict: dict[str, list[db.Row]] = {v: [] for v in VERDICTS}
        for row, (_, verdict) in zip(rows, items, strict=True):
            by_verdict[verdict].append(row)
        series_keys = sorted({r["series_key"] for r in rows})
        before_ids = {
            int(r[0])
            for r in conn.execute(
                sql.SQL("SELECT id FROM junk_decision WHERE series_key = ANY(%s) AND {}").format(store.ACTIVE),
                (series_keys,),
            ).fetchall()
        }
        written: list[store.Decision] = []
        for verdict in VERDICTS:
            group = by_verdict[verdict]
            if group:
                written.extend(_record(conn, group, verdict, review_id, at))
        new_rows = [
            r
            for r in conn.execute(
                sql.SQL("SELECT * FROM junk_decision WHERE series_key = ANY(%s) AND {}").format(store.ACTIVE),
                (series_keys,),
            ).fetchall()
            if r["id"] not in before_ids
        ]
        _check_batch_conflicts(rows, items, new_rows)
    return overrides_of(conn, written)


def decide_junk_keeping_rest(
    conn: db.Connection, candidate_ids: Sequence[int], review_id: str | None, at: str
) -> tuple[list[db.Row], list[Override]]:
    """Record junk on candidates of 1 series and keep the rest of it the review listed, in 1 transaction (--keep-rest).

    Only inside a review. After the junk rows are written, every other candidate of that series the review listed that
    is still open (a candidate the new rows cover is not) and not unsure is kept. Returns the kept rows and the page
    keeps overriding the junk, read once both are written (a page keep it writes counts).
    """
    if not review_id:
        msg = "--keep-rest is for a review: a person names every candidate"
        raise Refused(msg)
    with db.transaction(conn):
        rows = _open_all(conn, candidate_ids, review_id)
        series = {r["series_key"] for r in rows}
        if len(series) != 1:
            msg = f"--keep-rest takes candidates of 1 series, got {sorted(series)}"
            raise Refused(msg)
        junk = _record(conn, rows, "junk", review_id, at)
        rest = conn.execute(
            """SELECT * FROM junk_candidate WHERE review_id = %s AND review_open = 1 AND series_key = %s
            AND verdict IS NULL AND NOT (id = ANY(%s)) ORDER BY id""",
            (review_id, series.pop(), list(candidate_ids)),
        ).fetchall()
        lookup = store.by_series(conn)  # read after the junk rows: a candidate they cover is not kept
        active = candidates.waited_on(conn)
        kept = [r for r in rest if r["id"] in active and candidates.covering(lookup, r) is None]
        _record(conn, kept, "keep", review_id, at)
    return kept, overrides_of(conn, junk)
