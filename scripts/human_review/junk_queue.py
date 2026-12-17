"""The review tool's Queue tab (plan queue-review, Plan D; SPEC "Junk decisions", decision commands).

The open junk candidates (candidates.open_rows, in its order) with their state, bundle, waiting chapters and stored ML
prediction, and the junk-stage chapters held for a person, read live in 1 snapshot. A person decides candidates Junk or
Keep as `junk decide` does (review.decide, review.decide_batch for mixed verdicts; decider human; all or none). Then,
in a transaction of its own, the chapters the decision frees are made ready again (workflow.ready_junk): those listing
a decided candidate, held for candidates (last_error starts stages/junk.HELD_CANDIDATE) and listing no held candidate
still open. Then the rows written are tagged reviewed (D3) in a 3rd transaction. A readying or tagging failure leaves
the decision written and is reported.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypedDict

from manga_pipeline import config, db, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import candidates, review, store
from manga_pipeline.stages import junk as junk_stage
from scripts.human_review import reviewed

VERDICTS = ("junk", "keep")  # a person's verdicts here: unsure is not offered
SPANS_KINDS = ("block", "probe")  # the kinds `junk cut --spans ID` draws
type State = Literal["held", "offered", "review", "queued"]

# The junk-stage chapters held for a person, with the candidates their scans list.
HELD = """SELECT c.id, c.identity, c.stage, c.published_file_id, c.staged_path, c.last_error, s.name,
        ARRAY(SELECT jsonb_array_elements_text(coalesce(js.candidates, '[]')::jsonb)::bigint) AS listed
    FROM chapter c JOIN series s ON s.id = c.series_id LEFT JOIN junk_scan js ON js.chapter_id = c.id
    WHERE c.stage = 'junk' AND c.status = 'needs_human' ORDER BY c.id"""
ML = """SELECT k.id, p.prob, p.verdict, p.outcome FROM junk_candidate k JOIN junk_ml_prediction p
    ON p.series_key = k.series_key AND p.kind = k.kind AND md5(p.key) = md5(k.key) AND p.model_id = %s
    WHERE k.id = ANY(%s)"""
# The active human decisions on the units of candidates (D3: the rows a decision wrote, found by unit).
WRITTEN = sql.SQL(
    "SELECT id FROM junk_decision WHERE decider = 'human' AND {} AND (series_key, kind, md5(key)) IN"
    " (SELECT series_key, kind, md5(key) FROM junk_candidate WHERE id = ANY(%s))"
).format(store.ACTIVE)


class Ml(TypedDict):
    """A candidate's stored prediction for junk.ml_model (junk_ml_prediction)."""

    prob: float
    verdict: str
    outcome: str


class Card(TypedDict):
    """1 open candidate as the tab shows it."""

    id: int
    series_key: str
    series: str
    kind: str
    reason: str
    reviews: int
    unsure: bool
    state: State
    chapters: list[int]
    bundle: list[int]
    ml: Ml | None
    spans: str | None
    created_at: str


class HeldChapter(TypedDict):
    """1 junk-stage needs_human chapter: its line and fix (workflow.human_line), its hold and open candidates.

    ready: held for candidates and none it lists still open: the view's Ready button (plan queue-review's display
    rule; the button runs freed's rule, which only needs no held one open).
    """

    id: int
    what: str
    fix: str
    candidate_hold: bool
    open: list[int]
    ready: bool


class Listing(TypedDict):
    """The tab's list."""

    items: list[Card]
    chapters: list[HeldChapter]
    review_limit: int


class Outcome(TypedDict):
    """What a decision did: the candidates decided, the page keeps overriding it, the chapters readied, the failures."""

    decided: list[int]
    overrides: list[str]
    ready: list[int]
    ready_error: str | None
    warning: str | None


def state_of(row: db.Row, limit: int) -> State:
    """Return a candidate's state: held (unsure or stuck), offered, in Claude's open review, else queued."""
    if row["verdict"] == "unsure" or candidates.stuck(row, limit):
        return "held"
    if row["offered"]:
        return "offered"
    return "review" if row["review_open"] == 1 else "queued"


def listing(cfg: config.Config, conn: db.Connection) -> Listing:
    """Return the open candidates in open_rows order and the junk-stage needs_human chapters, in conn's snapshot."""
    limit = cfg["junk"]["review_limit"]
    rows = candidates.open_rows(conn)
    ids = [int(r["id"]) for r in rows]
    waiting = review.waiting_chapters(conn, ids)
    bundles = candidates.bundles(conn)
    names = dict(conn.execute("SELECT rules_key, name FROM series WHERE rules_key IS NOT NULL").fetchall())
    model = cfg["junk"]["ml_model"].strip()
    ml: dict[int, Ml] = {}
    if model:
        ml = {
            r["id"]: {"prob": r["prob"], "verdict": r["verdict"], "outcome": r["outcome"]}
            for r in conn.execute(ML, (model, ids))
        }
    states: dict[int, State] = {int(r["id"]): state_of(r, limit) for r in rows}
    items = [
        Card(
            id=r["id"],
            series_key=r["series_key"],
            series=names.get(r["series_key"], r["series_key"]),
            kind=r["kind"],
            reason=r["reason"],
            reviews=r["reviews"],
            unsure=r["verdict"] == "unsure",
            state=states[r["id"]],
            chapters=waiting.get(r["id"], []),
            bundle=sorted({i for b in bundles if r["id"] in b for i in b}),
            ml=ml.get(r["id"]),
            spans=f"junk cut --spans {r['id']}" if r["kind"] in SPANS_KINDS else None,
            created_at=r["created_at"],
        )
        for r in rows
    ]
    chapters: list[HeldChapter] = []
    for c in conn.execute(HELD).fetchall():
        what, fix = workflow.human_line("chapter", c, c["last_error"] or "")
        hold = (c["last_error"] or "").startswith(junk_stage.HELD_CANDIDATE)
        listed_open = [i for i in c["listed"] if i in states] if hold else []
        chapters.append(
            {
                "id": c["id"],
                "what": what,
                "fix": fix,
                "candidate_hold": hold,
                "open": listed_open,
                "ready": hold and not listed_open,
            }
        )
    return {"items": items, "chapters": chapters, "review_limit": limit}


def freed(conn: db.Connection, chapter_ids: Sequence[int], limit: int) -> list[int]:
    """Return the chapters among chapter_ids a decision frees, judged now in the caller's transaction (D2).

    A junk-stage needs_human chapter held for candidates (last_error starts HELD_CANDIDATE) none of whose listed
    candidates is held (unsure or stuck) and still open. A chapter held for anything else is never freed.
    """
    db.require_transaction(conn, "freed")
    rows = conn.execute(
        """SELECT c.id, ARRAY(SELECT jsonb_array_elements_text(coalesce(js.candidates, '[]')::jsonb)::bigint) AS listed
        FROM chapter c LEFT JOIN junk_scan js ON js.chapter_id = c.id
        WHERE c.id = ANY(%s) AND c.stage = 'junk' AND c.status = 'needs_human' AND starts_with(c.last_error, %s)
        ORDER BY c.id""",
        (list(chapter_ids), junk_stage.HELD_CANDIDATE),
    ).fetchall()
    listed = {i for r in rows for i in r["listed"]}
    held = [
        k
        for k in conn.execute("SELECT * FROM junk_candidate WHERE id = ANY(%s)", (sorted(listed),)).fetchall()
        if k["verdict"] == "unsure" or candidates.stuck(k, limit)
    ]
    lookup = store.by_series(conn) if held else None
    still = {k["id"] for k in held if lookup is not None and candidates.is_open(conn, k, lookup)}
    return [r["id"] for r in rows if not still & set(r["listed"])]


def decide(cfg: config.Config, conn: db.Connection, items: Sequence[tuple[int, str]]) -> Outcome:
    """Decide candidates as a person, all or none; then ready the freed chapters and tag the rows written reviewed.

    1 verdict goes through review.decide, mixed ones through review.decide_batch. errors.Refused (nothing written) as
    they refuse it; ValueError for a verdict other than junk or keep, or no items.
    """
    if not items or any(v not in VERDICTS for _, v in items):
        msg = f"items: [candidate id, verdict] pairs, verdict one of {VERDICTS}"
        raise ValueError(msg)
    ids = [cid for cid, _ in items]
    at = db.now(conn)
    verdicts = {v for _, v in items}
    if len(verdicts) == 1:
        overrides = review.decide(conn, ids, verdicts.pop(), None, at)
    else:
        overrides = review.decide_batch(conn, list(items), None, at)
    out: Outcome = {
        "decided": ids,
        "overrides": [review.override_text(o) for o in overrides],
        "ready": [],
        "ready_error": None,
        "warning": None,
    }
    try:  # the decision is committed: what follows only reports its failure
        with db.transaction(conn):
            listers = sorted({c for chapters in review.waiting_chapters(conn, ids).values() for c in chapters})
            out["ready"] = workflow.ready_junk(conn, freed(conn, listers, cfg["junk"]["review_limit"]))
    except db.Error as e:
        out["ready_error"] = f"{type(e).__name__}: {e}"
    try:
        with db.transaction(conn):
            reviewed.set_reviewed(conn, [r["id"] for r in conn.execute(WRITTEN, (ids,))], on=True)
    except (ValueError, db.Error) as e:
        out["warning"] = f"the decisions are not tagged reviewed: {e}"
    return out


def ready(cfg: config.Config, conn: db.Connection, chapter_id: int) -> list[int]:
    """Make 1 candidate-held chapter ready again when it is freed (the needs_human view's Ready); Refused when not."""
    with db.transaction(conn):
        if chapter_id not in freed(conn, [chapter_id], cfg["junk"]["review_limit"]):
            msg = (
                f"chapter {chapter_id} is not freed: not needs_human at junk for its candidates, or a held candidate it"
                " lists is still open"
            )
            raise workflow.Refused(msg)
        return workflow.ready_junk(conn, [chapter_id])


def image(cfg: config.Config, conn: db.Connection, candidate_id: int, which: str) -> Path | None:
    """Return a candidate's unit or context image from its row's folder; None for no such candidate or file."""
    row = conn.execute("SELECT folder FROM junk_candidate WHERE id = %s", (candidate_id,)).fetchone()
    path = None if row is None else candidates.folder(cfg, row["folder"]) / f"{which}.png"
    return path if path is not None and path.is_file() else None
