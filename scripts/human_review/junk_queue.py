"""The review tool's Queue tab (SPEC "Junk decisions", decision commands).

Lists open `question` rows (`question_store.open_rows`) with their state, waiting chapters, and the junk-stage
`needs_human` chapters. A person decides questions as `content`, `junk`, or `contains junk` (with optional `subject`
and `origin`) via `review.decide` / `review.decide_batch` (`determiner='human'`; all or none; `supersede=True`).
Then, in a transaction of its own, freed chapters are made ready again (`workflow.ready_junk`), and the written
decisions are tagged `reviewed`.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypedDict

from manga_pipeline import config, db, workflow
from manga_pipeline.junk import decision_store, question_store, review, runner
from scripts.human_review import reviewed

VERDICTS = decision_store.NATURES  # ("content", "junk", "contains junk")
HELD_QUESTION = "junk question "
HELD_OFFER = runner.OFFER_HOLD_PREFIX
HELD_OFFER_SUFFIX = runner.OFFER_HOLD_SUFFIX
type State = Literal["held", "offered", "review", "queued"]


def is_question_hold(last_error: str | None) -> bool:
    """Return True when `last_error` is a junk-question hold or the hold of an offer a decision calls `content`."""
    if not last_error:
        return False
    return last_error.startswith(HELD_QUESTION) or (
        last_error.startswith(HELD_OFFER) and last_error.endswith(HELD_OFFER_SUFFIX)
    )


HELD = """SELECT c.id, c.identity, c.stage, c.published_file_id, c.staged_path, c.last_error, s.name,
        ARRAY(SELECT jsonb_array_elements_text(coalesce(sn.questions, '[]')::jsonb)::bigint) AS listed
    FROM chapter c JOIN series s ON s.id = c.series_id LEFT JOIN scan sn ON sn.chapter_id = c.id
    WHERE c.stage = 'junk' AND c.status = 'needs_human' ORDER BY c.id"""
ML = """SELECT q.id, p.prob, p.nature, p.outcome
    FROM question q
    JOIN ml_prediction p ON p.series_key = q.series_key
        AND p.key_kind = q.key_kind
        AND md5(p.key_value) = md5(q.key_value)
        AND p.key_value = q.key_value
        AND p.model_id = %s
    WHERE q.id = ANY(%s)"""


class Ml(TypedDict):
    """A question's stored prediction for `junk.ml_model` (`ml_prediction`)."""

    prob: float
    verdict: str
    outcome: str


class Card(TypedDict):
    """1 open question as the Queue tab shows it."""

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
    seams: str | None
    created_at: str


class HeldChapter(TypedDict):
    """1 junk-stage `needs_human` chapter: its line, fix, question hold, and open questions."""

    id: int
    what: str
    fix: str
    candidate_hold: bool
    open: list[int]
    ready: bool


class Listing(TypedDict):
    """The Queue tab's list."""

    items: list[Card]
    chapters: list[HeldChapter]
    review_limit: int
    subjects: list[str]
    origins: list[str]
    tags: list[str]


class Outcome(TypedDict):
    """What a Queue decision did."""

    decided: list[int]
    decision_ids: list[int]
    ready: list[int]
    ready_error: str | None
    warning: str | None


def state_of(row: question_store.QuestionRow, limit: int) -> State:
    """Return a question's state: `held` (unsure or stuck), `offered`, `review`, or `queued`."""
    if row.unsure or row.reviews >= limit:
        return "held"
    if row.offered:
        return "offered"
    return "review" if row.review_open == 1 else "queued"


def listing(cfg: config.Config, conn: db.Connection) -> Listing:
    """Return open questions and junk-stage `needs_human` chapters in `conn`'s snapshot."""
    limit = int(cfg["junk"]["review_limit"])
    rows = question_store.open_rows(conn)
    ids = [r.id for r in rows]
    waiting = question_store.waiting_chapters(conn, ids)
    names = dict(conn.execute("SELECT rules_key, name FROM series WHERE rules_key IS NOT NULL").fetchall())
    created = (
        {int(r[0]): str(r[1]) for r in conn.execute("SELECT id, created_at FROM question WHERE id = ANY(%s)", (ids,))}
        if ids
        else {}
    )
    model = cfg["junk"]["ml_model"].strip()
    ml: dict[int, Ml] = {}
    if model and ids:
        ml = {
            int(r["id"]): {"prob": float(r["prob"]), "verdict": str(r["nature"]), "outcome": str(r["outcome"])}
            for r in conn.execute(ML, (model, ids))
        }
    states: dict[int, State] = {r.id: state_of(r, limit) for r in rows}
    items = [
        Card(
            id=r.id,
            series_key=r.series_key,
            series=names.get(r.series_key, r.series_key),
            kind=r.meta.unit_kind,
            reason="; ".join(r.reasons),
            reviews=r.reviews,
            unsure=r.unsure,
            state=states[r.id],
            chapters=waiting.get(r.id, []),
            bundle=[],
            ml=ml.get(r.id),
            seams=f"junk seams {r.id}",
            created_at=created.get(r.id, ""),
        )
        for r in rows
    ]
    chapters: list[HeldChapter] = []
    for c in conn.execute(HELD).fetchall():
        what, fix = workflow.human_line("chapter", c, c["last_error"] or "")
        hold = is_question_hold(c["last_error"])
        listed_open = [int(i) for i in c["listed"] if int(i) in states] if hold else []
        listed_held = [i for i in listed_open if states[i] == "held"]
        chapters.append(
            {
                "id": int(c["id"]),
                "what": what,
                "fix": fix,
                "candidate_hold": hold,
                "open": listed_open,
                "ready": hold and not listed_held,
            }
        )
    return {
        "items": items,
        "chapters": chapters,
        "review_limit": limit,
        "subjects": list(decision_store.SUBJECTS),
        "origins": list(decision_store.ORIGINS),
        "tags": list(decision_store.FEEDBACK_TAGS),
    }


def freed(conn: db.Connection, chapter_ids: Sequence[int], limit: int) -> list[int]:
    """Return chapters among `chapter_ids` held for questions none of whose listed questions is held and open."""
    db.require_transaction(conn, "freed")
    if not chapter_ids:
        return []
    rows = [
        r
        for r in conn.execute(
            """SELECT c.id, c.last_error,
                ARRAY(SELECT jsonb_array_elements_text(coalesce(sn.questions, '[]')::jsonb)::bigint) AS listed
            FROM chapter c LEFT JOIN scan sn ON sn.chapter_id = c.id
            WHERE c.id = ANY(%s) AND c.stage = 'junk' AND c.status = 'needs_human'
            ORDER BY c.id""",
            (list(chapter_ids),),
        ).fetchall()
        if is_question_hold(r["last_error"])
    ]
    listed = sorted({int(i) for r in rows for i in r["listed"]})
    if not listed:
        return [int(r["id"]) for r in rows]
    q_rows = question_store.open_by_ids(conn, listed)
    held = [q for q in q_rows if q.unsure or q.reviews >= limit]
    still: set[int] = set()
    if held:
        idx = decision_store.index(conn)
        offer_states = question_store.active_d18_offers(conn, [q.id for q in held if q.offered and q.unsure])
        for q in held:
            dec = decision_store.Decisions.of_index(idx, q.series_key)
            if question_store.is_open(q, dec, offer_state=offer_states.get(q.id)):
                still.add(q.id)
    return [int(r["id"]) for r in rows if not (still & {int(i) for i in r["listed"]})]


def decide(
    cfg: config.Config,
    conn: db.Connection,
    items: Sequence[tuple[int, str] | review.BatchItem],
) -> Outcome:
    """Decide questions as a person, all or none; then ready freed chapters and tag written decisions `reviewed`."""
    parsed: list[review.BatchItem] = []
    for it in items:
        if isinstance(it, review.BatchItem):
            norm = review.normalize_verdict(it.verdict)
            if norm not in VERDICTS:
                msg = f"items: nature must be one of {VERDICTS}, got {it.verdict!r}"
                raise ValueError(msg)
            parsed.append(it._replace(verdict=norm))
        else:
            qid, raw_v = it
            norm = review.normalize_verdict(raw_v)
            if norm not in VERDICTS:
                msg = f"items: nature must be one of {VERDICTS}, got {raw_v!r}"
                raise ValueError(msg)
            parsed.append(review.BatchItem(int(qid), norm))
    if not parsed:
        msg = f"items: non-empty list of [question id, nature] pairs, nature one of {VERDICTS}"
        raise ValueError(msg)
    ids = [p.question_id for p in parsed]
    at = db.now(conn)
    single_key = {(p.verdict, p.subject, p.origin) for p in parsed}
    only = next(iter(single_key)) if len(single_key) == 1 else None
    if only is not None and only[1] is None and only[2] is None and not any(p.tags for p in parsed):
        decision_ids = review.decide(conn, ids, only[0], None, at)
    else:
        decision_ids = review.decide_batch(conn, parsed, None, at)
    out: Outcome = {
        "decided": ids,
        "decision_ids": decision_ids,
        "ready": [],
        "ready_error": None,
        "warning": None,
    }
    try:
        with db.transaction(conn):
            listers = sorted({c for chs in question_store.waiting_chapters(conn, ids).values() for c in chs})
            out["ready"] = workflow.ready_junk(conn, freed(conn, listers, int(cfg["junk"]["review_limit"])))
    except db.Error as e:
        out["ready_error"] = f"{type(e).__name__}: {e}"
    if decision_ids:
        try:
            with db.transaction(conn):
                reviewed.set_reviewed(conn, decision_ids, on=True)
        except (ValueError, db.Error) as e:
            out["warning"] = f"the decisions are not tagged reviewed: {e}"
    return out


def ready(cfg: config.Config, conn: db.Connection, chapter_id: int) -> list[int]:
    """Make 1 question-held chapter ready again when freed; `Refused` when not."""
    with db.transaction(conn):
        if chapter_id not in freed(conn, [chapter_id], int(cfg["junk"]["review_limit"])):
            msg = (
                f"chapter {chapter_id} is not freed: not needs_human at junk for its questions, or a held question it"
                " lists is still open"
            )
            raise workflow.Refused(msg)
        return workflow.ready_junk(conn, [chapter_id])


def image(cfg: config.Config, conn: db.Connection, question_id: int, which: str) -> Path | None:
    """Return a question's `unit` or `context` image path; None for no such question or file."""
    row = conn.execute("SELECT folder FROM question WHERE id = %s", (question_id,)).fetchone()
    path = None if row is None else question_store.folder(cfg, str(row["folder"])) / f"{which}.png"
    return path if path is not None and path.is_file() else None
