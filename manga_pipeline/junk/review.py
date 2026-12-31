"""The junk commands a person uses (`junk list`, `junk show`, `junk decide`), and `junk decide` when Claude runs it.

SPEC "Junk decisions", review; "CLI". No lock; 1 short transaction each. `junk review` (the command that starts Claude,
allowing only `junk decide` and `junk inspect`) is review_run. Operates on the `question`, `offer`, `decision`,
`decision_key`, and `act` tables.
"""

from collections.abc import Container, Sequence
from typing import Literal, NamedTuple

from manga_pipeline import config, db, images
from manga_pipeline.errors import Refused
from manga_pipeline.junk import decision_store, groups, question_store, reach

REVIEW_ID_VARIABLE = "MANGA_JUNK_REVIEW_ID"  # set by junk review in Claude's environment
NATURES = decision_store.NATURES
VERDICTS = (*NATURES, "unsure")
_BATCH_MIN = 2
_BATCH_SUBJ_LEN = 3
_BATCH_MAX = 4


class DecideLabels(NamedTuple):
    """Optional `subject`, `origin`, and `tags` attached to a decision write."""

    subject: str | None = None
    origin: str | None = None
    tags: tuple[str, ...] = ()


NO_LABELS = DecideLabels()


class _RecordOpts(NamedTuple):
    at: str
    # Pre-write snapshot so `overrode_agreement` is order-independent within a batch.
    pre_index: decision_store.Index
    labels: DecideLabels = NO_LABELS
    act_id: int | None = None
    reach_queue: list[tuple[int, tuple[decision_store.KeySpec, ...]]] | None = None


class BatchItem(NamedTuple):
    """1 parsed `ID:NATURE[:SUBJECT[:ORIGIN]]` entry for `junk decide --batch` (with optional feedback tags)."""

    question_id: int
    verdict: str
    subject: str | None = None
    origin: str | None = None
    tags: tuple[str, ...] = ()


def normalize_verdict(raw: str) -> str:
    """Normalize `contains-junk` CLI alias to `'contains junk'`; validate against `VERDICTS`."""
    verdict = "contains junk" if raw == "contains-junk" else raw
    if verdict not in VERDICTS:
        msg = f"verdict must be one of {(*NATURES, 'contains-junk', 'unsure')}, got {raw!r}"
        raise Refused(msg)
    return verdict


def _validate_labels(
    verdict: str,
    subject: str | None,
    origin: str | None,
    tags: Sequence[str] = (),
) -> None:
    if verdict == "unsure" and (subject is not None or origin is not None):
        msg = "unsure writes no decision and forbids --subject / --origin"
        raise Refused(msg)
    if verdict == "unsure" and tags:
        msg = "unsure writes no decision and forbids tags"
        raise Refused(msg)
    if subject is not None and subject not in decision_store.SUBJECTS:
        msg = f"subject must be one of {decision_store.SUBJECTS}, got {subject!r}"
        raise Refused(msg)
    if origin is not None and origin not in decision_store.ORIGINS:
        msg = f"origin must be one of {decision_store.ORIGINS}, got {origin!r}"
        raise Refused(msg)
    unknown = [t for t in tags if t not in decision_store.FEEDBACK_TAGS]
    if unknown:
        msg = f"tags must be a subset of {decision_store.FEEDBACK_TAGS}, got {unknown!r}"
        raise Refused(msg)


def reviewable(conn: db.Connection, cfg: config.Config) -> list[question_store.QuestionRow]:
    """Return open questions a Claude review may show: not unsure, under `review_limit`, and not offered."""
    limit = int(cfg["junk"]["review_limit"])
    return [r for r in question_store.open_rows(conn) if not r.unsure and r.reviews < limit and not r.offered]


def listable(conn: db.Connection, cfg: config.Config) -> list[question_store.QuestionRow]:
    """Return open questions Claude may be shown, a series at a time, at most `junk.review_batch`.

    A series that fits the room left is taken whole; one larger than the whole batch is cut to the batch when nothing
    is listed yet; one that does not fit waits for a later review.
    """
    batch = int(cfg["junk"]["review_batch"])
    by_series: dict[str, list[question_store.QuestionRow]] = {}
    for r in reviewable(conn, cfg):
        by_series.setdefault(r.series_key, []).append(r)
    out: list[question_store.QuestionRow] = []
    for rows in by_series.values():
        room = batch - len(out)
        if room <= 0:
            break
        if len(rows) <= room:
            out.extend(rows)
        elif len(rows) > batch:
            out.extend(rows[:room])
            break
    return out


def listing(
    conn: db.Connection,
    cfg: config.Config,
    review_id: str | None = None,
    *,
    everything: bool = False,
    unsure: bool = False,
) -> list[question_store.QuestionRow]:
    """Return the questions `junk list` prints: listable, every open (`everything`), or open unsure (`unsure`).

    With a review id, each listed question records it (counted once when that review ends), and a review lists once:
    a later list under its id returns what it listed that is still open and not unsure.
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
            return question_store.open_rows(conn)
        if unsure:
            return [r for r in question_store.open_rows(conn) if r.unsure]
        return listable(conn, cfg)
    with db.transaction(conn):  # read and mark together: cleanup cannot delete a question in between
        shown = {
            int(r[0])
            for r in conn.execute("SELECT id FROM question WHERE review_id = %s AND review_open = 1", (review_id,))
        }
        if shown:
            return [r for r in question_store.open_rows(conn) if r.id in shown and not r.unsure]
        if conn.execute(
            "SELECT 1 FROM question WHERE review_id = %s AND review_open = 0 LIMIT 1", (review_id,)
        ).fetchone():
            msg = "this review has ended"
            raise Refused(msg)
        rows = listable(conn, cfg)
        if rows:
            question_store.mark_review_open(conn, review_id, [r.id for r in rows])
    return rows


def format_listing(
    cfg: config.Config,
    conn: db.Connection,
    rows: Sequence[question_store.QuestionRow],
    review_id: str | None,
    *,
    mode: Literal["default", "all", "unsure"] = "default",
) -> list[str]:
    """Format `junk list` lines for `rows` and, under a review id, write near-group sheets."""
    near = groups.near_groups(rows) if review_id else []
    labels: dict[int, list[str]] = {}
    for n, members in enumerate(near, 1):
        for r in members:
            labels.setdefault(r.id, []).append(f"group {n}")
    qids = [r.id for r in rows]
    held_by = question_store.waiting_chapters(conn, qids) if mode == "unsure" else {}
    counts = (
        {qid: len(ch) for qid, ch in held_by.items()} if mode == "unsure" else question_store.waiting_counts(conn, qids)
    )
    out: list[str] = []
    for r in rows:
        dest = question_store.folder(cfg, r.folder)
        fields: list[str] = [str(r.id), r.series_key, r.meta.unit_kind, f"chapters {counts.get(r.id, 0)}"]
        if mode == "all":
            fields += [f"reviews {r.reviews}", f"unsure {'yes' if r.unsure else '-'}"]
        elif mode == "unsure":
            fields.append(f"held {','.join(map(str, held_by.get(r.id, ()))) or '-'}")
        fields += labels.get(r.id, [])
        out.append("\t".join([*fields, str(dest / "unit.png"), str(dest / "context.png")]))
    if review_id and near:
        named: list[tuple[str, Sequence[question_store.QuestionRow], str]] = [
            (f"group-{n}", g, "unit.png") for n, g in enumerate(near, 1)
        ]
        for (name, _, _), (members, sheet_paths) in zip(named, groups.write_sheets(cfg, review_id, named), strict=True):
            ids = ",".join(str(r.id) for r in members)
            out.append("\t".join([name.replace("-", " "), f"ids {ids}", *(str(s) for s in sheet_paths)]))
    return out


def _covered_reason(row: question_store.QuestionRow, decisions: decision_store.Decisions) -> str:
    if row.closed_at is not None:
        return f"closed at {row.closed_at}"
    if (hit := question_store.question_match(decisions, row)) is not None:
        return f"decided by decision {hit.row.id} ({hit.row.nature})"
    return "no chapter waits on it"


def _open_state(
    row: question_store.QuestionRow,
    review_id: str | None,
    *,
    waited: set[int],
    idx: decision_store.Index,
    offer_state: question_store.ActiveOfferState | None,
) -> str | None:
    """Return the closed/covered reason when `row` is not open, `None` when open; `Refused` when unlisted."""
    if review_id and (row.review_id != review_id or row.review_open != 1):
        msg = f"junk question {row.id} was not listed by this review"
        raise Refused(msg)
    decisions = decision_store.Decisions.of_index(idx, row.series_key)
    if row.id not in waited or not question_store.is_open(row, decisions, offer_state=offer_state):
        return _covered_reason(row, decisions)
    return None


def _get_open(
    conn: db.Connection,
    question_id: int,
    review_id: str | None,
    *,
    waited: set[int],
    idx: decision_store.Index,
) -> question_store.QuestionRow:
    """Return the `QuestionRow` of `question_id` using preloaded `waited` and `idx`."""
    found = question_store.open_by_ids(conn, [question_id])
    if not found:
        msg = f"junk question {question_id} is not open: no such question"
        raise Refused(msg)
    row = found[0]
    offer_state = question_store.active_d18_offers(conn, [row.id]).get(row.id) if row.offered and row.unsure else None
    reason = _open_state(row, review_id, waited=waited, idx=idx, offer_state=offer_state)
    if reason is not None:
        msg = f"junk question {question_id} is not open: {reason}"
        raise Refused(msg)
    return row


def get_open(
    conn: db.Connection,
    question_id: int,
    review_id: str | None,
    *,
    waited: set[int] | None = None,
    idx: decision_store.Index | None = None,
) -> question_store.QuestionRow:
    """Return the `QuestionRow` of `question_id`; `Refused` unless it is open (and listed by `review_id` if given)."""
    return _get_open(
        conn,
        question_id,
        review_id,
        waited=question_store.waited_on(conn) if waited is None else waited,
        idx=decision_store.index(conn) if idx is None else idx,
    )


def check_series_in_scope(conn: db.Connection, series: db.Row, label: str, review_id: str | None) -> db.Row:
    """Return `series`; under a review id, `Refused` unless that review holds an open question of that series."""
    if not review_id:
        return series
    if series["rules_key"] is None:
        msg = f"{label}: this review listed no question of its series (no rules key)"
        raise Refused(msg)
    key = decision_store.series_key(series)
    listed = conn.execute(
        "SELECT 1 FROM question WHERE review_id = %s AND review_open = 1 AND series_key = %s LIMIT 1",
        (review_id, key),
    ).fetchone()
    if listed is None:
        msg = f"{label}: this review listed no question of its series ({key})"
        raise Refused(msg)
    return series


def _lookup_unit_keys(row: question_store.QuestionRow) -> tuple[decision_store.KeySpec, ...]:
    """Return all non-wording keys for `row`: primary key, extra signature/template keys, and spot reps."""
    out: list[decision_store.KeySpec] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, value: str) -> None:
        if kind == "wording":
            return
        pair = (kind, value)
        if pair not in seen:
            seen.add(pair)
            out.append(decision_store.KeySpec(kind, value))

    add(row.key_kind, row.key_value)
    if row.key_kind == "template" and row.meta.found_by == "spot":
        for rep in row.meta.spot_reps:
            add("template", rep)
    for ek in row.meta.extra_keys:
        if ek.key_kind != "wording":
            add(ek.key_kind, ek.key_value)
    return tuple(out)


def _sole_block_keys(
    decisions: decision_store.Decisions, row: question_store.QuestionRow, nature: str
) -> list[decision_store.KeySpec]:
    """Return the signatures of a leaf question's sole block that a decision, near ones too, makes `nature`."""
    return [
        ek
        for ek in row.meta.extra_keys
        if ek.key_kind == "signature"
        and (hit := decisions.decide_unit("block", sig=images.sig_from_str(ek.key_value))) is not None
        and hit.row.nature == nature
    ]


def _keys_for(row: question_store.QuestionRow, nature: str) -> tuple[decision_store.KeySpec, ...]:
    """Return the key specs for writing `row` as `nature`, stripping wording on `contains junk`."""
    keys: list[decision_store.KeySpec] = list(_lookup_unit_keys(row))
    if nature == "contains junk":
        return tuple(keys)
    seen_wording = False
    for ek in row.meta.extra_keys:
        if ek.key_kind == "wording" and not seen_wording:
            keys.append(ek)
            seen_wording = True
    return tuple(keys)


def split_open(
    conn: db.Connection,
    question_ids: Sequence[int],
    review_id: str | None = None,
) -> tuple[list[question_store.QuestionRow], dict[int, str], decision_store.Index]:
    """Split `question_ids` into `(open_rows, refused_by_id, index)` using 1 preload of `waited_on` and `index`.

    Raises `Refused` when `question_ids` names a question twice.
    """
    if len(set(question_ids)) != len(question_ids):
        msg = f"a question is named twice: {list(question_ids)}"
        raise Refused(msg)
    waited = question_store.waited_on(conn)
    idx = decision_store.index(conn)
    opened: list[question_store.QuestionRow] = []
    refused: dict[int, str] = {}
    for qid in question_ids:
        try:
            opened.append(_get_open(conn, qid, review_id, waited=waited, idx=idx))
        except Refused as e:
            refused[qid] = str(e)
    return opened, refused, idx


def _open_all(
    conn: db.Connection, question_ids: Sequence[int], review_id: str | None
) -> tuple[list[question_store.QuestionRow], decision_store.Index]:
    opened, refused, idx = split_open(conn, question_ids, review_id)
    if refused:
        raise Refused(next(iter(refused.values())))
    return opened, idx


def _would_supersede(
    conn: db.Connection,
    series_key: str,
    keys: Sequence[decision_store.KeySpec],
    determiner: str,
    *,
    supersede: bool,
) -> bool:
    for k in keys:
        if k.key_kind == "wording":
            continue
        old = decision_store.active_on(conn, series_key, k.key_kind, k.key_value)
        if old is None:
            continue
        if supersede or old.determiner in ("ml", "import") or determiner == "human":
            return True
    return False


def _record_one(
    conn: db.Connection,
    row: question_store.QuestionRow,
    nature: str,
    review_id: str | None,
    opts: _RecordOpts,
) -> tuple[int | None, int | None]:
    determiner = "claude" if review_id else "human"
    supersede = review_id is None
    keys = _keys_for(row, nature)
    decisions = decision_store.Decisions.of_index(opts.pre_index, row.series_key)
    if nature == "content":
        # The page is to be kept; its block, whose text is the page's, still has the mark a decision found on it.
        marked = {k.key_value for k in _sole_block_keys(decisions, row, "contains junk")}
        if marked:
            keys = tuple(k for k in keys if k.key_kind != "wording" and k.key_value not in marked)
    act_id = opts.act_id
    if act_id is None and (supersede or _would_supersede(conn, row.series_key, keys, determiner, supersede=supersede)):
        cmd = f"junk decide {row.id} {nature.replace(' ', '-')}"
        act_id = decision_store.new_act(conn, cmd, opts.at)
    write = decision_store.DecisionWrite(
        series_key=row.series_key,
        nature=nature,
        determiner=determiner,
        decided_at=opts.at,
        keys=keys,
        subject=opts.labels.subject,
        origin=opts.labels.origin,
        tags=opts.labels.tags,
        command=f"question {row.id}",
        found_by=row.meta.found_by,
        images=row.folder,
    )
    overrode_agreement = False
    if nature == "content":
        hit = question_store.question_match(decisions, row)
        overrode_agreement = hit is not None and hit.matched_by == "agreement"
    try:
        res = decision_store.upsert(conn, write, act_id=act_id, supersede=supersede)
    except ValueError as e:
        msg = f"junk question {row.id}: {e}"
        raise Refused(msg) from e
    if (
        opts.reach_queue is not None
        and res.decision_id is not None
        and (nature in ("junk", "contains junk") or res.superseded_ids or overrode_agreement)
    ):
        sup_keys = tuple(k for sid in res.superseded_ids for k in decision_store.keys_of(conn, sid))
        opts.reach_queue.append((res.decision_id, sup_keys))
    conn.execute("UPDATE question SET closed_at = %s, unsure = FALSE WHERE id = %s", (opts.at, row.id))
    return res.decision_id, act_id


def _flush_reach(
    conn: db.Connection,
    reach_queue: Sequence[tuple[int, tuple[decision_store.KeySpec, ...]]],
) -> None:
    if not reach_queue:
        return
    ids = [did for did, _ in reach_queue]
    extra = {did: ks for did, ks in reach_queue if ks}
    reach.record_for_decision(conn, ids, extra_keys=extra or None)


def _record(
    conn: db.Connection,
    rows: Sequence[question_store.QuestionRow],
    verdict: str,
    review_id: str | None,
    opts: _RecordOpts,
) -> list[int]:
    """Record `verdict` on `rows` in the caller's transaction; return written `decision_id`s (`[]` for `unsure`)."""
    if verdict == "unsure":
        if rows:
            conn.execute("UPDATE question SET unsure = TRUE WHERE id = ANY(%s)", ([r.id for r in rows],))
        return []
    written: list[int] = []
    reach_queue: list[tuple[int, tuple[decision_store.KeySpec, ...]]] = []
    act_id = opts.act_id
    if review_id is None and act_id is None and rows:
        cmd = f"junk decide {' '.join(str(r.id) for r in rows)} {verdict.replace(' ', '-')}"
        act_id = decision_store.new_act(conn, cmd, opts.at)
    for r in rows:
        did, act_id = _record_one(
            conn, r, verdict, review_id, _RecordOpts(opts.at, opts.pre_index, opts.labels, act_id, reach_queue)
        )
        if did is not None:
            written.append(did)
    _flush_reach(conn, reach_queue)
    return written


def _open_for_decide(
    conn: db.Connection,
    question_ids: Sequence[int],
    review_id: str | None,
    *,
    skipped: list[tuple[int, str]] | None = None,
) -> tuple[list[question_store.QuestionRow], list[int], decision_store.Index]:
    """Open `question_ids` for `decide`/`decide_batch`, skipping non-open listed rows only under `review_id`."""
    if len(set(question_ids)) != len(question_ids):
        msg = f"a question is named twice: {list(question_ids)}"
        raise Refused(msg)
    if review_id is None:
        opened, idx = _open_all(conn, question_ids, None)
        return opened, list(range(len(opened))), idx
    waited = question_store.waited_on(conn)
    idx = decision_store.index(conn)
    by_id = {r.id: r for r in question_store.open_by_ids(conn, question_ids)}
    d18_ids = [r.id for r in by_id.values() if r.offered and r.unsure]
    d18_offers = question_store.active_d18_offers(conn, d18_ids) if d18_ids else {}
    opened: list[question_store.QuestionRow] = []
    kept_indices: list[int] = []
    for pos, qid in enumerate(question_ids):
        row = by_id.get(qid)
        if row is None:
            msg = f"junk question {qid} is not open: no such question"
            raise Refused(msg)
        offer_state = d18_offers.get(row.id) if row.offered and row.unsure else None
        reason = _open_state(row, review_id, waited=waited, idx=idx, offer_state=offer_state)
        if reason is not None:
            if skipped is not None:
                skipped.append((qid, reason))
            continue
        opened.append(row)
        kept_indices.append(pos)
    return opened, kept_indices, idx


def decide(
    conn: db.Connection,
    question_ids: Sequence[int],
    verdict: str,
    review_id: str | None,
    at: str,
) -> list[int]:
    """Record `verdict` on open questions in 1 atomic transaction; return written `decision_id`s."""
    norm = normalize_verdict(verdict)
    with db.transaction(conn):
        rows, _, idx = _open_for_decide(conn, question_ids, review_id)
        if not rows:
            return []
        return _record(conn, rows, norm, review_id, _RecordOpts(at, idx))


def parse_batch_item(raw: str) -> BatchItem:
    """Parse `ID:NATURE[:SUBJECT[:ORIGIN]]` for `junk decide --batch`; `Refused` on bad syntax or values."""
    parts = raw.split(":")
    if len(parts) < _BATCH_MIN or len(parts) > _BATCH_MAX:
        msg = f"bad --batch item {raw!r}: expected ID:NATURE[:SUBJECT[:ORIGIN]]"
        raise Refused(msg)
    id_s = parts[0]
    if not id_s.isdecimal():
        msg = f"bad --batch item {raw!r}: question id must be a whole number"
        raise Refused(msg)
    verdict = normalize_verdict(parts[1])
    subject = parts[2] if len(parts) >= _BATCH_SUBJ_LEN and parts[2] else None
    origin = parts[3] if len(parts) >= _BATCH_MAX and parts[3] else None
    _validate_labels(verdict, subject, origin)
    return BatchItem(int(id_s), verdict, subject, origin)


def _check_batch_conflicts(
    conn: db.Connection,
    rows: Sequence[question_store.QuestionRow],
    items: Sequence[BatchItem],
    written: Container[int],
) -> None:
    """Refuse when 2 items of a batch, whose decisions are `written`, conflict on matching keys of 1 series."""
    by_series: dict[str, list[tuple[question_store.QuestionRow, BatchItem]]] = {}
    for row, item in zip(rows, items, strict=True):
        if item.verdict == "unsure":
            continue
        by_series.setdefault(row.series_key, []).append((row, item))
    conflicting_series = {
        sk: entries for sk, entries in by_series.items() if len({it.verdict for _, it in entries}) > 1
    }
    if not conflicting_series:
        return
    idx = decision_store.index(conn)
    for series_key, entries in conflicting_series.items():
        decisions = decision_store.Decisions.of_index(idx, series_key)
        for row, item in entries:
            for k in _lookup_unit_keys(row):
                active = decision_store.active_on(conn, series_key, k.key_kind, k.key_value)
                if active is not None and active.id in written and active.nature != item.verdict:
                    msg = (
                        f"junk question {row.id} conflicts with another verdict in this batch: "
                        f"decision {active.id} ({active.nature})"
                    )
                    raise Refused(msg)
            hit = question_store.question_match(decisions, row)
            if hit is not None and hit.row.id in written and hit.row.nature != item.verdict:
                msg = (
                    f"junk question {row.id} conflicts with another verdict in this batch: "
                    f"decision {hit.row.id} ({hit.row.nature})"
                )
                raise Refused(msg)


def decide_batch(
    conn: db.Connection,
    items: Sequence[BatchItem],
    review_id: str | None,
    at: str,
    *,
    skipped: list[tuple[int, str]] | None = None,
) -> list[int]:
    """Record mixed `BatchItem`s in 1 atomic transaction, all or none; return written `decision_id`s."""
    if not items:
        msg = "--batch requires at least 1 ID:NATURE[:SUBJECT[:ORIGIN]] item"
        raise Refused(msg)
    normalized: list[BatchItem] = []
    for item in items:
        verdict = normalize_verdict(item.verdict)
        _validate_labels(verdict, item.subject, item.origin, item.tags)
        ordered_tags = tuple(t for t in decision_store.FEEDBACK_TAGS if t in item.tags)
        normalized.append(item._replace(verdict=verdict, tags=ordered_tags))
    with db.transaction(conn):
        rows, kept_indices, idx = _open_for_decide(
            conn, [it.question_id for it in normalized], review_id, skipped=skipped
        )
        if not rows:
            return []
        kept_items = [normalized[i] for i in kept_indices]
        written: list[int] = []
        act_id: int | None = None
        if review_id is None and any(it.verdict != "unsure" for it in kept_items):
            spec = " ".join(f"{it.question_id}:{it.verdict.replace(' ', '-')}" for it in kept_items)
            act_id = decision_store.new_act(conn, f"junk decide --batch {spec}", at)
        unsure_ids: list[int] = []
        reach_queue: list[tuple[int, tuple[decision_store.KeySpec, ...]]] = []
        for row, item in zip(rows, kept_items, strict=True):
            if item.verdict == "unsure":
                unsure_ids.append(row.id)
                continue
            did, act_id = _record_one(
                conn,
                row,
                item.verdict,
                review_id,
                _RecordOpts(
                    at,
                    idx,
                    DecideLabels(subject=item.subject, origin=item.origin, tags=item.tags),
                    act_id,
                    reach_queue,
                ),
            )
            if did is not None:
                written.append(did)
        if unsure_ids:
            conn.execute("UPDATE question SET unsure = TRUE WHERE id = ANY(%s)", (unsure_ids,))
        _check_batch_conflicts(conn, rows, kept_items, set(written))
        _flush_reach(conn, reach_queue)
    return written
