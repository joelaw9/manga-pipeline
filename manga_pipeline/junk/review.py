"""The junk commands Claude and a person use (SPEC "Junk decisions", review; "CLI").

`junk list`, `junk show`, `junk decide`. No lock; 1 short transaction each. `junk review` (the command that starts
Claude) is review_run. Operates on the redesigned `question`, `offer`, `decision`, `decision_key`, and `act` tables.
"""

from collections.abc import Sequence
from typing import Literal, NamedTuple

from manga_pipeline import config, db, images
from manga_pipeline.errors import Refused
from manga_pipeline.junk import decision_store, groups, marks, question_store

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
    labels: DecideLabels = NO_LABELS
    act_id: int | None = None


class BatchItem(NamedTuple):
    """1 parsed `ID:NATURE[:SUBJECT[:ORIGIN]]` entry for `junk decide --batch`."""

    question_id: int
    verdict: str
    subject: str | None = None
    origin: str | None = None


def normalize_verdict(raw: str) -> str:
    """Normalize `contains-junk` CLI alias to `'contains junk'`; validate against `VERDICTS`."""
    verdict = "contains junk" if raw == "contains-junk" else raw
    if verdict not in VERDICTS:
        msg = f"verdict must be one of {(*NATURES, 'contains-junk', 'unsure')}, got {raw!r}"
        raise Refused(msg)
    return verdict


def _validate_labels(verdict: str, subject: str | None, origin: str | None) -> None:
    if verdict == "unsure" and (subject is not None or origin is not None):
        msg = "unsure writes no decision and forbids --subject / --origin"
        raise Refused(msg)
    if subject is not None and subject not in decision_store.SUBJECTS:
        msg = f"subject must be one of {decision_store.SUBJECTS}, got {subject!r}"
        raise Refused(msg)
    if origin is not None and origin not in decision_store.ORIGINS:
        msg = f"origin must be one of {decision_store.ORIGINS}, got {origin!r}"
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


def _match_question(
    decisions: decision_store.Decisions,
    row: question_store.QuestionRow,
) -> decision_store.DecisionMatch | None:
    if row.key_kind == "signature":
        try:
            sig = images.sig_from_str(row.key_value)
        except ValueError:
            return None
        wording: str | None = None
        unit_height: int | None = None
        for ek in row.meta.extra_keys:
            if ek.key_kind == "wording":
                wording, unit_height = ek.key_value, ek.unit_height
                break
        return decisions.decide_unit(row.meta.unit_kind, sig=sig, wording=wording, unit_height=unit_height)
    if row.key_kind == "template" and row.meta.found_by == "spot":
        for rep in row.meta.spot_reps or (row.key_value,):
            try:
                tpl = marks.Template.from_key(rep)
            except (ValueError, OSError):
                continue
            if (m := decisions.decide_unit("spot", spot=tpl)) is not None:
                return m
    return None


def _covered_reason(conn: db.Connection, row: question_store.QuestionRow) -> str:
    if row.closed_at is not None:
        return f"closed at {row.closed_at}"
    decisions = decision_store.Decisions(conn, row.series_key)
    for k in _lookup_unit_keys(row):
        if (existing := decision_store.active_on(conn, row.series_key, k.key_kind, k.key_value)) is not None:
            return f"decided by decision {existing.id} ({existing.nature})"
    if (hit := _match_question(decisions, row)) is not None:
        return f"decided by decision {hit.row.id} ({hit.row.nature})"
    return "no chapter waits on it"


def get_open(conn: db.Connection, question_id: int, review_id: str | None) -> question_store.QuestionRow:
    """Return the `QuestionRow` of `question_id`; `Refused` unless it is open (and listed by `review_id` if given)."""
    found = question_store.open_by_ids(conn, [question_id])
    if not found:
        msg = f"junk question {question_id} is not open: no such question"
        raise Refused(msg)
    row = found[0]
    waited = question_store.waited_on(conn)
    offer_state = question_store.active_d18_offers(conn, [row.id]).get(row.id) if row.offered and row.unsure else None
    decisions = decision_store.Decisions(conn, row.series_key)
    if row.id not in waited or not question_store.is_open(row, decisions, offer_state=offer_state):
        msg = f"junk question {question_id} is not open: {_covered_reason(conn, row)}"
        raise Refused(msg)
    if review_id and (row.review_id != review_id or row.review_open != 1):
        msg = f"junk question {question_id} was not listed by this review"
        raise Refused(msg)
    return row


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


def _keys_for(row: question_store.QuestionRow, nature: str) -> tuple[decision_store.KeySpec, ...]:
    """Return Option A multi-key specs for writing `row` as `nature`, stripping wording on `contains junk` (D72)."""
    keys: list[decision_store.KeySpec] = list(_lookup_unit_keys(row))
    if nature == "contains junk":
        return tuple(keys)
    seen_wording = False
    for ek in row.meta.extra_keys:
        if ek.key_kind == "wording" and not seen_wording:
            keys.append(ek)
            seen_wording = True
    return tuple(keys)


def _open_all(
    conn: db.Connection, question_ids: Sequence[int], review_id: str | None
) -> list[question_store.QuestionRow]:
    if len(set(question_ids)) != len(question_ids):
        msg = f"a question is named twice: {list(question_ids)}"
        raise Refused(msg)
    return [get_open(conn, i, review_id) for i in question_ids]


def _delete_matching_offers(conn: db.Connection, question_id: int) -> None:
    """Delete active `offer` rows on open junk chapters waiting on `question_id` (D18 human `content` answer)."""
    conn.execute(
        """DELETE FROM offer o
        USING chapter c, scan s
        WHERE o.chapter_id = c.id
          AND o.content_digest = c.content_digest
          AND s.chapter_id = c.id
          AND c.stage = 'junk'
          AND c.status <> 'done'
          AND s.questions::jsonb @> to_jsonb(%s::bigint)""",
        (question_id,),
    )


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
    try:
        res = decision_store.upsert(conn, write, act_id=act_id, supersede=supersede)
    except ValueError as e:
        msg = f"junk question {row.id}: {e}"
        raise Refused(msg) from e
    if supersede and nature == "content":
        _delete_matching_offers(conn, row.id)
    conn.execute("UPDATE question SET closed_at = %s, unsure = FALSE WHERE id = %s", (opts.at, row.id))
    return res.decision_id, act_id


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
    act_id = opts.act_id
    if review_id is None and act_id is None and rows:
        cmd = f"junk decide {' '.join(str(r.id) for r in rows)} {verdict.replace(' ', '-')}"
        act_id = decision_store.new_act(conn, cmd, opts.at)
    for r in rows:
        did, act_id = _record_one(conn, r, verdict, review_id, _RecordOpts(opts.at, opts.labels, act_id))
        if did is not None:
            written.append(did)
    return written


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
        rows = _open_all(conn, question_ids, review_id)
        return _record(conn, rows, norm, review_id, _RecordOpts(at))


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
) -> None:
    """Refuse when 2 items in a batch assign conflicting natures to matching keys of the same series."""
    by_series: dict[str, list[tuple[question_store.QuestionRow, BatchItem]]] = {}
    for row, item in zip(rows, items, strict=True):
        if item.verdict == "unsure":
            continue
        by_series.setdefault(row.series_key, []).append((row, item))
    for series_key, entries in by_series.items():
        if len({it.verdict for _, it in entries}) <= 1:
            continue
        decisions = decision_store.Decisions(conn, series_key)
        for row, item in entries:
            for k in _lookup_unit_keys(row):
                active = decision_store.active_on(conn, series_key, k.key_kind, k.key_value)
                if active is not None and active.nature != item.verdict:
                    msg = (
                        f"junk question {row.id} conflicts with another verdict in this batch: "
                        f"decision {active.id} ({active.nature})"
                    )
                    raise Refused(msg)
            hit = _match_question(decisions, row)
            if hit is not None and hit.row.nature != item.verdict:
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
) -> list[int]:
    """Record mixed `BatchItem`s in 1 atomic transaction, all or none; return written `decision_id`s."""
    if not items:
        msg = "--batch requires at least 1 ID:NATURE[:SUBJECT[:ORIGIN]] item"
        raise Refused(msg)
    for item in items:
        normalize_verdict(item.verdict)
        _validate_labels(item.verdict, item.subject, item.origin)
    with db.transaction(conn):
        rows = _open_all(conn, [it.question_id for it in items], review_id)
        written: list[int] = []
        act_id: int | None = None
        if review_id is None and any(it.verdict != "unsure" for it in items):
            act_id = decision_store.new_act(
                conn,
                f"junk decide --batch {' '.join(f'{it.question_id}:{it.verdict.replace(" ", "-")}' for it in items)}",
                at,
            )
        unsure_ids: list[int] = []
        for row, item in zip(rows, items, strict=True):
            if item.verdict == "unsure":
                unsure_ids.append(row.id)
                continue
            did, act_id = _record_one(
                conn,
                row,
                item.verdict,
                review_id,
                _RecordOpts(at, DecideLabels(subject=item.subject, origin=item.origin), act_id),
            )
            if did is not None:
                written.append(did)
        if unsure_ids:
            conn.execute("UPDATE question SET unsure = TRUE WHERE id = ANY(%s)", (unsure_ids,))
        _check_batch_conflicts(conn, rows, items)
    return written


def decide_junk_keeping_rest(
    conn: db.Connection,
    question_ids: Sequence[int],
    review_id: str | None,
    at: str,
    *,
    labels: DecideLabels = NO_LABELS,
) -> tuple[list[question_store.QuestionRow], list[int]]:
    """Record `junk` on questions of 1 series and `content` on the rest listed by `review_id` (`--keep-rest`).

    `labels` apply only to the named `junk` questions, never to the kept rest. Returns `(kept_rows,
    written_decision_ids)`.
    """
    if not review_id:
        msg = "--keep-rest is for a review: a person names every question"
        raise Refused(msg)
    _validate_labels("junk", labels.subject, labels.origin)
    with db.transaction(conn):
        rows = _open_all(conn, question_ids, review_id)
        series_keys = {r.series_key for r in rows}
        if len(series_keys) != 1:
            msg = f"--keep-rest takes questions of 1 series, got {sorted(series_keys)}"
            raise Refused(msg)
        series_key = series_keys.pop()
        written = _record(conn, rows, "junk", review_id, _RecordOpts(at, labels))
        rest_ids = [
            int(r[0])
            for r in conn.execute(
                """SELECT id FROM question
                WHERE review_id = %s AND review_open = 1 AND series_key = %s
                  AND closed_at IS NULL AND NOT unsure AND NOT (id = ANY(%s))
                ORDER BY id""",
                (review_id, series_key, list(question_ids)),
            )
        ]
        waited = question_store.waited_on(conn)
        decisions = decision_store.Decisions(conn, series_key)
        kept = [
            r
            for r in question_store.open_by_ids(conn, rest_ids)
            if r.id in waited and question_store.is_open(r, decisions)
        ]
        written.extend(_record(conn, kept, "content", review_id, _RecordOpts(at)))
    return kept, written
