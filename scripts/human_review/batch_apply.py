"""Batch-apply endpoint for the human review tool (SPEC "Junk decisions", review tool).

Validates and executes staged Queue decisions, Decisions acts (retire, flip, labels, feedback tags,
no-train), and Marks (ok, later, clear + note) in 1 request: 1 connection, 1 fleet/schema staleness
check (in `server.App._writer`), grouped acts, and 1 `marks.json` write. After validation (400) and
the staleness check (503) pass, `apply()` always returns a structured result dict (HTTP 200) so an
error in a later step never hides earlier committed writes.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, TypeIs

from manga_pipeline import config, db, errors
from manga_pipeline.junk import decision_store, redecide, review
from scripts.human_review import junk_queue, marks, refresh, reviewed

log = logging.getLogger("manga_pipeline.human_review")

type Json = bool | int | float | str | list["Json"] | dict[str, "Json"] | None
type MarkKind = Literal["ok", "later", "clear"]

APPLY_MAX = 5000
ID_MAX = 2**63 - 1
FLIP_ORDER: tuple[str, ...] = ("junk", "contains junk", "content")
LABEL_KEYS = frozenset(("subject", "origin"))
MARK_KINDS: tuple[MarkKind, ...] = ("ok", "later", "clear")
ALLOWED_NATURES: frozenset[str] = frozenset((*decision_store.NATURES, "contains-junk"))

UNITS = """SELECT d.id, d.series_key, pk.key_kind, md5(pk.key_value) AS digest
    FROM decision d
    LEFT JOIN LATERAL (
        SELECT dk.key_kind, dk.key_value FROM decision_key dk
        WHERE dk.decision_id = d.id
        ORDER BY CASE dk.key_kind WHEN 'signature' THEN 0 WHEN 'template' THEN 1 ELSE 2 END, dk.key_value
        LIMIT 1
    ) pk ON TRUE
    WHERE d.id = ANY(%s)"""
SHOWN_SQL = """SELECT d.id, d.series_key, d.nature, d.determiner, d.tags, d.superseded_by, d.retired_by,
        pk.key_kind, md5(pk.key_value) AS digest
    FROM decision d
    LEFT JOIN LATERAL (
        SELECT dk.key_kind, dk.key_value FROM decision_key dk
        WHERE dk.decision_id = d.id AND dk.active
        ORDER BY CASE dk.key_kind WHEN 'signature' THEN 0 WHEN 'template' THEN 1 ELSE 2 END, dk.key_value
        LIMIT 1
    ) pk ON TRUE
    WHERE d.id = ANY(%s)"""
ACT_LOOKUP_SQL = """SELECT id, series_key, nature, determiner, found_by, tags, active
    FROM decision WHERE id = ANY(%s)"""


@dataclass(frozen=True)
class LabelsReq:
    """Validated `(subject, origin)` replacement (both fields always explicit)."""

    subject: str | None
    origin: str | None


@dataclass(frozen=True)
class QueueReq:
    """1 staged Queue decision."""

    id: int
    verdict: str
    subject: str | None
    origin: str | None
    tags: tuple[str, ...]


@dataclass(frozen=True)
class ActReq:
    """1 staged Decision act bundle (retire OR any subset of flip/labels/tags/no_train)."""

    id: int
    retire: bool
    flip: str | None
    no_train: bool | None
    labels: LabelsReq | None
    tags: tuple[str, ...] | None


@dataclass(frozen=True)
class MarkReq:
    """1 staged unit mark."""

    unit: str
    decision_id: int
    mark: MarkKind
    note: str


@dataclass(frozen=True)
class ApplyRequest:
    """Validated `POST /api/apply` payload."""

    queue: tuple[QueueReq, ...]
    acts: tuple[ActReq, ...]
    marks: tuple[MarkReq, ...]


@dataclass
class _ActsState:
    results: dict[int, dict[str, Json]] = field(default_factory=dict)
    resolved: dict[int, int] = field(default_factory=dict)
    created: list[Json] = field(default_factory=list)
    units: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    failed: set[int] = field(default_factory=set)
    rows_by_id: dict[int, db.Row] = field(default_factory=dict)
    skip_reviewed_orig: frozenset[int] = frozenset()


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _is_obj_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _is_mark_kind(value: object) -> TypeIs[MarkKind]:
    return isinstance(value, str) and value in MARK_KINDS


def _valid_id(value: object, label: str) -> int:
    if type(value) is not int or not (0 < value <= ID_MAX):
        msg = f"{label}: must be a positive integer <= {ID_MAX}"
        raise TypeError(msg)
    return value


def _opt_choice(value: object, allowed: tuple[str, ...], label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        msg = f"{label}: must be a string or null"
        raise TypeError(msg)
    if value not in allowed:
        msg = f"{label}: must be one of {allowed}, got {value!r}"
        raise ValueError(msg)
    return value


def _parse_tags(value: object, label: str) -> tuple[str, ...]:
    if not _is_obj_list(value) or not all(isinstance(t, str) for t in value):
        msg = f"{label}: must be a list of feedback tag strings"
        raise TypeError(msg)
    raw = {str(t) for t in value}
    unknown = sorted(raw - set(decision_store.FEEDBACK_TAGS))
    if unknown:
        msg = f"{label}: unknown or disallowed tag(s) {unknown}; allowed: {decision_store.FEEDBACK_TAGS}"
        raise ValueError(msg)
    return tuple(t for t in decision_store.FEEDBACK_TAGS if t in raw)


def _parse_labels(value: object, label: str) -> LabelsReq | None:
    if value is None:
        return None
    if not _is_obj_dict(value) or frozenset(str(k) for k in value) != LABEL_KEYS or len(value) != len(LABEL_KEYS):
        msg = f"{label}: must be null or an object with exact keys {sorted(LABEL_KEYS)}"
        raise ValueError(msg)
    subject = _opt_choice(value.get("subject"), decision_store.SUBJECTS, f"{label}.subject")
    origin = _opt_choice(value.get("origin"), decision_store.ORIGINS, f"{label}.origin")
    return LabelsReq(subject=subject, origin=origin)


def _section_list(body: dict[object, object], key: str) -> list[object]:
    if key not in body:
        return []
    raw = body[key]
    if not _is_obj_list(raw):
        msg = f"{key}: must be a list"
        raise TypeError(msg)
    return raw


def _parse_queue_item(entry: object, seen: set[int]) -> QueueReq:
    if not _is_obj_dict(entry):
        msg = "queue entry: must be an object"
        raise TypeError(msg)
    qid = _valid_id(entry.get("id"), "queue.id")
    if qid in seen:
        msg = f"queue.id: duplicate id {qid}"
        raise ValueError(msg)
    seen.add(qid)
    raw_v = entry.get("verdict")
    if not isinstance(raw_v, str) or raw_v not in ALLOWED_NATURES:
        msg = f"queue.verdict: must be one of {(*decision_store.NATURES, 'contains-junk')}, got {raw_v!r}"
        raise ValueError(msg)
    verdict = review.normalize_verdict(raw_v)
    subject = _opt_choice(entry.get("subject"), decision_store.SUBJECTS, "queue.subject")
    origin = _opt_choice(entry.get("origin"), decision_store.ORIGINS, "queue.origin")
    tags = _parse_tags(entry.get("tags", []), "queue.tags")
    return QueueReq(id=qid, verdict=verdict, subject=subject, origin=origin, tags=tags)


def _parse_act_item(entry: object, seen: set[int]) -> ActReq:
    if not _is_obj_dict(entry):
        msg = "acts entry: must be an object"
        raise TypeError(msg)
    did = _valid_id(entry.get("id"), "acts.id")
    if did in seen:
        msg = f"acts.id: duplicate id {did}"
        raise ValueError(msg)
    seen.add(did)
    retire = entry.get("retire", False)
    if not isinstance(retire, bool):
        msg = "acts.retire: must be a boolean"
        raise TypeError(msg)
    raw_flip = entry.get("flip")
    if raw_flip is not None and (not isinstance(raw_flip, str) or raw_flip not in ALLOWED_NATURES):
        msg = f"acts.flip: must be null or one of {(*redecide.NATURES, 'contains-junk')}, got {raw_flip!r}"
        raise ValueError(msg)
    flip = redecide.normalize_nature(raw_flip) if isinstance(raw_flip, str) else None
    no_train = entry.get("no_train")
    if no_train is not None and not isinstance(no_train, bool):
        msg = "acts.no_train: must be a boolean or null"
        raise TypeError(msg)
    labels = _parse_labels(entry.get("labels"), "acts.labels")
    raw_tags = entry.get("tags")
    tags = None if raw_tags is None else _parse_tags(raw_tags, "acts.tags")
    has_other = flip is not None or no_train is not None or labels is not None or tags is not None
    if retire and has_other:
        msg = f"acts entry {did}: retire cannot be combined with flip, labels, tags, or no_train"
        raise ValueError(msg)
    if not retire and not has_other:
        msg = f"acts entry {did}: must set at least 1 of retire, flip, labels, tags, or no_train"
        raise ValueError(msg)
    return ActReq(id=did, retire=retire, flip=flip, no_train=no_train, labels=labels, tags=tags)


def _parse_mark_item(entry: object, seen: set[str]) -> MarkReq:
    if not _is_obj_dict(entry):
        msg = "marks entry: must be an object"
        raise TypeError(msg)
    unit = entry.get("unit")
    if not isinstance(unit, str) or not unit:
        msg = "marks.unit: must be a non-empty string"
        raise TypeError(msg)
    if unit in seen:
        msg = f"marks.unit: duplicate unit {unit!r}"
        raise ValueError(msg)
    seen.add(unit)
    did = _valid_id(entry.get("decision_id"), "marks.decision_id")
    raw_mark = entry.get("mark")
    if not _is_mark_kind(raw_mark):
        msg = f"marks.mark: must be one of {MARK_KINDS}, got {raw_mark!r}"
        raise TypeError(msg)
    note = entry.get("note", "")
    if not isinstance(note, str):
        msg = "marks.note: must be a string"
        raise TypeError(msg)
    return MarkReq(unit=unit, decision_id=did, mark=raw_mark, note=note)


def parse_request(body: object) -> ApplyRequest:
    """Validate and parse a `POST /api/apply` JSON body; raises `TypeError`/`ValueError` (HTTP 400)."""
    if not _is_obj_dict(body):
        msg = "body: must be a JSON object"
        raise TypeError(msg)
    raw_queue = _section_list(body, "queue")
    raw_acts = _section_list(body, "acts")
    raw_marks = _section_list(body, "marks")
    total = len(raw_queue) + len(raw_acts) + len(raw_marks)
    if total == 0:
        msg = "apply requires at least 1 staged queue, act, or mark item"
        raise ValueError(msg)
    if total > APPLY_MAX:
        msg = f"{total} items exceeds apply limit of {APPLY_MAX}"
        raise ValueError(msg)
    seen_q: set[int] = set()
    seen_a: set[int] = set()
    seen_m: set[str] = set()
    return ApplyRequest(
        queue=tuple(_parse_queue_item(e, seen_q) for e in raw_queue),
        acts=tuple(_parse_act_item(e, seen_a) for e in raw_acts),
        marks=tuple(_parse_mark_item(e, seen_m) for e in raw_marks),
    )


def fetch_shown_rows(conn: db.Connection, ids: Sequence[int]) -> dict[int, db.Row]:
    """Return decision rows keyed by id for `ids` in 1 query (empty list -> `{}`)."""
    unique = sorted(set(ids))
    if not unique:
        return {}
    return {int(r["id"]): r for r in conn.execute(SHOWN_SQL, (unique,)).fetchall()}


def units_for_ids(conn: db.Connection, ids: Sequence[int]) -> list[str]:
    """Return unit ids for `ids` using 1 `UNITS` query."""
    if not ids:
        return []
    return [
        refresh.unit_id(refresh.unit_key(str(r["series_key"]), r["key_kind"], r["digest"], int(r["id"])))
        for r in conn.execute(UNITS, (list(ids),)).fetchall()
    ]


def _remaining_dict(
    item: ActReq,
    *,
    include_flip: bool = True,
    include_meta: bool = True,
    include_no_train: bool = True,
) -> dict[str, Json]:
    rem: dict[str, Json] = {}
    if item.retire:
        rem["retire"] = True
    if include_flip and item.flip is not None:
        rem["flip"] = item.flip
    if include_meta and item.labels is not None:
        rem["labels"] = {"subject": item.labels.subject, "origin": item.labels.origin}
    if include_meta and item.tags is not None:
        rem["tags"] = list[Json](item.tags)
    if include_no_train and item.no_train is not None:
        rem["no_train"] = item.no_train
    return rem


def _fail_act(
    state: _ActsState,
    item: ActReq,
    error: str,
    *,
    remaining: dict[str, Json],
    blockers: list[int] | None = None,
) -> None:
    entry: dict[str, Json] = {"id": item.id, "ok": False, "error": error, "remaining": remaining}
    if blockers is not None:
        entry["blockers"] = list[Json](blockers)
    if item.id in state.resolved and state.resolved[item.id] != item.id:
        entry["new_id"] = state.resolved[item.id]
    state.results[item.id] = entry
    state.failed.add(item.id)


def _tag_reviewed_guarded(conn: db.Connection, state: _ActsState, act_id: int, ids: Sequence[int]) -> None:
    if not ids:
        return
    try:
        with db.transaction(conn):
            reviewed.set_reviewed(conn, ids, on=True)
    except (ValueError, db.Error) as e:
        log.exception("review tool: act %d rows not tagged reviewed", act_id)
        state.warnings.append(f"act {act_id} rows not tagged reviewed: {e}")


def _apply_queue(cfg: config.Config, conn: db.Connection, items: Sequence[QueueReq]) -> dict[str, Json]:
    if not items:
        return {"results": [], "ready": [], "ready_error": None, "warning": None}
    q_results: dict[int, dict[str, Json]] = {}
    try:
        opened, refused, _idx = review.split_open(conn, [q.id for q in items])
    except (errors.Refused, ValueError, db.Error) as e:
        return {
            "results": [{"id": q.id, "ok": False, "error": str(e)} for q in items],
            "ready": [],
            "ready_error": None,
            "warning": None,
        }
    for qid, reason in refused.items():
        q_results[qid] = {"id": qid, "ok": False, "error": reason}
    open_ids = {r.id for r in opened}
    open_reqs = [q for q in items if q.id in open_ids]
    ready: list[Json] = []
    ready_error: str | None = None
    warning: str | None = None
    if open_reqs:
        batch = [review.BatchItem(q.id, q.verdict, q.subject, q.origin, q.tags) for q in open_reqs]
        try:
            out = junk_queue.decide(cfg, conn, batch)
        except (errors.Refused, ValueError, db.Error) as e:
            for q in open_reqs:
                q_results[q.id] = {"id": q.id, "ok": False, "error": str(e)}
        else:
            ready = list[Json](out["ready"])
            ready_error = out["ready_error"]
            warning = out["warning"]
            for q in open_reqs:
                q_results[q.id] = {"id": q.id, "ok": True}
    return {
        "results": [q_results[q.id] for q in items],
        "ready": ready,
        "ready_error": ready_error,
        "warning": warning,
    }


def _run_retire(conn: db.Connection, state: _ActsState, items: Sequence[ActReq], at: str) -> None:
    retire_items: list[ActReq] = []
    for item in items:
        if item.id in state.failed or not item.retire:
            continue
        if state.rows_by_id[item.id]["found_by"] == "search":
            _fail_act(
                state,
                item,
                f"junk decision {item.id} is a search template decision: it changes only by undo",
                remaining=_remaining_dict(item),
            )
            continue
        retire_items.append(item)
    if not retire_items:
        return
    ids = sorted(i.id for i in retire_items)
    try:
        act_id = redecide.retire(conn, ids, at)
    except (errors.Refused, ValueError, db.Error) as e:
        for item in retire_items:
            _fail_act(state, item, str(e), remaining=_remaining_dict(item))
        return
    state.created.append({"act": act_id, "did": f"retired ({len(ids)})"})


def _record_flip_success(
    conn: db.Connection,
    state: _ActsState,
    act_id: int,
    committed_ids: list[int],
    nature: str,
) -> None:
    try:
        wrote = decision_store.act_rows(conn, act_id, "wrote")
        if len(wrote) != len(committed_ids):
            msg = f"act {act_id} wrote {len(wrote)} rows for {len(committed_ids)} flips: cannot map new ids"
            log.error("review tool: %s", msg)
            state.warnings.append(msg)
        else:
            for old_id, new_id in zip(committed_ids, wrote, strict=True):
                state.resolved[old_id] = new_id
        state.units.extend(units_for_ids(conn, wrote))
        _tag_reviewed_guarded(conn, state, act_id, wrote)
    except db.Error as e:
        msg = f"act {act_id} committed but post-commit lookup failed: {e}"
        log.exception("review tool: %s", msg)
        state.warnings.append(msg)
    state.created.append({"act": act_id, "did": f"re-decided {nature} ({len(committed_ids)})"})


def _split_blocked_series(
    conn: db.Connection,
    state: _ActsState,
    group_items: list[ActReq],
    err: redecide.Blocked,
) -> list[ActReq]:
    blocker_ids = list(err.blockers)
    try:
        rows = conn.execute("SELECT id, series_key FROM decision WHERE id = ANY(%s)", (blocker_ids,)).fetchall()
    except db.Error:
        for item in group_items:
            _fail_act(state, item, str(err), remaining=_remaining_dict(item), blockers=sorted(blocker_ids))
        return []
    by_series: dict[str, list[int]] = {}
    for r in rows:
        by_series.setdefault(str(r["series_key"]), []).append(int(r["id"]))
    unblocked: list[ActReq] = []
    for item in group_items:
        sk = str(state.rows_by_id[item.id]["series_key"])
        series_blockers = sorted(by_series.get(sk, []))
        if series_blockers:
            _fail_act(state, item, str(err), remaining=_remaining_dict(item), blockers=series_blockers)
        else:
            unblocked.append(item)
    return unblocked


def _commit_flip_group(
    conn: db.Connection,
    state: _ActsState,
    nature: str,
    group_items: list[ActReq],
    at: str,
) -> None:
    ordered = sorted(group_items, key=lambda x: x.id)
    ids = [i.id for i in ordered]
    try:
        act_id = redecide.redecide(conn, ids, nature, at)
    except redecide.Blocked as e:
        unblocked = _split_blocked_series(conn, state, ordered, e)
        if not unblocked:
            return
        retry_ids = [i.id for i in unblocked]
        try:
            act_id = redecide.redecide(conn, retry_ids, nature, at)
        except redecide.Blocked as retry_err:
            for item in unblocked:
                _fail_act(
                    state,
                    item,
                    str(retry_err),
                    remaining=_remaining_dict(item),
                    blockers=sorted(retry_err.blockers),
                )
            return
        except (errors.Refused, ValueError, db.Error) as retry_err:
            for item in unblocked:
                _fail_act(state, item, str(retry_err), remaining=_remaining_dict(item))
            return
        _record_flip_success(conn, state, act_id, retry_ids, nature)
        return
    except (errors.Refused, ValueError, db.Error) as e:
        for item in ordered:
            _fail_act(state, item, str(e), remaining=_remaining_dict(item))
        return
    _record_flip_success(conn, state, act_id, ids, nature)


def _run_flips(conn: db.Connection, state: _ActsState, items: Sequence[ActReq], at: str) -> None:
    for nature in FLIP_ORDER:
        group: list[ActReq] = []
        for item in items:
            if item.id in state.failed or item.flip != nature:
                continue
            row = state.rows_by_id[item.id]
            if row["found_by"] == "search":
                _fail_act(
                    state,
                    item,
                    f"junk decision {item.id} is a search template decision: it changes only by undo",
                    remaining=_remaining_dict(item),
                )
                continue
            if str(row["nature"]) == nature:
                _fail_act(
                    state,
                    item,
                    f"junk decision {item.id} is {nature} already",
                    remaining=_remaining_dict(item),
                )
                continue
            group.append(item)
        if group:
            _commit_flip_group(conn, state, nature, group, at)


def _run_meta(conn: db.Connection, state: _ActsState, items: Sequence[ActReq]) -> None:
    meta_items = [i for i in items if i.id not in state.failed and (i.labels is not None or i.tags is not None)]
    if not meta_items:
        return
    try:
        with db.transaction(conn):
            for item in meta_items:
                target_id = state.resolved.get(item.id, item.id)
                old = decision_store.get(conn, target_id)
                if old is None or not old.active:
                    _fail_act(
                        state,
                        item,
                        f"decision {target_id} is no longer active (reload)",
                        remaining=_remaining_dict(item, include_flip=False),
                    )
                    continue
                if item.labels is not None:
                    decision_store.set_subject_origin(conn, target_id, item.labels.subject, item.labels.origin)
                if item.tags is not None:
                    keep = set(item.tags) | (set(old.tags) & {decision_store.NO_TRAIN, decision_store.REVIEWED})
                    ordered = [t for t in decision_store.TAGS if t in keep]
                    decision_store.set_tags(conn, target_id, ordered)
    except (ValueError, db.Error) as e:
        for item in meta_items:
            if item.id not in state.failed:
                _fail_act(state, item, str(e), remaining=_remaining_dict(item, include_flip=False))


def _commit_no_train_group(
    conn: db.Connection,
    state: _ActsState,
    pairs: list[tuple[ActReq, int]],
    *,
    clear: bool,
    at: str,
) -> None:
    ordered = sorted(pairs, key=lambda pair: pair[1])
    cur_ids = [cur_id for _, cur_id in ordered]
    try:
        act_id = redecide.no_train(conn, cur_ids, at, clear=clear)
    except (errors.Refused, ValueError, db.Error) as e:
        for item, _ in ordered:
            _fail_act(state, item, str(e), remaining=_remaining_dict(item, include_flip=False, include_meta=False))
        return
    try:
        wrote = decision_store.act_rows(conn, act_id, "wrote")
        to_review: list[int] = []
        if len(wrote) != len(ordered):
            msg = f"act {act_id} wrote {len(wrote)} rows for {len(ordered)} no-train edits: cannot map new ids"
            log.error("review tool: %s", msg)
            state.warnings.append(msg)
        else:
            for (item, _), new_id in zip(ordered, wrote, strict=True):
                state.resolved[item.id] = new_id
                if item.id not in state.skip_reviewed_orig:
                    to_review.append(new_id)
        state.units.extend(units_for_ids(conn, wrote))
        _tag_reviewed_guarded(conn, state, act_id, to_review)
    except db.Error as e:
        msg = f"act {act_id} committed but post-commit lookup failed: {e}"
        log.exception("review tool: %s", msg)
        state.warnings.append(msg)
    label = "cleared" if clear else "set"
    state.created.append({"act": act_id, "did": f"no-train tag {label} ({len(cur_ids)})"})


def _run_no_train(conn: db.Connection, state: _ActsState, items: Sequence[ActReq], at: str) -> None:
    set_pairs: list[tuple[ActReq, int]] = []
    clear_pairs: list[tuple[ActReq, int]] = []
    for item in items:
        if item.id in state.failed or item.no_train is None:
            continue
        target_id = state.resolved.get(item.id, item.id)
        rem = _remaining_dict(item, include_flip=False, include_meta=False)
        try:
            cur = decision_store.get(conn, target_id)
        except db.Error as e:
            _fail_act(state, item, str(e), remaining=rem)
            continue
        if cur is None or not cur.active:
            _fail_act(state, item, f"decision {target_id} is no longer active (reload)", remaining=rem)
            continue
        if cur.determiner == decision_store.ML or cur.found_by == "search":
            what = "an ml" if cur.determiner == decision_store.ML else "a search template"
            _fail_act(
                state,
                item,
                f"junk decision {cur.id} is {what} decision: it never trains, so it takes no no-train tag",
                remaining=rem,
            )
            continue
        if (decision_store.NO_TRAIN in cur.tags) == item.no_train:
            continue
        (set_pairs if item.no_train else clear_pairs).append((item, cur.id))
    if set_pairs:
        _commit_no_train_group(conn, state, set_pairs, clear=False, at=at)
    if clear_pairs:
        _commit_no_train_group(conn, state, clear_pairs, clear=True, at=at)


def _apply_acts(conn: db.Connection, req: ApplyRequest, at: str) -> tuple[dict[str, Json], dict[int, int]]:
    if not req.acts:
        return {"results": [], "created": [], "units": [], "warnings": []}, {}
    skip_rev = frozenset(m.decision_id for m in req.marks if m.mark in ("later", "clear"))
    state = _ActsState(skip_reviewed_orig=skip_rev)
    ids = [a.id for a in req.acts]
    try:
        state.rows_by_id = {int(r["id"]): r for r in conn.execute(ACT_LOOKUP_SQL, (ids,)).fetchall()}
    except db.Error as e:
        failed_results: list[Json] = [
            {"id": a.id, "ok": False, "error": str(e), "remaining": _remaining_dict(a)} for a in req.acts
        ]
        return {"results": failed_results, "created": [], "units": [], "warnings": []}, {}
    for item in req.acts:
        row = state.rows_by_id.get(item.id)
        if row is None or not row["active"]:
            _fail_act(state, item, f"decision {item.id} is not active (reload)", remaining=_remaining_dict(item))
    _run_retire(conn, state, req.acts, at)
    _run_flips(conn, state, req.acts, at)
    _run_meta(conn, state, req.acts)
    _run_no_train(conn, state, req.acts, at)
    results: list[Json] = [state.results.get(a.id, {"id": a.id, "ok": True}) for a in req.acts]
    return {
        "results": results,
        "created": state.created,
        "units": list[Json](state.units),
        "warnings": list[Json](state.warnings),
    }, state.resolved


def _validate_and_review_marks(
    conn: db.Connection,
    candidates: list[tuple[MarkReq, int]],
    m_results: dict[str, dict[str, Json]],
) -> list[tuple[MarkReq, db.Row]]:
    valid: list[tuple[MarkReq, db.Row]] = []
    try:
        with db.transaction(conn):
            shown = fetch_shown_rows(conn, [eff for _, eff in candidates])
            ok_dids: list[int] = []
            clear_dids: list[int] = []
            for m, eff_did in candidates:
                row = shown.get(eff_did)
                active = row is not None and row["superseded_by"] is None and row["retired_by"] is None
                if (
                    row is None
                    or not active
                    or refresh.unit_id(
                        refresh.unit_key(str(row["series_key"]), row["key_kind"], row["digest"], int(row["id"]))
                    )
                    != m.unit
                ):
                    m_results[m.unit] = {
                        "unit": m.unit,
                        "decision_id": m.decision_id,
                        "ok": False,
                        "error": f"unit {m.unit}'s decision changed since the page loaded: reload",
                    }
                    continue
                valid.append((m, row))
                if m.mark == "ok":
                    ok_dids.append(eff_did)
                elif m.mark == "clear":
                    clear_dids.append(eff_did)
            reviewed.set_reviewed(conn, ok_dids, on=True)
            reviewed.set_reviewed(conn, clear_dids, on=False)
    except (ValueError, db.Error) as e:
        for m, _ in candidates:
            if m.unit not in m_results:
                m_results[m.unit] = {"unit": m.unit, "decision_id": m.decision_id, "ok": False, "error": str(e)}
        return []
    return valid


def _write_marks_file(
    marks_store: marks.Store,
    valid: list[tuple[MarkReq, db.Row]],
    m_results: dict[str, dict[str, Json]],
) -> str | None:
    mark_at = time.strftime("%Y-%m-%dT%H:%M:%S")

    def change(now: dict[str, marks.Mark]) -> None:
        for m, r in valid:
            old = now.pop(m.unit, None)
            if m.mark == "clear":
                continue
            kept = m.note or (old["note"] if old else "")
            if m.mark == "later" or kept:
                now[m.unit] = marks.Mark(
                    mark="later" if m.mark == "later" else None,
                    verdict=str(r["nature"]),
                    decider=str(r["determiner"]),
                    at=mark_at,
                    note=kept,
                    decision=int(r["id"]),
                )

    try:
        marks_store.apply(change)
    except (OSError, marks.MarksError) as e:
        marks_error = f"marks.json write failed: {e}"
        log.exception("review tool: %s", marks_error)
        for m, r in valid:
            entry: dict[str, Json] = {
                "unit": m.unit,
                "decision_id": m.decision_id,
                "ok": False,
                "error": marks_error,
            }
            resolved_id = int(r["id"])
            if resolved_id != m.decision_id:
                entry["new_id"] = resolved_id
            m_results[m.unit] = entry
        return marks_error
    for m, _ in valid:
        m_results[m.unit] = {"unit": m.unit, "decision_id": m.decision_id, "ok": True}
    return None


def _apply_marks(
    conn: db.Connection,
    marks_store: marks.Store,
    req: ApplyRequest,
    resolved: dict[int, int],
) -> dict[str, Json]:
    if not req.marks:
        return {"results": [], "error": None}
    conflict_dids = {a.id for a in req.acts if a.retire or a.flip is not None}
    m_results: dict[str, dict[str, Json]] = {}
    candidates: list[tuple[MarkReq, int]] = []
    for m in req.marks:
        if m.decision_id in conflict_dids:
            m_results[m.unit] = {
                "unit": m.unit,
                "decision_id": m.decision_id,
                "ok": False,
                "error": f"conflicts with staged flip/retire on decision {m.decision_id}",
            }
        else:
            candidates.append((m, resolved.get(m.decision_id, m.decision_id)))
    valid = _validate_and_review_marks(conn, candidates, m_results) if candidates else []
    marks_error = _write_marks_file(marks_store, valid, m_results) if valid else None
    return {"results": [m_results[m.unit] for m in req.marks], "error": marks_error}


def apply(
    cfg: config.Config,
    conn: db.Connection,
    marks_store: marks.Store,
    req: ApplyRequest,
) -> dict[str, Json]:
    """Execute a validated `ApplyRequest` over `conn` and `marks_store`, returning per-item results."""
    at = db.now(conn)
    queue_out = _apply_queue(cfg, conn, req.queue)
    acts_out, resolved = _apply_acts(conn, req, at)
    marks_out = _apply_marks(conn, marks_store, req, resolved)
    return {"queue": queue_out, "acts": acts_out, "marks": marks_out}
