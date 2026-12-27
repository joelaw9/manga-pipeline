"""Redesigned question store (Phase 5.1; junk-redesign-spec "Determiners", "What is stored", "Review surfaces").

Owns the `question` workflow table, its `meta` JSON column (schema step `0113_junk_redesign.sql`, D5.1), question
image folders under `paths.candidates`, `decided/` preservation (`keep_decided`), and cleanup (`CLOSED_KEEP` 1 h for
closed rows, `ORPHAN_KEEP_S` 24 h for orphan folders while always sparing `RESERVED_DIRS`: `decided/` and
`infill-audit/`).

Only helpers with callers in `manga_pipeline/` in PR 5.1 live here; PRs 5.2 and 5.3 add `write_decided_images`,
`read_info`, `kept_images`, `open_rows`, and review-run bookkeeping alongside their callers.
"""

import hashlib
import json
import math
import shutil
import time
from collections.abc import Callable, Container, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, NamedTuple, NotRequired, TypedDict, overload

from PIL import Image, ImageDraw

from manga_pipeline import config, db, errors, images, strip
from manga_pipeline.db import sql
from manga_pipeline.junk import canvas, decision_store, marks, sheet_draw
from manga_pipeline.replies import Json

DECIDED = "decided"
INFILL_AUDIT = "infill-audit"
RESERVED_DIRS = frozenset({DECIDED, INFILL_AUDIT})


class QuestionsChanged(errors.RecordRetryError):
    """Raised when an open question changed between `find_open` and `record_questions`."""

    reason = "its questions changed"


UNIT_WIDTH = 1000
CONTEXT_PX = 700
CLOSED_KEEP = timedelta(hours=1)
ORPHAN_KEEP_S = 24 * 3600

_BAR_W = 6
_BAR_LANE = 14
_BOX_W = 4
_PAGE_CONTEXT_H = 800
_PAGE_GAP = 8
_SHEET_LONG_EDGE = 1568
_SHEET_PIXELS = 1_150_000
_EXTRA_KEY_LEN = 3
_BOX_LEN = 4

_QUESTION_COLS = (
    "id, series_key, key_kind, key_value, unsure, offered, reasons, folder, closed_at, "
    "reviews, review_id, review_open, meta"
)


class QuestionMeta(NamedTuple):
    """Non-primary lookup keys stored on `question.meta` so `junk decide` stays DB-only and atomic (D5.1)."""

    unit_kind: str
    found_by: str | None = None
    extra_keys: tuple[decision_store.KeySpec, ...] = ()
    spot_reps: tuple[str, ...] = ()


class QuestionRow(NamedTuple):
    """1 row of `question` with `reasons` and `meta` decoded."""

    id: int
    series_key: str
    key_kind: str
    key_value: str
    unsure: bool
    offered: bool
    reasons: tuple[str, ...]
    folder: str
    closed_at: str | None
    reviews: int
    review_id: str | None
    review_open: int
    meta: QuestionMeta


class QuestionDraft(NamedTuple):
    """Inputs for `open_or_join` to open a new `question` or merge into an existing open one."""

    series_key: str
    key_kind: str
    key_value: str
    reasons: tuple[str, ...]
    folder: str
    meta: QuestionMeta
    offered: bool = False
    unsure: bool = False


class QuestionPosition(TypedDict):
    """Where a question's unit sits in the chapter canvas (D58 `info.json` snapshot)."""

    chapter: int
    page: int
    rows: list[int]
    box: list[int] | None
    height: int | None


class QuestionRemovedRange(TypedDict):
    """1 already-removed row range shown washed grey in a question's `context.png`."""

    start: int
    end: int
    label: str


class QuestionInfo(TypedDict):
    """Open-time visual and D58 training snapshot written to `<folder>/info.json` (never read by `junk decide`)."""

    series: str
    unit_kind: str
    ground: str
    zone: str
    reasons: list[str]
    text: str
    wording: str | None
    unit_height: int | None
    chapters: int
    position: QuestionPosition
    removed: list[QuestionRemovedRange]
    cited: list[int]
    page_end: str | None
    semantic_own_series: bool


class DecidedInfo(TypedDict):
    """Snapshot metadata written to `<paths.candidates>/decided/<name>/info.json` for geometry decisions."""

    series: str
    kind: str
    command: str
    chapter: int | None
    file: NotRequired[int]
    page: int
    box: list[int]
    rows: list[int] | None


class ActiveOfferState(NamedTuple):
    """Latest active `offer.offered_at` for 1 D18-watched waited chapter+question pair."""

    latest_offered_at: str


class InfoHint(NamedTuple):
    """Typed target hint parsed from `<paths.candidates>/decided/<name>/info.json` (supports legacy shape)."""

    unit_kind: str | None
    kind: str | None
    zone: str | None
    where: str | None
    page: int | None
    rows: tuple[int, int] | None
    canvas_height: int | None
    origin_chapter: int | None
    origin_file: int | None
    is_decided: bool


def _key_md5(value: str) -> str:
    return hashlib.md5(value.encode("utf-8"), usedforsecurity=False).hexdigest()


def _parse_reasons(raw_text: str) -> tuple[str, ...]:
    raw: Json = json.loads(raw_text)
    if not isinstance(raw, list) or not all(isinstance(v, str) for v in raw):
        msg = f"question.reasons must be a JSON array of strings, got {type(raw).__name__}"
        raise ValueError(msg)
    return tuple(v for v in raw if isinstance(v, str))


def _parse_extra_key(item: Json) -> decision_store.KeySpec:
    if not isinstance(item, list) or len(item) != _EXTRA_KEY_LEN:
        msg = f"question.meta.extra_keys entries must be [kind, value, height], got {item!r}"
        raise ValueError(msg)
    kind, value, height = item[0], item[1], item[2]
    if kind not in decision_store.KEY_KINDS or not isinstance(value, str):
        msg = f"invalid extra_key entry: {item!r}"
        raise ValueError(msg)
    if height is not None and (isinstance(height, bool) or not isinstance(height, int) or height <= 0):
        msg = f"invalid extra_key height: {height!r}"
        raise ValueError(msg)
    return decision_store.KeySpec(kind, value, height)


def _parse_meta(raw_text: str) -> QuestionMeta:
    raw: Json = json.loads(raw_text)
    if not isinstance(raw, dict):
        msg = f"question.meta must be a JSON object, got {type(raw).__name__}"
        raise ValueError(msg)
    if not raw:
        return QuestionMeta(unit_kind="block")
    if "unit_kind" not in raw:
        msg = f"question.meta non-empty object must include 'unit_kind', got {raw!r}"
        raise ValueError(msg)
    unit_kind = raw["unit_kind"]
    if not isinstance(unit_kind, str) or unit_kind not in decision_store.UNIT_KINDS:
        msg = f"question.meta.unit_kind must be one of {decision_store.UNIT_KINDS}, got {unit_kind!r}"
        raise ValueError(msg)
    found_by = raw.get("found_by")
    if found_by is not None and (not isinstance(found_by, str) or found_by not in decision_store.FOUND_BY):
        msg = f"question.meta.found_by must be one of {decision_store.FOUND_BY} or None, got {found_by!r}"
        raise ValueError(msg)
    raw_extra = raw.get("extra_keys", [])
    if not isinstance(raw_extra, list):
        msg = f"question.meta.extra_keys must be a list, got {type(raw_extra).__name__}"
        raise ValueError(msg)
    extra_keys = tuple(_parse_extra_key(item) for item in raw_extra)
    raw_reps = raw.get("spot_reps", [])
    if not isinstance(raw_reps, list) or not all(isinstance(v, str) for v in raw_reps):
        msg = f"question.meta.spot_reps must be a list of strings, got {type(raw_reps).__name__}"
        raise ValueError(msg)
    spot_reps = tuple(v for v in raw_reps if isinstance(v, str))
    return QuestionMeta(unit_kind=unit_kind, found_by=found_by, extra_keys=extra_keys, spot_reps=spot_reps)


def _meta_json(meta: QuestionMeta) -> str:
    payload: dict[str, object] = {
        "unit_kind": meta.unit_kind,
        "found_by": meta.found_by,
        "extra_keys": [[k.key_kind, k.key_value, k.unit_height] for k in meta.extra_keys],
        "spot_reps": list(meta.spot_reps),
    }
    return json.dumps(payload, ensure_ascii=False)


def _row_from_db(raw: db.Row) -> QuestionRow:
    return QuestionRow(
        id=int(raw[0]),
        series_key=str(raw[1]),
        key_kind=str(raw[2]),
        key_value=str(raw[3]),
        unsure=bool(raw[4]),
        offered=bool(raw[5]),
        reasons=_parse_reasons(str(raw[6])),
        folder=str(raw[7]),
        closed_at=None if raw[8] is None else str(raw[8]),
        reviews=int(raw[9]),
        review_id=None if raw[10] is None else str(raw[10]),
        review_open=int(raw[11]),
        meta=_parse_meta(str(raw[12])),
    )


def _validate_draft(draft: QuestionDraft) -> None:
    if not draft.series_key:
        msg = "question series_key must be non-empty"
        raise ValueError(msg)
    if draft.key_kind not in decision_store.KEY_KINDS:
        msg = f"invalid question key_kind: {draft.key_kind!r}"
        raise ValueError(msg)
    if draft.meta.unit_kind not in decision_store.UNIT_KINDS:
        msg = f"invalid question unit_kind: {draft.meta.unit_kind!r}"
        raise ValueError(msg)
    if draft.meta.found_by is not None and draft.meta.found_by not in decision_store.FOUND_BY:
        msg = f"invalid question found_by: {draft.meta.found_by!r}"
        raise ValueError(msg)


def folder_name(chapter_id: int, claim_count: int, unit_id: int) -> str:
    """Return the unique folder name for 1 question's images under `paths.candidates`."""
    return f"q-{chapter_id}-{claim_count}-{unit_id}"


def folder(cfg: config.Config, name: str) -> Path:
    """Return the path of a question's image folder under `paths.candidates`."""
    return config.abs_path(cfg["paths"]["candidates"]) / name


def decided_folder_name(series_key: str, kind: str, key_value: str, tag: str) -> str:
    """Return a unique folder name under `paths.candidates/decided/` for a decided geometry snapshot."""
    digest = hashlib.sha256(f"{series_key}|{kind}|{key_value}|{tag}".encode()).hexdigest()[:12]
    return f"d-{kind}-{tag}-{digest}"


def write_decided_images(
    target: config.Config | Path,
    name: str,
    unit_im: Image.Image,
    context_im: Image.Image,
    info: QuestionInfo | DecidedInfo,
) -> Path:
    """Write `unit.png`, `context.png`, and `info.json` under `target/<name>/` (or `<candidates>/decided/<name>/`)."""
    base = target if isinstance(target, Path) else config.abs_path(target["paths"]["candidates"]) / DECIDED
    dest = base / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    try:
        images.save_png(fit_unit(unit_im), dest / "unit.png")
        images.save_png(fit_unit(context_im), dest / "context.png")
        (dest / "info.json").write_bytes(json.dumps(info, ensure_ascii=False, indent=1).encode("utf-8"))
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return dest


def _keys_match(key_kind: str, a: str, b: str) -> bool:
    if a == b:
        return True
    if key_kind == "signature":
        try:
            sa, sb = images.sig_from_str(a), images.sig_from_str(b)
        except ValueError:
            return False
        return not images.unsignable(sa) and not images.unsignable(sb) and images.matches(sa, sb)
    if key_kind == "template":
        try:
            ta, tb = marks.Template.from_key(a), marks.Template.from_key(b)
        except (ValueError, OSError):
            return False
        return bool(marks.same_variant(ta, tb))
    return False


def find_open(conn: db.Connection, series_key: str, key_kind: str, key_value: str) -> QuestionRow | None:
    """Return the open `question` of `series_key` matching `(key_kind, key_value)` (exact or near), or None."""
    exact = conn.execute(
        sql.SQL(
            """SELECT {} FROM question
            WHERE series_key = %s AND key_kind = %s AND md5(key_value) = md5(%s)
              AND key_value = %s AND closed_at IS NULL
            LIMIT 1"""
        ).format(sql.SQL(_QUESTION_COLS)),
        (series_key, key_kind, key_value, key_value),
    ).fetchone()
    if exact is not None:
        return _row_from_db(exact)
    if key_kind == "wording":
        return None
    rows = conn.execute(
        sql.SQL(
            """SELECT {} FROM question
            WHERE series_key = %s AND key_kind = %s AND closed_at IS NULL
            ORDER BY id"""
        ).format(sql.SQL(_QUESTION_COLS)),
        (series_key, key_kind),
    ).fetchall()
    for raw in rows:
        row = _row_from_db(raw)
        if _keys_match(key_kind, row.key_value, key_value):
            return row
    return None


def _merge_meta(existing: QuestionMeta, incoming: QuestionMeta) -> QuestionMeta:
    """Merge `meta` monotonically on join: keep opener's `unit_kind`/`found_by`, ordered union of keys & reps."""
    extra_keys = tuple(dict.fromkeys([*existing.extra_keys, *incoming.extra_keys]))
    spot_reps = tuple(dict.fromkeys([*existing.spot_reps, *incoming.spot_reps]))
    return QuestionMeta(
        unit_kind=existing.unit_kind,
        found_by=existing.found_by if existing.found_by is not None else incoming.found_by,
        extra_keys=extra_keys,
        spot_reps=spot_reps,
    )


def open_or_join(conn: db.Connection, draft: QuestionDraft, at: str) -> tuple[QuestionRow, bool]:
    """Open a new `question` or monotonically merge into a matching open one; return `(row, is_new)`."""
    db.require_transaction(conn, "open_or_join")
    _validate_draft(draft)
    existing = find_open(conn, draft.series_key, draft.key_kind, draft.key_value)
    if existing is not None:
        reasons = tuple(dict.fromkeys([*existing.reasons, *draft.reasons]))
        offered = existing.offered or draft.offered
        unsure = existing.unsure or draft.unsure
        meta = _merge_meta(existing.meta, draft.meta)
        if (reasons, offered, unsure, meta) != (existing.reasons, existing.offered, existing.unsure, existing.meta):
            conn.execute(
                """UPDATE question SET reasons = %s, offered = %s, unsure = %s, meta = %s
                WHERE id = %s""",
                (json.dumps(list(reasons)), offered, unsure, _meta_json(meta), existing.id),
            )
        return (
            existing._replace(reasons=reasons, offered=offered, unsure=unsure, meta=meta),
            False,
        )
    # No open row matches; inserting is safe under `question_open_unit` (partial unique WHERE closed_at IS NULL).
    raw = db.one_row(
        conn,
        sql.SQL(
            """INSERT INTO question
                (series_key, key_kind, key_value, unsure, offered, reasons, folder, created_at, meta)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING {}"""
        ).format(sql.SQL(_QUESTION_COLS)),
        (
            draft.series_key,
            draft.key_kind,
            draft.key_value,
            draft.unsure,
            draft.offered,
            json.dumps(list(draft.reasons)),
            draft.folder,
            at,
            _meta_json(draft.meta),
        ),
    )
    return _row_from_db(raw), True


def open_by_ids(conn: db.Connection, question_ids: Sequence[int]) -> list[QuestionRow]:
    """Return `QuestionRow`s for `question_ids` ordered by id."""
    if not question_ids:
        return []
    rows = conn.execute(
        sql.SQL("SELECT {} FROM question WHERE id = ANY(%s) ORDER BY id").format(sql.SQL(_QUESTION_COLS)),
        (list(question_ids),),
    ).fetchall()
    return [_row_from_db(r) for r in rows]


_WAITED_FILTER = "c.stage = 'junk' AND c.status <> 'done'"


def waited_on(conn: db.Connection) -> set[int]:
    """Return every question id listed in `scan.questions` of an open junk chapter (`status <> 'done'`)."""
    rows = conn.execute(
        sql.SQL(
            """SELECT e.val::bigint
            FROM chapter c
            JOIN scan s ON s.chapter_id = c.id
            CROSS JOIN LATERAL jsonb_array_elements_text(s.questions::jsonb) AS e(val)
            WHERE {}"""
        ).format(sql.SQL(_WAITED_FILTER))
    ).fetchall()
    return {int(r[0]) for r in rows}


def _spot_match(decisions: decision_store.Decisions, row: QuestionRow) -> decision_store.DecisionMatch | None:
    reps = row.meta.spot_reps or (row.key_value,)
    best: decision_store.DecisionMatch | None = None
    for rep in reps:
        try:
            tpl = marks.Template.from_key(rep)
        except (ValueError, OSError):
            continue
        m = decisions.decide_unit("spot", spot=tpl)
        if m is not None and (best is None or m.row.nature == "content"):
            best = m
    return best


def _sig_match(decisions: decision_store.Decisions, row: QuestionRow) -> decision_store.DecisionMatch | None:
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
    m = decisions.decide_unit(row.meta.unit_kind, sig=sig, wording=wording, unit_height=unit_height)
    if m is not None:
        return m
    for ek in row.meta.extra_keys:
        if ek.key_kind != "signature":
            continue
        try:
            esig = images.sig_from_str(ek.key_value)
        except ValueError:
            continue
        em = decisions.decide_unit("block", sig=esig, wording=wording, unit_height=unit_height)
        if em is not None:
            return em
    return None


def _question_match(decisions: decision_store.Decisions, row: QuestionRow) -> decision_store.DecisionMatch | None:
    if row.key_kind == "template" and row.meta.found_by == "spot":
        return _spot_match(decisions, row)
    if row.key_kind == "signature":
        return _sig_match(decisions, row)
    return None


def active_d18_offers(conn: db.Connection, question_ids: Sequence[int]) -> dict[int, ActiveOfferState]:
    """Return latest `offer.offered_at` across open junk chapters for each D18 `offered AND unsure` question."""
    if not question_ids:
        return {}
    rows = conn.execute(
        sql.SQL(
            """SELECT e.val::bigint AS qid, max(o.offered_at) AS latest
            FROM chapter c
            JOIN scan s ON s.chapter_id = c.id
            JOIN offer o ON o.chapter_id = c.id AND o.content_digest = c.content_digest
            CROSS JOIN LATERAL jsonb_array_elements_text(s.questions::jsonb) AS e(val)
            WHERE {} AND e.val::bigint = ANY(%s)
            GROUP BY e.val::bigint"""
        ).format(sql.SQL(_WAITED_FILTER)),
        (list(question_ids),),
    ).fetchall()
    return {int(r[0]): ActiveOfferState(str(r[1])) for r in rows if r[1] is not None}


def _matches_open_rule(
    row: QuestionRow,
    decisions: decision_store.Decisions,
    offer_state: ActiveOfferState | None,
) -> bool:
    m = _question_match(decisions, row)
    if m is None:
        return True
    if row.offered and row.unsure and m.row.nature == "content" and offer_state is not None:
        return m.row.decided_at < offer_state.latest_offered_at
    return False


def is_open(
    row: QuestionRow,
    decisions: decision_store.Decisions,
    *,
    offer_state: ActiveOfferState | None = None,
) -> bool:
    """Return whether `row` is still open against `decisions` (preserving D18 refused-offer questions)."""
    if row.closed_at is not None:
        return False
    return _matches_open_rule(row, decisions, offer_state)


def keep_decided(cfg: config.Config, conn: db.Connection) -> int:
    """Move top-level folders named by `decision.images` (and no `question.folder`) into `decided/`; return count."""
    root = config.abs_path(cfg["paths"]["candidates"])
    if not root.is_dir():
        return 0
    folders = [e.name for e in root.iterdir() if e.is_dir() and e.name not in RESERVED_DIRS]
    if not folders:
        return 0
    named = [
        str(r[0])
        for r in conn.execute(
            """SELECT DISTINCT d.images FROM decision d WHERE d.images = ANY(%s)
            AND NOT EXISTS (SELECT 1 FROM question q WHERE q.folder = d.images)""",
            (folders,),
        ).fetchall()
    ]
    decided = root / DECIDED
    if named:
        decided.mkdir(exist_ok=True)
    for name in named:
        if (decided / name).exists():
            shutil.rmtree(root / name)
        else:
            (root / name).rename(decided / name)
    return len(named)


def _remove_orphans(root: Path, named: Container[str]) -> None:
    """Remove folders in `root` not in `named` older than `ORPHAN_KEEP_S`, sparing `RESERVED_DIRS`."""
    if not root.is_dir():
        return
    old = time.time() - ORPHAN_KEEP_S
    for entry in root.iterdir():
        if entry.name in RESERVED_DIRS:
            continue
        if entry.is_dir() and entry.name not in named and entry.stat().st_mtime < old:
            shutil.rmtree(entry)


def _plan_cleanup(
    all_rows: Sequence[QuestionRow],
    waited: set[int],
    cutoff: str,
    lookup: Callable[[str], decision_store.Decisions],
    offer_states: dict[int, ActiveOfferState],
) -> tuple[list[int], list[int], list[QuestionRow]]:
    stamp: list[int] = []
    closed_active: list[QuestionRow] = []
    gone: list[QuestionRow] = []
    surviving_open_keys: set[tuple[str, str, str]] = set()
    for row in all_rows:
        if row.review_open:
            if row.closed_at is None:
                surviving_open_keys.add((row.series_key, row.key_kind, _key_md5(row.key_value)))
            continue
        active_now = row.id in waited and _matches_open_rule(row, lookup(row.series_key), offer_states.get(row.id))
        if active_now:
            if row.closed_at is None:
                surviving_open_keys.add((row.series_key, row.key_kind, _key_md5(row.key_value)))
            else:
                closed_active.append(row)
        elif row.closed_at is None:
            stamp.append(row.id)
        elif row.closed_at <= cutoff:
            gone.append(row)
    unstamp: list[int] = []
    for row in closed_active:
        k = (row.series_key, row.key_kind, _key_md5(row.key_value))
        # Guard `question_open_unit`: never unstamp if a surviving open row owns the key.
        if k not in surviving_open_keys:
            unstamp.append(row.id)
            surviving_open_keys.add(k)
    return stamp, unstamp, gone


def cleanup(cfg: config.Config, conn: db.Connection) -> int:
    """Close answered questions, guard `question_open_unit` on reopen, delete >1 h closed, sweep >24 h orphans.

    Always preserves `RESERVED_DIRS` (`decided/` and `infill-audit/`). Returns how many closed rows were deleted.
    """
    with db.transaction(conn):
        now = db.now(conn)
        cutoff = (datetime.fromisoformat(now) - CLOSED_KEEP).isoformat(timespec="seconds")
        all_rows = [
            _row_from_db(r)
            for r in conn.execute(sql.SQL("SELECT {} FROM question").format(sql.SQL(_QUESTION_COLS))).fetchall()
        ]
        offer_states = active_d18_offers(conn, [r.id for r in all_rows if r.offered and r.unsure])
        stamp, unstamp, gone = _plan_cleanup(
            all_rows, waited_on(conn), cutoff, decision_store.by_series(conn), offer_states
        )
        conn.execute("UPDATE question SET closed_at = %s WHERE id = ANY(%s)", (now, stamp))
        conn.execute("UPDATE question SET closed_at = NULL WHERE id = ANY(%s)", (unstamp,))
        conn.execute("DELETE FROM question WHERE id = ANY(%s)", ([r.id for r in gone],))
        named = {str(r[0]) for r in conn.execute("SELECT folder FROM question").fetchall()}
        named |= {str(r[0]) for r in conn.execute("SELECT folder FROM junk_candidate").fetchall()}
        named |= {str(r[0]) for r in conn.execute("SELECT images FROM decision WHERE images IS NOT NULL").fetchall()}
        named |= {
            str(r[0]) for r in conn.execute("SELECT images FROM junk_decision WHERE images IS NOT NULL").fetchall()
        }
    root = config.abs_path(cfg["paths"]["candidates"])
    keep_decided(cfg, conn)
    for row in gone:
        shutil.rmtree(root / row.folder, ignore_errors=True)
    _remove_orphans(root, named)
    return len(gone)


def fit_unit(im: Image.Image, width: int = UNIT_WIDTH) -> Image.Image:
    """Return `im` scaled down to at most `width` px wide (matching stored question & `decided/` images)."""
    if im.width <= width:
        return im
    return im.resize((width, max(1, round(im.height * width / im.width))))


def _px(size: float) -> int:
    return max(1, int(size + 1e-6))


def render_strip_context(
    im: Image.Image,
    window: strip.Rows,
    unit_rows: strip.Rows,
    removed: Sequence[QuestionRemovedRange],
) -> Image.Image:
    """Render a strip question's context image with removed ranges washed grey and the unit marked red."""
    labelled = [((r["start"], r["end"]), r["label"]) for r in removed]
    right = sheet_draw.lane_width([t for _, t in labelled]) if labelled else 0
    w, h = im.size
    lanes = _BAR_LANE + right
    by_area = (math.sqrt((lanes * h) ** 2 + 4 * w * h * _SHEET_PIXELS) - lanes * h) / (2 * w * h)
    scale = min(1.0, (UNIT_WIDTH - lanes) / w, _SHEET_LONG_EDGE / h, by_area)
    pg = sheet_draw.SheetPage(window[0], window[1], scale, _px(h * scale))
    strip_im = im.convert("RGB").resize((_px(w * scale), pg.height))
    if labelled:
        sorted_ranges = sorted(r for r, _ in labelled)
        merged: list[tuple[int, int]] = []
        for a, b in sorted_ranges:
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        strip_im = sheet_draw.washed(strip_im, pg, merged)
    out = Image.new("RGB", (_BAR_LANE + strip_im.width + right, pg.height), "white")
    out.paste(strip_im, (_BAR_LANE, 0))
    draw = ImageDraw.Draw(out)
    x0 = (_BAR_LANE - _BAR_W) // 2
    y0, y1 = pg.span(unit_rows[0], unit_rows[1])
    draw.rectangle((x0, y0, x0 + _BAR_W - 1, y1), fill=sheet_draw.RED)
    sheet_draw.removed_labels(draw, pg, labelled, _BAR_LANE + strip_im.width)
    return out


def wash_canvas_ranges(
    im: Image.Image,
    lp: canvas.CanvasPage,
    removed: Sequence[QuestionRemovedRange],
) -> Image.Image:
    """Wash any `removed` canvas row ranges overlapping `lp` grey onto a copy of `im` (merged, non-overlapping)."""
    pbot = lp["top"] + lp["th"]
    if not removed or lp["th"] <= 0:
        return im
    overlapping = sorted(
        (max(lp["top"], r["start"]), min(pbot, r["end"])) for r in removed if r["end"] > lp["top"] and r["start"] < pbot
    )
    if not overlapping:
        return im
    merged: list[tuple[int, int]] = []
    for a, b in overlapping:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    pg = sheet_draw.SheetPage(lp["top"], pbot, im.height / lp["th"], im.height)
    return sheet_draw.washed(im.copy(), pg, merged)


def render_page_context(
    cv: canvas.Canvas,
    page_index: int,
    box: Sequence[int] | None = None,
    *,
    page_im: Image.Image | None = None,
    removed: Sequence[QuestionRemovedRange] = (),
) -> Image.Image:
    """Render page `page_index` among its canvas neighbours, washing removed ranges grey and outlining the unit red."""
    pos = next((i for i, lp in enumerate(cv.pages) if lp["page"] == page_index), None)
    if pos is None:
        msg = f"page {page_index} not in canvas"
        raise ValueError(msg)
    indices = [i for i in (pos - 1, pos, pos + 1) if 0 <= i < len(cv.pages)]
    near: list[tuple[int, canvas.CanvasPage, Image.Image]] = []
    target_h = 1
    for i in indices:
        lp = cv.pages[i]
        im = page_im if (i == pos and page_im is not None) else images.open_flat(Path(lp["path"]))[0].convert("RGB")
        if i == pos:
            target_h = im.height
        near.append((i, lp, im))
    gaps = _PAGE_GAP * (len(near) - 1)
    h = _px(min(_PAGE_CONTEXT_H, (UNIT_WIDTH - gaps) / sum(im.width / im.height for _, _, im in near)))
    resized = [(i, lp, im.resize((_px(im.width * h / im.height), h))) for i, lp, im in near]
    out = Image.new("RGB", (sum(im.width for _, _, im in resized) + gaps, h), "white")
    draw = ImageDraw.Draw(out)
    x = 0
    for i, lp, im in resized:
        out.paste(wash_canvas_ranges(im, lp, removed), (x, 0))
        if i == pos:
            scale = h / max(1, target_h)
            x0, y0, x1, y1 = (
                [round(v * scale) for v in box] if box is not None and len(box) == _BOX_LEN else [0, 0, im.width, h]
            )
            draw.rectangle((x + x0, y0, x + max(x0, x1 - 1), max(y0, y1 - 1)), outline=sheet_draw.RED, width=_BOX_W)
        x += im.width + _PAGE_GAP
    return out


def write_images(
    cfg: config.Config, name: str, unit_im: Image.Image, context_im: Image.Image, info: QuestionInfo
) -> Path:
    """Write `unit.png`, `context.png`, and `info.json` under `<paths.candidates>/<name>/`, cleaning partial output."""
    dest = folder(cfg, name)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    try:
        images.save_png(fit_unit(unit_im), dest / "unit.png")
        images.save_png(fit_unit(context_im), dest / "context.png")
        (dest / "info.json").write_bytes(json.dumps(info, ensure_ascii=False, indent=1).encode("utf-8"))
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return dest


def _require_str(raw: dict[str, Json], field: str, path: Path) -> str:
    val = raw.get(field)
    if not isinstance(val, str):
        msg = f"{path}: field {field!r} must be a string, got {type(val).__name__}"
        raise ValueError(msg)
    return val


def _require_int(raw: dict[str, Json], field: str, path: Path) -> int:
    val = raw.get(field)
    if isinstance(val, bool) or not isinstance(val, int):
        msg = f"{path}: field {field!r} must be an int, got {type(val).__name__}"
        raise ValueError(msg)
    return val


def _require_int_list(raw: Json, label: str, path: Path) -> list[int]:
    if not isinstance(raw, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in raw):
        msg = f"{path}: {label} must be a list of ints"
        raise ValueError(msg)
    return [int(v) for v in raw if isinstance(v, int) and not isinstance(v, bool)]


def _parse_decided_info(raw: dict[str, Json], path: Path) -> DecidedInfo:
    kind = _require_str(raw, "kind", path)
    if kind not in ("cut", "paint"):
        msg = f"{path}: decided info kind must be 'cut' or 'paint', got {kind!r}"
        raise ValueError(msg)
    rows_raw = raw.get("rows")
    rows = None if rows_raw is None else _require_int_list(rows_raw, "rows", path)
    ch_raw = raw.get("chapter")
    if ch_raw is not None and type(ch_raw) is not int:
        msg = f"{path}: 'chapter' must be an int or null"
        raise ValueError(msg)
    out: DecidedInfo = {
        "series": _require_str(raw, "series", path),
        "kind": kind,
        "command": _require_str(raw, "command", path),
        "chapter": ch_raw if type(ch_raw) is int else None,
        "page": _require_int(raw, "page", path),
        "box": _require_int_list(raw.get("box"), "box", path),
        "rows": rows,
    }
    if "file" in raw and raw["file"] is not None:
        out["file"] = _require_int(raw, "file", path)
    return out


def _parse_question_info(raw: dict[str, Json], path: Path) -> QuestionInfo:
    series = _require_str(raw, "series", path)
    unit_kind = _require_str(raw, "unit_kind", path)
    text = _require_str(raw, "text", path)
    reasons_raw = raw.get("reasons")
    if not isinstance(reasons_raw, list) or not all(isinstance(v, str) for v in reasons_raw):
        msg = f"{path}: 'reasons' must be a list of strings"
        raise ValueError(msg)
    pos_raw = raw.get("position")
    if not isinstance(pos_raw, dict):
        msg = f"{path}: 'position' must be a JSON object"
        raise ValueError(msg)
    height_raw = pos_raw.get("height")
    if height_raw is not None and (not isinstance(height_raw, int) or isinstance(height_raw, bool)):
        msg = f"{path}: position.height must be an int or null"
        raise ValueError(msg)
    box_raw = pos_raw.get("box")
    pos: QuestionPosition = {
        "chapter": _require_int(pos_raw, "chapter", path),
        "page": _require_int(pos_raw, "page", path),
        "rows": _require_int_list(pos_raw.get("rows"), "position.rows", path),
        "box": None if box_raw is None else _require_int_list(box_raw, "position.box", path),
        "height": height_raw if isinstance(height_raw, int) and not isinstance(height_raw, bool) else None,
    }
    wording_raw = raw.get("wording")
    wording = wording_raw if isinstance(wording_raw, str) else None
    uh_raw = raw.get("unit_height")
    unit_height = uh_raw if isinstance(uh_raw, int) and not isinstance(uh_raw, bool) else None
    chapters_raw = raw.get("chapters", 0)
    chapters = chapters_raw if isinstance(chapters_raw, int) and not isinstance(chapters_raw, bool) else 0
    removed_raw = raw.get("removed", [])
    removed: list[QuestionRemovedRange] = (
        [
            {
                "start": _require_int(item, "start", path),
                "end": _require_int(item, "end", path),
                "label": _require_str(item, "label", path),
            }
            for item in removed_raw
            if isinstance(item, dict)
        ]
        if isinstance(removed_raw, list)
        else []
    )
    cited_raw = raw.get("cited", [])
    cited = _require_int_list(cited_raw, "cited", path) if isinstance(cited_raw, list) else []
    ground_raw = raw.get("ground")
    ground = ground_raw if isinstance(ground_raw, str) else "own"
    zone_raw = raw.get("zone")
    zone = zone_raw if isinstance(zone_raw, str) else "body"
    page_end_raw = raw.get("page_end")
    if page_end_raw is not None and not isinstance(page_end_raw, str):
        msg = f"{path}: page_end must be a string or null"
        raise ValueError(msg)
    own_sem_raw = raw.get("semantic_own_series", False)
    if not isinstance(own_sem_raw, bool):
        msg = f"{path}: semantic_own_series must be a bool"
        raise ValueError(msg)
    return {
        "series": series,
        "unit_kind": unit_kind,
        "ground": ground,
        "zone": zone,
        "reasons": [str(v) for v in reasons_raw],
        "text": text,
        "wording": wording,
        "unit_height": unit_height,
        "chapters": chapters,
        "position": pos,
        "removed": removed,
        "cited": cited,
        "page_end": page_end_raw if isinstance(page_end_raw, str) else None,
        "semantic_own_series": own_sem_raw,
    }


def _int_or_none(value: Json) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _row_pair_or_none(value: Json) -> tuple[int, int] | None:
    pair_len = 2
    if isinstance(value, list) and len(value) == pair_len:
        a, b = _int_or_none(value[0]), _int_or_none(value[1])
        if a is not None and b is not None:
            return (a, b)
    return None


def _parse_info_hint(raw: dict[str, Json]) -> InfoHint:
    pos = raw.get("position")
    pos_dict = pos if isinstance(pos, dict) else None
    src = pos_dict if pos_dict is not None else raw
    unit_kind = raw.get("unit_kind")
    kind = raw.get("kind")
    zone = raw.get("zone")
    where = pos_dict.get("where") if pos_dict is not None else None
    is_decided = pos_dict is None and kind in ("cut", "paint")
    return InfoHint(
        unit_kind=unit_kind if isinstance(unit_kind, str) else None,
        kind=kind if isinstance(kind, str) else None,
        zone=zone if isinstance(zone, str) else None,
        where=where if isinstance(where, str) else None,
        page=_int_or_none(src.get("page")),
        rows=_row_pair_or_none(src.get("rows")),
        canvas_height=_int_or_none(src.get("height")),
        origin_chapter=_int_or_none(pos_dict.get("chapter") if pos_dict is not None else raw.get("chapter")),
        origin_file=_int_or_none(raw.get("file")) if pos_dict is None else None,
        is_decided=is_decided,
    )


@overload
def read_info(dest: Path, *, hint: Literal[False] = False) -> QuestionInfo | DecidedInfo: ...


@overload
def read_info(dest: Path, *, hint: Literal[True]) -> InfoHint: ...


def read_info(dest: Path, *, hint: bool = False) -> QuestionInfo | DecidedInfo | InfoHint:
    """Read `<dest>/info.json`, validating `QuestionInfo`/`DecidedInfo` or returning a typed `InfoHint`."""
    path = dest / "info.json"
    raw: Json = json.loads(path.read_bytes())
    if not isinstance(raw, dict):
        msg = f"{path}: expected a JSON object, got {type(raw).__name__}"
        raise ValueError(msg)
    if hint:
        return _parse_info_hint(raw)
    if "position" in raw and "unit_kind" in raw:
        return _parse_question_info(raw, path)
    if raw.get("kind") in ("cut", "paint"):
        return _parse_decided_info(raw, path)
    msg = f"{path}: unrecognized info.json shape (expected QuestionInfo or DecidedInfo)"
    raise ValueError(msg)


def kept_images(cfg: config.Config, name: str | None) -> str:
    """Return the path of a decision's kept image folder (`decided/<name>` or `<name>`), or `'none'`."""
    if not name:
        return "none"
    root = config.abs_path(cfg["paths"]["candidates"])
    for base in (root / DECIDED, root):
        dest = (base / name).resolve()
        if dest.is_relative_to(base.resolve()) and (dest / "unit.png").is_file():
            return str(dest)
    return "none"


def open_rows(conn: db.Connection) -> list[QuestionRow]:
    """Return open, waited-on, undecided `question` rows (honoring D18), ordered by `reviews, created_at, id`."""
    waited = waited_on(conn)
    if not waited:
        return []
    raw_rows = conn.execute(
        sql.SQL(
            """SELECT {} FROM question
            WHERE closed_at IS NULL AND id = ANY(%s)
            ORDER BY reviews, created_at, id"""
        ).format(sql.SQL(_QUESTION_COLS)),
        (sorted(waited),),
    ).fetchall()
    rows = [_row_from_db(r) for r in raw_rows]
    if not rows:
        return []
    offer_states = active_d18_offers(conn, [r.id for r in rows if r.offered and r.unsure])
    idx = decision_store.index(conn)
    lookups: dict[str, decision_store.Decisions] = {}
    out: list[QuestionRow] = []
    for row in rows:
        dec = lookups.get(row.series_key)
        if dec is None:
            dec = decision_store.Decisions.of_index(idx, row.series_key)
            lookups[row.series_key] = dec
        if is_open(row, dec, offer_state=offer_states.get(row.id)):
            out.append(row)
    return out


def waiting_chapters(conn: db.Connection, question_ids: Sequence[int]) -> dict[int, list[int]]:
    """Return `{question_id: sorted waiting chapter ids}` across open junk chapters in 1 query."""
    if not question_ids:
        return {}
    rows = conn.execute(
        sql.SQL(
            """SELECT e.val::bigint, array_agg(DISTINCT c.id ORDER BY c.id)
            FROM chapter c
            JOIN scan s ON s.chapter_id = c.id
            CROSS JOIN LATERAL jsonb_array_elements_text(s.questions::jsonb) AS e(val)
            WHERE {} AND e.val::bigint = ANY(%s)
            GROUP BY e.val::bigint"""
        ).format(sql.SQL(_WAITED_FILTER)),
        (list(question_ids),),
    ).fetchall()
    return {int(qid): [int(c) for c in cids] for qid, cids in rows}


def waiting_counts(conn: db.Connection, question_ids: Sequence[int]) -> dict[int, int]:
    """Return `{question_id: waiting chapter count}` across open junk chapters in 1 query."""
    return {qid: len(chs) for qid, chs in waiting_chapters(conn, question_ids).items()}


def mark_review_open(conn: db.Connection, review_id: str, question_ids: Sequence[int]) -> None:
    """Mark `question_ids` as listed under `review_id` (`review_open = 1`)."""
    db.require_transaction(conn, "mark_review_open")
    if not question_ids:
        return
    conn.execute(
        "UPDATE question SET review_id = %s, review_open = 1 WHERE id = ANY(%s)",
        (review_id, list(question_ids)),
    )


def finish_review(
    conn: db.Connection,
    review_id: str,
    *,
    ran: bool,
    review_limit: int,
) -> tuple[int, int]:
    """Close `review_open` for `review_id`; when `ran=True`, increment `reviews` and mark `unsure` at `review_limit`."""
    db.require_transaction(conn, "finish_review")
    if not ran:
        conn.execute("UPDATE question SET review_open = 0 WHERE review_id = %s AND review_open = 1", (review_id,))
        return 0, 0
    rows = conn.execute(
        """UPDATE question
        SET reviews = reviews + 1,
            review_open = 0,
            unsure = unsure OR (closed_at IS NULL AND (reviews + 1) >= %s)
        WHERE review_id = %s AND review_open = 1
        RETURNING unsure""",
        (review_limit, review_id),
    ).fetchall()
    return len(rows), sum(bool(r[0]) for r in rows)
