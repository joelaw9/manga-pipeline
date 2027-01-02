"""Chapter edit schema, validation, normalization, and junk measure (SPEC "Junk decisions", The chapter edit).

Canonical JSON document stored at `dossier.document["edit"]`:
    {"version": 1, "ops": [...]}

All coordinates are in native page pixels `[0, w] x [0, h]`, naming pages by download index. Imports only stdlib,
`images`, and `replies.Json` (never `strip`, avoiding a `strip -> measures -> edit -> strip` cycle).
"""

import itertools
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, NotRequired, ReadOnly, TypedDict

from manga_pipeline import images
from manga_pipeline.replies import Json

EDIT_VERSION = 1
RESLICE_MIN_N = 2  # minimum pages in a re-slice's stack (single owner; imported by strip.py)
BOX_SIDES = 4
ROW_BOUNDS = 2
ROW_CLEANUP_REASONS = ("gap_trim", "blank_end", "inter_taken")
CLEANUP_REASONS: dict[str, "CleanupReason"] = {
    "gap_trim": "gap_trim",
    "blank_end": "blank_end",
    "inter_taken": "inter_taken",
    "slice": "slice",
    "halved": "halved",
    "stitched": "stitched",
    "resliced": "resliced",
    "restitched": "restitched",
}
MERGE_REASONS: dict[str, "MergeReason"] = {"slice": "slice", "halved": "halved"}
DIVIDE_REASONS: dict[str, "DivideReason"] = {
    "stitched": "stitched",
    "resliced": "resliced",
    "restitched": "restitched",
}
LAYOUTS = ("strip", "pages")
SCALE_WIDTH = 1000

type CleanupReason = Literal[
    "gap_trim", "blank_end", "inter_taken", "slice", "halved", "stitched", "resliced", "restitched"
]
type MergeReason = Literal["slice", "halved"]
type DivideReason = Literal["stitched", "resliced", "restitched"]


class EditError(ValueError):
    """An edit document whose version, keys, types, invariants, or page bounds are invalid."""


class UnitCause(TypedDict):
    """An edit operation caused by a segmented/judged unit (and optional decision or rule)."""

    kind: Literal["unit"]
    unit: int
    decision: int | None
    rule: str | None


class CleanupCause(TypedDict):
    """An edit operation caused by deterministic Cleanup."""

    kind: Literal["cleanup"]
    reason: CleanupReason


class MergeCause(TypedDict):
    """A merge operation's Cleanup cause."""

    kind: Literal["cleanup"]
    reason: MergeReason


class DivideCause(TypedDict):
    """A divide operation's Cleanup cause."""

    kind: Literal["cleanup"]
    reason: DivideReason


type Cause = UnitCause | CleanupCause


class RemovePageOp(TypedDict):
    """Remove an entire page (valid in both `pages` and `strip` layouts)."""

    op: Literal["remove_page"]
    page: int
    cause: Cause


class RemoveRowsOp(TypedDict):
    """Remove native rows `[y0, y1)` from a page (valid in `strip`, `pages`, and divided `pages`)."""

    op: Literal["remove_rows"]
    page: int
    rows: list[int]
    cause: Cause


class BlankOp(TypedDict):
    """Flat-fill `box` with `fill` RGB (or pixels under `mask` when provided)."""

    op: Literal["blank"]
    page: int
    box: list[int]
    fill: list[int]
    mask: NotRequired[str]
    cause: Cause


class InfillOp(TypedDict):
    """Inpaint pixels under `mask` inside `box` using LaMa infill."""

    op: Literal["infill"]
    page: int
    box: list[int]
    mask: str
    cause: Cause


class MergeOp(TypedDict):
    """Join `sliver` under `page` (`pages` layout only)."""

    op: Literal["merge"]
    page: int
    sliver: int
    cause: MergeCause


class DivideOp(TypedDict):
    """Divide stitched (`pages=None`), re-sliced (`pages>=2`), or restitched (`pages>=2`, `cuts`) pages."""

    op: Literal["divide"]
    pages: int | None
    cuts: NotRequired[list[int]]
    cause: DivideCause


type EditOp = RemovePageOp | RemoveRowsOp | BlankOp | InfillOp | MergeOp | DivideOp


class Edit(TypedDict):
    """Top-level edit document."""

    version: Literal[1]
    ops: list[EditOp]


class PageEntry(TypedDict):
    """Minimal page metadata needed by `validate_against_pages` (matches `convert/plan.EditPage`)."""

    name: str
    index: int
    size: tuple[int, int]
    cover: bool


class PageMeasure(TypedDict):
    """Minimal page dimensions needed by `junk_measure` (matches `measures.PageSize`)."""

    width: ReadOnly[int]
    height: ReadOnly[int]


def empty_edit() -> Edit:
    """Return an empty valid edit document."""
    return {"version": 1, "ops": []}


def _require_nonneg_int(value: Json, label: str) -> int:
    if type(value) is not int or value < 0:
        msg = f"edit {label} must be a non-negative integer, got {value!r}"
        raise EditError(msg)
    return value


def _require_ints(value: Json, length: int, label: str) -> list[int]:
    if not isinstance(value, list) or len(value) != length:
        msg = f"edit {label} must be a list of {length} integers, got {value!r}"
        raise EditError(msg)
    out: list[int] = []
    for item in value:
        if type(item) is not int:
            msg = f"edit {label} must hold integers, got {value!r}"
            raise EditError(msg)
        out.append(item)
    return out


def _require_exact_keys(
    raw: Json, expected: frozenset[str], label: str, *, optional: frozenset[str] = frozenset()
) -> dict[str, Json]:
    if not isinstance(raw, dict):
        msg = f"edit {label} must be an object, got {raw!r}"
        raise EditError(msg)
    keys = set(raw)
    if not expected <= keys <= (expected | optional):
        msg = f"edit {label} keys must be {sorted(expected)} (optional {sorted(optional)}), got {sorted(keys)}"
        raise EditError(msg)
    return raw


def _parse_cause(raw: Json, label: str) -> Cause:
    if not isinstance(raw, dict):
        msg = f"edit {label} must be an object, got {raw!r}"
        raise EditError(msg)
    kind = raw.get("kind")
    if kind == "unit":
        return _parse_unit_cause(raw, label)
    if kind == "cleanup":
        obj = _require_exact_keys(raw, frozenset({"kind", "reason"}), f"{label} (cleanup)")
        raw_reason = obj["reason"]
        if not isinstance(raw_reason, str) or raw_reason not in CLEANUP_REASONS:
            msg = f"edit {label}.reason must be one of {tuple(CLEANUP_REASONS)}, got {raw_reason!r}"
            raise EditError(msg)
        return {"kind": "cleanup", "reason": CLEANUP_REASONS[raw_reason]}
    msg = f"edit {label}.kind must be 'unit' or 'cleanup', got {kind!r}"
    raise EditError(msg)


def _parse_unit_cause(raw: dict[str, Json], label: str) -> UnitCause:
    obj = _require_exact_keys(raw, frozenset({"kind", "unit", "decision", "rule"}), f"{label} (unit)")
    unit = _require_nonneg_int(obj["unit"], f"{label}.unit")
    decision = obj["decision"]
    if decision is not None and type(decision) is not int:
        msg = f"edit {label}.decision must be an integer or null, got {decision!r}"
        raise EditError(msg)
    rule = obj["rule"]
    if rule is not None and (not isinstance(rule, str) or not rule):
        msg = f"edit {label}.rule must be a non-empty string or null, got {rule!r}"
        raise EditError(msg)
    if decision is not None and rule is not None:
        msg = f"edit {label} cannot specify both decision and rule"
        raise EditError(msg)
    return {"kind": "unit", "unit": unit, "decision": decision, "rule": rule}


def _validate_box(raw: Json, label: str) -> list[int]:
    box = _require_ints(raw, BOX_SIDES, label)
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 and 0 <= y0 < y1):
        msg = f"edit {label} must satisfy 0 <= x0 < x1 and 0 <= y0 < y1, got {box!r}"
        raise EditError(msg)
    return box


def _validate_mask(raw: Json, box: Sequence[int], label: str) -> str:
    if not isinstance(raw, str):
        msg = f"edit {label} must be a string, got {raw!r}"
        raise EditError(msg)
    try:
        images.mask_of(raw, box)
    except ValueError as e:
        msg = f"edit {label} invalid: {e}"
        raise EditError(msg) from e
    return raw


def _check_row_cause(cause: Cause, label: str) -> Cause:
    if cause["kind"] == "cleanup" and cause["reason"] not in ROW_CLEANUP_REASONS:
        msg = f"edit {label}.cause cleanup reason must be one of {ROW_CLEANUP_REASONS}, got {cause['reason']!r}"
        raise EditError(msg)
    return cause


def _check_overlay_cause(cause: Cause, label: str) -> Cause:
    if cause["kind"] != "unit":
        msg = f"edit {label}.cause must be kind 'unit', got {cause!r}"
        raise EditError(msg)
    return cause


def _parse_remove_page(raw: dict[str, Json], label: str) -> RemovePageOp:
    obj = _require_exact_keys(raw, frozenset({"op", "page", "cause"}), label)
    return {
        "op": "remove_page",
        "page": _require_nonneg_int(obj["page"], f"{label}.page"),
        "cause": _check_row_cause(_parse_cause(obj["cause"], f"{label}.cause"), label),
    }


def _parse_remove_rows(raw: dict[str, Json], label: str) -> RemoveRowsOp:
    obj = _require_exact_keys(raw, frozenset({"op", "page", "rows", "cause"}), label)
    rows = _require_ints(obj["rows"], ROW_BOUNDS, f"{label}.rows")
    if not (0 <= rows[0] < rows[1]):
        msg = f"edit {label}.rows must satisfy 0 <= y0 < y1, got {rows!r}"
        raise EditError(msg)
    return {
        "op": "remove_rows",
        "page": _require_nonneg_int(obj["page"], f"{label}.page"),
        "rows": rows,
        "cause": _check_row_cause(_parse_cause(obj["cause"], f"{label}.cause"), label),
    }


def _parse_blank(raw: dict[str, Json], label: str) -> BlankOp:
    obj = _require_exact_keys(
        raw, frozenset({"op", "page", "box", "fill", "cause"}), label, optional=frozenset({"mask"})
    )
    page = _require_nonneg_int(obj["page"], f"{label}.page")
    box = _validate_box(obj["box"], f"{label}.box")
    fill = _require_ints(obj["fill"], images.RGB_CHANNELS, f"{label}.fill")
    if not all(0 <= v <= images.CHANNEL_MAX for v in fill):
        msg = f"edit {label}.fill must be RGB 0..255, got {fill!r}"
        raise EditError(msg)
    out: BlankOp = {
        "op": "blank",
        "page": page,
        "box": box,
        "fill": fill,
        "cause": _check_overlay_cause(_parse_cause(obj["cause"], f"{label}.cause"), label),
    }
    if "mask" in obj:
        out["mask"] = _validate_mask(obj["mask"], box, f"{label}.mask")
    return out


def _parse_infill(raw: dict[str, Json], label: str) -> InfillOp:
    obj = _require_exact_keys(raw, frozenset({"op", "page", "box", "mask", "cause"}), label)
    page = _require_nonneg_int(obj["page"], f"{label}.page")
    box = _validate_box(obj["box"], f"{label}.box")
    return {
        "op": "infill",
        "page": page,
        "box": box,
        "mask": _validate_mask(obj["mask"], box, f"{label}.mask"),
        "cause": _check_overlay_cause(_parse_cause(obj["cause"], f"{label}.cause"), label),
    }


def _parse_merge(raw: dict[str, Json], label: str) -> MergeOp:
    obj = _require_exact_keys(raw, frozenset({"op", "page", "sliver", "cause"}), label)
    page = _require_nonneg_int(obj["page"], f"{label}.page")
    sliver = _require_nonneg_int(obj["sliver"], f"{label}.sliver")
    if page == sliver:
        msg = f"edit {label} cannot merge page {page} with itself"
        raise EditError(msg)
    cause = _parse_cause(obj["cause"], f"{label}.cause")
    if cause["kind"] != "cleanup" or cause["reason"] not in MERGE_REASONS:
        msg = f"edit {label}.cause must be cleanup with reason in {tuple(MERGE_REASONS)}, got {cause!r}"
        raise EditError(msg)
    return {
        "op": "merge",
        "page": page,
        "sliver": sliver,
        "cause": {"kind": "cleanup", "reason": MERGE_REASONS[cause["reason"]]},
    }


def _parse_cuts(raw: Json, pages: int, label: str) -> list[int]:
    if not isinstance(raw, list) or len(raw) < RESLICE_MIN_N + 1:
        msg = f"edit {label}.cuts must be a list of at least {RESLICE_MIN_N + 1} integers, got {raw!r}"
        raise EditError(msg)
    cuts: list[int] = []
    for item in raw:
        if type(item) is not int:
            msg = f"edit {label}.cuts must hold integers, got {raw!r}"
            raise EditError(msg)
        cuts.append(item)
    if cuts[0] != 0:
        msg = f"edit {label}.cuts must start at 0, got {cuts[0]!r}"
        raise EditError(msg)
    for a, b in itertools.pairwise(cuts):
        if a >= b:
            msg = f"edit {label}.cuts must be strictly increasing, got {cuts!r}"
            raise EditError(msg)
    if pages != len(cuts) - 1:
        msg = f"edit {label}.pages ({pages}) must equal len(cuts) - 1 ({len(cuts) - 1})"
        raise EditError(msg)
    return cuts


def _parse_divide(raw: dict[str, Json], label: str) -> DivideOp:
    obj = _require_exact_keys(raw, frozenset({"op", "pages", "cause"}), label, optional=frozenset({"cuts"}))
    cause = _parse_cause(obj["cause"], f"{label}.cause")
    if cause["kind"] != "cleanup" or cause["reason"] not in DIVIDE_REASONS:
        msg = f"edit {label}.cause must be cleanup with reason in {tuple(DIVIDE_REASONS)}, got {cause!r}"
        raise EditError(msg)
    pages = obj["pages"]
    reason = DIVIDE_REASONS[cause["reason"]]
    if reason == "stitched":
        if "cuts" in obj:
            msg = f"edit {label} stitched divide must not hold cuts"
            raise EditError(msg)
        if pages is not None:
            msg = f"edit {label} stitched divide must have pages=null, got {pages!r}"
            raise EditError(msg)
        return {"op": "divide", "pages": None, "cause": {"kind": "cleanup", "reason": "stitched"}}
    if type(pages) is not int or pages < RESLICE_MIN_N:
        msg = f"edit {label} {reason} divide must have integer pages >= {RESLICE_MIN_N}, got {pages!r}"
        raise EditError(msg)
    if reason == "resliced":
        if "cuts" in obj:
            msg = f"edit {label} resliced divide must not hold cuts"
            raise EditError(msg)
        return {"op": "divide", "pages": pages, "cause": {"kind": "cleanup", "reason": "resliced"}}
    if "cuts" not in obj:
        msg = f"edit {label} restitched divide must hold cuts"
        raise EditError(msg)
    cuts = _parse_cuts(obj["cuts"], pages, label)
    return {"op": "divide", "pages": pages, "cuts": cuts, "cause": {"kind": "cleanup", "reason": "restitched"}}


_OP_PARSERS = {
    "remove_page": _parse_remove_page,
    "remove_rows": _parse_remove_rows,
    "blank": _parse_blank,
    "infill": _parse_infill,
    "merge": _parse_merge,
    "divide": _parse_divide,
}


def _parse_op(raw: Json, idx: int) -> EditOp:
    label = f"ops[{idx}]"
    if not isinstance(raw, dict):
        msg = f"edit {label} must be an object, got {raw!r}"
        raise EditError(msg)
    op = raw.get("op")
    parser = _OP_PARSERS.get(op) if isinstance(op, str) else None
    if parser is None:
        msg = f"edit {label}.op unknown: {op!r}"
        raise EditError(msg)
    return parser(raw, label)


def _check_rows_no_overlap(rows_by_page: Mapping[int, Sequence[tuple[int, int]]]) -> None:
    for p, intervals in rows_by_page.items():
        ordered = sorted(intervals)
        for (_, end), (start, _) in itertools.pairwise(ordered):
            if start < end:
                msg = f"edit remove_rows on page {p} overlap: {ordered!r}"
                raise EditError(msg)


def _check_merges(merges: Sequence[tuple[int, int]], removed_pages: set[int], *, has_divide: bool) -> None:
    if has_divide and merges:
        msg = "edit cannot hold both divide and merge ops"
        raise EditError(msg)
    sources: set[int] = set()
    targets: set[int] = set()
    attach: dict[int, int] = {}
    for page, sliver in merges:
        if page in removed_pages or sliver in removed_pages:
            msg = f"edit merge ({page}, {sliver}) names a removed page"
            raise EditError(msg)
        if page in sources or sliver in targets:
            msg = f"edit merge pairs must chain each page to 1 sliver: {merges!r}"
            raise EditError(msg)
        sources.add(page)
        targets.add(sliver)
        attach[page] = sliver
    for start in attach:
        seen: set[int] = {start}
        cur = start
        while cur in attach:
            cur = attach[cur]
            if cur in seen:
                msg = f"edit merge pairs form a cycle: {merges!r}"
                raise EditError(msg)
            seen.add(cur)


def _collect_top_level(ops: Sequence[EditOp]) -> tuple[set[int], int]:
    removed_pages: set[int] = set()
    divides = 0
    for op in ops:
        if op["op"] == "remove_page":
            p = op["page"]
            if p in removed_pages:
                msg = f"edit remove_page names page {p} twice"
                raise EditError(msg)
            removed_pages.add(p)
        elif op["op"] == "divide":
            divides += 1
            if divides > 1:
                msg = "edit holds more than 1 divide op"
                raise EditError(msg)
    return removed_pages, divides


def _check_cross_op_invariants(ops: Sequence[EditOp]) -> None:
    removed_pages, divides = _collect_top_level(ops)
    rows_by_page: dict[int, list[tuple[int, int]]] = {}
    merges: list[tuple[int, int]] = []
    for op in ops:
        if op["op"] == "remove_rows":
            if op["page"] in removed_pages:
                msg = f"edit remove_rows names removed page {op['page']}"
                raise EditError(msg)
            rows_by_page.setdefault(op["page"], []).append((op["rows"][0], op["rows"][1]))
        elif op["op"] == "blank" or op["op"] == "infill":
            if op["page"] in removed_pages:
                msg = f"edit {op['op']} names removed page {op['page']}"
                raise EditError(msg)
        elif op["op"] == "merge":
            merges.append((op["page"], op["sliver"]))
    _check_rows_no_overlap(rows_by_page)
    _check_merges(merges, removed_pages, has_divide=divides > 0)


def validate_edit(raw: Json) -> Edit:
    """Validate a decoded JSON value as an `Edit` and return a typed copy."""
    obj = _require_exact_keys(raw, frozenset({"version", "ops"}), "root")
    version = obj["version"]
    if type(version) is not int or version != EDIT_VERSION:
        msg = f"edit version must be {EDIT_VERSION}, got {version!r}"
        raise EditError(msg)
    raw_ops = obj["ops"]
    if not isinstance(raw_ops, list):
        msg = f"edit ops must be a list, got {type(raw_ops).__name__}"
        raise EditError(msg)
    ops = [_parse_op(item, i) for i, item in enumerate(raw_ops)]
    _check_cross_op_invariants(ops)
    return {"version": 1, "ops": ops}


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return sorted, merged non-empty half-open intervals `[a, b)` (overlapping or adjacent joined)."""
    out: list[tuple[int, int]] = []
    for a, b in sorted((s, e) for s, e in intervals if s < e):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def subtract_intervals(lo: int, hi: int, taken: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return sorted non-empty sub-intervals of `[lo, hi)` not covered by `taken`."""
    merged = merge_intervals((max(lo, a), min(hi, b)) for a, b in taken if b > lo and a < hi)
    out: list[tuple[int, int]] = []
    pos = lo
    for a, b in merged:
        if pos < a:
            out.append((pos, a))
        pos = max(pos, b)
    if pos < hi:
        out.append((pos, hi))
    return out


def surviving_row_spans(height: int, removed: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return sorted non-empty `[a, b)` intervals in `[0, height)` not covered by `removed`."""
    if height < 0:
        msg = f"height must be non-negative, got {height}"
        raise ValueError(msg)
    if height == 0:
        return []
    return subtract_intervals(0, height, removed)


def _interval_covered(lo: int, hi: int, taken: Sequence[tuple[int, int]]) -> bool:
    return not subtract_intervals(lo, hi, taken)


def _collect_removed_pages(ops: Sequence[EditOp], page_heights: Mapping[int, int]) -> dict[int, RemovePageOp]:
    removed: dict[int, RemovePageOp] = {}
    for op in ops:
        if op["op"] != "remove_page":
            continue
        p = op["page"]
        if p not in page_heights:
            msg = f"edit remove_page names unknown page {p}"
            raise EditError(msg)
        prev = removed.get(p)
        if prev is None or (prev["cause"]["kind"] == "cleanup" and op["cause"]["kind"] == "unit"):
            removed[p] = {"op": "remove_page", "page": p, "cause": op["cause"]}
    return removed


def _clip_row_ops(
    ops: Sequence[EditOp],
    removed_pages: dict[int, RemovePageOp],
    page_heights: Mapping[int, int],
    *,
    layout: str,
) -> tuple[list[RemoveRowsOp], dict[int, list[tuple[int, int]]]]:
    row_ops: list[RemoveRowsOp] = [op for op in ops if op["op"] == "remove_rows" and op["page"] not in removed_pages]
    ordered = [
        *[op for op in row_ops if op["cause"]["kind"] == "unit"],
        *[op for op in row_ops if op["cause"]["kind"] == "cleanup"],
    ]
    taken_by_page: dict[int, list[tuple[int, int]]] = {}
    causes_by_page: dict[int, list[Cause]] = {}
    clipped: list[RemoveRowsOp] = []
    for op in ordered:
        p = op["page"]
        if p not in page_heights:
            msg = f"edit remove_rows names unknown page {p}"
            raise EditError(msg)
        h = page_heights[p]
        y0, y1 = op["rows"]
        if not (0 <= y0 < y1 <= h):
            msg = f"edit remove_rows {op['rows']!r} is out of bounds for page {p} height {h}"
            raise EditError(msg)
        taken = taken_by_page.setdefault(p, [])
        parts = subtract_intervals(y0, y1, taken)
        if not parts:
            continue
        causes_by_page.setdefault(p, []).append(op["cause"])
        for a, b in parts:
            taken.append((a, b))
            clipped.append({"op": "remove_rows", "page": p, "rows": [a, b], "cause": op["cause"]})
    # On `strip`, preserve `remove_rows` so `cleanup/gap_trim` attribution is never erased by promotion.
    if layout == "pages":
        for p, taken in taken_by_page.items():
            if _interval_covered(0, page_heights[p], taken):
                causes = causes_by_page[p]
                cause = next((c for c in causes if c["kind"] == "unit"), causes[0])
                removed_pages[p] = {"op": "remove_page", "page": p, "cause": cause}
    surviving = [op for op in clipped if op["page"] not in removed_pages]
    surviving.sort(key=lambda op: (op["page"], op["rows"][0], op["rows"][1]))
    return surviving, taken_by_page


def _filter_overlays(
    ops: Sequence[EditOp],
    removed_pages: Mapping[int, RemovePageOp],
    taken_by_page: Mapping[int, Sequence[tuple[int, int]]],
    page_heights: Mapping[int, int],
) -> list[BlankOp | InfillOp]:
    out: list[BlankOp | InfillOp] = []
    for op in ops:
        if op["op"] == "blank" or op["op"] == "infill":
            p = op["page"]
            if p not in page_heights:
                msg = f"edit {op['op']} names unknown page {p}"
                raise EditError(msg)
            if p in removed_pages or _interval_covered(op["box"][1], op["box"][3], taken_by_page.get(p, ())):
                continue
            out.append(op)
    return out


def _collect_merge_divide(
    ops: Sequence[EditOp],
    removed_pages: Mapping[int, RemovePageOp],
    page_heights: Mapping[int, int],
) -> tuple[list[MergeOp], DivideOp | None]:
    divides = [op for op in ops if op["op"] == "divide"]
    if len(divides) > 1:
        msg = "edit holds more than 1 divide op"
        raise EditError(msg)
    divide_op = divides[0] if divides else None
    merges: list[MergeOp] = []
    for op in ops:
        if op["op"] != "merge":
            continue
        if op["page"] not in page_heights or op["sliver"] not in page_heights:
            msg = f"edit merge ({op['page']}, {op['sliver']}) names unknown page"
            raise EditError(msg)
        if divide_op is not None:
            msg = "edit cannot hold both divide and merge ops"
            raise EditError(msg)
        if op["page"] in removed_pages or op["sliver"] in removed_pages:
            continue
        merges.append(op)
    return merges, divide_op


def normalize_ops(ops: Sequence[EditOp], page_heights: Mapping[int, int], *, layout: str) -> Edit:
    """Normalize ops so no row is taken twice, covered overlays drop, and `pages` full-page unions promote.

    Priority for overlapping `remove_rows` on a page: unit ops before cleanup ops, earlier op before later op.
    """
    if layout not in LAYOUTS:
        msg = f"layout must be one of {LAYOUTS}, got {layout!r}"
        raise EditError(msg)
    removed_pages = _collect_removed_pages(ops, page_heights)
    clipped_rows, taken_by_page = _clip_row_ops(ops, removed_pages, page_heights, layout=layout)
    overlays = _filter_overlays(ops, removed_pages, taken_by_page, page_heights)
    merges, divide_op = _collect_merge_divide(ops, removed_pages, page_heights)
    final_ops: list[EditOp] = [
        *[removed_pages[p] for p in sorted(removed_pages)],
        *clipped_rows,
        *overlays,
        *merges,
        *([divide_op] if divide_op is not None else []),
    ]
    _check_cross_op_invariants(final_ops)
    return {"version": 1, "ops": final_ops}


def _check_page_ref(page: int, by_index: Mapping[int, PageEntry], what: str) -> PageEntry:
    entry = by_index.get(page)
    if entry is None:
        msg = f"edit {what} names page {page}, which does not exist in chapter"
        raise EditError(msg)
    if entry["cover"]:
        msg = f"edit {what} touches cover-named page {page}"
        raise EditError(msg)
    return entry


def _check_op_against_pages(
    op: EditOp,
    by_index: Mapping[int, PageEntry],
    layout: str,
    rows_by_page: dict[int, list[tuple[int, int]]],
) -> None:
    if op["op"] == "remove_page":
        _check_page_ref(op["page"], by_index, "remove_page")
    elif op["op"] == "remove_rows":
        q = _check_page_ref(op["page"], by_index, "remove_rows")
        _, h = q["size"]
        y0, y1 = op["rows"]
        if not (0 <= y0 < y1 <= h):
            msg = f"edit remove_rows {op['rows']} out of bounds for page {op['page']} height {h}"
            raise EditError(msg)
        rows_by_page.setdefault(op["page"], []).append((y0, y1))
    elif op["op"] == "blank" or op["op"] == "infill":
        q = _check_page_ref(op["page"], by_index, op["op"])
        w, h = q["size"]
        x0, y0, x1, y1 = op["box"]
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            msg = f"edit {op['op']} box {op['box']} out of bounds for page {op['page']} ({w} x {h})"
            raise EditError(msg)
    elif op["op"] == "merge":
        if layout == "strip":
            msg = "edit merge is not valid in strip layout"
            raise EditError(msg)
        _check_page_ref(op["page"], by_index, "merge.page")
        _check_page_ref(op["sliver"], by_index, "merge.sliver")
    elif op["op"] == "divide" and layout == "strip":
        msg = "edit divide is not valid in strip layout"
        raise EditError(msg)


def validate_against_pages(edit: Edit, entries: Sequence[PageEntry], layout: str) -> None:
    """Validate an `Edit` against the chapter's actual pages and layout (`strip` or `pages`)."""
    if layout not in LAYOUTS:
        msg = f"layout must be one of {LAYOUTS}, got {layout!r}"
        raise EditError(msg)
    _check_cross_op_invariants(edit["ops"])
    by_index = {q["index"]: q for q in entries}
    rows_by_page: dict[int, list[tuple[int, int]]] = {}
    for op in edit["ops"]:
        _check_op_against_pages(op, by_index, layout, rows_by_page)
    if layout == "pages":
        for p, intervals in rows_by_page.items():
            _, h = by_index[p]["size"]
            if not surviving_row_spans(h, intervals):
                msg = f"edit remove_rows leaves 0 surviving rows on page {p} (promote to remove_page)"
                raise EditError(msg)


def _page_at(pages: Sequence[PageMeasure], idx: int, label: str) -> PageMeasure:
    if not (0 <= idx < len(pages)):
        msg = f"{label} index {idx} out of range for {len(pages)} pages"
        raise ValueError(msg)
    p = pages[idx]
    if p["width"] <= 0:
        msg = f"{label} page {idx} must have positive width, got {p['width']}"
        raise ValueError(msg)
    return p


def junk_measure(edit: Edit, layout: str, pages: Sequence[PageMeasure]) -> float:
    """Compute the junk measure for an `Edit`.

    `pages` must hold every page of the chapter (cover-named pages included) in download-index order.
    - `pages`: count of `remove_page` ops only (sub-page `remove_rows` count 0).
    - `strip`: per-page rows scaled to `1000 px` width over `remove_page` and `remove_rows`
      (excluding `cleanup/gap_trim`, `blank`, `infill`, `merge`, `divide`).
    """
    if layout not in LAYOUTS:
        msg = f"layout must be one of {LAYOUTS}, got {layout!r}"
        raise ValueError(msg)
    if layout == "pages":
        return float(sum(1 for op in edit["ops"] if op["op"] == "remove_page"))
    total = 0.0
    for op in edit["ops"]:
        if op["op"] == "remove_page":
            if op["cause"]["kind"] == "cleanup" and op["cause"]["reason"] == "gap_trim":
                continue
            p = _page_at(pages, op["page"], "remove_page")
            total += p["height"] * SCALE_WIDTH / p["width"]
        elif op["op"] == "remove_rows" and not (
            op["cause"]["kind"] == "cleanup" and op["cause"]["reason"] == "gap_trim"
        ):
            p = _page_at(pages, op["page"], "remove_rows")
            total += (op["rows"][1] - op["rows"][0]) * SCALE_WIDTH / p["width"]
    return total
