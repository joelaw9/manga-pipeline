"""2-pass multi-round junk runner: scan-only pass + converging decide/outcome/cleanup loop (SPEC "Junk decisions").

Single owner of the junk loop:
- `scan_chapter(...)`: Pass 1 (scan-only: Segment + `scan_page_extras` + initial evidence/OCR pass, no deciding).
- `run_chapter(...)`: Pass 2 (multi-round `propose -> determine -> outcome -> resegment`, capped at `MAX_ROUNDS = 10`,
  followed by `cleanup.clean`, surviving `infill_audit` PNG rendering to scratch, and `DossierDraft` assembly).
- `write_nothing=True` skips all audit PNG writes (a run that only predicts or samples).
"""

from collections import Counter
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import edit as edit_mod
from manga_pipeline import images, strip
from manga_pipeline.junk import (
    auto_rules,
    canvas,
    cleanup,
    decision_store,
    determine,
    dossier_store,
    junk_domains,
    ml_features,
    ml_scorer,
    ocr,
    ocr_stamps,
    offer,
    outcome,
    propose,
    propose_lookup,
    question_store,
    scan_store,
    segment,
    subsplit,
)
from manga_pipeline.replies import Json

MAX_ROUNDS = 10  # at most 3 were seen across 428 chapters
MAX_SUBSPLITS = 12  # caps proposal-time edge sub-splits per chapter so cascading splits stay bounded
_MIN_SPLIT_CHILDREN = 2  # a sub-split must yield at least 2 signable child blocks
INFILL_AUDIT_PAD = 160  # px surrounding page context around infill box (matches images.INPAINT_PATCH_PAD)
PROACTIVE_MIN_NORM_HEIGHT = 800  # matches ocr.MAX_WEAK_PX; shorter strips stay on normal decisioning
PROACTIVE_MAX_ML_PROB = 0.20  # rejects >98% of pure junk cards while passing 86% of contains-junk panels
_OVERLAY_ID_GAP = 1_000_000  # keeps resegment_range unit IDs strictly disjoint from overlay IDs.


class ScanChapterResult(NamedTuple):
    """Output of Pass 1 (`scan_chapter`): scan-only segmentation, overlays, evidence, and sightings."""

    seg: segment.SegmentResult
    extras: propose_lookup.PageScanExtras
    evidence: dict[int, propose.UnitEvidence]
    sightings: tuple[scan_store.Sighting, ...]
    repeating: propose_lookup.RepeatingResult
    skipped_ocr_ids: frozenset[int]


class RunOptions(NamedTuple):
    """Injectable hooks and chapter context for `scan_chapter` / `run_chapter`."""

    series_key: str
    chapter_id: int | None
    content_digest: str
    decided_at: str
    words: ocr.WordLists
    domains: Sequence[str] = junk_domains.PURE_JUNK_DOMAINS
    sightings: scan_store.SightingIndex | None = None
    current_identity: str | None = None
    known_repeating: Iterable[scan_store.Sighting] = ()
    modal_width: int | None = None
    series_aspects: Sequence[float] | None = None
    ocr_fn: Callable[[Sequence[Image.Image]], Sequence[str]] | None = None
    qr_fn: Callable[[NDArray[np.uint8]], list[str]] = auto_rules.qr_urls
    embed_fn: Callable[[Image.Image], NDArray[np.float32]] | None = None
    semantic_fn: Callable[[NDArray[np.float32], str], ml_scorer.SemanticHit | None] | None = None
    ocr_version: str | None = ocr.OCR_VERSION
    audit_scratch_dir: Path | None = None
    audit_folder_prefix: str | None = None
    write_nothing: bool = False
    max_rounds: int = MAX_ROUNDS
    offers: Sequence[offer.OfferRow] = ()
    ml_score_fn: Callable[[ml_scorer.ScoreInput], ml_scorer.Score] | None = None
    ml_auto_junk: bool = False
    ml_retired_fn: Callable[[images.Signature], bool] | None = None
    has_open_question_fn: Callable[[str], bool] | None = None
    rework: bool = False
    ocr_lines_fn: subsplit.OcrLinesFn | None = None
    staff_credits_fn: subsplit.StaffCreditsFn | None = None
    inpaint_fn: images.Inpainter | None = None
    ocr_boxes_fn: Callable[[Image.Image], list[ocr.TextBox]] | None = None
    series_has_ocr_stamp: bool = False


class MlDecisionDraft(NamedTuple):
    """1 ML Auto-JUNK decision staged by `run_chapter` with its `QuestionInfo` snapshot metadata."""

    placeholder_id: int
    unit_id: int
    unit_kind: str
    keys: tuple[decision_store.KeySpec, ...]
    ground: str
    zone: str
    page_end: str | None
    ocr_text: str
    wording: str | None
    unit_height: int | None
    chapters: int
    page: int
    rows: tuple[int, int]
    reasons: tuple[str, ...]
    semantic_reasons: tuple[str, ...]
    semantic_own_series: bool
    cited: tuple[int, ...]
    removed_ranges: tuple[question_store.QuestionRemovedRange, ...]


class WaitingQuestion(NamedTuple):
    """1 question payload emitted by `run_chapter` for `question_store.open_or_join` + image rendering."""

    unit_id: int
    unit_kind: str
    key_kind: str
    key_value: str
    found_by: str | None
    extra_keys: tuple[decision_store.KeySpec, ...]
    spot_reps: tuple[str, ...]
    reasons: tuple[str, ...]
    offered: bool
    unsure: bool
    ocr_text: str
    wording: str | None
    unit_height: int | None
    ground: str
    zone: str
    page: int
    rows: tuple[int, int]
    box: tuple[int, int, int, int] | None
    cited: tuple[int, ...]
    removed_ranges: tuple[question_store.QuestionRemovedRange, ...]
    page_end: str | None = None
    chapters: int = 1
    semantic_own_series: bool = False
    semantic_reasons: tuple[str, ...] = ()


class RefusedOffer(NamedTuple):
    """1 offer blocked by a stored `content` decision predating `offer.offered_at`."""

    unit_id: int
    offer_id: int
    decision_id: int
    page: int
    rows: tuple[int, int]


class WaitingUnit(NamedTuple):
    """1 undecided proposal's exact `decision_store.decide_unit` lookup spec."""

    unit_kind: str
    signature: str | None = None
    wording: str | None = None
    unit_height: int | None = None
    spot_template: str | None = None


class RunResult(NamedTuple):
    """Output of `run_chapter`."""

    status: Literal["done", "waiting", "needs_human"]
    rounds: int
    edit: edit_mod.Edit | None = None
    dossier: dossier_store.DossierDraft | None = None
    kept_notes: tuple[str, ...] = ()
    waiting_keys: tuple[tuple[str, str], ...] = ()
    waiting_units: tuple[WaitingUnit, ...] = ()
    proposal_count: int = 0
    sightings: tuple[scan_store.Sighting, ...] = ()
    repeating_keys: tuple[scan_store.Sighting, ...] = ()
    reason: str | None = None
    audit_files: tuple[tuple[Path, str], ...] = ()
    questions: tuple[WaitingQuestion, ...] = ()
    refused_offers: tuple[RefusedOffer, ...] = ()
    ml_decisions: tuple[MlDecisionDraft, ...] = ()
    ml_predictions: tuple[determine.MlPredictionDraft, ...] = ()


@dataclass
class _LoopState:
    seg: segment.SegmentResult
    decisions: decision_store.Decisions
    opts: RunOptions
    extras: propose_lookup.PageScanExtras
    evidence_cache: dict[int, propose.UnitEvidence]
    known_repeating: list[scan_store.Sighting]
    lone_pages: frozenset[int]
    active_units: list[segment.Unit] = field(default_factory=list)
    retired_ids: set[int] = field(default_factory=set)
    all_judgements: dict[int, propose_lookup.Judgement] = field(default_factory=dict)
    all_resolutions: dict[int, outcome.UnitResolution] = field(default_factory=dict)
    all_ops: list[edit_mod.EditOp] = field(default_factory=list)
    all_taken: list[tuple[int, int]] = field(default_factory=list)
    non_repeating_taken: list[tuple[int, int]] = field(default_factory=list)
    infill_candidates: dict[int, outcome.InfillCandidate] = field(default_factory=dict)
    seen_proposals: set[int] = field(default_factory=set)
    render_cache: dict[str, Image.Image] = field(default_factory=dict)
    native_cache: dict[str, Image.Image] = field(default_factory=dict)
    last_sightings: list[scan_store.Sighting] = field(default_factory=list)
    last_repeating: list[scan_store.Sighting] = field(default_factory=list)
    seen_sightings: set[scan_store.Sighting] = field(default_factory=set)
    seen_repeating: set[scan_store.Sighting] = field(default_factory=set)
    credit_start: int | None = None
    all_units_by_id: dict[int, segment.Unit] = field(default_factory=dict)
    all_spots_by_id: dict[int, propose_lookup.Spot] = field(default_factory=dict)
    final_proposals: dict[int, propose.Proposal] = field(default_factory=dict)
    offered_by_id: dict[int, offer.OfferRow] = field(default_factory=dict)
    refused_offers: dict[int, RefusedOffer] = field(default_factory=dict)
    margined_leaves: dict[int, int] = field(default_factory=dict)
    last_members_of: dict[int, list[int]] = field(default_factory=dict)
    last_watermark_ids: frozenset[int] = field(default_factory=frozenset)
    acted_ml_sigs: list[tuple[images.Signature, int]] = field(default_factory=list)
    next_ml_placeholder_id: int = -1
    ml_junk_acted: bool = False
    ml_decisions: list[MlDecisionDraft] = field(default_factory=list)
    ml_predictions: dict[tuple[str, str], determine.MlPredictionDraft] = field(default_factory=dict)
    first_pass_keeps: list[determine.MlScoreCandidate] = field(default_factory=list)
    ml_score_cache: dict[tuple[int, tuple[tuple[int, int], ...]], ml_scorer.Score] = field(default_factory=dict)
    extra_splits: list[int] = field(default_factory=list)
    subsplit_attempted: set[tuple[int, int]] = field(default_factory=set)
    subsplit_cj_uids: set[int] = field(default_factory=set)
    subsplit_clean_remainders: set[tuple[int, int]] = field(default_factory=set)
    subsplits_done: int = 0
    carve_attempted: set[tuple[int, int]] = field(default_factory=set)
    carved: list[tuple[int, int]] = field(default_factory=list)
    subsplit_banners: list[tuple[int, int]] = field(default_factory=list)
    # Each carved `strip` block, each `contains junk` `strip` sub-split, each banner a `strip` sub-split cut off,
    # and each `lone_junction` or `paired_url` `pages` sub-split. Whatever unit lies inside is removed only by a
    # decision stored for its picture or by an answer.
    split_off: list[tuple[int, int]] = field(default_factory=list)
    # Split-off junk pieces plus hard-seam `pages` sub-split banners (proposed and guarded from `ocr_stamps` /
    # `_filter_art_page_end`; hard-seam `pages` banners are not in `split_off`).
    split_junk: list[tuple[int, int]] = field(default_factory=list)
    # Non-clean remainders of `pages` sub-splits and undecided non-CJ stamped `carve`s: proposed and split-protected.
    split_protected: dict[tuple[int, int], Literal["stamped", "dirty"]] = field(default_factory=dict)
    stamp_rows: dict[int, tuple[int, int]] = field(default_factory=dict)
    unpainted_stamps: list[Json] = field(default_factory=list)  # {page, rows, reason} of each, native page rows
    ml_kept_ids: set[int] = field(default_factory=set)


def overlay_start_id(seg: segment.SegmentResult) -> int:
    """Return the starting ID for overlay placements/spots so they stay disjoint from base unit IDs."""
    return max((u["id"] for u in seg.units), default=-1) + _OVERLAY_ID_GAP


def _next_unit_id(active_units: Sequence[segment.Unit], retired_ids: set[int]) -> int:
    hi = max((u["id"] for u in active_units), default=-1)
    if retired_ids:
        hi = max(hi, *retired_ids)
    return hi + 1


def _lone_junction_pages(seg: segment.SegmentResult) -> frozenset[int]:
    return frozenset(j["page_after"] for j in seg.canvas_seams.junctions if not j["agreed"])


def _is_covered(rows: tuple[int, int], merged_taken: Sequence[tuple[int, int]]) -> bool:
    r0, r1 = rows
    return any(a <= r0 and r1 <= b for a, b in merged_taken)


def _reparent_overlays(
    extras: propose_lookup.PageScanExtras,
    active_units: Sequence[segment.Unit],
    merged_taken: Sequence[tuple[int, int]] = (),
) -> propose_lookup.PageScanExtras:
    placements: list[propose_lookup.Placement] = [
        {**p, "parent": propose_lookup.innermost_parent(p["page"], p["rows"], active_units)} for p in extras.placements
    ]
    spots: list[propose_lookup.Spot] = [
        {**s, "parent": propose_lookup.innermost_parent(s["page"], s["rows"], active_units)}
        for s in extras.spots
        if not _is_covered(s["rows"], merged_taken)
    ]
    surviving_spot_ids = {s["id"] for s in spots}
    spot_groups = tuple(
        kept for g in extras.spot_groups if (kept := tuple(sid for sid in g if sid in surviving_spot_ids))
    )
    return propose_lookup.PageScanExtras(tuple(placements), tuple(spots), spot_groups, extras.text_features)


def _merge_taken(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((a, b) for a, b in ranges if a < b)
    out: list[tuple[int, int]] = []
    for a, b in ordered:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[1] > b[0] and b[1] > a[0]


def _affected_regions(
    active_units: Sequence[segment.Unit],
    all_resolutions: Mapping[int, outcome.UnitResolution],
    new_taken: Sequence[tuple[int, int]],
) -> tuple[list[segment.Unit], set[int], list[tuple[int, int]]]:
    kept_units: list[segment.Unit] = []
    newly_retired: set[int] = set()
    regions: list[tuple[int, int]] = []
    for u in active_units:
        if u["kind"] == "block" and any(_ranges_overlap(u["rows"], tr) for tr in new_taken):
            newly_retired.add(u["id"])
            regions.append(u["rows"])
            continue
        kept_units.append(u)
    for u in kept_units:
        if u["kind"] != "leaf":
            continue
        res = all_resolutions.get(u["id"])
        if res is not None and res.resolution == "removed":
            continue
        if any(_ranges_overlap(u["rows"], tr) for tr in new_taken) and not any(
            ar[0] <= u["rows"][0] and ar[1] >= u["rows"][1] for ar in regions
        ):
            regions.append(u["rows"])
    return kept_units, newly_retired, regions


def _pop_retired_protected(
    state: _LoopState,
    newly_retired: set[int],
) -> list[tuple[tuple[int, int], Literal["stamped", "dirty"]]]:
    return [
        (r, state.split_protected.pop(r))
        for uid in newly_retired
        if uid in state.all_units_by_id and (r := state.all_units_by_id[uid]["rows"]) in state.split_protected
    ]


def _mark_split_protected(
    state: _LoopState,
    rows: tuple[int, int],
    kind: Literal["stamped", "dirty"],
) -> None:
    if state.split_protected.get(rows) != "dirty":
        state.split_protected[rows] = kind


def _carry_over_protected(
    state: _LoopState,
    rem_rows: tuple[int, int],
    retired_protected: Sequence[tuple[tuple[int, int], Literal["stamped", "dirty"]]],
) -> None:
    if not retired_protected:
        return
    matched = [kind for r, kind in retired_protected if propose.within_any(rem_rows, [r])]
    if not matched:
        return
    carried: Literal["stamped", "dirty"] = "dirty" if "dirty" in matched else "stamped"
    _mark_split_protected(state, rem_rows, carried)


def _retire_and_resegment(state: _LoopState, new_taken: Sequence[tuple[int, int]]) -> None:
    if not new_taken:
        return
    kept_units, newly_retired, affected_regions = _affected_regions(
        state.active_units, state.all_resolutions, new_taken
    )
    if not newly_retired and not affected_regions:
        return
    state.retired_ids.update(newly_retired)

    by_id: dict[int, segment.Unit] = {}
    out_units: list[segment.Unit] = []
    for u in kept_units:
        copy_u: segment.Unit = {**u, "members": [m for m in u["members"] if m not in newly_retired]}
        out_units.append(copy_u)
        by_id[copy_u["id"]] = copy_u

    merged_all = _merge_taken(state.all_taken)
    existing_rows: set[tuple[int, int]] = {u["rows"] for u in out_units if u["kind"] == "block"}
    next_id = _next_unit_id(out_units, state.retired_ids)
    retired_protected = _pop_retired_protected(state, newly_retired)
    for lo, hi in _merge_taken(affected_regions):
        remainders = segment.resegment_range(
            segment.with_extra_splits(state.seg, state.extra_splits),
            (lo, hi),
            next_id=next_id,
            taken=merged_all,
            cache=state.render_cache,
        )
        for rem in remainders:
            next_id = max(next_id, rem["id"] + 1)
            _carry_over_protected(state, rem["rows"], retired_protected)
            if rem["rows"] in existing_rows:
                continue
            existing_rows.add(rem["rows"])
            out_units.append(rem)
            by_id[rem["id"]] = rem
            state.all_units_by_id[rem["id"]] = rem
            if rem["parent"] is not None and rem["parent"] in by_id:
                by_id[rem["parent"]]["members"].append(rem["id"])
    state.active_units = out_units
    state.extras = _reparent_overlays(state.extras, state.active_units, merged_all)


def _cause_to_json(cause: edit_mod.Cause | edit_mod.MergeCause | edit_mod.DivideCause) -> dict[str, Json]:
    if cause["kind"] == "cleanup":
        return {"kind": "cleanup", "reason": cause["reason"]}
    return {"kind": "unit", "unit": cause["unit"], "decision": cause["decision"], "rule": cause["rule"]}


def _op_to_json(op: edit_mod.EditOp) -> dict[str, Json]:
    if op["op"] == "remove_page":
        return {"op": "remove_page", "page": op["page"], "cause": _cause_to_json(op["cause"])}
    if op["op"] == "remove_rows":
        return {"op": "remove_rows", "page": op["page"], "rows": list(op["rows"]), "cause": _cause_to_json(op["cause"])}
    if op["op"] == "blank":
        out: dict[str, Json] = {
            "op": "blank",
            "page": op["page"],
            "box": list(op["box"]),
            "fill": list(op["fill"]),
            "cause": _cause_to_json(op["cause"]),
        }
        if "mask" in op:
            out["mask"] = op["mask"]
        return out
    if op["op"] == "infill":
        return {
            "op": "infill",
            "page": op["page"],
            "box": list(op["box"]),
            "mask": op["mask"],
            "cause": _cause_to_json(op["cause"]),
        }
    if op["op"] == "merge":
        return {"op": "merge", "page": op["page"], "sliver": op["sliver"], "cause": _cause_to_json(op["cause"])}
    out_div: dict[str, Json] = {"op": "divide", "pages": op["pages"], "cause": _cause_to_json(op["cause"])}
    if "cuts" in op:
        out_div["cuts"] = list(op["cuts"])
    return out_div


def _edit_to_json(ed: edit_mod.Edit) -> dict[str, Json]:
    return {"version": ed["version"], "ops": [_op_to_json(op) for op in ed["ops"]]}


def _offer_canvas_rows(
    lp: canvas.CanvasPage,
    region: offer.OfferRegion,
) -> tuple[tuple[int, int], int, int]:
    """Map an `offer.OfferRegion` on `lp` to `(canvas_rows, native_y0, native_y1)`."""
    if region.kind == "page" or region.start is None or region.end is None:
        return (lp["top"], lp["top"] + lp["th"]), 0, lp["h"]
    y0 = max(0, min(lp["h"], region.start))
    y1 = max(y0, min(lp["h"], region.end))
    if lp["h"] <= 0 or lp["th"] <= 0:
        return (lp["top"], lp["top"] + lp["th"]), y0, y1
    r0 = lp["top"] + round(y0 * lp["th"] / lp["h"])
    r1 = lp["top"] + round(y1 * lp["th"] / lp["h"])
    r1 = max(r0 + 1, min(lp["top"] + lp["th"], r1))
    r0 = min(r0, r1 - 1)
    return (r0, r1), y0, y1


def _offer_bounds_error(o: offer.OfferRow, lp: canvas.CanvasPage | None) -> str | None:
    if lp is None:
        return f"page {o.page}: out of range or cover page (withdraw with junk offer CHAPTER PAGE --withdraw)"
    if o.region.kind == "rows" and (
        o.region.start is None or o.region.end is None or o.region.start >= lp["h"] or o.region.end > lp["h"]
    ):
        return (
            f"page {o.page}: rows {o.region.start}:{o.region.end} exceed height {lp['h']} "
            "(withdraw with junk offer CHAPTER PAGE --withdraw)"
        )
    return None


def _synth_offer_unit(
    cv: canvas.Canvas,
    o: offer.OfferRow,
    lp: canvas.CanvasPage,
    uid: int,
    ukind: segment.UnitKind,
) -> segment.Unit | str:
    rows, y0, y1 = _offer_canvas_rows(lp, o.region)
    im = images.open_flat(Path(lp["path"]))[0].convert("RGB")
    crop = im if (y0 == 0 and y1 >= im.height) else im.crop((0, y0, im.width, y1))
    uniform = images.is_uniform(crop)
    sig = None if uniform else images.signature(crop)
    if sig is None or images.unsignable(sig):
        return f"page {o.page}: uniform or unsignable (withdraw with junk offer CHAPTER PAGE --withdraw)"
    if rows[1] <= cv.end_zones.first_end:
        zone: canvas.Zone = "first"
    elif rows[0] >= cv.end_zones.last_start:
        zone = "last"
    else:
        zone = "body"
    return {
        "id": uid,
        "kind": ukind,
        "rows": rows,
        "box": (0, rows[0], cv.width, rows[1]),
        "pages": [{"page": o.page, "y0": y0, "y1": y1}],
        "zone": zone,
        "ground": "own",
        "signature": images.sig_to_str(sig),
        "parent": None,
        "members": [],
        "page_index": o.page if ukind == "leaf" else None,
        "page_end": None,
        "seams": [],
    }


def _attach_offers(
    seg: segment.SegmentResult,
    offers: Sequence[offer.OfferRow],
    content_digest: str,
) -> tuple[list[segment.Unit], dict[int, offer.OfferRow], list[str]]:
    """Attach active `offer` rows matching `content_digest` onto existing units or synthesize new units."""
    units = list(seg.units)
    offered_by_id: dict[int, offer.OfferRow] = {}
    invalid: list[str] = []
    if not offers:
        return units, offered_by_id, invalid
    retired: set[int] = set()
    page_pos = {lp["page"]: lp for lp in seg.cv.pages}
    for o in offers:
        if o.content_digest != content_digest:
            continue
        lp = page_pos.get(o.page)
        if (err := _offer_bounds_error(o, lp)) is not None:
            invalid.append(err)
            continue
        if lp is None:
            msg = f"page {o.page}: missing canvas page after bounds check"
            raise ValueError(msg)
        rows, _, _ = _offer_canvas_rows(lp, o.region)
        ukind: segment.UnitKind = (
            "leaf" if (o.region.kind == "page" and seg.cv.layout == "pages" and seg.cv.split is None) else "block"
        )
        existing = next(
            (
                u
                for u in units
                if (o.region.kind == "page" and ukind == "leaf" and u["kind"] == "leaf" and u["page_index"] == o.page)
                or (u["kind"] == ukind and u["rows"] == rows)
            ),
            None,
        )
        if existing is not None:
            offered_by_id[existing["id"]] = o
            continue
        built = _synth_offer_unit(seg.cv, o, lp, _next_unit_id(units, retired), ukind)
        if isinstance(built, str):
            invalid.append(built)
            continue
        units.append(built)
        offered_by_id[built["id"]] = o
    return units, offered_by_id, invalid


def cause_label(cause: edit_mod.Cause | edit_mod.MergeCause | edit_mod.DivideCause) -> str:
    """Return the `removed ... <label>` text for an edit op cause (`"ml"` for negative placeholders)."""
    if cause["kind"] != "unit" or cause["decision"] is None:
        return cause["kind"]
    return "ml" if cause["decision"] < 0 else f"decision {cause['decision']}"


def _removed_ranges_for_context(state: _LoopState) -> tuple[question_store.QuestionRemovedRange, ...]:
    out: list[question_store.QuestionRemovedRange] = []
    for op in state.all_ops:
        if op["op"] == "remove_rows":
            lp = next((p for p in state.seg.cv.pages if p["page"] == op["page"]), None)
            if lp is None or lp["h"] <= 0:
                continue
            r0 = lp["top"] + round(op["rows"][0] * lp["th"] / lp["h"])
            r1 = lp["top"] + round(op["rows"][1] * lp["th"] / lp["h"])
            out.append({"start": r0, "end": r1, "label": f"removed {r0}:{r1} {cause_label(op['cause'])}"})
        elif op["op"] == "remove_page":
            lp = next((p for p in state.seg.cv.pages if p["page"] == op["page"]), None)
            if lp is None:
                continue
            r0, r1 = lp["top"], lp["top"] + lp["th"]
            out.append({"start": r0, "end": r1, "label": f"removed {r0}:{r1} {cause_label(op['cause'])}"})
    return tuple(out)


class UnitRenderTarget(NamedTuple):
    """Geometry and removed ranges needed to render 1 unit's `unit.png` (and optional `context.png`)."""

    unit_kind: str
    page: int
    rows: tuple[int, int]
    box: tuple[int, int, int, int] | None
    removed_ranges: Sequence[question_store.QuestionRemovedRange]


def render_canvas_rows(cv: canvas.Canvas, lo: int, hi: int) -> Image.Image:
    """Render canvas rows `[lo, hi)` at `cv.width` onto a white RGB image."""
    out = Image.new("RGB", (max(1, cv.width), max(1, hi - lo)), "white")
    for lp in cv.pages:
        ptop = lp["top"]
        pbot = ptop + lp["th"]
        if pbot <= lo or ptop >= hi or lp["th"] <= 0:
            continue
        im = images.open_flat(Path(lp["path"]))[0].convert("RGB")
        if im.width != cv.width or im.height != lp["th"]:
            im = im.resize((cv.width, lp["th"]))
        y0 = max(lo, ptop) - ptop
        y1 = min(hi, pbot) - ptop
        if y1 > y0:
            out.paste(im.crop((0, y0, cv.width, y1)), (0, max(lo, ptop) - lo))
    return out


def render_unit_image(chapter_id: int | None, cv: canvas.Canvas, target: UnitRenderTarget) -> Image.Image:
    """Render 1 unit's `unit.png` image without building `context.png` (used by ML scoring)."""
    if target.box is not None or (cv.layout == "pages" and target.unit_kind == "leaf"):
        lp = next((p for p in cv.pages if p["page"] == target.page), None)
        if lp is None:
            msg = f"chapter {chapter_id}: page {target.page} not in canvas"
            raise ValueError(msg)
        page_im = images.open_flat(Path(lp["path"]))[0].convert("RGB")
        if target.box is not None:
            x0, y0, x1, y1 = target.box
            return page_im.crop((x0, y0, x1, y1))
        return question_store.wash_canvas_ranges(page_im, lp, target.removed_ranges)
    r0, r1 = target.rows
    if r1 <= r0:
        return Image.new("RGB", (max(1, cv.width), 1), "white")
    return render_canvas_rows(cv, max(0, r0), min(cv.height, r1))


def render_unit_and_context(
    chapter_id: int | None,
    cv: canvas.Canvas,
    target: UnitRenderTarget,
) -> tuple[Image.Image, Image.Image]:
    """Render `(unit.png, context.png)` on the edited-so-far canvas."""
    if target.box is not None or (cv.layout == "pages" and target.unit_kind == "leaf"):
        lp = next((p for p in cv.pages if p["page"] == target.page), None)
        if lp is None:
            msg = f"chapter {chapter_id}: page {target.page} not in canvas"
            raise ValueError(msg)
        page_im = images.open_flat(Path(lp["path"]))[0].convert("RGB")
        if target.box is not None:
            x0, y0, x1, y1 = target.box
            unit_im = page_im.crop((x0, y0, x1, y1))
            context_im = question_store.render_page_context(
                cv, target.page, target.box, page_im=page_im, removed=target.removed_ranges
            )
            return unit_im, context_im
        unit_im = question_store.wash_canvas_ranges(page_im, lp, target.removed_ranges)
        context_im = question_store.render_page_context(cv, target.page, page_im=page_im, removed=target.removed_ranges)
        return unit_im, context_im
    r0, r1 = target.rows
    lo = max(0, r0 - question_store.CONTEXT_PX)
    hi = min(cv.height, r1 + question_store.CONTEXT_PX)
    if hi <= lo:
        unit_im = Image.new("RGB", (max(1, cv.width), 1), "white")
        return unit_im, unit_im
    ctx_strip = render_canvas_rows(cv, lo, hi)
    u_top = max(0, r0 - lo)
    u_bot = max(u_top + 1, min(ctx_strip.height, r1 - lo))
    unit_im = ctx_strip.crop((0, u_top, ctx_strip.width, u_bot))
    context_im = question_store.render_strip_context(ctx_strip, (lo, hi), (r0, r1), target.removed_ranges)
    return unit_im, context_im


def _check_d18_offers(state: _LoopState, det: determine.DetermineResult) -> None:
    if not state.offered_by_id:
        return
    for uid, off in state.offered_by_id.items():
        if uid in state.refused_offers:
            continue
        j = det.judgements.get(uid)
        if j is None or j.nature != "content":
            continue
        dec_id: int | None = j.decision_id
        dec_at: str | None = None
        if dec_id is not None and (d_row := state.decisions.row_by_id(dec_id)) is not None:
            dec_at = d_row.decided_at
        elif j.agreeing:
            matched_rows = [r for aid in j.agreeing if (r := state.decisions.row_by_id(aid)) is not None]
            if matched_rows:
                newest = max(matched_rows, key=lambda r: (r.decided_at, r.id))
                dec_id, dec_at = newest.id, newest.decided_at
        if dec_id is None or dec_at is None or dec_at >= off.offered_at:
            continue
        u = state.all_units_by_id.get(uid)
        if u is None:
            continue
        page_idx = u["pages"][0]["page"] if u["pages"] else off.page
        state.refused_offers[uid] = RefusedOffer(uid, off.id, dec_id, page_idx, u["rows"])


def _sighting_chapters(
    opts: RunOptions,
    key_kind: str,
    key_value: str,
    *,
    spot_reps: tuple[str, ...] = (),
    wording: str | None = None,
) -> int:
    """Count distinct chapter identities showing this unit (always >= 1)."""
    if opts.sightings is None:
        return 1
    found: set[str] = set()
    if spot_reps:
        for rep in spot_reps:
            found.update(opts.sightings.identities("template", rep))
    else:
        found.update(opts.sightings.identities(key_kind, key_value))
    if wording is not None:
        found.update(opts.sightings.identities("wording", wording))
    if opts.current_identity:
        found.add(opts.current_identity)
    return max(1, len(found))


def _question_semantic_ev(
    state: _LoopState,
    uid: int,
    u: segment.Unit,
    reasons: tuple[str, ...],
    ev: propose.UnitEvidence | None,
) -> propose.UnitEvidence | None:
    if (
        ev is None
        and propose.REASON_SEMANTIC in reasons
        and u["kind"] == "leaf"
        and (block_id := state.margined_leaves.get(uid)) is not None
    ):
        return state.evidence_cache.get(block_id)
    return ev


def _build_questions(state: _LoopState) -> tuple[WaitingQuestion, ...]:
    by_id = {u["id"]: u for u in state.active_units}
    s_by_id = {s["id"]: s for s in state.extras.spots}
    removed = _removed_ranges_for_context(state)
    out: list[WaitingQuestion] = []
    seen_spot_clusters: set[tuple[str, ...]] = set()
    wanted: list[tuple[int, tuple[str, ...], bool, int | None]] = [
        (uid, prop.reasons, False, None) for uid, prop in sorted(state.final_proposals.items())
    ]
    for uid, ref in sorted(state.refused_offers.items()):
        if uid not in state.final_proposals:
            wanted.append((uid, (propose.REASON_OFFERED,), True, ref.decision_id))
    for uid, reasons, is_d18, d18_id in wanted:
        ev = state.evidence_cache.get(uid)
        ocr_text = ev.ocr_text if ev is not None else ""
        wording = ev.wording if ev is not None else None
        unit_height = ev.unit_height if ev is not None else None
        offered = uid in state.offered_by_id
        if (u := by_id.get(uid) or (state.all_units_by_id.get(uid) if is_d18 else None)) is not None:
            extra: list[decision_store.KeySpec] = []
            if u["kind"] == "leaf" and (block_id := state.margined_leaves.get(uid)) is not None:
                blk = by_id.get(block_id) or state.all_units_by_id.get(block_id)
                if blk is not None:
                    extra.append(decision_store.KeySpec("signature", blk["signature"], None))
            if wording is not None and unit_height is not None:
                extra.append(decision_store.KeySpec("wording", wording, unit_height))
            page_idx = u["page_index"] if u["page_index"] is not None else (u["pages"][0]["page"] if u["pages"] else 0)
            sem_ev = _question_semantic_ev(state, uid, u, reasons, ev)
            sem_cited = sem_ev.semantic_cited if sem_ev is not None else ()
            cited = tuple(dict.fromkeys((*((d18_id,) if d18_id is not None else ()), *sem_cited)))
            chapters = _sighting_chapters(state.opts, "signature", u["signature"], wording=wording)
            out.append(
                WaitingQuestion(
                    unit_id=uid,
                    unit_kind=propose_lookup.unit_kind(u),
                    key_kind="signature",
                    key_value=u["signature"],
                    found_by=None,
                    extra_keys=tuple(extra),
                    spot_reps=(),
                    reasons=reasons,
                    offered=offered,
                    unsure=is_d18,
                    ocr_text=ocr_text,
                    wording=wording,
                    unit_height=unit_height,
                    ground=u["ground"],
                    zone=u["zone"],
                    page=page_idx,
                    rows=u["rows"],
                    box=None,
                    cited=cited,
                    removed_ranges=removed,
                    page_end=u["page_end"],
                    chapters=chapters,
                    semantic_own_series=sem_ev.semantic_own_series if sem_ev is not None else False,
                    semantic_reasons=sem_ev.semantic_reasons if sem_ev is not None else (),
                )
            )
        elif (s := s_by_id.get(uid)) is not None:
            reps = s["reps"] or (s["template"],)
            if reps in seen_spot_clusters:
                continue
            seen_spot_clusters.add(reps)
            chapters = _sighting_chapters(state.opts, "template", reps[0], spot_reps=reps, wording=wording)
            out.append(
                WaitingQuestion(
                    unit_id=uid,
                    unit_kind="spot",
                    key_kind="template",
                    key_value=reps[0],
                    found_by="spot",
                    extra_keys=(),
                    spot_reps=reps,
                    reasons=reasons,
                    offered=offered,
                    unsure=False,
                    ocr_text=ocr_text,
                    wording=wording,
                    unit_height=unit_height,
                    ground=s["ground"],
                    zone="body",
                    page=s["page"],
                    rows=s["rows"],
                    box=s["box"],
                    cited=(),
                    removed_ranges=removed,
                    chapters=chapters,
                )
            )
        else:
            msg = f"proposed unit {uid} missing from active units and spots"
            raise ValueError(msg)
    return tuple(out)


def _waiting_keys(state: _LoopState) -> tuple[tuple[tuple[str, str], ...], tuple[WaitingUnit, ...]]:
    by_id = {u["id"]: u for u in state.active_units}
    s_by_id = {s["id"]: s for s in state.extras.spots}
    keys_out: list[tuple[str, str]] = []
    units_out: list[WaitingUnit] = []
    seen: set[tuple[str, str]] = set()

    def _add(pair: tuple[str, str]) -> None:
        if pair not in seen:
            seen.add(pair)
            keys_out.append(pair)

    for uid in sorted(state.final_proposals):
        ev = state.evidence_cache.get(uid)
        wording = ev.wording if ev is not None else None
        unit_height = ev.unit_height if ev is not None else None
        if (u := by_id.get(uid)) is not None:
            _add(("signature", u["signature"]))
            units_out.append(
                WaitingUnit(
                    unit_kind=propose_lookup.unit_kind(u),
                    signature=u["signature"],
                    wording=wording,
                    unit_height=unit_height if wording is not None else None,
                )
            )
            # A margined leaf is settled by its sole block's decision too.
            sole_sig = _sole_block_sig(state, u)
            if sole_sig is not None and state.margined_leaves[uid] not in state.all_judgements:
                units_out.append(WaitingUnit(unit_kind="block", signature=sole_sig))
            if wording is not None:
                _add(("wording", wording))
        elif (s := s_by_id.get(uid)) is not None:
            # Spots resolve solely via cluster representative template keys in `propose_lookup._lookup_spots`
            # (never by wording).
            for rep_key in s["reps"] or (s["template"],):
                _add(("template", rep_key))
                units_out.append(WaitingUnit(unit_kind="spot", spot_template=rep_key))
    return tuple(keys_out), tuple(dict.fromkeys(units_out))


def _clean_state(state: _LoopState) -> cleanup.CleanupResult:
    return cleanup.clean(
        state.seg.cv,
        state.seg.canvas_seams,
        state.all_ops,
        state.all_taken,
        opts=cleanup.CleanupOptions(
            protected_ranges=_protected_ranges(state),
            render_cache=state.render_cache,
            native_cache=state.native_cache,
            rework=state.opts.rework,
        ),
    )


def render_infill_audit_pair(
    im: Image.Image,
    box: images.Box,
    mask: str,
    *,
    inpainter: images.Inpainter,
) -> tuple[Image.Image, Image.Image]:
    """Return `(before, after)` RGB crops padded by `INFILL_AUDIT_PAD` px (clamped to page bounds).

    Crops the per-axis union of `images.inpaint_patch_bounds` and the audit crop, then invokes `images.inpaint_blank`
    on the exact `inpaint_patch_bounds` slice so `after` is byte-identical to full-page inpainting without copying a
    full tall strip.
    """
    x0, y0, x1, y1 = box
    ax0 = max(0, x0 - INFILL_AUDIT_PAD)
    ay0 = max(0, y0 - INFILL_AUDIT_PAD)
    ax1 = min(im.width, x1 + INFILL_AUDIT_PAD)
    ay1 = min(im.height, y1 + INFILL_AUDIT_PAD)
    px0, py0, px1, py1 = images.inpaint_patch_bounds(im.width, im.height, box)
    ux0, uy0 = min(px0, ax0), min(py0, ay0)
    ux1, uy1 = max(px1, ax1), max(py1, ay1)
    union_im = im.crop((ux0, uy0, ux1, uy1)).convert("RGB")
    union_arr = np.asarray(union_im).copy()
    local_box = [x0 - px0, y0 - py0, x1 - px0, y1 - py0]
    patch = union_arr[py0 - uy0 : py1 - uy0, px0 - ux0 : px1 - ux0]
    painted_patch = images.inpaint_blank(patch, local_box, mask, inpainter)
    union_arr[py0 - uy0 : py1 - uy0, px0 - ux0 : px1 - ux0] = painted_patch
    before = union_im.crop((ax0 - ux0, ay0 - uy0, ax1 - ux0, ay1 - uy0))
    after = Image.fromarray(union_arr[ay0 - uy0 : ay1 - uy0, ax0 - ux0 : ax1 - ux0], "RGB")
    return before, after


def _render_infill_audits(
    state: _LoopState,
    surviving_ops: Sequence[edit_mod.EditOp],
    unit_no_by_id: Mapping[int, int],
) -> tuple[list[dossier_store.InfillAuditDraft], list[tuple[Path, str]]]:
    opts = state.opts
    if opts.write_nothing or outcome.INFILL_AUDIT_RATE <= 0:
        return [], []
    surviving_keys = {
        (op["page"], tuple(op["box"]), op["cause"]["unit"])
        for op in surviving_ops
        if op["op"] == "infill" and op["cause"]["kind"] == "unit"
    }
    if not surviving_keys:
        return [], []
    if opts.audit_scratch_dir is None or opts.audit_folder_prefix is None:
        msg = "audit_scratch_dir and audit_folder_prefix are required when infill ops survive and write_nothing=False"
        raise ValueError(msg)
    if opts.inpaint_fn is None:
        msg = "RunOptions.inpaint_fn is required when infill ops survive and write_nothing=False"
        raise ValueError(msg)
    drafts: list[dossier_store.InfillAuditDraft] = []
    files: list[tuple[Path, str]] = []
    for uid, cand in sorted(state.infill_candidates.items()):
        if (cand.page, tuple(cand.box), uid) not in surviving_keys:
            continue
        unit_no = unit_no_by_id.get(uid)
        lp = next((p for p in state.seg.cv.pages if p["page"] == cand.page), None)
        if unit_no is None or lp is None:
            msg = f"surviving infill candidate {uid} missing unit_no ({unit_no}) or page {cand.page}"
            raise ValueError(msg)
        im = state.native_cache.get(lp["path"])
        if im is None:
            im = strip.open_page(lp["path"])
            state.native_cache[lp["path"]] = im
        before, after = render_infill_audit_pair(im, cand.box, cand.mask, inpainter=opts.inpaint_fn)
        rel = f"infill-audit/{opts.audit_folder_prefix}-{unit_no}"
        folder = opts.audit_scratch_dir / f"{opts.audit_folder_prefix}-{unit_no}"
        folder.mkdir(parents=True, exist_ok=True)
        before.save(folder / "before.png", "PNG")
        after.save(folder / "after.png", "PNG")
        drafts.append(dossier_store.InfillAuditDraft(unit_no, cand.decision_id, rel))
        files.append((folder, rel))
    return drafts, files


def _build_dossier(
    state: _LoopState,
    ed: edit_mod.Edit,
    rounds_run: int,
) -> tuple[dossier_store.DossierDraft, tuple[tuple[Path, str], ...]]:
    judged_drafts: list[dossier_store.JudgedUnitDraft] = []
    unit_no_by_id: dict[int, int] = {}
    nature_counts: Counter[str] = Counter()
    res_counts: Counter[str] = Counter()

    for unit_no, uid in enumerate(sorted(state.all_resolutions)):
        res = state.all_resolutions[uid]
        unit_no_by_id[uid] = unit_no
        nature_counts[res.nature] += 1
        if res.resolution is not None:
            res_counts[res.resolution] += 1
        judged_drafts.append(
            dossier_store.JudgedUnitDraft(
                unit_no=unit_no,
                key_kind=res.key_kind,
                key_value=res.key_value,
                nature=res.nature,
                determiner=res.determiner,
                decision_id=res.decision_id,
                rule=res.rule,
                resolution=res.resolution,
                note=res.note,
            )
        )

    audit_drafts, audit_files = _render_infill_audits(state, ed["ops"], unit_no_by_id)
    units_count = (
        len(state.active_units)
        + len(state.retired_ids)
        + len(state.extras.placements)
        + len(state.all_spots_by_id)
        + len(state.stamp_rows)
    )
    opts = state.opts
    doc: dict[str, Json] = {"edit": _edit_to_json(ed), "rounds": rounds_run}
    if state.unpainted_stamps:
        doc["unpainted_stamps"] = state.unpainted_stamps
    dossier = dossier_store.DossierDraft(
        series_key=opts.series_key,
        chapter_id=opts.chapter_id,
        content_digest=opts.content_digest,
        decided_at=opts.decided_at,
        rounds=rounds_run,
        units=units_count,
        proposals=len(state.seen_proposals),
        natures=dict(nature_counts),
        resolutions=dict(res_counts),
        segment_version=state.seg.version,
        ocr_version=opts.ocr_version,
        document=doc,
        judged_units=tuple(judged_drafts),
        infill_audits=tuple(audit_drafts),
    )
    return dossier, tuple(audit_files)


def _protected_ranges(state: _LoopState) -> list[tuple[int, int]]:
    # Include retired units (e.g., content / contains-junk blocks split mid-loop) so cleanup never removes their rows.
    rows_by_id: dict[int, tuple[int, int]] = {uid: u["rows"] for uid, u in state.all_units_by_id.items()}
    rows_by_id.update({p["id"]: p["rows"] for p in state.extras.placements})
    rows_by_id.update({sid: s["rows"] for sid, s in state.all_spots_by_id.items()})
    rows_by_id.update(state.stamp_rows)
    kept = [
        rows_by_id[uid]
        for uid, res in state.all_resolutions.items()
        if uid in rows_by_id and (res.nature == "content" or res.resolution in ("blanked", "infilled", "kept"))
    ]
    # A mid-chapter block nobody decided may be a caption between 2 ad lines.
    active_by_id = {u["id"]: u for u in state.active_units}
    undecided = [
        u["rows"]
        for u in state.active_units
        if u["id"] not in state.all_resolutions
        and (
            propose.body_block(u, state.seg.cv.width)
            or propose.is_split_protected(
                u, state.margined_leaves, active_by_id, state.split_off, state.split_protected
            )
        )
    ]
    # A page that lost rows is no longer the unit ML kept: protecting it would publish what is left of a junk page.
    ml_kept = [
        rows_by_id[uid]
        for uid in sorted(state.ml_kept_ids)
        if not any(_ranges_overlap(rows_by_id[uid], taken) for taken in state.all_taken)
    ]
    return kept + undecided + ml_kept


def _accumulate_unique(
    target: list[scan_store.Sighting],
    seen: set[scan_store.Sighting],
    items: Iterable[scan_store.Sighting],
) -> None:
    for item in items:
        if item not in seen:
            seen.add(item)
            target.append(item)


def _record_round_outcomes(
    state: _LoopState,
    det: determine.DetermineResult,
    out: outcome.OutcomeResult,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], bool]:
    added_judgement = False
    for uid, j in det.judgements.items():
        if uid not in state.all_judgements:
            state.all_judgements[uid] = j
            added_judgement = True
    new_taken: list[tuple[int, int]] = []
    new_non_rep: list[tuple[int, int]] = []
    rows_by_id: dict[int, tuple[int, int]] = {u["id"]: u["rows"] for u in state.active_units}
    rows_by_id.update({p["id"]: p["rows"] for p in state.extras.placements})
    units_by_id = {u["id"]: u for u in state.active_units}
    wm = det.repeating.watermark_unit_ids
    for uid, res in out.resolutions.items():
        if uid not in state.all_resolutions:
            state.all_resolutions[uid] = res
            state.all_ops.extend(res.ops)
            if res.resolution == "removed" and (rng := rows_by_id.get(uid)) is not None:
                new_taken.append(rng)
                u = units_by_id.get(uid)
                j = det.judgements.get(uid)
                is_wm = uid in wm or (u is not None and u["parent"] in wm) or (j is not None and j.from_parent in wm)
                if not is_wm:
                    new_non_rep.append(rng)
        elif state.all_resolutions[uid].nature == "contains junk" and res.resolution is None:
            state.all_resolutions[uid] = res
    for cand in out.infill_candidates:
        state.infill_candidates.setdefault(cand.unit_id, cand)
    return new_taken, new_non_rep, added_judgement


def _sole_block_sig(state: _LoopState, u: segment.Unit) -> str | None:
    if u["kind"] != "leaf":
        return None
    block_id = state.margined_leaves.get(u["id"])
    if block_id is None:
        return None
    blk = state.all_units_by_id.get(block_id)
    return blk["signature"] if blk is not None else None


def _propagate_ml_to_children(
    uid: int,
    j: propose_lookup.Judgement,
    by_id: Mapping[int, segment.Unit],
    members_of: Mapping[int, Sequence[int]],
    judgements: dict[int, propose_lookup.Judgement],
) -> None:
    stack = list(members_of.get(uid, ()))
    seen: set[int] = set()
    while stack:
        mid = stack.pop()
        if mid in seen:
            continue
        seen.add(mid)
        child = by_id.get(mid)
        if child is None or child["kind"] != "block":
            continue
        if mid not in judgements:
            judgements[mid] = j._replace(from_parent=uid)
        stack.extend(members_of.get(mid, ()))


def _apply_acted_ml_sigs(
    state: _LoopState,
    det: determine.DetermineResult,
    members_of: Mapping[int, Sequence[int]],
) -> None:
    """Reuse existing acted ML placeholder ids symmetrically across round 1 and later rounds."""
    if not state.acted_ml_sigs:
        return
    by_id = {u["id"]: u for u in state.active_units}
    for u in state.active_units:
        uid = u["id"]
        if (
            uid not in det.remaining_proposals
            or uid in det.judgements
            or propose.is_split_protected(u, state.margined_leaves, by_id, state.split_off, state.split_protected)
        ):
            continue
        pid = determine.match_acted_ml_sig(u["signature"], _sole_block_sig(state, u), state.acted_ml_sigs)
        if pid is None:
            continue
        j = propose_lookup.Judgement(
            nature="junk",
            determiner=decision_store.ML,
            decision_id=pid,
            key_kind="signature",
            matched_by="own",
        )
        det.judgements[uid] = j
        del det.remaining_proposals[uid]
        _propagate_ml_to_children(uid, j, by_id, members_of, det.judgements)


def _note_ml_prediction(
    preds: dict[tuple[str, str], determine.MlPredictionDraft],
    draft: determine.MlPredictionDraft,
) -> None:
    """Keep the first prediction per `(key_kind, key_value)`; a `held` row gives way to a non-`held` one."""
    key = (draft.key_kind, draft.key_value)
    old = preds.get(key)
    if old is None or (old.outcome == "held" and draft.outcome != "held"):
        preds[key] = draft


class _MlScoreTarget(NamedTuple):
    score_fn: Callable[[ml_scorer.ScoreInput], ml_scorer.Score]
    removed_ranges: tuple[question_store.QuestionRemovedRange, ...]
    removed_spans: tuple[tuple[int, int], ...]
    ocr_text: str | None = None


def _score_unit_for_ml(
    state: _LoopState,
    target: _MlScoreTarget,
    u: segment.Unit,
    v3_kind: str,
    ev: propose.UnitEvidence | None,
) -> tuple[ml_scorer.Score, int]:
    wording = ev.wording if ev is not None else None
    chapters = _sighting_chapters(state.opts, "signature", u["signature"], wording=wording)
    cache_key = (u["id"], target.removed_spans)
    cached = state.ml_score_cache.get(cache_key)
    if cached is None:
        page_idx = u["page_index"] if u["page_index"] is not None else (u["pages"][0]["page"] if u["pages"] else 0)
        unit_im = render_unit_image(
            state.opts.chapter_id,
            state.seg.cv,
            UnitRenderTarget(u["kind"], page_idx, u["rows"], None, target.removed_ranges),
        )
        rgb = np.asarray(question_store.fit_unit(unit_im).convert("RGB"), dtype=np.uint8)
        emb = ml_scorer.decode_embedding(ev.clip_b64) if (ev is not None and ev.clip_b64 is not None) else None
        text = target.ocr_text if target.ocr_text is not None else (ev.ocr_text if ev is not None else "")
        inp = ml_scorer.ScoreInput(
            unit_kind=v3_kind,
            key=u["signature"],
            series_key=state.opts.series_key,
            rgb=rgb,
            zone=u["zone"],
            page_end=u["page_end"],
            text=text,
            rows=u["rows"] if v3_kind == "block" else None,
            height=state.seg.cv.height if v3_kind == "block" else None,
            removed=target.removed_spans,
            chapters=chapters,
            emb=emb,
        )
        cached = target.score_fn(inp)
        state.ml_score_cache[cache_key] = cached
    return cached, chapters


def _score_proposals_for_ml(
    state: _LoopState,
    removed_ranges: tuple[question_store.QuestionRemovedRange, ...],
) -> list[determine.MlScoreCandidate]:
    score_fn = state.opts.ml_score_fn
    if score_fn is None or not state.final_proposals:
        return []
    by_id = {u["id"]: u for u in state.active_units}
    removed_spans = tuple((r["start"], r["end"]) for r in removed_ranges)
    ml_target = _MlScoreTarget(score_fn, removed_ranges, removed_spans)
    uctx = determine.UnsafeJunkContext(
        state.all_units_by_id,
        state.last_members_of,
        state.margined_leaves,
        state.final_proposals,
        state.all_judgements,
    )
    out: list[determine.MlScoreCandidate] = []
    for uid, prop in sorted(state.final_proposals.items()):
        u = by_id.get(uid)
        if u is None:
            continue
        ev = state.evidence_cache.get(uid)
        v3_kind = determine.ml_eligible(
            state.seg.cv,
            u,
            ev,
            offered_ids=frozenset(state.offered_by_id),
            has_open_question=state.opts.has_open_question_fn,
        )
        if v3_kind is None:
            continue
        cached, chapters = _score_unit_for_ml(state, ml_target, u, v3_kind, ev)
        sem_ev = _question_semantic_ev(state, uid, u, prop.reasons, ev)
        texts = [ev.ocr_text] if ev is not None else []
        block_id = state.margined_leaves.get(uid)
        if block_id in by_id and (blk_ev := state.evidence_cache.get(block_id)) is not None:  # not one already cut
            texts.append(blk_ev.ocr_text)
        out.append(
            determine.MlScoreCandidate(
                unit=u,
                v3_kind=v3_kind,
                proposal=prop,
                score=cached,
                chapters=chapters,
                semantic_own_series=sem_ev.semantic_own_series if sem_ev is not None else False,
                sole_block_sig=_sole_block_sig(state, u),
                unsafe_junk=propose.is_split_protected(
                    u, state.margined_leaves, by_id, state.split_off, state.split_protected
                )
                or determine.is_unsafe_junk(
                    u,
                    prop,
                    uctx,
                    norm_height=determine.unit_norm_height(state.seg.cv, u, ev),
                ),
                junk_text=determine.names_junk(prop, texts, state.opts.words),
            )
        )
    return out


def _flush_held_keeps(state: _LoopState) -> None:
    for cand in state.first_pass_keeps:
        key = ("signature", cand.unit["signature"])
        if key not in state.ml_predictions:
            state.ml_predictions[key] = determine.MlPredictionDraft(
                "signature", cand.unit["signature"], cand.score.prob, "content", "held"
            )


def _apply_ml_junk_resolutions(
    state: _LoopState,
    j_res: determine.MlJunkResult,
    removed_ranges: tuple[question_store.QuestionRemovedRange, ...],
) -> None:
    by_id = {u["id"]: u for u in state.active_units}
    cand_by_uid = {d.unit_id: d for d in j_res.decisions}
    for uid, j in j_res.judgements.items():
        u = by_id[uid]
        if uid in cand_by_uid:
            d = cand_by_uid[uid]
            ev = state.evidence_cache.get(uid)
            prop = state.final_proposals[uid]
            sem_ev = _question_semantic_ev(state, uid, u, prop.reasons, ev)
            wording = ev.wording if ev is not None else None
            page_idx = u["page_index"] if u["page_index"] is not None else (u["pages"][0]["page"] if u["pages"] else 0)
            state.ml_decisions.append(
                MlDecisionDraft(
                    placeholder_id=d.placeholder_id,
                    unit_id=uid,
                    unit_kind=d.unit_kind,
                    keys=d.keys,
                    ground=u["ground"],
                    zone=u["zone"],
                    page_end=u["page_end"],
                    ocr_text=ev.ocr_text if ev is not None else "",
                    wording=wording,
                    unit_height=ev.unit_height if ev is not None else None,
                    chapters=_sighting_chapters(state.opts, "signature", u["signature"], wording=wording),
                    page=page_idx,
                    rows=u["rows"],
                    reasons=prop.reasons,
                    semantic_reasons=sem_ev.semantic_reasons if sem_ev is not None else (),
                    semantic_own_series=sem_ev.semantic_own_series if sem_ev is not None else False,
                    cited=sem_ev.semantic_cited if sem_ev is not None else (),
                    removed_ranges=removed_ranges,
                )
            )
        state.all_judgements[uid] = j
        state.final_proposals.pop(uid, None)
        _propagate_ml_to_children(uid, j, by_id, state.last_members_of, state.all_judgements)
    out = outcome.resolve(
        state.seg.cv,
        state.active_units,
        state.extras,
        state.all_judgements,
        outcome.ResolveOptions(
            decisions=state.decisions,
            watermark_ids=state.last_watermark_ids,
            evidence=state.evidence_cache,
            native_cache=state.native_cache,
        ),
    )
    det_stub = determine.DetermineResult(
        state.all_judgements,
        {},
        state.final_proposals,
        frozenset(),
        propose_lookup.RepeatingResult(tuple(state.last_repeating), state.credit_start, state.last_watermark_ids),
    )
    new_taken, new_non_rep, _ = _record_round_outcomes(state, det_stub, out)
    if new_taken:
        state.all_taken.extend(new_taken)
        state.non_repeating_taken.extend(new_non_rep)
        _retire_and_resegment(state, new_taken)


def _maybe_ml_junk(state: _LoopState) -> tuple[list[determine.MlScoreCandidate], bool]:
    """Score the open proposals and let the ML gate remove once; return the scores and whether it removed."""
    if state.opts.ml_score_fn is None or not state.final_proposals:
        return [], False
    removed_ranges = _removed_ranges_for_context(state)
    scored = _score_proposals_for_ml(state, removed_ranges)
    if not state.ml_junk_acted:
        state.first_pass_keeps = [c for c in scored if c.score.verdict == "keep"]
        j_ctx = determine.MlJunkContext(
            series_key=state.opts.series_key,
            ml_auto_junk=state.opts.ml_auto_junk,
            ml_retired_fn=state.opts.ml_retired_fn,
            acted_ml_sigs=state.acted_ml_sigs,
            next_placeholder_id=state.next_ml_placeholder_id,
            chapter_id=state.opts.chapter_id,
        )
        j_res = determine.apply_ml_junk(j_ctx, scored)
        for p in j_res.predictions:
            _note_ml_prediction(state.ml_predictions, p)
        state.acted_ml_sigs = list(j_res.acted_ml_sigs)
        state.next_ml_placeholder_id = j_res.next_placeholder_id
        if j_res.judgements:
            _apply_ml_junk_resolutions(state, j_res, removed_ranges)
            state.ml_junk_acted = True
            return scored, True
    else:
        for c in scored:
            if c.score.verdict == "junk":
                _note_ml_prediction(
                    state.ml_predictions,
                    determine.MlPredictionDraft("signature", c.unit["signature"], c.score.prob, "junk", "held"),
                )
    return scored, False


def _ml_keep(state: _LoopState, scored: Sequence[determine.MlScoreCandidate]) -> None:
    """Drop the proposals the ML gate keeps."""
    keep_preds, suppressed = determine.apply_ml_keep(state.opts.series_key, scored, chapter_id=state.opts.chapter_id)
    for p in keep_preds:
        _note_ml_prediction(state.ml_predictions, p)
    for uid in suppressed:
        state.final_proposals.pop(uid, None)
    # A margined leaf is asked about in its sole block's place, e.g. for the line between 2 cut ads.
    state.ml_kept_ids |= suppressed | {b for leaf, b in state.margined_leaves.items() if leaf in suppressed}


def _settle(state: _LoopState, *, may_carve: bool) -> bool:
    """Run ML Auto-JUNK, the carve step and ML Auto-KEEP on converged rounds; return True when a round must follow."""
    scored, acted = _maybe_ml_junk(state)
    if acted or (may_carve and _maybe_carve(state)):
        return True
    _ml_keep(state, scored)
    _flush_held_keeps(state)
    return False


def lift_offers(offered: dict[int, offer.OfferRow], margined: Mapping[int, int], judged: Container[int]) -> None:
    """Move an offer on the sole block of an undecided margined leaf to the leaf, which is asked about in its place."""
    for leaf_id, block_id in margined.items():
        moved = offered.get(block_id)
        if moved is None or leaf_id in judged or block_id in judged:
            continue
        del offered[block_id]
        own = offered.get(leaf_id)
        if own is None or moved.offered_at > own.offered_at:
            offered[leaf_id] = moved


def _drop_leaves_of_junk_blocks(state: _LoopState, det: determine.DetermineResult) -> None:
    """Ask nothing about a margined leaf whose sole block is `junk`: nothing is left on the page."""
    for leaf_id, block_id in state.margined_leaves.items():
        # A block removed in an earlier round is no longer active: only `all_judgements` holds it.
        block_j = det.judgements.get(block_id) or state.all_judgements.get(block_id)
        if block_j is not None and block_j.nature == "junk":
            det.remaining_proposals.pop(leaf_id, None)


def _run_round(state: _LoopState) -> bool:
    """Execute 1 propose -> determine -> outcome -> resegment round; return True if another round is needed."""
    opts = state.opts
    p_opts = propose.ProposeOptions(
        words=opts.words,
        domains=opts.domains,
        sightings=opts.sightings,
        current_identity=opts.current_identity,
        known_repeating=state.known_repeating,
        taken_ranges=state.non_repeating_taken,
        masked_taken=state.all_taken,
        modal_width=opts.modal_width,
        series_aspects=opts.series_aspects,
        lone_junction_pages=state.lone_pages,
        blank_rows=state.seg.canvas_seams.blank,
        ocr_fn=opts.ocr_fn,
        qr_fn=opts.qr_fn,
        embed_fn=opts.embed_fn,
        semantic_fn=opts.semantic_fn,
        evidence_cache=state.evidence_cache,
        precomputed_extras=state.extras,
        prior_judgements=state.all_judgements,
        prior_units=tuple(state.all_units_by_id.values()),
        prior_credit_start=state.credit_start,
        offered_ids=frozenset(state.offered_by_id),
        subsplit_clean_remainders=state.subsplit_clean_remainders,
        split_off=state.split_off,
        split_junk=state.split_junk,
        split_protected=state.split_protected,
    )
    p_res = propose.run(state.seg.cv, state.active_units, state.decisions, p_opts)
    state.margined_leaves.update(p_res.lookup.margined_leaves)
    state.last_members_of = dict(p_res.lookup.members_of)
    lift_offers(state.offered_by_id, p_res.lookup.margined_leaves, p_res.lookup.judgements)
    det = determine.apply_rules(
        state.seg.cv,
        state.active_units,
        p_res,
        opts.words,
        known_repeating=state.known_repeating,
    )
    _drop_leaves_of_junk_blocks(state, det)
    _apply_acted_ml_sigs(state, det, p_res.lookup.members_of)
    _check_d18_offers(state, det)
    state.evidence_cache.update(p_res.evidence)
    _accumulate_unique(state.last_sightings, state.seen_sightings, p_res.sightings)
    _accumulate_unique(state.last_repeating, state.seen_repeating, det.repeating.repeating_keys)
    state.known_repeating = list(dict.fromkeys([*state.known_repeating, *state.last_repeating]))
    state.last_watermark_ids = det.repeating.watermark_unit_ids
    if det.repeating.credit_start is not None:
        state.credit_start = (
            det.repeating.credit_start
            if state.credit_start is None
            else min(state.credit_start, det.repeating.credit_start)
        )

    out = outcome.resolve(
        state.seg.cv,
        state.active_units,
        state.extras,
        det.judgements,
        outcome.ResolveOptions(
            decisions=state.decisions,
            watermark_ids=det.repeating.watermark_unit_ids,
            evidence=state.evidence_cache,
            native_cache=state.native_cache,
        ),
    )
    new_taken, new_non_rep, added_judgement = _record_round_outcomes(state, det, out)
    state.seen_proposals.update(det.remaining_proposals)
    state.final_proposals = dict(det.remaining_proposals)

    if new_taken:
        state.all_taken.extend(new_taken)
        state.non_repeating_taken.extend(new_non_rep)
        _retire_and_resegment(state, new_taken)
    return bool(new_taken or added_judgement or det.newly_unsuppressed_parents)


def scan_chapter(
    seg: segment.SegmentResult,
    decisions: decision_store.Decisions,
    opts: RunOptions,
    *,
    extras: propose_lookup.PageScanExtras | None = None,
) -> ScanChapterResult:
    """Pass 1 (scan-only): scan overlays, extract initial Propose evidence/OCR, emit sightings, decide nothing.

    Raises `propose.NonConvergenceError` or `propose.NeedsHumanError` for the caller to report `needs_human`.
    """
    if extras is None:
        search_tpls = list(decisions.search_templates().values())
        extras = propose_lookup.scan_page_extras(
            seg.cv,
            seg.units,
            search_tpls,
            propose_lookup.ScanExtrasOptions(next_id=overlay_start_id(seg), modal_width=opts.modal_width),
        )
    p_opts = propose.ProposeOptions(
        words=opts.words,
        domains=opts.domains,
        sightings=opts.sightings,
        current_identity=opts.current_identity,
        known_repeating=opts.known_repeating,
        modal_width=opts.modal_width,
        series_aspects=opts.series_aspects,
        lone_junction_pages=_lone_junction_pages(seg),
        blank_rows=seg.canvas_seams.blank,
        ocr_fn=opts.ocr_fn,
        qr_fn=opts.qr_fn,
        embed_fn=opts.embed_fn,
        semantic_fn=opts.semantic_fn,
        precomputed_extras=extras,
    )
    p_res = propose.run(seg.cv, seg.units, decisions, p_opts)
    return ScanChapterResult(
        seg=seg,
        extras=extras,
        evidence=p_res.evidence,
        sightings=p_res.sightings,
        repeating=p_res.lookup.repeating,
        skipped_ocr_ids=p_res.skipped_ocr_ids,
    )


OFFER_HOLD_PREFIX = "offer "
OFFER_HOLD_SUFFIX = " (D18)"


def _d18_result(state: _LoopState, rounds_run: int) -> RunResult:
    wait_keys, wait_units = _waiting_keys(state)
    questions = _build_questions(state)
    first = min(state.refused_offers.values(), key=lambda r: r.offer_id)
    reason = (
        f"{OFFER_HOLD_PREFIX}{first.offer_id} (page {first.page})"
        f" conflicts with content decision {first.decision_id}{OFFER_HOLD_SUFFIX}"
    )
    return RunResult(
        status="needs_human",
        rounds=rounds_run,
        waiting_keys=wait_keys,
        waiting_units=wait_units,
        proposal_count=len(state.final_proposals) + len(state.refused_offers),
        sightings=tuple(state.last_sightings),
        repeating_keys=tuple(state.last_repeating),
        reason=reason,
        questions=questions,
        refused_offers=tuple(state.refused_offers.values()),
        ml_decisions=tuple(state.ml_decisions),
        ml_predictions=tuple(state.ml_predictions.values()),
    )


def _waiting_result(state: _LoopState, rounds_run: int) -> RunResult:
    wait_keys, wait_units = _waiting_keys(state)
    questions = _build_questions(state)
    partial_edit: edit_mod.Edit | None = None
    reason: str | None = None
    if state.opts.write_nothing:
        partial_clean = _clean_state(state)
        if partial_clean.kept_problem is not None:
            reason = partial_clean.kept_problem
        else:
            partial_edit = partial_clean.edit
    return RunResult(
        status="waiting",
        rounds=rounds_run,
        edit=partial_edit,
        reason=reason,
        waiting_keys=wait_keys,
        waiting_units=wait_units,
        proposal_count=len(state.final_proposals),
        sightings=tuple(state.last_sightings),
        repeating_keys=tuple(state.last_repeating),
        questions=questions,
        ml_decisions=tuple(state.ml_decisions),
        ml_predictions=tuple(state.ml_predictions.values()),
    )


def _next_stamp_overlay_id(state: _LoopState) -> int:
    highest = max(
        (
            overlay_start_id(state.seg) - 1,
            *state.all_units_by_id,
            *(p["id"] for p in state.extras.placements),
            *state.all_spots_by_id,
            *state.all_resolutions,
            *state.stamp_rows,
        ),
    )
    return highest + 1


def _existing_overlay_boxes(state: _LoopState) -> dict[int, list[images.Box]]:
    out: dict[int, list[images.Box]] = {}
    for op in state.all_ops:
        if op["op"] == "blank" or op["op"] == "infill":
            x0, y0, x1, y1 = op["box"]
            out.setdefault(op["page"], []).append((x0, y0, x1, y1))
    return out


ML_STOP = "the ML gate did not clear the unit"
OPEN_QUESTION = "a question on the unit is open"


@dataclass
class _StampPassState:
    boxes_fn: Callable[[Image.Image], list[ocr.TextBox]]
    stamp_ctx: ocr_stamps.StampContext
    merged_taken: list[tuple[int, int]]
    existing_boxes: dict[int, list[images.Box]]
    removed_ranges: tuple[question_store.QuestionRemovedRange, ...]
    removed_spans: tuple[tuple[int, int], ...]
    by_id: dict[int, segment.Unit]
    cleared_reactive: set[int] = field(default_factory=set)
    evaluated_proactive: set[int] = field(default_factory=set)
    chapter_triggered: bool = False
    boxes: dict[tuple[int, int], list[ocr.TextBox]] = field(default_factory=dict)
    stopped: dict[int, str] = field(default_factory=dict)
    unpainted: list[tuple[str, tuple[tuple[int, int], ...]]] = field(default_factory=list)


def _unit_boxes(state: _LoopState, pstate: _StampPassState, u: segment.Unit) -> list[ocr.TextBox]:
    """Return the text boxes of `u`'s rows, read once per run."""
    if u["rows"] not in pstate.boxes:
        im = canvas.render_rows(state.seg.cv, u["rows"][0], u["rows"][1], state.render_cache)
        pstate.boxes[u["rows"]] = pstate.boxes_fn(im)
    return pstate.boxes[u["rows"]]


def _chapter_stamp_triggered(state: _LoopState) -> bool:
    for u in state.active_units:
        uid = u["id"]
        ev = state.evidence_cache.get(uid)
        if ev is None or ev.qr_junk:
            continue
        res = state.all_resolutions.get(uid)
        if res is not None and res.nature == "junk":
            continue
        if ocr_stamps.might_contain_stamp(ev.ocr_text):
            return True
    return False


def _has_content_descendant(state: _LoopState, u: segment.Unit, by_id: Mapping[int, segment.Unit]) -> bool:
    stack = list(u["members"])
    seen: set[int] = set()
    while stack:
        mid = stack.pop()
        if mid in seen:
            continue
        seen.add(mid)
        res = state.all_resolutions.get(mid)
        if res is not None and res.nature == "content":
            return True
        child = by_id.get(mid) or state.all_units_by_id.get(mid)
        if child is not None:
            stack.extend(child["members"])
    return False


def _proactive_ml_passes(
    pstate: _StampPassState,
    state: _LoopState,
    u: segment.Unit,
    ev: propose.UnitEvidence | None,
    *,
    ocr_text: str | None = None,
) -> bool:
    score_fn = state.opts.ml_score_fn
    if score_fn is None:
        return True
    v3_kind = determine.ml_eligible(
        state.seg.cv,
        u,
        ev,
        offered_ids=frozenset(state.offered_by_id),
        has_open_question=state.opts.has_open_question_fn,
    )
    if v3_kind is not None:
        ml_target = _MlScoreTarget(score_fn, pstate.removed_ranges, pstate.removed_spans, ocr_text)
        scored, _ = _score_unit_for_ml(state, ml_target, u, v3_kind, ev)
        return scored.prob < PROACTIVE_MAX_ML_PROB
    norm_h = determine.unit_norm_height(state.seg.cv, u, ev)
    return u["kind"] == "block" and u["page_end"] is None and norm_h > ml_features.MAX_BLOCK_PX


def _record_stamp_matches(
    state: _LoopState,
    u: segment.Unit,
    matches: Sequence[ocr_stamps.StampMatch],
    existing_boxes: dict[int, list[images.Box]],
) -> None:
    next_id = _next_stamp_overlay_id(state)
    for m in matches:
        oid = next_id
        next_id += 1
        rule = f"ocr_stamp:{m.profile}"
        op: edit_mod.InfillOp = {
            "op": "infill",
            "page": m.page,
            "box": list(m.box),
            "mask": m.mask,
            "cause": {"kind": "unit", "unit": oid, "decision": None, "rule": rule},
        }
        state.all_ops.append(op)
        state.all_resolutions[oid] = outcome.UnitResolution(
            oid, "signature", u["signature"], "junk", "rule", None, rule, "infilled", None, (op,)
        )
        state.infill_candidates[oid] = outcome.InfillCandidate(oid, None, m.page, m.box, m.mask, m.rows)
        state.stamp_rows[oid] = u["rows"]
        existing_boxes.setdefault(m.page, []).append(m.box)


def _run_reactive_stamp_pass(state: _LoopState, pstate: _StampPassState) -> None:
    reactive_ids = sorted(
        (
            uid
            for uid, res in state.all_resolutions.items()
            if res.nature == "contains junk" and res.resolution == "kept" and uid in pstate.by_id
        ),
        key=lambda uid: (0 if pstate.by_id[uid]["kind"] == "block" else 1, uid),
    )
    for uid in reactive_ids:
        u = pstate.by_id[uid]
        ev = state.evidence_cache.get(uid)
        has_cleared_child = u["kind"] == "leaf" and any(mid in pstate.cleared_reactive for mid in u["members"])
        if ev is not None and (
            ev.qr_junk or (not has_cleared_child and not ocr_stamps.might_contain_stamp(ev.ocr_text))
        ):
            continue
        im = canvas.render_rows(state.seg.cv, u["rows"][0], u["rows"][1], state.render_cache)
        boxes = pstate.boxes_fn(im)
        res = ocr_stamps.find_stamps(state.seg.cv, u, boxes, pstate.stamp_ctx)
        if res.matches:
            _record_stamp_matches(state, u, res.matches, pstate.existing_boxes)
            old = state.all_resolutions[uid]
            state.all_resolutions[uid] = old._replace(resolution=None, note=None)
            pstate.cleared_reactive.add(uid)
            pstate.chapter_triggered = True
            continue
        if (
            u["kind"] == "leaf"
            and res.refused is None
            and any(mid in pstate.cleared_reactive for mid in u["members"])
            and not any(_is_unresolved_cj(state, mid) or mid in state.final_proposals for mid in u["members"])
            and ocr_stamps.residual_clean(state.seg.cv, u, boxes, pstate.stamp_ctx)
        ):
            old = state.all_resolutions[uid]
            state.all_resolutions[uid] = old._replace(resolution=None, note=None)
            pstate.cleared_reactive.add(uid)


def _cached_unit_blocked(
    state: _LoopState,
    pstate: _StampPassState,
    u: segment.Unit,
    live_margined: Mapping[int, int],
    margined_blocks: frozenset[int],
) -> bool:
    uid = u["id"]
    if uid in state.all_resolutions or u["kind"] not in ("block", "leaf"):
        return True
    if _is_covered(u["rows"], pstate.merged_taken) or uid in margined_blocks:
        return True
    if (
        u["kind"] == "leaf"
        and u["members"]
        and uid not in live_margined
        and (uid not in state.final_proposals or _has_content_descendant(state, u, pstate.by_id))
    ):
        return True
    parent_id = u["parent"]
    return parent_id is not None and (parent_id in state.offered_by_id or _is_unresolved_cj(state, parent_id))


def _leaf_or_sole_open_question(
    state: _LoopState,
    pstate: _StampPassState,
    u: segment.Unit,
    sole_id: int | None,
) -> bool:
    has_q = state.opts.has_open_question_fn
    if has_q is None:
        return False
    if has_q(u["signature"]):
        return True
    if sole_id is not None and (sole := pstate.by_id.get(sole_id)) is not None:
        return has_q(sole["signature"])
    return False


def _is_dirty_protected(state: _LoopState, u: segment.Unit) -> bool:
    if state.split_protected.get(u["rows"]) == "dirty":
        return True
    sole_id = state.margined_leaves.get(u["id"])
    sole = state.all_units_by_id.get(sole_id) if sole_id is not None else None
    return sole is not None and state.split_protected.get(sole["rows"]) == "dirty"


def _unit_proposal_guarded(state: _LoopState, u: segment.Unit) -> bool:
    if u["id"] in state.offered_by_id or propose.within_any(u["rows"], state.split_junk):
        return True
    if _is_dirty_protected(state, u):
        return True
    prop = state.final_proposals.get(u["id"])
    return prop is not None and (propose.REASON_OFFERED in prop.reasons or propose.REASON_RECURRING in prop.reasons)


def _check_cleared_margined_leaf(
    state: _LoopState,
    pstate: _StampPassState,
    u: segment.Unit,
    sole_id: int,
) -> tuple[bool, ocr_stamps.StampResult | None]:
    if _is_unresolved_cj(state, sole_id):
        return True, None
    uid = u["id"]
    if sole_id not in pstate.cleared_reactive or uid not in state.final_proposals:
        return False, None
    ev = state.evidence_cache.get(uid)
    if (
        _unit_proposal_guarded(state, u)
        or _leaf_or_sole_open_question(state, pstate, u, sole_id)
        or (ev is not None and ev.qr_junk)
    ):
        return False, None
    boxes = _unit_boxes(state, pstate, u)
    res = ocr_stamps.find_stamps(state.seg.cv, u, boxes, pstate.stamp_ctx)
    if not res.matches and res.refused is None and ocr_stamps.residual_clean(state.seg.cv, u, boxes, pstate.stamp_ctx):
        state.final_proposals.pop(uid, None)
        return True, None
    return False, res


def _cached_unit_proactive_eligible(
    state: _LoopState,
    u: segment.Unit,
    ev: propose.UnitEvidence | None,
) -> bool:
    if ev is None or ev.qr_junk or not ocr_stamps.might_contain_stamp(ev.ocr_text):
        return False
    if _unit_proposal_guarded(state, u):
        return False
    return determine.unit_norm_height(state.seg.cv, u, ev) >= PROACTIVE_MIN_NORM_HEIGHT


def _run_proactive_cached_stamp_pass(state: _LoopState, pstate: _StampPassState) -> None:
    live_margined = propose_lookup.find_margined_leaves(state.active_units)
    margined_blocks = frozenset(live_margined.values())
    for u in sorted(state.active_units, key=lambda item: item["id"]):
        uid = u["id"]
        if _cached_unit_blocked(state, pstate, u, live_margined, margined_blocks):
            continue
        cached_res: ocr_stamps.StampResult | None = None
        if uid in live_margined:
            skip, cached_res = _check_cleared_margined_leaf(state, pstate, u, live_margined[uid])
            if skip:
                continue
        ev = state.evidence_cache.get(uid)
        if not _cached_unit_proactive_eligible(state, u, ev):
            continue
        pstate.evaluated_proactive.add(uid)
        if _leaf_or_sole_open_question(state, pstate, u, live_margined.get(uid)):
            pstate.stopped[uid] = OPEN_QUESTION
            continue
        if not _proactive_ml_passes(pstate, state, u, ev):
            pstate.stopped[uid] = ML_STOP
            continue
        if cached_res is None:
            cached_res = ocr_stamps.find_stamps(state.seg.cv, u, _unit_boxes(state, pstate, u), pstate.stamp_ctx)
        if cached_res.matches:
            _record_stamp_matches(state, u, cached_res.matches, pstate.existing_boxes)
            state.final_proposals.pop(uid, None)


def _unpainted_reason(
    state: _LoopState,
    pstate: _StampPassState,
    u: segment.Unit,
    res: ocr_stamps.StampResult,
    ocr_text: str,
) -> str | None:
    """Return why the stamps found in a unit the body scan read stay unpainted, None when they may be painted."""
    if res.refused is not None:
        return res.refused
    has_q = state.opts.has_open_question_fn
    if has_q is not None and has_q(u["signature"]):
        return OPEN_QUESTION
    if res.matches and not _proactive_ml_passes(pstate, state, u, None, ocr_text=ocr_text):
        return ML_STOP
    return None


def _rows_held(page: canvas.CanvasPage, rows: tuple[int, int]) -> int:
    return min(rows[1], page["top"] + page["th"]) - max(rows[0], page["top"])


def _note_unpainted_stamps(state: _LoopState, pstate: _StampPassState) -> None:
    """List each address no pass painted on `state.unpainted_stamps`, once, unless it lies on a decided unit."""
    cv = state.seg.cv
    for u in sorted(state.active_units, key=lambda item: (item["id"] not in pstate.evaluated_proactive, item["id"])):
        ev = state.evidence_cache.get(u["id"])
        if (
            ev is None
            or not ocr_stamps.might_contain_stamp(ev.ocr_text)
            or u["id"] in state.all_resolutions
            or _is_covered(u["rows"], pstate.merged_taken)
        ):
            continue
        res = ocr_stamps.find_stamps(cv, u, _unit_boxes(state, pstate, u), pstate.stamp_ctx)
        reason = res.refused or pstate.stopped.get(u["id"], "no stamp pass may paint in this unit")
        pstate.unpainted.append((reason, res.lines))
    known = [au["rows"] for au in state.active_units if au["id"] in state.all_resolutions]
    for reason, lines in pstate.unpainted:
        for rows in lines:
            if any(_ranges_overlap(rows, k) for k in known):
                continue
            known.append(rows)
            spans = canvas.box_to_pages(cv, (0, rows[0], cv.width, rows[1]), min_share=0.0)
            at = max(spans, key=lambda sp: _rows_held(cv.pages[sp.pos], rows))
            state.unpainted_stamps.append({"page": at.page, "rows": [at.box[1], at.box[3]], "reason": reason})


def _run_body_pages_branch(state: _LoopState, pstate: _StampPassState) -> None:
    cv = state.seg.cv
    ez_set = frozenset((*cv.end_zones.first_pages, *cv.end_zones.last_pages))
    has_q = state.opts.has_open_question_fn
    for pos, lp in enumerate(cv.pages):
        if pos in ez_set or lp["th"] <= 0:
            continue
        page_rows = (lp["top"], lp["top"] + lp["th"])
        if propose.norm_height(lp["th"], cv.width) < PROACTIVE_MIN_NORM_HEIGHT or _is_covered(
            page_rows, pstate.merged_taken
        ):
            continue
        ov = [au for au in state.active_units if _ranges_overlap(au["rows"], page_rows)]
        if any(
            au["id"] in state.offered_by_id
            or au["id"] in pstate.evaluated_proactive
            or (has_q is not None and has_q(au["signature"]))
            or ((ev := state.evidence_cache.get(au["id"])) is not None and ev.qr_junk)
            for au in ov
        ):
            continue
        im = canvas.render_rows(cv, page_rows[0], page_rows[1], state.render_cache)
        boxes = pstate.boxes[page_rows] = pstate.boxes_fn(im)
        if not any(ocr_stamps.might_contain_stamp(t) for _, t in boxes):
            continue
        page_unit: segment.Unit = {
            "id": -(pos + 1),
            "kind": "leaf",
            "rows": page_rows,
            "box": (0, page_rows[0], cv.width, page_rows[1]),
            "pages": [{"page": lp["page"], "y0": 0, "y1": lp["h"]}],
            "zone": "body",
            "ground": "own",
            "signature": images.sig_to_str(images.signature(im)),
            "parent": None,
            "members": [],
            "page_index": lp["page"],
            "page_end": None,
            "seams": [],
        }
        res = ocr_stamps.find_stamps(cv, page_unit, boxes, pstate.stamp_ctx)
        if any(
            au["id"] in state.all_resolutions and _ranges_overlap(m.rows, au["rows"]) for m in res.matches for au in ov
        ):
            reason = "a stamp of the page lies on a decided unit"
        else:
            reason = _unpainted_reason(state, pstate, page_unit, res, "\n".join(t for _, t in boxes))
        if reason is None:
            _record_stamp_matches(state, page_unit, res.matches, pstate.existing_boxes)
        else:
            pstate.unpainted.append((reason, res.lines))


def _run_body_blocks_branch(state: _LoopState, pstate: _StampPassState) -> None:
    cv = state.seg.cv
    has_q = state.opts.has_open_question_fn
    for u in sorted(state.active_units, key=lambda item: item["id"]):
        uid = u["id"]
        if (
            u["zone"] != "body"
            or u["kind"] != "block"
            or uid in state.all_resolutions
            or uid in state.offered_by_id
            or uid in state.evidence_cache
            or _is_covered(u["rows"], pstate.merged_taken)
            or propose.norm_height(u["rows"][1] - u["rows"][0], cv.width) < PROACTIVE_MIN_NORM_HEIGHT
            or (has_q is not None and has_q(u["signature"]))
        ):
            continue
        boxes = _unit_boxes(state, pstate, u)
        if not any(ocr_stamps.might_contain_stamp(t) for _, t in boxes):
            continue
        res = ocr_stamps.find_stamps(cv, u, boxes, pstate.stamp_ctx)
        reason = _unpainted_reason(state, pstate, u, res, "\n".join(t for _, t in boxes))
        if reason is None:
            _record_stamp_matches(state, u, res.matches, pstate.existing_boxes)
        else:
            pstate.unpainted.append((reason, res.lines))


def _maybe_resolve_ocr_stamps(state: _LoopState) -> None:
    """Resolve profiled compact site stamps reactively, proactively on cached units, and on triggered body units."""
    boxes_fn = state.opts.ocr_boxes_fn
    if boxes_fn is None:
        return
    merged_taken = _merge_taken(state.all_taken)
    existing_boxes = _existing_overlay_boxes(state)
    removed_ranges = _removed_ranges_for_context(state)
    pstate = _StampPassState(
        boxes_fn=boxes_fn,
        stamp_ctx=ocr_stamps.StampContext(
            words=state.opts.words,
            domains=state.opts.domains,
            taken_ranges=merged_taken,
            existing_overlays=existing_boxes,
            native_cache=state.native_cache,
        ),
        merged_taken=merged_taken,
        existing_boxes=existing_boxes,
        removed_ranges=removed_ranges,
        removed_spans=tuple((r["start"], r["end"]) for r in removed_ranges),
        by_id={u["id"]: u for u in state.active_units},
        chapter_triggered=_chapter_stamp_triggered(state),
    )
    _run_reactive_stamp_pass(state, pstate)
    _run_proactive_cached_stamp_pass(state, pstate)
    if state.refused_offers or state.final_proposals:
        return
    if pstate.chapter_triggered or state.opts.series_has_ocr_stamp:
        if state.seg.cv.layout == "pages" and state.seg.cv.split is None:
            _run_body_pages_branch(state, pstate)
        else:
            _run_body_blocks_branch(state, pstate)
    _note_unpainted_stamps(state, pstate)


def _is_unresolved_cj(state: _LoopState, uid: int) -> bool:
    res = state.all_resolutions.get(uid)
    return res is not None and res.nature == "contains junk" and res.resolution == "kept"


def _cj_clear_ready(state: _LoopState, cj_uid: int) -> bool:
    cj_u = state.all_units_by_id.get(cj_uid)
    if cj_u is None:
        return False
    lo, hi = cj_u["rows"]
    # On `strip` a piece can itself be `contains junk` and cleared, its stamp painted out.
    cleared = {
        uid
        for uid, res in state.all_resolutions.items()
        if state.seg.cv.layout == "strip" and res.nature == "contains junk" and res.resolution is None
    }
    has_removed = any(
        uid != cj_uid
        and (res.resolution == "removed" or uid in cleared)
        and (u := state.all_units_by_id.get(uid)) is not None
        and u["kind"] == "block"
        and lo <= u["rows"][0]
        and u["rows"][1] <= hi
        for uid, res in state.all_resolutions.items()
    )
    if not has_removed:
        return False
    for au in state.active_units:
        aid = au["id"]
        if aid == cj_uid or au["kind"] != "block" or not (lo <= au["rows"][0] and au["rows"][1] <= hi):
            continue
        if aid in state.final_proposals:
            return False
        ares = state.all_resolutions.get(aid)
        decided_ok = ares is not None and (
            aid in cleared or ares.nature == "content" or ares.resolution in ("removed", "blanked", "infilled")
        )
        if not decided_ok and au["rows"] not in state.subsplit_clean_remainders:
            return False
    return True


def _maybe_clear_subsplit_cj(state: _LoopState) -> None:
    """Clear `contains junk` (`kept`) resolutions on sub-split parents once >=1 child removed and others clean."""
    for cj_uid in sorted(state.subsplit_cj_uids):
        if _is_unresolved_cj(state, cj_uid) and _cj_clear_ready(state, cj_uid):
            old = state.all_resolutions[cj_uid]
            state.all_resolutions[cj_uid] = old._replace(resolution=None, note=None)


def _run_to_result(state: _LoopState, rounds_run: int) -> RunResult:
    _maybe_clear_subsplit_cj(state)
    if state.refused_offers:
        return _d18_result(state, rounds_run)
    if state.final_proposals:
        return _waiting_result(state, rounds_run)
    clean_res = _clean_state(state)
    if clean_res.kept_problem is not None:
        return RunResult(
            status="needs_human",
            rounds=rounds_run,
            edit=clean_res.edit,
            reason=clean_res.kept_problem,
            sightings=tuple(state.last_sightings),
            repeating_keys=tuple(state.last_repeating),
        )
    kept_notes = tuple(
        outcome.format_kept_notes(
            state.all_resolutions,
            state.all_units_by_id,
            {p["id"]: p for p in state.extras.placements},
            state.all_spots_by_id,
        )
    )
    dossier, audit_files = _build_dossier(state, clean_res.edit, rounds_run)
    return RunResult(
        status="done",
        rounds=rounds_run,
        edit=clean_res.edit,
        dossier=dossier,
        kept_notes=kept_notes,
        sightings=tuple(state.last_sightings),
        repeating_keys=tuple(state.last_repeating),
        audit_files=audit_files,
        ml_decisions=tuple(state.ml_decisions),
        ml_predictions=tuple(state.ml_predictions.values()),
    )


class _SubsplitTarget(NamedTuple):
    uid: int
    unit_kind: segment.UnitKind
    scan_rows: tuple[int, int]
    ev: propose.UnitEvidence | None
    retire_id: int | None


@dataclass
class _SubsplitWork:
    out_units: list[segment.Unit]
    by_id: dict[int, segment.Unit]
    merged_all: list[tuple[int, int]]
    live_margined: dict[int, int]
    next_id: int
    changed: bool = False


def _subsplit_leaf_target(
    state: _LoopState,
    u: segment.Unit,
    work: _SubsplitWork,
) -> _SubsplitTarget | None:
    uid = u["id"]
    allow_cj = state.seg.cv.layout == "pages"
    if uid in work.live_margined:
        sole_id = work.live_margined[uid]
        sole = work.by_id.get(sole_id)
        sole_blocked = sole_id in state.all_judgements and not (allow_cj and _is_unresolved_cj(state, sole_id))
        if sole is None or sole_id in state.offered_by_id or sole_blocked:
            return None
        ev = state.evidence_cache.get(sole_id) or state.evidence_cache.get(uid)
        return _SubsplitTarget(uid, "leaf", sole["rows"], ev, sole_id)
    if u["members"] or any(_ranges_overlap(u["rows"], tr) for tr in work.merged_all):
        return None
    return _SubsplitTarget(uid, "leaf", u["rows"], state.evidence_cache.get(uid), None)


def _subsplit_target(state: _LoopState, uid: int, work: _SubsplitWork) -> _SubsplitTarget | None:
    u = work.by_id.get(uid)
    is_cj = _is_unresolved_cj(state, uid)
    if u is None or u["zone"] == "body" or propose.within_any(u["rows"], state.carved):
        return None
    if (uid in state.all_judgements and not is_cj) or uid in state.offered_by_id:
        return None
    prop = state.final_proposals.get(uid)
    if prop is not None and propose.REASON_OFFERED in prop.reasons:
        return None
    if u["kind"] == "leaf":
        return _subsplit_leaf_target(state, u, work)
    return _SubsplitTarget(uid, "block", u["rows"], state.evidence_cache.get(uid), uid)


def _record_subsplit_cj_uids(
    state: _LoopState,
    work: _SubsplitWork,
    target: _SubsplitTarget,
    children: Sequence[segment.Unit],
) -> None:
    target_unit = work.by_id.get(target.retire_id if target.retire_id is not None else target.uid)
    candidates = [
        target.uid,
        target.retire_id,
        target_unit["parent"] if target_unit is not None else None,
        *(child["parent"] for child in children),
    ]
    for uid in candidates:
        if uid is not None and _is_unresolved_cj(state, uid):
            state.subsplit_cj_uids.add(uid)


def _retire_subsplit_unit(state: _LoopState, work: _SubsplitWork, target: _SubsplitTarget, retire_id: int) -> None:
    state.retired_ids.add(retire_id)
    work.out_units = [unit for unit in work.out_units if unit["id"] != retire_id]
    work.by_id.pop(retire_id, None)
    for unit in work.out_units:
        if retire_id in unit["members"]:
            unit["members"] = [m for m in unit["members"] if m != retire_id]
    if target.unit_kind == "leaf":
        state.margined_leaves.pop(target.uid, None)
    for leaf_id in [lid for lid, sole_id in state.margined_leaves.items() if sole_id == retire_id]:
        state.margined_leaves.pop(leaf_id, None)


def _replace_with_children(
    state: _LoopState,
    work: _SubsplitWork,
    target: _SubsplitTarget,
    children: Sequence[segment.Unit],
) -> None:
    _record_subsplit_cj_uids(state, work, target, children)
    if target.retire_id is not None:
        _retire_subsplit_unit(state, work, target, target.retire_id)
    state.subsplit_clean_remainders.discard(target.scan_rows)
    state.split_protected.pop(target.scan_rows, None)
    if state.seg.cv.layout == "pages":
        state.split_junk = [r for r in state.split_junk if not propose.within_any(r, [target.scan_rows])]
    for child in children:
        work.next_id = max(work.next_id, child["id"] + 1)
        work.out_units.append(child)
        work.by_id[child["id"]] = child
        state.all_units_by_id[child["id"]] = child
        if child["parent"] is not None and child["parent"] in work.by_id:
            work.by_id[child["parent"]]["members"].append(child["id"])
    state.final_proposals.pop(target.uid, None)
    state.subsplits_done += 1
    work.changed = True


def _from_cj(
    state: _LoopState,
    uid: int,
    retire_id: int | None,
    scan_rows: tuple[int, int],
) -> bool:
    if _is_unresolved_cj(state, uid) or (retire_id is not None and _is_unresolved_cj(state, retire_id)):
        return True
    target_unit = state.all_units_by_id.get(retire_id if retire_id is not None else uid)
    if (
        target_unit is not None
        and (parent_id := target_unit["parent"]) is not None
        and _is_unresolved_cj(state, parent_id)
    ):
        return True
    cj_spans = [
        state.all_units_by_id[cj_id]["rows"] for cj_id in state.subsplit_cj_uids if cj_id in state.all_units_by_id
    ]
    return bool(cj_spans) and propose.within_any(scan_rows, cj_spans)


def _makes_split_off(state: _LoopState, target: _SubsplitTarget) -> bool:
    """Tell whether every piece of a split target is a split-off piece, and not its banner alone."""
    return _from_cj(state, target.uid, target.retire_id, target.scan_rows) or propose.within_any(
        target.scan_rows, state.split_off
    )


class _SplitResult(NamedTuple):
    cand: subsplit.SubsplitCandidate
    new_children: Sequence[segment.Unit]


class _SubsplitCommit(NamedTuple):
    cand: subsplit.SubsplitCandidate
    new_children: Sequence[segment.Unit]
    banner_children: list[tuple[int, int]]
    split_off_rows: tuple[int, int] | None
    clean_remainders: list[tuple[int, int]]
    protected_remainders: dict[tuple[int, int], Literal["stamped", "dirty"]]


def _record_split_off(
    state: _LoopState, rows: tuple[int, int], children: Sequence[segment.Unit], junk: Sequence[tuple[int, int]]
) -> None:
    """Record the split-off pieces at `rows`, and which of the split's `children` are junk: those inside `junk`."""
    state.split_off.append(rows)
    # The rows of a junk piece that is split again stay listed: each of its parts may be the rest of the ad.
    state.split_junk.extend(c["rows"] for c in children if propose.within_any(c["rows"], junk))


def _plan_subsplit_commit(
    state: _LoopState,
    target: _SubsplitTarget,
    sub_ctx: subsplit.SubsplitContext,
    split: _SplitResult,
) -> _SubsplitCommit:
    cand, new_children = split
    if state.seg.cv.layout != "pages":
        will_split_off = _makes_split_off(state, target)
        clean: list[tuple[int, int]] = []
        if will_split_off and subsplit.classify_remainder(sub_ctx, cand.remainder_rows) == "clean":
            clean = [c["rows"] for c in new_children if propose.within_any(c["rows"], [cand.remainder_rows])]
        split_off_rows = target.scan_rows if will_split_off else cand.banner_rows
        return _SubsplitCommit(cand, new_children, [], split_off_rows, clean, {})

    banner_children = [c["rows"] for c in new_children if propose.within_any(c["rows"], [cand.banner_rows])]
    rem_children = [c["rows"] for c in new_children if propose.within_any(c["rows"], [cand.remainder_rows])]
    from_cj = _from_cj(state, target.uid, target.retire_id, target.scan_rows)
    will_split_off = cand.seam_kind == "lone_junction" or cand.reason == "paired_url"
    skip_protect = from_cj and will_split_off
    if cand.remainder_kind is not None:
        clean = rem_children if cand.remainder_kind == "clean" else []
        protected: dict[tuple[int, int], Literal["stamped", "dirty"]] = {}
        if not skip_protect and cand.remainder_kind != "clean":
            rem_kind: Literal["stamped", "dirty"] = "dirty" if cand.remainder_kind == "dirty" else "stamped"
            protected = dict.fromkeys(rem_children, rem_kind)
    else:
        classed = [(r, subsplit.classify_remainder(sub_ctx, r)) for r in rem_children]
        clean = [r for r, cls in classed if cls == "clean"]
        protected = (
            {}
            if skip_protect
            else {r: ("dirty" if cls == "dirty" else "stamped") for r, cls in classed if cls != "clean"}
        )
    split_off_rows = target.scan_rows if will_split_off else None
    return _SubsplitCommit(cand, new_children, banner_children, split_off_rows, clean, protected)


def _commit_subsplit(
    state: _LoopState,
    work: _SubsplitWork,
    target: _SubsplitTarget,
    commit: _SubsplitCommit,
) -> None:
    if commit.cand.split_row not in state.extra_splits:
        state.extra_splits.append(commit.cand.split_row)
    if state.seg.cv.layout == "strip":
        state.subsplit_banners.append(commit.cand.banner_rows)
    _replace_with_children(state, work, target, commit.new_children)
    if commit.split_off_rows is not None:
        _record_split_off(state, commit.split_off_rows, commit.new_children, [commit.cand.banner_rows])
    for span in commit.banner_children:
        if span not in state.split_junk:
            state.split_junk.append(span)
    for span, kind in commit.protected_remainders.items():
        _mark_split_protected(state, span, kind)
    state.subsplit_clean_remainders.update(commit.clean_remainders)


def _try_subsplit_unit(
    state: _LoopState,
    work: _SubsplitWork,
    sub_ctx: subsplit.SubsplitContext,
    uid: int,
) -> None:
    target = _subsplit_target(state, uid, work)
    if target is None or target.scan_rows in state.subsplit_attempted:
        return
    state.subsplit_attempted.add(target.scan_rows)
    cand = subsplit.find_subsplit(sub_ctx, target.scan_rows, target.ev)
    if cand is None:
        return
    trial_seg = segment.with_extra_splits(state.seg, (*state.extra_splits, cand.split_row))
    children = segment.resegment_range(
        trial_seg,
        target.scan_rows,
        next_id=work.next_id,
        taken=work.merged_all,
        cache=state.render_cache,
    )
    existing_rows = {
        unit["rows"] for unit in work.out_units if unit["kind"] == "block" and unit["id"] != target.retire_id
    }
    bad_zone = (
        any(c["zone"] == "body" for c in children if propose.within_any(c["rows"], [cand.banner_rows]))
        if state.seg.cv.layout == "pages"
        else any(c["zone"] == "body" for c in children)
    )
    if len(children) < _MIN_SPLIT_CHILDREN or bad_zone:
        return
    if target.retire_id is None and any(c["rows"] in existing_rows for c in children):
        return
    new_children = [c for c in children if c["rows"] not in existing_rows]
    commit = _plan_subsplit_commit(state, target, sub_ctx, _SplitResult(cand, new_children))
    _commit_subsplit(state, work, target, commit)


def _pages_unit_eligible(
    state: _LoopState,
    work: _SubsplitWork,
    sub_ctx: subsplit.SubsplitContext,
    u: segment.Unit,
) -> bool:
    uid = u["id"]
    if u["zone"] == "body":
        return False
    if _is_unresolved_cj(state, uid):
        return True
    if uid in state.all_judgements:
        return False

    def passes(scan_rows: tuple[int, int], ev: propose.UnitEvidence | None) -> bool:
        nh = propose.norm_height(scan_rows[1] - scan_rows[0], state.seg.cv.width)
        return subsplit.passes_prefilter(sub_ctx, nh, ev)[0]

    if u["kind"] == "leaf":
        if uid in work.live_margined:
            sole_id = work.live_margined[uid]
            sole = work.by_id.get(sole_id)
            ev = state.evidence_cache.get(sole_id) or state.evidence_cache.get(uid)
            return sole is not None and passes(sole["rows"], ev)
        return passes(u["rows"], state.evidence_cache.get(uid))
    parent = work.by_id.get(u["parent"]) if u["parent"] is not None else None
    return (
        parent is not None
        and parent["kind"] == "leaf"
        and len(parent["members"]) > 1
        and passes(u["rows"], state.evidence_cache.get(uid))
    )


def _pages_subsplit_candidates(
    state: _LoopState,
    work: _SubsplitWork,
    sub_ctx: subsplit.SubsplitContext,
) -> list[int]:
    ordered: list[int] = sorted(state.final_proposals)
    seen: set[int] = set(ordered)

    def add(uid: int) -> None:
        if uid not in seen:
            seen.add(uid)
            ordered.append(uid)

    for u in work.out_units:
        if _pages_unit_eligible(state, work, sub_ctx, u):
            add(u["id"])
    if state.seg.cv.split is not None:
        blocks = sorted((u for u in work.out_units if u["kind"] == "block"), key=lambda u: u["rows"])
        for u in (*blocks[:3], *blocks[-3:]):
            uid = u["id"]
            nh = propose.norm_height(u["rows"][1] - u["rows"][0], state.seg.cv.width)
            if (
                u["zone"] != "body"
                and uid not in state.all_judgements
                and subsplit.passes_prefilter(sub_ctx, nh, state.evidence_cache.get(uid))[0]
            ):
                add(uid)
    return ordered


def _strip_split_candidates(state: _LoopState) -> list[int]:
    kept = {u["id"] for u in state.active_units if _is_unresolved_cj(state, u["id"])}
    return sorted(kept | state.final_proposals.keys())


def _subsplit_work(state: _LoopState) -> _SubsplitWork:
    out_units: list[segment.Unit] = [{**unit, "members": list(unit["members"])} for unit in state.active_units]
    return _SubsplitWork(
        out_units=out_units,
        by_id={unit["id"]: unit for unit in out_units},
        merged_all=_merge_taken(state.all_taken),
        live_margined=propose_lookup.find_margined_leaves(state.active_units),
        next_id=_next_unit_id(out_units, state.retired_ids),
    )


def _subsplit_context(state: _LoopState, ocr_lines_fn: subsplit.OcrLinesFn) -> subsplit.SubsplitContext:
    return subsplit.SubsplitContext(
        cv=state.seg.cv,
        canvas_seams=state.seg.canvas_seams,
        decisions=state.decisions,
        words=state.opts.words,
        domains=state.opts.domains,
        ocr_lines_fn=ocr_lines_fn,
        staff_credits_fn=state.opts.staff_credits_fn,
        render_cache=state.render_cache,
    )


def _finish_subsplits(state: _LoopState, work: _SubsplitWork) -> bool:
    if not work.changed:
        return False
    state.active_units = work.out_units
    state.extras = _reparent_overlays(state.extras, state.active_units, work.merged_all)
    return True


def _maybe_subsplit(state: _LoopState) -> bool:
    """Split qualifying end-zone units at clean edge seams before ML scoring or question opening."""
    ocr_lines_fn = state.opts.ocr_lines_fn
    if ocr_lines_fn is None or state.subsplits_done >= MAX_SUBSPLITS:
        return False
    work = _subsplit_work(state)
    sub_ctx = _subsplit_context(state, ocr_lines_fn)
    candidate_ids = (
        _pages_subsplit_candidates(state, work, sub_ctx)
        if state.seg.cv.layout == "pages"
        else _strip_split_candidates(state)
    )
    for uid in candidate_ids:
        if state.subsplits_done >= MAX_SUBSPLITS:
            break
        _try_subsplit_unit(state, work, sub_ctx, uid)
    return _finish_subsplits(state, work)


def _answer_would_take_block(
    rows: tuple[int, int], children: Sequence[segment.Unit], carving: subsplit.Carving
) -> bool:
    """Tell whether a junk piece is so near its block's shape that its answer's picture could match the block too."""
    least = (1 - images.ASPECT_TOLERANCE) * (rows[1] - rows[0])
    return any(
        c["rows"][1] - c["rows"][0] >= least for c in children if propose.within_any(c["rows"], carving.junk_rows)
    )


def _carve_block(
    state: _LoopState,
    work: _SubsplitWork,
    sub_ctx: subsplit.SubsplitContext,
    u: segment.Unit,
) -> None:
    uid, rows = u["id"], u["rows"]
    done = state.carved if _is_unresolved_cj(state, uid) else [*state.carved, *state.subsplit_banners]
    prop = state.final_proposals.get(uid)
    offered = uid in state.offered_by_id or (prop is not None and propose.REASON_OFFERED in prop.reasons)
    if offered or rows in state.carve_attempted or propose.within_any(rows, done):
        return
    state.carve_attempted.add(rows)
    carving = subsplit.carve(sub_ctx, rows, state.evidence_cache.get(uid))
    if carving is None:
        return
    new_splits = [c for c in carving.cuts if c not in state.extra_splits]
    children = segment.resegment_range(
        segment.with_extra_splits(state.seg, (*state.extra_splits, *new_splits)),
        rows,
        next_id=work.next_id,
        taken=work.merged_all,
        cache=state.render_cache,
    )
    if len(children) < _MIN_SPLIT_CHILDREN:
        return
    undecided = not _is_unresolved_cj(state, uid)
    from_cj = _from_cj(state, uid, uid, rows)
    if undecided and _answer_would_take_block(rows, children, carving):
        return
    others = [c["rows"] for c in children if not propose.within_any(c["rows"], carving.junk_rows)]
    classed = [(r, subsplit.classify_remainder(sub_ctx, r)) for r in others]
    clean = [r for r, cls in classed if cls == "clean"]
    stamped = [r for r, cls in classed if cls == "stamped"]
    dirty = [r for r, cls in classed if cls == "dirty"]
    short_stamped = [
        r for r in stamped if propose.norm_height(r[1] - r[0], state.seg.cv.width) < PROACTIVE_MIN_NORM_HEIGHT
    ]
    if undecided and (dirty or short_stamped):
        return
    state.extra_splits.extend(new_splits)
    _replace_with_children(state, work, _SubsplitTarget(uid, "block", rows, None, uid), children)
    state.carved.append(rows)
    _record_split_off(state, rows, children, carving.junk_rows)
    state.subsplit_clean_remainders.update(clean)
    if not from_cj:
        for span in stamped:
            _mark_split_protected(state, span, "stamped")


def _maybe_carve(state: _LoopState) -> bool:
    """Split `strip` blocks still open or `contains junk` between their junk and their other parts."""
    ocr_lines_fn = state.opts.ocr_lines_fn
    if ocr_lines_fn is None or state.seg.cv.layout != "strip":
        return False
    work = _subsplit_work(state)
    sub_ctx = _subsplit_context(state, ocr_lines_fn)
    for uid in _strip_split_candidates(state):
        if state.subsplits_done >= MAX_SUBSPLITS:
            break
        u = work.by_id.get(uid)
        if u is not None and u["kind"] == "block":
            _carve_block(state, work, sub_ctx, u)
    return _finish_subsplits(state, work)


def run_chapter(
    seg: segment.SegmentResult,
    decisions: decision_store.Decisions,
    opts: RunOptions,
    *,
    scan: ScanChapterResult | None = None,
) -> RunResult:
    """Pass 2: run converging `propose -> determine -> outcome -> resegment` loop, then `cleanup` and dossier build."""
    if scan is None:
        extras = propose_lookup.scan_page_extras(
            seg.cv,
            seg.units,
            list(decisions.search_templates().values()),
            propose_lookup.ScanExtrasOptions(next_id=overlay_start_id(seg), modal_width=opts.modal_width),
        )
        ev_cache: dict[int, propose.UnitEvidence] = {}
        known_rep = list(opts.known_repeating)
    else:
        extras = scan.extras
        ev_cache = dict(scan.evidence)
        known_rep = list(dict.fromkeys([*opts.known_repeating, *scan.repeating.repeating_keys]))

    active_units, offered_by_id, invalid_offers = _attach_offers(seg, opts.offers, opts.content_digest)
    if invalid_offers:
        return RunResult(status="needs_human", rounds=0, reason="; ".join(invalid_offers))
    state = _LoopState(
        seg=seg,
        decisions=decisions,
        opts=opts,
        extras=extras,
        evidence_cache=ev_cache,
        known_repeating=known_rep,
        lone_pages=_lone_junction_pages(seg),
        active_units=active_units,
        all_units_by_id={u["id"]: u for u in active_units},
        all_spots_by_id={s["id"]: s for s in extras.spots},
        offered_by_id=offered_by_id,
        extra_splits=list(seg.extra_splits),
    )
    rounds_run = 0
    for round_no in range(1, opts.max_rounds + 1):
        rounds_run = round_no
        try:
            again = _run_round(state)
        except (propose.NonConvergenceError, propose.NeedsHumanError) as exc:
            return RunResult(status="needs_human", rounds=rounds_run, reason=str(exc))
        if not again:
            if round_no <= opts.max_rounds - 2 and _maybe_subsplit(state):
                continue
            if not _settle(state, may_carve=round_no <= opts.max_rounds - 2):
                break
    else:
        return RunResult(
            status="needs_human", rounds=rounds_run, reason=f"junk loop exceeded MAX_ROUNDS ({opts.max_rounds})"
        )

    _maybe_resolve_ocr_stamps(state)
    return _run_to_result(state, rounds_run)
