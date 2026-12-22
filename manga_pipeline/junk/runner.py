"""2-pass multi-round junk runner: scan-only pass + converging decide/outcome/cleanup loop (SPEC "Junk decisions").

Single owner of the redesigned junk loop (`phase4/plan.md` §4):
- `scan_chapter(...)`: Pass 1 (scan-only: Segment + `scan_page_extras` + initial evidence/OCR pass, no deciding).
- `run_chapter(...)`: Pass 2 (multi-round `propose -> determine -> outcome -> resegment`, capped at `MAX_ROUNDS = 10`,
  followed by `cleanup.clean`, surviving `infill_audit` PNG rendering to scratch, and `DossierDraft` assembly).
- `write_nothing=True` skips all audit PNG writes (used by `source_sample.py` and Step 4.3 oracle evaluation).
"""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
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
    ml_scorer,
    ocr,
    offer,
    outcome,
    propose,
    propose_lookup,
    question_store,
    scan_store,
    segment,
)
from manga_pipeline.replies import Json

MAX_ROUNDS = 10  # D21: tuned in Phase 6 test batch.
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
    ocr_fn: Callable[[Image.Image], str] | None = None
    qr_fn: Callable[[NDArray[np.uint8]], list[str]] = auto_rules.qr_urls
    embed_fn: Callable[[Image.Image], NDArray[np.float32]] | None = None
    semantic_fn: Callable[[NDArray[np.float32], str], ml_scorer.SemanticHit | None] | None = None
    ocr_version: str | None = ocr.OCR_VERSION
    audit_scratch_dir: Path | None = None
    audit_folder_prefix: str | None = None
    write_nothing: bool = False
    max_rounds: int = MAX_ROUNDS
    offers: Sequence[offer.OfferRow] = ()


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
    """1 D18 offer blocked by a stored `content` decision predating `offer.offered_at`."""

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
    for lo, hi in _merge_taken(affected_regions):
        remainders = segment.resegment_range(
            state.seg, (lo, hi), next_id=next_id, taken=merged_all, cache=state.render_cache
        )
        for rem in remainders:
            next_id = max(next_id, rem["id"] + 1)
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
    return {"op": "divide", "pages": op["pages"], "cause": _cause_to_json(op["cause"])}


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


def _removed_ranges_for_context(state: _LoopState) -> tuple[question_store.QuestionRemovedRange, ...]:
    out: list[question_store.QuestionRemovedRange] = []
    for op in state.all_ops:
        if op["op"] == "remove_rows":
            lp = next((p for p in state.seg.cv.pages if p["page"] == op["page"]), None)
            if lp is None or lp["h"] <= 0:
                continue
            r0 = lp["top"] + round(op["rows"][0] * lp["th"] / lp["h"])
            r1 = lp["top"] + round(op["rows"][1] * lp["th"] / lp["h"])
            cause = op["cause"]
            label = (
                f"decision {cause['decision']}"
                if cause["kind"] == "unit" and cause["decision"] is not None
                else cause["kind"]
            )
            out.append({"start": r0, "end": r1, "label": f"removed {r0}:{r1} {label}"})
        elif op["op"] == "remove_page":
            lp = next((p for p in state.seg.cv.pages if p["page"] == op["page"]), None)
            if lp is None:
                continue
            r0, r1 = lp["top"], lp["top"] + lp["th"]
            cause = op["cause"]
            label = (
                f"decision {cause['decision']}"
                if cause["kind"] == "unit" and cause["decision"] is not None
                else cause["kind"]
            )
            out.append({"start": r0, "end": r1, "label": f"removed {r0}:{r1} {label}"})
    return tuple(out)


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


def _waiting_keys(
    proposals: Mapping[int, propose.Proposal],
    active_units: Sequence[segment.Unit],
    extras: propose_lookup.PageScanExtras,
    evidence: Mapping[int, propose.UnitEvidence],
) -> tuple[tuple[tuple[str, str], ...], tuple[WaitingUnit, ...]]:
    by_id = {u["id"]: u for u in active_units}
    s_by_id = {s["id"]: s for s in extras.spots}
    keys_out: list[tuple[str, str]] = []
    units_out: list[WaitingUnit] = []
    seen: set[tuple[str, str]] = set()

    def _add(pair: tuple[str, str]) -> None:
        if pair not in seen:
            seen.add(pair)
            keys_out.append(pair)

    for uid in sorted(proposals):
        ev = evidence.get(uid)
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
        ),
    )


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
        x0, y0, x1, y1 = cand.box
        before = im.crop((x0, y0, x1, y1)).convert("RGB")
        # images.paint_blank returns a painted copy and does not mutate its input array.
        painted = images.paint_blank(np.asarray(im.convert("RGB")), list(cand.box), [0, 0, 0], cand.mask, flat=False)
        after = Image.fromarray(painted[y0:y1, x0:x1], "RGB")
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
        len(state.active_units) + len(state.retired_ids) + len(state.extras.placements) + len(state.all_spots_by_id)
    )
    opts = state.opts
    doc: dict[str, Json] = {"edit": _edit_to_json(ed), "rounds": rounds_run}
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
    # Include retired units (e.g., content / contains-junk blocks split mid-loop) so D6 protection persists.
    rows_by_id: dict[int, tuple[int, int]] = {uid: u["rows"] for uid, u in state.all_units_by_id.items()}
    rows_by_id.update({p["id"]: p["rows"] for p in state.extras.placements})
    rows_by_id.update({sid: s["rows"] for sid, s in state.all_spots_by_id.items()})
    return [
        rows_by_id[uid]
        for uid, res in state.all_resolutions.items()
        if uid in rows_by_id and (res.nature == "content" or res.resolution in ("blanked", "infilled", "kept"))
    ]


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
    )
    p_res = propose.run(state.seg.cv, state.active_units, state.decisions, p_opts)
    state.margined_leaves.update(p_res.lookup.margined_leaves)
    det = determine.apply_rules(
        state.seg.cv, state.active_units, p_res, opts.words, known_repeating=state.known_repeating
    )
    _check_d18_offers(state, det)
    state.evidence_cache.update(p_res.evidence)
    _accumulate_unique(state.last_sightings, state.seen_sightings, p_res.sightings)
    _accumulate_unique(state.last_repeating, state.seen_repeating, det.repeating.repeating_keys)
    state.known_repeating = list(dict.fromkeys([*state.known_repeating, *state.last_repeating]))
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
) -> ScanChapterResult:
    """Pass 1 (scan-only): scan overlays, extract initial Propose evidence/OCR, emit sightings, decide nothing.

    Raises `propose.NonConvergenceError` or `propose.NeedsHumanError` for the caller (PR 4.5b) to report `needs_human`.
    """
    search_tpls = list(decisions.search_templates().values())
    extras = propose_lookup.scan_page_extras(
        seg.cv,
        seg.units,
        search_tpls,
        next_id=overlay_start_id(seg),
        modal_width=opts.modal_width,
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
    wait_keys, wait_units = _waiting_keys(state.final_proposals, state.active_units, state.extras, state.evidence_cache)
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
    )


def _waiting_result(state: _LoopState, rounds_run: int) -> RunResult:
    wait_keys, wait_units = _waiting_keys(state.final_proposals, state.active_units, state.extras, state.evidence_cache)
    questions = _build_questions(state)
    partial_edit: edit_mod.Edit | None = None
    if state.opts.write_nothing:
        partial_clean = _clean_state(state)
        partial_edit = partial_clean.edit if partial_clean.kept_problem is None else None
    return RunResult(
        status="waiting",
        rounds=rounds_run,
        edit=partial_edit,
        waiting_keys=wait_keys,
        waiting_units=wait_units,
        proposal_count=len(state.final_proposals),
        sightings=tuple(state.last_sightings),
        repeating_keys=tuple(state.last_repeating),
        questions=questions,
    )


def _run_to_result(state: _LoopState, rounds_run: int) -> RunResult:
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
    )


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
            next_id=overlay_start_id(seg),
            modal_width=opts.modal_width,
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
    )
    rounds_run = 0
    for round_no in range(1, opts.max_rounds + 1):
        rounds_run = round_no
        try:
            again = _run_round(state)
        except (propose.NonConvergenceError, propose.NeedsHumanError) as exc:
            return RunResult(status="needs_human", rounds=rounds_run, reason=str(exc))
        if not again:
            break
    else:
        return RunResult(
            status="needs_human", rounds=rounds_run, reason=f"junk loop exceeded MAX_ROUNDS ({opts.max_rounds})"
        )

    return _run_to_result(state, rounds_run)
