"""Determination: deterministic rules and the ML determiner (SPEC "Junk decisions", Determine).

Applies deterministic Rules 1 & 2 on top of Lookup + Propose (strictly scoped to `zone != 'body'`), plus the pure
Determiner 2 ML gate (`ml_eligible`, `is_unsafe_junk`, `match_acted_ml_sig`, `apply_ml_junk`, `apply_ml_keep`):
- Rule 1 (`auto_rules.RULE_DOMAIN_JUNK`, junk QR codes included): undecided proposed `block`, either in a `strip`
  chapter's end zone OR a `page_end` block, `unit_height <= ocr.MAX_WEAK_PX` (800 px at 1000 px width), no interior
  `gutter`/`break` seam (checking pixel breaks on demand via `seams.interior_seams`), no member inside it, with
  `domain_hit or qr_junk` (suppression already applied by `propose`), and no split-off piece of a `strip` block.
- Rule 2 (`RULE_BAND_OCR_JUNK`): undecided proposed `page_end` `block` in a `pages` chapter in `zone != 'body'`, with
  a strong keyword hit (not `weak` or `paired`, already suppression-filtered by `propose`),
  `band_metrics['plain_frac'] >= auto_rules.BAND_JUNK_PLAIN_MIN` (0.75), and no recursive `block` descendant judged
  `content` or `contains junk`.
- Rules and ML determiner run only on undecided proposed units (stored decisions always win), write no decisions to
  the DB, propagate `from_parent` to undecided child blocks, expose `newly_unsuppressed_parents` for the round loop,
  and refresh `compute_repeating_and_credit_start`.
"""

import logging
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from typing import Literal, NamedTuple

from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import (
    auto_rules,
    canvas,
    decision_store,
    ml_features,
    ml_scorer,
    ocr,
    propose,
    propose_lookup,
    scan_store,
    seams,
    segment,
)

log = logging.getLogger(__name__)

RULE_BAND_OCR_JUNK = "rule:band-ocr-junk"
_TEXT_REASONS = frozenset(
    {propose.REASON_KEYWORD, propose.REASON_PAGE_END_TEXT, propose.REASON_DOMAIN, propose.REASON_QR}
)


class DetermineResult(NamedTuple):
    """Output of `determine.apply_rules` / `determine.run`."""

    judgements: dict[int, propose_lookup.Judgement]
    rule_judgements: dict[int, propose_lookup.Judgement]
    remaining_proposals: dict[int, propose.Proposal]
    newly_unsuppressed_parents: frozenset[int]
    repeating: propose_lookup.RepeatingResult


class MlPredictionDraft(NamedTuple):
    """1 prediction emitted by the pure ML gate for `ml_scorer.record_predictions`."""

    key_kind: str
    key_value: str
    prob: float
    nature: Literal["content", "junk"]
    outcome: ml_scorer.MlOutcome


class MlJunkDecision(NamedTuple):
    """1 ML Auto-JUNK decision draft (signature key(s) only, never wording)."""

    placeholder_id: int
    unit_id: int
    unit_kind: str
    keys: tuple[decision_store.KeySpec, ...]
    prob: float


class MlScoreCandidate(NamedTuple):
    """1 eligible undecided proposed unit paired with its ML score and safety flags."""

    unit: segment.Unit
    v3_kind: str
    proposal: propose.Proposal
    score: ml_scorer.Score
    chapters: int
    semantic_own_series: bool
    sole_block_sig: str | None
    unsafe_junk: bool
    junk_text: bool


class UnsafeJunkContext(NamedTuple):
    """Unit graph inputs for `is_unsafe_junk`."""

    all_units_by_id: Mapping[int, segment.Unit]
    members_of: Mapping[int, Sequence[int]]
    margined_leaves: Mapping[int, int]
    remaining_proposals: Container[int]
    judgements: Mapping[int, propose_lookup.Judgement]


class MlJunkContext(NamedTuple):
    """Inputs for pure `apply_ml_junk`."""

    series_key: str
    ml_auto_junk: bool
    ml_retired_fn: Callable[[images.Signature], bool] | None
    acted_ml_sigs: Sequence[tuple[images.Signature, int]]
    next_placeholder_id: int
    ml_audit_junk_every: int
    chapter_id: int | None = None


class MlJunkResult(NamedTuple):
    """Output of pure `apply_ml_junk`."""

    predictions: tuple[MlPredictionDraft, ...]
    decisions: tuple[MlJunkDecision, ...]
    judgements: dict[int, propose_lookup.Judgement]
    acted_ml_sigs: tuple[tuple[images.Signature, int], ...]
    next_placeholder_id: int


class _RuleContext(NamedTuple):
    cv: canvas.Canvas
    by_id: Mapping[int, segment.Unit]
    propose_res: propose.ProposeResult
    judgements: Mapping[int, propose_lookup.Judgement]
    words: ocr.WordLists
    render_cache: dict[str, Image.Image]


def _has_interior_split(cv: canvas.Canvas, u: segment.Unit, render_cache: dict[str, Image.Image]) -> bool:
    if any("gutter" in s["kinds"] or "break" in s["kinds"] for s in u["seams"]):
        return True
    return any("break" in s["kinds"] for s in seams.interior_seams(cv, *u["rows"], cache=render_cache))


def descendant_blocks(
    uid: int,
    by_id: Mapping[int, segment.Unit],
    members_of: Mapping[int, Sequence[int]],
) -> list[int]:
    """Return all descendant `block` unit ids reachable from `uid` via `members_of`."""
    stack = list(members_of.get(uid, ()))
    seen: set[int] = set()
    out: list[int] = []
    while stack:
        mid = stack.pop()
        if mid in seen:
            continue
        seen.add(mid)
        child = by_id.get(mid)
        if child is None or child["kind"] != "block":
            continue
        out.append(mid)
        stack.extend(members_of.get(mid, ()))
    return out


def _has_content_child_block(ctx: _RuleContext, uid: int) -> bool:
    for mid in descendant_blocks(uid, ctx.by_id, ctx.propose_res.lookup.members_of):
        cj = ctx.judgements.get(mid)
        if cj is not None and cj.nature in ("content", "contains junk"):
            return True
    return False


def _rule_for_block(
    ctx: _RuleContext,
    target: segment.Unit,
    ev: propose.UnitEvidence,
) -> str | None:
    if target["zone"] == "body" or target["kind"] != "block" or target["id"] in ctx.propose_res.split_off_ids:
        return None
    has_members = bool(ctx.propose_res.lookup.members_of.get(target["id"]))
    in_rule1_scope = ctx.cv.layout == "strip" or target["page_end"] is not None
    if (
        in_rule1_scope
        and ev.unit_height <= ocr.MAX_WEAK_PX
        and not has_members
        and (ev.domain_hit or ev.qr_junk)
        and not _has_interior_split(ctx.cv, target, ctx.render_cache)
    ):
        return auto_rules.RULE_DOMAIN_JUNK

    if (
        ctx.cv.layout == "pages"
        and target["page_end"] is not None
        and ev.band_metrics is not None
        and ev.band_metrics["plain_frac"] >= auto_rules.BAND_JUNK_PLAIN_MIN
        and any(h not in ctx.words["weak"] and h not in ctx.words["paired"] for h in ev.text_hits)
        and not _has_content_child_block(ctx, target["id"])
    ):
        return RULE_BAND_OCR_JUNK

    return None


def _propagate_to_children(
    uid: int,
    j: propose_lookup.Judgement,
    by_id: Mapping[int, segment.Unit],
    members_of: Mapping[int, Sequence[int]],
    judgements: dict[int, propose_lookup.Judgement],
) -> None:
    for mid in descendant_blocks(uid, by_id, members_of):
        if mid not in judgements:
            judgements[mid] = j._replace(from_parent=uid)


def _newly_unsuppressed(
    propose_res: propose.ProposeResult,
    judgements: Mapping[int, propose_lookup.Judgement],
    remaining: Mapping[int, propose.Proposal],
) -> frozenset[int]:
    members_of = propose_res.lookup.members_of
    out: set[int] = set()
    for pid in propose_res.suppressed_parents:
        if pid in judgements:
            continue
        stack = list(members_of.get(pid, ()))
        seen: set[int] = set()
        has_open_desc = False
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur in remaining and cur not in judgements:
                has_open_desc = True
                break
            stack.extend(members_of.get(cur, ()))
        if not has_open_desc:
            out.add(pid)
    return frozenset(out)


def _evaluate_candidate(
    ctx: _RuleContext,
    u: segment.Unit,
) -> str | None:
    if u["kind"] != "block":
        return None
    ev = ctx.propose_res.evidence.get(u["id"])
    return _rule_for_block(ctx, u, ev) if ev is not None else None


def apply_rules(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    propose_res: propose.ProposeResult,
    words: ocr.WordLists,
    *,
    known_repeating: Iterable[scan_store.Sighting] = (),
) -> DetermineResult:
    """Apply deterministic Rules 1 & 2 to undecided proposed units and refresh repeating/`credit_start`."""
    by_id = {u["id"]: u for u in units}
    judgements = dict(propose_res.lookup.judgements)
    rule_judgements: dict[int, propose_lookup.Judgement] = {}
    remaining = dict(propose_res.proposals)
    ctx = _RuleContext(cv, by_id, propose_res, judgements, words, {})

    for u in units:
        uid = u["id"]
        if uid in judgements or uid not in remaining:
            continue
        rule = _evaluate_candidate(ctx, u)
        if rule is None:
            continue
        j = propose_lookup.Judgement(
            nature="junk",
            determiner="rule",
            decision_id=None,
            key_kind=None,
            matched_by="rule",
            rule=rule,
        )
        judgements[uid] = j
        rule_judgements[uid] = j
        del remaining[uid]
        _propagate_to_children(uid, j, by_id, propose_res.lookup.members_of, judgements)

    unsuppressed = _newly_unsuppressed(propose_res, judgements, remaining)
    repeating = (
        propose_lookup.compute_repeating_and_credit_start(units, judgements, known_repeating=known_repeating)
        if rule_judgements
        else propose_res.lookup.repeating
    )
    return DetermineResult(judgements, rule_judgements, remaining, unsuppressed, repeating)


def run(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    decisions: decision_store.Decisions,
    opts: propose.ProposeOptions,
) -> DetermineResult:
    """Run Lookup + Propose + deterministic Rules 1 & 2 (no ML, Claude, or DB writes)."""
    propose_res = propose.run(cv, units, decisions, opts)
    return apply_rules(cv, units, propose_res, opts.words, known_repeating=opts.known_repeating)


def _ml_log(tag: str, chapter_id: int | None, cand: MlScoreCandidate) -> None:
    ch = f"chapter {chapter_id}" if chapter_id is not None else "chapter -"
    log.info("junk ml:%s: %s %s %s (p=%.4f)", tag, ch, cand.v3_kind, cand.unit["signature"], cand.score.prob)


def unit_norm_height(cv: canvas.Canvas, u: segment.Unit, ev: propose.UnitEvidence | None) -> int:
    """Return `u`'s normalized height at `ocr.WIDTH` (1000 px), preferring cached evidence height."""
    return (
        ev.unit_height
        if (ev is not None and ev.unit_height > 0)
        else propose.norm_height(u["rows"][1] - u["rows"][0], cv.width)
    )


def ml_eligible(
    cv: canvas.Canvas,
    u: segment.Unit,
    ev: propose.UnitEvidence | None,
    *,
    offered_ids: Container[int],
    has_open_question: Callable[[str], bool] | None,
) -> str | None:
    """Return the v3 unit kind if `u` is eligible for ML scoring, else None."""
    if u["id"] in offered_ids:
        return None
    if has_open_question is not None and has_open_question(u["signature"]):
        return None
    v3_kind = ml_features.ml_unit_kind(u["kind"], u["page_end"])
    norm_h = unit_norm_height(cv, u, ev)
    return v3_kind if ml_features.scorable(v3_kind, norm_h) else None


def names_junk(prop: propose.Proposal, texts: Iterable[str], words: ocr.WordLists) -> bool:
    """Return True if a text reason proposed the unit or any of `texts` holds a junk word at any unit height."""
    if not _TEXT_REASONS.isdisjoint(prop.reasons):
        return True
    return any(ocr.text_hits(t, 1, words) for t in texts)  # height 1: weak words count on tall units too


def is_unsafe_junk(
    u: segment.Unit,
    prop: propose.Proposal,
    uctx: UnsafeJunkContext,
    *,
    norm_height: int | None,
) -> bool:
    """Return True if Auto-JUNK must never act on `u` (semantic-only, over the height cap, or unsafe leaf)."""
    v3_kind = ml_features.ml_unit_kind(u["kind"], u["page_end"])
    if set(prop.reasons) == {propose.REASON_SEMANTIC} or not ml_features.auto_junk_eligible(v3_kind, norm_height):
        return True
    if u["kind"] != "leaf":
        return False
    uid = u["id"]
    if any(mid in uctx.remaining_proposals for mid in uctx.members_of.get(uid, ())):
        return True
    is_margined = uid in uctx.margined_leaves
    page_idx = u["page_index"]
    for child in uctx.all_units_by_id.values():
        if child["kind"] != "block":
            continue
        is_child = child["parent"] == uid
        child_j = uctx.judgements.get(child["id"])
        # `all_units_by_id` holds blocks already cut up too: what is left of a marked one is art.
        marked = child_j is not None and child_j.nature == "contains junk"
        same_page_end = (
            child["page_end"] is not None
            and page_idx is not None
            and any(p["page"] == page_idx for p in child["pages"])
        )
        if same_page_end or (is_child and (marked or not is_margined or child["page_end"] is not None)):
            return True
    return False


def _candidate_sigs(sig_str: str, sole_block_sig: str | None) -> list[tuple[str, images.Signature]]:
    out = [(sig_str, images.sig_from_str(sig_str))]
    if sole_block_sig is not None and sole_block_sig != sig_str:
        out.append((sole_block_sig, images.sig_from_str(sole_block_sig)))
    return out


def match_acted_ml_sig(
    sig_str: str,
    sole_block_sig: str | None,
    acted_ml_sigs: Sequence[tuple[images.Signature, int]],
) -> int | None:
    """Return the existing negative placeholder id if primary or sole-block signature matches an acted ML sig."""
    if not acted_ml_sigs:
        return None
    cand_sigs = [s for _, s in _candidate_sigs(sig_str, sole_block_sig)]
    for existing_sig, pid in acted_ml_sigs:
        if any(images.matches(existing_sig, cs) for cs in cand_sigs):
            return pid
    return None


def _retired_any(
    cand: MlScoreCandidate,
    ml_retired_fn: Callable[[images.Signature], bool] | None,
) -> bool:
    if ml_retired_fn is None:
        return False
    return any(ml_retired_fn(s) for _, s in _candidate_sigs(cand.unit["signature"], cand.sole_block_sig))


def _matches_any_audit(cand: MlScoreCandidate, audit_sigs: Sequence[images.Signature]) -> bool:
    if not audit_sigs:
        return False
    cand_sigs = [s for _, s in _candidate_sigs(cand.unit["signature"], cand.sole_block_sig)]
    return any(images.matches(a, cs) for a in audit_sigs for cs in cand_sigs)


def _classify_junk_hit(
    ctx: MlJunkContext,
    cand: MlScoreCandidate,
) -> tuple[MlPredictionDraft | None, list[images.Signature]]:
    sig_str = cand.unit["signature"]
    if cand.unsafe_junk:
        return MlPredictionDraft("signature", sig_str, cand.score.prob, "junk", "held"), []
    if not ctx.ml_auto_junk:
        _ml_log("shadow-junk", ctx.chapter_id, cand)
        return MlPredictionDraft("signature", sig_str, cand.score.prob, "junk", "shadow"), []
    if _retired_any(cand, ctx.ml_retired_fn):
        return MlPredictionDraft("signature", sig_str, cand.score.prob, "junk", "held"), []
    if ml_scorer.audited(ctx.series_key, cand.v3_kind, sig_str, ctx.ml_audit_junk_every):
        _ml_log("audit-junk", ctx.chapter_id, cand)
        audit_sigs = [s for _, s in _candidate_sigs(sig_str, cand.sole_block_sig)]
        return MlPredictionDraft("signature", sig_str, cand.score.prob, "junk", "audit"), audit_sigs
    return None, []


def apply_ml_junk(ctx: MlJunkContext, candidates: Sequence[MlScoreCandidate]) -> MlJunkResult:
    """Evaluate ML junk hits with safety holds, shadow mode, audit sampling, near-audit hold, and signature dedup."""
    preds: list[MlPredictionDraft] = []
    decisions: list[MlJunkDecision] = []
    judgements: dict[int, propose_lookup.Judgement] = {}
    acted_sigs = list(ctx.acted_ml_sigs)
    next_pid = ctx.next_placeholder_id
    audit_sigs: list[images.Signature] = []
    to_write: list[MlScoreCandidate] = []

    for cand in candidates:
        if cand.score.verdict != "junk":
            continue
        held_pred, new_audit = _classify_junk_hit(ctx, cand)
        if held_pred is not None:
            preds.append(held_pred)
            audit_sigs.extend(new_audit)
        else:
            to_write.append(cand)

    for cand in to_write:
        sig_str = cand.unit["signature"]
        if _matches_any_audit(cand, audit_sigs):
            preds.append(MlPredictionDraft("signature", sig_str, cand.score.prob, "junk", "held"))
            continue
        existing_pid = match_acted_ml_sig(sig_str, cand.sole_block_sig, acted_sigs)
        if existing_pid is not None:
            pid = existing_pid
        else:
            pid = next_pid
            next_pid -= 1
            sig_pairs = _candidate_sigs(sig_str, cand.sole_block_sig)
            for _, parsed_sig in sig_pairs:
                acted_sigs.append((parsed_sig, pid))
            keys = tuple(decision_store.KeySpec("signature", s) for s, _ in sig_pairs)
            decisions.append(MlJunkDecision(pid, cand.unit["id"], cand.v3_kind, keys, cand.score.prob))
            _ml_log("auto-junk", ctx.chapter_id, cand)
        judgements[cand.unit["id"]] = propose_lookup.Judgement(
            nature="junk",
            determiner=decision_store.ML,
            decision_id=pid,
            key_kind="signature",
            matched_by="own",
        )
        preds.append(MlPredictionDraft("signature", sig_str, cand.score.prob, "junk", "acted"))

    return MlJunkResult(tuple(preds), tuple(decisions), judgements, tuple(acted_sigs), next_pid)


def apply_ml_keep(
    series_key: str,
    candidates: Sequence[MlScoreCandidate],
    *,
    audit_every: int,
    chapter_id: int | None = None,
) -> tuple[tuple[MlPredictionDraft, ...], frozenset[int]]:
    """Evaluate ML keep hits (suppresses units not recurring, own-semantic, naming junk in text, or audited)."""
    preds: list[MlPredictionDraft] = []
    suppressed: set[int] = set()
    for cand in candidates:
        if cand.score.verdict != "keep":
            continue
        sig_str = cand.unit["signature"]
        if (
            propose.REASON_RECURRING in cand.proposal.reasons
            or cand.chapters >= propose.RECURRING_MIN
            or cand.semantic_own_series
        ):
            preds.append(MlPredictionDraft("signature", sig_str, cand.score.prob, "content", "held"))
            continue
        if cand.junk_text:
            preds.append(MlPredictionDraft("signature", sig_str, cand.score.prob, "content", "held"))
            _ml_log("text-keep", chapter_id, cand)
            continue
        if ml_scorer.audited(series_key, cand.v3_kind, sig_str, audit_every):
            preds.append(MlPredictionDraft("signature", sig_str, cand.score.prob, "content", "audit"))
            _ml_log("audit-keep", chapter_id, cand)
            continue
        preds.append(MlPredictionDraft("signature", sig_str, cand.score.prob, "content", "acted"))
        _ml_log("auto-keep", chapter_id, cand)
        suppressed.add(cand.unit["id"])
    return tuple(preds), frozenset(suppressed)
