"""Determination Phase 3.5 without ML/Claude/human judges (SPEC "Junk decisions").

Applies deterministic Rules 1 & 2 on top of Lookup + Propose, strictly scoped to `zone != 'body'`:
- Rule 1 (`auto_rules.RULE_DOMAIN_JUNK`, QR merged per D35): undecided proposed `block` (or a strip 1-block margined
  credit `leaf` evaluated via its sole `block`), either in a `strip` chapter's end zone OR a `page_end` block,
  `unit_height <= ocr.MAX_WEAK_PX` (800 px at 1000 px width), no interior `gutter`/`break` seam (checking pixel breaks
  on demand via `seams.interior_seams`), no member inside it, with `domain_hit or qr_junk` (suppression already applied
  by `propose`).
- Rule 2 (`RULE_BAND_OCR_JUNK`): undecided proposed `page_end` `block` in a `pages` chapter in `zone != 'body'`, with
  a strong keyword hit (not `weak` or `paired`, already suppression-filtered by `propose`) and
  `band_metrics['plain_frac'] >= auto_rules.BAND_JUNK_PLAIN_MIN` (0.75).
- Rules run only on undecided proposed units (stored decisions always win), write no decisions to the DB, propagate
  `from_parent` to undecided child blocks, expose `newly_unsuppressed_parents` for Phase 4's round loop (which must
  re-run Propose with the updated `judgements`), and refresh `compute_repeating_and_credit_start`.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

from PIL import Image

from manga_pipeline.junk import (
    auto_rules,
    canvas,
    decision_store,
    ocr,
    propose,
    propose_lookup,
    scan_store,
    seams,
    segment,
)

RULE_BAND_OCR_JUNK = "rule:band-ocr-junk"


class DetermineResult(NamedTuple):
    """Output of `determine.apply_rules` / `determine.run`."""

    proposal_result: propose.ProposeResult
    judgements: dict[int, propose_lookup.Judgement]
    rule_judgements: dict[int, propose_lookup.Judgement]
    remaining_proposals: dict[int, propose.Proposal]
    newly_unsuppressed_parents: frozenset[int]
    repeating: propose_lookup.RepeatingResult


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


def _has_content_child_block(ctx: _RuleContext, uid: int) -> bool:
    stack = list(ctx.propose_res.lookup.members_of.get(uid, ()))
    seen: set[int] = set()
    while stack:
        mid = stack.pop()
        if mid in seen:
            continue
        seen.add(mid)
        child = ctx.by_id.get(mid)
        if child is None or child["kind"] != "block":
            continue
        cj = ctx.judgements.get(mid)
        if cj is not None and cj.nature in ("content", "contains junk"):
            return True
        stack.extend(ctx.propose_res.lookup.members_of.get(mid, ()))
    return False


def _rule_for_block(
    ctx: _RuleContext,
    target: segment.Unit,
    ev: propose.UnitEvidence,
) -> str | None:
    if target["zone"] == "body" or target["kind"] != "block":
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
    uid = u["id"]
    evidence = ctx.propose_res.evidence
    if u["kind"] == "block":
        ev = evidence.get(uid)
        return _rule_for_block(ctx, u, ev) if ev is not None else None
    # Strip 1-block margined credit leaves absorb their sole block's reasons in propose.py: evaluate via that block.
    sole_id = ctx.propose_res.lookup.margined_leaves.get(uid)
    if sole_id is None or sole_id in ctx.judgements:
        return None
    sole_block = ctx.by_id.get(sole_id)
    if sole_block is None:
        return None
    ev = evidence.get(sole_id)
    if ev is None:
        return None
    rule = _rule_for_block(ctx, sole_block, ev)
    return rule if rule == auto_rules.RULE_DOMAIN_JUNK else None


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
    return DetermineResult(propose_res, judgements, rule_judgements, remaining, unsuppressed, repeating)


def run(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    decisions: decision_store.Decisions,
    opts: propose.ProposeOptions,
) -> DetermineResult:
    """Run Lookup + Propose + deterministic Rules 1 & 2 (no ML, Claude, or DB writes)."""
    propose_res = propose.run(cv, units, decisions, opts)
    return apply_rules(cv, units, propose_res, opts.words, known_repeating=opts.known_repeating)
