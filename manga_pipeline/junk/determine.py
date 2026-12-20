"""Determination Phase 3.5 (without ML/Claude/human judges): Lookup + deterministic Rules 1 & 2.

Follows `agent-workspace/junk-redesign/phase3/plan.md` PR 3.5 and `junk-redesign-spec.md` ("Determination"):
- Rule 1 (`rule:domain-junk`, QR merged per D35): undecided proposed `block` in `zone != 'body'` (Decision 3.6(a)),
  either in a `strip` chapter's end zone OR a `page_end` block, `unit_height <= ocr.MAX_WEAK_PX` (800 px at 1000 px
  width), no interior `gutter`/`break` seam, no member inside it, not suppressed by `junk.suppress`, with
  `domain_hit or qr_junk`.
- Rule 2 (`rule:band-ocr-junk`): undecided proposed `page_end` `block` in a `pages` chapter in `zone != 'body'`
  (Decision 3.6(a)), with a strong keyword hit (not `weak` or `paired`, not suppressed) and
  `band_metrics['plain_frac'] >= auto_rules.BAND_JUNK_PLAIN_MIN` (0.75).
- Rules run only on undecided proposed units (stored decisions always win), write no decisions to the DB, and refresh
  `compute_repeating_and_credit_start` after adding any `junk` judgement.
"""

from collections.abc import Iterable, Sequence
from typing import NamedTuple

from manga_pipeline.junk import (
    auto_rules,
    canvas,
    decision_store,
    ocr,
    propose,
    propose_lookup,
    scan_store,
    segment,
)

RULE_DOMAIN_JUNK = auto_rules.RULE_DOMAIN_JUNK
RULE_BAND_OCR_JUNK = "rule:band-ocr-junk"


class DetermineResult(NamedTuple):
    """Output of `determine.apply_rules` / `determine.run`."""

    proposal_result: propose.ProposeResult
    judgements: dict[int, propose_lookup.Judgement]
    rule_judgements: dict[int, propose_lookup.Judgement]
    remaining_proposals: dict[int, propose.Proposal]
    repeating: propose_lookup.RepeatingResult


def _has_interior_split(u: segment.Unit) -> bool:
    return any("gutter" in s["kinds"] or "break" in s["kinds"] for s in u["seams"])


def _rule_for_unit(
    cv: canvas.Canvas,
    u: segment.Unit,
    ev: propose.UnitEvidence,
    *,
    has_members: bool,
    words: ocr.WordLists,
) -> str | None:
    if u["zone"] == "body" or u["kind"] != "block":
        return None
    if ev.ocr_text and ocr.is_suppressed(ev.ocr_text, words):
        return None

    in_rule1_scope = cv.layout == "strip" or u["page_end"] is not None
    if (
        in_rule1_scope
        and ev.unit_height <= ocr.MAX_WEAK_PX
        and not has_members
        and not _has_interior_split(u)
        and (ev.domain_hit or ev.qr_junk)
    ):
        return RULE_DOMAIN_JUNK

    if (
        cv.layout == "pages"
        and u["page_end"] is not None
        and ev.band_metrics is not None
        and ev.band_metrics["plain_frac"] >= auto_rules.BAND_JUNK_PLAIN_MIN
        and any(h not in words["weak"] and h not in words["paired"] for h in ev.text_hits)
    ):
        return RULE_BAND_OCR_JUNK

    return None


def apply_rules(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    propose_res: propose.ProposeResult,
    words: ocr.WordLists,
    *,
    known_repeating: Iterable[scan_store.Sighting] = (),
) -> DetermineResult:
    """Apply deterministic Rules 1 & 2 to undecided proposed units and refresh repeating/`credit_start`."""
    judgements = dict(propose_res.lookup.judgements)
    rule_judgements: dict[int, propose_lookup.Judgement] = {}
    remaining = dict(propose_res.proposals)
    members_of = propose_res.lookup.members_of

    for u in units:
        uid = u["id"]
        if uid in judgements or uid not in remaining:
            continue
        ev = propose_res.evidence.get(uid)
        if ev is None:
            continue
        rule = _rule_for_unit(cv, u, ev, has_members=bool(members_of.get(uid)), words=words)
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

    repeating = (
        propose_lookup.compute_repeating_and_credit_start(units, judgements, known_repeating=known_repeating)
        if rule_judgements
        else propose_res.lookup.repeating
    )
    return DetermineResult(propose_res, judgements, rule_judgements, remaining, repeating)


def run(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    decisions: decision_store.Decisions,
    opts: propose.ProposeOptions,
) -> DetermineResult:
    """Run Lookup + Propose + deterministic Rules 1 & 2 (no ML, Claude, or DB writes)."""
    propose_res = propose.run(cv, units, decisions, opts)
    return apply_rules(cv, units, propose_res, opts.words, known_repeating=opts.known_repeating)
