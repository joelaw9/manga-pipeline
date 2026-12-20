"""Propose Phase 3.4: cheap reasons, lazy OCR/QR/CLIP evidence, masking, parent suppression, and sightings.

Follows `agent-workspace/junk-redesign/phase3/plan.md` PR 3.4 and `junk-redesign-spec.md` ("Proposals"):
- 7 cheap reasons: `near` (Decision 3.5(a) on `block` & `leaf`), `recurring` (`>= 3` distinct chapters),
  `after_credit_start`, `beside_taken` (`< 200` px norm height within `80` px norm gap), `member_of_proposed`,
  `shape_outlier` (reusing `page_units.page_candidates`, subtracting decided `junk` `page_end` rows and excluding
  `lone_junction` slivers from `"short"`), and `last_page_plain_colour` (reusing `page_units.end_text_page`).
- Skip parent ONLY when a recursive descendant is **proposed & undecided** (preserves Option A margined leaves).
- Lazy OCR/QR/CLIP evidence runs on every end-zone unit, every `page_end` block (including `zone == 'body'`), and
  every unit proposed by any cheap reason — skipping **only** under Decision 3.4(a) (unit, and for a leaf every direct
  member block, already decided `content` by own-series non-`ml`).
- Recursive masking removes decided `junk` descendants and projected overlapping `junk` placements before OCR/QR/CLIP.
- Untrimmed page-edge-to-cut slice feeds `auto_rules.band_metrics` on `page_end` blocks.
- Emits `scan_store.Sighting` rows for decided & proposed units (excluding uniform/unsignable and `reserve`).
- Re-runs `propose_lookup.lookup_units` with extracted wordings (and recomputes repeating/`credit_start` if needed).
"""

from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import (
    auto_rules,
    canvas,
    decision_store,
    junk_domains,
    keys,
    ml_scorer,
    ocr,
    page_units,
    propose_lookup,
    scan_store,
    segment,
)

RECURRING_MIN = 3
BESIDE_HEIGHT_MAX = 200  # px at ocr.WIDTH (1000)
BESIDE_GAP_MAX = 80  # px at ocr.WIDTH (1000)
SEMANTIC_BLOCK_MAX_PX = ml_scorer.SEMANTIC_BLOCK_MAX_PX

REASON_NEAR = "near"
REASON_RECURRING = "recurring"
REASON_AFTER_CREDIT = "after_credit_start"
REASON_BESIDE_TAKEN = "beside_taken"
REASON_MEMBER_OF_PROPOSED = "member_of_proposed"
REASON_SHAPE_OUTLIER = "shape_outlier"
REASON_LAST_PLAIN_COLOUR = "last_page_plain_colour"
REASON_SPOT = "spot"
REASON_KEYWORD = "keyword"
REASON_DOMAIN = "domain"
REASON_QR = "qr"
REASON_SEMANTIC = "semantic"
REASON_WORDING_SIZE = "wording_size_mismatch"
REASON_PAGE_END_TEXT = "page_end_text"

_DEFAULT_FILL = (255, 255, 255)


class NeedsHumanError(Exception):
    """Raised when RapidOCR emits a NUL byte (chr 0) on a unit."""


class UnitEvidence(NamedTuple):
    """Lazy evidence extracted for 1 masked unit (plus untrimmed `band_metrics` on `page_end` blocks)."""

    ocr_text: str
    wording: str | None
    unit_height: int
    text_hits: tuple[str, ...]
    domain_hit: bool
    qr_urls: tuple[str, ...]
    qr_junk: bool
    clip_b64: str | None
    semantic_hit: bool
    semantic_reasons: tuple[str, ...]
    band_metrics: auto_rules.BandMetrics | None


class Proposal(NamedTuple):
    """1 undecided proposed unit and every reason that triggered it."""

    unit_id: int
    reasons: tuple[str, ...]


class ProposeOptions(NamedTuple):
    """Inputs and injectable hooks for `propose.run`."""

    words: ocr.WordLists
    domains: Sequence[str] = junk_domains.PURE_JUNK_DOMAINS
    sightings: scan_store.SightingIndex | None = None
    current_identity: str | None = None
    known_repeating: Iterable[scan_store.Sighting] = ()
    taken_ranges: Sequence[tuple[int, int]] | None = None
    modal_width: int | None = None
    series_aspects: Sequence[float] | None = None
    lone_junction_pages: Container[int] = ()
    blank_rows: NDArray[np.bool_] | None = None
    ocr_fn: Callable[[Image.Image], str] | None = None
    qr_fn: Callable[[NDArray[np.uint8]], list[str]] = auto_rules.qr_urls
    embed_fn: Callable[[Image.Image], NDArray[np.float32]] | None = None
    semantic_fn: Callable[[NDArray[np.float32], str], ml_scorer.SemanticHit | None] | None = None
    evidence_cache: Mapping[int, UnitEvidence] | None = None
    unit_is_reserve: Callable[[segment.Unit], bool] | None = None


class ProposeResult(NamedTuple):
    """Output of `propose.run`."""

    lookup: propose_lookup.LookupResult
    proposals: dict[int, Proposal]
    suppressed_parents: frozenset[int]
    evidence: dict[int, UnitEvidence]
    sightings: tuple[scan_store.Sighting, ...]
    skipped_ocr_ids: frozenset[int]


def norm_height(rows_h: int, width: int) -> int:
    """Scale canvas row height `rows_h` to `ocr.WIDTH` (1000 px)."""
    if width <= 0:
        return max(1, rows_h)
    return max(1, round(rows_h * ocr.WIDTH / width))


def _norm_gap(gap_px: int, width: int) -> int:
    if width <= 0:
        return gap_px
    return round(gap_px * ocr.WIDTH / width)


def _is_own_non_ml_content(j: propose_lookup.Judgement | None) -> bool:
    return j is not None and j.nature == "content" and j.matched_by == "own" and j.determiner != "ml"


def _skip_evidence(
    u: segment.Unit,
    judgements: Mapping[int, propose_lookup.Judgement],
    by_id: Mapping[int, segment.Unit],
    members_of: Mapping[int, Sequence[int]],
) -> bool:
    """Decision 3.4(a): skip OCR/QR/CLIP ONLY when unit (and for a leaf, every member block) is own non-ML content."""
    if not _is_own_non_ml_content(judgements.get(u["id"])):
        return False
    if u["kind"] != "leaf":
        return True
    for mid in members_of.get(u["id"], ()):
        member = by_id.get(mid)
        if member is None or member["kind"] != "block":
            continue
        if not _is_own_non_ml_content(judgements.get(mid)):
            return False
    return True


def _add_reason(reasons: dict[int, list[str]], uid: int, reason: str) -> None:
    bucket = reasons.setdefault(uid, [])
    if reason not in bucket:
        bucket.append(reason)


def _shape_outlier_reasons(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    judgements: Mapping[int, propose_lookup.Judgement],
    opts: ProposeOptions,
    reasons: dict[int, list[str]],
) -> None:
    """Subtract decided junk `page_end` rows and call `page_units.page_candidates`, skipping lone-junction shorts."""
    if cv.layout != "pages" or not cv.pages:
        return
    leaves_by_page: dict[int, segment.Unit] = {
        u["page_index"]: u for u in units if u["kind"] == "leaf" and u["page_index"] is not None
    }
    page_pos = {lp["page"]: i for i, lp in enumerate(cv.pages)}
    sizes = [(lp["w"], lp["h"]) for lp in cv.pages]
    cropped: dict[int, strip.Size] = {}
    for u in units:
        if u["kind"] != "block" or u["page_end"] is None:
            continue
        j = judgements.get(u["id"])
        if j is None or j.nature != "junk":
            continue
        for sp in u["pages"]:
            pos = page_pos.get(sp["page"])
            if pos is None:
                continue
            w, h = cropped.get(pos, sizes[pos])
            cropped[pos] = (w, max(1, h - (sp["y1"] - sp["y0"])))

    aspects = opts.series_aspects if opts.series_aspects is not None else ([cv.page_shape] if cv.page_shape else None)
    scope = page_units.SizeScope(cropped=cropped)
    for pos, why in page_units.page_candidates(sizes, aspects, (), (), scope=scope):
        page_idx = cv.pages[pos]["page"]
        leaf = leaves_by_page.get(page_idx)
        if leaf is None or leaf["id"] in judgements:
            continue
        if why == "short" and (
            page_idx in opts.lone_junction_pages or any("lone_junction" in s["kinds"] for s in leaf["seams"])
        ):
            continue
        _add_reason(reasons, leaf["id"], REASON_SHAPE_OUTLIER)


def _last_page_plain_colour_reason(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    extras: propose_lookup.PageScanExtras,
    judgements: Mapping[int, propose_lookup.Judgement],
    reasons: dict[int, list[str]],
) -> None:
    if cv.layout != "pages" or not cv.pages:
        return
    if len(extras.text_features) < len(cv.pages):
        # Need features for the tail pages; skip cleanly if missing.
        tail_pages = {cv.pages[i]["page"] for i in range(max(0, len(cv.pages) - strip.END_TAIL), len(cv.pages))}
        if not tail_pages.issubset(extras.text_features):
            return
    pos_features = {
        i: extras.text_features[lp["page"]] for i, lp in enumerate(cv.pages) if lp["page"] in extras.text_features
    }
    sizes = [(lp["w"], lp["h"]) for lp in cv.pages]
    hit_pos = page_units.end_text_page(sizes, pos_features)
    if hit_pos is None:
        return
    page_idx = cv.pages[hit_pos]["page"]
    for u in units:
        if u["kind"] == "leaf" and u["page_index"] == page_idx and u["id"] not in judgements:
            _add_reason(reasons, u["id"], REASON_LAST_PLAIN_COLOUR)


def _only_blank_between(lo: int, hi: int, blank_rows: NDArray[np.bool_] | None) -> bool:
    if blank_rows is None or hi <= lo:
        return True
    s = max(0, lo)
    e = min(len(blank_rows), hi)
    return e <= s or bool(blank_rows[s:e].all())


def _within_gap(
    rows: tuple[int, int],
    anchor: tuple[int, int],
    width: int,
    blank_rows: NDArray[np.bool_] | None,
) -> bool:
    r0, r1 = rows
    a0, a1 = anchor
    if r1 <= a0:
        return _norm_gap(a0 - r1, width) <= BESIDE_GAP_MAX and _only_blank_between(r1, a0, blank_rows)
    if a1 <= r0:
        return _norm_gap(r0 - a1, width) <= BESIDE_GAP_MAX and _only_blank_between(a1, r0, blank_rows)
    return False


def default_taken_ranges(
    units: Sequence[segment.Unit],
    lookup: propose_lookup.LookupResult,
) -> tuple[tuple[int, int], ...]:
    """Return rows of non-repeating `ground == 'own'` decided `junk` units (Phase 3 seam for Phase 4's edit)."""
    wm = lookup.repeating.watermark_unit_ids
    return tuple(
        u["rows"]
        for u in units
        if u["ground"] == "own"
        and u["id"] not in wm
        and (j := lookup.judgements.get(u["id"])) is not None
        and j.nature == "junk"
    )


def _beside_taken_reasons(
    units: Sequence[segment.Unit],
    lookup: propose_lookup.LookupResult,
    opts: ProposeOptions,
    width: int,
    reasons: dict[int, list[str]],
) -> None:
    """Mark small own units (`norm_h < 200`) within `80` px norm gap of non-repeating taken rows."""
    anchors = list(default_taken_ranges(units, lookup) if opts.taken_ranges is None else opts.taken_ranges)
    if not anchors:
        return
    judgements = lookup.judgements
    eligible = [
        u
        for u in units
        if u["ground"] == "own"
        and u["id"] not in judgements
        and norm_height(u["rows"][1] - u["rows"][0], width) < BESIDE_HEIGHT_MAX
    ]
    changed = True
    marked: set[int] = set()
    while changed:
        changed = False
        for u in eligible:
            if u["id"] in marked:
                continue
            if any(_within_gap(u["rows"], a, width, opts.blank_rows) for a in anchors):
                _add_reason(reasons, u["id"], REASON_BESIDE_TAKEN)
                marked.add(u["id"])
                anchors.append(u["rows"])
                changed = True


def _add_unit_cheap_reasons(
    u: segment.Unit,
    judgements: Mapping[int, propose_lookup.Judgement],
    credit_start: int | None,
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
) -> list[str]:
    found: list[str] = []
    sig = images.sig_from_str(u["signature"])
    if decisions.near(sig) is not None:
        found.append(REASON_NEAR)
    if (
        opts.sightings is not None
        and opts.sightings.count_sig(sig, current_identity=opts.current_identity) >= RECURRING_MIN
    ):
        found.append(REASON_RECURRING)
    if credit_start is not None and u["ground"] == "own" and u["zone"] == "last" and u["rows"][0] >= credit_start:
        found.append(REASON_AFTER_CREDIT)
    parent_id = u["parent"]
    if parent_id is not None:
        pj = judgements.get(parent_id)
        if pj is not None and pj.nature == "contains junk":
            found.append(REASON_MEMBER_OF_PROPOSED)
    return found


def _cheap_reasons(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    lookup: propose_lookup.LookupResult,
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
) -> dict[int, list[str]]:
    """Compute all 7 cheap proposal reasons plus undecided spots."""
    reasons: dict[int, list[str]] = {}
    judgements = lookup.judgements
    credit_start = lookup.repeating.credit_start

    for u in units:
        if u["id"] in judgements:
            continue
        for reason in _add_unit_cheap_reasons(u, judgements, credit_start, decisions, opts):
            _add_reason(reasons, u["id"], reason)

    for s in lookup.extras.spots:
        if s["id"] not in judgements:
            _add_reason(reasons, s["id"], REASON_SPOT)

    _beside_taken_reasons(units, lookup, opts, cv.width, reasons)
    _shape_outlier_reasons(cv, units, judgements, opts, reasons)
    _last_page_plain_colour_reason(cv, units, lookup.extras, judgements, reasons)
    return reasons


def _recursive_descendants(uid: int, members_of: Mapping[int, Sequence[int]]) -> list[int]:
    out: list[int] = []
    stack = list(members_of.get(uid, ()))
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        out.append(cur)
        stack.extend(members_of.get(cur, ()))
    return out


def _border_fill(arr: NDArray[np.uint8]) -> tuple[int, int, int]:
    if arr.size == 0:
        return _DEFAULT_FILL
    top = arr[0]
    bot = arr[-1]
    left = arr[:, 0]
    right = arr[:, -1]
    border = np.concatenate([top, bot, left, right], axis=0)
    med = np.median(border, axis=0)
    return (round(float(med[0])), round(float(med[1])), round(float(med[2])))


def _untrimmed_band_metrics(
    cv: canvas.Canvas,
    u: segment.Unit,
    page_cache: dict[str, Image.Image],
) -> auto_rules.BandMetrics | None:
    """Compute `auto_rules.band_metrics` on the untrimmed page-edge-to-cut slice of a `page_end` block."""
    if u["page_end"] is None or not u["pages"]:
        return None
    sp = u["pages"][0] if u["page_end"] == "top" else u["pages"][-1]
    lp = next((p for p in cv.pages if p["page"] == sp["page"]), None)
    if lp is None:
        return None
    im = page_cache.get(lp["path"])
    if im is None:
        im = strip.open_page(lp["path"])
        page_cache[lp["path"]] = im
    arr = np.asarray(im)
    y0, y1 = (0, sp["y1"]) if u["page_end"] == "top" else (sp["y0"], lp["h"])
    y0 = max(0, min(y0, arr.shape[0]))
    y1 = max(y0, min(y1, arr.shape[0]))
    return auto_rules.band_metrics(arr[y0:y1])


class _EvidenceContext(NamedTuple):
    cv: canvas.Canvas
    by_id: Mapping[int, segment.Unit]
    lookup: propose_lookup.LookupResult
    opts: ProposeOptions
    page_cache: dict[str, Image.Image]


def _mask_overlay_box(
    arr: NDArray[np.uint8],
    ctx: _EvidenceContext,
    overlay: propose_lookup.Placement | propose_lookup.Spot,
    unit_rows: tuple[int, int],
    fill: tuple[int, int, int],
) -> None:
    lp = next((p for p in ctx.cv.pages if p["page"] == overlay["page"]), None)
    if lp is None or lp["w"] <= 0 or lp["th"] <= 0:
        return
    bx0, by0, bx1, by1 = overlay["box"]
    cy0 = max(0, by0)
    cy1 = min(lp["h"], by1)
    if cy0 >= cy1:
        return
    pr0, pr1 = canvas.from_page_span(ctx.cv, overlay["page"], cy0, cy1)
    r0, r1 = unit_rows
    if pr1 <= r0 or pr0 >= r1:
        return
    h_px, w_px = arr.shape[:2]
    x0 = max(0, min(w_px, round(bx0 * w_px / lp["w"])))
    x1 = max(0, min(w_px, round(bx1 * w_px / lp["w"])))
    y0 = max(0, pr0 - r0)
    y1 = min(h_px, pr1 - r0)
    if x0 < x1 and y0 < y1:
        arr[y0:y1, x0:x1] = fill


def _render_masked_full(ctx: _EvidenceContext, u: segment.Unit) -> Image.Image:
    """Render masked image including recursive junk descendants and overlapping junk placements/spots."""
    r0, r1 = u["rows"]
    im = canvas.render_rows(ctx.cv, r0, r1, ctx.page_cache)
    arr = np.array(im, copy=True)
    h_px = arr.shape[0]
    fill = _border_fill(arr)
    judgements = ctx.lookup.judgements
    desc_ids = set(_recursive_descendants(u["id"], ctx.lookup.members_of))

    for did in desc_ids:
        dj = judgements.get(did)
        child_u = ctx.by_id.get(did)
        if child_u is None or dj is None or dj.nature != "junk":
            continue
        y0 = max(0, child_u["rows"][0] - r0)
        y1 = min(h_px, child_u["rows"][1] - r0)
        if y0 < y1:
            arr[y0:y1, :] = fill

    for overlay in (*ctx.lookup.extras.placements, *ctx.lookup.extras.spots):
        oj = judgements.get(overlay["id"])
        if oj is None or oj.nature != "junk":
            continue
        _mask_overlay_box(arr, ctx, overlay, (r0, r1), fill)

    return Image.fromarray(arr, "RGB")


def _extract_unit_evidence(ctx: _EvidenceContext, u: segment.Unit) -> UnitEvidence:
    opts = ctx.opts
    uid = u["id"]
    rows_h = u["rows"][1] - u["rows"][0]
    nh = norm_height(rows_h, ctx.cv.width)
    masked = _render_masked_full(ctx, u)
    masked_arr = np.asarray(masked)

    raw_text = opts.ocr_fn(masked) if opts.ocr_fn is not None else ""
    if "\x00" in raw_text:
        msg = f"RapidOCR returned NUL byte on unit {uid}"
        raise NeedsHumanError(msg)

    wording = keys.wording_key(raw_text)
    hits = tuple(ocr.text_hits(raw_text, nh, opts.words)) if raw_text else ()
    suppressed = bool(raw_text) and ocr.is_suppressed(raw_text, opts.words)
    domain_hit = bool(raw_text) and not suppressed and auto_rules.matches_junk_domain(raw_text, opts.domains)

    qr_list = tuple(opts.qr_fn(masked_arr))
    qr_hit = bool(qr_list) and not suppressed and auto_rules.qr_is_junk(qr_list, opts.domains)

    clip_b64: str | None = None
    sem_hit = False
    sem_reasons: tuple[str, ...] = ()
    clip_eligible = u["kind"] == "leaf" or (u["kind"] == "block" and nh <= SEMANTIC_BLOCK_MAX_PX)
    if clip_eligible and opts.embed_fn is not None:
        emb = opts.embed_fn(masked)
        clip_b64 = ml_scorer.encode_embedding(emb.astype(np.float16).tobytes())
        if opts.semantic_fn is not None:
            sh = opts.semantic_fn(emb, u["kind"])
            if sh is not None:
                sem_hit = True
                sem_reasons = tuple(sh.reasons)

    b_metrics = _untrimmed_band_metrics(ctx.cv, u, ctx.page_cache)
    return UnitEvidence(
        ocr_text=raw_text,
        wording=wording,
        unit_height=nh,
        text_hits=hits,
        domain_hit=domain_hit,
        qr_urls=qr_list,
        qr_junk=qr_hit,
        clip_b64=clip_b64,
        semantic_hit=sem_hit,
        semantic_reasons=sem_reasons,
        band_metrics=b_metrics,
    )


def _unit_evidence_reasons(
    u: segment.Unit,
    ev: UnitEvidence,
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
) -> list[str]:
    found: list[str] = []
    if ev.domain_hit:
        found.append(REASON_DOMAIN)
    if ev.qr_junk:
        found.append(REASON_QR)
    if ev.text_hits:
        found.append(REASON_PAGE_END_TEXT if u["page_end"] is not None else REASON_KEYWORD)
    if ev.semantic_hit:
        found.append(REASON_SEMANTIC)
    if ev.wording is not None:
        if (
            opts.sightings is not None
            and opts.sightings.count_wording(ev.wording, current_identity=opts.current_identity) >= RECURRING_MIN
        ):
            found.append(REASON_RECURRING)
        ukind = "page_end" if u["page_end"] is not None else u["kind"]
        if (
            decisions.decide_unit(ukind, wording=ev.wording, unit_height=ev.unit_height) is None
            and decisions.decide_unit(ukind, wording=ev.wording, unit_height=1) is not None
        ):
            found.append(REASON_WORDING_SIZE)
    return found


def _apply_evidence_reasons(
    units: Sequence[segment.Unit],
    evidence: Mapping[int, UnitEvidence],
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
    reasons: dict[int, list[str]],
) -> None:
    """Attach OCR/QR/CLIP/wording-recurrence/size-mismatch reasons to undecided units."""
    for u in units:
        ev = evidence.get(u["id"])
        if ev is None:
            continue
        for reason in _unit_evidence_reasons(u, ev, decisions, opts):
            _add_reason(reasons, u["id"], reason)


def _filter_art_page_end(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    evidence: Mapping[int, UnitEvidence],
    judgements: Mapping[int, propose_lookup.Judgement],
    reasons: dict[int, list[str]],
) -> None:
    """On `pages`, keep only `recurring` on art `page_end` blocks with `seam_ink > 0.25` and no text/domain/QR."""
    if cv.layout != "pages":
        return
    for u in units:
        uid = u["id"]
        if u["page_end"] is None or uid in judgements or uid not in reasons:
            continue
        ev = evidence.get(uid)
        if ev is None or ev.band_metrics is None:
            continue
        if (
            ev.band_metrics["seam_ink"] > auto_rules.BAND_KEEP_SEAM_MIN
            and not ev.text_hits
            and not ev.domain_hit
            and not ev.qr_junk
        ):
            kept = [r for r in reasons[uid] if r == REASON_RECURRING]
            if kept:
                reasons[uid] = kept
            else:
                del reasons[uid]


def _lift_margined_leaf_reasons(
    margined_leaves: Mapping[int, int],
    judgements: Mapping[int, propose_lookup.Judgement],
    reasons: dict[int, list[str]],
) -> None:
    """Option A: lift an undecided sole block's reasons onto its undecided margined leaf so 1 unit is proposed."""
    for leaf_id, block_id in margined_leaves.items():
        if leaf_id in judgements or block_id in judgements or block_id not in reasons:
            continue
        for reason in reasons.pop(block_id):
            _add_reason(reasons, leaf_id, reason)


def _suppress_parents(
    units: Sequence[segment.Unit],
    raw_reasons: Mapping[int, list[str]],
    judgements: Mapping[int, propose_lookup.Judgement],
    members_of: Mapping[int, Sequence[int]],
) -> tuple[dict[int, Proposal], frozenset[int]]:
    """Skip proposing a parent ONLY when at least 1 recursive descendant is proposed & undecided."""
    proposals: dict[int, Proposal] = {}
    suppressed: set[int] = set()
    for u in units:
        uid = u["id"]
        if uid in judgements or uid not in raw_reasons:
            continue
        descs = _recursive_descendants(uid, members_of)
        if any(d in raw_reasons and d not in judgements for d in descs):
            suppressed.add(uid)
            continue
        proposals[uid] = Proposal(uid, tuple(raw_reasons[uid]))
    return proposals, frozenset(suppressed)


def _emit_sighting(
    seen: set[tuple[str, str]],
    out: list[scan_store.Sighting],
    kind: str,
    value: str,
) -> None:
    pair = (kind, value)
    if pair not in seen:
        seen.add(pair)
        out.append(scan_store.Sighting(kind, value))


def _collect_sightings(
    units: Sequence[segment.Unit],
    lookup: propose_lookup.LookupResult,
    proposals: Mapping[int, Proposal],
    suppressed_parents: frozenset[int],
    evidence: Mapping[int, UnitEvidence],
) -> tuple[scan_store.Sighting, ...]:
    """Emit sightings for end-zone, `page_end`, decided, proposed, and suppressed-parent units plus all overlays."""
    seen: set[tuple[str, str]] = set()
    out: list[scan_store.Sighting] = []
    active_ids = set(lookup.judgements) | set(proposals) | suppressed_parents
    for u in units:
        uid = u["id"]
        include = uid in active_ids or u["zone"] != "body" or u["page_end"] is not None
        if not include:
            continue
        if not images.unsignable(images.sig_from_str(u["signature"])):
            _emit_sighting(seen, out, "signature", u["signature"])
        ev = evidence.get(uid)
        if ev is not None and ev.wording is not None:
            _emit_sighting(seen, out, "wording", ev.wording)
    for p in lookup.extras.placements:
        _emit_sighting(seen, out, "template", p["key_value"])
    for s in lookup.extras.spots:
        _emit_sighting(seen, out, "template", s["template"])
    return tuple(out)


def _refresh_after_wording_lookup(
    units: Sequence[segment.Unit],
    lookup: propose_lookup.LookupResult,
    prev_credit_start: int | None,
    reasons: dict[int, list[str]],
) -> None:
    if lookup.repeating.credit_start != prev_credit_start and lookup.repeating.credit_start is not None:
        for u in units:
            if (
                u["id"] not in lookup.judgements
                and u["ground"] == "own"
                and u["zone"] == "last"
                and u["rows"][0] >= lookup.repeating.credit_start
            ):
                _add_reason(reasons, u["id"], REASON_AFTER_CREDIT)


def run(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    decisions: decision_store.Decisions,
    opts: ProposeOptions,
) -> ProposeResult:
    """Execute the full Phase 3.4 propose pass."""
    lookup_opts = propose_lookup.RunOptions(known_repeating=opts.known_repeating, modal_width=opts.modal_width)
    lookup = propose_lookup.run(cv, units, decisions, lookup_opts)
    by_id = {u["id"]: u for u in units}

    reasons = _cheap_reasons(cv, units, lookup, decisions, opts)

    # Identify evidence candidates: end-zone units, ALL page_end blocks (incl. body), and cheap-reason units.
    skipped_ocr: set[int] = set()
    evidence: dict[int, UnitEvidence] = dict(opts.evidence_cache) if opts.evidence_cache else {}
    ctx = _EvidenceContext(cv, by_id, lookup, opts, {})

    for u in units:
        uid = u["id"]
        needs_ev = u["zone"] != "body" or u["page_end"] is not None or uid in reasons
        if not needs_ev:
            continue
        if _skip_evidence(u, lookup.judgements, by_id, lookup.members_of):
            skipped_ocr.add(uid)
            continue
        if uid not in evidence:
            evidence[uid] = _extract_unit_evidence(ctx, u)

    # Re-run lookup with extracted wordings so wording decisions & D19/D34/D63 propagation take effect.
    prev_credit_start = lookup.repeating.credit_start
    wordings = {uid: (ev.wording, ev.unit_height) for uid, ev in evidence.items() if ev.wording is not None}
    judgements = propose_lookup.lookup_units(units, lookup.extras, decisions, wordings=wordings)
    repeating = propose_lookup.compute_repeating_and_credit_start(
        units, judgements, known_repeating=opts.known_repeating
    )
    lookup = propose_lookup.LookupResult(
        judgements, lookup.margined_leaves, lookup.parent_of, lookup.members_of, lookup.extras, repeating
    )
    _refresh_after_wording_lookup(units, lookup, prev_credit_start, reasons)
    if opts.taken_ranges is None:
        _beside_taken_reasons(units, lookup, opts, cv.width, reasons)

    undecided = [u for u in units if u["id"] not in judgements]
    _apply_evidence_reasons(undecided, evidence, decisions, opts, reasons)
    _filter_art_page_end(cv, units, evidence, judgements, reasons)
    _lift_margined_leaf_reasons(lookup.margined_leaves, judgements, reasons)
    proposals, suppressed = _suppress_parents(units, reasons, judgements, lookup.members_of)
    for s in lookup.extras.spots:
        sid = s["id"]
        if sid not in judgements and sid in reasons:
            proposals[sid] = Proposal(sid, tuple(reasons[sid]))

    kept_units = [u for u in units if opts.unit_is_reserve is None or not opts.unit_is_reserve(u)]
    sightings = _collect_sightings(kept_units, lookup, proposals, suppressed, evidence)
    return ProposeResult(lookup, proposals, suppressed, evidence, sightings, frozenset(skipped_ocr))
