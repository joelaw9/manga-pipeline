"""Propose's lookup: single-pass overlay scan, nesting, initial lookup, and repeating/credit_start.

Combines:
- Single per-page decode pass: `badges.find` (`ground='plain'` vs `'art'`), `marks.measure_logo` (guarded by
  `cv.split is None`), and `text_features` (last-zone `pages` pages).
- Unbadged spot filtering against `ground='plain'` placements only (`unbadged`), variant clustering
  (`marks.cluster` / `marks.representatives`), and innermost-parent nesting (`placement -> block -> leaf`).
- 1-block margined leaf mapping (`find_margined_leaves`; `page_end is None`).
- Initial lookup + leaf-member propagation (overlays judged by own key only; own `content`/`junk` leaf propagates over
  undecided/agreement child blocks; agreement `junk` leaf propagates to undecided sibling blocks; `content` child block
  upgrades `junk` leaf to `contains junk`; an undecided margined leaf takes its sole block's `content`).
- `compute_repeating_and_credit_start`: strictly over `ground == 'own'` `junk` (`block`/`leaf` only, never overlays;
  excludes `agreement`/`ml`/`rule` from `repeating_key` only; excludes `page_end == 'top'` from `credit_start`).
"""

from collections import Counter
from collections.abc import Container, Iterable, Mapping, Sequence
from typing import Literal, NamedTuple, NotRequired, TypedDict

import numpy as np
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import (
    badges,
    canvas,
    decision_store,
    marks,
    scan_store,
    segment,
)

TEXT_WIDTH = 400  # text features: the page is measured at this width (box filter) ...
TEXT_BORDER = 4  # ... its background is the median luma of this many px around its edge
TEXT_PLAIN = 12  # ... plain: luma at most this far from the background
TEXT_MID = 20  # ... mid-tone: luma more than this far from it, within TEXT_MID_LUMA, not chroma
TEXT_MID_LUMA = (40, 215)
TEXT_CHROMA = 40  # ... chroma: channel spread (max - min) above this


class TextFeatures(TypedDict):
    """A page's share of plain, mid-tone and coloured pixels (`text_features`)."""

    plain: float
    mid: float
    chroma: float


def text_features(im: Image.Image) -> TextFeatures:
    """Return a page's share of plain, mid-tone and coloured pixels at TEXT_WIDTH: {"plain", "mid", "chroma"}."""
    im = im.convert("RGB")
    im = im.resize((TEXT_WIDTH, max(1, round(im.height * TEXT_WIDTH / im.width))), Image.Resampling.BOX)
    a = np.asarray(im, np.int16)
    lum = a.mean(axis=2)
    b = TEXT_BORDER
    bg = np.median(np.concatenate([lum[:b].ravel(), lum[-b:].ravel(), lum[:, :b].ravel(), lum[:, -b:].ravel()]))
    d = np.abs(lum - bg)
    chroma = (a.max(axis=2) - a.min(axis=2)) > TEXT_CHROMA
    mid = (d > TEXT_MID) & (lum >= TEXT_MID_LUMA[0]) & (lum <= TEXT_MID_LUMA[1]) & ~chroma
    return {"plain": float((d <= TEXT_PLAIN).mean()), "mid": float(mid.mean()), "chroma": float(chroma.mean())}


def unbadged[L: marks.Placed](logos: Sequence[L], hits: Sequence[badges.Found]) -> list[L]:
    """Return the logos no badge match covers: a logo whose tight box lies inside a match's blank box on its page.

    A shape match covers a logo only when every pixel of the logo's tight box is under its paint: its box may hold a
    logo beside the mark that it leaves.
    """

    def under(logo: L, h: badges.Found) -> bool:
        x0, y0, x1, y1 = logo["tight"]
        bx0, by0, bx1, by1 = h["box"]
        if h["page"] != logo["page"] or not (bx0 <= x0 and by0 <= y0 and x1 <= bx1 and y1 <= by1):
            return False
        if not h["shape"]:
            return True
        return bool(images.mask_of(h["mask"], h["box"])[y0 - by0 : y1 - by0, x0 - bx0 : x1 - bx0].all())

    def covered(logo: L) -> bool:
        return any(under(logo, h) for h in hits)

    return [g for g in logos if not covered(g)]


class Placement(TypedDict):
    """1 `found_by='search'` template placement projected onto a chapter canvas."""

    id: int
    kind: Literal["placement"]
    template_id: str
    decision_id: int
    key_value: str
    page: int
    tight: tuple[int, int, int, int]
    box: tuple[int, int, int, int]
    rows: tuple[int, int]
    fill: tuple[int, int, int]
    ring_frac: float
    ground: Literal["own", "plain", "art"]
    tpl_kind: Literal["paint", "cut"]
    pad_top: int
    pad_bottom: int
    shape: bool
    mask: str
    flat: bool
    infill: bool
    parent: int | None
    mask_source: NotRequired[Literal["adaptive", "stored"]]


class Spot(TypedDict):
    """1 unbadged gray-mark spot overlay projected onto a chapter canvas."""

    id: int
    kind: Literal["spot"]
    variant: int
    reps: tuple[str, ...]
    page: int
    tight: tuple[int, int, int, int]
    box: tuple[int, int, int, int]
    rows: tuple[int, int]
    fill: tuple[int, int, int]
    ring_frac: float
    template: str
    ground: Literal["plain"]
    parent: int | None


class Judgement(NamedTuple):
    """1 lookup or rule judgement attached to a unit id."""

    nature: str
    determiner: str
    decision_id: int | None
    key_kind: str | None
    matched_by: str
    rule: str | None = None
    agreeing: tuple[int, ...] = ()
    from_parent: int | None = None
    note: str | None = None


class PageScanExtras(NamedTuple):
    """Per-chapter overlays and tail text features from 1 per-page decode pass."""

    placements: tuple[Placement, ...]
    spots: tuple[Spot, ...]
    spot_groups: tuple[tuple[int, ...], ...]
    text_features: dict[int, TextFeatures]


class RepeatingResult(NamedTuple):
    """Detected repeating watermark keys and last-zone `credit_start` row."""

    repeating_keys: tuple[scan_store.Sighting, ...]
    credit_start: int | None
    watermark_unit_ids: frozenset[int]


class LookupResult(NamedTuple):
    """Output of `propose_lookup.run`: judgements, margined leaves, parent/member maps, extras, repeating."""

    judgements: dict[int, Judgement]
    margined_leaves: dict[int, int]
    parent_of: dict[int, int | None]
    members_of: dict[int, list[int]]
    extras: PageScanExtras
    repeating: RepeatingResult


class RunOptions(NamedTuple):
    """Optional inputs to `propose_lookup.run`."""

    known_repeating: Iterable[scan_store.Sighting] = ()
    wordings: Mapping[int, tuple[str, int]] | None = None
    modal_width: int | None = None


REPEAT_LAST_MIN = 2  # same decision removing >= 2 last-zone own units marks a repeating watermark


def scale_cut_pads(pad_top: int, pad_bottom: int, target_width: int, template_width: int) -> tuple[int, int]:
    """Scale remembered-cut padding rows to match `badges.find`'s `target_width / template_width` factor."""
    scale = target_width / template_width if template_width > 0 else 1.0
    return max(0, round(pad_top * scale)), max(0, round(pad_bottom * scale))


def cut_row_span(tight: tuple[int, int, int, int], pad_top: int, pad_bottom: int, page_h: int) -> tuple[int, int]:
    """Return clamped native pixel row span `[ry0, ry1)` for a remembered cut placement."""
    ry0 = max(0, tight[1] - pad_top)
    ry1 = min(page_h, tight[3] + pad_bottom)
    if ry0 >= ry1:
        msg = f"remembered cut span [{ry0}, {ry1}) is empty for page height {page_h}"
        raise ValueError(msg)
    return ry0, ry1


def _make_placement(
    unit_id: int,
    scan: "_BadgeScan",
    lp: canvas.CanvasPage,
    m: badges.Match,
    tpl: decision_store.SearchTemplate,
) -> Placement:
    page = lp["page"]
    if tpl.kind == "cut":
        spt, spb = scale_cut_pads(tpl.pad_top, tpl.pad_bottom, scan.width, tpl.badge.width)
        ry0, ry1 = cut_row_span(m.tight, spt, spb, lp["h"])
        r0, r1 = canvas.from_page_span(scan.cv, page, ry0, ry1)
        ground: Literal["own", "plain", "art"] = "own"
    else:
        spt, spb = 0, 0
        r0, r1 = canvas.from_page_span(scan.cv, page, m.tight[1], m.tight[3])
        ground = "plain"
    return {
        "id": unit_id,
        "kind": "placement",
        "template_id": tpl.template_id,
        "decision_id": tpl.decision.id,
        "key_value": tpl.key_value,
        "page": page,
        "tight": m.tight,
        "box": m.box,
        "rows": (r0, r1),
        "fill": m.fill,
        "ring_frac": m.ring_frac,
        "ground": ground,
        "tpl_kind": tpl.kind,
        "pad_top": spt,
        "pad_bottom": spb,
        "shape": m.shape,
        "mask": m.mask,
        "flat": m.flat,
        "infill": tpl.infill,
        "parent": None,
        "mask_source": "adaptive",
    }


def innermost_parent(page: int, rows: tuple[int, int], units: Sequence[segment.Unit]) -> int | None:
    """Assign innermost strictly containing parent (`placement/spot -> block -> leaf`); straddlers get None."""
    r0, r1 = rows
    candidates: list[tuple[int, int, int]] = []
    for u in units:
        if not any(sp["page"] == page for sp in u["pages"]):
            continue
        u0, u1 = u["rows"]
        if not (u0 <= r0 and r1 <= u1):
            continue
        kind_rank = 0 if u["kind"] == "block" else 1
        candidates.append((kind_rank, u1 - u0, u["id"]))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


def _build_spots(
    cv: canvas.Canvas,
    logos: Sequence[marks.Logo],
    plain_found: Sequence[badges.Found],
    next_id: int,
    units: Sequence[segment.Unit],
) -> tuple[list[Spot], list[tuple[int, ...]]]:
    remaining = unbadged(logos, plain_found)
    if not remaining:
        return [], []
    templates = [marks.Template.from_key(g["template"]) for g in remaining]
    clusters = marks.cluster(templates)
    spots: list[Spot] = []
    groups: list[tuple[int, ...]] = []
    cur_id = next_id
    for variant_idx, member_idxs in enumerate(clusters):
        reps = tuple(t.key_text() for t in marks.representatives([templates[i] for i in member_idxs]))
        group_ids: list[int] = []
        for i in member_idxs:
            g = remaining[i]
            tx0, ty0, tx1, ty1 = g["tight"]
            bx0, by0, bx1, by1 = g["box"]
            r0, r1 = canvas.from_page_span(cv, g["page"], ty0, ty1)
            parent = innermost_parent(g["page"], (r0, r1), units)
            spot: Spot = {
                "id": cur_id,
                "kind": "spot",
                "variant": variant_idx,
                "reps": reps,
                "page": g["page"],
                "tight": (tx0, ty0, tx1, ty1),
                "box": (bx0, by0, bx1, by1),
                "rows": (r0, r1),
                "fill": (g["fill"][0], g["fill"][1], g["fill"][2]),
                "ring_frac": g["ring_frac"],
                "template": g["template"],
                "ground": "plain",
                "parent": parent,
            }
            spots.append(spot)
            group_ids.append(cur_id)
            cur_id += 1
        groups.append(tuple(group_ids))
    return spots, groups


class _BadgeScan(NamedTuple):
    cv: canvas.Canvas
    width: int


class _RawBadgeHit(NamedTuple):
    lp: canvas.CanvasPage
    ground: Literal["plain", "art"]
    match: badges.Match
    tpl: decision_store.SearchTemplate


class PageExtrasCollector:
    """Collects badge hits, blankable logos, and tail text features from streamed page images."""

    def __init__(
        self,
        search_templates: Sequence[decision_store.SearchTemplate],
        *,
        modal_width: int | None = None,
        gray_mark_pages: Container[int] | None = None,
        collect_logos: bool = True,
        collect_text_features: bool = True,
    ) -> None:
        """Configure template matching, optional `gray_mark_pages` filter, and logo/text collection flags."""
        self._ordered_tpls = sorted(search_templates, key=lambda t: t.template_id)
        self._cut_indices = {i for i, t in enumerate(self._ordered_tpls) if t.kind == "cut"}
        self._badge_list = [t.badge for t in self._ordered_tpls]
        self._modal_width = modal_width
        self._gray_mark_pages = gray_mark_pages
        self._collect_logos = collect_logos
        self._collect_text_features = collect_text_features
        self._raw_hits: list[_RawBadgeHit] = []
        self.logos: list[marks.Logo] = []
        self.text_features: dict[int, TextFeatures] = {}

    def on_page(self, cv: canvas.Canvas, pos: int, lp: canvas.CanvasPage, im: Image.Image) -> None:
        """Process 1 decoded native page image during segmentation or standalone scanning."""
        if lp["th"] <= 0:
            return
        if self._ordered_tpls:
            width = cv.width if self._modal_width is None else self._modal_width
            rgb = np.asarray(im)
            finds = (
                badges.find(rgb, self._badge_list, width, cut_indices=self._cut_indices)
                if self._cut_indices
                else badges.find(rgb, self._badge_list, width)
            )
            groups: tuple[tuple[Literal["plain", "art"], Sequence[badges.Match]], ...] = (
                ("plain", finds.matches),
                ("art", finds.skipped),
            )
            for ground, matches in groups:
                for m in matches:
                    self._raw_hits.append(_RawBadgeHit(lp, ground, m, self._ordered_tpls[m.badge]))
        if cv.split is None:
            if self._collect_logos and (self._gray_mark_pages is None or lp["page"] in self._gray_mark_pages):
                logo = marks.measure_logo(lp["page"], im)
                if logo is not None and marks.blankable(logo["ring_frac"]):
                    self.logos.append(logo)
            if (
                self._collect_text_features
                and cv.layout == "pages"
                and (pos in cv.end_zones.last_pages or pos >= len(cv.pages) - strip.END_TAIL)
            ):
                self.text_features[lp["page"]] = text_features(im)

    def finish(
        self,
        cv: canvas.Canvas,
        units: Sequence[segment.Unit],
        *,
        next_id: int | None = None,
        cached_logos: Sequence[marks.Logo] | None = None,
        cached_text_features: Mapping[int, TextFeatures] | None = None,
    ) -> PageScanExtras:
        """Project accumulated badge hits and logos onto `units`, assigning overlay IDs from `next_id`."""
        cur_id = (max((u["id"] for u in units), default=-1) + 1) if next_id is None else next_id
        width = cv.width if self._modal_width is None else self._modal_width
        badge_scan = _BadgeScan(cv, width)
        placements: list[Placement] = []
        plain_found: list[badges.Found] = []
        for hit in self._raw_hits:
            p = _make_placement(cur_id, badge_scan, hit.lp, hit.match, hit.tpl)
            if hit.tpl.kind != "cut":
                p["ground"] = hit.ground
            p["parent"] = innermost_parent(hit.lp["page"], p["rows"], units)
            placements.append(p)
            if hit.ground == "plain" or hit.tpl.kind == "cut":
                plain_found.append(badges.as_found(hit.tpl.template_id, hit.lp["page"], hit.match))
            cur_id += 1
        use_logos: Sequence[marks.Logo] = self.logos if cached_logos is None else cached_logos
        use_text = self.text_features if cached_text_features is None else dict(cached_text_features)
        spots, spot_groups = _build_spots(cv, use_logos, plain_found, cur_id, units)
        return PageScanExtras(tuple(placements), tuple(spots), tuple(spot_groups), use_text)


class ScanExtrasOptions(NamedTuple):
    """Optional overrides and cached scan outputs for `scan_page_extras`."""

    next_id: int | None = None
    modal_width: int | None = None
    cached_logos: Sequence[marks.Logo] | None = None
    cached_text_features: Mapping[int, TextFeatures] | None = None


def scan_page_extras(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    search_templates: Sequence[decision_store.SearchTemplate],
    options: ScanExtrasOptions | None = None,
) -> PageScanExtras:
    """Decode each page once to find placements, unbadged spots (when unsplit), and last-zone text features."""
    opts = options or ScanExtrasOptions()
    collector = PageExtrasCollector(
        search_templates,
        modal_width=opts.modal_width,
        collect_logos=opts.cached_logos is None,
        collect_text_features=opts.cached_text_features is None,
    )
    use_cached = opts.cached_logos is not None and opts.cached_text_features is not None
    need_decode = bool(search_templates) or (cv.split is None and not use_cached)
    if need_decode:
        for pos, lp in enumerate(cv.pages):
            if lp["th"] <= 0:
                continue
            collector.on_page(cv, pos, lp, strip.open_page(lp["path"]))
    return collector.finish(
        cv,
        units,
        next_id=opts.next_id,
        cached_logos=opts.cached_logos,
        cached_text_features=opts.cached_text_features,
    )


def _child_blocks_by_leaf(units: Sequence[segment.Unit]) -> dict[int, list[segment.Unit]]:
    """Derive `{leaf_id: [child_block, ...]}` from `u['parent']` (single source of truth)."""
    leaf_ids = {u["id"] for u in units if u["kind"] == "leaf"}
    out: dict[int, list[segment.Unit]] = {}
    for u in units:
        if u["kind"] == "block" and u["parent"] in leaf_ids:
            out.setdefault(u["parent"], []).append(u)
    return out


def find_margined_leaves(units: Sequence[segment.Unit]) -> dict[int, int]:
    """Return `{leaf_id: sole_block_id}` for 1-block margined leaves with `page_end is None`."""
    leaf_rows = {u["id"]: u["rows"] for u in units if u["kind"] == "leaf"}
    active_blocks = [u for u in units if u["kind"] == "block"]
    children = _child_blocks_by_leaf(units)
    out: dict[int, int] = {}
    for leaf_id, blocks in children.items():
        if len(blocks) != 1 or blocks[0]["page_end"] is not None:
            continue
        sole_id = blocks[0]["id"]
        l0, l1 = leaf_rows[leaf_id]
        if any(u["id"] != sole_id and u["rows"][1] > l0 and l1 > u["rows"][0] for u in active_blocks):
            continue
        out[leaf_id] = sole_id
    return out


def _match_to_judgement(m: decision_store.DecisionMatch) -> Judgement:
    return Judgement(
        nature=m.row.nature,
        determiner=m.row.determiner,
        decision_id=None if m.matched_by == "agreement" else m.row.id,
        key_kind=m.key_kind,
        matched_by=m.matched_by,
        agreeing=m.row.agreeing,
    )


def _lookup_spots(
    extras: PageScanExtras,
    decisions: decision_store.Decisions,
    judgements: dict[int, Judgement],
) -> None:
    """Resolve unbadged spot variants via own-series `spot` decisions (content wins, then junk)."""
    spot_by_id = {s["id"]: s for s in extras.spots}
    for group in extras.spot_groups:
        if not group:
            continue
        reps = spot_by_id[group[0]]["reps"]
        hits: list[decision_store.DecisionMatch] = []
        for rep_key in reps:
            m = decisions.decide_unit("spot", spot=marks.Template.from_key(rep_key))
            if m is not None:
                hits.append(m)
        if not hits:
            continue
        keeps = [h for h in hits if h.row.nature == "content"]
        chosen = keeps[0] if keeps else next((h for h in hits if h.row.nature == "junk"), hits[0])
        j = _match_to_judgement(chosen)
        for sid in group:
            judgements[sid] = j


def _propagate_leaf_members(
    units: Sequence[segment.Unit],
    judgements: dict[int, Judgement],
) -> None:
    """Propagate judgements between leaves and their direct block members (the module docstring's rules)."""
    children = _child_blocks_by_leaf(units)
    for u in units:
        if u["kind"] != "leaf":
            continue
        leaf_j = judgements.get(u["id"])
        if leaf_j is None or leaf_j.nature == "contains junk":
            continue
        member_blocks = children.get(u["id"], [])
        if not member_blocks:
            continue
        if leaf_j.nature == "junk":
            has_content_child = any(
                (cj := judgements.get(b["id"])) is not None
                and cj.nature in ("content", "contains junk")
                and (
                    (cj.matched_by == "own" and (cj.determiner != "ml" or leaf_j.determiner == "ml"))
                    or leaf_j.matched_by == "agreement"
                    or leaf_j.determiner == "ml"
                )
                for b in member_blocks
            )
            if has_content_child:
                judgements[u["id"]] = leaf_j._replace(nature="contains junk", note="member content")
        for b in member_blocks:
            child_j = judgements.get(b["id"])
            own_takes = (
                leaf_j.matched_by == "own"
                and leaf_j.determiner != "ml"
                and (child_j is None or child_j.matched_by == "agreement" or child_j.determiner == "ml")
            )
            fallback_takes = (
                (leaf_j.matched_by == "agreement" or leaf_j.determiner == "ml")
                and leaf_j.nature == "junk"
                and child_j is None
            )
            if own_takes or fallback_takes:
                judgements[b["id"]] = leaf_j._replace(from_parent=u["id"])


def unit_kind(u: segment.Unit) -> str:
    """Return the `decision_store.decide_unit` kind for a base unit (`leaf`, `page_end`, or `block`)."""
    return "leaf" if u["kind"] == "leaf" else ("page_end" if u["page_end"] is not None else "block")


def lookup_units(
    units: Sequence[segment.Unit],
    extras: PageScanExtras,
    decisions: decision_store.Decisions,
    *,
    wordings: Mapping[int, tuple[str, int]] | None = None,
) -> dict[int, Judgement]:
    """Run direct lookups for leaves, blocks, placements, and spots, then propagate between leaves and members."""
    judgements: dict[int, Judgement] = {}
    search_by_id = {t.decision.id: t for t in decisions.search_templates().values()}

    for u in units:
        ukind = unit_kind(u)
        sig = images.sig_from_str(u["signature"])
        w_pair = wordings.get(u["id"]) if wordings is not None else None
        wording, unit_height = w_pair if w_pair is not None else (None, None)
        m = decisions.decide_unit(ukind, sig=sig, wording=wording, unit_height=unit_height)
        if m is not None:
            judgements[u["id"]] = _match_to_judgement(m)

    for p in extras.placements:
        tpl = search_by_id[p["decision_id"]]
        judgements[p["id"]] = Judgement(
            nature="junk",
            determiner=tpl.decision.determiner,
            decision_id=p["decision_id"],
            key_kind="template",
            matched_by="own",
        )

    _lookup_spots(extras, decisions, judgements)
    _propagate_leaf_members(units, judgements)
    for leaf_id, block_id in find_margined_leaves(units).items():
        block_j = judgements.get(block_id)
        if leaf_id not in judgements and block_j is not None and block_j.nature == "content":
            judgements[leaf_id] = block_j
    return judgements


def build_hierarchy(
    units: Sequence[segment.Unit],
    extras: PageScanExtras,
) -> tuple[dict[int, int | None], dict[int, list[int]]]:
    """Build `(parent_of, members_of)` maps across units, placements, and spots."""
    parent_of: dict[int, int | None] = {}
    members_of: dict[int, list[int]] = {}
    for u in units:
        parent_of[u["id"]] = u["parent"]
        if u["parent"] is not None:
            members_of.setdefault(u["parent"], []).append(u["id"])
    for p in extras.placements:
        parent_of[p["id"]] = p["parent"]
        if p["parent"] is not None:
            members_of.setdefault(p["parent"], []).append(p["id"])
    for s in extras.spots:
        parent_of[s["id"]] = s["parent"]
        if s["parent"] is not None:
            members_of.setdefault(s["parent"], []).append(s["id"])
    return parent_of, members_of


def compute_repeating_and_credit_start(
    units: Sequence[segment.Unit],
    judgements: Mapping[int, Judgement],
    *,
    known_repeating: Iterable[scan_store.Sighting] = (),
) -> RepeatingResult:
    """Compute repeating watermark keys and last-zone `credit_start`.

    Strictly considers `ground == 'own'` `junk` units (`block`/`leaf` only, never overlays):
    - Excludes `agreement`, `ml`, and `rule` from persisted `repeating_key` rows only.
    - Excludes `page_end == 'top'` from `credit_start` (so top banners on `pages` never anchor tail credits).
    """
    known_sigs = [
        sig
        for s in known_repeating
        if s.key_kind == "signature" and not images.unsignable(sig := images.sig_from_str(s.key_value))
    ]
    body_sigs = [
        sig
        for u in units
        if u["ground"] == "own"
        and u["zone"] == "body"
        and u["kind"] == "block"
        and not images.unsignable(sig := images.sig_from_str(u["signature"]))
    ]
    last_junk = [
        u
        for u in units
        if u["ground"] == "own"
        and u["zone"] == "last"
        and (j := judgements.get(u["id"])) is not None
        and j.nature == "junk"
    ]
    last_junk_ids = {u["id"] for u in last_junk}

    def _same_decision_as_parent(u: segment.Unit, j: Judgement) -> bool:
        parent_id = u["parent"]
        if parent_id is None or parent_id not in last_junk_ids:
            return False
        pj = judgements.get(parent_id)
        return pj is not None and pj.decision_id == j.decision_id

    # Collapse inherited children and a margined leaf + sole block matching the SAME decision_id directly
    # (never collapse a child matching a different repeating decision inside a junk leaf), and exclude ml decisions.
    dec_counts = Counter(
        j.decision_id
        for u in last_junk
        if (j := judgements.get(u["id"])) is not None
        and j.decision_id is not None
        and j.from_parent is None
        and j.determiner != "ml"
        and not _same_decision_as_parent(u, j)
    )

    watermark_ids: set[int] = set()
    repeating: dict[tuple[str, str], scan_store.Sighting] = {}
    credit_rows: list[int] = []

    for u in last_junk:
        j = judgements[u["id"]]
        sig = images.sig_from_str(u["signature"])
        is_wm = (
            (
                j.decision_id is not None
                and j.from_parent is None
                and j.determiner != "ml"
                and not _same_decision_as_parent(u, j)
                and dec_counts[j.decision_id] >= REPEAT_LAST_MIN
            )
            or any(images.matches(b, sig) for b in body_sigs)
            or any(images.matches(k, sig) for k in known_sigs)
        )
        if is_wm:
            watermark_ids.add(u["id"])
            if j.determiner not in ("agreement", "ml", "rule") and not images.unsignable(sig):
                pair = ("signature", u["signature"])
                repeating[pair] = scan_store.Sighting(*pair)
    # If a margined leaf's sole block is a watermark (e.g. matches a body block), mark the leaf too so its
    # margin-inclusive rows[0] cannot anchor credit_start (without adding the leaf's sig to repeating_keys).
    for leaf_id, block_id in find_margined_leaves(units).items():
        if block_id in watermark_ids and leaf_id in last_junk_ids:
            watermark_ids.add(leaf_id)
    for u in last_junk:
        j = judgements[u["id"]]
        if (
            u["id"] in watermark_ids
            or j.from_parent in watermark_ids
            or u["parent"] in watermark_ids
            or u["page_end"] == "top"
        ):
            continue
        credit_rows.append(u["rows"][0])

    credit_start = min(credit_rows) if credit_rows else None
    return RepeatingResult(tuple(repeating.values()), credit_start, frozenset(watermark_ids))


def run(
    cv: canvas.Canvas,
    units: Sequence[segment.Unit],
    decisions: decision_store.Decisions,
    opts: RunOptions | None = None,
) -> LookupResult:
    """Execute the full lookup pass (overlay scan, margined leaves, propagation, repeating/credit_start)."""
    known_repeating, wordings, modal_width = opts or RunOptions()
    search_tpls = list(decisions.search_templates().values())
    extras = scan_page_extras(cv, units, search_tpls, ScanExtrasOptions(modal_width=modal_width))
    judgements = lookup_units(units, extras, decisions, wordings=wordings)
    margined = find_margined_leaves(units)
    parent_of, members_of = build_hierarchy(units, extras)
    repeating = compute_repeating_and_credit_start(units, judgements, known_repeating=known_repeating)
    return LookupResult(judgements, margined, parent_of, members_of, extras, repeating)
