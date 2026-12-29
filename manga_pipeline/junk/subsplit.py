"""Proposal-time splitting of junk glued to art (SPEC "Junk decisions", Questions & proposals).

When deterministic rounds converge with undecided end-zone proposals still open (or, on `pages` layout, prefilter-
passing end-zone units; on both layouts, unresolved `contains junk` units), `find_subsplit` checks whether a strong
horizontal edge seam (`gutter`, `break+border`, or on `pages` pure `border` >= `MIN_PURE_BORDER_SCORE` or on stitched
`pages` chapters `lone_junction`) isolates a re-proposable junk signal strictly on the outer side of the seam (with no
straddling OCR line, no junk signal in the remainder edge band, no Korean staff credit over the banner, and the banner
remaining outside `zone == "body"`; on `strip`, both sides must remain outside `zone == "body"`).

`carve` parts 1 `strip` block at every hard edge in it, in any zone, and tells which parts are junk.
"""

import re
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Literal, NamedTuple

import numpy as np
from PIL import Image

from manga_pipeline import strip
from manga_pipeline.junk import (
    auto_rules,
    canvas,
    decision_store,
    edges,
    keys,
    ocr,
    propose,
    seams,
    staff_credits,
)

KNOWN_HEIGHT_RATIO = 1.3  # unit must be >= 1.3x a stored junk wording's height to trigger height-mismatch split
KNOWN_BANNER_TOLERANCE = 0.25  # banner height within +-25% of stored junk wording height
MIN_UNIT_PX = 200  # px at ocr.WIDTH (1000): smaller units are never sub-split
MIN_BANNER_PX = 30  # px at ocr.WIDTH: minimum isolated banner height
MAX_BANNER_PX = 1200  # px at ocr.WIDTH: maximum isolated banner height on `strip`
MIN_REMAINDER_PX = 80  # px at ocr.WIDTH: minimum remainder height
MAX_BANNER_SHARE = 0.65  # banner may take at most 65% of the scanned unit's height on `strip`
EDGE_OCR_PX = 1400  # px at ocr.WIDTH: edge-band height read by primary OCR line detector on `strip`
PAGES_MAX_BANNER_PX = 1600  # px at ocr.WIDTH: maximum isolated banner height on `pages`
PAGES_MAX_BANNER_SHARE = 0.88  # banner may take at most 88% of the scanned unit's height on `pages`
PAGES_EDGE_OCR_PX = 1800  # px at ocr.WIDTH: edge-band height read by primary OCR line detector on `pages`
PAGES_PURE_BANNER_MAX_PX = 250  # px at ocr.WIDTH: max stamp-only banner height on `pages`
MIN_PURE_BORDER_SCORE = 0.60  # minimum `edges` border score accepted as a pure `border` seam on `pages`
PLAIN_REMAINDER_MAX = 0.94  # reject textless remainders at or above this plain fraction on `pages`
STRADDLE_PAD_PX = 2  # px tolerance on a line straddling the seam row
MAX_COMPACT_STAMP_CHARS = 70  # max normalized length of a 1- or 2-line compact watermark stamp
STAMP_LINE_GAP_MIN = -4  # px: min vertical gap between prefix line bottom and stamp line top
STAMP_LINE_GAP_RATIO = 1.2  # max vertical gap as a multiple of max line height
DEDUP_OVERLAP_RATIO = 0.5  # vertical overlap ratio to treat equal normalized lines as tile duplicates
MIN_CARVE_GAP_PX = 30  # px at ocr.WIDTH: of 2 carve edges closer than this only 1 is used
BREAK_BORDER_REACH = 3  # px: max distance to merge a non-gutter break and border inside subsplit
SPLIT_TLD_MAX_GAP_PX = 40  # px: max vertical gap between a line and its standalone .<tld> continuation
BRIDGE_INNER_MAX_PX = 400  # px at ocr.WIDTH: max plain positive-evidence part bridged between 2 junk parts
BRIDGE_EDGE_MAX_PX = 250  # px at ocr.WIDTH: max plain positive-evidence part bridged next to a junk part

# Single-word keywords that frequently occur in story dialogue (a keyword census: 30/64 strip/content hits).
DIALOGUE_KEYWORDS: frozenset[str] = frozenset(
    ocr.normalize(k) for k in ("clean*", "recruit*", "translat*", "typeset*", "upload*")
)

# Official author socials, email providers, and crisis helplines excluded from URL-token pre-filter/remainder checks.
SAFE_URL_DOMAINS: frozenset[str] = frozenset(
    {
        "twitter.com",
        "x.com",
        "instagram.com",
        "pixiv.net",
        "youtube.com",
        "youtu.be",
        "facebook.com",
        "tiktok.com",
        "twitch.tv",
        "weibo.com",
        "naver.com",
        "kakao.com",
        "line.me",
        "gmail.com",
        "yahoo.com",
        "hotmail.com",
        "outlook.com",
        "proton.me",
        "988lifeline.org",
        "crisistextline.org",
        "suicidepreventionlifeline.org",
        "samaritans.org",
        "befrienders.org",
    }
)

_DISCORD_HOSTS: tuple[str, ...] = ("discord.com", "discord.gg", "discordapp.com", "discordapp.net", "dsc.gg")
_STAMP_PREFIX_ONLY_RE = re.compile(
    r"^[\W_]*(?:please\s+)?(?:you\s+can\s+)?read"
    r"(?:\s+(?:this\s+series|the\s+chapter))?(?:\s+(?:early|only))?(?:\s+(?:on|at))?:?[\W_]*$",
    re.IGNORECASE,
)
_STAMP_1LINE_RE = re.compile(
    rf"^(?:[\W_]*(?:please\s+)?(?:you\s+can\s+)?(?:read\s+(?:this\s+series\s+|the\s+chapter\s+)?"
    rf"(?:early\s+|only\s+)?(?:on|at):?\s*)?"
    rf"(?:https?://)?(?:www\.)?[a-z0-9-]{{2,}}\.{propose.STAMP_TLDS}(?:/\S*)?[\W_]*|"
    rf"[\W_]*(?:please\s+)?(?:read\s+(?:only\s+)?(?:on|at):?\s*)?[a-z0-9-]+\s+scans[\W_]*|"
    rf"[\W_]*(?:on|at)\s+[a-z0-9-]+\s+scans[\W_]*|"
    rf"[\W_]*[a-z0-9-]+scans[\W_]*)$",
    re.IGNORECASE,
)
_STAMP_TARGET_DOMAIN_RE = re.compile(
    rf"(?<![a-z0-9-@])(?:https?://)?(?:www\.)?([a-z0-9-]{{2,}}\.{propose.STAMP_TLDS})(?![a-z0-9-])",
    re.IGNORECASE,
)
_STAMP_TARGET_SCANS_RE = re.compile(r"\b[a-z0-9-]+(?:\s+scans|scans)\b", re.IGNORECASE)
_STANDALONE_TLD_RE = re.compile(rf"(?i)^\.{propose.STAMP_TLDS}$")

type RemainderKind = Literal["clean", "stamped", "dirty"]

type OcrLinesFn = Callable[[Image.Image], list[ocr.Line]]
type StaffCreditsFn = Callable[
    [canvas.Canvas, Sequence[tuple[int, int]], dict[str, Image.Image]],
    list[staff_credits.CreditRun],
]


class SubsplitCandidate(NamedTuple):
    """1 verified edge split separating a re-proposable junk banner from a remainder."""

    split_row: int
    side: Literal["top", "bottom"]
    banner_rows: tuple[int, int]
    reason: str
    seam_kind: str
    remainder_rows: tuple[int, int]
    remainder_clean: bool
    remainder_kind: RemainderKind = "clean"
    remainder_in_band: bool = False


class _BannerSlice(NamedTuple):
    rows: tuple[int, int]
    text: str
    non_stamps: Sequence[ocr.Line]
    nh: int


class Carving(NamedTuple):
    """Where 1 block is split, and the rows of its junk pieces, each reaching to the middle of the gutters around it."""

    cuts: tuple[int, ...]
    junk_rows: tuple[tuple[int, int], ...]


class SubsplitContext(NamedTuple):
    """Shared canvas, decision, OCR, and guard inputs passed to `find_subsplit`, `carve` and `classify_remainder`."""

    cv: canvas.Canvas
    canvas_seams: seams.CanvasSeams
    decisions: decision_store.Decisions
    words: ocr.WordLists
    domains: Sequence[str]
    ocr_lines_fn: OcrLinesFn
    staff_credits_fn: StaffCreditsFn | None
    render_cache: dict[str, Image.Image]


class _SeamCandidate(NamedTuple):
    side: Literal["top", "bottom"]
    split_row: int
    banner_rows: tuple[int, int]
    rem_rows: tuple[int, int]
    seam_span: tuple[int, int]
    banner_nh: int
    seam_kind: str
    tier: int
    secondary_a: int
    secondary_b: float


def _layout_caps(layout: str) -> tuple[int, float, int]:
    if layout == "pages":
        return PAGES_MAX_BANNER_PX, PAGES_MAX_BANNER_SHARE, PAGES_EDGE_OCR_PX
    return MAX_BANNER_PX, MAX_BANNER_SHARE, EDGE_OCR_PX


def strong_non_dialogue_keywords(text: str, words: ocr.WordLists) -> list[str]:
    """Return strong, non-weak, non-paired, non-dialogue keyword hits in `text` (respecting `words['suppress']`)."""
    hits = ocr.text_hits(text, ocr.MAX_WEAK_PX + 1, words)
    excluded = {ocr.normalize(p) for p in words["paired"]} | DIALOGUE_KEYWORDS
    return [h for h in hits if ocr.normalize(h) not in excluded]


def has_non_safe_url(text: str) -> bool:
    """Return True if `text` contains a non-email `auto_rules.DOMAIN_TOKEN` outside `SAFE_URL_DOMAINS`."""
    norm = ocr.normalize(text)
    for m in auto_rules.DOMAIN_TOKEN.finditer(norm):
        if m.start() > 0 and norm[m.start() - 1] == "@":
            continue
        host = m.group(0).split("/", 1)[0]
        if not any(host == d or host.endswith("." + d) for d in SAFE_URL_DOMAINS):
            return True
    return False


def _has_url_or_scans(text: str, words: ocr.WordLists) -> bool:
    return has_non_safe_url(text) or any(
        ocr.normalize(h) == "*scans" for h in ocr.text_hits(text, ocr.MAX_WEAK_PX, words)
    )


def _non_tld_non_dialogue_hits(
    text: str,
    words: ocr.WordLists,
    *,
    allow_paired: bool = True,
) -> list[str]:
    excluded = set(DIALOGUE_KEYWORDS)
    if not allow_paired:
        excluded |= {ocr.normalize(p) for p in words["paired"]}
    hits = ocr.text_hits(text, ocr.MAX_WEAK_PX, words)
    return [h for h in hits if not (nh := ocr.normalize(h)).startswith(".") and nh not in excluded]


def _has_weak_non_dialogue_hit(text: str, words: ocr.WordLists) -> bool:
    weak_set = {ocr.normalize(w) for w in words["weak"] if not ocr.normalize(w).startswith(".")}
    if not weak_set:
        return False
    hits = ocr.text_hits(text, ocr.MAX_WEAK_PX, words)
    return any((nh := ocr.normalize(h)) in weak_set and nh not in DIALOGUE_KEYWORDS for h in hits)


def _is_excluded_stamp_host(host: str) -> bool:
    low = host.lower()
    if any(low == d or low.endswith("." + d) for d in SAFE_URL_DOMAINS):
        return True
    if any(low == d or low.endswith("." + d) for d in _DISCORD_HOSTS):
        return True
    return low.startswith(("discord.", "dsc."))


def _has_stamp_target(norm: str) -> bool:
    if any(not _is_excluded_stamp_host(m.group(1)) for m in _STAMP_TARGET_DOMAIN_RE.finditer(norm)):
        return True
    return bool(_STAMP_TARGET_SCANS_RE.search(norm)) and "discord" not in norm


def _is_compact_stamp_1line(norm: str) -> bool:
    if not norm or len(norm) > MAX_COMPACT_STAMP_CHARS:
        return False
    if "discord" in norm or "dsc.gg" in norm:
        return False
    return bool(_STAMP_1LINE_RE.match(norm)) and _has_stamp_target(norm)


def _dedup_lines(lines: Sequence[ocr.Line]) -> list[ocr.Line]:
    kept: list[ocr.Line] = []
    kept_norms: list[str] = []
    for line in lines:
        ltop, lbot, txt = line
        norm = ocr.normalize(txt)
        if not norm:
            continue
        is_dup = False
        for (ktop, kbot, _), knorm in zip(kept, kept_norms, strict=True):
            if knorm != norm:
                continue
            ov = min(lbot, kbot) - max(ltop, ktop)
            min_h = max(1, min(lbot - ltop, kbot - ktop))
            if ov > DEDUP_OVERLAP_RATIO * min_h:
                is_dup = True
                break
        if not is_dup:
            kept.append(line)
            kept_norms.append(norm)
    return kept


def _stamp_targets(deduped: Sequence[ocr.Line], norms: Sequence[str]) -> list[tuple[tuple[int, ...], str, int, int]]:
    """Build single-line and split-TLD virtual targets before prefix pairing."""
    n = len(deduped)
    paired_tld: dict[int, int] = {}
    for k in range(n - 1):
        if not norms[k] or _STAMP_PREFIX_ONLY_RE.match(norms[k]) or not _STANDALONE_TLD_RE.match(norms[k + 1]):
            continue
        gap = deduped[k + 1][0] - deduped[k][1]
        if STAMP_LINE_GAP_MIN <= gap <= SPLIT_TLD_MAX_GAP_PX:
            paired_tld[k] = k + 1
    used_as_tld = set(paired_tld.values())
    targets: list[tuple[tuple[int, ...], str, int, int]] = []
    for k in range(n):
        if k in used_as_tld:
            continue
        if k in paired_tld:
            t2 = paired_tld[k]
            targets.append(((k, t2), f"{norms[k]}{norms[t2]}", deduped[k][0], deduped[t2][1]))
        else:
            targets.append(((k,), norms[k], deduped[k][0], deduped[k][1]))
    return targets


def _pair_prefix_targets(
    deduped: Sequence[ocr.Line],
    norms: Sequence[str],
    targets: Sequence[tuple[tuple[int, ...], str, int, int]],
) -> list[bool]:
    is_stamp = [False] * len(deduped)
    for i, norm in enumerate(norms):
        if is_stamp[i] or not _STAMP_PREFIX_ONLY_RE.match(norm):
            continue
        itop, ibot, _ = deduped[i]
        best_idxs: tuple[int, ...] | None = None
        best_gap = float("inf")
        for idxs, tnorm, ttop, tbot in targets:
            if i in idxs or any(is_stamp[idx] for idx in idxs) or not _has_stamp_target(tnorm):
                continue
            gap = ttop - ibot
            max_h = max(1, ibot - itop, tbot - ttop)
            if not (STAMP_LINE_GAP_MIN <= gap <= max_h * STAMP_LINE_GAP_RATIO):
                continue
            if _is_compact_stamp_1line(f"{norm} {tnorm}") and abs(gap) < best_gap:
                best_gap = abs(gap)
                best_idxs = idxs
        if best_idxs is not None:
            is_stamp[i] = True
            for idx in best_idxs:
                is_stamp[idx] = True
    return is_stamp


def split_compact_stamps(lines: Sequence[ocr.Line]) -> tuple[list[ocr.Line], list[ocr.Line]]:
    """Deduplicate tile-overlap lines and split compact 1- to 3-line corner watermarks from non-stamp lines."""
    deduped = _dedup_lines(lines)
    norms = [ocr.normalize(txt) for _, _, txt in deduped]
    targets = _stamp_targets(deduped, norms)
    # Pair any prefix line with the closest unused target (including split-TLD pairs) inside the vertical gap window.
    is_stamp = _pair_prefix_targets(deduped, norms, targets)

    for idxs, tnorm, _, _ in targets:
        if all(not is_stamp[idx] for idx in idxs) and _is_compact_stamp_1line(tnorm):
            for idx in idxs:
                is_stamp[idx] = True

    stamps = [deduped[k] for k in range(len(deduped)) if is_stamp[k]]
    non_stamps = [deduped[k] for k in range(len(deduped)) if not is_stamp[k]]
    return stamps, non_stamps


def _has_extra_prefilter_signal(ctx: SubsplitContext, text: str) -> bool:
    joined = propose.join_split_tlds(text)
    if has_non_safe_url(joined) or propose.has_promo_phrase(joined):
        return True
    return _has_url_or_scans(joined, ctx.words) and _has_paired_in_text(joined, ctx.words)


def _passes_carve_prefilter(
    ctx: SubsplitContext,
    unit_nh: int,
    ev: propose.UnitEvidence | None,
) -> bool:
    if ev is not None and ocr.is_suppressed(ev.ocr_text, ctx.words):
        return False
    return passes_prefilter(ctx, unit_nh, ev)[0] or (ev is not None and _has_extra_prefilter_signal(ctx, ev.ocr_text))


def passes_prefilter(
    ctx: SubsplitContext,
    unit_nh: int,
    ev: propose.UnitEvidence | None,
) -> tuple[bool, int | None]:
    """Return `(qualifies, known_junk_height)` for whether `ev` warrants edge-seam inspection."""
    if unit_nh < MIN_UNIT_PX or ev is None or not ev.ocr_text or ocr.is_suppressed(ev.ocr_text, ctx.words):
        return False, None
    known_h = ctx.decisions.known_junk_wording_height(ev.wording) if ev.wording is not None else None
    if known_h is not None and unit_nh >= known_h * KNOWN_HEIGHT_RATIO:
        return True, known_h
    if (
        strong_non_dialogue_keywords(ev.ocr_text, ctx.words)
        or ev.domain_hit
        or ev.qr_junk
        or has_non_safe_url(ev.ocr_text)
    ):
        return True, known_h
    if ctx.cv.layout == "pages" and (
        _has_weak_non_dialogue_hit(ev.ocr_text, ctx.words) or _has_extra_prefilter_signal(ctx, ev.ocr_text)
    ):
        return True, known_h
    return False, known_h


def _merge_near_break_borders(raw_seams: Sequence[seams.Seam]) -> list[seams.Seam]:
    """Merge non-gutter break and border seams within `+-BREAK_BORDER_REACH` px into `break+border`."""
    gutters = [(s["start"], s["end"]) for s in raw_seams if "gutter" in s["kinds"]]
    breaks = [
        (i, s)
        for i, s in enumerate(raw_seams)
        if "break" in s["kinds"]
        and "border" not in s["kinds"]
        and "gutter" not in s["kinds"]
        and not any(gs <= s["row"] <= ge for gs, ge in gutters)
    ]
    borders = [
        (i, s)
        for i, s in enumerate(raw_seams)
        if "border" in s["kinds"]
        and "break" not in s["kinds"]
        and "gutter" not in s["kinds"]
        and not any(gs <= s["row"] <= ge for gs, ge in gutters)
    ]
    pairs = sorted(
        (
            (abs(b["row"] - bd["row"]), bi, bdi, b, bd)
            for bi, b in breaks
            for bdi, bd in borders
            if abs(b["row"] - bd["row"]) <= BREAK_BORDER_REACH
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )
    used: set[int] = set()
    merged: dict[int, seams.Seam] = {}
    for _, bi, bdi, b, bd in pairs:
        if bi in used or bdi in used:
            continue
        used.add(bi)
        used.add(bdi)
        merged[bdi] = {
            "row": bd["row"],
            "start": bd["start"],
            "end": bd["end"],
            "kinds": ("break", "border"),
            "score": b["score"],
        }
    return [merged.get(i, s) for i, s in enumerate(raw_seams) if i in merged or i not in used]


def _seam_kind(cv: canvas.Canvas, kinds: tuple[seams.SeamKind, ...], score: float) -> str | None:
    if "gutter" in kinds:
        return "gutter"
    if "break" in kinds and "border" in kinds:
        return "break+border"
    if cv.layout == "pages" and "border" in kinds and score >= MIN_PURE_BORDER_SCORE:
        return "border"
    if cv.layout == "pages" and cv.split is not None and "lone_junction" in kinds:
        return "lone_junction"
    return None


def _seam_to_candidate(
    cv: canvas.Canvas,
    scan_rows: tuple[int, int],
    seam: seams.Seam,
    side: Literal["top", "bottom"],
) -> _SeamCandidate | None:
    seam_kind = _seam_kind(cv, seam["kinds"], seam["score"])
    if seam_kind is None:
        return None
    u0, u1 = scan_rows
    unit_h = u1 - u0
    if seam_kind == "gutter":
        split_row = (seam["start"] + seam["end"]) // 2
        seam_span = (seam["start"], seam["end"])
        banner_rows = (u0, seam["start"]) if side == "top" else (seam["end"], u1)
        rem_rows = (seam["end"], u1) if side == "top" else (u0, seam["start"])
    else:
        split_row = seam["row"]
        seam_span = (split_row, split_row)
        banner_rows = (u0, split_row) if side == "top" else (split_row, u1)
        rem_rows = (split_row, u1) if side == "top" else (u0, split_row)
    b_h = banner_rows[1] - banner_rows[0]
    r_h = rem_rows[1] - rem_rows[0]
    if b_h <= 0 or r_h <= 0:
        return None
    max_banner_px, max_banner_share, _ = _layout_caps(cv.layout)
    banner_nh = propose.norm_height(b_h, cv.width)
    rem_nh = propose.norm_height(r_h, cv.width)
    if not (MIN_BANNER_PX <= banner_nh <= max_banner_px):
        return None
    if rem_nh < MIN_REMAINDER_PX or b_h / unit_h > max_banner_share:
        return None
    if canvas.zone_of(cv, *banner_rows) == "body" or (cv.layout != "pages" and canvas.zone_of(cv, *rem_rows) == "body"):
        return None
    rk = (0, 0, 0.0) if seam_kind == "lone_junction" else seams.strength(seam)
    return _SeamCandidate(side, split_row, banner_rows, rem_rows, seam_span, banner_nh, seam_kind, rk[0], rk[1], rk[2])


def _edge_seams(ctx: SubsplitContext, scan_rows: tuple[int, int]) -> list[_SeamCandidate]:
    u0, u1 = scan_rows
    unit_h = u1 - u0
    max_banner_px, max_banner_share, _ = _layout_caps(ctx.cv.layout)
    max_banner_rows = min(round(max_banner_px * ctx.cv.width / ocr.WIDTH), int(unit_h * max_banner_share))
    pad = max(ctx.canvas_seams.void_min, 2 * strip.SEAM_ROWS, edges.SEP + 1)
    top_end = min(u1, u0 + max_banner_rows + pad)
    bot_start = max(u0, u1 - max_banner_rows - pad)
    if top_end >= bot_start:
        shared = seams.interior_seams(ctx.cv, u0, u1, canvas_seams=ctx.canvas_seams, cache=ctx.render_cache)
        if ctx.cv.layout == "pages":
            shared = _merge_near_break_borders(shared)
        top_seams = shared
        bot_seams = shared
    else:
        top_seams = seams.interior_seams(ctx.cv, u0, top_end, canvas_seams=ctx.canvas_seams, cache=ctx.render_cache)
        bot_seams = seams.interior_seams(ctx.cv, bot_start, u1, canvas_seams=ctx.canvas_seams, cache=ctx.render_cache)
        if ctx.cv.layout == "pages":
            top_seams = _merge_near_break_borders(top_seams)
            bot_seams = _merge_near_break_borders(bot_seams)

    out: list[_SeamCandidate] = []
    seen: set[tuple[str, int]] = set()
    for side, found in (("top", top_seams), ("bottom", bot_seams)):
        lit_side: Literal["top", "bottom"] = "top" if side == "top" else "bottom"
        gutter_spans = [(s["start"], s["end"]) for s in found if "gutter" in s["kinds"]]
        for s in found:
            if "gutter" not in s["kinds"] and any(
                (gs < s["row"] < ge if ctx.cv.layout == "pages" else gs <= s["row"] <= ge) for gs, ge in gutter_spans
            ):
                continue
            cand = _seam_to_candidate(ctx.cv, scan_rows, s, lit_side)
            if cand is None or (cand.side, cand.split_row) in seen:
                continue
            seen.add((cand.side, cand.split_row))
            out.append(cand)
    return out


def _read_band(ctx: SubsplitContext, lo: int, hi: int) -> list[ocr.Line]:
    im = canvas.render_rows(ctx.cv, lo, hi, ctx.render_cache)
    return [(lo + a, lo + b, txt) for a, b, txt in ctx.ocr_lines_fn(im)]


def _plain_frac(ctx: SubsplitContext, rows: tuple[int, int]) -> float:
    im = canvas.render_rows(ctx.cv, rows[0], rows[1], ctx.render_cache)
    return auto_rules.band_metrics(np.asarray(im.convert("RGB"), dtype=np.uint8))["plain_frac"]


def _height_within_tol(banner_nh: int, known_h: int) -> bool:
    return known_h > 0 and abs(banner_nh - known_h) / known_h <= KNOWN_BANNER_TOLERANCE


def _matches_known_wording(ctx: SubsplitContext, text: str, banner_nh: int) -> bool:
    bw = keys.wording_key(text)
    if bw is None:
        return False
    bkh = ctx.decisions.known_junk_wording_height(bw)
    return bkh is not None and _height_within_tol(banner_nh, bkh)


def _banner_reason(ctx: SubsplitContext, banner_text: str, banner_nh: int) -> str | None:
    if strong_non_dialogue_keywords(banner_text, ctx.words):
        return "strong_keyword"
    if auto_rules.matches_junk_domain(banner_text, ctx.domains):
        return "junk_domain"
    if (
        banner_nh <= ocr.MAX_WEAK_PX
        and has_non_safe_url(banner_text)
        and bool(ocr.text_hits(banner_text, banner_nh, ctx.words))
    ):
        return "url_keyword"
    if _matches_known_wording(ctx, banner_text, banner_nh):
        return "known_wording"
    return None


def _has_paired_in_text(text: str, words: ocr.WordLists) -> bool:
    paired_set = {ocr.normalize(p) for p in words["paired"]}
    if not paired_set:
        return False
    unpaired: ocr.WordLists = {
        "keywords": words["keywords"],
        "weak": words["weak"],
        "paired": [],
        "suppress": words["suppress"],
    }
    return any(ocr.normalize(h) in paired_set for h in ocr.text_hits(text, ocr.MAX_WEAK_PX + 1, unpaired))


def _norm_rows(ctx: SubsplitContext, rows: tuple[int, int]) -> int:
    return propose.norm_height(rows[1] - rows[0], ctx.cv.width)


def _stamp_only_banner_reason(ctx: SubsplitContext, rows: tuple[int, int], banner_text: str) -> str | None:
    banner_nh = _norm_rows(ctx, rows)
    if banner_nh > PAGES_PURE_BANNER_MAX_PX or _plain_frac(ctx, rows) < auto_rules.BAND_JUNK_PLAIN_MIN:
        return None
    if strong_non_dialogue_keywords(banner_text, ctx.words):
        return "strong_keyword"
    if auto_rules.matches_junk_domain(banner_text, ctx.domains):
        return "junk_domain"
    if propose.has_promo_phrase(banner_text):
        return "promo_phrase"
    if (
        banner_nh <= ocr.MAX_WEAK_PX
        and _has_url_or_scans(banner_text, ctx.words)
        and ocr.text_hits(banner_text, banner_nh, ctx.words)
    ):
        return "url_keyword"
    return "known_wording" if _matches_known_wording(ctx, banner_text, banner_nh) else None


def _banner_text_reason(ctx: SubsplitContext, non_stamp: str) -> str | None:
    if strong_non_dialogue_keywords(non_stamp, ctx.words):
        return "strong_keyword"
    if auto_rules.matches_junk_domain(non_stamp, ctx.domains):
        return "junk_domain"
    if propose.has_promo_phrase(non_stamp):
        return "promo_phrase"
    if has_non_safe_url(non_stamp) and _non_tld_non_dialogue_hits(non_stamp, ctx.words):
        return "url_keyword"
    return None


def _banner_signal_reason(
    ctx: SubsplitContext,
    sl: _BannerSlice,
    *,
    allow_stamp_only: bool,
    wording_text: str | None = None,
) -> str | None:
    joined_all = propose.join_split_tlds(sl.text)
    if not sl.non_stamps:
        return _stamp_only_banner_reason(ctx, sl.rows, joined_all) if allow_stamp_only else None
    non_stamp = propose.join_split_tlds("\n".join(txt for _, _, txt in sl.non_stamps))
    if (hit := _banner_text_reason(ctx, non_stamp)) is not None:
        return hit
    wt = joined_all if wording_text is None else wording_text
    if (
        sl.nh <= PAGES_PURE_BANNER_MAX_PX
        and _has_paired_in_text(non_stamp, ctx.words)
        and _plain_frac(ctx, sl.rows) >= auto_rules.BAND_JUNK_PLAIN_MIN
    ):
        if strong_non_dialogue_keywords(wt, ctx.words):
            return "strong_keyword"
        if _has_url_or_scans(wt, ctx.words):
            return "paired_url"
    if _matches_known_wording(ctx, non_stamp, sl.nh) or _matches_known_wording(ctx, wt, sl.nh):
        return "known_wording"
    return None


def _known_at_any_height(ctx: SubsplitContext, text: str) -> bool:
    wording = keys.wording_key(text)
    return wording is not None and ctx.decisions.known_junk_wording_height(wording) is not None


def _text_has_junk_signal(ctx: SubsplitContext, text: str, *, extended: bool = False) -> bool:
    checked = propose.join_split_tlds(text) if extended else text
    if (
        strong_non_dialogue_keywords(checked, ctx.words)
        or has_non_safe_url(checked)
        or auto_rules.matches_junk_domain(checked, ctx.domains)
        or (extended and propose.has_promo_phrase(checked))
    ):
        return True
    # Omit height tolerance on remainder rejection: refuse splitting if it resembles known junk at any height.
    return _known_at_any_height(ctx, checked)


def _remainder_has_junk(ctx: SubsplitContext, lines: Sequence[str], *, extended: bool = False) -> bool:
    joined = "\n".join(lines)
    return any(_text_has_junk_signal(ctx, txt, extended=extended) for txt in lines) or (
        bool(joined) and _text_has_junk_signal(ctx, joined, extended=extended)
    )


def _partition_band_lines(
    cand: _SeamCandidate,
    band_lines: Sequence[ocr.Line],
) -> tuple[list[ocr.Line], list[ocr.Line]] | None:
    gs, ge = cand.seam_span
    if any(ltop + STRADDLE_PAD_PX < gs and lbot - STRADDLE_PAD_PX > ge for ltop, lbot, _ in band_lines):
        return None
    banner_tuples: list[ocr.Line] = []
    rem_tuples: list[ocr.Line] = []
    for line in band_lines:
        mid = (line[0] + line[1]) / 2
        if mid < cand.split_row if cand.side == "top" else mid >= cand.split_row:
            banner_tuples.append(line)
        else:
            rem_tuples.append(line)
    return (banner_tuples, rem_tuples) if banner_tuples else None


def _isolate_pages_candidate(
    ctx: SubsplitContext,
    cand: _SeamCandidate,
    parts: tuple[list[ocr.Line], list[ocr.Line]],
    banner_text: str,
    band_span: tuple[int, int],
) -> tuple[str, bool, RemainderKind, bool] | None:
    banner_tuples, rem_tuples = parts
    _, b_non_stamps = split_compact_stamps(banner_tuples)
    sl = _BannerSlice(cand.banner_rows, banner_text, b_non_stamps, cand.banner_nh)
    reason = _banner_signal_reason(ctx, sl, allow_stamp_only=True)
    if reason is None:
        return None
    r_stamps, r_non_stamps = split_compact_stamps(rem_tuples)
    r_non_stamp_lines = [txt for _, _, txt in r_non_stamps]
    if _remainder_has_junk(ctx, r_non_stamp_lines, extended=True):
        return None
    if not r_non_stamps and (r_stamps or _plain_frac(ctx, cand.rem_rows) >= PLAIN_REMAINDER_MAX):
        return None
    band_lo, band_hi = band_span
    in_band = band_lo <= cand.rem_rows[0] and band_hi >= cand.rem_rows[1]
    has_weak_rem = _has_weak_non_dialogue_hit(propose.join_split_tlds("\n".join(r_non_stamp_lines)), ctx.words)
    rem_kind: RemainderKind = (
        "dirty" if (has_weak_rem and in_band) else ("stamped" if (r_stamps and in_band) else "clean")
    )
    return reason, (not r_stamps) and (not has_weak_rem) and in_band, rem_kind, in_band


def _isolate_candidate(
    ctx: SubsplitContext,
    cand: _SeamCandidate,
    band_lines: Sequence[ocr.Line],
    band_span: tuple[int, int],
) -> tuple[str, bool, RemainderKind, bool] | None:
    parts = _partition_band_lines(cand, band_lines)
    if parts is None:
        return None
    banner_tuples, rem_tuples = parts
    banner_text = "\n".join(txt for _, _, txt in banner_tuples)
    if ocr.is_suppressed(banner_text, ctx.words):
        return None
    if ctx.cv.layout == "pages":
        return _isolate_pages_candidate(ctx, cand, parts, banner_text, band_span)
    reason = _banner_reason(ctx, banner_text, cand.banner_nh)
    if reason is None or _remainder_has_junk(ctx, [txt for _, _, txt in rem_tuples], extended=False):
        return None
    return reason, False, "clean", False


def _rank_key(
    cand: _SeamCandidate,
    known_h: int | None,
) -> tuple[int, int, int, int, int, float, int]:
    is_lone = 1 if cand.seam_kind == "lone_junction" else 0
    if known_h is not None:
        within = 0 if _height_within_tol(cand.banner_nh, known_h) else 1
        return (
            is_lone,
            within,
            abs(cand.banner_nh - known_h),
            -cand.tier,
            -cand.secondary_a,
            -cand.secondary_b,
            cand.banner_nh,
        )
    return (is_lone, 0, 0, -cand.tier, -cand.secondary_a, -cand.secondary_b, cand.banner_nh)


def find_subsplit(
    ctx: SubsplitContext,
    scan_rows: tuple[int, int],
    ev: propose.UnitEvidence | None,
) -> SubsplitCandidate | None:
    """Return the top-ranked verified edge banner split for `scan_rows`, or None."""
    u0, u1 = scan_rows
    unit_nh = propose.norm_height(u1 - u0, ctx.cv.width)
    ok, known_h = passes_prefilter(ctx, unit_nh, ev)
    if not ok:
        return None
    candidates = _edge_seams(ctx, scan_rows)
    if not candidates:
        return None

    _, _, edge_ocr_px = _layout_caps(ctx.cv.layout)
    ocr_band_rows = round(edge_ocr_px * ctx.cv.width / ocr.WIDTH)
    has_top = any(c.side == "top" for c in candidates)
    has_bot = any(c.side == "bottom" for c in candidates)
    top_span = (u0, min(u1, u0 + ocr_band_rows))
    bot_span = (max(u0, u1 - ocr_band_rows), u1)
    if u1 - u0 <= ocr_band_rows and has_top and has_bot:
        shared_lines = _read_band(ctx, u0, u1)
        top_lines = shared_lines
        bot_lines = shared_lines
        top_span = (u0, u1)
        bot_span = (u0, u1)
    else:
        top_lines = _read_band(ctx, *top_span) if has_top else []
        bot_lines = _read_band(ctx, *bot_span) if has_bot else []

    passing: list[tuple[tuple[int, int, int, int, int, float, int], SubsplitCandidate]] = []
    for cand in candidates:
        lines_for_side = top_lines if cand.side == "top" else bot_lines
        span_for_side = top_span if cand.side == "top" else bot_span
        isolated = _isolate_candidate(ctx, cand, lines_for_side, span_for_side)
        if isolated is None:
            continue
        reason, remainder_clean, remainder_kind, remainder_in_band = isolated
        passing.append(
            (
                _rank_key(cand, known_h),
                SubsplitCandidate(
                    cand.split_row,
                    cand.side,
                    cand.banner_rows,
                    reason,
                    cand.seam_kind,
                    cand.rem_rows,
                    remainder_clean,
                    remainder_kind,
                    remainder_in_band,
                ),
            )
        )
    if not passing:
        return None
    passing.sort(key=lambda item: item[0])
    for _, sub in passing:
        if ctx.staff_credits_fn is not None and ctx.staff_credits_fn(ctx.cv, [sub.banner_rows], ctx.render_cache):
            continue
        return sub
    return None


def classify_remainder(
    ctx: SubsplitContext,
    rows: tuple[int, int],
    *,
    extended: bool = True,
) -> RemainderKind:
    """Classify `rows` read whole as `clean`, `stamped` (compact stamps only), or `dirty` (junk or weak words)."""
    stamps, others = split_compact_stamps(_read_band(ctx, *rows))
    texts = [txt for _, _, txt in others]
    joined = propose.join_split_tlds("\n".join(texts)) if extended else "\n".join(texts)
    if _remainder_has_junk(ctx, texts, extended=extended) or _has_weak_non_dialogue_hit(joined, ctx.words):
        return "dirty"
    return "stamped" if stamps else "clean"


def _lines_evidence(ctx: SubsplitContext, unit_nh: int, lines: Sequence[ocr.Line]) -> propose.UnitEvidence:
    text = "\n".join(txt for _, _, txt in lines)
    return propose.UnitEvidence(
        ocr_text=text,
        wording=keys.wording_key(text),
        unit_height=unit_nh,
        text_hits=(),
        domain_hit=auto_rules.matches_junk_domain(text, ctx.domains),
        qr_urls=(),
        qr_junk=False,
        clip_b64=None,
        semantic_hit=False,
        semantic_reasons=(),
        band_metrics=None,
    )


def _splits_text(edge: tuple[int, int], lines: Sequence[ocr.Line]) -> bool:
    """Return True if `edge` crosses a text line, or is a gutter no wider than the line spacing of 1 text."""
    start, end = edge
    if any(top + STRADDLE_PAD_PX < start and bot - STRADDLE_PAD_PX > end for top, bot, _ in lines):
        return True
    above = max((ln for ln in lines if (ln[0] + ln[1]) / 2 < start), key=lambda ln: ln[1], default=None)
    below = min((ln for ln in lines if (ln[0] + ln[1]) / 2 > end), key=lambda ln: ln[0], default=None)
    if start == end or above is None or below is None:
        return False
    return below[0] - above[1] <= min(above[1] - above[0], below[1] - below[0])


def _hard_edges(ctx: SubsplitContext, rows: tuple[int, int]) -> list[tuple[int, int]]:
    """Return the `(start, end)` rows of each hard edge in `rows`, in row order; only a gutter has a height."""
    found = _merge_near_break_borders(
        seams.interior_seams(ctx.cv, *rows, canvas_seams=ctx.canvas_seams, cache=ctx.render_cache)
    )
    gutters = [(s["start"], s["end"]) for s in found if "gutter" in s["kinds"]]
    borders = [
        (s["row"], s["row"])
        for s in found
        if "gutter" not in s["kinds"]
        and "border" in s["kinds"]
        and ("break" in s["kinds"] or s["score"] >= MIN_PURE_BORDER_SCORE)
        and not any(start <= s["row"] <= end for start, end in gutters)  # a gutter's wall is no edge of its own
    ]
    return sorted([*gutters, *borders])


def _spaced_edges(edges_in: Sequence[tuple[int, int]], min_gap: float) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for start, end in edges_in:
        if out and start - out[-1][1] < min_gap:
            if end > start and out[-1][0] == out[-1][1]:
                out[-1] = (start, end)
            continue
        out.append((start, end))
    return out


def _part_lines(rows: tuple[int, int], lines: Sequence[ocr.Line]) -> list[ocr.Line]:
    return _dedup_lines([ln for ln in lines if rows[0] <= (ln[0] + ln[1]) / 2 < rows[1]])


def _is_junk_part(ctx: SubsplitContext, rows: tuple[int, int], lines: Sequence[ocr.Line]) -> bool:
    part_nh = _norm_rows(ctx, rows)
    part = _part_lines(rows, lines)
    text = "\n".join(txt for _, _, txt in part)
    others = split_compact_stamps(part)[1]
    if not others or ocr.is_suppressed(text, ctx.words):
        return False
    joined_all = propose.join_split_tlds(text)
    other_text = propose.join_split_tlds("\n".join(txt for _, _, txt in others))
    # A site's stamp beside a short speech line must not make the panel match a stored wording or paired hit.
    judged = joined_all if 2 * len(ocr.normalize(other_text)) >= len(ocr.normalize(joined_all)) else other_text
    sl = _BannerSlice(rows, joined_all, others, part_nh)
    return (
        _banner_signal_reason(ctx, sl, allow_stamp_only=False, wording_text=judged) is not None
        or _known_at_any_height(ctx, judged)
        or _known_at_any_height(ctx, other_text)
    )


def _has_positive_card_evidence(ctx: SubsplitContext, part_lines: Sequence[ocr.Line]) -> bool:
    if not part_lines:
        return False
    full_text = "\n".join(txt for _, _, txt in part_lines)
    if ocr.is_suppressed(full_text, ctx.words):
        return False
    _, non_stamps = split_compact_stamps(part_lines)
    if not non_stamps:
        return True
    joined_lines = [
        ln for ln in propose.join_split_tlds("\n".join(txt for _, _, txt in non_stamps)).splitlines() if ln.strip()
    ]
    return bool(joined_lines) and all(
        has_non_safe_url(ln) or bool(_non_tld_non_dialogue_hits(ln, ctx.words, allow_paired=False))
        for ln in joined_lines
    )


def _veto_credits(
    ctx: SubsplitContext,
    targets: Sequence[tuple[int, int]],
) -> set[tuple[int, int]]:
    if not targets or ctx.staff_credits_fn is None:
        return set()
    credit = ctx.staff_credits_fn(ctx.cv, targets, ctx.render_cache)
    return {p for p in targets if any(p[0] < run.end and run.start < p[1] for run in credit)}


def _bridge_card_parts(
    ctx: SubsplitContext,
    parts: Sequence[tuple[int, int]],
    is_junk: Sequence[bool],
    line_groups: Sequence[Sequence[ocr.Line]],
) -> list[int]:
    bridged: list[int] = []
    n = len(parts)
    for i in range(n):
        if is_junk[i] or not _has_positive_card_evidence(ctx, line_groups[i]):
            continue
        prev_junk = i > 0 and is_junk[i - 1]
        next_junk = i + 1 < n and is_junk[i + 1]
        if not (prev_junk or next_junk):
            continue
        part_nh = _norm_rows(ctx, parts[i])
        max_px = BRIDGE_INNER_MAX_PX if (prev_junk and next_junk) else BRIDGE_EDGE_MAX_PX
        if part_nh <= max_px and _plain_frac(ctx, parts[i]) >= auto_rules.BAND_JUNK_PLAIN_MIN:
            bridged.append(i)
    return bridged


def _select_carve_junk(
    ctx: SubsplitContext,
    parts: Sequence[tuple[int, int]],
    lines: Sequence[ocr.Line],
) -> list[bool]:
    line_groups = [_part_lines(part, lines) for part in parts]
    is_junk = [_is_junk_part(ctx, part, lines) for part in parts]
    vetoed = _veto_credits(ctx, [p for p, flag in zip(parts, is_junk, strict=True) if flag])
    if vetoed:
        is_junk = [flag and p not in vetoed for p, flag in zip(parts, is_junk, strict=True)]
    if not any(is_junk):
        return is_junk
    bridged = _bridge_card_parts(ctx, parts, is_junk, line_groups)
    if not bridged:
        return is_junk
    vetoed_bridged = _veto_credits(ctx, [parts[i] for i in bridged])
    for i in bridged:
        if parts[i] not in vetoed_bridged:
            is_junk[i] = True
    return is_junk


def carve(ctx: SubsplitContext, rows: tuple[int, int], ev: propose.UnitEvidence | None) -> Carving | None:
    """Return how to split the block at `rows` between its junk and its other parts, or None to leave it whole."""
    unit_nh = _norm_rows(ctx, rows)
    if unit_nh < MIN_UNIT_PX or (ev is not None and not _passes_carve_prefilter(ctx, unit_nh, ev)):
        return None
    hard = _hard_edges(ctx, rows)
    if not hard:
        return None
    lines = _read_band(ctx, *rows)
    if ev is None and not _passes_carve_prefilter(ctx, unit_nh, _lines_evidence(ctx, unit_nh, lines)):
        return None
    min_gap = MIN_CARVE_GAP_PX * ctx.cv.width / ocr.WIDTH
    inner = _spaced_edges([e for e in hard if not _splits_text(e, lines)], min_gap)
    bounds = [(rows[0], rows[0]), *inner, (rows[1], rows[1])]
    parts = [(a[1], b[0]) for a, b in pairwise(bounds)]
    is_junk = _select_carve_junk(ctx, parts, lines)
    mids = [(a + b) // 2 for a, b in bounds]
    cuts = tuple(mids[i] for i in range(1, len(parts)) if is_junk[i - 1] != is_junk[i])
    if not cuts:
        return None
    pieces = pairwise((rows[0], *cuts, rows[1]))
    return Carving(cuts, tuple(piece for i, piece in enumerate(pieces) if (i % 2 == 0) == is_junk[0]))
