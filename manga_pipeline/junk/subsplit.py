"""Proposal-time splitting of junk glued to art (SPEC "Junk decisions", Questions & proposals).

When deterministic rounds converge with undecided end-zone proposals still open (or, on `pages` layout, prefilter-
passing end-zone units; on both layouts, unresolved `contains junk` units), `find_subsplit` checks whether a strong
horizontal edge seam (`gutter`, `break+border`, or on `pages` pure `border` >= `MIN_PURE_BORDER_SCORE`) isolates a
re-proposable junk signal strictly on the outer side of the seam (with no straddling OCR line, no junk signal in the
remainder edge band, no Korean staff credit over the banner, and both sides remaining outside `zone == "body"`).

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
    r"^(?:[\W_]*(?:please\s+)?(?:you\s+can\s+)?(?:read\s+(?:this\s+series\s+|the\s+chapter\s+)?"
    r"(?:early\s+|only\s+)?(?:on|at):?\s*)?"
    r"(?:https?://)?(?:www\.)?[a-z0-9-]{2,}\.(?:com|net|org|io|ink|xyz|gg|me|to|top|site|co)(?:/\S*)?[\W_]*|"
    r"[\W_]*(?:please\s+)?(?:read\s+(?:only\s+)?(?:on|at):?\s*)?[a-z0-9-]+\s+scans[\W_]*|"
    r"[\W_]*(?:on|at)\s+[a-z0-9-]+\s+scans[\W_]*|"
    r"[\W_]*[a-z0-9-]+scans[\W_]*)$",
    re.IGNORECASE,
)
_STAMP_TARGET_DOMAIN_RE = re.compile(
    r"(?<![a-z0-9-@])(?:https?://)?(?:www\.)?([a-z0-9-]{2,}\.(?:com|net|org|io|ink|xyz|gg|me|to|top|site|co))(?![a-z0-9-])",
    re.IGNORECASE,
)
_STAMP_TARGET_SCANS_RE = re.compile(r"\b[a-z0-9-]+(?:\s+scans|scans)\b", re.IGNORECASE)

type OcrLinesFn = Callable[[Image.Image], list[ocr.Line]]
type StaffCreditsFn = Callable[
    [canvas.Canvas, Sequence[tuple[int, int]], dict[str, Image.Image]],
    list[staff_credits.CreditRun],
]


class SubsplitCandidate(NamedTuple):
    """1 verified edge split separating a re-proposable junk banner from a clean remainder."""

    split_row: int
    side: Literal["top", "bottom"]
    banner_rows: tuple[int, int]
    reason: str
    seam_kind: str
    remainder_rows: tuple[int, int]
    remainder_clean: bool


class Carving(NamedTuple):
    """Where 1 block is split, and the rows of its junk pieces, each reaching to the middle of the gutters around it."""

    cuts: tuple[int, ...]
    junk_rows: tuple[tuple[int, int], ...]


class SubsplitContext(NamedTuple):
    """Shared canvas, decision, OCR, and guard inputs passed to `find_subsplit`, `carve` and `is_clean`."""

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


def split_compact_stamps(lines: Sequence[ocr.Line]) -> tuple[list[ocr.Line], list[ocr.Line]]:
    """Deduplicate tile-overlap lines and split compact 1- or 2-line corner watermarks from non-stamp lines."""
    deduped = _dedup_lines(lines)
    n = len(deduped)
    norms = [ocr.normalize(txt) for _, _, txt in deduped]
    is_stamp = [False] * n

    # Pair any prefix line i with the closest unused domain/*scans line j inside the vertical gap window.
    for i in range(n):
        if is_stamp[i] or not _STAMP_PREFIX_ONLY_RE.match(norms[i]):
            continue
        itop, ibot, _ = deduped[i]
        best_j: int | None = None
        best_gap = float("inf")
        for j in range(n):
            if j == i or is_stamp[j] or not _has_stamp_target(norms[j]):
                continue
            jtop, jbot, _ = deduped[j]
            gap = jtop - ibot
            max_h = max(1, ibot - itop, jbot - jtop)
            if not (STAMP_LINE_GAP_MIN <= gap <= max_h * STAMP_LINE_GAP_RATIO):
                continue
            if _is_compact_stamp_1line(f"{norms[i]} {norms[j]}") and abs(gap) < best_gap:
                best_gap = abs(gap)
                best_j = j
        if best_j is not None:
            is_stamp[i] = True
            is_stamp[best_j] = True

    for i in range(n):
        if not is_stamp[i] and _is_compact_stamp_1line(norms[i]):
            is_stamp[i] = True

    stamps = [deduped[k] for k in range(n) if is_stamp[k]]
    non_stamps = [deduped[k] for k in range(n) if not is_stamp[k]]
    return stamps, non_stamps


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
    if ctx.cv.layout == "pages" and _has_weak_non_dialogue_hit(ev.ocr_text, ctx.words):
        return True, known_h
    return False, known_h


def _seam_to_candidate(
    cv: canvas.Canvas,
    scan_rows: tuple[int, int],
    seam: seams.Seam,
    side: Literal["top", "bottom"],
) -> _SeamCandidate | None:
    kinds = seam["kinds"]
    is_gutter = "gutter" in kinds
    is_break_border = "break" in kinds and "border" in kinds
    is_pure_border = cv.layout == "pages" and "border" in kinds and seam["score"] >= MIN_PURE_BORDER_SCORE
    if not (is_gutter or is_break_border or is_pure_border):
        return None
    u0, u1 = scan_rows
    unit_h = u1 - u0
    if is_gutter:
        split_row = (seam["start"] + seam["end"]) // 2
        seam_span = (seam["start"], seam["end"])
        banner_rows = (u0, seam["start"]) if side == "top" else (seam["end"], u1)
        rem_rows = (seam["end"], u1) if side == "top" else (u0, seam["start"])
        seam_kind = "gutter"
    else:
        split_row = seam["row"]
        seam_span = (split_row, split_row)
        banner_rows = (u0, split_row) if side == "top" else (split_row, u1)
        rem_rows = (split_row, u1) if side == "top" else (u0, split_row)
        seam_kind = "break+border" if is_break_border else "border"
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
    if canvas.zone_of(cv, *banner_rows) == "body" or canvas.zone_of(cv, *rem_rows) == "body":
        return None
    rk = seams.strength(seam)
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
        top_seams = shared
        bot_seams = shared
    else:
        top_seams = seams.interior_seams(ctx.cv, u0, top_end, canvas_seams=ctx.canvas_seams, cache=ctx.render_cache)
        bot_seams = seams.interior_seams(ctx.cv, bot_start, u1, canvas_seams=ctx.canvas_seams, cache=ctx.render_cache)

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
    has_url_or_scans = has_non_safe_url(banner_text) or any(
        ocr.normalize(h) == "*scans" for h in ocr.text_hits(banner_text, ocr.MAX_WEAK_PX, ctx.words)
    )
    if banner_nh <= ocr.MAX_WEAK_PX and has_url_or_scans and ocr.text_hits(banner_text, banner_nh, ctx.words):
        return "url_keyword"
    return "known_wording" if _matches_known_wording(ctx, banner_text, banner_nh) else None


def _pages_banner_reason(
    ctx: SubsplitContext,
    rows: tuple[int, int],
    banner_text: str,
    b_non_stamps: Sequence[ocr.Line],
) -> str | None:
    if not b_non_stamps:
        return _stamp_only_banner_reason(ctx, rows, banner_text)
    banner_nh = _norm_rows(ctx, rows)
    non_stamp_text = "\n".join(txt for _, _, txt in b_non_stamps)
    if strong_non_dialogue_keywords(non_stamp_text, ctx.words):
        return "strong_keyword"
    if (
        banner_nh <= PAGES_PURE_BANNER_MAX_PX
        and strong_non_dialogue_keywords(banner_text, ctx.words)
        and _has_paired_in_text(non_stamp_text, ctx.words)
        and _plain_frac(ctx, rows) >= auto_rules.BAND_JUNK_PLAIN_MIN
    ):
        return "strong_keyword"
    if auto_rules.matches_junk_domain(non_stamp_text, ctx.domains):
        return "junk_domain"
    if _matches_known_wording(ctx, non_stamp_text, banner_nh) or _matches_known_wording(ctx, banner_text, banner_nh):
        return "known_wording"
    return None


def _known_at_any_height(ctx: SubsplitContext, text: str) -> bool:
    wording = keys.wording_key(text)
    return wording is not None and ctx.decisions.known_junk_wording_height(wording) is not None


def _text_has_junk_signal(ctx: SubsplitContext, text: str) -> bool:
    if (
        strong_non_dialogue_keywords(text, ctx.words)
        or has_non_safe_url(text)
        or auto_rules.matches_junk_domain(text, ctx.domains)
    ):
        return True
    # Omit height tolerance on remainder rejection: refuse splitting if it resembles known junk at any height.
    return _known_at_any_height(ctx, text)


def _remainder_has_junk(ctx: SubsplitContext, lines: Sequence[str]) -> bool:
    joined = "\n".join(lines)
    return any(_text_has_junk_signal(ctx, txt) for txt in lines) or (
        bool(joined) and _text_has_junk_signal(ctx, joined)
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
) -> tuple[str, bool] | None:
    banner_tuples, rem_tuples = parts
    _, b_non_stamps = split_compact_stamps(banner_tuples)
    reason = _pages_banner_reason(ctx, cand.banner_rows, banner_text, b_non_stamps)
    if reason is None:
        return None
    r_stamps, r_non_stamps = split_compact_stamps(rem_tuples)
    r_non_stamp_lines = [txt for _, _, txt in r_non_stamps]
    if _remainder_has_junk(ctx, r_non_stamp_lines):
        return None
    if not r_non_stamps and (r_stamps or _plain_frac(ctx, cand.rem_rows) >= PLAIN_REMAINDER_MAX):
        return None
    band_lo, band_hi = band_span
    has_weak_rem = _has_weak_non_dialogue_hit("\n".join(r_non_stamp_lines), ctx.words)
    return reason, (not r_stamps) and (not has_weak_rem) and (
        band_lo <= cand.rem_rows[0] and band_hi >= cand.rem_rows[1]
    )


def _isolate_candidate(
    ctx: SubsplitContext,
    cand: _SeamCandidate,
    band_lines: Sequence[ocr.Line],
    band_span: tuple[int, int],
) -> tuple[str, bool] | None:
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
    if reason is None or _remainder_has_junk(ctx, [txt for _, _, txt in rem_tuples]):
        return None
    return reason, False


def _rank_key(
    cand: _SeamCandidate,
    known_h: int | None,
) -> tuple[int, int, int, int, float, int]:
    if known_h is not None:
        within = 0 if _height_within_tol(cand.banner_nh, known_h) else 1
        return (within, abs(cand.banner_nh - known_h), -cand.tier, -cand.secondary_a, -cand.secondary_b, cand.banner_nh)
    return (0, 0, -cand.tier, -cand.secondary_a, -cand.secondary_b, cand.banner_nh)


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

    passing: list[tuple[tuple[int, int, int, int, float, int], SubsplitCandidate]] = []
    for cand in candidates:
        lines_for_side = top_lines if cand.side == "top" else bot_lines
        span_for_side = top_span if cand.side == "top" else bot_span
        isolated = _isolate_candidate(ctx, cand, lines_for_side, span_for_side)
        if isolated is None:
            continue
        reason, remainder_clean = isolated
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


def is_clean(ctx: SubsplitContext, rows: tuple[int, int]) -> bool:
    """Return True if the text of `rows`, read whole, holds no compact stamp, junk signal or weak junk word."""
    stamps, others = split_compact_stamps(_read_band(ctx, *rows))
    texts = [txt for _, _, txt in others]
    return (
        not stamps
        and not _remainder_has_junk(ctx, texts)
        and not _has_weak_non_dialogue_hit("\n".join(texts), ctx.words)
    )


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
    found = seams.interior_seams(ctx.cv, *rows, canvas_seams=ctx.canvas_seams, cache=ctx.render_cache)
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


def _is_junk_part(ctx: SubsplitContext, rows: tuple[int, int], lines: Sequence[ocr.Line]) -> bool:
    part = _dedup_lines([ln for ln in lines if rows[0] <= (ln[0] + ln[1]) / 2 < rows[1]])
    text = "\n".join(txt for _, _, txt in part)
    others = split_compact_stamps(part)[1]
    if not others or ocr.is_suppressed(text, ctx.words):
        return False
    other_text = "\n".join(txt for _, _, txt in others)
    # A site's stamp beside a short speech line must not make the panel match a stored wording of the stamp.
    judged = text if 2 * len(ocr.normalize(other_text)) >= len(ocr.normalize(text)) else other_text
    return (
        _pages_banner_reason(ctx, rows, judged, others) is not None
        or _known_at_any_height(ctx, judged)
        or _known_at_any_height(ctx, other_text)
    )


def carve(ctx: SubsplitContext, rows: tuple[int, int], ev: propose.UnitEvidence | None) -> Carving | None:
    """Return how to split the block at `rows` between its junk and its other parts, or None to leave it whole."""
    unit_nh = _norm_rows(ctx, rows)
    if unit_nh < MIN_UNIT_PX or (ev is not None and not passes_prefilter(ctx, unit_nh, ev)[0]):
        return None
    hard = _hard_edges(ctx, rows)
    if not hard:
        return None
    lines = _read_band(ctx, *rows)
    if ev is None and not passes_prefilter(ctx, unit_nh, _lines_evidence(ctx, unit_nh, lines))[0]:
        return None
    min_gap = MIN_CARVE_GAP_PX * ctx.cv.width / ocr.WIDTH
    inner = _spaced_edges([e for e in hard if not _splits_text(e, lines)], min_gap)
    bounds = [(rows[0], rows[0]), *inner, (rows[1], rows[1])]
    parts = [(a[1], b[0]) for a, b in pairwise(bounds)]
    junk = [part for part in parts if _is_junk_part(ctx, part, lines)]
    if junk and ctx.staff_credits_fn is not None:
        credit = ctx.staff_credits_fn(ctx.cv, junk, ctx.render_cache)
        junk = [p for p in junk if not any(p[0] < run.end and run.start < p[1] for run in credit)]
    mids = [(a + b) // 2 for a, b in bounds]
    is_junk = [part in junk for part in parts]
    cuts = tuple(mids[i] for i in range(1, len(parts)) if is_junk[i - 1] != is_junk[i])
    if not cuts:
        return None
    pieces = pairwise((rows[0], *cuts, rows[1]))
    return Carving(cuts, tuple(piece for i, piece in enumerate(pieces) if (i % 2 == 0) == is_junk[0]))
