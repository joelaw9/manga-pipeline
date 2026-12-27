"""Proposal-time edge sub-splitting of glued junk banners (SPEC "Junk decisions", Questions & proposals).

When deterministic rounds converge with undecided end-zone proposals still open, `find_subsplit` checks whether a
strong horizontal edge seam (`gutter` or `break+border`) isolates a re-proposable junk signal strictly on the outer
side of the seam (with no straddling OCR line, no junk signal in the remainder edge band, no Korean staff credit over
the banner, and both sides remaining outside `zone == "body"`).
"""

from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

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
MAX_BANNER_PX = 1200  # px at ocr.WIDTH: maximum isolated banner height
MIN_REMAINDER_PX = 80  # px at ocr.WIDTH: minimum remainder height
MAX_BANNER_SHARE = 0.65  # banner may take at most 65% of the scanned unit's height
EDGE_OCR_PX = 1400  # px at ocr.WIDTH: edge-band height read by primary OCR line detector
STRADDLE_PAD_PX = 2  # px tolerance on a line straddling the seam row

# Single-word keywords that frequently occur in story dialogue (Pass 1 keyword census: 30/64 strip/content hits).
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

type OcrLinesFn = Callable[[Image.Image], list[ocr.Line]]
type StaffCreditsFn = Callable[
    [canvas.Canvas, tuple[int, int], dict[str, Image.Image]],
    list[staff_credits.CreditRun],
]


class SubsplitCandidate(NamedTuple):
    """1 verified edge split separating a re-proposable junk banner from a clean remainder."""

    split_row: int
    side: Literal["top", "bottom"]
    banner_rows: tuple[int, int]
    reason: str
    seam_kind: str


class SubsplitContext(NamedTuple):
    """Shared canvas, decision, OCR, and guard inputs passed to `find_subsplit`."""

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
    banner_nh: int
    seam_kind: str
    tier: int
    secondary_a: int
    secondary_b: float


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


def _passes_prefilter(
    ctx: SubsplitContext,
    unit_nh: int,
    ev: propose.UnitEvidence | None,
) -> tuple[bool, int | None]:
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
    return False, known_h


def _seam_to_candidate(
    cv: canvas.Canvas,
    scan_rows: tuple[int, int],
    seam: seams.Seam,
    side: Literal["top", "bottom"],
) -> _SeamCandidate | None:
    kinds = seam["kinds"]
    is_gutter = "gutter" in kinds
    if not is_gutter and not ("break" in kinds and "border" in kinds):
        return None
    u0, u1 = scan_rows
    unit_h = u1 - u0
    if is_gutter:
        split_row = (seam["start"] + seam["end"]) // 2
        if side == "top":
            banner_rows = (u0, seam["start"])
            rem_rows = (seam["end"], u1)
        else:
            banner_rows = (seam["end"], u1)
            rem_rows = (u0, seam["start"])
        seam_kind = "gutter"
    else:
        split_row = seam["row"]
        if side == "top":
            banner_rows = (u0, split_row)
            rem_rows = (split_row, u1)
        else:
            banner_rows = (split_row, u1)
            rem_rows = (u0, split_row)
        seam_kind = "break+border"
    b_h = banner_rows[1] - banner_rows[0]
    r_h = rem_rows[1] - rem_rows[0]
    if b_h <= 0 or r_h <= 0:
        return None
    banner_nh = propose.norm_height(b_h, cv.width)
    rem_nh = propose.norm_height(r_h, cv.width)
    if not (MIN_BANNER_PX <= banner_nh <= MAX_BANNER_PX):
        return None
    if rem_nh < MIN_REMAINDER_PX or b_h / unit_h > MAX_BANNER_SHARE:
        return None
    if canvas.zone_of(cv, *banner_rows) == "body" or canvas.zone_of(cv, *rem_rows) == "body":
        return None
    rk = seams.strength(seam)
    return _SeamCandidate(side, split_row, banner_rows, rem_rows, banner_nh, seam_kind, rk[0], rk[1], rk[2])


def _edge_seams(ctx: SubsplitContext, scan_rows: tuple[int, int]) -> list[_SeamCandidate]:
    u0, u1 = scan_rows
    unit_h = u1 - u0
    max_banner_rows = min(round(MAX_BANNER_PX * ctx.cv.width / ocr.WIDTH), int(unit_h * MAX_BANNER_SHARE))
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
            if "gutter" not in s["kinds"] and any(gs <= s["row"] <= ge for gs, ge in gutter_spans):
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


def _height_within_tol(banner_nh: int, known_h: int) -> bool:
    return known_h > 0 and abs(banner_nh - known_h) / known_h <= KNOWN_BANNER_TOLERANCE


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
    bw = keys.wording_key(banner_text)
    if (
        bw is not None
        and (bkh := ctx.decisions.known_junk_wording_height(bw)) is not None
        and _height_within_tol(banner_nh, bkh)
    ):
        return "known_wording"
    return None


def _text_has_junk_signal(ctx: SubsplitContext, text: str) -> bool:
    if (
        strong_non_dialogue_keywords(text, ctx.words)
        or has_non_safe_url(text)
        or auto_rules.matches_junk_domain(text, ctx.domains)
    ):
        return True
    rw = keys.wording_key(text)
    # Omit height tolerance on remainder rejection: refuse splitting if it resembles known junk at any height.
    return rw is not None and ctx.decisions.known_junk_wording_height(rw) is not None


def _isolate_candidate(
    ctx: SubsplitContext,
    cand: _SeamCandidate,
    band_lines: Sequence[ocr.Line],
) -> str | None:
    if any(ltop + STRADDLE_PAD_PX < cand.split_row < lbot - STRADDLE_PAD_PX for ltop, lbot, _ in band_lines):
        return None
    banner_lines: list[str] = []
    rem_lines: list[str] = []
    for ltop, lbot, txt in band_lines:
        mid = (ltop + lbot) / 2
        in_banner = mid < cand.split_row if cand.side == "top" else mid >= cand.split_row
        if in_banner:
            banner_lines.append(txt)
        else:
            rem_lines.append(txt)
    if not banner_lines:
        return None
    banner_text = "\n".join(banner_lines)
    if ocr.is_suppressed(banner_text, ctx.words):
        return None
    reason = _banner_reason(ctx, banner_text, cand.banner_nh)
    if reason is None:
        return None
    rem_text = "\n".join(rem_lines)
    if any(_text_has_junk_signal(ctx, txt) for txt in rem_lines) or (rem_text and _text_has_junk_signal(ctx, rem_text)):
        return None
    return reason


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
    ok, known_h = _passes_prefilter(ctx, unit_nh, ev)
    if not ok:
        return None
    candidates = _edge_seams(ctx, scan_rows)
    if not candidates:
        return None

    ocr_band_rows = round(EDGE_OCR_PX * ctx.cv.width / ocr.WIDTH)
    has_top = any(c.side == "top" for c in candidates)
    has_bot = any(c.side == "bottom" for c in candidates)
    if u1 - u0 <= ocr_band_rows and has_top and has_bot:
        shared_lines = _read_band(ctx, u0, u1)
        top_lines = shared_lines
        bot_lines = shared_lines
    else:
        top_lines = _read_band(ctx, u0, min(u1, u0 + ocr_band_rows)) if has_top else []
        bot_lines = _read_band(ctx, max(u0, u1 - ocr_band_rows), u1) if has_bot else []

    passing: list[tuple[tuple[int, int, int, int, float, int], SubsplitCandidate]] = []
    for cand in candidates:
        lines_for_side = top_lines if cand.side == "top" else bot_lines
        reason = _isolate_candidate(ctx, cand, lines_for_side)
        if reason is None:
            continue
        passing.append(
            (
                _rank_key(cand, known_h),
                SubsplitCandidate(cand.split_row, cand.side, cand.banner_rows, reason, cand.seam_kind),
            )
        )
    if not passing:
        return None
    passing.sort(key=lambda item: item[0])
    for _, sub in passing:
        if ctx.staff_credits_fn is not None and ctx.staff_credits_fn(ctx.cv, sub.banner_rows, ctx.render_cache):
            continue
        return sub
    return None
