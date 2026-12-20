"""Deterministic non-ML junk rules (SPEC "Junk decisions"): band metrics, band verdicts, QR URLs, pure-junk domains.

Pure functions of image arrays, OCR text, config word lists, and `junk_domains.PURE_JUNK_DOMAINS` — no database,
workflow, or client imports. Every auto-junk rule runs only on units that no stored decision (series keep, global keep,
or agreement) covers: a series keep always beats any rule.
"""

import re
from collections.abc import Sequence
from typing import Literal, TypedDict

import cv2
import numpy as np
from numpy.typing import NDArray

from manga_pipeline.junk import junk_domains, ocr

PLAIN_DELTA = 12  # luma distance from outer border median counted as plain background
SEAM_INK_DELTA = 25  # luma distance from each seam edge's own median counted as seam ink
SEAM_ROWS = 3  # px: top and bottom row thickness checked for cut-seam ink continuity
QR_MIN_SIDE = 24  # px: minimum image side passed to cv2.QRCodeDetector
BAND_JUNK_PLAIN_MIN = 0.75  # band-ocr-junk: OCR keyword hit + plain_frac >= this (Exp 2: 17/17 = 100%)
BAND_KEEP_SEAM_MIN = 0.25  # band-art-keep (D1a): no OCR kw + seam_ink > this (Exp 2 & per-edge check: 42.6% recall)

RULE_DOMAIN_JUNK = "rule:domain-junk"
RULE_QR_JUNK = "rule:qr-junk"

_LUMA = (0.299, 0.587, 0.114)
DOMAIN_TOKEN = re.compile(
    r"(?<![a-z0-9-])(?:discord\.gg/[a-z0-9-]+|(?:[a-z0-9-]+\.)+(?:com|net|org|io|gg|ink|xyz|me|co|tv|to|cc|site|fun|top|moe|scans))(?![a-z0-9-])"
)
_QR_JUNK_PREFIXES = ("discord.gg/",)


class BandMetrics(TypedDict):
    """Deterministic pixel features of a page credit band (band_metrics)."""

    plain_frac: float
    seam_ink: float
    max_seam_ink: float


class BandMeta(BandMetrics):
    """Band pixel features plus optional OCR text and decoded QR URLs (stored on Band["meta"])."""

    ocr_text: str
    qr_urls: list[str]


def band_metrics(rgb: NDArray[np.uint8]) -> BandMetrics:
    """Return plain_frac, seam_ink and max_seam_ink of an RGB uint8 band array (pure numpy, no cv2).

    `plain_frac` compares all pixels against the 1-px outer border median; `seam_ink` and `max_seam_ink` compare the
    top-3 and bottom-3 rows against each edge's own median so a dark banner sitting on a uniform white gutter stays 0.0.
    """
    if rgb.size == 0:
        return {"plain_frac": 1.0, "seam_ink": 0.0, "max_seam_ink": 0.0}
    gray = (rgb[..., 0] * _LUMA[0] + rgb[..., 1] * _LUMA[1] + rgb[..., 2] * _LUMA[2]).astype(np.float32)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    bg = float(np.median(border))
    plain_frac = float((np.abs(gray - bg) <= PLAIN_DELTA).mean())
    rows = min(SEAM_ROWS, gray.shape[0])
    top, bot = gray[:rows], gray[-rows:]
    top_ink = float((np.abs(top - float(np.median(top))) > SEAM_INK_DELTA).mean())
    bot_ink = float((np.abs(bot - float(np.median(bot))) > SEAM_INK_DELTA).mean())
    return {
        "plain_frac": round(plain_frac, 4),
        "seam_ink": round(min(top_ink, bot_ink), 4),
        "max_seam_ink": round(max(top_ink, bot_ink), 4),
    }


def qr_urls(rgb: NDArray[np.uint8]) -> list[str]:
    """Return non-empty decoded QR strings in an RGB uint8 image (`cv2.QRCodeDetector.detectAndDecodeMulti`, D2a)."""
    if rgb.size == 0 or min(rgb.shape[:2]) < QR_MIN_SIDE:
        return []
    try:
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        ok, vals, _, _ = cv2.QRCodeDetector().detectAndDecodeMulti(bgr)
    except cv2.error:
        return []
    if not ok:
        return []
    return [cleaned for v in vals if (cleaned := v.replace("\x00", "").strip())]


def _suppressed(text: str, words: ocr.WordLists) -> bool:
    return bool(text) and ocr.is_suppressed(text, words)


def _matches_junk_domain(text: str, domains: frozenset[str]) -> bool:
    if not text or not domains:
        return False
    norm = ocr.normalize(text)
    for tok in DOMAIN_TOKEN.findall(norm):
        if tok in domains or any(tok.endswith("." + d) for d in domains if "/" not in d):
            return True
    return False


def _qr_is_junk(urls: Sequence[str], domains: frozenset[str]) -> bool:
    for url in urls:
        low = url.lower()
        if any(p in low for p in _QR_JUNK_PREFIXES):
            return True
        if _matches_junk_domain(low, domains):
            return True
    return False


def matches_junk_domain(text: str, domains: Sequence[str] = junk_domains.PURE_JUNK_DOMAINS) -> bool:
    """Return whether normalized `text` contains any pure-junk domain token (or subdomain)."""
    return _matches_junk_domain(text, frozenset(d.lower() for d in domains))


def qr_is_junk(urls: Sequence[str], domains: Sequence[str] = junk_domains.PURE_JUNK_DOMAINS) -> bool:
    """Return whether any decoded QR URL matches a junk prefix or pure-junk domain."""
    return _qr_is_junk(urls, frozenset(d.lower() for d in domains))


def domain_or_qr_junk(
    text: str,
    urls: Sequence[str],
    words: ocr.WordLists,
    domains: Sequence[str] = junk_domains.PURE_JUNK_DOMAINS,
) -> str | None:
    """Return a deterministic junk rule name for an unjoined small block or band, or None.

    Cancelled whenever `text` matches any `junk.suppress` term (official credits/platforms stay).
    """
    if _suppressed(text, words):
        return None
    dom_set = frozenset(d.lower() for d in domains)
    if urls and _qr_is_junk(urls, dom_set):
        return RULE_QR_JUNK
    if _matches_junk_domain(text, dom_set):
        return RULE_DOMAIN_JUNK
    return None


def band_verdict(
    meta: BandMeta,
    height: int,
    words: ocr.WordLists,
    domains: Sequence[str] = junk_domains.PURE_JUNK_DOMAINS,
) -> Literal["junk", "keep"] | None:
    """Return 'junk' (`band-ocr-junk` / `domain-junk` / `qr-junk`), 'keep' (`band-art-keep`), or None."""
    text = meta["ocr_text"]
    if domain_or_qr_junk(text, meta["qr_urls"], words, domains) is not None:
        return "junk"
    hits = ocr.text_hits(text, height, words) if text else []
    if (
        any(h not in words["weak"] and h not in words["paired"] for h in hits)
        and meta["plain_frac"] >= BAND_JUNK_PLAIN_MIN
    ):
        return "junk"
    if not hits and meta["seam_ink"] > BAND_KEEP_SEAM_MIN:
        return "keep"
    return None
