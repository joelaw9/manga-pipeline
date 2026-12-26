"""Pure feature extraction for the local ML junk classifier v3 (SPEC "Junk decisions").

Shared 1:1 between runtime scoring (`ml_scorer.py`) and offline training (`scripts/train_junk_ml.py`) so train and
serve compute identical features and eligibility. Imports no database, workflow, or client modules.
"""

import math
import re
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from manga_pipeline import images
from manga_pipeline.junk import auto_rules, decision_store, junk_domains, ocr

FEATURE_VERSION = 3
TABULAR_DIM = 32
KNN_DIM = 7
CONTEXT_DIM = 7
HEAD_DIM = TABULAR_DIM + 1 + KNN_DIM + CONTEXT_DIM + 1  # tabular, CLIP linear probability, kNN, context, text score
UNIT_KINDS = ("block", "leaf", "page_end")
KIND_TO_ID: dict[str, int] = {k: i for i, k in enumerate(UNIT_KINDS)}
MAX_BLOCK_PX = 1600  # D6.1: matches propose.SEMANTIC_BLOCK_MAX_PX without importing propose (import-linter C7)
MAX_BLOCK_AUTO_JUNK_PX = 800  # D6.1 (Option 1a): 800-1600 px blocks remain scorable for Auto-KEEP only

_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_HIST_BINS = 32
_CHROMA_SPREAD = 40
_WHITE_LUMA = 245.0
_BLACK_LUMA = 15.0
_PHASH_MAX = 64
_PHASH_NEAR = 10
_KNN_SIM_COUNT = 0.85
_KNN_TOP_K = 3
_KNN_CHUNK = 512  # queries per similarity matrix
_KNN_NONE = (-1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0)  # no other-series row of either nature
_DOMAIN = re.compile(  # the context's domain flag, as measured (plan ml-context-phase2): a frozen model input
    r"(?i)[a-z0-9-]{2,}\s?\.\s?(?:com|net|org|io|me|gg|xyz|co|to|cc|info|site|online|club|top|moe|fun|ru|tv|link|app)"
    r"\b|discord|patreon|ko-?fi|scan"
)
_WHITE_SPACES = re.compile(r"\s\s+")  # scikit-learn's char_wb whitespace rule
TEXT_NGRAMS = (2, 4)  # the text model's character n-gram lengths (scikit-learn `char_wb`)
NO_TEXT = -1.0  # the text score of a unit with no text


def ml_unit_kind(kind: str, page_end: str | None) -> str:
    """Return the ML v3 unit kind: `page_end` for a page-end `block`, else `kind`."""
    return "page_end" if kind == "block" and page_end is not None else kind


def scorable(unit_kind: str, norm_height: int | None) -> bool:
    """Whether a unit of this v3 kind is scored by the ML gate (D6.1).

    `leaf` and `page_end`: always. `block`: normalized height in `(0, MAX_BLOCK_PX]`. Anything else: never.
    """
    if unit_kind in ("leaf", "page_end"):
        return True
    if unit_kind != "block":
        return False
    return norm_height is not None and 0 < norm_height <= MAX_BLOCK_PX


def auto_junk_eligible(unit_kind: str, norm_height: int | None) -> bool:
    """Whether a unit of this v3 kind may be Auto-JUNKed by ML (D6.1 Option 1a).

    `leaf` and `page_end`: always. `block`: normalized height in `(0, MAX_BLOCK_AUTO_JUNK_PX]`. Anything else: never.
    """
    if unit_kind in ("leaf", "page_end"):
        return True
    if unit_kind != "block":
        return False
    return norm_height is not None and 0 < norm_height <= MAX_BLOCK_AUTO_JUNK_PX


class Pixels(NamedTuple):
    """A unit image's size and its 11 pixel statistics (`pixel_features`): the tabular vector's image part."""

    width: int
    height: int
    stats: tuple[float, ...]


def pixels(rgb: NDArray[np.uint8]) -> Pixels:
    """Return the unit image's size and pixel statistics."""
    h, w = rgb.shape[:2]
    return Pixels(int(w), int(h), pixel_features(rgb))


def pixel_features(rgb: NDArray[np.uint8]) -> tuple[float, ...]:
    """Return 11 fast pixel/edge/entropy statistics of an RGB unit image."""
    h, w = rgb.shape[:2]
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
    bm = auto_rules.band_metrics(rgb)
    mean_luma = float(gray.mean()) / 255.0
    std_luma = float(gray.std()) / 255.0
    white_frac = float((gray >= _WHITE_LUMA).mean())
    black_frac = float((gray <= _BLACK_LUMA).mean())
    spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    chroma_frac = float((spread > _CHROMA_SPREAD).mean())

    step = max(1, min(h, w) // 160)
    g = gray[::step, ::step]
    gx = float(np.abs(np.diff(g, axis=1)).mean()) if g.shape[1] > 1 else 0.0
    gy = float(np.abs(np.diff(g, axis=0)).mean()) if g.shape[0] > 1 else 0.0
    grad_mean = (gx + gy) * 0.5 / 255.0
    grad_h_ratio = gx / (gx + gy + 1e-6)
    hist, _ = np.histogram(g, bins=_HIST_BINS, range=(0.0, 256.0))
    total = float(hist.sum())
    if total > 0.0:
        probs = hist.astype(np.float64) / total
        nz = probs[probs > 0.0]
        entropy = float(-(nz * np.log2(nz)).sum()) / math.log2(_HIST_BINS)
    else:
        entropy = 0.0
    return (
        bm["plain_frac"],
        bm["seam_ink"],
        bm["max_seam_ink"],
        mean_luma,
        std_luma,
        white_frac,
        black_frac,
        chroma_frac,
        grad_mean,
        grad_h_ratio,
        entropy,
    )


def text_features(text: str, height: int, words: ocr.WordLists) -> tuple[float, ...]:
    """Return 8 OCR/text features matching the `info.json` text contract."""
    text_len = float(len(text))
    n_words = float(len(text.split())) if text else 0.0
    ascii_chars = sum(1 for c in text if c.isascii() and c.isalnum())
    ascii_ratio = ascii_chars / max(len(text), 1) if text else 0.0
    has_korean = 1.0 if ocr.HANGUL_RE.search(text) else 0.0
    has_cjk = 1.0 if _CJK_RE.search(text) else 0.0
    has_kw = 1.0 if (text and ocr.text_hits(text, height, words)) else 0.0
    has_sup = 1.0 if (text and ocr.is_suppressed(text, words)) else 0.0
    has_dom = (
        1.0
        if (text and auto_rules.domain_or_qr_junk(text, (), words, junk_domains.PURE_JUNK_DOMAINS) is not None)
        else 0.0
    )
    return (text_len, n_words, ascii_ratio, has_korean, has_cjk, has_kw, has_sup, has_dom)


def phash_features(key: str, series_key: str, index: decision_store.Index) -> tuple[float, float, float, float]:
    """Return (min_d_junk, min_d_content, n_junk_d10, n_content_d10) vs other series' non-ML `junk`/`content` rows."""
    sig = images.sig_from_str(key)
    if images.unsignable(sig):
        return float(_PHASH_MAX), float(_PHASH_MAX), 0.0, 0.0
    tiles, aspect = sig
    min_j, min_k = _PHASH_MAX, _PHASH_MAX
    nj10, nk10 = 0, 0
    for e in index.binned_sigs(len(tiles), aspect):
        if e.series_key == series_key or e.row.determiner == decision_store.ML:
            continue
        t, a = e.sig
        if abs(a - aspect) > images.ASPECT_TOLERANCE * max(a, aspect):
            continue
        d = max((x ^ y).bit_count() for x, y in zip(t, tiles, strict=True))
        if e.nature == "junk":
            min_j = min(min_j, d)
            if d <= _PHASH_NEAR:
                nj10 += 1
        elif e.nature == "content":
            min_k = min(min_k, d)
            if d <= _PHASH_NEAR:
                nk10 += 1
    return float(min_j), float(min_k), float(nj10), float(nk10)


def knn_matrix(
    e_q: NDArray[np.float32],
    code_q: NDArray[np.int64],
    bank_e: NDArray[np.float32],
    bank_y: NDArray[np.int8],
    code_b: NDArray[np.int64],
) -> NDArray[np.float32]:
    """Return the 7 leak-free cosine kNN features of each query (rows of `e_q`) against the bank.

    `code_q` and `code_b`: each row's series as a non-negative integer, equal for rows of 1 series (a query's series
    the bank lacks: any code no bank row has).

    Per query, over the bank's rows of other series: the max junk and content similarity, the mean of the top 3 of each
    (the max with fewer than 3), how many series hold a junk or content row at `_KNN_SIM_COUNT` or more, and max junk
    less max content. -1 for a max with no row.
    """
    n = e_q.shape[0]
    feats = np.tile(np.asarray(_KNN_NONE, dtype=np.float32), (n, 1))
    if n == 0 or bank_e.shape[0] == 0:
        return feats
    n_codes = int(code_b.max()) + 1
    for start in range(0, n, _KNN_CHUNK):
        sims = e_q[start : start + _KNN_CHUNK] @ bank_e.T
        other = code_b[None, :] != code_q[start : start + _KNN_CHUNK, None]
        cols: list[NDArray[np.float64]] = []
        for label in (1, 0):
            mask = other & (bank_y == label)[None, :]
            masked = np.where(mask, sims, np.float32(-np.inf))
            hits = mask.sum(axis=1)
            top = np.where(hits > 0, masked.max(axis=1).astype(np.float64), -1.0)
            k = min(_KNN_TOP_K, masked.shape[1])
            top_k = np.partition(masked, -k, axis=1)[:, -k:].astype(np.float64)
            mean_k = np.where(hits >= _KNN_TOP_K, top_k.sum(axis=1) / _KNN_TOP_K, top)
            rows, cols_near = np.nonzero(mask & (sims >= _KNN_SIM_COUNT))
            pairs = np.unique(rows * n_codes + code_b[cols_near])
            near_series = np.bincount(pairs // n_codes, minlength=len(sims)).astype(np.float64)
            cols += [top, mean_k, near_series]
        max_j, mean_j, ser_j, max_k, mean_k_, ser_k = cols
        feats[start : start + len(sims)] = np.stack(
            [max_j, max_k, mean_j, mean_k_, ser_j, ser_k, max_j - max_k], axis=1
        ).astype(np.float32)
    return feats


def knn_features(emb: NDArray[np.float32], series_key: str, bank: decision_store.EmbeddingBank) -> NDArray[np.float32]:
    """Return the 7 kNN features (`knn_matrix`) of 1 embedding of series `series_key` against the bank."""
    code = bank.code_of.get(series_key, -1)  # a series with no bank row: no row to leave out
    return knn_matrix(emb[None, :], np.array([code], dtype=np.int64), bank.matrix, bank.y, bank.codes)[0]


class TabularInput(NamedTuple):
    """Inputs to `tabular_vector` v3 (D6.2): unit kind, pixels, zone, `page_end`, OCR text, and pHash stats."""

    unit_kind: str
    pix: Pixels
    zone: str
    page_end: str | None
    text: str
    phash: tuple[float, float, float, float]
    has_info: bool = True


def tabular_vector(inp: TabularInput, words: ocr.WordLists) -> NDArray[np.float32]:
    """Assemble the 32-element v3 tabular feature vector (float32)."""
    w, h = inp.pix.width, inp.pix.height
    txt = text_features(inp.text, h, words)
    is_first_or_top = 1.0 if (inp.zone == "first" or inp.page_end == "top") else 0.0
    is_last_or_bottom = 1.0 if (inp.zone == "last" or inp.page_end == "bottom") else 0.0
    is_body = 1.0 if (inp.zone == "body" and inp.page_end is None) else 0.0
    vec = [
        float(KIND_TO_ID.get(inp.unit_kind, -1)),
        float(w),
        float(h),
        float(h / max(w, 1)),
        float(math.log1p(w * h)),
        *inp.pix.stats,
        1.0 if inp.has_info else 0.0,
        is_first_or_top,
        is_last_or_bottom,
        is_body,
        *txt,
        *inp.phash,
    ]
    return np.asarray(vec, dtype=np.float32)


def context_vector(
    rows: tuple[int, int] | None,
    height: int | None,
    removed: Sequence[tuple[int, int]],
    chapters: int | None,
    text: str,
) -> NDArray[np.float32]:
    """Return a unit's 7 context features, from what its `info.json` stores (SPEC "Junk decisions", the ML gate).

    rows: a strip block's [start, end) (None: a leaf or page_end unit); height: the chapter strip's rows (None: not
    known); removed: the removed ranges its context shows; chapters: the chapters showing it (None: not known). Gaps
    above and below to the nearest removed range (log1p; 0 when one overlaps the unit; -1 when none or no rows), the
    removed rows (log1p of their sum), rows to the strip's end and from its start (log1p; -1 without rows or height),
    log1p(chapters) (-1 when not known), and whether the text holds a domain or the word scan, discord, patreon or
    ko-fi.
    """
    feats = [-1.0] * CONTEXT_DIM
    if rows is not None:
        start, end = rows
        above = [start - e for _, e in removed if e <= start]
        below = [s - end for s, _ in removed if s >= end]
        overlap = any(s < end and e > start for s, e in removed)
        feats[0] = 0.0 if overlap else (math.log1p(min(above)) if above else -1.0)
        feats[1] = 0.0 if overlap else (math.log1p(min(below)) if below else -1.0)
        feats[4] = math.log1p(start)
        if height is not None:
            feats[3] = math.log1p(max(height - end, 0))
    feats[2] = math.log1p(sum(e - s for s, e in removed))
    if chapters is not None:
        feats[5] = math.log1p(chapters)
    feats[6] = 1.0 if _DOMAIN.search(text) else 0.0
    return np.asarray(feats, dtype=np.float32)


class TextModel(NamedTuple):
    """The bundle's text model: a character n-gram TF-IDF logistic regression (`text_score`)."""

    vocab: dict[str, int]  # n-gram -> column
    idf: NDArray[np.float64]
    coef: NDArray[np.float64]
    intercept: float


def text_ngrams(text: str) -> list[str]:
    """Return the text's character n-grams as scikit-learn's `char_wb` analyzer does (lowercased)."""
    lo, hi = TEXT_NGRAMS
    grams: list[str] = []
    for word in _WHITE_SPACES.sub(" ", text.lower()).split():
        w = f" {word} "
        for n in range(lo, hi + 1):
            offset = 0
            grams.append(w[offset : offset + n])
            while offset + n < len(w):
                offset += 1
                grams.append(w[offset : offset + n])
            if offset == 0:  # a padded word shorter than n: counted once
                break
    return grams


def text_score(text: str, model: TextModel) -> float:
    """Return the text model's junk probability of `text` (`NO_TEXT` for whitespace-only text).

    Sublinear tf (1 + log count) times idf, L2-normalised (a text of unknown n-grams only stays 0), dot the
    coefficients plus the intercept, through the logistic function: scikit-learn's TfidfVectorizer and
    LogisticRegression, parity-checked against them by the trainer.
    """
    if not text.strip():
        return NO_TEXT
    counts: dict[int, int] = {}
    for g in text_ngrams(text):
        col = model.vocab.get(g)
        if col is not None:
            counts[col] = counts.get(col, 0) + 1
    z = model.intercept
    if counts:
        cols = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
        tf = 1.0 + np.log(np.fromiter(counts.values(), dtype=np.float64, count=len(counts)))
        w = tf * model.idf[cols]
        w /= float(np.sqrt((w * w).sum()))
        z += float((w * model.coef[cols]).sum())
    return 1.0 / (1.0 + math.exp(-z))
