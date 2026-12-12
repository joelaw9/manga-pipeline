"""Pure feature extraction for the local ML junk classifier (SPEC "Junk decisions").

Shared 1:1 between runtime scoring (`ml_scorer.py`, `stages/junk.ml_eligible`) and offline training
(`scripts/train_junk_ml.py`) so train and serve compute identical features and eligibility. Imports no database,
workflow, or client modules.
"""

import math
import re
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from manga_pipeline import images, strip
from manga_pipeline.junk import auto_rules, junk_domains, ocr, store

FEATURE_VERSION = 1
HEAD_DIM = 40  # the head's input: 32 tabular, the CLIP linear probability and 7 kNN features
KINDS = ("block", "probe", "band", "page", "piece")
KIND_TO_ID: dict[str, int] = {k: i for i, k in enumerate(KINDS)}
SCORED_KINDS = ("block", "band", "page", "piece")  # the kinds the ML gate scores: never a probe

_KOREAN_RE = re.compile(r"[\uac00-\ud7a3]")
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
_KNN_NONE = (-1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0)  # no other-series row of either verdict


def scorable(kind: str, span: int | None, *, rest: bool) -> bool:
    """Whether a unit of this kind is one the ML gate scores, by its own shape (the rule's 1 owner).

    A block: its strip rows `span` (None: unknown) is at least `strip.MIN_EDGE_BLOCK_PX` (a shorter one is a short
    block) and at most `ocr.MAX_WEAK_PX`, and it is not the rest of a junk edge piece. Band, page and piece: always.
    """
    if kind not in SCORED_KINDS:
        return False
    if kind != "block":
        return True
    return span is not None and not rest and strip.MIN_EDGE_BLOCK_PX <= span <= ocr.MAX_WEAK_PX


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
    has_korean = 1.0 if _KOREAN_RE.search(text) else 0.0
    has_cjk = 1.0 if _CJK_RE.search(text) else 0.0
    has_kw = 1.0 if (text and ocr.text_hits(text, height, words)) else 0.0
    has_sup = 1.0 if (text and ocr.is_suppressed(text, words)) else 0.0
    has_dom = (
        1.0
        if (text and auto_rules.domain_or_qr_junk(text, (), words, junk_domains.PURE_JUNK_DOMAINS) is not None)
        else 0.0
    )
    return (text_len, n_words, ascii_ratio, has_korean, has_cjk, has_kw, has_sup, has_dom)


def phash_features(kind: str, key: str, series_key: str, index: store.Index) -> tuple[float, float, float, float]:
    """Return (min_d_junk, min_d_keep, n_junk_d10, n_keep_d10) against other series' active non-ML decisions."""
    if kind not in store.SIGNATURE_KINDS:
        return float(_PHASH_MAX), float(_PHASH_MAX), 0.0, 0.0
    sig = images.sig_from_str(key)
    if images.unsignable(sig):
        return float(_PHASH_MAX), float(_PHASH_MAX), 0.0, 0.0
    tiles, aspect = sig
    agree_kinds = store.AGREE_KINDS[kind]
    min_j, min_k = _PHASH_MAX, _PHASH_MAX
    nj10, nk10 = 0, 0
    for e in index.binned(agree_kinds, len(tiles), aspect):
        if e.series_key == series_key or e.row["decider"] == store.ML:
            continue
        t, a = e.sig
        if abs(a - aspect) > images.ASPECT_TOLERANCE * max(a, aspect):
            continue
        d = max((x ^ y).bit_count() for x, y in zip(t, tiles, strict=True))
        if e.verdict == "junk":
            min_j = min(min_j, d)
            if d <= _PHASH_NEAR:
                nj10 += 1
        else:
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

    Per query, over the bank's rows of other series: the max junk and keep similarity, the mean of the top 3 of each
    (the max with fewer than 3), how many series hold a junk or keep row at `_KNN_SIM_COUNT` or more, and max junk
    less max keep. -1 for a max with no row.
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


def knn_features(emb: NDArray[np.float32], series_key: str, bank: store.EmbeddingBank) -> NDArray[np.float32]:
    """Return the 7 kNN features (`knn_matrix`) of 1 embedding of series `series_key` against the bank."""
    code = bank.code_of.get(series_key, -1)  # a series with no bank row: no row to leave out
    return knn_matrix(emb[None, :], np.array([code], dtype=np.int64), bank.matrix, bank.y, bank.codes)[0]


class TabularInput(NamedTuple):
    """Inputs to `tabular_vector`: unit kind, its image's `Pixels`, edge location, join flag, OCR text, pHash stats."""

    kind: str
    pix: Pixels
    where: str
    is_joined: bool
    text: str
    phash: tuple[float, float, float, float]
    has_info: bool = True


def tabular_vector(inp: TabularInput, words: ocr.WordLists) -> NDArray[np.float32]:
    """Assemble the 32-element tabular feature vector (float32)."""
    w, h = inp.pix.width, inp.pix.height
    w_low = inp.where.lower()
    txt = text_features(inp.text, h, words)
    vec = [
        float(KIND_TO_ID[inp.kind]),
        float(w),
        float(h),
        float(h / max(w, 1)),
        float(math.log1p(w * h)),
        *inp.pix.stats,
        1.0 if inp.has_info else 0.0,
        1.0 if w_low in ("head", "top") else 0.0,
        1.0 if w_low in ("tail", "bottom") else 0.0,
        1.0 if inp.is_joined else 0.0,
        *txt,
        *inp.phash,
    ]
    return np.asarray(vec, dtype=np.float32)
