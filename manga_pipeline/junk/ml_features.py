"""Pure feature extraction for the local ML junk classifier (SPEC "Junk decisions").

Shared 1:1 between runtime scoring (`ml_scorer.py`) and offline training (`agent-workspace/train_junk_ml.py`) so
train and serve compute identical features with zero skew. Imports no database, workflow, or client modules.
"""

import math
import re
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from manga_pipeline import images
from manga_pipeline.junk import auto_rules, junk_domains, ocr, store

FEATURE_VERSION = 1
HEAD_DIM = 40  # the head's input: 32 tabular, the CLIP linear probability and 7 kNN features
KINDS = ("block", "probe", "band", "page", "piece")
KIND_TO_ID: dict[str, int] = {k: i for i, k in enumerate(KINDS)}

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


def knn_features(
    emb: NDArray[np.float32],
    series_key: str,
    bank: store.EmbeddingBank,
) -> tuple[float, float, float, float, float, float, float]:
    """Return 7 leak-free cosine kNN features against other series' active non-ML embeddings."""
    if bank.matrix.shape[0] == 0:
        return (-1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0)
    sims = bank.matrix @ emb
    junk_sims: list[float] = []
    keep_sims: list[float] = []
    junk_ser: set[str] = set()
    keep_ser: set[str] = set()
    for s_val, verd, sk in zip(sims.tolist(), bank.verdicts, bank.series, strict=True):
        if sk == series_key:
            continue
        sim = float(s_val)
        if verd == "junk":
            junk_sims.append(sim)
            if sim >= _KNN_SIM_COUNT:
                junk_ser.add(sk)
        else:
            keep_sims.append(sim)
            if sim >= _KNN_SIM_COUNT:
                keep_ser.add(sk)
    max_j = max(junk_sims) if junk_sims else -1.0
    max_k = max(keep_sims) if keep_sims else -1.0
    top3_j = _top_mean(junk_sims, _KNN_TOP_K, max_j)
    top3_k = _top_mean(keep_sims, _KNN_TOP_K, max_k)
    return (max_j, max_k, top3_j, top3_k, float(len(junk_ser)), float(len(keep_ser)), max_j - max_k)


def _top_mean(values: Sequence[float], k: int, fallback: float) -> float:
    if len(values) < k:
        return fallback
    top = sorted(values, reverse=True)[:k]
    return sum(top) / k


class TabularInput(NamedTuple):
    """Inputs to `tabular_vector`: unit kind, RGB image, edge location, join flag, OCR text, pHash stats."""

    kind: str
    rgb: NDArray[np.uint8]
    where: str
    is_joined: bool
    text: str
    phash: tuple[float, float, float, float]
    has_info: bool = True


def tabular_vector(inp: TabularInput, words: ocr.WordLists) -> NDArray[np.float32]:
    """Assemble the 32-element tabular feature vector (float32)."""
    h, w = inp.rgb.shape[:2]
    w_low = inp.where.lower()
    pix = pixel_features(inp.rgb)
    txt = text_features(inp.text, h, words)
    vec = [
        float(KIND_TO_ID[inp.kind]),
        float(w),
        float(h),
        float(h / max(w, 1)),
        float(math.log1p(w * h)),
        *pix,
        1.0 if inp.has_info else 0.0,
        1.0 if w_low in ("head", "top") else 0.0,
        1.0 if w_low in ("tail", "bottom") else 0.0,
        1.0 if inp.is_joined else 0.0,
        *txt,
        *inp.phash,
    ]
    return np.asarray(vec, dtype=np.float32)
