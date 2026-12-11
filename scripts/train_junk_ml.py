"""Offline trainer of the local ML junk gate's bundle (SPEC "Junk decisions"): CLIP-ViT-B/32 + LightGBM head.

Reads active non-`ml` decisions with images (`junk_decision`, `paths.candidates/decided/`), embeds their units with CLIP
into a cache (`--cache`; a later run with the same `--model-id` reads it and no database), reports held-out precision on
the newest 20% of series, and with `--out` writes a bundle (`ml_scorer.Manifest`) trained on every row. Read only, no
lock. Needs the `train` dependency group.

python -m scripts.train_junk_ml [--config PATH] [--cache DIR] [--out DIR] [--model-id ID]
"""

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple, Protocol

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from manga_pipeline import config, db
from manga_pipeline.junk import candidates, ml_features, ml_scorer, ocr, store

CACHE_DEFAULT = "state/ml-cache"
CLIP_REPO = "Xenova/clip-vit-base-patch32"
CLIP_HF_FILE = "onnx/vision_model_quantized.onnx"
CLIP_REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"  # serves sha256 583fd111…, clip_b32_v1's CLIP
CLIP_OUT_NAME = "clip_b32_int8.onnx"
HEAD_OUT_NAME = "junk_head.onnx"
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)
TRAIN_SHARE = 0.80  # the earliest series by first decision train; the rest test
BATCH_SIZE = 64
IO_WORKERS = 12
PROGRESS_BATCHES = 25
FOLDS = 5
LINEAR_ALPHA = 0.5  # 1 / C for C 2.0 (scikit-learn 1.10 replaces C with alpha; same results)
LINEAR_ITER = 500
KNN_NEAR = 0.85
KNN_CHUNK = 512  # queries per similarity matrix
TOP = 3  # the kNN top-k mean's k
CLS_RANK = 3  # a CLIP output of (batch, tokens, dim): the first token is the image embedding
PARITY_MAX = 1e-5
MIN_HITS = 20
JUNK_TARGETS = (0.998, 0.995, 0.99, 0.985)
KEEP_TARGETS = (0.98, 0.97, 0.96, 0.95)
REPORT_KINDS = ("block", "band", "page", "piece")
ROWS = """
SELECT id, series_key, kind, key, verdict, decider, decided_at, images,
       NULL::bigint AS superseded_by, NULL::bigint AS retired_by,
       NULL::text AS source, NULL::text AS chain, FALSE AS credit, FALSE AS bundle,
       NULL::bigint AS written_by
FROM junk_decision
WHERE superseded_by IS NULL AND retired_by IS NULL
  AND decider <> 'ml'
  AND kind IN ('block', 'probe', 'band', 'page', 'piece')
  AND verdict IN ('junk', 'keep')
  AND images IS NOT NULL
ORDER BY decided_at, id
"""

type F32 = NDArray[np.float32]
type F64 = NDArray[np.float64]
type I8 = NDArray[np.int8]
type Obj = NDArray[np.object_]


class ParityError(Exception):
    """The exported ONNX head disagrees with the LightGBM model it came from."""


class Named(Protocol):
    """A model input or output: its name (an onnxruntime NodeArg)."""

    @property
    def name(self) -> str:
        """Return the name."""
        ...


class ClipSession(Protocol):
    """The CLIP session the dataset build embeds with (an onnxruntime InferenceSession)."""

    def get_inputs(self) -> Sequence[Named]:
        """Return the model's inputs."""
        ...

    def get_outputs(self) -> Sequence[Named]:
        """Return the model's outputs."""
        ...

    def run(self, output_names: Sequence[str] | None, input_feed: dict[str, F32]) -> list[object]:
        """Return the named outputs for the inputs."""
        ...


class Bank(NamedTuple):
    """The kNN bank: embeddings, labels and series of the labelled rows."""

    e: F32
    y: I8
    series: Obj


class RowSource(NamedTuple):
    """Where a decision row's features come from: its decided folder root, the train-series pHash index, word lists."""

    decided_root: Path
    train_idx: store.Index
    words: ocr.WordLists


class Prepped(NamedTuple):
    """1 decision row ready to embed: its CLIP input, tabular features and join flag."""

    row: db.Row
    clip_in: F32
    tab: F32
    joined: int


class Dataset(NamedTuple):
    """The cached corpus: per row its tabular features, CLIP embedding, label, test flag, series, kind, join flag."""

    x_tab: F32
    e_all: F32
    y: I8
    is_test: I8
    series: Obj
    kinds: Obj
    is_joined: I8


def out(line: str) -> None:
    """Write 1 report line."""
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


def wilson_lb(k: int, n: int, z: float = 1.6449) -> float:
    """Return the Wilson lower bound of k successes in n (0 for n 0)."""
    if n == 0:
        return 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, (center - rad) / denom)


def sha256_file(path: Path) -> str:
    """Return the file's sha256 hex digest."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_clip_224(path: Path) -> tuple[NDArray[np.uint8], F32] | None:
    """Return the image's RGB pixels and its normalised 224x224 CLIP input, or None for an unreadable image."""
    try:
        with Image.open(path) as im:
            rgb_im = im.convert("RGB")
            rgb = np.asarray(rgb_im, dtype=np.uint8)
            resized = rgb_im.resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
            return rgb, ((arr - CLIP_MEAN) / CLIP_STD).astype(np.float32)
    except (OSError, ValueError):
        return None


def pick_threshold_high(probs: F64, y_true: I8, target_prec: float, min_hits: int = MIN_HITS) -> float:
    """Return the lowest probability whose hits at or above it reach target_prec junk precision (1.01: none)."""
    order = np.argsort(-probs)
    tp = 0
    best_t = 1.01
    for i, idx in enumerate(order, 1):
        if y_true[idx] == 1:
            tp += 1
        if i >= min_hits and tp / i >= target_prec:
            best_t = float(probs[idx])
    return best_t


def pick_threshold_low(probs: F64, y_true: I8, target_prec: float, min_hits: int = MIN_HITS) -> float:
    """Return the highest probability whose hits at or below it reach target_prec keep precision (-0.01: none)."""
    order = np.argsort(probs)
    tn = 0
    best_t = -0.01
    for i, idx in enumerate(order, 1):
        if y_true[idx] == 0:
            tn += 1
        if i >= min_hits and tn / i >= target_prec:
            best_t = float(probs[idx])
    return best_t


def knn_matrix_features(e_q: F32, ser_q: Obj, bank: Bank) -> F32:
    """Return the 7 leak-free kNN features of each query against the bank's other-series rows."""
    e_b, y_b, ser_b = bank
    chunk = KNN_CHUNK
    n = len(e_q)
    feats = np.zeros((n, 7), dtype=np.float32)
    j_mask = y_b == 1
    k_mask = y_b == 0
    for i in range(0, n, chunk):
        eq = e_q[i : i + chunk]
        sq = ser_q[i : i + chunk]
        sims = eq @ e_b.T
        for j in range(len(eq)):
            srow = sims[j]
            other = ser_b != sq[j]
            jm = j_mask & other
            km = k_mask & other
            sj = srow[jm]
            sk = srow[km]
            max_j = float(sj.max()) if len(sj) else -1.0
            max_k = float(sk.max()) if len(sk) else -1.0
            t3j = float(np.partition(sj, -TOP)[-TOP:].mean()) if len(sj) >= TOP else max_j
            t3k = float(np.partition(sk, -TOP)[-TOP:].mean()) if len(sk) >= TOP else max_k
            nj_ser = len(set(ser_b[jm & (srow >= KNN_NEAR)]))
            nk_ser = len(set(ser_b[km & (srow >= KNN_NEAR)]))
            feats[i + j] = [max_j, max_k, t3j, t3k, float(nj_ser), float(nk_ser), max_j - max_k]
    return feats


def prep_row(row: db.Row, src: RowSource) -> Prepped | None:
    """Return the row's CLIP input and tabular features from its decided folder, or None for an unreadable unit."""
    img_dir = src.decided_root / str(row["images"])
    res = load_clip_224(img_dir / "unit.png")
    if res is None:
        return None
    rgb, clip_in = res
    has_info = False
    where = ""
    text = ""
    if (img_dir / "info.json").is_file():
        try:
            info = candidates.read_info(img_dir)
            has_info = True
            pos = info.get("position")
            where = str(pos.get("where", "")) if pos is not None else ""
            text = str(info.get("text") or "")
        except (OSError, ValueError):
            pass
    phash = ml_features.phash_features(row["kind"], row["key"], row["series_key"], src.train_idx)
    tab = ml_features.tabular_vector(
        ml_features.TabularInput(
            kind=row["kind"],
            rgb=rgb,
            where=where,
            is_joined=False,  # as serving passes it: no decided info.json holds a join
            text=text,
            phash=phash,
            has_info=has_info,
        ),
        src.words,
    )
    return Prepped(row, clip_in, tab, 0)


def _batches(rows: Sequence[db.Row]) -> Iterator[tuple[int, Sequence[db.Row]]]:
    for start in range(0, len(rows), BATCH_SIZE):
        yield start, rows[start : start + BATCH_SIZE]


def build_dataset(rows: Sequence[db.Row], train_series: set[str], src: RowSource, sess: ClipSession) -> Dataset:
    """Embed every readable row with CLIP; embeddings are kept as float16, as the cache stores them."""
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    out_name = "image_embeds" if "image_embeds" in out_names else out_names[0]
    x_list: list[F32] = []
    e_list: list[NDArray[np.float16]] = []
    y_list: list[int] = []
    te_list: list[int] = []
    ser_list: list[str] = []
    kind_list: list[str] = []
    join_list: list[int] = []
    t1 = time.perf_counter()

    def prep(row: db.Row) -> Prepped | None:
        return prep_row(row, src)

    with ThreadPoolExecutor(max_workers=IO_WORKERS) as pool:
        for start, chunk in _batches(rows):
            prepped = [item for item in pool.map(prep, chunk) if item is not None]
            if not prepped:
                continue
            x_clip = np.stack([item.clip_in for item in prepped], axis=0)
            arr = np.asarray(sess.run([out_name], {in_name: x_clip})[0], dtype=np.float32)
            vecs = arr[:, 0, :] if arr.ndim == CLS_RANK else arr
            vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)
            for item, emb in zip(prepped, vecs, strict=True):
                x_list.append(item.tab)
                e_list.append(emb.astype(np.float16))
                y_list.append(1 if item.row["verdict"] == "junk" else 0)
                te_list.append(0 if item.row["series_key"] in train_series else 1)
                ser_list.append(item.row["series_key"])
                kind_list.append(item.row["kind"])
                join_list.append(item.joined)
            if (start // BATCH_SIZE) % PROGRESS_BATCHES == 0 and start > 0:
                dt = time.perf_counter() - t1
                out(f"  processed {start}/{len(rows)} ({dt:.1f}s, {dt / start * 1000:.1f} ms/img)")
    return Dataset(
        np.stack(x_list, axis=0).astype(np.float32),
        np.stack(e_list, axis=0).astype(np.float32),
        np.array(y_list, dtype=np.int8),
        np.array(te_list, dtype=np.int8),
        np.array(ser_list, dtype=object),
        np.array(kind_list, dtype=object),
        np.array(join_list, dtype=np.int8),
    )


def save_dataset(path: Path, ds: Dataset) -> None:
    """Write the cache (embeddings as float16) through `<name>.part`, so a cut-short write leaves no cache."""
    part = path.with_name(f"{path.name}.part")
    with part.open("wb") as f:
        np.savez_compressed(
            f,
            X_tab=ds.x_tab,
            E_all=ds.e_all.astype(np.float16),
            y=ds.y,
            is_test=ds.is_test,
            series=ds.series,
            kinds=ds.kinds,
            is_joined=ds.is_joined,
        )
    part.replace(path)


def load_dataset(path: Path) -> Dataset:
    """Read the cache (embeddings back as float32)."""
    with np.load(path, allow_pickle=True) as d:
        return Dataset(
            np.asarray(d["X_tab"], dtype=np.float32),
            np.asarray(d["E_all"]).astype(np.float32),
            np.asarray(d["y"], dtype=np.int8),
            np.asarray(d["is_test"], dtype=np.int8),
            np.asarray(d["series"], dtype=object),
            np.asarray(d["kinds"], dtype=object),
            np.asarray(d["is_joined"], dtype=np.int8),
        )


def load_rows(cfg: config.Config) -> list[db.Row]:
    """Return the active non-`ml` junk and keep decisions with images, oldest first, in 1 snapshot."""
    t0 = time.perf_counter()
    with db.read_only_snapshot(cfg) as conn:
        rows = conn.execute(ROWS).fetchall()
    out(f"Loaded {len(rows)} active non-ML rows with images in {time.perf_counter() - t0:.1f}s")
    return rows


def train_series_of(rows: Sequence[db.Row]) -> set[str]:
    """Return the earliest TRAIN_SHARE of series by first decision (the rest test: no series in both)."""
    series_first: dict[str, str] = {}
    for r in rows:
        sk: str = r["series_key"]
        if sk not in series_first:
            series_first[sk] = str(r["decided_at"])
    ordered = sorted(series_first, key=lambda s: series_first[s])
    cut = int(len(ordered) * TRAIN_SHARE)
    out(f"Series split: {cut} train, {len(ordered) - cut} test (0 overlap)")
    return set(ordered[:cut])


def classifier() -> lgb.LGBMClassifier:
    """Return the head's LightGBM classifier, untrained."""
    return lgb.LGBMClassifier(
        objective="binary",
        metric="binary_logloss",
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_estimators=600,
        random_state=42,
        verbose=-1,
        n_jobs=4,
    )


def linear() -> LogisticRegression:
    """Return the CLIP linear probe, untrained."""
    return LogisticRegression(alpha=LINEAR_ALPHA, max_iter=LINEAR_ITER)


def oof_linear(e: F32, y: I8, groups: Obj) -> F32:
    """Return the linear probe's out-of-fold probabilities by series fold."""
    oof = np.zeros(len(y), dtype=np.float32)
    for ti, vi in GroupKFold(n_splits=FOLDS).split(e, y, groups):
        oof[vi] = linear().fit(e[ti], y[ti]).predict_proba(e[vi])[:, 1]
    return oof


def oof_head(x: F32, y: I8, groups: Obj) -> F64:
    """Return the head's out-of-fold probabilities by series fold."""
    oof = np.zeros(len(y), dtype=np.float64)
    for ti, vi in GroupKFold(n_splits=FOLDS).split(x, y, groups):
        oof[vi] = classifier().fit(x[ti], y[ti]).predict_proba(x[vi])[:, 1]
    return oof


def head_onnx(clf: lgb.LGBMClassifier, width: int) -> bytes:
    """Return the head exported as ONNX (probabilities as a plain tensor)."""
    model = convert_lightgbm(clf, initial_types=[("input", FloatTensorType([None, width]))], zipmap=False)
    return model.SerializeToString()


def check_parity(head_bytes: bytes, x: F32, probs: F64) -> None:
    """Raise ParityError unless the ONNX head gives the LightGBM probabilities within PARITY_MAX."""
    head_sess = ort.InferenceSession(head_bytes, providers=["CPUExecutionProvider"])
    probs_onnx = np.asarray(head_sess.run(None, {"input": x})[1], dtype=np.float64)[:, 1]
    max_diff = float(np.max(np.abs(probs_onnx - probs)))
    out(f"\nONNX export parity max |p_onnx - p_lgb| = {max_diff:.2e} (target < 1e-5)")
    if not max_diff < PARITY_MAX:
        msg = f"ONNX parity failed: {max_diff}"
        raise ParityError(msg)


def _by_kind(hit: NDArray[np.bool_], y_te: I8, k_te: Obj, label: int) -> str:
    return " ".join(
        f"{k}:{int((y_te[hit & (k_te == k)] == label).sum())}/{int((hit & (k_te == k)).sum())}"
        for k in REPORT_KINDS
        if (hit & (k_te == k)).sum()
    )


def evaluate(ds: Dataset) -> None:
    """Train on the train series and report held-out precision on the test series' eligible units."""
    tr, te = ds.is_test == 0, ds.is_test == 1
    x_tr, y_tr, g_tr, e_tr = ds.x_tab[tr], ds.y[tr], ds.series[tr], ds.e_all[tr]
    x_te, y_te, g_te, e_te = ds.x_tab[te], ds.y[te], ds.series[te], ds.e_all[te]
    k_te, j_te = ds.kinds[te], ds.is_joined[te]
    out(f"Split counts: train={len(y_tr)} (junk={(y_tr == 1).sum()}), test={len(y_te)} (junk={(y_te == 1).sum()})")

    oof_lin = oof_linear(e_tr, y_tr, g_tr)
    prob_lin_te = linear().fit(e_tr, y_tr).predict_proba(e_te)[:, 1].astype(np.float32)

    out("Computing leak-free kNN features...")
    t_knn = time.perf_counter()
    bank = Bank(e_tr, y_tr, g_tr)
    knn_tr = knn_matrix_features(e_tr, g_tr, bank)
    knn_te = knn_matrix_features(e_te, g_te, bank)
    out(f"kNN done in {time.perf_counter() - t_knn:.1f}s")

    x_tr_f = np.hstack([x_tr, oof_lin[:, None], knn_tr]).astype(np.float32)
    x_te_f = np.hstack([x_te, prob_lin_te[:, None], knn_te]).astype(np.float32)
    oof = oof_head(x_tr_f, y_tr, g_tr)
    clf_eval = classifier().fit(x_tr_f, y_tr)
    probs_te = clf_eval.predict_proba(x_te_f)[:, 1]
    check_parity(head_onnx(clf_eval, x_tr_f.shape[1]), x_te_f, probs_te)

    # Eligible: block unjoined <= MAX_WEAK_PX, band, page, piece; never probe
    elig = (k_te != "probe") & ~((k_te == "block") & ((j_te == 1) | (x_te[:, 2] > ocr.MAX_WEAK_PX)))
    out(f"\n================ FULL-CORPUS (~38k) TEST RESULTS (n={len(y_te)}, eligible={elig.sum()}) ================")
    auc_all = roc_auc_score(y_te, probs_te)
    auc_elig = roc_auc_score(y_te[elig], probs_te[elig])
    out(f"Test ROC-AUC (all): {auc_all:.5f}  |  Eligible: {auc_elig:.5f}")

    out("\n--- Auto-JUNK on ELIGIBLE unseen-series items ---")
    for target in JUNK_TARGETS:
        t = pick_threshold_high(oof, y_tr, target)
        m = (probs_te >= t) & elig
        n_hit = int(m.sum())
        ok = int((y_te[m] == 1).sum())
        tot = int((y_te[elig] == 1).sum())
        prec = 100.0 * ok / n_hit if n_hit else 0.0
        lb = 100.0 * wilson_lb(ok, n_hit)
        out(
            f"  OOF>={target * 100:5.1f}% (t={t:.4f}) | {ok:4d}/{n_hit:4d} ({prec:5.2f}%, LB {lb:5.2f}%, "
            f"{n_hit - ok:2d} FP) rec {100 * ok / max(tot, 1):5.1f}% | {_by_kind(m, y_te, k_te, 1)}"
        )

    out("\n--- Auto-KEEP on ELIGIBLE unseen-series items ---")
    for target in KEEP_TARGETS:
        t = pick_threshold_low(oof, y_tr, target)
        m = (probs_te <= t) & elig
        n_hit = int(m.sum())
        ok = int((y_te[m] == 0).sum())
        tot = int((y_te[elig] == 0).sum())
        prec = 100.0 * ok / n_hit if n_hit else 0.0
        lb = 100.0 * wilson_lb(ok, n_hit)
        out(
            f"  OOF>={target * 100:5.1f}% (t={t:.4f}) | {ok:4d}/{n_hit:4d} ({prec:5.2f}%, LB {lb:5.2f}%, "
            f"{n_hit - ok:2d} err) rec {100 * ok / max(tot, 1):5.1f}% | {_by_kind(m, y_te, k_te, 0)}"
        )


def write_bundle(ds: Dataset, dest: Path, model_id: str, targets: tuple[float, float], clip_src: Path) -> None:
    """Train on every row and write the bundle: CLIP, head and manifest, thresholds from all-row OOF.

    targets: (junk, keep) OOF precision targets.
    """
    out(f"\nTraining final deployment bundle on all {len(ds.y)} items -> {dest}")
    oof_lin_all = oof_linear(ds.e_all, ds.y, ds.series)
    lr_final = linear().fit(ds.e_all, ds.y)
    knn_all = knn_matrix_features(ds.e_all, ds.series, Bank(ds.e_all, ds.y, ds.series))
    x_all_f = np.hstack([ds.x_tab, oof_lin_all[:, None], knn_all]).astype(np.float32)
    oof_all = oof_head(x_all_f, ds.y, ds.series)
    clf_final = classifier().fit(x_all_f, ds.y)
    junk_t = pick_threshold_high(oof_all, ds.y, targets[0])
    keep_t = pick_threshold_low(oof_all, ds.y, targets[1])

    dest.mkdir(parents=True, exist_ok=True)
    clip_dst = dest / CLIP_OUT_NAME
    head_dst = dest / HEAD_OUT_NAME
    clip_dst.write_bytes(clip_src.read_bytes())
    head_dst.write_bytes(head_onnx(clf_final, x_all_f.shape[1]))
    manifest: ml_scorer.Manifest = {
        "model_id": model_id,
        "feature_version": ml_features.FEATURE_VERSION,
        "clip_file": CLIP_OUT_NAME,
        "clip_sha256": sha256_file(clip_dst),
        "head_file": HEAD_OUT_NAME,
        "head_sha256": sha256_file(head_dst),
        "junk_threshold": junk_t,
        "keep_threshold": keep_t,
        "linear_weights": [float(v) for v in lr_final.coef_[0].tolist()],
        "linear_bias": float(lr_final.intercept_[0]),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (dest / ml_scorer.MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    out(f"Wrote bundle to {dest}: junk_t={junk_t:.4f}, keep_t={keep_t:.4f}")


def dataset(cfg: config.Config, cache_file: Path, clip: Path) -> Dataset:
    """Return the cached corpus, building and caching it from the database and decided folders when absent."""
    if cache_file.exists():
        out(f"Loading cached full dataset {cache_file}...")
        return load_dataset(cache_file)
    rows = load_rows(cfg)
    train_series = train_series_of(rows)
    train_idx = store.index_of([r for r in rows if r["series_key"] in train_series])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 0  # all cores for offline batch embedding
    opts.inter_op_num_threads = 0
    sess = ort.InferenceSession(str(clip), sess_options=opts, providers=["CPUExecutionProvider"])
    src = RowSource(
        config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED, train_idx, ocr.word_lists(cfg["junk"])
    )
    t1 = time.perf_counter()
    ds = build_dataset(rows, train_series, src, sess)
    save_dataset(cache_file, ds)
    out(f"Cached {len(ds.y)} full-corpus items to {cache_file} in {time.perf_counter() - t1:.1f}s")
    return ds


def main(argv: list[str] | None = None) -> int:
    """Train, report and optionally write a bundle; exit 1 on an ONNX parity failure, 2 on a bad config."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="Path to config.yaml")
    ap.add_argument("--cache", type=Path, default=None, help=f"Cache folder (default {CACHE_DEFAULT})")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for model bundle")
    ap.add_argument("--model-id", default="clip_b32_v1")
    ap.add_argument("--keep-oof-target", type=float, default=0.95)
    ap.add_argument("--junk-oof-target", type=float, default=0.995)
    args = ap.parse_args(argv)
    try:
        cfg = config.init(args.config)
    except config.ConfigError as e:
        sys.stderr.write(f"{e}\n")
        return 2
    cache_dir: Path = args.cache if args.cache is not None else config.abs_path(CACHE_DEFAULT)
    cache_dir.mkdir(parents=True, exist_ok=True)
    clip = Path(hf_hub_download(repo_id=CLIP_REPO, filename=CLIP_HF_FILE, revision=CLIP_REVISION))
    out(f"CLIP ONNX ready: {clip} ({clip.stat().st_size / 1e6:.1f} MB)")
    try:
        ds = dataset(cfg, cache_dir / f"full_dataset_{args.model_id}.npz", clip)
        evaluate(ds)
        if args.out is not None:
            write_bundle(ds, args.out, args.model_id, (args.junk_oof_target, args.keep_oof_target), clip)
    except ParityError as e:
        sys.stderr.write(f"{e}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
