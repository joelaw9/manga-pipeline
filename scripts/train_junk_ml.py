"""Offline trainer of the local ML junk gate's bundle (SPEC "Junk decisions"): CLIP-ViT-B/32 + LightGBM head.

Reads the active non-`ml` junk and keep decisions of the scored kinds in 1 snapshot: those with images
(`paths.candidates/decided/`) are trained on, all of them are the pHash index, as serving's store index holds them.
Each readable unit's pixel statistics, `info.json` fields and CLIP embedding go into a cache (`--cache`), named by the
CLIP revision, the cache layout and the training rows, so a later run on the same rows embeds nothing. The tabular
features are built after load. Reports held-out precision on the newest 20% of series: junk on the units the ML
gate scores (`ml_features.scorable`), keep on those of them Auto-KEEP acts on (`Corpus.acted_like`), and with
`--out` writes a bundle (`ml_scorer.Manifest`) trained on every row: built in `<out>.part/`, loaded by
`ml_scorer.open_bundle` as the program loads it, then renamed. The model id is the `--out` folder's name. The
held-out report also trains the 40-input head of feature version 1 (no context, no text score) on the same split and
compares the 2 at its auto-keep and auto-junk counts.
Read only, no lock. Needs the `train` dependency group.

python -m scripts.train_junk_ml [--config PATH] [--cache DIR] [--rebuild-cache] [--out DIR]
                                [--keep-oof-target F] [--junk-oof-target F]
"""

import argparse
import hashlib
import json
import shutil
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from manga_pipeline import config, db, page_crop, page_removal, status, strip_cut
from manga_pipeline.db import sql
from manga_pipeline.junk import candidates, ml_features, ml_scorer, ocr, page_units, store

CACHE_DEFAULT = "state/ml-cache"
CLIP_REPO = "Xenova/clip-vit-base-patch32"
CLIP_HF_FILE = "onnx/vision_model_quantized.onnx"
CLIP_REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"  # serves sha256 583fd111…, clip_b32_v1's CLIP
CLIP_OUT_NAME = "clip_b32_int8.onnx"
HEAD_OUT_NAME = "junk_head.onnx"
TEXT_OUT_NAME = "text_model.npz"
CACHE_VERSION = 3  # the cache's layout: raise it when the fields it stores change
TRAIN_SHARE = 0.80  # the earliest series by first decision train; the rest test
BATCH_SIZE = 64
IO_WORKERS = 12
PROGRESS_BATCHES = 25
FOLDS = 5
LINEAR_ALPHA = 0.5  # 1 / C for C 2.0 (scikit-learn 1.10 replaces C with alpha; same results)
LINEAR_ITER = 500
TEXT_MIN_DF = 3  # the text model's n-grams: those in at least 3 training texts
TEXT_ITER = 2000  # the text model's logistic regression (alpha LINEAR_ALPHA)
CLS_RANK = 3  # a CLIP output of (batch, tokens, dim): the first token is the image embedding
PARITY_MAX = 1e-5
MIN_HITS = 20
JUNK_TARGETS = (0.998, 0.995, 0.99, 0.985)
KEEP_TARGETS = (0.98, 0.97, 0.96, 0.95)
# junk_decision.source of a rewrite's --decide: its info.json context (chapters 1, nothing removed, a published file's
# rows) is not a candidate's, so its 7 context features are unknown (-1) in training
REWRITE_SOURCES = (page_crop.SOURCE, page_removal.SOURCE, strip_cut.SOURCE)
KEEP_SKIPPED_REASONS = (  # reasons of units Auto-KEEP never acts on: an own-series semantic hit, a person's
    ml_scorer.OWN_SEMANTIC_REASON,  # offer or band cut (never scored), a rewrite's --decide (no candidate)
    page_units.OFFERED,
    page_units.CUT_BAND,
    *REWRITE_SOURCES,
)
TODAY_KEEP = 0.95  # the keep rule before acted-like picking (eligible rows, 0.95): the report's comparison line
REPORT_KINDS = ("block", "band", "page", "piece")
ROWS = """
SELECT id, series_key, kind, key, verdict, decider, decided_at, images,
       NULL::bigint AS superseded_by, NULL::bigint AS retired_by,
       source, NULL::text AS chain, FALSE AS credit, FALSE AS bundle,
       NULL::bigint AS written_by
FROM junk_decision
WHERE superseded_by IS NULL AND retired_by IS NULL
  AND decider <> 'ml'
  AND kind IN ('block', 'probe', 'band', 'page', 'piece')
  AND verdict IN ('junk', 'keep')
ORDER BY decided_at, id
"""

type F32 = NDArray[np.float32]
type F64 = NDArray[np.float64]
type I8 = NDArray[np.int8]
type I32 = NDArray[np.int32]
type I64 = NDArray[np.int64]
type Mask = NDArray[np.bool_]
type Obj = NDArray[np.object_]


class ParityError(Exception):
    """The exported ONNX head disagrees with the LightGBM model it came from."""


class BundleError(Exception):
    """The bundle written is one the program refuses to load (`ml_scorer.open_bundle`)."""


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


class Unit(NamedTuple):
    """What the cache keeps of 1 decision row's unit: its id, pixels and `info.json` fields."""

    row_id: int
    pix: ml_features.Pixels
    text: str
    where: str
    has_info: bool
    rows: tuple[int, int]  # the stored strip rows [start, end), (-1, -1) when none are stored
    height: int  # the chapter strip's height in rows, -1 when none is stored
    removed: tuple[tuple[int, int], ...]  # the removed ranges its context shows
    chapters: int  # the chapters showing the unit when it was a candidate, -1 when none is stored
    rest: bool
    keep_skipped: bool  # its reason marks a unit Auto-KEEP never acts on (KEEP_SKIPPED_REASONS)


class Prepped(NamedTuple):
    """1 decision row ready to embed: what the cache keeps, and its CLIP input batch of 1 (dropped once embedded)."""

    unit: Unit
    clip_in: F32


class Cached(NamedTuple):
    """The cache: per readable training row its id, pixels, `info.json` fields and CLIP embedding."""

    ids: I64
    stats: F32  # (n, 11) ml_features.pixel_features
    size: I32  # (n, 2) width, height
    text: Obj
    where: Obj
    has_info: I8
    rows: I32  # (n, 2) [start, end); -1: none stored
    height: I32  # -1: none stored
    removed: Obj  # per row a tuple of (start, end) ranges
    chapters: I32  # -1: none stored
    rest: I8
    keep_skipped: I8
    emb: F32


class Corpus(NamedTuple):
    """The cached rows with what the decision rows give them: kind, key, series, label, eligibility and split."""

    cached: Cached
    kinds: Obj
    keys: Obj
    series: Obj
    y: I8
    eligible: Mask
    acted_like: Mask  # eligible rows Auto-KEEP would act on: the keep threshold is picked on these
    is_test: Mask
    no_context: Mask  # rows written by a rewrite's --decide (REWRITE_SOURCES): context unknown


def out(line: str) -> None:
    """Write 1 report line."""
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


def sha256_file(path: Path) -> str:
    """Return the file's sha256 hex digest."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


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


def prep_row(row: db.Row, decided_root: Path) -> Prepped | None:
    """Return the row's CLIP input, pixels and `info.json` fields from its decided folder (None: unreadable unit)."""
    img_dir = decided_root / str(row["images"])
    try:
        with Image.open(img_dir / "unit.png") as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    has_info, where, text, rest, keep_skipped = False, "", "", False, False
    rows, height, removed, chapters = (-1, -1), -1, (), -1
    if (img_dir / "info.json").is_file():
        try:
            info = candidates.read_info(img_dir)
        except (OSError, ValueError):
            info = None
        if info is not None:
            has_info = True
            pos = info.get("position")
            if pos is not None:
                where = str(pos.get("where", ""))
                stored = pos.get("rows")  # a strip unit's [start, end)
                if stored:
                    rows = (int(stored[0]), int(stored[1]))
            text = str(info.get("text") or "")
            reason = str(info.get("reason") or "")
            rest = candidates.REST_REASON in reason
            keep_skipped = any(r in reason for r in KEEP_SKIPPED_REASONS)
            try:
                removed = tuple((int(e["start"]), int(e["end"])) for e in info.get("removed") or ())
                chapters = int(info.get("chapters", -1))
                height = int(pos.get("height", -1)) if pos is not None else -1
            except (KeyError, TypeError, ValueError) as err:
                msg = f"{img_dir / 'info.json'}: malformed field ({err!r})"
                raise ValueError(msg) from err
    unit = Unit(
        int(row["id"]),
        ml_features.pixels(rgb),
        text,
        where,
        has_info,
        rows,
        height,
        removed,
        chapters,
        rest,
        keep_skipped,
    )
    return Prepped(unit, ml_scorer.prep_clip(rgb))


def _batches(rows: Sequence[db.Row]) -> Iterator[tuple[int, Sequence[db.Row]]]:
    for start in range(0, len(rows), BATCH_SIZE):
        yield start, rows[start : start + BATCH_SIZE]


def build_cache(rows: Sequence[db.Row], decided_root: Path, sess: ClipSession) -> Cached:
    """Read and embed every readable row; embeddings are kept as float16, as the cache stores them."""
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    out_name = "image_embeds" if "image_embeds" in out_names else out_names[0]
    items: list[Unit] = []
    embs: list[NDArray[np.float16]] = []
    t1 = time.perf_counter()

    def prep(row: db.Row) -> Prepped | None:
        return prep_row(row, decided_root)

    with ThreadPoolExecutor(max_workers=IO_WORKERS) as pool:
        for start, chunk in _batches(rows):
            prepped = [item for item in pool.map(prep, chunk) if item is not None]
            if not prepped:
                continue
            x_clip = np.concatenate([item.clip_in for item in prepped], axis=0)
            arr = np.asarray(sess.run([out_name], {in_name: x_clip})[0], dtype=np.float32)
            vecs = arr[:, 0, :] if arr.ndim == CLS_RANK else arr
            vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)
            items += [item.unit for item in prepped]  # the CLIP inputs go with the batch
            embs += [emb.astype(np.float16) for emb in vecs]
            if (start // BATCH_SIZE) % PROGRESS_BATCHES == 0 and start > 0:
                dt = time.perf_counter() - t1
                out(f"  processed {start}/{len(rows)} ({dt:.1f}s, {dt / start * 1000:.1f} ms/img)")
    if not items:
        msg = f"none of the {len(rows)} training rows has a readable unit"
        raise ValueError(msg)
    return Cached(
        np.array([i.row_id for i in items], dtype=np.int64),
        np.array([i.pix.stats for i in items], dtype=np.float32),
        np.array([(i.pix.width, i.pix.height) for i in items], dtype=np.int32),
        np.array([i.text for i in items], dtype=object),
        np.array([i.where for i in items], dtype=object),
        np.array([i.has_info for i in items], dtype=np.int8),
        np.array([i.rows for i in items], dtype=np.int32),
        np.array([i.height for i in items], dtype=np.int32),
        object_array([i.removed for i in items]),
        np.array([i.chapters for i in items], dtype=np.int32),
        np.array([i.rest for i in items], dtype=np.int8),
        np.array([i.keep_skipped for i in items], dtype=np.int8),
        np.stack(embs, axis=0).astype(np.float32),
    )


def object_array(values: Sequence[tuple[tuple[int, int], ...]]) -> Obj:
    """Return a 1-d object array of the tuples (numpy would stack equal-length tuples into a 2-d array)."""
    arr = np.empty(len(values), dtype=object)
    arr[:] = values
    return arr


def save_cache(path: Path, c: Cached) -> None:
    """Write the cache (embeddings as float16) through `<name>.part`, then delete every other cache in its folder."""
    part = path.with_name(f"{path.name}.part")
    with part.open("wb") as f:
        np.savez_compressed(
            f,
            ids=c.ids,
            stats=c.stats,
            size=c.size,
            text=c.text,
            where=c.where,
            has_info=c.has_info,
            rows=c.rows,
            height=c.height,
            removed=c.removed,
            chapters=c.chapters,
            rest=c.rest,
            keep_skipped=c.keep_skipped,
            emb=c.emb.astype(np.float16),
        )
    part.replace(path)
    for old in path.parent.glob("full_dataset_*.npz"):
        if old != path:
            old.unlink()


def load_cache(path: Path) -> Cached:
    """Read the cache (embeddings back as float32)."""
    with np.load(path, allow_pickle=True) as d:
        return Cached(
            np.asarray(d["ids"], dtype=np.int64),
            np.asarray(d["stats"], dtype=np.float32),
            np.asarray(d["size"], dtype=np.int32),
            np.asarray(d["text"], dtype=object),
            np.asarray(d["where"], dtype=object),
            np.asarray(d["has_info"], dtype=np.int8),
            np.asarray(d["rows"], dtype=np.int32),
            np.asarray(d["height"], dtype=np.int32),
            np.asarray(d["removed"], dtype=object),
            np.asarray(d["chapters"], dtype=np.int32),
            np.asarray(d["rest"], dtype=np.int8),
            np.asarray(d["keep_skipped"], dtype=np.int8),
            np.asarray(d["emb"]).astype(np.float32),
        )


def cache_name(train_rows: Sequence[db.Row]) -> str:
    """Return the cache file's name: the CLIP revision, the cache layout and a digest of the training rows."""
    h = hashlib.sha256()
    for r in train_rows:
        h.update(f"{r['id']}|{r['verdict']}|{r['images']}\n".encode())
    return f"full_dataset_{CLIP_REVISION[:12]}_c{CACHE_VERSION}_{h.hexdigest()[:12]}.npz"


def load_rows(cfg: config.Config) -> tuple[list[db.Row], list[db.Row]]:
    """Return the active non-`ml` junk and keep decisions of the scored kinds, oldest first, and those trained on.

    Trained on: those with images that no no-train mark names (SPEC "Junk decisions", Decisions); both read in 1
    snapshot. Every row stays in the pHash index, as serving's index holds it.
    """
    t0 = time.perf_counter()
    with db.read_only_snapshot(cfg) as conn:
        rows = conn.execute(ROWS).fetchall()
        marked = {
            r[0]
            for r in conn.execute(
                sql.SQL("SELECT DISTINCT d.images FROM junk_decision d WHERE d.images IS NOT NULL AND NOT {}").format(
                    store.trains("d")
                )
            )
        }
    with_images = [r for r in rows if r["images"] is not None]
    train_rows = [r for r in with_images if r["images"] not in marked]
    out(
        f"Loaded {len(rows)} active non-ML rows ({len(with_images)} with images, "
        f"{len(with_images) - len(train_rows)} of them no-train) in {time.perf_counter() - t0:.1f}s"
    )
    return rows, train_rows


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


def corpus(c: Cached, train_rows: Sequence[db.Row]) -> Corpus:
    """Return the cached rows joined to their decision rows: kind, key, series, label, eligibility and test flag.

    Acted-like: eligible rows shown in fewer than `candidates.RECUR_CHAPTERS` chapters whose reason is none of
    `KEEP_SKIPPED_REASONS`, as Auto-KEEP acts (`stages/junk.ml_keep_outcomes`; partial bundles are not stored, so not
    left out). A row with no stored chapter count (an import) is not acted-like.
    """
    by_id = {int(r["id"]): r for r in train_rows}
    rows = [by_id[int(i)] for i in c.ids]
    train_series = train_series_of(train_rows)
    kinds = np.array([r["kind"] for r in rows], dtype=object)
    span = [int(e) - int(s) if s >= 0 else None for s, e in c.rows.tolist()]
    eligible = np.array(
        [
            ml_features.scorable(k, s, rest=bool(r))
            for k, s, r in zip(kinds.tolist(), span, c.rest.tolist(), strict=True)
        ],
        dtype=np.bool_,
    )
    acted_like = eligible & (c.chapters >= 0) & (c.chapters < candidates.RECUR_CHAPTERS) & (c.keep_skipped == 0)
    return Corpus(
        c,
        kinds,
        np.array([r["key"] for r in rows], dtype=object),
        np.array([r["series_key"] for r in rows], dtype=object),
        np.array([1 if r["verdict"] == "junk" else 0 for r in rows], dtype=np.int8),
        eligible,
        acted_like,
        np.array([r["series_key"] not in train_series for r in rows], dtype=np.bool_),
        np.array([r["source"] in REWRITE_SOURCES for r in rows], dtype=np.bool_),
    )


def context(cp: Corpus) -> F32:
    """Return each row's 7 context features (`ml_features.context_vector`) from its cached `info.json` fields.

    A `Corpus.no_context` row's are all -1 (unknown).
    """
    c = cp.cached
    vecs = [
        ml_features.context_vector(
            (int(c.rows[i, 0]), int(c.rows[i, 1])) if c.rows[i, 0] >= 0 else None,
            int(c.height[i]) if c.height[i] > 0 else None,
            c.removed[i],
            int(c.chapters[i]) if c.chapters[i] >= 0 else None,
            str(c.text[i]),
        )
        for i in range(len(cp.y))
    ]
    feats = np.stack(vecs, axis=0).astype(np.float32)
    feats[cp.no_context] = -1.0
    return feats


def fit_text(texts: Obj, y: I8) -> tuple[TfidfVectorizer, LogisticRegression]:
    """Return the text model's vectorizer and logistic regression fitted on the rows with text."""
    has = [bool(str(t).strip()) for t in texts.tolist()]
    docs = [str(t) for t, h in zip(texts.tolist(), has, strict=True) if h]
    lo, hi = ml_features.TEXT_NGRAMS
    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(lo, hi), min_df=TEXT_MIN_DF, sublinear_tf=True, lowercase=True
    )
    lr = LogisticRegression(alpha=LINEAR_ALPHA, max_iter=TEXT_ITER).fit(vec.fit_transform(docs), y[np.asarray(has)])
    return vec, lr


def text_model(vec: TfidfVectorizer, lr: LogisticRegression) -> ml_features.TextModel:
    """Return the fitted text model as the bundle stores it and `ml_features.text_score` scores it."""
    return ml_features.TextModel(
        dict(vec.vocabulary_),
        np.asarray(vec.idf_, dtype=np.float64),
        np.asarray(lr.coef_[0], dtype=np.float64),
        float(lr.intercept_[0]),
    )


def text_probs(model: ml_features.TextModel, texts: Obj) -> F32:
    """Return each text's score by `ml_features.text_score` (`ml_features.NO_TEXT` for no text), as serving's."""
    return np.array([ml_features.text_score(str(t), model) for t in texts.tolist()], dtype=np.float32)


def oof_text(texts: Obj, y: I8, groups: Obj) -> F32:
    """Return the text model's out-of-fold scores by series fold."""
    oof = np.zeros(len(y), dtype=np.float32)
    for ti, vi in GroupKFold(n_splits=FOLDS).split(np.zeros((len(y), 1), dtype=np.float32), y, groups):
        oof[vi] = text_probs(text_model(*fit_text(texts[ti], y[ti])), texts[vi])
    return oof


def write_text_model(path: Path, model: ml_features.TextModel) -> None:
    """Write the text model as `ml_scorer.read_text_model` reads it: n-grams by column, idf, coefficients, intercept."""
    grams = sorted(model.vocab, key=model.vocab.__getitem__)
    with path.open("wb") as f:
        np.savez(
            f,
            ngrams=np.asarray(grams, dtype=np.str_),
            idf=np.asarray(model.idf, dtype=np.float64),
            coef=np.asarray(model.coef, dtype=np.float64),
            intercept=np.asarray([model.intercept], dtype=np.float64),
        )


def check_text_parity(vec: TfidfVectorizer, lr: LogisticRegression, model: ml_features.TextModel, texts: Obj) -> None:
    """Raise ParityError unless `ml_features.text_score` gives scikit-learn's probabilities within PARITY_MAX."""
    docs = [str(t) for t in texts.tolist() if str(t).strip()]
    ref = np.asarray(lr.predict_proba(vec.transform(docs))[:, 1], dtype=np.float64)
    mine = np.array([ml_features.text_score(d, model) for d in docs], dtype=np.float64)
    max_diff = float(np.max(np.abs(ref - mine))) if docs else 0.0
    out(f"Text model parity max |p_score - p_sklearn| = {max_diff:.2e} over {len(docs)} texts (target < 1e-5)")
    if not max_diff < PARITY_MAX:
        msg = f"text model parity failed: {max_diff}"
        raise ParityError(msg)


def tabular(cp: Corpus, index: store.Index, words: ocr.WordLists) -> F32:
    """Return each row's 32 tabular features, its pHash features against `index`."""
    t0 = time.perf_counter()
    c = cp.cached
    vecs = [
        ml_features.tabular_vector(
            ml_features.TabularInput(
                kind=str(cp.kinds[i]),
                pix=ml_features.Pixels(int(c.size[i, 0]), int(c.size[i, 1]), tuple(c.stats[i].tolist())),
                where=str(c.where[i]),
                is_joined=False,  # as serving passes it: no decided info.json holds a join
                text=str(c.text[i]),
                phash=ml_features.phash_features(str(cp.kinds[i]), str(cp.keys[i]), str(cp.series[i]), index),
                has_info=bool(c.has_info[i]),
            ),
            words,
        )
        for i in range(len(cp.y))
    ]
    out(f"Tabular features of {len(vecs)} rows in {time.perf_counter() - t0:.1f}s")
    return np.stack(vecs, axis=0).astype(np.float32)


def knn(e_q: F32, c_q: I64, e_b: F32, y_b: I8, c_b: I64) -> F32:
    """Return the 7 kNN features (`ml_features.knn_matrix`) of each query against the bank, timed; c: series codes."""
    t0 = time.perf_counter()
    feats = ml_features.knn_matrix(e_q, c_q, e_b, y_b, c_b)
    out(f"kNN features of {len(e_q)} rows in {time.perf_counter() - t0:.1f}s")
    return feats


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


def thresholds(oof: F64, y: I8, eligible: Mask, acted_like: Mask, targets: tuple[float, float]) -> tuple[float, float]:
    """Return the (junk, keep) thresholds at the (junk, keep) precision targets.

    Junk is picked on the eligible rows' OOF, keep on the acted-like rows' (`Corpus.acted_like`).
    """
    return (
        pick_threshold_high(oof[eligible], y[eligible], targets[0]),
        pick_threshold_low(oof[acted_like], y[acted_like], targets[1]),
    )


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


def _by_kind(hit: Mask, y_te: I8, k_te: Obj, label: int) -> str:
    return " ".join(
        f"{k}:{int((y_te[hit & (k_te == k)] == label).sum())}/{int((hit & (k_te == k)).sum())}"
        for k in REPORT_KINDS
        if (hit & (k_te == k)).sum()
    )


def _bound(ok: int, n: int) -> str:
    return f"LB {100.0 * status.wilson_low(ok, n):5.2f}%" if n else "LB   n/a"


def evaluate(cp: Corpus, x_tab: F32, targets: tuple[float, float]) -> None:
    """Train on the train series and report held-out precision on the test series' eligible units.

    Junk thresholds are picked on the eligible train rows' OOF, keep thresholds on the acted-like ones and judged on
    the acted-like test rows; the last keep line is today's rule before acted-like picking, `TODAY_KEEP` on every
    eligible train row, judged on the same rows. Each line's lower bound is `status.wilson_low`'s, the audit's. The
    head is trained twice on the same split, with every input (`HEAD_DIM`) and as the 40-input head (no context, no
    text score), and compared at the 40-input head's run-target counts (`compare`).
    targets: the run's (junk, keep) OOF precision targets, marked in each sweep.
    """
    tr, te = ~cp.is_test, cp.is_test
    c = cp.cached
    e = c.emb
    y_tr, g_tr, e_tr = cp.y[tr], cp.series[tr], e[tr]
    y_te, e_te = cp.y[te], e[te]
    el_tr, al_tr = cp.eligible[tr], cp.acted_like[tr]
    out(f"Split counts: train={len(y_tr)} (junk={(y_tr == 1).sum()}), test={len(y_te)} (junk={(y_te == 1).sum()})")
    n_al_te = cp.acted_like[te].sum()
    out(f"Acted-like (keep threshold rows): train={al_tr.sum()} of {el_tr.sum()} eligible, test={n_al_te}")

    oof_lin = oof_linear(e_tr, y_tr, g_tr)
    prob_lin_te = linear().fit(e_tr, y_tr).predict_proba(e_te)[:, 1].astype(np.float32)
    codes, _ = store.series_codes(cp.series)
    c_tr, c_te = codes[tr], codes[te]
    base_tr = np.hstack([x_tab[tr], oof_lin[:, None], knn(e_tr, c_tr, e_tr, y_tr, c_tr)]).astype(np.float32)
    base_te = np.hstack([x_tab[te], prob_lin_te[:, None], knn(e_te, c_te, e_tr, y_tr, c_tr)]).astype(np.float32)
    ctx = context(cp)
    txt_te = text_probs(text_model(*fit_text(c.text[tr], y_tr)), c.text[te])
    full_tr = np.hstack([base_tr, ctx[tr], oof_text(c.text[tr], y_tr, g_tr)[:, None]]).astype(np.float32)
    full_te = np.hstack([base_te, ctx[te], txt_te[:, None]]).astype(np.float32)

    heads: list[tuple[F64, F64]] = []
    for label, x_tr, x_te in ((f"{ml_features.HEAD_DIM} inputs", full_tr, full_te), ("40 inputs", base_tr, base_te)):
        oof = oof_head(x_tr, y_tr, g_tr)
        clf = classifier().fit(x_tr, y_tr)
        probs_te = clf.predict_proba(x_te)[:, 1]
        if x_tr.shape[1] == ml_features.HEAD_DIM:
            check_parity(head_onnx(clf, x_tr.shape[1]), x_te, probs_te)
        report(label, cp, KeepSplit(oof, y_tr, el_tr, al_tr), probs_te, targets)
        heads.append((oof, probs_te))
    (_, probs_full), (oof_base, probs_base) = heads
    junk_t, keep_t = thresholds(oof_base, y_tr, el_tr, al_tr, targets)
    out("\n" + compare(Compared(probs_full, probs_base, y_te, cp.eligible[te], cp.acted_like[te]), junk_t, keep_t))


def report(label: str, cp: Corpus, tr: "KeepSplit", probs_te: F64, targets: tuple[float, float]) -> None:
    """Print 1 head's held-out lines: ROC-AUC, the Auto-JUNK sweep and the Auto-KEEP lines (`keep_lines`)."""
    te = cp.is_test
    y_te, k_te, el_te, al_te = cp.y[te], cp.kinds[te], cp.eligible[te], cp.acted_like[te]
    out(f"\n================ HELD-OUT TEST RESULTS, {label} (n={len(y_te)}, eligible={el_te.sum()}) ================")
    auc_all, auc_elig = roc_auc_score(y_te, probs_te), roc_auc_score(y_te[el_te], probs_te[el_te])
    out(f"Test ROC-AUC (all): {auc_all:.5f}  |  Eligible: {auc_elig:.5f}")
    oof_el, y_el = tr.oof[tr.eligible], tr.y[tr.eligible]

    out("\n--- Auto-JUNK on ELIGIBLE unseen-series items ---")
    for target in sorted({*JUNK_TARGETS, targets[0]}, reverse=True):
        t = pick_threshold_high(oof_el, y_el, target)
        m = (probs_te >= t) & el_te
        n_hit, ok, tot = int(m.sum()), int((y_te[m] == 1).sum()), int((y_te[el_te] == 1).sum())
        prec = 100.0 * ok / n_hit if n_hit else 0.0
        mark = "  <- run target" if target == targets[0] else ""
        out(
            f"  OOF>={target * 100:5.1f}% (t={t:.4f}) | {ok:4d}/{n_hit:4d} ({prec:5.2f}%, {_bound(ok, n_hit)}, "
            f"{n_hit - ok:2d} FP) rec {100 * ok / max(tot, 1):5.1f}% | {_by_kind(m, y_te, k_te, 1)}{mark}"
        )

    out("\n--- Auto-KEEP on ACTED-LIKE unseen-series items ---")
    n_al = int(al_te.sum())
    for line in keep_lines(tr, probs_te, y_te, al_te, targets[1]):
        m = (probs_te <= line.threshold) & al_te
        prec = 100.0 * line.ok / line.hits if line.hits else 0.0
        mark = "  <- run target" if line.run else ""
        out(
            f"  {line.label} (t={line.threshold:.4f}) | {line.ok:4d}/{line.hits:4d} ({prec:5.2f}%, "
            f"{_bound(line.ok, line.hits)}, {line.hits - line.ok:2d} err) share {100 * line.hits / max(n_al, 1):5.1f}% "
            f"| {_by_kind(m, y_te, k_te, 0)}{mark}"
        )


class Compared(NamedTuple):
    """2 heads' held-out probabilities on the same test rows, their labels, and eligible and acted-like masks."""

    new: F64
    base: F64
    y: I8
    eligible: Mask
    acted_like: Mask


def compare(c: Compared, junk_t: float, keep_t: float) -> str:
    """Return the equal-count line: each head's wrong calls among as many units as the base head acts on.

    The base head's auto-keeps (acted-like rows at or below `keep_t`) and auto-junks (eligible rows at or above
    `junk_t`) set the counts; each head's lowest (keep) or highest (junk) rows of that count are judged.
    """
    n_keep = int(((c.base <= keep_t) & c.acted_like).sum())
    n_junk = int(((c.base >= junk_t) & c.eligible).sum())

    def wrong(p: F64, mask: Mask, n: int, label: int, *, low: bool) -> int:
        yy, pp = c.y[mask], p[mask]
        order = np.argsort(pp if low else -pp, kind="stable")[:n]
        return int((yy[order] == label).sum())

    keep_new, keep_base = (wrong(p, c.acted_like, n_keep, 1, low=True) for p in (c.new, c.base))
    junk_new, junk_base = (wrong(p, c.eligible, n_junk, 0, low=False) for p in (c.new, c.base))
    return (
        f"Equal-count vs the 40-input head: keep errors at {n_keep} auto-keeps {keep_new} (40-input {keep_base}); "
        f"junk errors at {n_junk} auto-junks {junk_new} (40-input {junk_base})"
    )


class KeepSplit(NamedTuple):
    """The train rows' OOF probabilities, labels, and eligible and acted-like masks: what keep thresholds come from."""

    oof: F64
    y: I8
    eligible: Mask
    acted_like: Mask


class KeepLine(NamedTuple):
    """1 held-out Auto-KEEP line: its label, threshold, keeps hit and how many of them are keep, run-target flag."""

    label: str
    threshold: float
    hits: int
    ok: int
    run: bool


def keep_lines(tr: KeepSplit, probs_te: F64, y_te: I8, al_te: Mask, run_target: float) -> list[KeepLine]:
    """Return the held-out keep lines, all judged on the acted-like test rows (`al_te`).

    1 per target of `KEEP_TARGETS` and `run_target`, its threshold picked on the acted-like train OOF; then today's
    rule, `TODAY_KEEP` picked on the eligible train OOF.
    """
    picks = [
        (f"OOF>={t * 100:5.1f}%", pick_threshold_low(tr.oof[tr.acted_like], tr.y[tr.acted_like], t), t == run_target)
        for t in sorted({*KEEP_TARGETS, run_target}, reverse=True)
    ]
    picks.append(
        (
            f"today {TODAY_KEEP * 100:4.1f}%",
            pick_threshold_low(tr.oof[tr.eligible], tr.y[tr.eligible], TODAY_KEEP),
            False,
        )
    )
    lines: list[KeepLine] = []
    for label, t, run in picks:
        m = (probs_te <= t) & al_te
        lines.append(KeepLine(label, t, int(m.sum()), int((y_te[m] == 0).sum()), run))
    return lines


def write_bundle(cp: Corpus, x_tab: F32, dest: Path, targets: tuple[float, float], clip_src: Path) -> None:
    """Train on every row and write the bundle into `<dest>.part/`, load it as the program does, then rename it.

    Junk threshold from the eligible rows' OOF, keep from the acted-like rows'; the model id is `dest`'s name.
    ParityError or BundleError leaves nothing behind. targets: (junk, keep) OOF precision targets.
    """
    model_id = dest.name
    e, y, ser = cp.cached.emb, cp.y, cp.series
    codes, _ = store.series_codes(ser)
    out(f"\nTraining final deployment bundle on all {len(y)} items -> {dest}")
    oof_lin_all = oof_linear(e, y, ser)
    lr_final = linear().fit(e, y)
    text_vec, text_lr = fit_text(cp.cached.text, y)
    text_final = text_model(text_vec, text_lr)
    x_all_f = np.hstack(
        [
            x_tab,
            oof_lin_all[:, None],
            knn(e, codes, e, y, codes),
            context(cp),
            oof_text(cp.cached.text, y, ser)[:, None],
        ]
    ).astype(np.float32)
    oof_all = oof_head(x_all_f, y, ser)
    clf_final = classifier().fit(x_all_f, y)
    head_bytes = head_onnx(clf_final, x_all_f.shape[1])
    check_parity(head_bytes, x_all_f, clf_final.predict_proba(x_all_f)[:, 1])
    junk_t, keep_t = thresholds(oof_all, y, cp.eligible, cp.acted_like, targets)

    part = dest.with_name(f"{dest.name}.part")
    part.mkdir(parents=True)
    try:
        clip_dst = part / CLIP_OUT_NAME
        head_dst = part / HEAD_OUT_NAME
        text_dst = part / TEXT_OUT_NAME
        shutil.copyfile(clip_src, clip_dst)
        head_dst.write_bytes(head_bytes)
        write_text_model(text_dst, text_final)
        check_text_parity(text_vec, text_lr, ml_scorer.read_text_model(text_dst), cp.cached.text)  # the file shipped
        manifest: ml_scorer.Manifest = {
            "model_id": model_id,
            "feature_version": ml_features.FEATURE_VERSION,
            "clip_file": CLIP_OUT_NAME,
            "clip_sha256": sha256_file(clip_dst),
            "head_file": HEAD_OUT_NAME,
            "head_sha256": sha256_file(head_dst),
            "text_file": TEXT_OUT_NAME,
            "text_sha256": sha256_file(text_dst),
            "junk_threshold": junk_t,
            "keep_threshold": keep_t,
            "linear_weights": [float(v) for v in lr_final.coef_[0].tolist()],
            "linear_bias": float(lr_final.intercept_[0]),
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (part / ml_scorer.MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        try:
            ml_scorer.open_bundle(part, model_id)
        except (OSError, ValueError) as err:
            msg = f"the program refuses the bundle: {err}"
            raise BundleError(msg) from err
        part.rename(dest)
    except BaseException:
        shutil.rmtree(part)
        raise
    out(f"Wrote bundle to {dest}: junk_t={junk_t:.4f}, keep_t={keep_t:.4f}")


def cached_rows(
    cfg: config.Config, train_rows: Sequence[db.Row], cache_dir: Path, clip: Path, *, rebuild: bool = False
) -> Cached:
    """Return the cache of these training rows, building it (and deleting older caches) when absent or `rebuild`."""
    cache_file = cache_dir / cache_name(train_rows)
    if not rebuild and cache_file.exists():
        out(f"Loading cache {cache_file}...")
        return load_cache(cache_file)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 0  # all cores for offline batch embedding
    opts.inter_op_num_threads = 0
    sess = ort.InferenceSession(str(clip), sess_options=opts, providers=["CPUExecutionProvider"])
    t1 = time.perf_counter()
    c = build_cache(train_rows, config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED, sess)
    save_cache(cache_file, c)
    out(f"Cached {len(c.ids)} of {len(train_rows)} rows to {cache_file} in {time.perf_counter() - t1:.1f}s")
    return c


def main(argv: list[str] | None = None) -> int:
    """Train, report and optionally write a bundle.

    Exit 1: an ONNX parity failure or a bundle the program refuses; 2: a bad config, or an `--out` (or its `.part`)
    that exists.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="Path to config.yaml")
    ap.add_argument("--cache", type=Path, default=None, help=f"Cache folder (default {CACHE_DEFAULT})")
    ap.add_argument("--rebuild-cache", action="store_true", help="Ignore existing cache and rebuild from decided/")
    ap.add_argument("--out", type=Path, default=None, help="New bundle folder; its name is the model id")
    ap.add_argument("--keep-oof-target", type=float, default=0.98)  # D1 of plan ml-context-features, the user's (v6)
    ap.add_argument("--junk-oof-target", type=float, default=0.995)
    args = ap.parse_args(argv)
    try:
        cfg = config.load(args.config)
    except config.ConfigError as e:
        sys.stderr.write(f"{e}\n")
        return 2
    dest: Path | None = args.out
    if dest is not None:
        for taken in (dest, dest.with_name(f"{dest.name}.part")):
            if taken.exists():
                sys.stderr.write(f"{taken} exists: a bundle is written to a new folder only\n")
                return 2
    targets: tuple[float, float] = (args.junk_oof_target, args.keep_oof_target)
    cache_dir: Path = args.cache if args.cache is not None else config.abs_path(CACHE_DEFAULT)
    cache_dir.mkdir(parents=True, exist_ok=True)
    clip = Path(hf_hub_download(repo_id=CLIP_REPO, filename=CLIP_HF_FILE, revision=CLIP_REVISION))
    out(f"CLIP ONNX ready: {clip} ({clip.stat().st_size / 1e6:.1f} MB)")
    rows, train_rows = load_rows(cfg)
    cp = corpus(cached_rows(cfg, train_rows, cache_dir, clip, rebuild=args.rebuild_cache), train_rows)
    words = ocr.word_lists(cfg["junk"])
    test_series = set(cp.series[cp.is_test].tolist())
    try:
        evaluate(
            cp, tabular(cp, store.index_of([r for r in rows if r["series_key"] not in test_series]), words), targets
        )
        if dest is not None:
            write_bundle(cp, tabular(cp, store.index_of(rows), words), dest, targets, clip)
    except (ParityError, BundleError) as e:
        sys.stderr.write(f"{e}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
