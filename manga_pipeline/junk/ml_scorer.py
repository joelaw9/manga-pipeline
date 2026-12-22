"""Local ONNX ML junk scorer (SPEC "Junk decisions": CLIP-ViT-B/32 + float16 kNN + LightGBM head).

Loads a versioned model bundle from `<paths.ml_models>/<junk.ml_model>/` lazily once per process on
`CPUExecutionProvider` (1 thread for live scoring, configurable for offline batch backfill), verifies ONNX SHA-256
hashes on load, and exposes `embed_rgbs` and `score`, and the parts `score` is built from (`embed`, `lin_prob`,
`head_row`, `head_probs`) for a caller scoring many units at once. Every embedding is of 1 image in a run of its own
(`embed_one`): the int8 CLIP's dynamic quantization spans a run, so an image run with others embeds differently.
"""

import base64
import binascii
import hashlib
import json
import logging
import math
import zipfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NamedTuple, NotRequired, TypedDict, TypeIs

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors
from PIL import Image

from manga_pipeline import config, db, errors
from manga_pipeline.junk import decision_store, ml_features, ocr

log = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
SERVICE = "ml_model"
MIN_BANK = 1000  # scoring refuses below this many bank rows: the kNN features would be the empty bank's
# The audit sample (SPEC "Junk decisions", Candidates): 1 in AUDIT_KEEP_EVERY of the keeps Auto-KEEP would suppress
# and 1 in AUDIT_JUNK_EVERY of the junk hits Auto-JUNK would write stay candidates for review (plan ml-audit, D2).
AUDIT_KEEP_EVERY = 10
AUDIT_JUNK_EVERY = 20
# Semantic CLIP candidate trigger thresholds (SPEC "Junk decisions", Candidates): candidate sourcing only, never direct
# auto-junk. Strip blocks are capped at SEMANTIC_BLOCK_MAX_PX (unjoined only) so tall multi-panel chunks never squash.
SEMANTIC_OTHER_MIN = 0.85
SEMANTIC_OWN_MIN = 0.95
SEMANTIC_MARGIN_MIN = 0.03
SEMANTIC_PAGE_LIN_MIN = 0.95
SEMANTIC_BLOCK_MAX_PX = 1600
OWN_SEMANTIC_REASON = "CLIP similarity to own decision"  # an own-series semantic hit's reason: Auto-KEEP skips it
_CLIP_SIZE = 224
# What onnxruntime raises when it cannot load or run a model: a bundle defect, made `ValueError` at the load.
_ORT_ERRORS = (
    ort_errors.EPFail,
    ort_errors.EngineError,
    ort_errors.Fail,
    ort_errors.InvalidArgument,
    ort_errors.InvalidGraph,
    ort_errors.InvalidProtobuf,
    ort_errors.ModelLoaded,
    ort_errors.NoModel,
    ort_errors.NoSuchFile,
    ort_errors.NotFound,
    ort_errors.RuntimeException,
)
_SEQ_NDIM = 3
_BIN_CLASSES = 2
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


class Manifest(TypedDict):
    """Schema of `<paths.ml_models>/<model_id>/manifest.json`."""

    model_id: str
    feature_version: int
    clip_file: str
    clip_sha256: str
    head_file: str
    head_sha256: str
    text_file: str
    text_sha256: str
    junk_threshold: float
    keep_threshold: float
    linear_weights: list[float]
    linear_bias: float
    trained_at: NotRequired[str]


class ScoreInput(NamedTuple):
    """Inputs needed to score 1 undecided candidate unit (v3, D6.2; optional precomputed `emb`)."""

    unit_kind: str
    key: str
    series_key: str
    rgb: NDArray[np.uint8]
    zone: str
    page_end: str | None
    text: str
    rows: tuple[int, int] | None  # a strip block's [start, end); None: a leaf or page_end unit
    height: int | None  # the chapter strip's rows; None: not known
    removed: Sequence[tuple[int, int]]  # the removed ranges its context shows
    chapters: int | None  # the chapters showing it (None: not known)
    emb: NDArray[np.float32] | None = None


class Score(NamedTuple):
    """ML prediction for 1 unit: junk probability and verdict ("junk" | "keep" | None)."""

    prob: float
    verdict: Literal["junk", "keep"] | None


class SemanticHit(NamedTuple):
    """Result of semantic CLIP candidate triggering on 1 undecided unit."""

    reasons: list[str]
    cited: list[int]
    own_series: bool


class SemanticSpec(NamedTuple):
    """Manifest-only inputs needed for decide-time semantic CLIP matching (no ONNX session loaded)."""

    model_id: str
    clip_sha: str
    lin_w: NDArray[np.float32]
    lin_b: float


class ClipEmbed(NamedTuple):
    """Scan-time CLIP embedder bundle: the model's `clip_sha256` and its image->base64-float16 encoder (1 per run)."""

    clip_sha: str
    embed: Callable[[Sequence[Image.Image]], list[str]]


type SemanticLookup = Callable[[str, str], SemanticHit | None]  # (clip_b64, kind) -> SemanticHit | None


class Bundle(NamedTuple):
    """A loaded model bundle: its folder, manifest, both sessions, their tensor names and the linear probe."""

    folder: Path
    manifest: Manifest
    clip: ort.InferenceSession
    clip_in: str
    clip_out: str
    head: ort.InferenceSession
    head_in: str
    lin_w: NDArray[np.float32]
    lin_b: float
    text: ml_features.TextModel


_loaded: list[Bundle] = []
_batch_clip: dict[tuple[Path, int], tuple[ort.InferenceSession, str, str]] = {}
_failed: dict[Path, str] = {}


type MlOutcome = Literal["acted", "audit", "shadow", "held"]  # ml_prediction.outcome


class PredictionRow(NamedTuple):
    """1 row to insert into `ml_prediction` (first prediction per series/key/model kept)."""

    series_key: str
    key_kind: str
    key_value: str
    model_id: str
    prob: float
    nature: Literal["content", "junk"]
    outcome: MlOutcome
    chapter: int | None
    predicted_at: str


def record_predictions(conn: db.Connection, rows: Sequence[PredictionRow]) -> None:
    """Insert ML prediction rows into `ml_prediction` in the caller's transaction (`ON CONFLICT DO NOTHING`)."""
    db.require_transaction(conn, "record_predictions")
    if not rows:
        return
    db.executemany(
        conn,
        """INSERT INTO ml_prediction
        (series_key, key_kind, key_value, model_id, prob, nature, outcome, chapter, predicted_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
        [
            (
                r.series_key,
                r.key_kind,
                r.key_value,
                r.model_id,
                r.prob,
                r.nature,
                r.outcome,
                r.chapter,
                r.predicted_at,
            )
            for r in rows
        ],
    )


def audited(series_key: str, kind: str, key: str, verdict: Literal["junk", "keep", "content"]) -> bool:
    """Whether a unit is in the audit sample for verdict: the same answer on every machine and every run."""
    every = AUDIT_JUNK_EVERY if verdict == "junk" else AUDIT_KEEP_EVERY
    digest = hashlib.sha256(f"{series_key}|{kind}|{key}".encode()).digest()
    return int.from_bytes(digest) % every == 0


def bundle_dir(cfg: config.Config) -> Path | None:
    """Return the configured model bundle folder, or None when `junk.ml_model` is empty."""
    model_id = cfg["junk"]["ml_model"].strip()
    if not model_id:
        return None
    return config.abs_path(cfg["paths"]["ml_models"]) / model_id


def _is_obj_dict(v: object) -> TypeIs[dict[object, object]]:
    return isinstance(v, dict)


def _is_obj_list(v: object) -> TypeIs[list[object]]:
    return isinstance(v, list)


def _req_str(raw: dict[object, object], field: str, path: Path) -> str:
    val = raw.get(field)
    if not isinstance(val, str) or not val:
        msg = f"{path}: missing or invalid string field {field!r}"
        raise ValueError(msg)
    return val


def _req_float(raw: dict[object, object], field: str, path: Path) -> float:
    val = raw.get(field)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        msg = f"{path}: missing or invalid finite numeric field {field!r}"
        raise ValueError(msg)
    return float(val)


def _parse_trained_at(raw: dict[object, object], path: Path) -> str | None:
    trained_raw = raw.get("trained_at")
    if trained_raw is None:
        return None
    if not isinstance(trained_raw, str) or not trained_raw:
        msg = f"{path}: invalid trained_at field"
        raise ValueError(msg)
    try:
        parsed = datetime.fromisoformat(trained_raw)
    except ValueError as e:
        msg = f"{path}: invalid trained_at {trained_raw!r}: {e}"
        raise ValueError(msg) from e
    if parsed.tzinfo is None:
        msg = f"{path}: trained_at must include a timezone offset: {trained_raw!r}"
        raise ValueError(msg)
    return parsed.astimezone(UTC).isoformat()


def read_manifest(path: Path) -> Manifest:
    """Read and validate a model bundle's manifest.json; ValueError on missing/bad fields."""
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not _is_obj_dict(raw):
        msg = f"{path}: manifest must be a JSON object"
        raise ValueError(msg)
    fv = raw.get("feature_version")
    if isinstance(fv, bool) or fv != ml_features.FEATURE_VERSION:
        msg = f"{path}: feature_version {fv!r} != {ml_features.FEATURE_VERSION}"
        raise ValueError(msg)
    weights_raw = raw.get("linear_weights")
    if not _is_obj_list(weights_raw) or not weights_raw:
        msg = f"{path}: linear_weights must be a non-empty list of numbers"
        raise ValueError(msg)
    weights: list[float] = []
    for item in weights_raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            msg = f"{path}: linear_weights must contain only finite numbers"
            raise ValueError(msg)
        weights.append(float(item))
    junk_t = _req_float(raw, "junk_threshold", path)
    keep_t = _req_float(raw, "keep_threshold", path)
    if not (0.0 <= keep_t < junk_t <= 1.0):
        msg = f"{path}: thresholds must satisfy 0 <= keep_threshold ({keep_t}) < junk_threshold ({junk_t}) <= 1"
        raise ValueError(msg)
    out: Manifest = {
        "model_id": _req_str(raw, "model_id", path),
        "feature_version": ml_features.FEATURE_VERSION,
        "clip_file": _req_str(raw, "clip_file", path),
        "clip_sha256": _req_str(raw, "clip_sha256", path),
        "head_file": _req_str(raw, "head_file", path),
        "head_sha256": _req_str(raw, "head_sha256", path),
        "text_file": _req_str(raw, "text_file", path),
        "text_sha256": _req_str(raw, "text_sha256", path),
        "junk_threshold": junk_t,
        "keep_threshold": keep_t,
        "linear_weights": weights,
        "linear_bias": _req_float(raw, "linear_bias", path),
    }
    trained_at = _parse_trained_at(raw, path)
    if trained_at is not None:
        out["trained_at"] = trained_at
    return out


class Meta(NamedTuple):
    """The active bundle's manifest as status and the retrain incident read it: no ONNX file opened."""

    trained_at: str | None
    clip_sha256: str | None
    error: str | None


def read_meta(cfg: config.Config) -> Meta:
    """Read the active bundle's normalized UTC `trained_at` and CLIP sha256; an unreadable manifest is `error`."""
    folder = bundle_dir(cfg)
    if folder is None:
        return Meta(None, None, None)
    want_id = cfg["junk"]["ml_model"].strip()
    try:
        m = read_manifest(folder / MANIFEST_NAME)
    except (OSError, ValueError) as e:
        return Meta(None, None, str(e))
    if m["model_id"] != want_id:
        return Meta(None, None, f"ML manifest model_id {m['model_id']!r} != junk.ml_model {want_id!r}")
    return Meta(m.get("trained_at"), m["clip_sha256"], None)


def read_semantic_spec(cfg: config.Config) -> SemanticSpec | None:
    """Return manifest-only semantic matching parameters, or None when `junk.ml_model` is empty.

    Reads only `manifest.json` (no ONNX load, no 89 MB hash). Raises `Unreachable("ml_model")` if the configured
    bundle's manifest is missing, unreadable, invalid, or mismatched.
    """
    folder = bundle_dir(cfg)
    if folder is None:
        return None
    want_id = cfg["junk"]["ml_model"].strip()
    if _loaded and _loaded[0].folder == folder and _loaded[0].manifest["model_id"] == want_id:
        b = _loaded[0]
        return SemanticSpec(b.manifest["model_id"], b.manifest["clip_sha256"], b.lin_w, b.lin_b)
    try:
        m = read_manifest(folder / MANIFEST_NAME)
    except (OSError, ValueError) as e:
        raise errors.Unreachable(SERVICE, str(e)) from e
    if m["model_id"] != want_id:
        raise errors.Unreachable(SERVICE, f"ML manifest model_id {m['model_id']!r} != junk.ml_model {want_id!r}")
    return SemanticSpec(
        m["model_id"], m["clip_sha256"], np.asarray(m["linear_weights"], dtype=np.float32), m["linear_bias"]
    )


def encode_embedding(raw_f16: bytes) -> str:
    """Encode raw float16 embedding bytes into an ASCII base64 string for `junk_scan` storage."""
    if not raw_f16 or len(raw_f16) % 2 != 0:
        msg = f"float16 embedding byte length must be positive and even, got {len(raw_f16)}"
        raise ValueError(msg)
    return base64.b64encode(raw_f16).decode("ascii")


def decode_embedding(encoded: str) -> NDArray[np.float32]:
    """Decode an ASCII base64 float16 embedding into a validated L2-normalized float32 vector."""
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as e:
        msg = f"invalid base64 CLIP embedding: {e}"
        raise ValueError(msg) from e
    if not raw or len(raw) % 2 != 0:
        msg = f"invalid float16 CLIP embedding byte length: {len(raw)}"
        raise ValueError(msg)
    vec = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if not np.all(np.isfinite(vec)):
        msg = "CLIP embedding contains non-finite values"
        raise ValueError(msg)
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 0.0:
        msg = "CLIP embedding has zero norm"
        raise ValueError(msg)
    return (vec / norm).astype(np.float32)


def lin_prob(emb: NDArray[np.float32], lin_w: NDArray[np.float32], lin_b: float) -> float:
    """Return the CLIP linear probe's junk probability of 1 embedding."""
    logit = float(np.dot(emb, lin_w)) + lin_b
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))


def _semantic_knn_hits(
    emb: NDArray[np.float32],
    series_key: str,
    bank: decision_store.EmbeddingBank,
) -> tuple[list[str], list[int], bool]:
    """Evaluate other-series and own-series CLIP kNN candidate triggers against `bank`."""
    reasons: list[str] = []
    cited: list[int] = []
    own_series = False
    sims = emb @ bank.matrix.T
    code = bank.code_of.get(series_key, -1) if series_key else -1
    other = bank.codes != code
    own = (bank.codes == code) if code >= 0 else np.zeros(bank.matrix.shape[0], dtype=bool)
    junk = bank.y == 1
    keep = bank.y == 0

    other_j = other & junk
    if np.any(other_j):
        oj = np.where(other_j, sims, np.float32(-np.inf))
        best_oj = int(np.argmax(oj))
        other_max_junk = float(oj[best_oj])
        other_k = other & keep
        other_max_keep = float(np.max(sims[other_k])) if np.any(other_k) else -1.0
        other_margin = other_max_junk - other_max_keep
        if other_max_junk >= SEMANTIC_OTHER_MIN and other_margin >= SEMANTIC_MARGIN_MIN:
            cid = int(bank.ids[best_oj])
            ser = str(bank.series[best_oj]) or "global"
            reasons.append(
                f"CLIP similarity to decision {cid} ({ser}) {other_max_junk:.3f}, margin {other_margin:+.3f}"
            )
            cited.append(cid)

    own_j = own & junk
    if np.any(own_j):
        own_scores = np.where(own_j, sims, np.float32(-np.inf))
        best_own = int(np.argmax(own_scores))
        own_max_junk = float(own_scores[best_own])
        all_max_keep = float(np.max(sims[keep])) if np.any(keep) else -1.0
        own_margin = own_max_junk - all_max_keep
        if own_max_junk >= SEMANTIC_OWN_MIN and own_margin >= SEMANTIC_MARGIN_MIN:
            cid = int(bank.ids[best_own])
            reasons.append(f"{OWN_SEMANTIC_REASON} {cid} {own_max_junk:.3f}, margin {own_margin:+.3f}")
            if cid not in cited:
                cited.append(cid)
            own_series = True

    return reasons, cited, own_series


def semantic_match(
    emb: NDArray[np.float32],
    series_key: str,
    kind: str,
    bank: decision_store.EmbeddingBank,
    spec: SemanticSpec,
) -> SemanticHit | None:
    """Evaluate semantic CLIP candidate triggers on 1 undecided unit; pure over embedding, bank, and linear probe."""
    if emb.ndim != 1 or emb.shape[0] != spec.lin_w.shape[0] or not np.all(np.isfinite(emb)):
        msg = f"invalid CLIP embedding shape {emb.shape} for linear weights {spec.lin_w.shape}"
        raise ValueError(msg)
    reasons: list[str] = []
    cited: list[int] = []
    own_series = False
    if bank.matrix.shape[0] > 0:
        if bank.matrix.shape[1] != emb.shape[0]:
            msg = f"CLIP embedding dim {emb.shape[0]} != bank dim {bank.matrix.shape[1]}"
            raise ValueError(msg)
        reasons, cited, own_series = _semantic_knn_hits(emb, series_key, bank)
    if kind == "leaf":
        prob = lin_prob(emb, spec.lin_w, spec.lin_b)
        if prob >= SEMANTIC_PAGE_LIN_MIN:
            reasons.append(f"CLIP linear score {prob:.3f} ({spec.model_id})")
    return SemanticHit(reasons, cited, own_series) if reasons else None


def make_semantic_lookup(
    cfg: config.Config,
    conn: db.Connection,
    series_key: str,
) -> tuple[str, SemanticLookup] | None:
    """Return `(clip_sha, lookup)` for decide-time semantic CLIP candidate triggering, or None when ML is disabled.

    Reads only `manifest.json` upfront (zero ONNX session load) and loads `decision_store.embeddings` lazily on the
    first undecided unit that carries a scan-time CLIP vector, enforcing `MIN_BANK` there.
    """
    spec = read_semantic_spec(cfg)
    if spec is None:
        return None
    cached_bank: list[decision_store.EmbeddingBank] = []

    def lookup(clip_b64: str, kind: str) -> SemanticHit | None:
        if not cached_bank:
            bank = decision_store.embeddings(conn, spec.clip_sha)
            if bank.matrix.shape[0] < MIN_BANK:
                msg = f"embedding bank has {bank.matrix.shape[0]} row(s) (< {MIN_BANK}) for CLIP {spec.clip_sha[:12]}"
                raise errors.Unreachable(SERVICE, msg)
            cached_bank.append(bank)
        emb = decode_embedding(clip_b64)
        return semantic_match(emb, series_key, kind, cached_bank[0], spec)

    return spec.clip_sha, lookup


def check_bundle(cfg: config.Config) -> str | None:
    """Fast preflight check for `junk.ml_model`: verifies manifest schema and the bundle files' presence (no hash)."""
    folder = bundle_dir(cfg)
    if folder is None:
        return None
    manifest_path = folder / MANIFEST_NAME
    if not manifest_path.is_file():
        return f"ML model manifest missing: {manifest_path}"
    try:
        m = read_manifest(manifest_path)
    except (OSError, ValueError) as e:
        return f"invalid ML model manifest: {e}"
    if m["model_id"] != cfg["junk"]["ml_model"].strip():
        return f"ML manifest model_id {m['model_id']!r} != junk.ml_model {cfg['junk']['ml_model']!r}"
    for key in ("clip_file", "head_file", "text_file"):
        f = folder / m[key]
        if not f.is_file():
            return f"ML model file missing: {f}"
    return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _cpu_session(path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def open_bundle(folder: Path, want_id: str) -> Bundle:
    """Return the bundle in `folder` loaded and probed; ValueError for anything the program would refuse.

    The checks: the manifest (`read_manifest`), its model_id against `want_id`, the files' sha256, the text model
    (`read_text_model`), both sessions loading and running, the CLIP embedding's width and the head's input width.
    """
    m = read_manifest(folder / MANIFEST_NAME)
    if m["model_id"] != want_id:
        msg = f"ML manifest model_id {m['model_id']!r} != junk.ml_model {want_id!r}"
        raise ValueError(msg)
    clip_path = folder / m["clip_file"]
    head_path = folder / m["head_file"]
    text_path = folder / m["text_file"]
    for label, path, want in (
        ("clip", clip_path, m["clip_sha256"]),
        ("head", head_path, m["head_sha256"]),
        ("text", text_path, m["text_sha256"]),
    ):
        got = _sha256(path)
        if got != want:
            msg = f"ML {label} file {path} sha256 {got} != manifest {want}"
            raise ValueError(msg)
    text = read_text_model(text_path)
    try:
        return _sessions(m, folder, clip_path, head_path, text)
    except (*_ORT_ERRORS, IndexError) as e:
        msg = f"ML model in {folder} does not load or run: {type(e).__name__}: {e}"
        raise ValueError(msg) from e


def _sessions(m: Manifest, folder: Path, clip_path: Path, head_path: Path, text: ml_features.TextModel) -> Bundle:
    clip = _cpu_session(clip_path, 1)
    clip_out_names = [o.name for o in clip.get_outputs()]
    clip_out = "image_embeds" if "image_embeds" in clip_out_names else clip_out_names[0]
    head = _cpu_session(head_path, 1)
    b = Bundle(
        folder,
        m,
        clip,
        clip.get_inputs()[0].name,
        clip_out,
        head,
        head.get_inputs()[0].name,
        np.asarray(m["linear_weights"], dtype=np.float32),
        m["linear_bias"],
        text,
    )
    _probe(b)
    return b


def _probe(b: Bundle) -> None:
    """Run all 3 models once on dummy input; ValueError when an output does not fit the manifest or the head."""
    emb = embed(b, np.full((_CLIP_SIZE, _CLIP_SIZE, 3), 128, dtype=np.uint8))
    if emb.shape != b.lin_w.shape:
        msg = f"ML CLIP embedding dim {emb.shape} != manifest linear_weights len {b.lin_w.shape[0]}"
        raise ValueError(msg)
    shape = b.head.get_inputs()[0].shape
    head_dim = shape[-1] if shape else None
    if isinstance(head_dim, int) and head_dim != ml_features.HEAD_DIM:  # a fixed other width (None: dynamic)
        msg = f"ML head input width {head_dim!r} != {ml_features.HEAD_DIM}"
        raise ValueError(msg)
    head_probs(b, np.zeros((1, ml_features.HEAD_DIM), dtype=np.float32))
    p = ml_features.text_score("read on example.com", b.text)
    if not 0.0 <= p <= 1.0:
        msg = f"ML text model probability out of [0, 1]: {p!r}"
        raise ValueError(msg)


def read_text_model(path: Path) -> ml_features.TextModel:
    """Read and check the bundle's text model (the trainer's `write_text_model`); ValueError for one it refuses.

    The checks: the 4 arrays present, no object arrays, n-grams unique strings, idf and coefficients as long as the
    n-grams, every number finite, the intercept 1 number.
    """
    if not zipfile.is_zipfile(path):  # np.load reads a lone .npy too
        msg = f"ML text model {path} is not an .npz archive"
        raise ValueError(msg)
    try:
        with np.load(path, allow_pickle=False) as z:
            grams = np.asarray(z["ngrams"])
            idf = np.asarray(z["idf"], dtype=np.float64)
            coef = np.asarray(z["coef"], dtype=np.float64)
            intercept = np.asarray(z["intercept"], dtype=np.float64)
    except (KeyError, ValueError, OSError, zipfile.BadZipFile) as e:
        msg = f"ML text model {path} unreadable: {type(e).__name__}: {e}"
        raise ValueError(msg) from e
    n = grams.shape[0] if grams.ndim == 1 else -1
    if grams.dtype.kind != "U" or n < 1 or idf.shape != (n,) or coef.shape != (n,) or intercept.shape != (1,):
        msg = f"ML text model {path}: arrays do not fit (ngrams {grams.dtype} {grams.shape}, idf {idf.shape}, "
        msg += f"coef {coef.shape}, intercept {intercept.shape})"
        raise ValueError(msg)
    if not (np.isfinite(idf).all() and np.isfinite(coef).all() and np.isfinite(intercept).all()):
        msg = f"ML text model {path}: a number is not finite"
        raise ValueError(msg)
    vocab = {str(g): i for i, g in enumerate(grams.tolist())}
    if len(vocab) != n:
        msg = f"ML text model {path}: n-grams repeat"
        raise ValueError(msg)
    return ml_features.TextModel(vocab, idf, coef, float(intercept[0]))


def clip_sha256(cfg: config.Config) -> str:
    """Return the loaded bundle's CLIP file sha256, the embedding bank's key; `Unreachable` when it cannot load."""
    return _load(cfg).manifest["clip_sha256"]


def _load(cfg: config.Config) -> Bundle:
    folder = bundle_dir(cfg)
    if folder is None:
        msg = "junk.ml_model is empty: ML scorer is disabled"
        raise RuntimeError(msg)
    if _loaded and _loaded[0].folder == folder:
        return _loaded[0]
    if folder in _failed:
        raise errors.Unreachable(SERVICE, _failed[folder])
    try:
        bundle = open_bundle(folder, cfg["junk"]["ml_model"].strip())
    except (OSError, ValueError, RuntimeError, IndexError) as e:
        _failed[folder] = str(e)
        raise errors.Unreachable(SERVICE, str(e)) from e
    _loaded[:] = [bundle]
    _batch_clip.clear()
    return bundle


def prep_clip(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Return 1 RGB image as CLIP's normalised input batch of 1, shape (1, 3, 224, 224)."""
    im = Image.fromarray(rgb, mode="RGB").resize((_CLIP_SIZE, _CLIP_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((arr - _CLIP_MEAN) / _CLIP_STD)[None, :, :, :].astype(np.float32)


def embed_one(run: Callable[[NDArray[np.float32]], object], x: NDArray[np.float32]) -> NDArray[np.float32]:
    """Return the L2-normalized CLIP embedding of 1 image, `x` its `prep_clip` input, run alone by `run`.

    `run`: a CLIP session's run of 1 input, returning its embedding output (`clip_run`).

    The 1 way every embedding is made (scoring, scan time, the bank, the trainer): the int8 model's dynamic
    quantization spans a run, so an image run with others gets another embedding. ValueError for a batch not of 1.
    """
    if x.shape != (1, 3, _CLIP_SIZE, _CLIP_SIZE):
        msg = f"embed_one takes 1 image's prep_clip input (1, 3, {_CLIP_SIZE}, {_CLIP_SIZE}), got {x.shape}"
        raise ValueError(msg)
    arr = np.asarray(run(x), dtype=np.float32)
    vec = arr[0, 0, :] if arr.ndim == _SEQ_NDIM else arr[0]
    norm = float(np.linalg.norm(vec)) + 1e-8
    return (vec / norm).astype(np.float32)


def clip_run(session: ort.InferenceSession, in_name: str, out_name: str) -> Callable[[NDArray[np.float32]], object]:
    """Return `embed_one`'s run of a CLIP session: its output `out_name` for an input fed as `in_name`."""

    def run(x: NDArray[np.float32]) -> object:
        return session.run([out_name], {in_name: x})[0]

    return run


def embed(b: Bundle, rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Return 1 RGB image's L2-normalized float32 CLIP embedding through the bundle's CLIP session (`embed_one`)."""
    return embed_one(clip_run(b.clip, b.clip_in, b.clip_out), prep_clip(rgb))


def embed_rgbs(cfg: config.Config, rgbs: Sequence[NDArray[np.uint8]], *, threads: int = 1) -> list[bytes]:
    """Return L2-normalized float16 CLIP embedding bytes of RGB images, each run alone (`embed_one`).

    `threads=1` reuses the cached single-threaded worker session; `threads=0` uses all CPU cores for offline backfill.
    """
    if threads < 0:
        msg = f"threads must be >= 0, got {threads}"
        raise ValueError(msg)
    if not rgbs:
        return []
    b = _load(cfg)
    if threads == 1:
        clip, clip_in, clip_out = b.clip, b.clip_in, b.clip_out
    else:
        cache_key = (b.folder, threads)
        cached = _batch_clip.get(cache_key)
        if cached is None:
            try:
                sess = _cpu_session(b.folder / b.manifest["clip_file"], threads)
                out_names = [o.name for o in sess.get_outputs()]
                cached = (
                    sess,
                    sess.get_inputs()[0].name,
                    "image_embeds" if "image_embeds" in out_names else out_names[0],
                )
            except (OSError, ValueError, RuntimeError, IndexError, *_ORT_ERRORS) as e:
                raise errors.Unreachable(SERVICE, str(e)) from e
            _batch_clip[cache_key] = cached
        clip, clip_in, clip_out = cached
    try:
        run = clip_run(clip, clip_in, clip_out)
        vecs = [embed_one(run, prep_clip(rgb)) for rgb in rgbs]
    except _ORT_ERRORS as e:
        raise errors.Unreachable(SERVICE, f"ML CLIP run: {type(e).__name__}: {e}") from e
    for vec in vecs:
        if vec.shape != b.lin_w.shape:
            msg = f"ML CLIP embedding shape {vec.shape} != {b.lin_w.shape}"
            raise ValueError(msg)
    return [vec.astype(np.float16).tobytes() for vec in vecs]


def head_probs(b: Bundle, rows: NDArray[np.float32]) -> NDArray[np.float32]:
    """Return the head's junk probability of each row of `rows` (shape (n, HEAD_DIM)); ValueError for a bad output."""
    outs = b.head.run(None, {b.head_in: rows})
    if len(outs) < _BIN_CLASSES:
        msg = f"ML head returned {len(outs)} output(s), expected >= {_BIN_CLASSES} (zipmap=False)"
        raise ValueError(msg)
    try:
        arr = np.asarray(outs[1], dtype=np.float32)
    except (TypeError, ValueError) as e:
        msg = (
            f"ML head output[1] must be a 2-column float probability array (zipmap=False), got {type(outs[1]).__name__}"
        )
        raise ValueError(msg) from e
    if arr.shape != (rows.shape[0], _BIN_CLASSES):
        msg = f"ML head probabilities shape {arr.shape} != ({rows.shape[0]}, {_BIN_CLASSES})"
        raise ValueError(msg)
    p = arr[:, 1]
    if not np.all(np.isfinite(p)) or not np.all((p >= 0.0) & (p <= 1.0)):
        msg = f"ML head probability out of [0, 1]: {p[~(np.isfinite(p) & (p >= 0.0) & (p <= 1.0))][:3]!r}"
        raise ValueError(msg)
    return p


def head_row(
    tab: NDArray[np.float32], lin: float, knn: NDArray[np.float32], ctx: NDArray[np.float32], txt: float
) -> NDArray[np.float32]:
    """Return 1 unit's head input (HEAD_DIM): tabular, linear probe, kNN, context, text score, in the head's order."""
    return np.concatenate([tab, np.array([lin], dtype=np.float32), knn, ctx, np.array([txt], dtype=np.float32)])


def score(
    cfg: config.Config,
    bank: decision_store.EmbeddingBank,
    index: decision_store.Index,
    words: ocr.WordLists,
    inp: ScoreInput,
) -> Score:
    """Score 1 undecided candidate unit and return its probability and verdict."""
    b = _load(cfg)
    if bank.matrix.shape[0] < MIN_BANK:
        msg = (
            f"embedding bank has {bank.matrix.shape[0]} row(s) (< {MIN_BANK}) for CLIP {b.manifest['clip_sha256'][:12]}"
        )
        raise errors.Unreachable(SERVICE, msg)
    if inp.emb is not None:
        if inp.emb.ndim != 1 or inp.emb.shape != b.lin_w.shape or not np.all(np.isfinite(inp.emb)):
            msg = (
                f"invalid precomputed CLIP embedding "
                f"(expected 1D finite shape {b.lin_w.shape}, got shape {inp.emb.shape})"
            )
            raise ValueError(msg)
        emb = inp.emb.astype(np.float32, copy=False)
    else:
        try:
            emb = embed(b, inp.rgb)
        except _ORT_ERRORS as e:
            raise errors.Unreachable(SERVICE, f"ML CLIP run: {type(e).__name__}: {e}") from e
    phash = ml_features.phash_features(inp.key, inp.series_key, index)
    tab = ml_features.tabular_vector(
        ml_features.TabularInput(inp.unit_kind, ml_features.pixels(inp.rgb), inp.zone, inp.page_end, inp.text, phash),
        words,
    )
    full = head_row(
        tab,
        lin_prob(emb, b.lin_w, b.lin_b),
        ml_features.knn_features(emb, inp.series_key, bank),
        ml_features.context_vector(inp.rows, inp.height, inp.removed, inp.chapters, inp.text),
        ml_features.text_score(inp.text, b.text),
    )
    try:
        prob = float(head_probs(b, full[None, :])[0])
    except _ORT_ERRORS as e:
        raise errors.Unreachable(SERVICE, f"ML head run: {type(e).__name__}: {e}") from e
    return Score(prob, verdict(prob, b.manifest["junk_threshold"], b.manifest["keep_threshold"]))


def verdict(prob: float, junk_threshold: float, keep_threshold: float) -> Literal["junk", "keep"] | None:
    """Return the verdict of a head probability: junk at or above junk_threshold, keep at or below keep_threshold."""
    if prob >= junk_threshold:
        return "junk"
    if prob <= keep_threshold:
        return "keep"
    return None
