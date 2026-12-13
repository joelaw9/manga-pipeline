"""Local ONNX ML junk scorer (SPEC "Junk decisions": CLIP-ViT-B/32 + float16 kNN + LightGBM head).

Loads a versioned model bundle from `<paths.ml_models>/<junk.ml_model>/` lazily once per process on
`CPUExecutionProvider` (1 thread for live scoring, configurable for offline batch backfill), verifies ONNX SHA-256
hashes on load, and exposes `embed_rgb_batch` and `score`.
"""

import hashlib
import json
import logging
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NamedTuple, NotRequired, TypedDict, TypeIs

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors
from PIL import Image

from manga_pipeline import config, errors
from manga_pipeline.junk import ml_features, ocr, store

log = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
SERVICE = "ml_model"
MIN_BANK = 1000  # scoring refuses below this many bank rows: the kNN features would be the empty bank's
# The audit sample (SPEC "Junk decisions", Candidates): 1 in AUDIT_KEEP_EVERY of the keeps Auto-KEEP would suppress
# and 1 in AUDIT_JUNK_EVERY of the junk hits Auto-JUNK would write stay candidates for review (plan ml-audit, D2).
AUDIT_KEEP_EVERY = 10
AUDIT_JUNK_EVERY = 20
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
    junk_threshold: float
    keep_threshold: float
    linear_weights: list[float]
    linear_bias: float
    trained_at: NotRequired[str]


class ScoreInput(NamedTuple):
    """Inputs needed to score 1 undecided candidate unit."""

    kind: str
    key: str
    series_key: str
    rgb: NDArray[np.uint8]
    where: str
    is_joined: bool
    text: str


class Score(NamedTuple):
    """ML prediction for 1 unit: junk probability and verdict ("junk" | "keep" | None)."""

    prob: float
    verdict: Literal["junk", "keep"] | None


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


_loaded: list[Bundle] = []
_batch_clip: dict[tuple[Path, int], tuple[ort.InferenceSession, str, str]] = {}
_failed: dict[Path, str] = {}


def audited(series_key: str, kind: str, key: str, verdict: Literal["junk", "keep"]) -> bool:
    """Whether a unit is in the audit sample for verdict: the same answer on every machine and every run."""
    every = AUDIT_KEEP_EVERY if verdict == "keep" else AUDIT_JUNK_EVERY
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


def check_bundle(cfg: config.Config) -> str | None:
    """Fast preflight check for `junk.ml_model`: verifies manifest schema and ONNX file presence (no 89 MB hash)."""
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
    for key in ("clip_file", "head_file"):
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

    The checks: the manifest (`read_manifest`), its model_id against `want_id`, the files' sha256, both sessions
    loading and running, the CLIP embedding's width and the head's input width.
    """
    m = read_manifest(folder / MANIFEST_NAME)
    if m["model_id"] != want_id:
        msg = f"ML manifest model_id {m['model_id']!r} != junk.ml_model {want_id!r}"
        raise ValueError(msg)
    clip_path = folder / m["clip_file"]
    head_path = folder / m["head_file"]
    for label, path, want in (("clip", clip_path, m["clip_sha256"]), ("head", head_path, m["head_sha256"])):
        got = _sha256(path)
        if got != want:
            msg = f"ML {label} file {path} sha256 {got} != manifest {want}"
            raise ValueError(msg)
    try:
        return _sessions(m, folder, clip_path, head_path)
    except (*_ORT_ERRORS, IndexError) as e:
        msg = f"ML model in {folder} does not load or run: {type(e).__name__}: {e}"
        raise ValueError(msg) from e


def _sessions(m: Manifest, folder: Path, clip_path: Path, head_path: Path) -> Bundle:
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
    )
    _probe(b)
    return b


def _probe(b: Bundle) -> None:
    """Run both models once on dummy input; ValueError when an output does not fit the manifest or the head."""
    emb = _embed_with_bundle(b, np.full((_CLIP_SIZE, _CLIP_SIZE, 3), 128, dtype=np.uint8))
    if emb.shape != b.lin_w.shape:
        msg = f"ML CLIP embedding dim {emb.shape} != manifest linear_weights len {b.lin_w.shape[0]}"
        raise ValueError(msg)
    shape = b.head.get_inputs()[0].shape
    head_dim = shape[-1] if shape else None
    if isinstance(head_dim, int) and head_dim != ml_features.HEAD_DIM:  # a fixed other width (None: dynamic)
        msg = f"ML head input width {head_dim!r} != {ml_features.HEAD_DIM}"
        raise ValueError(msg)
    _head_prob(b, np.zeros(ml_features.HEAD_DIM, dtype=np.float32))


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


def _embed_with_bundle(b: Bundle, rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    raw = b.clip.run([b.clip_out], {b.clip_in: prep_clip(rgb)})[0]
    arr = np.asarray(raw, dtype=np.float32)
    vec = arr[0, 0, :] if arr.ndim == _SEQ_NDIM else arr[0]
    norm = float(np.linalg.norm(vec)) + 1e-8
    return (vec / norm).astype(np.float32)


def embed_rgb_batch(cfg: config.Config, rgbs: Sequence[NDArray[np.uint8]], *, threads: int = 1) -> list[bytes]:
    """Return L2-normalized float16 CLIP embedding bytes for a batch of RGB images.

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
    x = np.concatenate([prep_clip(rgb) for rgb in rgbs], axis=0)
    try:
        raw = clip.run([clip_out], {clip_in: x})[0]
    except _ORT_ERRORS as e:
        raise errors.Unreachable(SERVICE, f"ML CLIP batch run: {type(e).__name__}: {e}") from e
    arr = np.asarray(raw, dtype=np.float32)
    vecs = arr[:, 0, :] if arr.ndim == _SEQ_NDIM else arr
    want_shape = (len(rgbs), b.lin_w.shape[0])
    if vecs.shape != want_shape:
        msg = f"ML CLIP batch embedding shape {vecs.shape} != {want_shape}"
        raise ValueError(msg)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    unit_vecs = vecs / norms
    return [unit_vecs[i].astype(np.float16).tobytes() for i in range(unit_vecs.shape[0])]


def _head_prob(b: Bundle, full_vec: NDArray[np.float32]) -> float:
    outs = b.head.run(None, {b.head_in: full_vec[None, :]})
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
    if arr.shape != (1, _BIN_CLASSES):
        msg = f"ML head probabilities shape {arr.shape} != (1, {_BIN_CLASSES})"
        raise ValueError(msg)
    p = float(arr[0, 1])
    if not math.isfinite(p) or not (0.0 <= p <= 1.0):
        msg = f"ML head probability out of [0, 1]: {p!r}"
        raise ValueError(msg)
    return p


def score(
    cfg: config.Config,
    bank: store.EmbeddingBank,
    index: store.Index,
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
    try:
        emb = _embed_with_bundle(b, inp.rgb)
    except _ORT_ERRORS as e:
        raise errors.Unreachable(SERVICE, f"ML CLIP run: {type(e).__name__}: {e}") from e
    logit = float(np.dot(emb, b.lin_w)) + b.lin_b
    lin_prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
    phash = ml_features.phash_features(inp.kind, inp.key, inp.series_key, index)
    tab = ml_features.tabular_vector(
        ml_features.TabularInput(inp.kind, ml_features.pixels(inp.rgb), inp.where, inp.is_joined, inp.text, phash),
        words,
    )
    knn = ml_features.knn_features(emb, inp.series_key, bank)
    full = np.concatenate([tab, np.array([lin_prob], dtype=np.float32), knn])
    try:
        prob = _head_prob(b, full)
    except _ORT_ERRORS as e:
        raise errors.Unreachable(SERVICE, f"ML head run: {type(e).__name__}: {e}") from e
    verdict: Literal["junk", "keep"] | None = None
    if prob >= b.manifest["junk_threshold"]:
        verdict = "junk"
    elif prob <= b.manifest["keep_threshold"]:
        verdict = "keep"
    return Score(prob, verdict)
