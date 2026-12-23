"""Offline trainer of the local ML junk gate's v3 bundle (SPEC "Junk decisions"): CLIP-ViT-B/32 + LightGBM head.

Reads active non-`ml` `decision` rows with active `signature` keys in 1 read-only snapshot:
- `content` and `junk` rows with readable images (across `<paths.candidates>/decided/` and optional
  `--extra-decided-dir`) are trained on;
- all active non-`ml` `signature` decisions build the pHash index (`decision_store.index_of`).
Each readable unit's pixel statistics, parsed `info.json` fields (isolated dual parser supporting redesigned
`QuestionInfo` and legacy `info.json`), and CLIP embedding go into a cache (`--cache`) keyed by CLIP revision,
`CACHE_VERSION`, and training rows. Reports held-out precision on the newest 20% of series, A2 `leaf` linear probe
metrics at `ml_scorer.SEMANTIC_PAGE_LIN_MIN`, `block` `<= 800 px` vs `800-1600 px` breakdown (D6.1), and optional
3-class evaluation (`--evaluate-3class`). With `--out`, writes a bundle built in `<out>.part/`, verified by
`ml_scorer.open_bundle`, then renamed. Read only, no lock. Needs the `train` dependency group.

python -m scripts.train_junk_ml [--config PATH] [--cache DIR] [--rebuild-cache] [--out DIR]
                                [--extra-decided-dir DIR ...] [--evaluate-3class]
                                [--keep-oof-target F] [--junk-oof-target F]
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple, Protocol, TypeIs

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

from manga_pipeline import config, db, status
from manga_pipeline.junk import decision_store, ml_features, ml_scorer, ocr, propose, question_store

CACHE_DEFAULT = "state/ml-cache"
CLIP_REPO = "Xenova/clip-vit-base-patch32"
CLIP_HF_FILE = "onnx/vision_model_quantized.onnx"
CLIP_REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"  # serves sha256 583fd111..., clip_b32_v1's CLIP
CLIP_OUT_NAME = "clip_b32_int8.onnx"
HEAD_OUT_NAME = "junk_head.onnx"
TEXT_OUT_NAME = "text_model.npz"
CACHE_VERSION = 5  # v3 features: unit_kind, zone, page_end replacing legacy where
TRAIN_SHARE = 0.80  # earliest series by first decision train; rest test
BATCH_SIZE = 64
IO_WORKERS = 12
PROGRESS_BATCHES = 25
FOLDS = 5
LINEAR_ALPHA = 0.5  # 1 / C for C 2.0 (scikit-learn 1.10 replaces C with alpha; same results)
LINEAR_ITER = 500
TEXT_MIN_DF = 3
TEXT_ITER = 2000
PARITY_MAX = 1e-5
MIN_HITS = 20
JUNK_TARGETS = (0.998, 0.995, 0.99, 0.985)
KEEP_TARGETS = (0.98, 0.97, 0.96, 0.95)
TODAY_KEEP = 0.95
REPORT_KINDS = ("block", "leaf", "page_end")
REWRITE_SOURCES = ("rewrite crop-page", "rewrite remove-pages", "rewrite cut-strip")
REST_REASON = "the rest of a block whose edge piece is junk"
KEEP_SKIPPED_REASONS = (
    ml_scorer.OWN_SEMANTIC_REASON,
    "offered by a person",
    "offered",
    "cut by junk cut at row",
    *REWRITE_SOURCES,
)

# LEGACY: mapping of pre-redesign info.json fields to v3 unit_kind/zone/page_end.
_LEGACY_KIND_MAP: dict[str, str] = {
    "block": "block",
    "piece": "block",
    "page": "leaf",
    "band": "page_end",
    "probe": "probe",
}
_LEGACY_WHERE_MAP: dict[str, tuple[str, str | None]] = {
    "head": ("first", None),
    "tail": ("last", None),
    "top": ("body", "top"),
    "bottom": ("body", "bottom"),
}

_DECISION_ROWS_SQL = """
SELECT id, series_key, nature, determiner, command, decided_at, images, key_value
FROM (
    SELECT DISTINCT ON (d.id)
           d.id, d.series_key, d.nature, d.determiner, d.command, d.decided_at, d.images, k.key_value
    FROM decision d
    JOIN decision_key k
      ON k.decision_id = d.id AND k.series_key = d.series_key AND k.active AND k.key_kind = 'signature'
    WHERE d.active
      AND d.determiner <> 'ml'
      AND d.nature IN ('content', 'junk')
    ORDER BY d.id, k.key_value
) sub
ORDER BY decided_at, id
"""

_CONTAINS_JUNK_SQL = """
SELECT id, series_key, nature, determiner, command, decided_at, images, key_value
FROM (
    SELECT DISTINCT ON (d.id)
           d.id, d.series_key, d.nature, d.determiner, d.command, d.decided_at, d.images, k.key_value
    FROM decision d
    JOIN decision_key k
      ON k.decision_id = d.id AND k.series_key = d.series_key AND k.active AND k.key_kind = 'signature'
    WHERE d.active
      AND d.determiner <> 'ml'
      AND d.nature = 'contains junk'
    ORDER BY d.id, k.key_value
) sub
ORDER BY decided_at, id
"""

_NO_TRAIN_IMAGES_SQL = """
SELECT DISTINCT m.images
FROM decision m
WHERE m.images IS NOT NULL AND m.active AND 'no-train' = ANY(m.tags)
"""

_INDEX_DECISIONS_SQL = """
SELECT id, series_key, nature, determiner, subject, origin, tags, command, found_by,
       resolves, images, decided_at, written_by, retired_by, superseded_by, active, geometry
FROM decision
WHERE active AND determiner <> 'ml' AND nature IN ('content', 'junk', 'contains junk')
ORDER BY id
"""

_INDEX_KEYS_SQL = """
SELECT k.decision_id, k.key_kind, k.key_value, k.unit_height
FROM decision_key k
JOIN decision d ON d.id = k.decision_id
WHERE k.active AND k.key_kind = 'signature' AND d.active AND d.determiner <> 'ml'
  AND d.nature IN ('content', 'junk', 'contains junk')
ORDER BY k.decision_id, k.key_value
"""

type F32 = NDArray[np.float32]
type F64 = NDArray[np.float64]
type I8 = NDArray[np.int8]
type I32 = NDArray[np.int32]
type I64 = NDArray[np.int64]
type Mask = NDArray[np.bool_]
type Obj = NDArray[np.object_]
type IndexKey = tuple[int, str, str, int | None]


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


class ParsedInfo(NamedTuple):
    """Normalized `info.json` fields extracted by the redesigned or isolated legacy parser."""

    unit_kind: str
    zone: str
    page_end: str | None
    text: str
    has_info: bool
    rows: tuple[int, int]
    height: int
    unit_height: int
    removed: tuple[tuple[int, int], ...]
    chapters: int
    rest: bool
    keep_skipped: bool


class Unit(NamedTuple):
    """What the cache keeps of 1 decision row's unit: its id, pixels, and parsed `info.json` fields."""

    row_id: int
    pix: ml_features.Pixels
    unit_kind: str
    zone: str
    page_end: str | None
    text: str
    has_info: bool
    rows: tuple[int, int]
    height: int
    unit_height: int
    removed: tuple[tuple[int, int], ...]
    chapters: int
    rest: bool
    keep_skipped: bool


class Prepped(NamedTuple):
    """1 decision row ready to embed: what the cache keeps, and its CLIP input batch of 1."""

    unit: Unit
    clip_in: F32


class Cached(NamedTuple):
    """The cache: per readable training row its id, pixels, v3 `info.json` fields, and CLIP embedding."""

    ids: I64
    stats: F32  # (n, 11) ml_features.pixel_features
    size: I32  # (n, 2) width, height
    unit_kind: Obj
    zone: Obj
    page_end: Obj
    text: Obj
    has_info: I8
    rows: I32  # (n, 2) [start, end); -1: none stored (or leaf/page_end per D6.2)
    height: I32  # -1: none stored (or leaf/page_end per D6.2)
    unit_height: I32  # -1: none stored; used by _block_norm_heights (D6.1 train/serve parity)
    removed: Obj  # per row a tuple of (start, end) ranges
    chapters: I32  # -1: none stored
    rest: I8
    keep_skipped: I8
    emb: F32


class Corpus(NamedTuple):
    """The cached rows joined to their decision rows: v3 kind, key, series, label, eligibility, and split."""

    cached: Cached
    kinds: Obj
    keys: Obj
    series: Obj
    y: I8
    eligible: Mask
    acted_like: Mask
    is_test: Mask
    no_context: Mask
    junk_eligible: Mask


class IndexData(NamedTuple):
    """All active non-ML signature decisions and keys loaded for `decision_store.index_of`."""

    decisions: Sequence[decision_store.DecisionRow]
    key_rows: Sequence[IndexKey]


class LoadedRows(NamedTuple):
    """Snapshot result from `load_rows`: binary rows, training rows, index rows, and optional 3-class rows."""

    rows: list[db.Row]
    train_rows: list[db.Row]
    index_data: IndexData
    extra_3class: list[db.Row]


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


def _resolve_unit_dir(name: str, roots: Sequence[Path]) -> Path | None:
    for root in roots:
        cand = root / name
        if (cand / "unit.png").is_file():
            return cand
    return None


def _is_obj_dict(v: object) -> TypeIs[dict[str, object]]:
    return isinstance(v, dict)


def _is_obj_list(v: object) -> TypeIs[list[object]]:
    return isinstance(v, list)


def _parse_removed_ranges(raw_val: object, path: Path) -> tuple[tuple[int, int], ...]:
    if not raw_val:
        return ()
    if not _is_obj_list(raw_val):
        msg = f"{path}: removed must be a list"
        raise ValueError(msg)
    out_ranges: list[tuple[int, int]] = []
    for entry in raw_val:
        if not _is_obj_dict(entry):
            msg = f"{path}: removed entry must be an object"
            raise ValueError(msg)
        out_ranges.append((_int_or_neg1(entry["start"]), _int_or_neg1(entry["end"])))
    return tuple(out_ranges)


def _int_or_neg1(val: object) -> int:
    if val is None or isinstance(val, bool):
        return -1
    if isinstance(val, (int, float, str)):
        return int(val)
    msg = f"expected int-compatible value, got {type(val).__name__}"
    raise TypeError(msg)


def _parse_block_rows_height(
    unit_kind: str,
    pos: Mapping[str, object] | None,
) -> tuple[tuple[int, int], int]:
    """D6.2: store canvas `rows` and `height` ONLY on `block` units; `leaf`/`page_end` use `(-1, -1)` and `-1`."""
    if unit_kind != "block" or pos is None:
        return (-1, -1), -1
    rows = (-1, -1)
    stored = pos.get("rows")
    if _is_obj_list(stored) and len(stored) >= len(rows):
        rows = (_int_or_neg1(stored[0]), _int_or_neg1(stored[1]))
    height = _int_or_neg1(pos.get("height", -1))
    return rows, height


# LEGACY: isolated parser for pre-redesign `info.json` (`kind` / `position.where` / `reason`).
def _parse_legacy_info(raw: Mapping[str, object], path: Path) -> ParsedInfo:
    raw_kind = str(raw.get("kind") or "")
    unit_kind = _LEGACY_KIND_MAP.get(raw_kind, raw_kind)
    pos_raw = raw.get("position")
    pos: Mapping[str, object] | None = pos_raw if _is_obj_dict(pos_raw) else None
    where = str(pos.get("where") or "").lower() if pos is not None else ""
    zone, page_end = _LEGACY_WHERE_MAP.get(where, ("body", None))
    text = str(raw.get("text") or "")
    reason = str(raw.get("reason") or "")
    rest = REST_REASON in reason
    keep_skipped = any(r in reason for r in KEEP_SKIPPED_REASONS)
    try:
        removed = _parse_removed_ranges(raw.get("removed"), path)
        chapters = _int_or_neg1(raw.get("chapters", -1))
        rows, height = _parse_block_rows_height(unit_kind, pos)
    except (KeyError, TypeError, ValueError) as err:
        msg = f"{path}: malformed legacy field ({err!r})"
        raise ValueError(msg) from err
    return ParsedInfo(
        unit_kind,
        zone,
        page_end,
        text,
        has_info=True,
        rows=rows,
        height=height,
        unit_height=-1,
        removed=removed,
        chapters=chapters,
        rest=rest,
        keep_skipped=keep_skipped,
    )


def _parse_redesigned_info(raw: Mapping[str, object], path: Path) -> ParsedInfo:
    unit_kind = str(raw.get("unit_kind") or "")
    zone = str(raw.get("zone") or "body")
    pe_raw = raw.get("page_end")
    page_end = str(pe_raw) if isinstance(pe_raw, str) and pe_raw else None
    text = str(raw.get("text") or "")
    reasons_raw = raw.get("reasons")
    reasons = [str(r) for r in reasons_raw] if _is_obj_list(reasons_raw) else []
    own_sem = bool(raw.get("semantic_own_series", False))
    keep_skipped = own_sem or any(k in r for r in reasons for k in KEEP_SKIPPED_REASONS)
    pos_raw = raw.get("position")
    pos: Mapping[str, object] | None = pos_raw if _is_obj_dict(pos_raw) else None
    try:
        removed = _parse_removed_ranges(raw.get("removed"), path)
        chapters = _int_or_neg1(raw.get("chapters", -1))
        rows, height = _parse_block_rows_height(unit_kind, pos)
        unit_height = _int_or_neg1(raw.get("unit_height", -1))
    except (KeyError, TypeError, ValueError) as err:
        msg = f"{path}: malformed field ({err!r})"
        raise ValueError(msg) from err
    return ParsedInfo(
        unit_kind,
        zone,
        page_end,
        text,
        has_info=True,
        rows=rows,
        height=height,
        unit_height=unit_height,
        removed=removed,
        chapters=chapters,
        rest=False,
        keep_skipped=keep_skipped,
    )


def parse_info_file(info_path: Path) -> ParsedInfo:
    """Read and normalize either a redesigned `QuestionInfo` or legacy `info.json` snapshot."""
    raw: object = json.loads(info_path.read_text(encoding="utf-8"))
    if not _is_obj_dict(raw):
        msg = f"{info_path}: info.json must be a JSON object"
        raise ValueError(msg)
    if "unit_kind" in raw:
        return _parse_redesigned_info(raw, info_path)
    if "kind" in raw:
        return _parse_legacy_info(raw, info_path)
    msg = f"{info_path}: info.json has neither 'unit_kind' nor legacy 'kind'"
    raise ValueError(msg)


def _empty_info() -> ParsedInfo:
    return ParsedInfo(
        "",
        "body",
        None,
        "",
        has_info=False,
        rows=(-1, -1),
        height=-1,
        unit_height=-1,
        removed=(),
        chapters=-1,
        rest=False,
        keep_skipped=False,
    )


def prep_row(row: db.Row, decided_roots: Path | Sequence[Path]) -> Prepped | None:
    """Return the row's CLIP input, pixels, and parsed `info.json` fields (None: unreadable or missing unit)."""
    roots = (decided_roots,) if isinstance(decided_roots, Path) else tuple(decided_roots)
    img_dir = _resolve_unit_dir(str(row["images"]), roots)
    if img_dir is None:
        return None
    try:
        with Image.open(img_dir / "unit.png") as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    info_path = img_dir / "info.json"
    if info_path.is_file():
        try:
            parsed = parse_info_file(info_path)
        except (OSError, json.JSONDecodeError):
            parsed = _empty_info()
    else:
        parsed = _empty_info()
    unit = Unit(
        int(row["id"]),
        ml_features.pixels(rgb),
        parsed.unit_kind,
        parsed.zone,
        parsed.page_end,
        parsed.text,
        parsed.has_info,
        parsed.rows,
        parsed.height,
        parsed.unit_height,
        parsed.removed,
        parsed.chapters,
        parsed.rest,
        parsed.keep_skipped,
    )
    return Prepped(unit, ml_scorer.prep_clip(rgb))


def _batches(rows: Sequence[db.Row]) -> Iterator[tuple[int, Sequence[db.Row]]]:
    for start in range(0, len(rows), BATCH_SIZE):
        yield start, rows[start : start + BATCH_SIZE]


def _empty_or_str(values: Sequence[str | None]) -> Obj:
    arr = np.empty(len(values), dtype=object)
    arr[:] = values
    return arr


def build_cache(rows: Sequence[db.Row], decided_roots: Path | Sequence[Path], sess: ClipSession) -> Cached:
    """Read and embed every readable row, each alone (`ml_scorer.embed_one`, as serving); kept as float16."""
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    out_name = "image_embeds" if "image_embeds" in out_names else out_names[0]

    def run(x: F32) -> object:
        return sess.run([out_name], {in_name: x})[0]

    items: list[Unit] = []
    embs: list[NDArray[np.float16]] = []
    t1 = time.perf_counter()

    def prep(row: db.Row) -> Prepped | None:
        return prep_row(row, decided_roots)

    with ThreadPoolExecutor(max_workers=IO_WORKERS) as pool:
        for start, chunk in _batches(rows):
            prepped = [item for item in pool.map(prep, chunk) if item is not None]
            if not prepped:
                continue
            items += [item.unit for item in prepped]
            embs += [ml_scorer.embed_one(run, item.clip_in).astype(np.float16) for item in prepped]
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
        _empty_or_str([i.unit_kind for i in items]),
        _empty_or_str([i.zone for i in items]),
        _empty_or_str([i.page_end for i in items]),
        _empty_or_str([i.text for i in items]),
        np.array([i.has_info for i in items], dtype=np.int8),
        np.array([i.rows for i in items], dtype=np.int32),
        np.array([i.height for i in items], dtype=np.int32),
        np.array([i.unit_height for i in items], dtype=np.int32),
        object_array([i.removed for i in items]),
        np.array([i.chapters for i in items], dtype=np.int32),
        np.array([i.rest for i in items], dtype=np.int8),
        np.array([i.keep_skipped for i in items], dtype=np.int8),
        np.stack(embs, axis=0).astype(np.float32),
    )


def object_array(values: Sequence[tuple[tuple[int, int], ...]]) -> Obj:
    """Return a 1-d object array of tuples (numpy would stack equal-length tuples into a 2-d array)."""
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
            unit_kind=c.unit_kind,
            zone=c.zone,
            page_end=c.page_end,
            text=c.text,
            has_info=c.has_info,
            rows=c.rows,
            height=c.height,
            unit_height=c.unit_height,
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
            np.asarray(d["unit_kind"], dtype=object),
            np.asarray(d["zone"], dtype=object),
            np.asarray(d["page_end"], dtype=object),
            np.asarray(d["text"], dtype=object),
            np.asarray(d["has_info"], dtype=np.int8),
            np.asarray(d["rows"], dtype=np.int32),
            np.asarray(d["height"], dtype=np.int32),
            np.asarray(d["unit_height"], dtype=np.int32),
            np.asarray(d["removed"], dtype=object),
            np.asarray(d["chapters"], dtype=np.int32),
            np.asarray(d["rest"], dtype=np.int8),
            np.asarray(d["keep_skipped"], dtype=np.int8),
            np.asarray(d["emb"]).astype(np.float32),
        )


def cache_name(train_rows: Sequence[db.Row], decided_roots: Sequence[Path] = ()) -> str:
    """Return the cache file's name: CLIP revision, cache layout, roots, and digest of training rows."""
    h = hashlib.sha256()
    for root in decided_roots:
        h.update(f"root|{root.resolve()}\n".encode())
    for r in train_rows:
        h.update(f"{r['id']}|{r['nature']}|{r['images']}\n".encode())
    return f"full_dataset_{CLIP_REVISION[:12]}_c{CACHE_VERSION}_{h.hexdigest()[:12]}.npz"


def _to_decision_row(r: db.Row) -> decision_store.DecisionRow:
    tags_raw = r["tags"]
    tags = tuple(str(t) for t in tags_raw) if tags_raw else ()
    return decision_store.DecisionRow(
        id=int(r["id"]),
        series_key=str(r["series_key"]),
        nature=str(r["nature"]),
        determiner=str(r["determiner"]),
        subject=str(r["subject"]) if r["subject"] is not None else None,
        origin=str(r["origin"]) if r["origin"] is not None else None,
        tags=tags,
        command=str(r["command"]) if r["command"] is not None else None,
        found_by=str(r["found_by"]) if r["found_by"] is not None else None,
        resolves=int(r["resolves"]) if r["resolves"] is not None else None,
        images=str(r["images"]) if r["images"] is not None else None,
        decided_at=str(r["decided_at"]),
        written_by=int(r["written_by"]) if r["written_by"] is not None else None,
        retired_by=int(r["retired_by"]) if r["retired_by"] is not None else None,
        superseded_by=int(r["superseded_by"]) if r["superseded_by"] is not None else None,
        active=bool(r["active"]),
        geometry=str(r["geometry"]) if r["geometry"] is not None else None,
    )


def load_rows(cfg: config.Config, *, include_3class: bool = False) -> LoadedRows:
    """Load active non-ML signature `decision` rows, pHash index rows, and optional `contains junk` rows."""
    t0 = time.perf_counter()
    with db.read_only_snapshot(cfg) as conn:
        rows = conn.execute(_DECISION_ROWS_SQL).fetchall()
        marked = {str(r[0]) for r in conn.execute(_NO_TRAIN_IMAGES_SQL).fetchall()}
        idx_decisions = [_to_decision_row(r) for r in conn.execute(_INDEX_DECISIONS_SQL).fetchall()]
        idx_keys: list[IndexKey] = [
            (int(r[0]), str(r[1]), str(r[2]), int(r[3]) if r[3] is not None else None)
            for r in conn.execute(_INDEX_KEYS_SQL).fetchall()
        ]
        extra_3class = (
            [
                r
                for r in conn.execute(_CONTAINS_JUNK_SQL).fetchall()
                if r["images"] is not None and str(r["images"]) not in marked
            ]
            if include_3class
            else []
        )
    with_images = [r for r in rows if r["images"] is not None]
    train_rows = [r for r in with_images if str(r["images"]) not in marked]
    out(
        f"Loaded {len(rows)} active non-ML rows ({len(with_images)} with images, "
        f"{len(with_images) - len(train_rows)} of them no-train) in {time.perf_counter() - t0:.1f}s"
    )
    return LoadedRows(rows, train_rows, IndexData(idx_decisions, idx_keys), extra_3class)


def build_phash_index(idx_data: IndexData, *, exclude_series: set[str] | None = None) -> decision_store.Index:
    """Build a `decision_store.Index`, optionally excluding held-out test series."""
    if not exclude_series:
        return decision_store.index_of(idx_data.decisions, idx_data.key_rows)
    decs = [d for d in idx_data.decisions if d.series_key not in exclude_series]
    keep_ids = {d.id for d in decs}
    keys = [k for k in idx_data.key_rows if k[0] in keep_ids]
    return decision_store.index_of(decs, keys)


def train_series_of(rows: Sequence[db.Row]) -> set[str]:
    """Return the earliest TRAIN_SHARE of series by first decision (rest test: 0 overlap)."""
    series_first: dict[str, str] = {}
    for r in rows:
        sk: str = str(r["series_key"])
        if sk not in series_first:
            series_first[sk] = str(r["decided_at"])
    ordered = sorted(series_first, key=lambda s: series_first[s])
    cut = int(len(ordered) * TRAIN_SHARE)
    out(f"Series split: {cut} train, {len(ordered) - cut} test (0 overlap)")
    return set(ordered[:cut])


def _block_norm_heights(c: Cached) -> I32:
    """Return 1000 px normalized height per row: stored `unit_height`, else `propose.norm_height` of `unit.png`."""
    out_h = np.empty(len(c.ids), dtype=np.int32)
    for i in range(len(c.ids)):
        uh = int(c.unit_height[i])
        out_h[i] = uh if uh > 0 else propose.norm_height(int(c.size[i, 1]), int(c.size[i, 0]))
    return out_h


def corpus(c: Cached, train_rows: Sequence[db.Row]) -> Corpus:
    """Join cached rows to their `decision` rows: v3 kind, key, series, label, eligibility, and split."""
    by_id = {int(r["id"]): r for r in train_rows}
    rows = [by_id[int(i)] for i in c.ids]
    train_series = train_series_of(train_rows)
    kinds = c.unit_kind
    nh = _block_norm_heights(c)
    eligible = np.array(
        [
            ml_features.scorable(str(k), int(h)) and not bool(rest)
            for k, h, rest in zip(kinds.tolist(), nh.tolist(), c.rest.tolist(), strict=True)
        ],
        dtype=np.bool_,
    )
    junk_eligible = np.array(
        [
            ml_features.auto_junk_eligible(str(k), int(h)) and not bool(rest)
            for k, h, rest in zip(kinds.tolist(), nh.tolist(), c.rest.tolist(), strict=True)
        ],
        dtype=np.bool_,
    )
    acted_like = eligible & (c.chapters >= 0) & (c.chapters < propose.RECURRING_MIN) & (c.keep_skipped == 0)
    return Corpus(
        c,
        kinds,
        np.array([str(r["key_value"]) for r in rows], dtype=object),
        np.array([str(r["series_key"]) for r in rows], dtype=object),
        np.array([1 if r["nature"] == "junk" else 0 for r in rows], dtype=np.int8),
        eligible,
        acted_like,
        np.array([str(r["series_key"]) not in train_series for r in rows], dtype=np.bool_),
        np.array([r["command"] in REWRITE_SOURCES for r in rows], dtype=np.bool_),
        junk_eligible,
    )


def context(cp: Corpus) -> F32:
    """Return each row's 7 context features (`ml_features.context_vector`); `no_context` rows are all -1."""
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
    """Return each text's score by `ml_features.text_score` (`ml_features.NO_TEXT` for no text)."""
    return np.array([ml_features.text_score(str(t), model) for t in texts.tolist()], dtype=np.float32)


def oof_text(texts: Obj, y: I8, groups: Obj) -> F32:
    """Return the text model's out-of-fold scores by series fold."""
    oof = np.zeros(len(y), dtype=np.float32)
    for ti, vi in GroupKFold(n_splits=FOLDS).split(np.zeros((len(y), 1), dtype=np.float32), y, groups):
        oof[vi] = text_probs(text_model(*fit_text(texts[ti], y[ti])), texts[vi])
    return oof


def write_text_model(path: Path, model: ml_features.TextModel) -> None:
    """Write the text model as `ml_scorer.read_text_model` reads it."""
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
    """Raise ParityError unless `ml_features.text_score` matches scikit-learn within PARITY_MAX."""
    docs = [str(t) for t in texts.tolist() if str(t).strip()]
    ref = np.asarray(lr.predict_proba(vec.transform(docs))[:, 1], dtype=np.float64)
    mine = np.array([ml_features.text_score(d, model) for d in docs], dtype=np.float64)
    max_diff = float(np.max(np.abs(ref - mine))) if docs else 0.0
    out(f"Text model parity max |p_score - p_sklearn| = {max_diff:.2e} over {len(docs)} texts (target < 1e-5)")
    if not max_diff < PARITY_MAX:
        msg = f"text model parity failed: {max_diff}"
        raise ParityError(msg)


def tabular(cp: Corpus, index: decision_store.Index, words: ocr.WordLists) -> F32:
    """Return each row's 32 v3 tabular features, its pHash features against `index`."""
    t0 = time.perf_counter()
    c = cp.cached
    vecs = [
        ml_features.tabular_vector(
            ml_features.TabularInput(
                unit_kind=str(cp.kinds[i]),
                pix=ml_features.Pixels(int(c.size[i, 0]), int(c.size[i, 1]), tuple(c.stats[i].tolist())),
                zone=str(c.zone[i]),
                page_end=str(c.page_end[i]) if c.page_end[i] is not None else None,
                text=str(c.text[i]),
                phash=ml_features.phash_features(str(cp.keys[i]), str(cp.series[i]), index),
                has_info=bool(c.has_info[i]),
            ),
            words,
        )
        for i in range(len(cp.y))
    ]
    out(f"Tabular features of {len(vecs)} rows in {time.perf_counter() - t0:.1f}s")
    return np.stack(vecs, axis=0).astype(np.float32)


def knn(e_q: F32, c_q: I64, e_b: F32, y_b: I8, c_b: I64) -> F32:
    """Return the 7 kNN features (`ml_features.knn_matrix`) of each query against the bank, timed."""
    t0 = time.perf_counter()
    feats = ml_features.knn_matrix(e_q, c_q, e_b, y_b, c_b)
    out(f"kNN features of {len(e_q)} rows in {time.perf_counter() - t0:.1f}s")
    return feats


def classifier() -> lgb.LGBMClassifier:
    """Return the head's binary LightGBM classifier, untrained."""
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


def classifier_3class() -> lgb.LGBMClassifier:
    """Return the experimental 3-class LightGBM classifier (`content=0`, `junk=1`, `contains junk=2`)."""
    return lgb.LGBMClassifier(
        objective="multiclass",
        metric="multi_logloss",
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_estimators=400,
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


def thresholds(
    oof: F64, y: I8, junk_eligible: Mask, acted_like: Mask, targets: tuple[float, float]
) -> tuple[float, float]:
    """Return `(junk_t, keep_t)` at the `(junk, keep)` precision targets."""
    return (
        pick_threshold_high(oof[junk_eligible], y[junk_eligible], targets[0]),
        pick_threshold_low(oof[acted_like], y[acted_like], targets[1]),
    )


def head_onnx(clf: lgb.LGBMClassifier, width: int) -> bytes:
    """Return the head exported as ONNX (probabilities as a plain tensor)."""
    model = convert_lightgbm(clf, initial_types=[("input", FloatTensorType([None, width]))], zipmap=False)
    return model.SerializeToString()


def check_parity(head_bytes: bytes, x: F32, probs: F64) -> None:
    """Raise ParityError unless the ONNX head matches LightGBM probabilities within PARITY_MAX."""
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


def _report_leaf_probe(prob_lin_te: F32, y_te: I8, k_te: Obj) -> None:
    leaf_mask = k_te == "leaf"
    n_leaf = int(leaf_mask.sum())
    n_junk = int((y_te[leaf_mask] == 1).sum())
    hit = leaf_mask & (prob_lin_te >= ml_scorer.SEMANTIC_PAGE_LIN_MIN)
    n_hit = int(hit.sum())
    ok = int((y_te[hit] == 1).sum())
    prec = 100.0 * ok / n_hit if n_hit else 0.0
    rec = 100.0 * ok / max(n_junk, 1)
    out(
        f"\n--- A2 leaf linear probe (p>={ml_scorer.SEMANTIC_PAGE_LIN_MIN:.2f}) ---\n"
        f"  {ok}/{n_hit} ({prec:5.2f}%, {_bound(ok, n_hit)}) recall {rec:5.1f}% of {n_junk} junk leaves "
        f"({n_leaf} total leaves)"
    )


def _report_block_heights(
    cp: Corpus,
    probs_te: F64,
    junk_t: float,
    keep_t: float,
) -> None:
    te = cp.is_test
    y_te, k_te, el_te, al_te = cp.y[te], cp.kinds[te], cp.eligible[te], cp.acted_like[te]
    nh_te = _block_norm_heights(cp.cached)[te]
    is_blk = k_te == "block"
    out("\n--- D6.1 block height breakdown (<= 800 px vs 800-1600 px; 800-1600 Auto-JUNK held at runtime) ---")
    for label, mask in (
        ("<=800", is_blk & (nh_te <= ml_features.MAX_BLOCK_AUTO_JUNK_PX)),
        ("800-1600", is_blk & (nh_te > ml_features.MAX_BLOCK_AUTO_JUNK_PX) & (nh_te <= ml_features.MAX_BLOCK_PX)),
    ):
        j_hit = mask & el_te & (probs_te >= junk_t)
        k_hit = mask & al_te & (probs_te <= keep_t)
        jn, jok = int(j_hit.sum()), int((y_te[j_hit] == 1).sum())
        kn, kok = int(k_hit.sum()), int((y_te[k_hit] == 0).sum())
        out(
            f"  block {label:8s}: n={int(mask.sum()):4d} | Auto-JUNK {jok}/{jn} ({_bound(jok, jn)}) | "
            f"Auto-KEEP {kok}/{kn} ({_bound(kok, kn)})"
        )


def evaluate(cp: Corpus, x_tab: F32, targets: tuple[float, float]) -> None:
    """Train on the train series and report held-out precision on the test series' eligible units."""
    tr, te = ~cp.is_test, cp.is_test
    c = cp.cached
    e = c.emb
    y_tr, g_tr, e_tr = cp.y[tr], cp.series[tr], e[tr]
    y_te, e_te = cp.y[te], e[te]
    el_tr, al_tr, je_tr = cp.eligible[tr], cp.acted_like[tr], cp.junk_eligible[tr]
    out(f"Split counts: train={len(y_tr)} (junk={(y_tr == 1).sum()}), test={len(y_te)} (junk={(y_te == 1).sum()})")
    n_al_te = cp.acted_like[te].sum()
    out(
        f"Acted-like (keep threshold rows): train={al_tr.sum()} of {el_tr.sum()} eligible "
        f"({je_tr.sum()} junk-eligible), test={n_al_te}"
    )

    oof_lin = oof_linear(e_tr, y_tr, g_tr)
    prob_lin_te = linear().fit(e_tr, y_tr).predict_proba(e_te)[:, 1].astype(np.float32)
    codes, _ = decision_store.series_codes(cp.series)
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
        report(label, cp, KeepSplit(oof, y_tr, el_tr, al_tr, je_tr), probs_te, targets)
        heads.append((oof, probs_te))
    (oof_full, probs_full), (oof_base, probs_base) = heads
    junk_t_full, keep_t_full = thresholds(oof_full, y_tr, je_tr, al_tr, targets)
    _report_leaf_probe(prob_lin_te, y_te, cp.kinds[te])
    _report_block_heights(cp, probs_full, junk_t_full, keep_t_full)
    junk_t, keep_t = thresholds(oof_base, y_tr, je_tr, al_tr, targets)
    out("\n" + compare(Compared(probs_full, probs_base, y_te, cp.junk_eligible[te], cp.acted_like[te]), junk_t, keep_t))


class EvalContext(NamedTuple):
    """Precomputed evaluation index, binary tabular matrix, and OCR word lists shared with `evaluate_3class`."""

    eval_idx: decision_store.Index
    x_tab: F32
    words: ocr.WordLists


def evaluate_3class(
    cp: Corpus,
    extra_rows: Sequence[db.Row],
    extra_cache: Cached,
    ectx: EvalContext,
) -> None:
    """Evaluate an experimental 3-class LightGBM (`content=0`, `junk=1`, `contains junk=2`) on the same split."""
    if not extra_rows or len(extra_cache.ids) == 0:
        out("\n--- 3-class evaluation skipped: 0 readable 'contains junk' rows ---")
        return
    train_series = set(cp.series[~cp.is_test].tolist())
    test_series = set(cp.series[cp.is_test].tolist())
    by_id = {int(r["id"]): r for r in extra_rows}
    ex_rows = [by_id[int(i)] for i in extra_cache.ids]
    ex_series = np.array([str(r["series_key"]) for r in ex_rows], dtype=object)
    ex_is_test = np.array([s in test_series for s in ex_series.tolist()], dtype=np.bool_)
    tr_ex = np.array([s in train_series for s in ex_series.tolist()], dtype=np.bool_)
    if not np.any(tr_ex):
        out("\n--- 3-class evaluation skipped: 0 training 'contains junk' rows ---")
        return
    ex_y = np.full(len(ex_rows), 2, dtype=np.int8)
    x_bin = np.hstack([ectx.x_tab, cp.cached.emb]).astype(np.float32)
    ex_vecs = [
        ml_features.tabular_vector(
            ml_features.TabularInput(
                unit_kind=str(extra_cache.unit_kind[i]),
                pix=ml_features.Pixels(
                    int(extra_cache.size[i, 0]), int(extra_cache.size[i, 1]), tuple(extra_cache.stats[i].tolist())
                ),
                zone=str(extra_cache.zone[i]),
                page_end=str(extra_cache.page_end[i]) if extra_cache.page_end[i] is not None else None,
                text=str(extra_cache.text[i]),
                phash=ml_features.phash_features(str(ex_rows[i]["key_value"]), str(ex_series[i]), ectx.eval_idx),
                has_info=bool(extra_cache.has_info[i]),
            ),
            ectx.words,
        )
        for i in range(len(ex_rows))
    ]
    x_ex = np.hstack([np.stack(ex_vecs, axis=0).astype(np.float32), extra_cache.emb]).astype(np.float32)
    tr_bin = ~cp.is_test
    te_bin = cp.is_test
    x_tr = np.vstack([x_bin[tr_bin], x_ex[tr_ex]])
    y_tr = np.concatenate([cp.y[tr_bin], ex_y[tr_ex]])
    x_te = np.vstack([x_bin[te_bin], x_ex[ex_is_test]]) if np.any(ex_is_test) else x_bin[te_bin]
    y_te = np.concatenate([cp.y[te_bin], ex_y[ex_is_test]]) if np.any(ex_is_test) else cp.y[te_bin]
    clf = classifier_3class().fit(x_tr, y_tr)
    pred = np.argmax(clf.predict_proba(x_te), axis=1).astype(np.int64)
    out(
        f"\n--- 3-class evaluation (train contains_junk={int(tr_ex.sum())}, "
        f"test contains_junk={int(ex_is_test.sum())}) ---"
    )
    for cls_id, name in ((0, "content"), (1, "junk"), (2, "contains junk")):
        m = y_te == cls_id
        n = int(m.sum())
        ok = int((pred[m] == cls_id).sum())
        out(f"  {name:14s}: recall {ok}/{n} ({100.0 * ok / max(n, 1):5.1f}%)")
    j_ok = int(((pred == 1) & (y_te == 1)).sum())
    j_n = int((pred == 1).sum())
    out(f"  junk vs non-junk precision: {j_ok}/{j_n} ({_bound(j_ok, j_n)})")


def report(label: str, cp: Corpus, tr: "KeepSplit", probs_te: F64, targets: tuple[float, float]) -> None:
    """Print 1 head's held-out lines: ROC-AUC, Auto-JUNK sweep, and Auto-KEEP lines."""
    te = cp.is_test
    y_te, k_te, el_te, al_te, je_te = cp.y[te], cp.kinds[te], cp.eligible[te], cp.acted_like[te], cp.junk_eligible[te]
    out(
        f"\n================ HELD-OUT TEST RESULTS, {label} "
        f"(n={len(y_te)}, eligible={el_te.sum()}, junk_eligible={je_te.sum()}) ================"
    )
    auc_all, auc_elig = roc_auc_score(y_te, probs_te), roc_auc_score(y_te[el_te], probs_te[el_te])
    out(f"Test ROC-AUC (all): {auc_all:.5f}  |  Eligible: {auc_elig:.5f}")
    oof_je, y_je = tr.oof[tr.junk_eligible], tr.y[tr.junk_eligible]

    out("\n--- Auto-JUNK on JUNK-ELIGIBLE unseen-series items ---")
    for target in sorted({*JUNK_TARGETS, targets[0]}, reverse=True):
        t = pick_threshold_high(oof_je, y_je, target)
        m = (probs_te >= t) & je_te
        n_hit, ok, tot = int(m.sum()), int((y_te[m] == 1).sum()), int((y_te[je_te] == 1).sum())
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
    """2 heads' held-out probabilities on the same test rows, their labels, and junk-eligible/acted-like masks."""

    new: F64
    base: F64
    y: I8
    junk_eligible: Mask
    acted_like: Mask


def compare(c: Compared, junk_t: float, keep_t: float) -> str:
    """Return the equal-count comparison line against the 40-input head."""
    n_keep = int(((c.base <= keep_t) & c.acted_like).sum())
    n_junk = int(((c.base >= junk_t) & c.junk_eligible).sum())

    def wrong(p: F64, mask: Mask, n: int, label: int, *, low: bool) -> int:
        yy, pp = c.y[mask], p[mask]
        order = np.argsort(pp if low else -pp, kind="stable")[:n]
        return int((yy[order] == label).sum())

    keep_new, keep_base = (wrong(p, c.acted_like, n_keep, 1, low=True) for p in (c.new, c.base))
    junk_new, junk_base = (wrong(p, c.junk_eligible, n_junk, 0, low=False) for p in (c.new, c.base))
    return (
        f"Equal-count vs the 40-input head: keep errors at {n_keep} auto-keeps {keep_new} (40-input {keep_base}); "
        f"junk errors at {n_junk} auto-junks {junk_new} (40-input {junk_base})"
    )


class KeepSplit(NamedTuple):
    """Train rows' OOF probabilities, labels, and eligible/acted-like/junk-eligible masks."""

    oof: F64
    y: I8
    eligible: Mask
    acted_like: Mask
    junk_eligible: Mask


class KeepLine(NamedTuple):
    """1 held-out Auto-KEEP line."""

    label: str
    threshold: float
    hits: int
    ok: int
    run: bool


def keep_lines(tr: KeepSplit, probs_te: F64, y_te: I8, al_te: Mask, run_target: float) -> list[KeepLine]:
    """Return the held-out keep lines, all judged on the acted-like test rows (`al_te`)."""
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
    """Train on every row, write bundle into `<dest>.part/`, verify with `ml_scorer.open_bundle`, then rename."""
    model_id = dest.name
    e, y, ser = cp.cached.emb, cp.y, cp.series
    codes, _ = decision_store.series_codes(ser)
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
    junk_t, keep_t = thresholds(oof_all, y, cp.junk_eligible, cp.acted_like, targets)

    part = dest.with_name(f"{dest.name}.part")
    part.mkdir(parents=True)
    try:
        clip_dst = part / CLIP_OUT_NAME
        head_dst = part / HEAD_OUT_NAME
        text_dst = part / TEXT_OUT_NAME
        shutil.copyfile(clip_src, clip_dst)
        head_dst.write_bytes(head_bytes)
        write_text_model(text_dst, text_final)
        check_text_parity(text_vec, text_lr, ml_scorer.read_text_model(text_dst), cp.cached.text)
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


def _open_clip_session(clip: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 0
    opts.inter_op_num_threads = 0
    return ort.InferenceSession(str(clip), sess_options=opts, providers=["CPUExecutionProvider"])


class CacheTarget(NamedTuple):
    """Cache location, CLIP model path, and rebuild flag for `cached_rows`."""

    cache_dir: Path
    clip: Path
    rebuild: bool = False


def cached_rows(
    decided_roots: Sequence[Path],
    train_rows: Sequence[db.Row],
    target: CacheTarget,
) -> Cached:
    """Return the cache of these training rows, building it when absent or `target.rebuild`."""
    cache_file = target.cache_dir / cache_name(train_rows, decided_roots)
    if not target.rebuild and cache_file.exists():
        out(f"Loading cache {cache_file}...")
        return load_cache(cache_file)
    sess = _open_clip_session(target.clip)
    t1 = time.perf_counter()
    c = build_cache(train_rows, decided_roots, sess)
    save_cache(cache_file, c)
    out(f"Cached {len(c.ids)} of {len(train_rows)} rows to {cache_file} in {time.perf_counter() - t1:.1f}s")
    return c


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="Path to config.yaml")
    ap.add_argument("--cache", type=Path, default=None, help=f"Cache folder (default {CACHE_DEFAULT})")
    ap.add_argument("--rebuild-cache", action="store_true", help="Ignore existing cache and rebuild from decided/")
    ap.add_argument("--out", type=Path, default=None, help="New bundle folder; its name is the model id")
    ap.add_argument(
        "--extra-decided-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional read-only decided/ image root(s) (repeatable)",
    )
    ap.add_argument("--evaluate-3class", action="store_true", help="Evaluate experimental 3-class LightGBM head")
    ap.add_argument("--keep-oof-target", type=float, default=0.98)
    ap.add_argument("--junk-oof-target", type=float, default=0.995)
    return ap


def _build_optional_cache(rows: Sequence[db.Row], decided_roots: Sequence[Path], clip: Path) -> Cached | None:
    try:
        return build_cache(rows, decided_roots, _open_clip_session(clip))
    except ValueError as err:
        if "has a readable unit" not in str(err):
            raise
        out("\n--- 3-class evaluation skipped: 0 readable 'contains junk' images ---")
        return None


def main(argv: list[str] | None = None) -> int:
    """Train, report, and optionally write a v3 bundle.

    Exit 1: parity failure or bundle refused; 2: bad config, or existing `--out` / `.part`.
    """
    args = _build_arg_parser().parse_args(argv)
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
    loaded = load_rows(cfg, include_3class=bool(args.evaluate_3class))
    roots: list[Path] = [
        config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED,
        *args.extra_decided_dir,
    ]
    cp = corpus(
        cached_rows(roots, loaded.train_rows, CacheTarget(cache_dir, clip, bool(args.rebuild_cache))),
        loaded.train_rows,
    )
    words = ocr.word_lists(cfg["junk"])
    test_series = {str(s) for s in cp.series[cp.is_test].tolist()}
    try:
        eval_idx = build_phash_index(loaded.index_data, exclude_series=test_series)
        x_tab_eval = tabular(cp, eval_idx, words)
        evaluate(cp, x_tab_eval, targets)
        if args.evaluate_3class and loaded.extra_3class:
            ex_cache = _build_optional_cache(loaded.extra_3class, roots, clip)
            if ex_cache is not None:
                evaluate_3class(cp, loaded.extra_3class, ex_cache, EvalContext(eval_idx, x_tab_eval, words))
        if dest is not None:
            write_bundle(cp, tabular(cp, build_phash_index(loaded.index_data), words), dest, targets, clip)
    except (ParityError, BundleError) as e:
        sys.stderr.write(f"{e}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
