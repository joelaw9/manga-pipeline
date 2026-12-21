"""The review tool's ML scores (Phase 5 / D5.7).

Ported to the redesigned `decision`, `decision_key`, and `embedding` tables. While `junk.ml_model` is disabled on
`feat/junk-redesign` (until Phase 6 retrains), `Scorer` returns empty scores cleanly without running ONNX or writing
legacy `junk_decision` queries.
"""

import json
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict, TypeIs

from manga_pipeline import config, db
from manga_pipeline.junk import decision_store, question_store
from scripts.human_review import refresh

log = logging.getLogger("manga_pipeline.human_review.score")

FILE = "ml_scores.json"
RECOVERED = "recovered"
ROWS = db.sql.SQL(
    "SELECT d.id, d.series_key, d.nature, d.images, dk.key_kind, dk.key_value "
    "FROM decision d JOIN decision_key dk ON dk.decision_id = d.id AND dk.active "
    "WHERE d.{} AND d.found_by IS DISTINCT FROM 'search' ORDER BY d.id"
).format(decision_store.ACTIVE)
EMBEDDINGS = "SELECT images, model_sha, embedding FROM embedding WHERE model_sha = %s"


class Entry(TypedDict):
    """1 unit's score: the image source and its probabilities/gate, or error."""

    source: str
    prob: NotRequired[float]
    lin: NotRequired[float]
    gate: NotRequired[bool]
    error: NotRequired[str]


class Meta(TypedDict):
    """The model metadata header of `ml_scores.json`."""

    model_id: str
    trained_at: str
    keep_threshold: float
    junk_threshold: float


class ScoresError(ValueError):
    """The scores file is not a valid scores file."""


class Found(NamedTuple):
    """A unit's image: source label and folder path."""

    source: str
    folder: Path


def kept(root: Path, name: str) -> Path | None:
    """Return a decision's kept images folder (`decided/<name>` or `<name>`), or None."""
    for base in (root / question_store.DECIDED, root):
        dest = (base / name).resolve()
        if dest.is_relative_to(base.resolve()) and (dest / "unit.png").is_file():
            return dest
    return None


def image_of(root: Path, recovered: Path, row_images: str | None, twin: str | None, uid: str) -> Found | None:
    """Return the image a unit shows: its own kept images, else its twin's, else a recovered one."""
    for label, name in (("own", row_images), ("twin", twin)):
        dest = kept(root, name) if name else None
        if dest is not None:
            return Found(f"{label}:{name}", dest)
    dest = recovered / uid
    return Found(RECOVERED, dest) if (dest / "unit.png").is_file() else None


def stale(held: Entry | None, source: str) -> bool:
    """Whether a unit showing `source` needs scoring."""
    return held is None or "error" in held or held["source"] != source


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


SCORE_FIELDS: frozenset[str] = frozenset(("source", "prob", "lin", "gate"))
ERROR_FIELDS: frozenset[str] = frozenset(("source", "error"))


def _entry(uid: str, raw: object) -> Entry:
    fields = {str(k): v for k, v in raw.items()} if _is_obj_dict(raw) else {}
    source, prob, lin, gate, error = (fields.get(k) for k in ("source", "prob", "lin", "gate", "error"))
    if fields.keys() == ERROR_FIELDS and isinstance(source, str) and isinstance(error, str):
        return Entry(source=source, error=error)
    if (
        fields.keys() == SCORE_FIELDS
        and isinstance(source, str)
        and type(prob) is float
        and type(lin) is float
        and type(gate) is bool
    ):
        return Entry(source=source, prob=prob, lin=lin, gate=gate)
    msg = f"ml scores: unit {uid}: not a score: {raw!r}"
    raise ScoresError(msg)


def read(path: Path, model_id: str) -> dict[str, Entry]:
    """Return scores for `model_id` from `path` ({} when missing or another model)."""
    try:
        raw: object = json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    except ValueError as e:
        msg = f"ml scores: {path} is not JSON: {e}"
        raise ScoresError(msg) from e
    if not _is_obj_dict(raw) or not isinstance(raw.get("model_id"), str) or not _is_obj_dict(raw.get("scores")):
        msg = f"ml scores: {path} is no scores file (model_id, scores)"
        raise ScoresError(msg)
    scores = raw["scores"]
    if raw["model_id"] != model_id or not _is_obj_dict(scores):
        return {}
    return {str(u): _entry(str(u), e) for u, e in scores.items()}


def write(path: Path, meta: Meta, scores: dict[str, Entry]) -> None:
    """Replace `path` with `meta` and `scores` atomically via `.part`."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps({**meta, "scores": scores}, ensure_ascii=False), encoding="utf-8")
    part.replace(path)


class State(NamedTuple):
    """Scorer status displayed by the review UI."""

    meta: Meta | None
    off: bool
    done: bool
    error: str


class Scorer:
    """Empty-score stub while `junk.ml_model` is disabled prior to Phase 6 ML retrain (D5.7)."""

    def __init__(self, cfg: config.Config, review: Path, twins: Callable[[], dict[int, str]]) -> None:
        """Initialize scorer state; disables live scoring until Phase 6 wires the retrained model."""
        self.cfg = cfg
        self.path = review / FILE
        self._recovered = review / RECOVERED
        self._root = config.abs_path(cfg["paths"]["candidates"])
        self._twins = twins
        self._lock = threading.Lock()
        self._scores: dict[str, Entry] = {}
        self._off = True
        self._done = True
        self._error = ""

    def scores(self) -> dict[str, Entry]:
        """Return a copy of stored scores (empty while ML scoring is disabled in Phase 5)."""
        with self._lock:
            return dict(self._scores)

    def state(self) -> State:
        """Return scorer state (`off=True` until Phase 6 retrain)."""
        return State(None, self._off, self._done, self._error)

    def once(self) -> int:
        """No-op returning 0 while `junk.ml_model` is disabled in Phase 5."""
        return 0

    def rescore(self, unit: refresh.Unit) -> Entry | None:
        """No-op returning None while `junk.ml_model` is disabled in Phase 5."""
        _ = unit
        return None

    def run(self) -> None:
        """No-op daemon target while `junk.ml_model` is disabled in Phase 5."""
        return
