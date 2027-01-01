"""The review tool's ML scores v3 (SPEC "Junk decisions").

`<paths.review>/ml_scores.json` holds 1 model's scores by unit id:
`{model_id, trained_at, keep_threshold, junk_threshold, scores: {unit id: Entry}}`.
`Scorer` is its 1 writer: each pass scores every active `signature`-keyed decision whose image (`image_of`) has no score
from that image yet; a file of another model is dropped whole at start. A recovery scores its unit at once (`rescore`).
The model takes much memory: it is loaded only when a unit needs a score, held only during a pass or a recovery, and
never twice at once. Neither loading nor scoring blocks a reader of the scores.

Reads `decision`, `decision_key`, and `embedding` directly and builds v3 features identically to
`scripts/train_junk_ml.py` (`ml_features.FEATURE_VERSION == 3`).
"""

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict, TypeIs

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import config, db
from manga_pipeline.junk import decision_store, ml_features, ml_scorer, ocr, propose, question_store
from scripts import legacy_info
from scripts.human_review import refresh

log = logging.getLogger("manga_pipeline.human_review.score")

FILE = "ml_scores.json"
PASS_MIN = 15
BATCH = 64
WRITE_S = 60
PLACES = 5
REWRITE_SOURCES = ("rewrite crop-page", "rewrite remove-pages", "rewrite cut-strip")
RECOVERED = "recovered"
ROWS = db.sql.SQL(
    "SELECT DISTINCT ON (d.id) d.id, d.series_key, d.nature, d.command, d.images,"
    " dk.key_kind, dk.key_value, md5(dk.key_value) AS digest"
    " FROM decision d JOIN decision_key dk ON dk.decision_id = d.id AND dk.series_key = d.series_key AND dk.active"
    " WHERE d.{} AND dk.key_kind = 'signature' ORDER BY d.id, dk.key_value"
).format(decision_store.ACTIVE)
UNIT_ROW = db.sql.SQL(
    "SELECT DISTINCT ON (d.id) d.id, d.series_key, d.nature, d.command, d.images,"
    " dk.key_kind, dk.key_value, md5(dk.key_value) AS digest"
    " FROM decision d JOIN decision_key dk ON dk.decision_id = d.id AND dk.series_key = d.series_key AND dk.active"
    " WHERE d.series_key = %s AND dk.key_kind = %s AND md5(dk.key_value) = %s"
    " AND dk.key_kind = 'signature' AND d.{} ORDER BY d.id, dk.key_value"
).format(decision_store.ACTIVE)

# A legacy `info.json`'s `kind` as unit_kind.
_LEGACY_KIND_MAP: dict[str, str] = {
    "block": "block",
    "piece": "block",
    "probe": "block",
    "band": "page_end",
    "page": "leaf",
}
_ROWS_PAIR_LEN = 2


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


class Job(NamedTuple):
    """1 unit to score: its id, active decision row, and image."""

    uid: str
    row: db.Row
    image: Found


class Model(NamedTuple):
    """What a pass scores with: bundle, embedding bank, decision index, and word lists."""

    bundle: ml_scorer.Bundle
    bank: decision_store.EmbeddingBank
    decisions: decision_store.Index
    words: ocr.WordLists


class Inputs(NamedTuple):
    """v3 inputs read from a unit folder (`unit.png` and optional `info.json`)."""

    rgb: NDArray[np.uint8]
    unit_kind: str
    zone: str
    page_end: str | None
    text: str
    rows: tuple[int, int] | None
    height: int | None
    unit_height: int
    removed: tuple[tuple[int, int], ...]
    chapters: int | None
    has_info: bool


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


def _is_obj_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _int_or_none(val: object) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, str)):
        return int(val)
    return None


def _parse_removed(raw_val: object, path: Path) -> tuple[tuple[int, int], ...]:
    if not raw_val:
        return ()
    if not _is_obj_list(raw_val):
        msg = f"{path}: removed must be a list"
        raise ValueError(msg)
    out: list[tuple[int, int]] = []
    for entry in raw_val:
        if not _is_obj_dict(entry):
            msg = f"{path}: removed entry must be an object"
            raise ValueError(msg)
        s = _int_or_none(entry.get("start"))
        e = _int_or_none(entry.get("end"))
        if s is None or e is None:
            msg = f"{path}: removed entry missing start/end"
            raise ValueError(msg)
        out.append((s, e))
    return tuple(out)


def _block_rows_height(
    unit_kind: str,
    pos: Mapping[object, object] | None,
) -> tuple[tuple[int, int] | None, int | None]:
    """Return a `block`'s stored canvas `rows` and `height`; None and None for another unit."""
    if unit_kind != "block" or pos is None:
        return None, None
    rows: tuple[int, int] | None = None
    stored = pos.get("rows")
    if _is_obj_list(stored) and len(stored) >= _ROWS_PAIR_LEN:
        r0 = _int_or_none(stored[0])
        r1 = _int_or_none(stored[1])
        if r0 is not None and r1 is not None:
            rows = (r0, r1)
    h = _int_or_none(pos.get("height"))
    return rows, h if (h is not None and h > 0) else None


# A legacy `info.json` holds `kind` and `position.where` in place of `unit_kind` and `zone`.
def _parse_legacy_info(raw: Mapping[object, object], path: Path, rgb: NDArray[np.uint8]) -> Inputs:
    raw_kind = str(raw.get("kind") or "")
    unit_kind = _LEGACY_KIND_MAP.get(raw_kind, raw_kind)
    pos_raw = raw.get("position")
    pos = pos_raw if _is_obj_dict(pos_raw) else None
    where = str(pos.get("where") or "").lower() if pos is not None else ""
    zone, page_end = legacy_info.ZONES.get(where, ("body", None))
    rows, height = _block_rows_height(unit_kind, pos)
    chapters = _int_or_none(raw.get("chapters"))
    return Inputs(
        rgb=rgb,
        unit_kind=unit_kind,
        zone=zone,
        page_end=page_end,
        text=str(raw.get("text") or ""),
        rows=rows,
        height=height,
        unit_height=-1,
        removed=_parse_removed(raw.get("removed"), path),
        chapters=chapters if (chapters is not None and chapters >= 0) else None,
        has_info=True,
    )


def _parse_redesigned_info(raw: Mapping[object, object], path: Path, rgb: NDArray[np.uint8]) -> Inputs:
    unit_kind = str(raw.get("unit_kind") or "block")
    zone = str(raw.get("zone") or "body")
    pe_raw = raw.get("page_end")
    page_end = str(pe_raw) if isinstance(pe_raw, str) and pe_raw else None
    pos_raw = raw.get("position")
    pos = pos_raw if _is_obj_dict(pos_raw) else None
    rows, height = _block_rows_height(unit_kind, pos)
    uh = _int_or_none(raw.get("unit_height"))
    chapters = _int_or_none(raw.get("chapters"))
    return Inputs(
        rgb=rgb,
        unit_kind=unit_kind,
        zone=zone,
        page_end=page_end,
        text=str(raw.get("text") or ""),
        rows=rows,
        height=height,
        unit_height=uh if uh is not None else -1,
        removed=_parse_removed(raw.get("removed"), path),
        chapters=chapters if (chapters is not None and chapters >= 0) else None,
        has_info=True,
    )


def read_inputs(folder: Path) -> Inputs:
    """Return a unit folder's v3 inputs (`unit.png` and optional `info.json`); OSError/ValueError on bad image."""
    with Image.open(folder / "unit.png") as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    info_path = folder / "info.json"
    if not info_path.is_file():
        return Inputs(rgb, "block", "body", None, "", None, None, -1, (), None, has_info=False)
    try:
        raw: object = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Inputs(rgb, "block", "body", None, "", None, None, -1, (), None, has_info=False)
    if not _is_obj_dict(raw):
        return Inputs(rgb, "block", "body", None, "", None, None, -1, (), None, has_info=False)
    if "unit_kind" in raw:
        return _parse_redesigned_info(raw, info_path, rgb)
    return _parse_legacy_info(raw, info_path, rgb)


def _banked(job: Job, bank_row: dict[int, int]) -> bool:
    return job.image.source.startswith("own:") and int(job.row["id"]) in bank_row


def _row(model: Model, job: Job, inp: Inputs, lin: float, knn: NDArray[np.float32]) -> NDArray[np.float32]:
    row = job.row
    phash = ml_features.phash_features(str(row["key_value"]), str(row["series_key"]), model.decisions)
    tab = ml_features.tabular_vector(
        ml_features.TabularInput(
            unit_kind=inp.unit_kind,
            pix=ml_features.pixels(inp.rgb),
            zone=inp.zone,
            page_end=inp.page_end,
            text=inp.text,
            phash=phash,
            has_info=inp.has_info,
        ),
        model.words,
    )
    ctx = (
        np.full(ml_features.CONTEXT_DIM, -1.0, dtype=np.float32)
        if row["command"] in REWRITE_SOURCES
        else ml_features.context_vector(inp.rows, inp.height, inp.removed, inp.chapters, inp.text)
    )
    return ml_scorer.head_row(tab, lin, knn, ctx, ml_features.text_score(inp.text, model.bundle.text))


def score_jobs(model: Model, jobs: Sequence[Job]) -> dict[str, Entry]:
    """Score `jobs` using v3 features, reusing bank embeddings when available (1 image per CLIP run otherwise)."""
    out: dict[str, Entry] = {}
    ready: list[tuple[Job, Inputs]] = []
    for job in jobs:
        try:
            ready.append((job, read_inputs(job.image.folder)))
        except (OSError, ValueError) as e:
            out[job.uid] = Entry(source=job.image.source, error=f"{type(e).__name__}: {e}")
    if not ready:
        return out
    bundle, bank = model.bundle, model.bank
    bank_row = {int(i): n for n, i in enumerate(bank.ids.tolist())}
    embs = np.zeros((len(ready), bundle.lin_w.shape[0]), dtype=np.float32)
    fresh = [n for n, (job, _) in enumerate(ready) if not _banked(job, bank_row)]
    for n, (job, _) in enumerate(ready):
        if n not in fresh:
            embs[n] = bank.matrix[bank_row[int(job.row["id"])]]
    if fresh:
        embs[fresh] = np.stack([ml_scorer.embed(bundle, ready[n][1].rgb) for n in fresh])
    codes = np.array([bank.code_of.get(str(job.row["series_key"]), -1) for job, _ in ready], dtype=np.int64)
    knn = ml_features.knn_matrix(embs, codes, bank.matrix, bank.y, bank.codes)
    lins = [ml_scorer.lin_prob(embs[n], bundle.lin_w, bundle.lin_b) for n in range(len(ready))]
    rows = np.stack([_row(model, job, inp, lins[n], knn[n]) for n, (job, inp) in enumerate(ready)])
    probs = ml_scorer.head_probs(bundle, rows)
    for n, (job, inp) in enumerate(ready):
        norm_h: int | None = None
        if inp.unit_kind == "block":
            norm_h = inp.unit_height if inp.unit_height > 0 else propose.norm_height(inp.rgb.shape[0], inp.rgb.shape[1])
        out[job.uid] = Entry(
            source=job.image.source,
            prob=float(probs[n]),
            lin=round(lins[n], PLACES),
            gate=ml_features.scorable(inp.unit_kind, norm_h),
        )
    return out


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


def meta_of(m: ml_scorer.Manifest) -> Meta:
    """Return the scores file header for the model of manifest `m`."""
    return Meta(
        model_id=m["model_id"],
        trained_at=m.get("trained_at", ""),
        keep_threshold=m["keep_threshold"],
        junk_threshold=m["junk_threshold"],
    )


class State(NamedTuple):
    """Scorer status displayed by the review UI."""

    meta: Meta | None
    off: bool
    done: bool
    error: str


class Scorer:
    """The scoring thread and the 1 writer of `<paths.review>/ml_scores.json`."""

    def __init__(self, cfg: config.Config, review: Path, twins: Callable[[], dict[int, str]]) -> None:
        """Initialize scorer state; validates existing scores file when `junk.ml_model` is set."""
        self.cfg = cfg
        self.path = review / FILE
        self._recovered = review / RECOVERED
        self._root = config.abs_path(cfg["paths"]["candidates"])
        self._twins = twins
        self._lock = threading.Lock()  # guards _scores and its file
        # guards _model: held to load it, to let it go and to score a recovery; never taken while _lock is held
        self._model_lock = threading.Lock()
        self._scores: dict[str, Entry] = {}
        self._model: Model | None = None
        self._meta: Meta | None = None
        self._off = ml_scorer.bundle_dir(cfg) is None
        self._done = False
        self._error = ""
        if not self._off:
            self._scores = read(self.path, cfg["junk"]["ml_model"].strip())

    def scores(self) -> dict[str, Entry]:
        """Return a copy of stored scores."""
        with self._lock:
            return dict(self._scores)

    def state(self) -> State:
        """Return the scorer's current state."""
        return State(self._meta, self._off, self._done, self._error)

    def _bundle(self) -> tuple[Path, str]:
        folder = ml_scorer.bundle_dir(self.cfg)
        if folder is None:
            msg = "junk.ml_model is empty"
            raise RuntimeError(msg)
        return folder, self.cfg["junk"]["ml_model"].strip()

    def _read_meta(self) -> Meta:
        meta = self._meta = meta_of(ml_scorer.manifest_of(*self._bundle()))
        return meta

    def _load(self) -> Model:
        bundle = ml_scorer.open_bundle(*self._bundle())
        with db.read_only_snapshot(self.cfg) as conn:
            idx = decision_store.index(conn)
            bank = decision_store.embeddings(conn, bundle.manifest["clip_sha256"])
        return Model(bundle, bank, idx, ocr.word_lists(self.cfg["junk"]))

    def _jobs(self, rows: Sequence[db.Row], held: Mapping[str, Entry]) -> list[Job]:
        """Return a job for each of `rows` whose unit shows an image `held` has no score from."""
        twins = self._twins()
        jobs: list[Job] = []
        for r in rows:
            did = int(r["id"])
            unit = refresh.unit_key(str(r["series_key"]), r["key_kind"], str(r["digest"]), did)
            uid = refresh.unit_id(unit)
            found = image_of(self._root, self._recovered, r["images"], twins.get(did), uid)
            if found is not None and stale(held.get(uid), found.source):
                jobs.append(Job(uid, r, found))
        return jobs

    def _due(self) -> list[Job]:
        with db.read_only_snapshot(self.cfg) as conn:
            rows = conn.execute(ROWS).fetchall()
        return self._jobs(rows, self.scores())

    def _score_all(self, jobs: Sequence[Job], meta: Meta) -> None:
        with self._model_lock:
            model = self._model = self._load()
        written = time.monotonic()
        try:
            for start in range(0, len(jobs), BATCH):
                done = score_jobs(model, jobs[start : start + BATCH])
                with self._lock:
                    self._scores.update(done)
                    if time.monotonic() - written >= WRITE_S:
                        write(self.path, meta, self._scores)
                        written = time.monotonic()
        finally:
            with self._model_lock:
                self._model = None
                del model  # a recovery waiting for the lock loads its own

    def once(self) -> int:
        """Score every active `signature` decision lacking a fresh score; return count scored."""
        if self._off:
            return 0
        meta = self._read_meta()
        jobs = self._due()
        if jobs:
            self._score_all(jobs, meta)
        with self._lock:
            write(self.path, meta, self._scores)
        return len(jobs)

    def _score_now(self, jobs: Sequence[Job]) -> dict[str, Entry]:
        """Score `jobs` with the running pass's model, or with one loaded for them alone."""
        with self._model_lock:
            return score_jobs(self._load() if self._model is None else self._model, jobs)

    def rescore(self, unit: refresh.Unit) -> Entry | None:
        """Score 1 unit immediately (after recovery); None when off, non-signature, inactive, or imageless."""
        if self._off or unit[1] != "signature":
            return None
        with db.read_only_snapshot(self.cfg) as conn:
            rows = conn.execute(UNIT_ROW, unit).fetchall()
        jobs = self._jobs(rows, {})
        if not jobs:
            return None
        meta = self._read_meta()
        done = self._score_now(jobs)
        with self._lock:
            self._scores.update(done)
            write(self.path, meta, self._scores)
        return done[jobs[0].uid]

    def run(self) -> None:
        """Score immediately, then every `PASS_MIN` minutes; failures keep prior scores."""
        if self._off:
            return
        while True:
            started = time.monotonic()
            try:
                n = self.once()
            except Exception as e:
                log.exception("scoring pass failed; the scores are kept")
                self._error = f"{type(e).__name__}: {e}"
            else:
                self._done, self._error = True, ""
                if n:
                    log.info("scoring pass: %d units in %.0fs", n, time.monotonic() - started)
            time.sleep(PASS_MIN * 60)
