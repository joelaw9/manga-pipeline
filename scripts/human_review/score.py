"""The review tool's ML scores (plan human-review, Plan B, Design "Scoring"; step 1b).

<paths.review>/ml_scores.json holds 1 model's scores by unit id: {model_id, trained_at, keep_threshold, junk_threshold,
scores: {unit id: Entry}}. The Scorer is its 1 writer: each pass scores every active decision's unit of a kind the
model scores (ml_features.KINDS) whose image (image_of) has no score from that image yet; a file of another model is
dropped whole at start. A recovery scores its unit at once (rescore).

A unit is scored as serving's head scores (ml_scorer.head_row, head_probs) over the inputs training reads from a unit
folder (train_junk_ml.prep_row): unit.png as it is and info.json's position, text, removed ranges, chapters and reason.
Its embedding is the bank's row when the decision has one (float16, as training's), else its own CLIP run (float32,
1 image per run, as serving's: ml_scorer.embed). A rewrite --decide row's 7 context features are unknown (-1), as
training holds them. The bundle's sessions are ml_scorer.open_bundle's: 1 onnxruntime thread each.
"""

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict, TypeIs

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import config, db, page_crop, page_removal, strip_cut
from manga_pipeline.junk import candidates, ml_features, ml_scorer, ocr, store
from scripts.human_review import refresh

log = logging.getLogger("manga_pipeline.human_review.score")

FILE = "ml_scores.json"
PASS_MIN = 15  # minutes between passes
BATCH = 64  # units per CLIP and head run
WRITE_S = 60  # a pass writes the file at most this often, and at its end
PLACES = 5  # a stored linear probe's decimals (the head's probability is stored whole: verdicts are made on it)
# junk_decision.source of a rewrite's --decide: training holds its 7 context features unknown (train_junk_ml)
REWRITE_SOURCES = (page_crop.SOURCE, page_removal.SOURCE, strip_cut.SOURCE)
RECOVERED = "recovered"  # the image source of a unit recovered into <paths.review>/recovered/<unit id>/
ROWS = db.sql.SQL(
    "SELECT id, series_key, kind, key, md5(key) AS digest, source, images FROM junk_decision"
    " WHERE kind = ANY(%s) AND {} ORDER BY id"
).format(store.ACTIVE)  # the kinds the model scores: a frame's long key is never read
UNIT_ROW = db.sql.SQL(
    "SELECT id, series_key, kind, key, md5(key) AS digest, source, images FROM junk_decision"
    " WHERE series_key = %s AND kind = %s AND md5(key) = %s AND {}"
).format(store.ACTIVE)


class Entry(TypedDict):
    """1 unit's score: the image it was made from, and its probabilities and gate, or why it could not be scored."""

    source: str  # "own:<images>", "twin:<images>" or "recovered"
    prob: NotRequired[float]  # the head's junk probability
    lin: NotRequired[float]  # the CLIP linear probe's
    gate: NotRequired[bool]  # whether serving's gate would score it (ml_features.scorable)
    error: NotRequired[str]


class Meta(TypedDict):
    """The model the scores are of."""

    model_id: str
    trained_at: str
    keep_threshold: float
    junk_threshold: float


class ScoresError(ValueError):
    """The scores file is not a scores file."""


class Found(NamedTuple):
    """A unit's image: where it comes from (Entry.source) and its folder (unit.png, info.json)."""

    source: str
    folder: Path


class Job(NamedTuple):
    """1 unit to score: its id, active decision row and image."""

    uid: str
    row: db.Row
    image: Found


class Model(NamedTuple):
    """What a pass scores with: the bundle, the embedding bank of its CLIP, the store index and the word lists."""

    bundle: ml_scorer.Bundle
    bank: store.EmbeddingBank
    decisions: store.Index  # the store index (phash features)
    words: ocr.WordLists


class Inputs(NamedTuple):
    """What training reads of a unit folder (train_junk_ml.prep_row)."""

    rgb: NDArray[np.uint8]
    where: str
    text: str
    rows: tuple[int, int] | None
    height: int | None
    removed: tuple[tuple[int, int], ...]
    chapters: int | None
    rest: bool
    has_info: bool  # info.json was read


def kept(root: Path, name: str) -> Path | None:
    """Return a decision's kept images folder (decided/<name>, else the candidate folder <name>), None when neither."""
    for base in (root / candidates.DECIDED, root):
        folder = (base / name).resolve()
        if folder.is_relative_to(base.resolve()) and (folder / "unit.png").is_file():
            return folder
    return None


def image_of(root: Path, recovered: Path, row_images: str | None, twin: str | None, uid: str) -> Found | None:
    """Return the image a unit shows: its decision's kept images, else its twin's, else a recovered one; None: none."""
    for label, name in (("own", row_images), ("twin", twin)):
        folder = kept(root, name) if name else None
        if folder is not None:
            return Found(f"{label}:{name}", folder)
    folder = recovered / uid
    return Found(RECOVERED, folder) if (folder / "unit.png").is_file() else None


def read_inputs(folder: Path) -> Inputs:
    """Return a unit folder's inputs as training reads them; OSError or ValueError for an unreadable one."""
    with Image.open(folder / "unit.png") as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    try:  # as training: an info.json that does not parse is none
        info = candidates.read_info(folder) if (folder / "info.json").is_file() else None
    except (OSError, ValueError):
        info = None
    if info is None:
        return Inputs(rgb, "", "", None, None, (), None, rest=False, has_info=False)
    pos = info.get("position")
    stored = pos.get("rows") if pos is not None else None
    try:
        removed = tuple((int(e["start"]), int(e["end"])) for e in info.get("removed") or ())
        chapters = int(info.get("chapters", -1))
        height = int(pos.get("height", -1)) if pos is not None else -1
    except (KeyError, TypeError, ValueError) as e:
        msg = f"{folder / 'info.json'}: malformed field ({e!r})"
        raise ValueError(msg) from e
    return Inputs(
        rgb,
        str(pos.get("where", "")) if pos is not None else "",
        str(info.get("text") or ""),
        (int(stored[0]), int(stored[1])) if stored else None,
        height if height > 0 else None,
        removed,
        chapters if chapters >= 0 else None,
        rest=candidates.REST_REASON in str(info.get("reason") or ""),
        has_info=True,
    )


def score_jobs(model: Model, jobs: Sequence[Job]) -> dict[str, Entry]:
    """Return each job's score (an unreadable image: its error)."""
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
    embs = np.zeros((len(ready), bank.matrix.shape[1]), dtype=np.float32)
    fresh = [n for n, (job, _) in enumerate(ready) if not _banked(job, bank_row)]
    for n, (job, _) in enumerate(ready):
        if n not in fresh:
            embs[n] = bank.matrix[bank_row[job.row["id"]]]
    if fresh:
        embs[fresh] = np.stack([ml_scorer.embed(bundle, ready[n][1].rgb) for n in fresh])  # 1 per run
    codes = np.array([bank.code_of.get(job.row["series_key"], -1) for job, _ in ready], dtype=np.int64)
    knn = ml_features.knn_matrix(embs, codes, bank.matrix, bank.y, bank.codes)
    lins = [ml_scorer.lin_prob(embs[n], bundle.lin_w, bundle.lin_b) for n in range(len(ready))]
    rows = np.stack([_row(model, job, inp, lins[n], knn[n]) for n, (job, inp) in enumerate(ready)])
    probs = ml_scorer.head_probs(bundle, rows)
    for n, (job, inp) in enumerate(ready):
        span = inp.rows[1] - inp.rows[0] if inp.rows is not None else None
        out[job.uid] = Entry(
            source=job.image.source,
            prob=float(probs[n]),
            lin=round(lins[n], PLACES),
            gate=ml_features.scorable(job.row["kind"], span, rest=inp.rest),
        )
    return out


def stale(held: Entry | None, source: str) -> bool:
    """Whether a unit showing the image source needs scoring: no score, a failed one, or one of another image."""
    return held is None or "error" in held or held["source"] != source


def _banked(job: Job, bank_row: dict[int, int]) -> bool:
    """Whether the job's image is its own decision's kept images and the bank holds their embedding."""
    return job.image.source.startswith("own:") and job.row["id"] in bank_row


def _row(model: Model, job: Job, inp: Inputs, lin: float, knn: NDArray[np.float32]) -> NDArray[np.float32]:
    """Return 1 job's head input."""
    row = job.row
    phash = ml_features.phash_features(row["kind"], row["key"], row["series_key"], model.decisions)
    tab = ml_features.tabular_vector(
        ml_features.TabularInput(
            kind=row["kind"],
            pix=ml_features.pixels(inp.rgb),
            where=inp.where,
            is_joined=False,  # as training: no decided info.json holds a join
            text=inp.text,
            phash=phash,
            has_info=inp.has_info,
        ),
        model.words,
    )
    ctx = (
        np.full(ml_features.CONTEXT_DIM, -1.0, dtype=np.float32)
        if row["source"] in REWRITE_SOURCES
        else ml_features.context_vector(inp.rows, inp.height, inp.removed, inp.chapters, inp.text)
    )
    return ml_scorer.head_row(tab, lin, knn, ctx, ml_features.text_score(inp.text, model.bundle.text))


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


SCORE_FIELDS: frozenset[str] = frozenset(("source", "prob", "lin", "gate"))
ERROR_FIELDS: frozenset[str] = frozenset(("source", "error"))


def _entry(uid: str, raw: object) -> Entry:
    """Return 1 stored score checked; ScoresError naming the unit otherwise."""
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
    """Return the scores of model_id in a scores file: {} when it does not exist or holds another model's.

    ScoresError for a file that is not a scores file.
    """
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
        return {}  # another model's scores: dropped whole
    return {str(u): _entry(str(u), e) for u, e in scores.items()}


def write(path: Path, meta: Meta, scores: dict[str, Entry]) -> None:
    """Replace the scores file with meta and scores, through a .part in the same folder."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps({**meta, "scores": scores}, ensure_ascii=False), encoding="utf-8")
    part.replace(path)


def meta_of(bundle: ml_scorer.Bundle) -> Meta:
    """Return the scores file's header of a bundle."""
    m = bundle.manifest
    return Meta(
        model_id=m["model_id"],
        trained_at=m.get("trained_at", ""),
        keep_threshold=m["keep_threshold"],
        junk_threshold=m["junk_threshold"],
    )


class State(NamedTuple):
    """What the page shows of the scorer: its model, whether a whole pass ended, and the last error."""

    meta: Meta | None  # None: the bundle is not loaded yet, or junk.ml_model is empty (off)
    off: bool
    done: bool
    error: str


class Scorer:
    """The scoring thread and the 1 writer of <paths.review>/ml_scores.json."""

    def __init__(self, cfg: config.Config, review: Path, twins: Callable[[], dict[refresh.Unit, str]]) -> None:
        """Score cfg's units into review; twins: the last refresh's twin images by unit."""
        self.cfg = cfg
        self.path = review / FILE
        self._recovered = review / RECOVERED
        self._root = config.abs_path(cfg["paths"]["candidates"])
        self._twins = twins
        self._lock = threading.Lock()  # 1 scoring at a time; guards _scores, _model and the file
        self._scores: dict[str, Entry] = {}
        self._model: Model | None = None
        self._meta: Meta | None = None
        self._off = ml_scorer.bundle_dir(cfg) is None
        self._done = False
        self._error = ""
        if not self._off:  # checked at start: a broken file refuses the server (ScoresError)
            read(self.path, cfg["junk"]["ml_model"].strip())

    def scores(self) -> dict[str, Entry]:
        """Return a copy of every score."""
        with self._lock:
            return dict(self._scores)

    def state(self) -> State:
        """Return the scorer's state."""
        return State(self._meta, self._off, self._done, self._error)

    def _load(self) -> tuple[Model, Meta]:
        """Return the pass's model and its meta: the bundle (loaded once), and the bank and index read now."""
        if self._model is None or self._meta is None:
            folder = ml_scorer.bundle_dir(self.cfg)
            if folder is None:
                msg = "junk.ml_model is empty"
                raise RuntimeError(msg)
            bundle = ml_scorer.open_bundle(folder, self.cfg["junk"]["ml_model"].strip())
            meta = meta_of(bundle)
            self._scores = read(self.path, meta["model_id"])
        else:
            bundle, meta = self._model.bundle, self._meta
        with db.read_only_snapshot(self.cfg) as conn:
            index = store.index(conn)
            bank = store.embeddings(conn, bundle.manifest["clip_sha256"])
        self._model, self._meta = Model(bundle, bank, index, ocr.word_lists(self.cfg["junk"])), meta
        return self._model, meta

    def _jobs(self, rows: Sequence[db.Row], *, redo: bool) -> list[Job]:
        """Return the jobs of rows whose unit shows an image needing a score (stale); every one: redo."""
        twins = self._twins()
        jobs: list[Job] = []
        for r in rows:
            if r["kind"] not in ml_features.KINDS:
                continue
            unit: refresh.Unit = (r["series_key"], r["kind"], r["digest"])
            uid = refresh.unit_id(unit)
            found = image_of(self._root, self._recovered, r["images"], twins.get(unit), uid)
            if found is None:
                continue
            if redo or stale(self._scores.get(uid), found.source):
                jobs.append(Job(uid, r, found))
        return jobs

    def once(self) -> int:
        """Score every unit with no score from the image it shows; return how many were scored."""
        with self._lock:
            model, meta = self._load()
        with db.read_only_snapshot(self.cfg) as conn:
            rows = conn.execute(ROWS, (list(ml_features.KINDS),)).fetchall()
        with self._lock:
            jobs = self._jobs(rows, redo=False)
        written = time.monotonic()
        for start in range(0, len(jobs), BATCH):
            done = score_jobs(model, jobs[start : start + BATCH])
            with self._lock:
                self._scores.update(done)
                if time.monotonic() - written >= WRITE_S:
                    write(self.path, meta, self._scores)
                    written = time.monotonic()
        with self._lock:
            write(self.path, meta, self._scores)
        return len(jobs)

    def rescore(self, unit: refresh.Unit) -> Entry | None:
        """Score 1 unit again now (after its recovery); None when it has no active decision or shows no image."""
        with db.read_only_snapshot(self.cfg) as conn:
            rows = conn.execute(UNIT_ROW, unit).fetchall()
        with self._lock:
            model, meta = self._load() if self._model is None else (self._model, self._meta)
            if meta is None:  # _load sets both
                return None
            jobs = self._jobs(rows, redo=True)
            if not jobs:
                return None
            done = score_jobs(model, jobs)
            self._scores.update(done)
            write(self.path, meta, self._scores)
            return done[jobs[0].uid]

    def run(self) -> None:
        """Score at once, then every PASS_MIN; a failed pass is logged and shown, the scores kept."""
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
