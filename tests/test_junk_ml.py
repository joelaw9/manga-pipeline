"""Unit tests for local ML junk feature extraction, ONNX scorer, manifest validation, and embedding sync."""

import hashlib
import json
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors
from PIL import Image

from manga_pipeline import config, db, errors, incidents, status, strip, workflow
from manga_pipeline.junk import candidates, ml_embeddings, ml_features, ml_scorer, ocr, redecide, store
from manga_pipeline.stages import junk as junk_stage
from scripts import backfill_junk_embeddings

from tests.builders import add_chapter, add_series, chapter, present, site_cfg
from tests.test_junk_stage import KEYWORD_TEXT, Site, panels_cbz
from tests.timing import budget

WORDS: ocr.WordLists = {"keywords": ["discord", ".com"], "weak": [".com"], "paired": [], "suppress": ["yen press"]}


class _FakeArg:
    def __init__(self, name: str, shape: tuple[int | None, ...] = ()) -> None:
        self.name = name
        self.shape = shape


class _FakeClipSession:
    def get_inputs(self) -> list[_FakeArg]:
        return [_FakeArg("pixel_values")]

    def get_outputs(self) -> list[_FakeArg]:
        return [_FakeArg("image_embeds")]

    def run(self, _outs: Any, feed: Any) -> list[object]:
        n = int(feed["pixel_values"].shape[0])
        vec = np.zeros((n, 4), dtype=np.float32)
        vec[:, 0] = 3.0
        vec[:, 1] = 4.0
        return [vec]


class _FakeHeadSession:
    def __init__(self, prob: float) -> None:
        self.prob = prob
        self.seen_shape: tuple[int, ...] = ()

    def get_inputs(self) -> list[_FakeArg]:
        return [_FakeArg("input", (None, ml_features.HEAD_DIM))]

    def get_outputs(self) -> list[_FakeArg]:
        return [_FakeArg("label"), _FakeArg("probabilities")]

    def run(self, _outs: Any, feed: dict[str, np.ndarray]) -> list[object]:
        arr = feed["input"]
        self.seen_shape = arr.shape
        return [np.array([1]), np.array([[1.0 - self.prob, self.prob]], dtype=np.float32)]


def _make_bundle(
    root: Path,
    model_id: str = "clip_test",
    *,
    junk_t: float = 0.99,
    keep_t: float = 0.05,
    bad_hash: bool = False,
) -> Path:
    folder = root / model_id
    folder.mkdir(parents=True, exist_ok=True)
    clip_bytes = b"fake-clip-onnx"
    head_bytes = b"fake-head-onnx"
    (folder / "clip.onnx").write_bytes(clip_bytes)
    (folder / "head.onnx").write_bytes(head_bytes)
    manifest = {
        "model_id": model_id,
        "feature_version": ml_features.FEATURE_VERSION,
        "clip_file": "clip.onnx",
        "clip_sha256": "0" * 64 if bad_hash else hashlib.sha256(clip_bytes).hexdigest(),
        "head_file": "head.onnx",
        "head_sha256": hashlib.sha256(head_bytes).hexdigest(),
        "junk_threshold": junk_t,
        "keep_threshold": keep_t,
        "linear_weights": [0.5, -0.25, 0.0, 0.0],
        "linear_bias": 0.1,
    }
    (folder / ml_scorer.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return folder


CLIP_SHA = hashlib.sha256(b"fake-clip-onnx").hexdigest()  # every test bundle's CLIP file: the bank's key


def _bank(n: int = ml_scorer.MIN_BANK) -> store.EmbeddingBank:
    """Return a bank of n rows of other series (scoring needs MIN_BANK)."""
    matrix = np.tile(np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32), (n, 1))
    series = np.array(["Other"] * n, dtype=object)
    return store.EmbeddingBank(matrix, np.zeros(n, dtype=np.int8), series, *store.series_codes(series))


@budget(load="pure")
def test_ml_features_shapes_and_knn_excludes_own_series():
    rgb = np.full((100, 200, 3), 240, dtype=np.uint8)
    rgb[20:40, 50:150] = 20
    tab = ml_features.tabular_vector(
        ml_features.TabularInput(
            "block",
            ml_features.pixels(rgb),
            "tail",
            is_joined=False,
            text="Join our Discord!",
            phash=(64.0, 64.0, 0.0, 0.0),
        ),
        WORDS,
    )
    assert tab.shape == (32,)
    assert tab.shape[0] + 1 + 7 == ml_features.HEAD_DIM, "the head's input: tabular, linear probability, 7 kNN"
    assert tab[25] == 1.0, "has_ocr_kw"
    assert tab[18] == 1.0, "where_tail"

    bank = store.EmbeddingBank(
        np.array([[1.0, 0.0], [0.9, 0.43589], [0.0, 1.0]], dtype=np.float32),
        np.array([1, 1, 0], dtype=np.int8),
        np.array(["Own", "Other", "Other2"], dtype=object),
        *store.series_codes(np.array(["Own", "Other", "Other2"], dtype=object)),
    )
    emb = np.array([1.0, 0.0], dtype=np.float32)
    knn = ml_features.knn_features(emb, "Own", bank)
    assert len(knn) == 7
    assert pytest.approx(knn[0], abs=1e-4) == 0.9, "own series 1.0 match must be excluded"
    assert pytest.approx(knn[1], abs=1e-4) == 0.0
    assert knn[4] == 1.0, "1 other junk series >= 0.85"


@budget(load="fs")
def test_ml_scorer_check_bundle_hash_mismatch_and_scoring(tmp_path, monkeypatch):
    cfg: config.Config = {
        **config.load(),
        "paths": {**config.load()["paths"], "ml_models": str(tmp_path)},
        "junk": {**config.load()["junk"], "ml_model": ""},
    }
    assert ml_scorer.check_bundle(cfg) is None, "empty ml_model disables check"

    cfg_bad: config.Config = {**cfg, "junk": {**cfg["junk"], "ml_model": "clip_bad"}}
    assert ml_scorer.check_bundle(cfg_bad) is not None, "missing bundle fails preflight"

    _make_bundle(tmp_path, model_id="clip_bad", bad_hash=True)
    assert ml_scorer.check_bundle(cfg_bad) is None, "preflight checks presence/schema only, not 89MB hash"
    rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
    with pytest.raises(errors.Unreachable, match="sha256"):
        ml_scorer.embed_rgb_batch(cfg_bad, [rgb])

    cfg_on: config.Config = {**cfg, "junk": {**cfg["junk"], "ml_model": "clip_test"}}
    _make_bundle(tmp_path, model_id="clip_test", bad_hash=False)
    head = _FakeHeadSession(prob=0.995)
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else head,
    )
    bank = _bank()
    idx = store.index_of([])
    inp = ml_scorer.ScoreInput("block", "0000000000000000|1.0", "S", rgb, "tail", is_joined=False, text="")
    res = ml_scorer.score(cfg_on, bank, idx, WORDS, inp)
    assert res.verdict == "junk"
    assert pytest.approx(res.prob, abs=1e-5) == 0.995
    assert head.seen_shape == (1, 40)
    assert len(ml_scorer.embed_rgb_batch(cfg_on, [rgb])[0]) == 4 * 2  # 4 float16 values = 8 bytes


@budget(load="db")
def test_ml_embeddings_sync_missing_embeds_active_non_ml_only(tmp_path, monkeypatch):
    base = site_cfg(tmp_path)
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(tmp_path / "ml-models")},
        "junk": {**base["junk"], "ml_model": "clip_test"},
    }
    _make_bundle(tmp_path / "ml-models")
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.5),
    )
    decided_dir = Path(cfg["paths"]["candidates"]) / candidates.DECIDED
    for name in ("img-1", "img-ml"):
        (decided_dir / name).mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), "white").save(decided_dir / name / "unit.png")

    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            store.upsert(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": "c1d84387cf25a7a5|1.0",
                        "verdict": "junk",
                        "decider": "claude",
                        "decided_at": "2026-12-10T00:00:00+00:00",
                        "source": None,
                        "images": "img-1",
                    },
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": "a1b2c3d4e5f60718|1.0",
                        "verdict": "junk",
                        "decider": "ml",
                        "decided_at": "2026-12-10T00:00:00+00:00",
                        "source": None,
                        "images": "img-ml",
                    },
                ],
            )
        assert ml_embeddings.sync_missing(cfg, conn) == 1, "embeds active non-ml row only"
        assert ml_embeddings.sync_missing(cfg, conn) == 0, "idempotent on second run"
        bank = store.embeddings(conn, CLIP_SHA)
        assert bank.matrix.shape == (1, 4)
        assert bank.y.tolist() == [1], "the junk row's label"


@budget(load="pure")
def test_ml_eligible_guards_probe_joined_short_rest_offered_and_open():
    sc_strip: Any = {
        "layout": "strip",
        "blocks": [
            {"start": 0, "end": 200, "where": "head", "sig": "s1", "joins": []},
            {"start": 300, "end": 500, "where": "head", "sig": "s2", "joins": [{"start": 300, "end": 400}]},
        ],
    }
    good: Any = {"kind": "block", "key": "s1", "unit": {"start": 0, "end": 200}, "reason": "kw"}
    joined: Any = {"kind": "block", "key": "s2", "unit": {"start": 300, "end": 500}, "reason": "kw"}
    rest_b: Any = {"kind": "block", "key": "s1", "unit": {"start": 0, "end": 200, "rest": True}, "reason": "rest"}
    short_b: Any = {"kind": "block", "key": "s1", "unit": {"start": 0, "end": 200, "short": True}, "reason": "beside"}
    probe: Any = {"kind": "probe", "key": "s1", "unit": {"start": 0, "end": 100}, "reason": "kw"}
    logo: Any = {"kind": "logo", "key": "l1", "unit": {"page": 0}, "reason": "logo"}
    offered: Any = {**good, "offered": True}
    piece: Any = {"kind": "piece", "key": "p1", "unit": {"start": 0, "end": 100}, "reason": "tail"}
    existing_row = db.row(id=1)

    assert junk_stage.ml_eligible(sc_strip, good, None) is True
    assert junk_stage.ml_eligible(sc_strip, good, existing_row) is False, "open candidate excluded"
    assert junk_stage.ml_eligible(sc_strip, joined, None) is False, "joined block excluded"
    assert junk_stage.ml_eligible(sc_strip, rest_b, None) is False, "rest block excluded"
    assert junk_stage.ml_eligible(sc_strip, short_b, None) is False, "short block excluded"
    assert junk_stage.ml_eligible(sc_strip, probe, None) is False, "probe excluded"
    assert junk_stage.ml_eligible(sc_strip, logo, None) is False, "logo excluded"
    assert junk_stage.ml_eligible(sc_strip, offered, None) is False, "offered unit excluded"
    assert junk_stage.ml_eligible(sc_strip, piece, None) is True, "piece eligible (bundled or unbundled)"


@pytest.mark.parametrize(
    ("kind", "span", "rest", "want"),
    [
        ("block", 200, False, True),
        ("block", strip.MIN_EDGE_BLOCK_PX - 1, False, False),
        ("block", ocr.MAX_WEAK_PX + 1, False, False),
        ("block", ocr.MAX_WEAK_PX, False, True),
        ("block", None, False, False),
        ("block", 200, True, False),
        ("probe", 200, False, False),
        ("band", None, False, True),
        ("page", None, False, True),
        ("piece", 30, False, True),
        ("logo", None, False, False),
    ],
)
@budget(load="pure")
def test_scorable_is_the_gates_rule(kind, span, rest, want):
    assert ml_features.scorable(kind, span, rest=rest) is want, "the units the ML gate scores, by shape"


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("mode", ["auto-keep", "shadow-junk", "auto-junk", "audit-keep", "audit-junk"])
def test_ml_gate_end_to_end_in_junk_stage(tmp_path, monkeypatch, caplog, mode):
    calls = 0
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: mode.startswith("audit"))
    decides = 0
    real_verdict = junk_stage.verdict

    def counted_verdict(*args: Any) -> Any:
        nonlocal decides
        decides += 1
        return real_verdict(*args)

    monkeypatch.setattr(junk_stage, "verdict", counted_verdict)

    def ocr_last(_im: Any, _device: str) -> str:
        nonlocal calls
        calls += 1
        return KEYWORD_TEXT if calls == 1 else ""

    monkeypatch.setattr(ocr, "text", ocr_last)
    site = Site(tmp_path, monkeypatch)
    _make_bundle(Path(site.cfg["paths"]["ml_models"]))
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 0)  # the site's bank is empty; its size is not under test here
    prob = 0.01 if mode in ("auto-keep", "audit-keep") else 0.995
    site.cfg["junk"]["ml_model"] = "clip_test"
    site.cfg["junk"]["ml_auto_junk"] = mode in ("auto-junk", "audit-junk")
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(prob),
    )
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, panels_cbz(["p1", "p2", "p3", "p4", "p5", "p6"]))
    caplog.set_level("INFO", logger=junk_stage.__name__)
    site.parts()
    preds = site.rows("SELECT DISTINCT verdict, outcome, model_id FROM junk_ml_prediction")
    want = {
        "auto-keep": ("keep", "acted"),
        "shadow-junk": ("junk", "shadow"),
        "auto-junk": ("junk", "acted"),
        "audit-keep": ("keep", "audit"),
        "audit-junk": ("junk", "audit"),
    }[mode]
    assert preds == [(*want, "clip_test")], "every scored unit is stored with the outcome of what ML did with it"

    if mode in ("audit-keep", "audit-junk"):
        assert site.chapters() == [("junk", "waiting", "junk_decision")], "an audited unit stays a candidate"
        assert site.rows("SELECT id FROM junk_decision WHERE decider = 'ml'") == []
        assert any(f"junk ml:{mode}" in r.message for r in caplog.records)
        assert decides == 1, "no re-decide when the gate wrote no decision"
    elif mode == "auto-keep":
        assert site.chapters() == [("comicinfo", "ready", None)], "Auto-KEEP clears junk and convert without Claude"
        assert site.rows("SELECT id FROM junk_candidate") == []
        assert site.rows("SELECT id FROM junk_decision") == []
        assert any("junk ml:auto-keep" in r.message for r in caplog.records)
    elif mode == "shadow-junk":
        assert site.chapters() == [("junk", "waiting", "junk_decision")], "shadow mode leaves candidates for Claude"
        assert site.rows("SELECT id FROM junk_decision WHERE decider = 'ml'") == []
        assert any("junk ml:shadow-junk" in r.message for r in caplog.records)
    else:
        assert site.chapters() == [("comicinfo", "ready", None)], "Active Auto-JUNK removes junk and clears process"
        ml_rows = site.rows("SELECT decider, verdict, written_by, images FROM junk_decision WHERE decider = 'ml'")
        assert ml_rows, "ml decisions recorded"
        assert all(r[0] == "ml" and r[1] == "junk" and r[2] is not None and r[3] for r in ml_rows)
        assert any("junk ml:auto-junk" in r.message for r in caplog.records)


@budget(load="fs")
def test_ml_manifest_rejects_nan_and_inverted_thresholds(tmp_path):
    folder = _make_bundle(tmp_path, junk_t=0.95, keep_t=0.05)
    manifest_path = folder / ml_scorer.MANIFEST_NAME
    base = json.loads(manifest_path.read_text(encoding="utf-8"))

    for bad in (
        {**base, "keep_threshold": 0.95, "junk_threshold": 0.95},
        {**base, "keep_threshold": 0.99, "junk_threshold": 0.5},
        {**base, "keep_threshold": -0.1},
        {**base, "junk_threshold": 1.1},
        {**base, "linear_bias": float("nan")},
        {**base, "linear_weights": [0.5, float("inf")]},
    ):
        manifest_path.write_text(json.dumps(bad, allow_nan=True), encoding="utf-8")
        with pytest.raises(ValueError, match="manifest"):
            ml_scorer.read_manifest(manifest_path)


@budget(load="fs")
def test_ml_head_prob_rejects_malformed_outputs(tmp_path, monkeypatch):
    base = config.load()

    class _BadHead(_FakeHeadSession):
        def __init__(self, out: list[object]) -> None:
            super().__init__(0.5)
            self._out = out

        def run(self, _outs: Any, _feed: dict[str, np.ndarray]) -> list[object]:
            return self._out

    cases: list[tuple[list[object], str]] = [
        ([np.array([1]), [{0: 0.1, 1: 0.9}]], "2-column"),
        ([np.array([1]), np.array([0.9], dtype=np.float32)], "shape"),
        ([np.array([1]), np.array([[0.1, np.nan]], dtype=np.float32)], "out of"),
    ]
    for i, (out, pat) in enumerate(cases):
        model_id = f"clip_mal_{i}"
        _make_bundle(tmp_path, model_id=model_id)
        cfg: config.Config = {
            **base,
            "paths": {**base["paths"], "ml_models": str(tmp_path)},
            "junk": {**base["junk"], "ml_model": model_id},
        }
        monkeypatch.setattr(
            ml_scorer,
            "_cpu_session",
            lambda path, _threads, o=out: _FakeClipSession() if path.name == "clip.onnx" else _BadHead(o),
        )
        with pytest.raises(errors.Unreachable, match=pat):
            ml_scorer.clip_sha256(cfg)  # the load's probe runs the head


@budget(load="fs")
def test_bad_head_shape_is_unreachable(tmp_path, monkeypatch):
    base = config.load()

    class _WideHead(_FakeHeadSession):
        def get_inputs(self) -> list[_FakeArg]:
            return [_FakeArg("input", (None, ml_features.HEAD_DIM - 1))]

    class _RefusingClip(_FakeClipSession):
        def run(self, _outs: Any, feed: Any) -> list[object]:
            raise ort_errors.InvalidArgument(str(feed["pixel_values"].dtype))

    cases: list[tuple[str, Any, str]] = [
        (
            "clip_head_width",
            lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _WideHead(0.5),
            "width",
        ),
        (
            "clip_dim",
            lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.5),
            "dim",
        ),
        (
            "clip_ort",
            lambda path, _threads: _RefusingClip() if path.name == "clip.onnx" else _FakeHeadSession(0.5),
            "InvalidArg",
        ),
    ]
    for model_id, session, pat in cases:
        folder = _make_bundle(tmp_path, model_id=model_id)
        if model_id == "clip_dim":  # 3 weights for the CLIP model's 4 outputs
            manifest = json.loads((folder / ml_scorer.MANIFEST_NAME).read_text(encoding="utf-8"))
            manifest["linear_weights"] = [0.5, -0.25, 0.0]
            (folder / ml_scorer.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        cfg: config.Config = {
            **base,
            "paths": {**base["paths"], "ml_models": str(tmp_path)},
            "junk": {**base["junk"], "ml_model": model_id},
        }
        monkeypatch.setattr(ml_scorer, "_cpu_session", session)
        with pytest.raises(errors.Unreachable, match=pat):
            ml_scorer.clip_sha256(cfg)
        with pytest.raises(errors.Unreachable, match=pat):
            ml_scorer.clip_sha256(cfg)  # remembered for the run: the bundle is not read again


@budget(load="fs")
def test_small_bank_is_unreachable(tmp_path, monkeypatch):
    base = config.load()
    _make_bundle(tmp_path, model_id="clip_small")
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(tmp_path)},
        "junk": {**base["junk"], "ml_model": "clip_small"},
    }
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.5),
    )
    rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
    inp = ml_scorer.ScoreInput("block", "0000000000000000|1.0", "S", rgb, "tail", is_joined=False, text="")
    with pytest.raises(errors.Unreachable, match="embedding bank"):
        ml_scorer.score(cfg, _bank(ml_scorer.MIN_BANK - 1), store.index_of([]), WORDS, inp)
    assert ml_scorer.score(cfg, _bank(), store.index_of([]), WORDS, inp).verdict is None


@budget(load="db")
def test_bank_survives_head_retrain(tmp_path, monkeypatch):
    base = site_cfg(tmp_path)
    models = tmp_path / "ml-models"
    for model_id in ("clip_v1", "clip_v2"):
        _make_bundle(models, model_id=model_id)  # 1 CLIP file, a head retrained
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.5),
    )
    cfgs: list[config.Config] = [
        {**base, "paths": {**base["paths"], "ml_models": str(models)}, "junk": {**base["junk"], "ml_model": m}}
        for m in ("clip_v1", "clip_v2")
    ]
    decided = Path(base["paths"]["candidates"]) / candidates.DECIDED / "img-1"
    decided.mkdir(parents=True)
    Image.new("RGB", (32, 32), "white").save(decided / "unit.png")
    with closing(db.connect(base)) as conn:
        with db.transaction(conn):
            store.upsert(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": "c1d84387cf25a7a5|1.0",
                        "verdict": "junk",
                        "decider": "claude",
                        "decided_at": "2026-12-10T00:00:00+00:00",
                        "source": None,
                        "images": "img-1",
                    }
                ],
            )
        assert ml_embeddings.sync_missing(cfgs[0], conn) == 1
        assert ml_embeddings.sync_missing(cfgs[1], conn) == 0, "the retrained head reads the bank v1 embedded"
        assert store.embeddings(conn, ml_scorer.clip_sha256(cfgs[1])).matrix.shape == (1, 4)


@budget(load="db")
def test_ml_keep_outcomes_enforce_recurrence_bundles_and_audit(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    audited_keys: set[str] = set()
    monkeypatch.setattr(ml_scorer, "audited", lambda _s, _k, key, _v: key in audited_keys)
    sc_strip: Any = {
        "layout": "strip",
        "blocks": [{"start": 0, "end": 200, "where": "head", "sig": "c1d84387cf25a7a5|1.0", "joins": []}],
    }
    block: Any = {"kind": "block", "key": "c1d84387cf25a7a5|1.0", "unit": {"start": 0, "end": 200}, "reason": "kw"}
    recur_block: Any = {**block, "key": "ffd84387cf25a7a5|1.0", "recurring": True}
    p1: Any = {"kind": "piece", "key": "a1b2c3d4e5f60718|1.0", "unit": {"start": 0, "end": 100}, "reason": "tail"}
    p2: Any = {"kind": "piece", "key": "1122334455667788|1.0", "unit": {"start": 100, "end": 200}, "reason": "tail"}
    p3_unbundled_same_sig: Any = {
        "kind": "piece",
        "key": "a1b2c3d4e5f60718|1.0",
        "unit": {"start": 500, "end": 600},
        "reason": "tail",
    }

    # Recurring units and bundled pieces ARE eligible for scoring (so Auto-JUNK can act on them).
    assert junk_stage.ml_eligible(sc_strip, recur_block, None) is True
    assert junk_stage.ml_eligible(sc_strip, p1, None) is True

    im = Image.new("RGB", (32, 32), "white")
    members: Any = [
        {"sig": p1["key"], "start": 0, "end": 100},
        {"sig": p2["key"], "start": 100, "end": 200},
    ]
    keep = ml_scorer.Score(0.01, "keep")

    def _drawn(pick: Any) -> Any:
        return junk_stage.Drawn(pick, im, im, {}, [])

    def acted(out: dict[int, Any]) -> set[int]:
        return {i for i, o in out.items() if o == "acted"}

    with closing(db.connect(cfg)) as conn:
        ml: Any = type("Ml", (), {"ctx": type("Ctx", (), {"conn": conn})(), "chapter": {"id": 1}, "key": "S"})()
        no_applied: Any = None

        # A recurring keep is held, a one-off keep suppressed.
        v_rec: Any = junk_stage.Verdict(no_applied, [], [block, recur_block], [None, None], [])
        out_rec = junk_stage.ml_keep_outcomes(ml, v_rec, [(_drawn(block), keep), (_drawn(recur_block), keep)])
        assert out_rec == {id(block): "acted", id(recur_block): "held"}

        # Partial bundle Auto-KEEP (p1 keep, p2 uncertain) -> bundle NOT suppressed, unbundled p3 (same sig) IS.
        v_bun: Any = junk_stage.Verdict(no_applied, members, [p1, p2, p3_unbundled_same_sig], [None, None, None], [])
        out_part = junk_stage.ml_keep_outcomes(
            ml,
            v_bun,
            [
                (_drawn(p1), keep),
                (_drawn(p2), ml_scorer.Score(0.50, None)),
                (_drawn(p3_unbundled_same_sig), keep),
            ],
        )
        assert out_part == {id(p1): "held", id(p3_unbundled_same_sig): "acted"}

        # Partial open bundle (p2 already open in junk_candidate) -> NEITHER suppressed.
        v_open: Any = junk_stage.Verdict(no_applied, members, [p1, p2], [None, db.row(id=9)], [])
        assert acted(junk_stage.ml_keep_outcomes(ml, v_open, [(_drawn(p1), keep)])) == set()

        # Full bundle Auto-KEEP (all members new and score keep) -> ALL suppressed.
        full = [(_drawn(p1), keep), (_drawn(p2), ml_scorer.Score(0.02, "keep")), (_drawn(p3_unbundled_same_sig), keep)]
        assert acted(junk_stage.ml_keep_outcomes(ml, v_bun, full)) == {id(p1), id(p2), id(p3_unbundled_same_sig)}

        # An audited bundle member keeps its whole bundle: it is the audit, the others are held.
        audited_keys.add(p2["key"])
        out_aud = junk_stage.ml_keep_outcomes(ml, v_bun, full)
        assert out_aud == {id(p1): "held", id(p2): "audit", id(p3_unbundled_same_sig): "acted"}

        # The audit is drawn only from would-be acts: an audited recurring keep is held, not audit.
        audited_keys.add(recur_block["key"])
        out_rec2 = junk_stage.ml_keep_outcomes(ml, v_rec, [(_drawn(block), keep), (_drawn(recur_block), keep)])
        assert out_rec2[id(recur_block)] == "held", "a keep ML would not act on is never in the audit sample"


@budget(load="pure")
def test_audited_is_deterministic_and_rate_bound():
    keys = [f"{i:016x}|1.0" for i in range(10_000)]
    cases: list[tuple[Any, int]] = [("keep", ml_scorer.AUDIT_KEEP_EVERY), ("junk", ml_scorer.AUDIT_JUNK_EVERY)]
    for verdict, every in cases:
        picked = [k for k in keys if ml_scorer.audited("S", "block", k, verdict)]
        rate = len(picked) / len(keys)
        assert abs(rate - 1 / every) < 0.01, f"{verdict} audit rate {rate:.4f} is not 1 in {every}"
        again = [k for k in keys if ml_scorer.audited("S", "block", k, verdict)]
        assert picked == again, "the sample is the same on every call (and machine)"
    assert ml_scorer.audited("S", "block", "x", "junk") is ml_scorer.audited("S", "block", "x", "junk")


@budget(load="db")
def test_ml_passes_store_both_passes_and_first_prediction_per_key(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    cfg["junk"]["ml_model"] = "clip_test"
    cfg["junk"]["ml_auto_junk"] = True
    im = Image.new("RGB", (32, 32), "white")
    junk_b: Any = {"kind": "block", "key": "0f0f0f0f0f0f0f0f|1.0", "unit": {}, "reason": "kw"}
    audit_j: Any = {"kind": "block", "key": "c1d84387cf25a7a5|1.0", "unit": {}, "reason": "kw"}
    near_j: Any = {"kind": "block", "key": "c1d84387cf25a7a4|1.0", "unit": {}, "reason": "kw"}  # 1 bit off audit_j
    keep_b: Any = {"kind": "block", "key": "a1b2c3d4e5f60718|1.0", "unit": {}, "reason": "kw"}
    keep_gone: Any = {"kind": "block", "key": "5555aaaa5555aaaa|1.0", "unit": {}, "reason": "kw"}
    keep_b2: Any = dict(keep_b)  # the 2nd pass's pick of the same unit
    audit_j2: Any = dict(audit_j)
    near_j2: Any = dict(near_j)  # the re-decide picks it again and it now scores keep
    monkeypatch.setattr(ml_scorer, "audited", lambda _s, _k, key, _v: key == audit_j["key"])
    junk, keep = ml_scorer.Score(0.995, "junk"), ml_scorer.Score(0.01, "keep")
    passes = iter(
        [
            [
                (junk_stage.Drawn(junk_b, im, im, {}, []), junk),
                (junk_stage.Drawn(audit_j, im, im, {}, []), junk),
                (junk_stage.Drawn(near_j, im, im, {}, []), junk),
                (junk_stage.Drawn(keep_b, im, im, {}, []), ml_scorer.Score(0.5, None)),
                (junk_stage.Drawn(keep_gone, im, im, {}, []), keep),
            ],
            [
                (junk_stage.Drawn(keep_b2, im, im, {}, []), keep),
                (junk_stage.Drawn(audit_j2, im, im, {}, []), junk),
                (junk_stage.Drawn(near_j2, im, im, {}, []), keep),
            ],
        ]
    )
    written: list[str] = []

    def record(_ml: Any, hits: Any, _s: Any) -> set[tuple[str, str]]:
        written.extend(d.pick["key"] for d in hits)
        return {(d.pick["kind"], d.pick["key"]) for d in hits}

    monkeypatch.setattr(junk_stage, "_ml_score_picks", lambda _ml, _v, cached: (next(passes), cached))
    monkeypatch.setattr(junk_stage, "_ml_record_junk", record)
    applied: Any = type("A", (), {"problem": None})()
    v2: Any = junk_stage.Verdict(applied, [], [keep_b2, audit_j2, near_j2], [None, None, None], [])
    monkeypatch.setattr(junk_stage, "decide_inputs", lambda *_: None)
    monkeypatch.setattr(junk_stage, "verdict", lambda *_: v2)
    monkeypatch.setattr(junk_stage.store, "Decisions", lambda *_: None)
    with closing(db.connect(cfg)) as conn:
        ctx: Any = type("Ctx", (), {"conn": conn, "cfg": cfg})()
        sc: Any = {"layout": "pages"}
        chapter: Any = {"id": 7}
        pages: Any = type("P", (), {"render": None})()
        no_inputs: Any = None
        ml: Any = junk_stage.MlContext(ctx, chapter, "S", sc, pages)
        v1: Any = junk_stage.Verdict(applied, [], [junk_b, audit_j, near_j, keep_b, keep_gone], [None] * 5, [])
        out_v, _inputs, _cached = junk_stage.ml_gate(ml, v1, no_inputs)
        assert written == [junk_b["key"]], "the audited hit and a hit near it are not written"
        assert out_v.picks == [audit_j2], "the 2nd pass's keep is suppressed; the audited unit stays a candidate"
        rows = conn.execute("SELECT key, verdict, outcome, chapter FROM junk_ml_prediction ORDER BY key").fetchall()
        assert sorted(tuple(r) for r in rows) == sorted(
            [
                (junk_b["key"], "junk", "acted", 7),
                (audit_j["key"], "junk", "audit", 7),
                (near_j["key"], "keep", "acted", 7),  # a held prediction gives way to a later act on its key
                (keep_b["key"], "keep", "acted", 7),
                (keep_gone["key"], "keep", "held", 7),
            ]
        ), "both passes are stored, and a unit keeps its 1st outcome when the 2nd pass scores it again"

        # A 2nd prediction of a key stored already is not stored: the first is kept.
        pred = junk_stage.MlPrediction("block", keep_b["key"], ml_scorer.Score(0.9, "junk"), "shadow")
        junk_stage.record_ml_predictions(ml, [pred])
        n, verdict = db.one_row(
            conn, "SELECT count(*), min(verdict) FROM junk_ml_prediction WHERE key = %s", (keep_b["key"],)
        )
        assert (n, verdict) == (1, "keep"), "1 row per series key, kind, key and model: the first"


@budget(load="db")
def test_undo_of_ml_sticks(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    cfg["junk"]["ml_model"] = "clip_test"
    cfg["junk"]["ml_auto_junk"] = True
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    undone_key, near_key = "c1d84387cf25a7a5|1.0", "c1d84387cf25a7a6|1.0"  # 2 bits apart
    with closing(db.connect(cfg)) as conn:
        at = db.now(conn)
        with db.transaction(conn):
            act = store.new_act(conn, "ml auto-junk chapter 1", at)
            row: Any = {
                "series_key": "S",
                "kind": "block",
                "key": undone_key,
                "verdict": "junk",
                "decider": "ml",
                "decided_at": at,
                "source": None,
                "images": None,
            }
            store.write(conn, [row], act)
        assert not store.ml_retired_matching(conn, "S", "block", near_key), "an active ml decision blocks nothing"
        redecide.undo(conn, act, at)
        assert store.ml_retired_matching(conn, "S", "block", near_key), "a unit near an undone ml decision"
        assert not store.ml_retired_matching(conn, "T", "block", near_key), "another series' undo does not count"
        assert not store.ml_retired_matching(conn, "S", "block", "0f0f0f0f0f0f0f0f|1.0"), "a unit not like it"

        im = Image.new("RGB", (32, 32), "white")
        hit: Any = {"kind": "block", "key": near_key, "unit": {}, "reason": "kw"}
        monkeypatch.setattr(
            junk_stage,
            "_ml_score_picks",
            lambda _ml, _v, c: ([(junk_stage.Drawn(hit, im, im, {}, []), ml_scorer.Score(0.995, "junk"))], c),
        )
        written: list[Any] = []
        monkeypatch.setattr(junk_stage, "_ml_record_junk", lambda _ml, hits, _s: written.extend(hits) or set())
        ctx: Any = type("Ctx", (), {"conn": conn, "cfg": cfg})()
        sc: Any = {"layout": "pages"}
        chapter: Any = {"id": 2}
        pages: Any = type("P", (), {"render": None})()
        applied: Any = type("A", (), {"problem": None})()
        no_inputs: Any = None
        ml: Any = junk_stage.MlContext(ctx, chapter, "S", sc, pages)
        out_v, _i, _c = junk_stage.ml_gate(ml, junk_stage.Verdict(applied, [], [hit], [None], []), no_inputs)
        assert written == [], "ML does not write junk again on a unit like one a person undid"
        assert out_v.picks == [hit], "the unit stays a candidate for review"
        assert [tuple(r) for r in conn.execute("SELECT outcome FROM junk_ml_prediction")] == [("held",)]


@budget(load="fs")
def test_fit_unit_rgb_equals_stored_png(tmp_path):
    cfg = site_cfg(tmp_path, built=False)
    rng = np.random.default_rng(7)
    unit = Image.fromarray(rng.integers(0, 256, (20, 1100, 3), dtype=np.uint8))
    info: Any = {}
    dest = candidates.write_images(cfg, "c1", unit, unit, info)
    with Image.open(dest / "unit.png") as stored:
        want = np.asarray(stored.convert("RGB"), dtype=np.uint8)
    got = junk_stage.fit_unit_rgb(unit)
    assert got.shape == want.shape
    assert np.array_equal(got, want), "the scorer sees the unit exactly as the stored unit.png the model trained on"


@budget(load="db")
def test_store_ml_rules_and_retirement_precedence(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        with pytest.raises(ValueError, match="ml"), db.transaction(conn):
            store.upsert(
                conn,
                [
                    {
                        "series_key": store.GLOBAL,
                        "kind": "block",
                        "key": "c1d84387cf25a7a5|1.0",
                        "verdict": "junk",
                        "decider": store.ML,
                        "decided_at": "2026-12-10T00:00:00+00:00",
                        "source": None,
                        "images": "img-g",
                    }
                ],
            )
        with pytest.raises(ValueError, match="ml"), db.transaction(conn):
            store.upsert(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": "c1d84387cf25a7a5|1.0",
                        "verdict": "keep",
                        "decider": store.ML,
                        "decided_at": "2026-12-10T00:00:00+00:00",
                        "source": None,
                        "images": "img-k",
                    }
                ],
            )

        # Retired ml row must not be superseded by import; active ml row is superseded by claude/import.
        at = "2026-12-10T00:00:00+00:00"
        with db.transaction(conn):
            act = store.new_act(conn, "ml auto-junk", at)
            ids = store.write(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": "c1d84387cf25a7a5|1.0",
                        "verdict": "junk",
                        "decider": store.ML,
                        "decided_at": at,
                        "source": None,
                        "images": "img-1",
                    }
                ],
                act,
            )
            undo_act = store.new_act(conn, "junk undo", at, undoes=act)
            store.retire(conn, ids, undo_act)
            store.upsert(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": "c1d84387cf25a7a5|1.0",
                        "verdict": "junk",
                        "decider": "import",
                        "decided_at": at,
                        "source": None,
                        "images": None,
                    }
                ],
            )
        rows = conn.execute("SELECT decider, retired_by FROM junk_decision ORDER BY id").fetchall()
        assert [(r["decider"], r["retired_by"] is not None) for r in rows] == [("ml", True)], (
            "import must not supersede or overwrite a retired ml row"
        )

        # Active ml row on a second key IS superseded by import.
        with db.transaction(conn):
            act2 = store.new_act(conn, "ml auto-junk", at)
            store.write(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": "a1b2c3d4e5f60718|1.0",
                        "verdict": "junk",
                        "decider": store.ML,
                        "decided_at": at,
                        "source": None,
                        "images": "img-2",
                    }
                ],
                act2,
            )
            store.upsert(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": "a1b2c3d4e5f60718|1.0",
                        "verdict": "keep",
                        "decider": "import",
                        "decided_at": at,
                        "source": None,
                        "images": None,
                    }
                ],
            )
        rows2 = conn.execute(
            "SELECT decider, superseded_by FROM junk_decision WHERE key = %s ORDER BY id", ("a1b2c3d4e5f60718|1.0",)
        ).fetchall()
        assert [(r["decider"], r["superseded_by"] is not None) for r in rows2] == [
            ("ml", True),
            ("import", False),
        ]


@budget(load="pure")
def test_backfill_script_rejects_invalid_flags(capsys):
    assert backfill_junk_embeddings.main(["--batch-size", "0"]) == 2
    assert "positive" in capsys.readouterr().err
    assert backfill_junk_embeddings.main(["--threads", "-1"]) == 2
    assert ">= 0" in capsys.readouterr().err
    assert backfill_junk_embeddings.main(["--workers", "0"]) == 2
    assert "positive" in capsys.readouterr().err


@budget(load="db")
def test_ml_embeddings_batched_sync_with_io_workers_and_progress(tmp_path, monkeypatch):
    base = site_cfg(tmp_path)
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(tmp_path / "ml-models")},
        "junk": {**base["junk"], "ml_model": "clip_batch"},
    }
    _make_bundle(tmp_path / "ml-models", model_id="clip_batch")
    seen_threads: list[int] = []

    def _fake_session(path: Path, threads: int) -> Any:
        if path.name == "clip.onnx":
            seen_threads.append(threads)
            return _FakeClipSession()
        return _FakeHeadSession(0.5)

    monkeypatch.setattr(ml_scorer, "_cpu_session", _fake_session)
    decided_dir = Path(cfg["paths"]["candidates"]) / candidates.DECIDED
    for name in ("b-1", "b-2", "b-3"):
        (decided_dir / name).mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), "white").save(decided_dir / name / "unit.png")

    assert ml_scorer.embed_rgb_batch(cfg, []) == []
    with pytest.raises(ValueError, match="threads"):
        ml_scorer.embed_rgb_batch(cfg, [], threads=-1)

    with closing(db.connect(cfg)) as conn:
        for bad in (
            ml_embeddings.SyncOptions(batch_size=0),
            ml_embeddings.SyncOptions(threads=-1),
            ml_embeddings.SyncOptions(io_workers=0),
        ):
            with pytest.raises(ValueError, match="must be"):
                ml_embeddings.sync_missing(cfg, conn, bad)

        with db.transaction(conn):
            store.upsert(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": f"c1d84387cf25a7a{i}|1.0",
                        "verdict": "junk",
                        "decider": "claude",
                        "decided_at": "2026-12-10T00:00:00+00:00",
                        "source": None,
                        "images": f"b-{i}",
                    }
                    for i in (1, 2, 3)
                ],
            )
        seen: list[tuple[int, int, int]] = []
        inserted = ml_embeddings.sync_missing(
            cfg,
            conn,
            ml_embeddings.SyncOptions(
                batch_size=2,
                threads=0,
                io_workers=2,
                on_progress=lambda d, t, n: seen.append((d, t, n)),
            ),
        )
        assert inserted == 3
        assert seen == [(2, 3, 2), (3, 3, 3)]
        assert seen_threads == [1, 0], "1-thread bundle session + 1 cached 0-thread batch session across both chunks"
        assert store.embeddings(conn, CLIP_SHA).matrix.shape == (3, 4)


@budget(load="db")
def test_status_reports_ml_model_freshness_and_missing_embeddings(tmp_path):
    base = site_cfg(tmp_path)
    cfg_off: config.Config = {**base, "junk": {**base["junk"], "ml_model": ""}}
    with closing(db.connect(cfg_off)) as conn, db.transaction(conn):
        store.upsert(
            conn,
            [
                {
                    "series_key": "S",
                    "kind": "block",
                    "key": "c1d84387cf25a7a5|1.0",
                    "verdict": "junk",
                    "decider": "claude",
                    "decided_at": "2026-12-09T00:00:00+00:00",
                    "source": None,
                    "images": "old-1",
                },
                {
                    "series_key": "S",
                    "kind": "block",
                    "key": "a1b2c3d4e5f60718|1.0",
                    "verdict": "keep",
                    "decider": "claude",
                    "decided_at": "2026-12-11T12:00:00+00:00",
                    "source": None,
                    "images": "new-1",
                },
                {
                    "series_key": "S",
                    "kind": "block",
                    "key": "1122334455667788|1.0",
                    "verdict": "junk",
                    "decider": store.ML,
                    "decided_at": "2026-12-11T13:00:00+00:00",
                    "source": None,
                    "images": "ml-1",
                },
            ],
        )
    assert "ML junk model:" not in status.run(cfg_off)

    models_dir = tmp_path / "ml-models"
    folder = _make_bundle(models_dir, model_id="clip_fresh")
    manifest_path = folder / ml_scorer.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["trained_at"] = "2026-12-10T00:00:00+00:00"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    cfg_on: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(models_dir)},
        "junk": {**base["junk"], "ml_model": "clip_fresh", "ml_auto_junk": False},
    }
    # Embed old-1 so count_missing exercises the LEFT JOIN (1 embedded, 1 still missing).
    with closing(db.connect(cfg_off)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO junk_decision_embedding (images, clip_sha256, embedding) VALUES (%s, %s, %s)",
            ("old-1", CLIP_SHA, b"\x00" * 8),
        )
    lines = status.run(cfg_on)
    assert "ML junk model:" in lines
    ml_line = lines[lines.index("ML junk model:") + 1]
    assert "clip_fresh (trained 2026-12-10, auto-junk shadow)" in ml_line
    assert "1 new decision(s) since training" in ml_line
    assert "1 missing embedding(s)" in ml_line

    # Active mode + day-crossing non-UTC offset normalized to UTC (2026-12-10T01:00+09:00 == 2026-12-09T16:00Z).
    manifest["trained_at"] = "2026-12-10T01:00:00+09:00"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    cfg_active: config.Config = {**cfg_on, "junk": {**cfg_on["junk"], "ml_auto_junk": True}}
    active_lines = status.run(cfg_active)
    assert "clip_fresh (trained 2026-12-09, auto-junk active)" in active_lines[active_lines.index("ML junk model:") + 1]

    # Missing trained_at -> trained unknown.
    manifest.pop("trained_at")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    unk_lines = status.run(cfg_on)
    assert "trained unknown" in unk_lines[unk_lines.index("ML junk model:") + 1]

    # Naive or invalid trained_at rejected by read_manifest -> unreadable in status.
    for bad_ts in ("2026-12-10T00:00:00", "not-a-date"):
        manifest["trained_at"] = bad_ts
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="manifest"):
            ml_scorer.read_manifest(manifest_path)
    err_lines = status.run(cfg_on)
    err_line = err_lines[err_lines.index("ML junk model:") + 1]
    assert "manifest unreadable" in err_line
    assert "missing" not in err_line, "no CLIP sha to count missing embeddings under"


@budget(load="db")
def test_status_ml_audit_counts(tmp_path):
    base = site_cfg(tmp_path)
    models_dir = tmp_path / "ml-models"
    _make_bundle(models_dir, model_id="clip_a")
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(models_dir)},
        "junk": {**base["junk"], "ml_model": "clip_a", "ml_auto_junk": True},
    }
    before, after = "2026-12-11T10:00:00+00:00", "2026-12-11T11:00:00+00:00"
    keys = [f"{0x0123456789ABCDE0 + i:016x}|1.0" for i in range(1, 11)]

    def decision(key: str, verdict: str, decider: str = "claude") -> store.Decision:
        return {
            "series_key": "S",
            "kind": "block",
            "key": key,
            "verdict": verdict,
            "decider": decider,
            "decided_at": after,
            "source": None,
        }

    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        store.upsert(
            conn,
            [
                decision(keys[0], "keep"),  # agrees
                decision(keys[1], "keep"),  # agrees
                decision(keys[2], "junk"),  # disagrees
                decision(keys[4], "junk", store.ML),  # an ml decision is no reviewer's verdict
                decision(keys[5], "junk"),  # agrees with the audit junk
                decision(keys[7], "junk"),  # would disagree with the acted keep, were acted rows judged
                decision(keys[8], "keep"),  # disagrees with the shadow junk
                {**decision(keys[9], "junk"), "decided_at": "2026-12-11T09:00:00+00:00"},
            ],
        )
        store.upsert(conn, [decision(keys[6], "keep")])
        act = store.new_act(conn, "undo", after)
        conn.execute("UPDATE junk_decision SET retired_by = %s WHERE key = %s", (act, keys[6]))
        rows = [
            (keys[0], "keep", "audit", "clip_a"),
            (keys[1], "keep", "audit", "clip_a"),
            (keys[2], "keep", "audit", "clip_a"),
            (keys[3], "keep", "audit", "clip_a"),  # undecided
            (keys[4], "keep", "audit", "clip_a"),  # only an ml decision: undecided
            (keys[6], "keep", "audit", "clip_a"),  # retired decision: undecided
            (keys[0], "keep", "audit", "clip_b"),  # another model: not counted
            (keys[8], "junk", "shadow", "clip_a"),  # shadow: its own line
            (keys[9], "junk", "shadow", "clip_a"),  # decided before the prediction: undecided
            (keys[5], "junk", "audit", "clip_a"),
            (keys[7], "keep", "acted", "clip_a"),  # acted (its key decided junk): not judged
        ]
        db.executemany(
            conn,
            """INSERT INTO junk_ml_prediction
            (series_key, kind, key, model_id, prob, verdict, outcome, chapter, predicted_at)
            VALUES ('S', 'block', %s, %s, 0.5, %s, %s, 1, %s) ON CONFLICT DO NOTHING""",
            [(k, m, v, o, before) for k, v, o, m in rows],
        )
    lines = status.run(cfg)
    section = lines[lines.index("ML junk model:") + 2 : lines.index("ML junk model:") + 5]
    assert section == [
        "  audit keep: 2/3 agreed (block 2/3), 3 undecided, precision 0.33-0.67, 95% lower bound 0.21",
        "  audit junk: 1/1 agreed (block 1/1), 0 undecided, precision 1.00-1.00, 95% lower bound 0.21",
        "  shadow junk: 0/1 agreed (block 0/1), 1 undecided, precision 0.00-0.00, 95% lower bound 0.00",
    ], "the audit counts reviewer verdicts made after its own model's unacted predictions only"


@budget(load="db")
def test_incidents_queue_ml_retrain_deduplicates(tmp_path, monkeypatch):
    base = site_cfg(tmp_path)
    models_dir = tmp_path / "ml-models"
    folder = _make_bundle(models_dir, model_id="clip_watch")
    manifest_path = folder / ml_scorer.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["trained_at"] = "2026-12-10T00:00:00+00:00"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(models_dir)},
        "junk": {**base["junk"], "ml_model": "clip_watch"},
    }
    monkeypatch.setattr(incidents, "ML_RETRAIN_DECISIONS", 2)
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            store.upsert(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": "c1d84387cf25a7a5|1.0",
                        "verdict": "junk",
                        "decider": "claude",
                        "decided_at": "2026-12-11T00:00:00+00:00",
                        "source": None,
                        "images": "w-1",
                    }
                ],
            )
        assert incidents.queue_ml_retrain(cfg, conn) == [], "below threshold"
        with db.transaction(conn):
            store.upsert(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": "a1b2c3d4e5f60718|1.0",
                        "verdict": "keep",
                        "decider": "claude",
                        "decided_at": "2026-12-11T01:00:00+00:00",
                        "source": None,
                        "images": "w-2",
                    }
                ],
            )
        incidents.watch(cfg, conn)
        incidents.watch(cfg, conn)
        queued = conn.execute("SELECT text FROM notification WHERE kind = 'incident'").fetchall()
        assert len(queued) == 1, "deduplicated to 1 incident notification"
        assert "clip_watch" in queued[0][0]


@budget(load="db")
@pytest.mark.parametrize("failing", ["clip", "head"])
def test_ml_score_ort_session_error_is_unreachable_and_costs_no_attempt(tmp_path, monkeypatch, failing):
    """An ORT session error during score() raises Unreachable('ml_model') and costs no chapter attempt."""
    base = site_cfg(tmp_path)
    models_dir = tmp_path / "ml-models"
    model_id = f"clip_ort_score_{failing}"
    _make_bundle(models_dir, model_id=model_id)
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(models_dir)},
        "junk": {**base["junk"], "ml_model": model_id},
    }

    class _FailOnSecondClip(_FakeClipSession):
        def __init__(self) -> None:
            self.calls = 0

        def run(self, _outs: Any, feed: Any) -> list[object]:
            self.calls += 1
            if self.calls > 1:
                msg = "clip session crashed"
                raise ort_errors.RuntimeException(msg)
            return super().run(_outs, feed)

    class _FailOnSecondHead(_FakeHeadSession):
        def __init__(self) -> None:
            super().__init__(0.5)
            self.calls = 0

        def run(self, _outs: Any, feed: dict[str, np.ndarray]) -> list[object]:
            self.calls += 1
            if self.calls > 1:
                msg = "head session crashed"
                raise ort_errors.RuntimeException(msg)
            return super().run(_outs, feed)

    clip_sess = _FailOnSecondClip() if failing == "clip" else _FakeClipSession()
    head_sess = _FailOnSecondHead() if failing == "head" else _FakeHeadSession(0.5)
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: clip_sess if path.name == "clip.onnx" else head_sess,
    )
    rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
    inp = ml_scorer.ScoreInput("block", "0000000000000000|1.0", "S", rgb, "tail", is_joined=False, text="")
    with closing(db.connect(cfg)) as conn:
        ctx = workflow.context(cfg, conn, "process")
        cid = add_chapter(conn, add_series(conn, "S"), "c1", "junk", number=1)
        row = present(workflow.claim(ctx, ("junk",)))
        assert row["id"] == cid

        def stage(_ctx, _ch):
            ml_scorer.score(cfg, _bank(), store.index_of([]), WORDS, inp)
            return workflow.Done()

        outcome = workflow.work(ctx, row, stage)
        after = chapter(conn, cid)
    assert isinstance(outcome, errors.Unreachable), "ORT session errors during score() must be Unreachable"
    assert outcome.service == ml_scorer.SERVICE
    assert f"{failing} session crashed" in str(outcome)
    assert (after["status"], after["attempts"]) == ("ready", 0), "ORT session error costs no attempt"


@budget(load="fs")
@pytest.mark.parametrize("empty", ["clip_outputs", "clip_inputs", "head_inputs"])
def test_ml_load_catches_index_error_on_empty_model_io(tmp_path, monkeypatch, empty):
    """_load turns IndexError from a model with empty inputs or outputs into Unreachable('ml_model')."""
    base = config.load()
    model_id = f"clip_empty_{empty}"
    _make_bundle(tmp_path, model_id=model_id)
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(tmp_path)},
        "junk": {**base["junk"], "ml_model": model_id},
    }

    class _EmptyClip(_FakeClipSession):
        def get_inputs(self) -> list[_FakeArg]:
            return [] if empty == "clip_inputs" else super().get_inputs()

        def get_outputs(self) -> list[_FakeArg]:
            return [] if empty == "clip_outputs" else super().get_outputs()

    class _EmptyHead(_FakeHeadSession):
        def get_inputs(self) -> list[_FakeArg]:
            return [] if empty == "head_inputs" else super().get_inputs()

    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _EmptyClip() if path.name == "clip.onnx" else _EmptyHead(0.5),
    )
    with pytest.raises(errors.Unreachable) as exc:
        ml_scorer.clip_sha256(cfg)
    assert exc.value.service == ml_scorer.SERVICE, "empty ONNX inputs/outputs must raise Unreachable, not IndexError"


@budget(load="db")
def test_ml_score_nan_probability_stays_failed(tmp_path, monkeypatch):
    """A NaN probability from _head_prob raises ValueError so workflow records Failed, not Unreachable."""
    base = site_cfg(tmp_path)
    models_dir = tmp_path / "ml-models"
    model_id = "clip_nan_score"
    _make_bundle(models_dir, model_id=model_id)
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(models_dir)},
        "junk": {**base["junk"], "ml_model": model_id},
    }

    class _NanOnSecondHead(_FakeHeadSession):
        def __init__(self) -> None:
            super().__init__(0.5)
            self.calls = 0

        def run(self, _outs: Any, feed: dict[str, np.ndarray]) -> list[object]:
            self.calls += 1
            if self.calls > 1:
                return [np.array([1]), np.array([[0.1, np.nan]], dtype=np.float32)]
            return super().run(_outs, feed)

    head_sess = _NanOnSecondHead()
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else head_sess,
    )
    rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
    inp = ml_scorer.ScoreInput("block", "0000000000000000|1.0", "S", rgb, "tail", is_joined=False, text="")
    with closing(db.connect(cfg)) as conn:
        ctx = workflow.context(cfg, conn, "process")
        cid = add_chapter(conn, add_series(conn, "S"), "c1", "junk", number=1)
        row = present(workflow.claim(ctx, ("junk",)))

        def stage(_ctx, _ch):
            ml_scorer.score(cfg, _bank(), store.index_of([]), WORDS, inp)
            return workflow.Done()

        outcome = workflow.work(ctx, row, stage)
        after = chapter(conn, cid)
    assert isinstance(outcome, workflow.Failed), "a unit's own NaN probability stays Failed, not Unreachable"
    assert "ValueError" in outcome.error, "NaN probability error preserves ValueError"
    assert "out of [0, 1]" in outcome.error, "NaN probability error states out-of-range reason"
    assert (after["status"], after["attempts"]) == ("ready", 1), "NaN probability counts 1 attempt"


@budget(load="fs")
@pytest.mark.parametrize("empty", ["clip_outputs", "clip_inputs", "head_inputs"])
def test_ml_open_bundle_raises_value_error_on_empty_model_io(tmp_path, monkeypatch, empty):
    """open_bundle turns IndexError from empty ONNX inputs/outputs into ValueError naming the bundle folder."""
    model_id = f"clip_open_empty_{empty}"
    folder = _make_bundle(tmp_path, model_id=model_id)

    class _EmptyClip(_FakeClipSession):
        def get_inputs(self) -> list[_FakeArg]:
            return [] if empty == "clip_inputs" else super().get_inputs()

        def get_outputs(self) -> list[_FakeArg]:
            return [] if empty == "clip_outputs" else super().get_outputs()

    class _EmptyHead(_FakeHeadSession):
        def get_inputs(self) -> list[_FakeArg]:
            return [] if empty == "head_inputs" else super().get_inputs()

    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _EmptyClip() if path.name == "clip.onnx" else _EmptyHead(0.5),
    )
    with pytest.raises(ValueError, match=model_id):
        ml_scorer.open_bundle(folder, model_id)
