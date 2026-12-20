"""Unit tests for local ML junk feature extraction, ONNX scorer, manifest validation, and embedding sync."""

import hashlib
import io
import json
import zipfile
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors
from PIL import Image, ImageDraw
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from manga_pipeline import chapter_checks, config, db, errors, incidents, process, status, strip, workflow
from manga_pipeline.junk import candidates, ml_embeddings, ml_features, ml_scorer, ocr, page_units, redecide, store
from manga_pipeline.stages import junk as junk_stage
from scripts import backfill_junk_embeddings
from scripts import train_junk_ml as tr

from tests import pages as fx
from tests.builders import add_chapter, add_series, chapter, present, site_cfg
from tests.test_junk_stage import KEYWORD_TEXT, Site, panels_cbz
from tests.test_train_junk_ml import quant_clip, ranged_images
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

    def run(self, output_names: Any, input_feed: Any) -> list[object]:  # onnxruntime's names: the trainer's protocol
        del output_names
        n = int(input_feed["pixel_values"].shape[0])
        vec = np.zeros((n, 4), dtype=np.float32)
        vec[:, 0] = 3.0
        vec[:, 1] = 4.0
        return [vec]


class _FakeHeadSession:
    def __init__(self, prob: float) -> None:
        self.prob = prob
        self.seen_shape: tuple[int, ...] = ()
        self.inputs: list[np.ndarray] = []

    def get_inputs(self) -> list[_FakeArg]:
        return [_FakeArg("input", (None, ml_features.HEAD_DIM))]

    def get_outputs(self) -> list[_FakeArg]:
        return [_FakeArg("label"), _FakeArg("probabilities")]

    def run(self, _outs: Any, feed: dict[str, np.ndarray]) -> list[object]:
        arr = feed["input"]
        self.seen_shape = arr.shape
        self.inputs.append(arr.copy())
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
    text = ml_features.TextModel({"ab": 0, " a": 1}, np.array([1.0, 1.5]), np.array([0.5, -0.5]), 0.1)  # not sorted
    tr.write_text_model(folder / "text.npz", text)
    manifest = {
        "model_id": model_id,
        "feature_version": ml_features.FEATURE_VERSION,
        "clip_file": "clip.onnx",
        "clip_sha256": "0" * 64 if bad_hash else hashlib.sha256(clip_bytes).hexdigest(),
        "head_file": "head.onnx",
        "head_sha256": hashlib.sha256(head_bytes).hexdigest(),
        "text_file": "text.npz",
        "text_sha256": hashlib.sha256((folder / "text.npz").read_bytes()).hexdigest(),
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
    ids = np.arange(1, n + 1, dtype=np.int64)
    return store.EmbeddingBank(matrix, np.zeros(n, dtype=np.int8), series, *store.series_codes(series), ids)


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
    assert tab.shape[0] + 1 + 7 + 7 + 1 == ml_features.HEAD_DIM, (
        "the head's input: tabular, linear probability, 7 kNN, 7 context, text score"
    )
    assert tab[25] == 1.0, "has_ocr_kw"
    assert tab[18] == 1.0, "where_tail"

    bank = store.EmbeddingBank(
        np.array([[1.0, 0.0], [0.9, 0.43589], [0.0, 1.0]], dtype=np.float32),
        np.array([1, 1, 0], dtype=np.int8),
        np.array(["Own", "Other", "Other2"], dtype=object),
        *store.series_codes(np.array(["Own", "Other", "Other2"], dtype=object)),
        np.array([10, 20, 30], dtype=np.int64),
    )
    emb = np.array([1.0, 0.0], dtype=np.float32)
    knn = ml_features.knn_features(emb, "Own", bank)
    assert len(knn) == 7
    assert pytest.approx(knn[0], abs=1e-4) == 0.9, "own series 1.0 match must be excluded"
    assert pytest.approx(knn[1], abs=1e-4) == 0.0
    assert knn[4] == 1.0, "1 other junk series >= 0.85"


@pytest.mark.parametrize(
    ("unit", "want"),
    [
        # gaps to the nearest removed range above (100 - 90) and below (150 - 130), 140 rows removed, 870 to the end
        (((100, 130), 1000, [(0, 90), (150, 200)], 2, ""), [10, 20, 140, 870, 100, 2, 0]),
        (((100, 130), 1000, [(120, 300)], 0, ""), [0, 0, 180, 870, 100, 0, 0]),  # an overlapping range: gaps 0
        (((100, 130), None, [], 1, ""), [-1, -1, 0, -1, 100, 1, 0]),  # no range, no height
        ((None, None, [], 3, "visit Site . com"), [-1, -1, 0, -1, -1, 3, 1]),  # a page unit; a spaced domain
        ((None, None, [], None, "Join our Ko-fi"), [-1, -1, 0, -1, -1, -1, 1]),  # no chapter count; a word
        ((None, None, [], 0, "the end"), [-1, -1, 0, -1, -1, 0, 0]),
    ],
)
@budget(load="pure")
def test_context_vector(unit, want):
    """unit: rows, height, removed, chapters, text."""
    got = ml_features.context_vector(*unit)
    expect = [v if i == 6 or v < 0 else np.log1p(v) for i, v in enumerate(want)]  # counts as log1p, -1 and the flag
    assert got.shape == (ml_features.CONTEXT_DIM,), "7 context features"
    assert np.allclose(got, expect), "gaps, removed rows, rows to the end and from the start, chapters, domain flag"


@budget(load="pure")
def test_text_score_is_scikit_learns_pipeline():
    docs = ["Read on FLAME.com", "translated by us", "Join our discord", "the end", "Ä B", "x y z"] * 5
    y = np.array([1, 1, 1, 0, 0, 0] * 5, dtype=np.int8)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True, lowercase=True)
    lr = LogisticRegression(alpha=0.5, max_iter=2000).fit(vec.fit_transform(docs), y)
    model = ml_features.TextModel(
        dict(vec.vocabulary_), vec.idf_, lr.coef_[0].astype(np.float64), float(lr.intercept_[0])
    )
    probe = [*docs[:6], "a", "qqqq wwww", "READ  on\tflame.COM again"]  # 1 letter, unknown n-grams, odd spacing
    want = lr.predict_proba(vec.transform(probe))[:, 1]
    got = [ml_features.text_score(t, model) for t in probe]
    assert np.allclose(got, want, atol=1e-12), "the same probability as scikit-learn's TF-IDF and regression"
    assert ml_features.text_score("qqqq", model) == pytest.approx(1 / (1 + np.exp(-model.intercept))), (
        "unknown n-grams only: the intercept alone, no divide by 0"
    )
    assert ml_features.text_score(" \n\t", model) == ml_features.NO_TEXT, "whitespace only: no text"
    assert ml_features.text_ngrams("a") == [" a", "a ", " a "], "a padded word shorter than 4: its 4-gram is not taken"


@budget(load="fs")
def test_the_text_model_file_is_checked_on_load(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _t: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.5),
    )
    folder = _make_bundle(tmp_path)
    loaded = ml_scorer.open_bundle(folder, "clip_test").text
    assert loaded.vocab == {"ab": 0, " a": 1}, "the bundle's text model, each n-gram at its own column"
    assert loaded.coef.tolist() == [0.5, -0.5], "with its coefficients in column order"

    manifest = json.loads((folder / ml_scorer.MANIFEST_NAME).read_text(encoding="utf-8"))
    del manifest["text_file"]
    (folder / ml_scorer.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="text_file"):
        ml_scorer.open_bundle(folder, "clip_test")

    folder = _make_bundle(tmp_path / "b")
    (folder / "text.npz").write_bytes(b"altered")
    with pytest.raises(ValueError, match=r"text file .* sha256"):
        ml_scorer.open_bundle(folder, "clip_test")

    bad = tmp_path / "bad.npz"
    with bad.open("wb") as f:
        np.savez(f, ngrams=np.array(["ab", "cd"]), idf=np.ones(2), coef=np.ones(3), intercept=np.zeros(1))
    with pytest.raises(ValueError, match="do not fit"):
        ml_scorer.read_text_model(bad)
    with bad.open("wb") as f:
        np.savez(f, ngrams=np.array(["ab"]), idf=np.array([np.nan]), coef=np.ones(1), intercept=np.zeros(1))
    with pytest.raises(ValueError, match="not finite"):
        ml_scorer.read_text_model(bad)
    with bad.open("wb") as f:
        np.save(f, np.ones(3))  # a lone .npy, which np.load also reads
    with pytest.raises(ValueError, match=r"not an \.npz"):
        ml_scorer.read_text_model(bad)
    bad.write_bytes(b"PK\x03\x04 broken")
    with pytest.raises(ValueError, match=r"not an \.npz|unreadable"):
        ml_scorer.read_text_model(bad)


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
    (tmp_path / "clip_bad" / "text.npz").rename(tmp_path / "text.npz")
    assert "text.npz" in str(ml_scorer.check_bundle(cfg_bad)), "a missing text model fails preflight"
    (tmp_path / "text.npz").rename(tmp_path / "clip_bad" / "text.npz")
    rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
    with pytest.raises(errors.Unreachable, match="sha256"):
        ml_scorer.embed_rgbs(cfg_bad, [rgb])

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
    inp = ml_scorer.ScoreInput(
        "block",
        "0000000000000000|1.0",
        "S",
        rgb,
        "tail",
        is_joined=False,
        text="",
        rows=None,
        height=None,
        removed=(),
        chapters=0,
    )
    res = ml_scorer.score(cfg_on, bank, idx, WORDS, inp)
    assert res.verdict == "junk"
    assert pytest.approx(res.prob, abs=1e-5) == 0.995
    assert head.seen_shape == (1, ml_features.HEAD_DIM)
    assert len(ml_scorer.embed_rgbs(cfg_on, [rgb])[0]) == 4 * 2  # 4 float16 values = 8 bytes


@budget(load="fs")
def test_embed_rgbs_independent_of_batch(tmp_path, monkeypatch):
    cfg: config.Config = {
        **config.load(),
        "paths": {**config.load()["paths"], "ml_models": str(tmp_path)},
        "junk": {**config.load()["junk"], "ml_model": "clip_quant"},
    }
    _make_bundle(tmp_path, model_id="clip_quant")
    quant_clip(tmp_path / "quant.onnx", 4)
    real = ort.InferenceSession(str(tmp_path / "quant.onnx"), providers=["CPUExecutionProvider"])
    monkeypatch.setattr(
        ml_scorer, "_cpu_session", lambda path, _t: real if path.name == "clip.onnx" else _FakeHeadSession(0.5)
    )
    dark, full = ranged_images()
    together = ml_scorer.embed_rgbs(cfg, [dark, full])
    alone = [ml_scorer.embed_rgbs(cfg, [dark])[0], ml_scorer.embed_rgbs(cfg, [full])[0]]
    assert together == alone, "an image's embedding does not depend on the images embedded with it"
    vec = ml_scorer.embed_one(ml_scorer.clip_run(real, "pixel_values", "image_embeds"), ml_scorer.prep_clip(dark))
    assert together[0] == vec.astype(np.float16).tobytes(), "embed_rgbs makes serving's embedding (embed_one)"


@budget()
def test_embed_one_refuses_a_batch():
    two = np.zeros((2, 3, 224, 224), dtype=np.float32)
    with pytest.raises(ValueError, match="1 image"):
        ml_scorer.embed_one(lambda x: x, two)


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
    sc_pages: Any = {"layout": "pages"}
    page: Any = {"kind": "page", "key": "p", "unit": {"page": 3}, "reason": "width"}
    half: Any = {"kind": "page", "key": "p", "unit": {"page": 3, "partner": 4}, "reason": "text"}
    assert junk_stage.ml_eligible(sc_pages, page, None) is True, "an unjoined page candidate is scored"
    assert junk_stage.ml_eligible(sc_pages, half, None) is False, "a page of a joined pair is never scored"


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
        ml_rows = site.rows(
            "SELECT d.decider, d.verdict, d.written_by, d.images, d.source, a.command"
            " FROM junk_decision d JOIN junk_act a ON a.id = d.written_by WHERE d.decider = 'ml'"
        )
        assert ml_rows, "ml decisions recorded"
        assert all(
            r[0] == "ml"
            and r[1] == "junk"
            and r[2] is not None
            and r[3]
            and r[4] == "clip_test"
            and "clip_test" in r[5]
            for r in ml_rows
        ), "ML Auto-JUNK records model_id in junk_decision.source and junk_act.command"
        assert any("junk ml:auto-junk" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    ("position", "removed"),
    [
        ({"where": "tail", "rows": [5000, 5400], "height": 9000}, [(1000, 1200), (6000, 6500), (5200, 5300)]),
        ({"page": 3, "where": "bottom", "box": [0, 10, 100, 50]}, []),  # a page unit: no rows
    ],
)
@budget(load="fs")
def test_the_drawn_context_is_what_training_reads_back(tmp_path, position, removed):
    """Train/serve parity of the context: the gate's inputs from a Drawn, against its info.json fields read back."""
    im = Image.new("RGB", (20, 10), "white")
    near: list[candidates.Removed] = [{"start": s, "end": e, "why": "cut"} for s, e in removed]
    pick: Any = {"kind": "block", "key": "k", "unit": {}, "reason": "r"}
    d = junk_stage.Drawn(pick, im, im, position, near, 4)
    served = ml_features.context_vector(**junk_stage.drawn_context(d), text="see x.com")
    folder = tmp_path / "u"
    folder.mkdir()
    im.save(folder / "unit.png")
    info = {"text": "see x.com", "chapters": d.chapters, "position": d.position, "removed": d.removed}  # as written
    (folder / "info.json").write_text(json.dumps(info), encoding="utf-8")
    c = tr.build_cache([db.row(id=1, images="u")], tmp_path, _FakeClipSession())
    one = np.array(["block"], dtype=object)
    no = np.zeros(1, bool)
    cp = tr.Corpus(c, one, one, one, np.zeros(1, dtype=np.int8), np.ones(1, bool), np.ones(1, bool), no, no)
    assert tr.context(cp)[0].tolist() == served.tolist(), "the 7 context inputs, served and read back, are equal"


@budget(load="pool", seconds=30)
def test_the_gates_inputs_are_what_training_reads_back_from_info_json(tmp_path, monkeypatch):
    """Train/serve parity: the gate's inputs are those the trainer builds from the unit's folder.

    Each scored unit's tabular, context and text inputs, against its written candidate folder (unit.png and
    info.json, read by prep_row into the cache).
    """
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    texts = iter([KEYWORD_TEXT])
    monkeypatch.setattr(ocr, "text", lambda _im, _device: next(texts, ""))
    site = Site(tmp_path, monkeypatch)
    bundle = _make_bundle(Path(site.cfg["paths"]["ml_models"]))
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 0)
    site.cfg["junk"]["ml_model"] = "clip_test"
    site.cfg["junk"]["ml_auto_junk"] = False  # shadow: the scored units stay candidates with their folders
    head = _FakeHeadSession(0.995)
    monkeypatch.setattr(
        ml_scorer, "_cpu_session", lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else head
    )
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, panels_cbz(["p1", "p2", "p3", "p4", "p5", "p6"]))
    site.parts()
    served = [v[0] for v in head.inputs if v.any()]  # the load's probe is all zeros
    assert served, "the gate scored units"

    root = Path(site.cfg["paths"]["candidates"])
    cands = site.rows("SELECT folder, kind, key, series_key FROM junk_candidate ORDER BY id")
    rows = [db.row(id=i, images=folder) for i, (folder, *_) in enumerate(cands, 1)]
    c = tr.build_cache(rows, root, _FakeClipSession())
    assert len(c.ids) == len(cands) == len(served), "every scored unit has its folder, read back"
    n = len(c.ids)
    cp = tr.Corpus(
        c,
        np.array([r[1] for r in cands], dtype=object),
        np.array([r[2] for r in cands], dtype=object),
        np.array([r[3] for r in cands], dtype=object),
        np.zeros(n, dtype=np.int8),
        np.ones(n, dtype=bool),
        np.ones(n, dtype=bool),
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=bool),
    )
    text_model = ml_scorer.read_text_model(bundle / "text.npz")
    tab = tr.tabular(cp, store.index_of([]), ocr.word_lists(site.cfg["junk"]))  # no decisions: an empty index
    trained = np.hstack([tab, tr.context(cp), tr.text_probs(text_model, c.text)[:, None]])
    learned = range(ml_features.TABULAR_DIM, ml_features.TABULAR_DIM + 1 + ml_features.KNN_DIM)  # probe and kNN
    from_info = [i for i in range(ml_features.HEAD_DIM) if i not in learned]
    assert sorted(map(tuple, trained.tolist())) == sorted(tuple(v[from_info].tolist()) for v in served), (
        "the tabular, context and text inputs the gate scored with are those training reads back"
    )
    tail = ml_features.HEAD_DIM - 1
    assert any(v[tail] > -1 for v in served), "a unit with text was scored"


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
    inp = ml_scorer.ScoreInput(
        "block",
        "0000000000000000|1.0",
        "S",
        rgb,
        "tail",
        is_joined=False,
        text="",
        rows=None,
        height=None,
        removed=(),
        chapters=0,
    )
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
        return junk_stage.Drawn(pick, im, im, {}, [], 0)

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
                (junk_stage.Drawn(junk_b, im, im, {}, [], 0), junk),
                (junk_stage.Drawn(audit_j, im, im, {}, [], 0), junk),
                (junk_stage.Drawn(near_j, im, im, {}, [], 0), junk),
                (junk_stage.Drawn(keep_b, im, im, {}, [], 0), ml_scorer.Score(0.5, None)),
                (junk_stage.Drawn(keep_gone, im, im, {}, [], 0), keep),
            ],
            [
                (junk_stage.Drawn(keep_b2, im, im, {}, [], 0), keep),
                (junk_stage.Drawn(audit_j2, im, im, {}, [], 0), junk),
                (junk_stage.Drawn(near_j2, im, im, {}, [], 0), keep),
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
    no_inputs: Any = type("Inputs", (), {"semantic": None})()
    monkeypatch.setattr(junk_stage, "decide_inputs", lambda *_a, **_kw: no_inputs)
    monkeypatch.setattr(junk_stage, "verdict", lambda *_: v2)
    monkeypatch.setattr(junk_stage.store, "Decisions", lambda *_: None)
    with closing(db.connect(cfg)) as conn:
        ctx: Any = type("Ctx", (), {"conn": conn, "cfg": cfg})()
        sc: Any = {"layout": "pages"}
        chapter: Any = {"id": 7}
        pages: Any = type("P", (), {"render": None})()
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
            lambda _ml, _v, c: ([(junk_stage.Drawn(hit, im, im, {}, [], 0), ml_scorer.Score(0.995, "junk"))], c),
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

    assert ml_scorer.embed_rgbs(cfg, []) == []
    with pytest.raises(ValueError, match="threads"):
        ml_scorer.embed_rgbs(cfg, [], threads=-1)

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
    inp = ml_scorer.ScoreInput(
        "block",
        "0000000000000000|1.0",
        "S",
        rgb,
        "tail",
        is_joined=False,
        text="",
        rows=None,
        height=None,
        removed=(),
        chapters=0,
    )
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
    """A NaN probability from head_probs raises ValueError so workflow records Failed, not Unreachable."""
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
    inp = ml_scorer.ScoreInput(
        "block",
        "0000000000000000|1.0",
        "S",
        rgb,
        "tail",
        is_joined=False,
        text="",
        rows=None,
        height=None,
        removed=(),
        chapters=0,
    )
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


def _unit_vec(x: float, y: float) -> np.ndarray:
    v = np.array([x, y, 0.0, 0.0], dtype=np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _make_semantic_bank(rows: list[tuple[int, str, int, np.ndarray]]) -> store.EmbeddingBank:
    if not rows:
        series = np.zeros(0, dtype=object)
        return store.EmbeddingBank(
            np.zeros((0, 0), dtype=np.float32),
            np.zeros(0, dtype=np.int8),
            series,
            *store.series_codes(series),
            np.zeros(0, dtype=np.int64),
        )
    matrix = np.vstack([r[3] for r in rows]).astype(np.float32)
    y = np.array([r[2] for r in rows], dtype=np.int8)
    series = np.array([r[1] for r in rows], dtype=object)
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    return store.EmbeddingBank(matrix, y, series, *store.series_codes(series), ids)


@budget(load="pure")
def test_encode_and_decode_embedding_round_trip_and_rejects_corrupt_inputs():
    """encode_embedding / decode_embedding round-trip L2-normalized float16 and fail fast on invalid inputs."""
    raw = _unit_vec(0.8, 0.6).astype(np.float16).tobytes()
    b64 = ml_scorer.encode_embedding(raw)
    got = ml_scorer.decode_embedding(b64)
    assert got.shape == (4,)
    assert pytest.approx(float(np.linalg.norm(got)), abs=1e-4) == 1.0
    assert pytest.approx(float(got[0]), abs=1e-3) == 0.8

    for bad in ("", "!!!not-base64!!!", "AA=="):
        with pytest.raises(ValueError, match="CLIP embedding"):
            ml_scorer.decode_embedding(bad)
    # Odd byte length (3 bytes)
    with pytest.raises(ValueError, match="byte length"):
        ml_scorer.decode_embedding("AAAA")
    # Zero vector
    zero_b64 = ml_scorer.encode_embedding(np.zeros(4, dtype=np.float16).tobytes())
    with pytest.raises(ValueError, match="zero norm"):
        ml_scorer.decode_embedding(zero_b64)
    # NaN vector
    nan_b64 = ml_scorer.encode_embedding(np.array([np.nan, 1.0, 0.0, 0.0], dtype=np.float16).tobytes())
    with pytest.raises(ValueError, match="non-finite"):
        ml_scorer.decode_embedding(nan_b64)


@budget(load="pure")
def test_semantic_match_other_own_cold_start_global_empty_and_page_linear():
    """semantic_match enforces margin, all_max_keep cold-start guard, global scope, empty bank, and page-only linear."""
    q = _unit_vec(1.0, 0.0)
    spec_zero = ml_scorer.SemanticSpec("clip_test", CLIP_SHA, np.zeros(4, dtype=np.float32), 0.0)

    # 1. Other-series hit (>= 0.85, margin >= 0.03) cites decision id & series (and 'global' for '')
    bank_other = _make_semantic_bank(
        [
            (49712, "", 1, _unit_vec(0.92, 0.3919)),  # global junk, sim = 0.92
            (49713, "OtherKeep", 0, _unit_vec(0.80, 0.60)),  # other keep, sim = 0.80 -> margin +0.12
        ]
    )
    hit = ml_scorer.semantic_match(q, "MySeries", "block", bank_other, spec_zero)
    assert hit is not None
    assert hit.cited == [49712]
    assert not hit.own_series
    assert "CLIP similarity to decision 49712 (global)" in hit.reasons[0]

    # 2. Below margin (< 0.03) does not trigger (thin-strip squashing guard)
    bank_squash = _make_semantic_bank(
        [
            (101, "OtherA", 1, _unit_vec(0.96, 0.28)),
            (102, "OtherB", 0, _unit_vec(0.95, 0.3122)),  # margin = 0.01 < 0.03
        ]
    )
    assert ml_scorer.semantic_match(q, "MySeries", "block", bank_squash, spec_zero) is None

    # 3. Own-series hit (>= 0.95, own_max_junk - all_max_keep >= 0.03) sets own_series=True
    bank_own = _make_semantic_bank(
        [
            (53054, "MySeries", 1, _unit_vec(0.97, 0.2431)),  # own junk, sim = 0.97
            (53055, "MySeries", 0, _unit_vec(0.85, 0.5268)),  # own keep, sim = 0.85
            (53056, "OtherSeries", 0, _unit_vec(0.92, 0.3919)),  # other keep, sim = 0.92 -> margin +0.05
        ]
    )
    own_hit = ml_scorer.semantic_match(q, "MySeries", "block", bank_own, spec_zero)
    assert own_hit is not None
    assert own_hit.own_series
    assert own_hit.cited == [53054]
    assert "CLIP similarity to own decision 53054" in own_hit.reasons[0]

    # 4. Cold-start (0 own keeps) + high other_max_keep blocks false positive (all_max_keep guard, e.g. file 41444)
    bank_cold = _make_semantic_bank(
        [
            (60001, "MySeries", 1, _unit_vec(0.952, 0.3061)),  # own junk 0.952
            (60002, "OtherKeep", 0, _unit_vec(0.968, 0.2510)),  # other keep 0.968 > own junk!
        ]
    )
    assert ml_scorer.semantic_match(q, "MySeries", "block", bank_cold, spec_zero) is None

    # 5. series_key == "" never treats global rows as own_series
    bank_global_only = _make_semantic_bank([(70001, "", 1, _unit_vec(0.99, 0.1411))])
    g_hit = ml_scorer.semantic_match(q, "", "block", bank_global_only, spec_zero)
    assert g_hit is not None
    assert not g_hit.own_series

    # 6. Page linear probe triggers on 'page' only, never on 'block', and works on empty (0, 0) bank
    empty_bank = _make_semantic_bank([])
    spec_high = ml_scorer.SemanticSpec("clip_v2", CLIP_SHA, np.array([4.0, 0.0, 0.0, 0.0], dtype=np.float32), 0.0)
    assert ml_scorer.semantic_match(q, "MySeries", "block", empty_bank, spec_high) is None
    page_hit = ml_scorer.semantic_match(q, "MySeries", "page", empty_bank, spec_high)
    assert page_hit is not None
    assert not page_hit.own_series
    assert page_hit.cited == []
    assert any("CLIP linear score" in r and "(clip_v2)" in r for r in page_hit.reasons)

    # 7. Wrong embedding dim raises ValueError
    with pytest.raises(ValueError, match="invalid CLIP embedding shape"):
        ml_scorer.semantic_match(np.array([1.0, 0.0], dtype=np.float32), "MySeries", "page", empty_bank, spec_zero)


@budget(load="db")
def test_make_semantic_lookup_is_manifest_only_and_lazy_until_first_call(tmp_path, monkeypatch):
    """make_semantic_lookup never loads ONNX and touches the bank (enforcing MIN_BANK) only on first lookup."""
    site = Site(tmp_path, monkeypatch)
    _make_bundle(Path(site.cfg["paths"]["ml_models"]), model_id="clip_lazy")
    site.cfg["junk"]["ml_model"] = "clip_lazy"

    def boom(*_args, **_kwargs):
        msg = "ONNX session must not be loaded by make_semantic_lookup"
        raise AssertionError(msg)

    monkeypatch.setattr(ml_scorer, "_load", boom)
    emb_b64 = ml_scorer.encode_embedding(_unit_vec(1.0, 0.0).astype(np.float16).tobytes())
    with closing(db.connect(site.cfg)) as conn:
        got = ml_scorer.make_semantic_lookup(site.cfg, conn, "MySeries")
        assert got is not None
        sha, lookup = got
        assert sha == CLIP_SHA
        # Bank is empty (< MIN_BANK), so the first actual lookup raises Unreachable("ml_model")
        with pytest.raises(errors.Unreachable, match="embedding bank"):
            lookup(emb_b64, "block")


def _seed_bank_row(
    site: Site,
    series_key: str,
    verdict: str,
    vec: np.ndarray,
    *,
    images_folder: str = "seed-folder-1",
) -> int:
    """Insert 1 active non-ML junk_decision and its CLIP embedding row; return decision id."""
    at = "2026-01-01T00:00:00+00:00"
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        cur = conn.execute(
            """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, source, images)
            VALUES (%s, 'block', 'aaaaaaaaaaaaaaaa|1.0', %s, 'claude', %s, 'seed', %s) RETURNING id""",
            (series_key, verdict, at, images_folder),
        )
        row = cur.fetchone()
        assert row is not None
        did = int(row[0])
        conn.execute(
            "INSERT INTO junk_decision_embedding (images, clip_sha256, embedding) VALUES (%s, %s, %s)",
            (images_folder, CLIP_SHA, vec.astype(np.float16).tobytes()),
        )
        return did


@budget(load="pool", seconds=30)
def test_semantic_clip_strip_candidate_never_auto_junks_and_records_cited(tmp_path, monkeypatch):
    """Semantic-only strip candidate cites bank decision in info.json and is held (never Auto-JUNK'd)."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device: "")  # 0 OCR keywords
    site = Site(tmp_path, monkeypatch)
    _make_bundle(Path(site.cfg["paths"]["ml_models"]))
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 1)
    site.cfg["junk"]["ml_model"] = "clip_test"
    site.cfg["junk"]["ml_auto_junk"] = True
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.995),
    )
    # _FakeClipSession emits unit vector (0.6, 0.8, 0, 0)
    did = _seed_bank_row(site, series_key="OtherSeries", verdict="junk", vec=_unit_vec(0.6, 0.8))
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, panels_cbz(["p1", "p2", "p3", "p4", "p5", "p6"]))
    site.parts()

    assert site.chapters() == [("junk", "waiting", "junk_decision")], "semantic-only pick is NEVER Auto-JUNK'd"
    assert site.rows("SELECT id FROM junk_decision WHERE decider = 'ml'") == []
    cands = site.rows("SELECT folder, reason FROM junk_candidate")
    assert cands, "semantic CLIP opened candidate(s)"
    assert all(f"CLIP similarity to decision {did} (OtherSeries)" in r[1] for r in cands)
    info_path = Path(site.cfg["paths"]["candidates"]) / cands[0][0] / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    assert did in info["cited"]
    preds = site.rows("SELECT DISTINCT verdict, outcome, model_id FROM junk_ml_prediction")
    assert preds == [("junk", "held", "clip_test")], "semantic-only junk prediction is logged as held for calibration"


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("own_series", [True, False], ids=["own-protected", "other-auto-keep"])
def test_semantic_clip_own_series_protected_from_auto_keep_while_other_series_fp_auto_keeps(
    tmp_path, monkeypatch, own_series
):
    """own_semantic hits are held from Auto-KEEP (other-series head); other-series semantic-only FPs still Auto-KEEP."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device: "")
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    site = Site(tmp_path, monkeypatch)
    _make_bundle(Path(site.cfg["paths"]["ml_models"]))
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 1)
    site.cfg["junk"]["ml_model"] = "clip_test"
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.01),
    )
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, panels_cbz(["p1", "p2", "p3", "p4", "p5", "p6"]))
    # Seed own-series vs other-series matching junk vector in bank (rules_key of 'Long' is 'Long')
    _seed_bank_row(
        site,
        series_key="Long" if own_series else "OtherSeries",
        verdict="junk",
        vec=_unit_vec(0.6, 0.8),
        images_folder=f"seed-{'own' if own_series else 'other'}",
    )
    site.parts()
    preds = site.rows("SELECT DISTINCT verdict, outcome FROM junk_ml_prediction")
    if own_series:
        assert site.chapters() == [("junk", "waiting", "junk_decision")], "own_semantic is protected from Auto-KEEP"
        assert preds == [("keep", "held")]
    else:
        assert site.chapters() == [("comicinfo", "ready", None)], "other-series semantic-only FP is Auto-KEEP'd"
        assert preds == [("keep", "acted")]


@budget(load="pool", seconds=30)
def test_semantic_clip_page_linear_probe_triggers_and_clean_chapters_skip_small_bank(tmp_path, monkeypatch):
    """Page linear probe triggers on unframed uncropped edge pages (never Auto-JUNK'd) and clean scans skip MIN_BANK."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device: "")
    site = Site(tmp_path, monkeypatch)
    folder = _make_bundle(Path(site.cfg["paths"]["ml_models"]), model_id="clip_page")
    # Make linear probe fire >= 0.95 on _FakeClipSession's (0.6, 0.8, 0, 0) vector: dot = 5*0.6 + 5*0.8 = 7.0
    mpath = folder / ml_scorer.MANIFEST_NAME
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["linear_weights"] = [5.0, 5.0, 0.0, 0.0]
    m["linear_bias"] = 0.0
    mpath.write_text(json.dumps(m), encoding="utf-8")
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 0)
    site.cfg["junk"]["ml_model"] = "clip_page"
    site.cfg["junk"]["ml_auto_junk"] = True
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.995),
    )
    site.world.kavita_series("Book", layout="pages")
    site.mangas["Book"] = site.world.manga("Book")
    # Build 6 same-size white-bordered unframed pages so size/text/frame/OCR triggers do NOT fire
    pages_data: list[tuple[str, bytes]] = []
    for i in range(6):
        im = Image.new("RGB", (600, 840), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        for k in range(5):
            y = 140 + k * 110 + (i * 11) % 30
            draw.rectangle((120 + (i * 17) % 60, y, 480 - (k * 13) % 50, y + 60), fill=(40 + k * 25, 50, 60))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        pages_data.append((f"{i + 1:03d}.png", buf.getvalue()))
    cbz_buf = io.BytesIO()
    with zipfile.ZipFile(cbz_buf, "w") as zf:
        for name, raw in pages_data:
            zf.writestr(name, raw)
    site.download("Book", 2, cbz_buf.getvalue())
    site.parts()

    assert site.chapters() == [("junk", "waiting", "junk_decision")], "linear probe opens candidate, never Auto-JUNKs"
    cands = site.rows("SELECT kind, reason FROM junk_candidate")
    assert cands
    assert all(k == "page" and "CLIP linear score" in r and "(clip_page)" in r for k, r in cands)
    assert site.rows("SELECT id FROM junk_decision WHERE decider = 'ml'") == []

    # Decide all open page candidates keep, restore MIN_BANK=1000 with empty bank: already-decided chapter still clears!
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        for (cid,) in conn.execute("SELECT id FROM junk_candidate").fetchall():
            row = conn.execute("SELECT series_key, kind, key FROM junk_candidate WHERE id = %s", (cid,)).fetchone()
            assert row is not None
            conn.execute(
                """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, source)
                VALUES (%s, %s, %s, 'keep', 'human', '2026-01-01T00:00:00+00:00', 't')""",
                (row[0], row[1], row[2]),
            )
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 1000)
    site.parts()
    assert site.chapters() == [("comicinfo", "ready", None)], "already-decided chapter never touches small bank"


@budget(load="pool", seconds=30)
def test_hybrid_ocr_plus_semantic_candidate_is_not_semantic_only_and_can_auto_junk(tmp_path, monkeypatch):
    """A hybrid OCR+semantic block has semantic_only=False and Auto-JUNKs, while pure semantic siblings stay held."""
    calls = 0

    def ocr_first(_im: Any, _device: str) -> str:
        nonlocal calls
        calls += 1
        return KEYWORD_TEXT if calls == 1 else ""

    monkeypatch.setattr(ocr, "text", ocr_first)
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    site = Site(tmp_path, monkeypatch)
    _make_bundle(Path(site.cfg["paths"]["ml_models"]))
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 1)
    site.cfg["junk"]["ml_model"] = "clip_test"
    site.cfg["junk"]["ml_auto_junk"] = True
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.995),
    )
    _seed_bank_row(site, series_key="OtherSeries", verdict="junk", vec=_unit_vec(0.6, 0.8), images_folder="seed-hyb")
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, panels_cbz(["p1", "p2", "p3", "p4", "p5", "p6"]))
    site.parts()
    assert site.rows("SELECT decider, source FROM junk_decision WHERE decider = 'ml'") == [("ml", "clip_test")], (
        "only the 1 hybrid OCR+semantic block Auto-JUNKs; semantic-only siblings remain held"
    )
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "remaining semantic-only blocks wait for Claude"
    outcomes = {o for (o,) in site.rows("SELECT outcome FROM junk_ml_prediction")}
    assert outcomes == {"acted", "held"}


@budget(load="db")
def test_process_work_broken_manifest_records_service_and_keeps_convert_and_open_copy(tmp_path, monkeypatch):
    """Broken ML manifest sets ctx.unreachable['junk'] == SERVICE while convert and open_copy waits still run."""
    cfg = site_cfg(tmp_path)
    cfg["junk"]["ml_model"] = "missing_bundle"
    called_stages: list[str] = []
    open_copy_checked: list[int] = []

    monkeypatch.setattr(process, "clean_scratch", lambda _cfg: None)
    monkeypatch.setattr(process, "clean_staging", lambda _ctx: None)
    monkeypatch.setattr(
        chapter_checks,
        "open_copy_over",
        lambda _ctx, ch: open_copy_checked.append(int(ch["id"])) or True,
    )
    monkeypatch.setattr(
        process,
        "STAGES",
        {
            "junk": lambda _ctx, _ch: called_stages.append("junk") or workflow.Done(),
            "convert": lambda _ctx, _ch: called_stages.append("convert") or workflow.Done(),
        },
    )
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        sid2 = add_series(conn, "S2")
        add_chapter(conn, sid, "c-junk-wait", "junk", status="waiting", waiting_on="junk_decision", number=1)
        oc_id = add_chapter(conn, sid, "c-open-copy", "junk", status="waiting", waiting_on="open_copy", number=2)
        add_chapter(conn, sid2, "c-convert", "convert", number=1)
        ctx = workflow.context(cfg, conn, "process")
        process.work(ctx)
        assert ctx.unreachable == {"junk": ml_scorer.SERVICE}, "stores e.service (not str(e)) for status reporting"
        assert open_copy_checked == [oc_id], "open_copy wait pass still runs when junk is unreachable"
        assert called_stages == ["convert"], "convert drains while junk is skipped"


@budget(load="db")
def test_junk_decision_over_wakes_waiting_chapter_missing_clip_sha(tmp_path):
    """A waiting chapter whose stored scan predates clip_sha wakes up on the next wait pass to rescan."""
    base = site_cfg(tmp_path)
    models_dir = tmp_path / "ml-models"
    _make_bundle(models_dir, model_id="clip_wait")
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(models_dir)},
        "junk": {**base["junk"], "ml_model": "clip_wait"},
    }
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        cid = add_chapter(
            conn, sid, "c1", "junk", status="waiting", waiting_on="junk_decision", content_digest="d1", number=1
        )
        with db.transaction(conn):
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'computed')", (sid,)
            )
            conn.execute(
                """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at, candidates)
                VALUES (%s, %s, 'd1', %s, '2026-01-01T00:00:00+00:00', '[]')""",
                (
                    cid,
                    sid,
                    (
                        '{"marks": [], "badge_keys": [], "badges": [], "layout": "pages", "split": false, "halves": [],'
                        ' "edge_ocr": {}}'
                    ),
                ),
            )
        ctx = workflow.context(cfg, conn, "process")
        ch = chapter(conn, cid)
        assert junk_stage.junk_decision_over(ctx, ch) is True, "scan missing clip_sha is stale -> wakes to rescan"


def _plain_page(seed: int, height: int = 852) -> Image.Image:
    """Return an unframed white page of grey bars: no frame, so its edge unit is a `page` the gate scores."""
    im = Image.new("RGB", (600, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    for k in range((height - 200) // 110):
        y = 100 + k * 110 + (seed * 11) % 30
        draw.rectangle((120 + (seed * 17) % 60, y, 480 - (k * 13) % 50, y + 60), fill=(40 + k * 25, 50, 60 + seed))
    return im


@budget(load="pool", seconds=60)
@pytest.mark.parametrize("auto_junk", [True, False])
def test_ml_never_auto_junks_a_page_that_holds_a_band(tmp_path, monkeypatch, auto_junk):
    monkeypatch.setattr(ocr, "text", lambda _im, _device: KEYWORD_TEXT)
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    site = Site(tmp_path, monkeypatch)
    _make_bundle(Path(site.cfg["paths"]["ml_models"]))
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 0)
    site.cfg["junk"]["ml_model"] = "clip_test"
    site.cfg["junk"]["ml_auto_junk"] = auto_junk
    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else _FakeHeadSession(0.995),
    )
    site.world.kavita_series("Book", layout="pages")
    site.mangas["Book"] = site.world.manga("Book")
    banded = fx.stack(fx.warning_banner(), (40, 600), _plain_page(0, 840))
    band = present(page_units.find_band(banded, 852 / 600, "top"))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute(  # the card is known junk for the series, as ThunderScans' card was for series 916
            """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, source)
            VALUES ('Book', 'band', %s, 'junk', 'human', '2026-01-01T00:00:00+00:00', 't')""",
            (band["sig"],),
        )
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for n in range(8):
            z.writestr(f"{n + 1:03}.png", fx.png(banded if n == 0 else _plain_page(n)))
    site.download("Book", 2, data.getvalue())
    site.parts()
    held = site.rows("SELECT key FROM junk_ml_prediction WHERE kind = 'page' AND outcome = 'held'")
    outcome = "acted" if auto_junk else "shadow"
    acted = site.rows("SELECT key FROM junk_ml_prediction WHERE kind = 'page' AND outcome = %s", outcome)
    ml_pages = {k for (k,) in site.rows("SELECT key FROM junk_decision WHERE decider = 'ml' AND kind = 'page'")}
    assert len(held) == 1, "the page holding a band is scored junk but held: its band may sit beside story"
    assert held[0][0] not in ml_pages, "no ml decision drops the banded page whole"
    assert held[0] in site.rows("SELECT key FROM junk_candidate WHERE kind = 'page'"), "Claude gets the banded page"
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the chapter waits for Claude, page 0 undropped"
    assert acted, "a page with no band is still Auto-JUNKed, or logged shadow while Auto-JUNK is off"
    assert {k for (k,) in acted} <= ml_pages if auto_junk else not ml_pages, "each acted page has its ml decision"
