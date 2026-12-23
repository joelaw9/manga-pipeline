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

from manga_pipeline import chapter_checks, config, db, errors, images, incidents, process, status, workflow
from manga_pipeline.junk import (
    candidates,
    decision_store,
    ml_embeddings,
    ml_features,
    ml_scorer,
    ocr,
    question_store,
    scan_store,
    segment,
    store,
)
from manga_pipeline.stages import junk as junk_stage
from scripts import backfill_junk_embeddings
from scripts import train_junk_ml as tr

from tests import pages as fx
from tests.builders import add_chapter, add_series, chapter, present, site_cfg
from tests.test_junk_stage import KEYWORD_TEXT, Site, noise, panels_cbz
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


def _bank(n: int = ml_scorer.MIN_BANK) -> decision_store.EmbeddingBank:
    """Return a bank of n rows of other series (scoring needs MIN_BANK)."""
    matrix = np.tile(np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32), (n, 1))
    series = np.array(["Other"] * n, dtype=object)
    ids = np.arange(1, n + 1, dtype=np.int64)
    return decision_store.EmbeddingBank(
        matrix, np.zeros(n, dtype=np.int8), series, *decision_store.series_codes(series), ids
    )


@budget(load="pure")
def test_ml_features_shapes_and_knn_excludes_own_series():
    rgb = np.full((100, 200, 3), 240, dtype=np.uint8)
    rgb[20:40, 50:150] = 20
    tab = ml_features.tabular_vector(
        ml_features.TabularInput(
            "block",
            ml_features.pixels(rgb),
            "last",
            None,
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
    assert (tab[17], tab[18], tab[19]) == (0.0, 1.0, 0.0), "last -> is_last_or_bottom only"

    tab_pe = ml_features.tabular_vector(
        ml_features.TabularInput(
            "page_end", ml_features.pixels(rgb), "body", "top", text="", phash=(64.0, 64.0, 0.0, 0.0)
        ),
        WORDS,
    )
    assert (tab_pe[17], tab_pe[18], tab_pe[19]) == (1.0, 0.0, 0.0), "page_end='top' sets is_first_or_top"
    tab_body = ml_features.tabular_vector(
        ml_features.TabularInput("leaf", ml_features.pixels(rgb), "body", None, text="", phash=(64.0, 64.0, 0.0, 0.0)),
        WORDS,
    )
    assert (tab_body[17], tab_body[18], tab_body[19]) == (0.0, 0.0, 1.0), "body with no page_end sets is_body"
    tab_unknown = ml_features.tabular_vector(
        ml_features.TabularInput("probe", ml_features.pixels(rgb), "body", None, text="", phash=(64.0, 64.0, 0.0, 0.0)),
        WORDS,
    )
    assert tab_unknown[0] == -1.0, "unknown/legacy unit_kind maps to -1 without KeyError"

    bank = decision_store.EmbeddingBank(
        np.array([[1.0, 0.0], [0.9, 0.43589], [0.0, 1.0]], dtype=np.float32),
        np.array([1, 1, 0], dtype=np.int8),
        np.array(["Own", "Other", "Other2"], dtype=object),
        *decision_store.series_codes(np.array(["Own", "Other", "Other2"], dtype=object)),
        np.array([10, 20, 30], dtype=np.int64),
    )
    emb = np.array([1.0, 0.0], dtype=np.float32)
    knn = ml_features.knn_features(emb, "Own", bank)
    assert len(knn) == 7
    assert pytest.approx(knn[0], abs=1e-4) == 0.9, "own series 1.0 match must be excluded"
    assert pytest.approx(knn[1], abs=1e-4) == 0.0
    assert knn[4] == 1.0, "1 other junk series >= 0.85"


@budget(load="pure")
def test_phash_features_skips_contains_junk():
    sig = "c1d84387cf25a7a5|1.0"
    cj = decision_store.DecisionRow(
        id=1,
        series_key="Other",
        nature="contains junk",
        determiner="claude",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by=None,
        resolves=None,
        images=None,
        decided_at="2026-12-10T00:00:00Z",
        written_by=None,
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=None,
    )
    idx_cj = decision_store.index_of([cj], [(1, "signature", sig, None)])
    assert ml_features.phash_features(sig, "Own", idx_cj) == (64.0, 64.0, 0.0, 0.0), (
        "'contains junk' must be skipped (never lumped into 'content')"
    )
    idx_content = decision_store.index_of([cj._replace(nature="content")], [(1, "signature", sig, None)])
    assert ml_features.phash_features(sig, "Own", idx_content) == (64.0, 0.0, 0.0, 1.0)
    idx_junk = decision_store.index_of([cj._replace(nature="junk")], [(1, "signature", sig, None)])
    assert ml_features.phash_features(sig, "Own", idx_junk) == (0.0, 64.0, 1.0, 0.0)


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
    idx = decision_store.index_of([], [])
    inp = ml_scorer.ScoreInput(
        "block",
        "0000000000000000|1.0",
        "S",
        rgb,
        "last",
        None,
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
def test_score_reuses_precomputed_emb_without_running_clip(tmp_path, monkeypatch):
    cfg: config.Config = {
        **config.load(),
        "paths": {**config.load()["paths"], "ml_models": str(tmp_path)},
        "junk": {**config.load()["junk"], "ml_model": "clip_precomp"},
    }
    _make_bundle(tmp_path, model_id="clip_precomp")
    clip_calls = 0

    class _CountingClip(_FakeClipSession):
        def run(self, output_names: Any, input_feed: Any) -> list[object]:
            nonlocal clip_calls
            clip_calls += 1
            return super().run(output_names, input_feed)

    monkeypatch.setattr(
        ml_scorer,
        "_cpu_session",
        lambda path, _threads: _CountingClip() if path.name == "clip.onnx" else _FakeHeadSession(0.25),
    )
    rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
    vec = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)
    inp = ml_scorer.ScoreInput(
        "leaf",
        "0000000000000000|1.0",
        "S",
        rgb,
        "last",
        None,
        text="",
        rows=None,
        height=None,
        removed=(),
        chapters=1,
        emb=vec,
    )
    res = ml_scorer.score(cfg, _bank(), decision_store.index_of([], []), WORDS, inp)
    assert clip_calls == 1, "only open_bundle's smoke check ran CLIP; score() reused inp.emb"
    assert pytest.approx(res.prob, abs=1e-5) == 0.25
    with pytest.raises(ValueError, match="precomputed CLIP embedding"):
        ml_scorer.score(
            cfg,
            _bank(),
            decision_store.index_of([], []),
            WORDS,
            inp._replace(emb=np.array([1.0, 0.0], dtype=np.float32)),
        )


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
    decided_dir = Path(cfg["paths"]["candidates"]) / question_store.DECIDED
    for name in ("img-1", "img-dual", "img-ml", "img-notrain", "img-contains"):
        (decided_dir / name).mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), "white").save(decided_dir / name / "unit.png")

    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            for w in (
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="claude",
                    decided_at="2026-12-10T00:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", "c1d84387cf25a7a5|1.0"),),
                    images="img-1",
                ),
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="content",
                    determiner="claude",
                    decided_at="2026-12-10T00:00:00+00:00",
                    keys=(
                        decision_store.KeySpec("signature", "1122334455667788|1.0"),
                        decision_store.KeySpec("wording", "dual key sample wording", 120),
                    ),
                    images="img-dual",
                ),
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner=decision_store.ML,
                    decided_at="2026-12-10T00:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", "a1b2c3d4e5f60718|1.0"),),
                    images="img-ml",
                ),
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="claude",
                    decided_at="2026-12-10T00:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", "2233445566778899|1.0"),),
                    tags=(decision_store.NO_TRAIN,),
                    images="img-notrain",
                ),
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="contains junk",
                    determiner="claude",
                    decided_at="2026-12-10T00:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", "33445566778899aa|1.0"),),
                    images="img-contains",
                ),
            ):
                decision_store.upsert(conn, w)
        assert ml_embeddings.missing_images(conn, CLIP_SHA) == ["img-1", "img-dual"]
        assert ml_embeddings.count_missing(conn, CLIP_SHA) == 2
        assert ml_embeddings.decisions_since(conn, "2026-12-09T00:00:00+00:00") == 2
        assert ml_embeddings.sync_missing(cfg, conn) == 2, "embeds active non-ML content/junk signatures only"
        assert ml_embeddings.sync_missing(cfg, conn) == 0, "idempotent on second run"
        bank = decision_store.embeddings(conn, CLIP_SHA)
        assert bank.matrix.shape == (2, 4)
        assert sorted(bank.y.tolist()) == [0, 1], "1 content (0) and 1 junk (1) row; dual-key counted once"


@pytest.mark.parametrize(
    ("unit_kind", "norm_height", "want"),
    [
        ("block", 200, True),
        ("block", 1, True),
        ("block", 0, False),
        ("block", ml_features.MAX_BLOCK_PX, True),
        ("block", ml_features.MAX_BLOCK_PX + 1, False),
        ("block", None, False),
        ("leaf", None, True),
        ("page_end", None, True),
        ("probe", 200, False),
        ("spot", None, False),
    ],
)
@budget(load="pure")
def test_scorable_is_the_gates_rule(unit_kind, norm_height, want):
    assert ml_features.scorable(unit_kind, norm_height) is want, "D6.1 v3 ML scoring eligibility"
    assert ml_features.ml_unit_kind("block", "top") == "page_end"
    assert ml_features.ml_unit_kind("block", None) == "block"
    assert ml_features.ml_unit_kind("leaf", None) == "leaf"


@pytest.mark.parametrize(
    ("unit_kind", "norm_height", "want"),
    [
        ("block", 0, False),
        ("block", 1, True),
        ("block", ml_features.MAX_BLOCK_AUTO_JUNK_PX, True),
        ("block", ml_features.MAX_BLOCK_AUTO_JUNK_PX + 1, False),
        ("block", ml_features.MAX_BLOCK_PX, False),
        ("block", None, False),
        ("leaf", 2000, True),
        ("leaf", None, True),
        ("page_end", 1200, True),
        ("page_end", None, True),
        ("probe", 200, False),
    ],
)
@budget(load="pure")
def test_auto_junk_eligible_caps_blocks_at_800px(unit_kind, norm_height, want):
    assert ml_features.auto_junk_eligible(unit_kind, norm_height) is want, "D6.1 Option 1a Auto-JUNK eligibility"


def _short_panels_cbz(panels: list[str]) -> bytes:
    """Return 3 strip pages (600x1200) whose 400 px panels normalize to 667 px (<= 800 px)."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for n in range(3):
            im = Image.new("RGB", (600, 1200), "white")
            for k, top in enumerate((100, 700)):
                im.paste(Image.open(io.BytesIO(noise(panels[2 * n + k], (520, 400)))), (40, top))
            out = io.BytesIO()
            im.save(out, "PNG")
            z.writestr(f"{n + 1:03}.png", out.getvalue())
    return data.getvalue()


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("mode", ["auto-keep", "shadow-junk", "auto-junk", "audit-keep", "audit-junk"])
def test_ml_gate_end_to_end_in_junk_stage(tmp_path, monkeypatch, caplog, mode):
    calls = 0
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: mode.startswith("audit"))

    def ocr_last(ims: Any, _device: str, _workers: int) -> list[str]:
        nonlocal calls
        out: list[str] = []
        for _ in ims:
            calls += 1
            out.append(KEYWORD_TEXT if calls == 1 else "")
        return out

    monkeypatch.setattr(ocr, "texts", ocr_last)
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
    site.download("Long", 2, _short_panels_cbz(["p1", "p2", "p3", "p4", "p5", "p6"]))
    caplog.set_level("INFO", logger="manga_pipeline.junk.determine")
    site.parts()
    preds = site.rows("SELECT DISTINCT nature, outcome, model_id FROM ml_prediction")
    want = {
        "auto-keep": ("content", "acted"),
        "shadow-junk": ("junk", "shadow"),
        "auto-junk": ("junk", "acted"),
        "audit-keep": ("content", "audit"),
        "audit-junk": ("junk", "audit"),
    }[mode]
    assert preds == [(*want, "clip_test")], "every scored unit is stored with the outcome of what ML did with it"

    if mode in ("audit-keep", "audit-junk"):
        assert site.chapters() == [("junk", "waiting", "junk_decision")], "an audited unit stays a question"
        assert site.rows("SELECT id FROM decision WHERE determiner = 'ml'") == []
        assert any(f"junk ml:{mode}" in r.message for r in caplog.records)
    elif mode == "auto-keep":
        assert site.chapters() == [("comicinfo", "ready", None)], "Auto-KEEP clears junk and convert without Claude"
        assert site.rows("SELECT id FROM question WHERE closed_at IS NULL") == []
        assert site.rows("SELECT id FROM decision") == []
        assert any("junk ml:auto-keep" in r.message for r in caplog.records)
    elif mode == "shadow-junk":
        assert site.chapters() == [("junk", "waiting", "junk_decision")], "shadow mode leaves questions for Claude"
        assert site.rows("SELECT id FROM decision WHERE determiner = 'ml'") == []
        assert any("junk ml:shadow-junk" in r.message for r in caplog.records)
    else:
        assert site.chapters() == [("comicinfo", "ready", None)], "Active Auto-JUNK removes junk and clears process"
        ml_rows = site.rows(
            "SELECT d.id, d.determiner, d.nature, d.written_by, d.images, d.command, a.command"
            " FROM decision d JOIN act a ON a.id = d.written_by WHERE d.determiner = 'ml'"
        )
        assert ml_rows, "ml decisions recorded"
        assert all(
            r[1] == "ml"
            and r[2] == "junk"
            and r[3] is not None
            and r[4]
            and r[5] == "clip_test"
            and "clip_test" in r[6]
            for r in ml_rows
        ), "ML Auto-JUNK records model_id in decision.command and act.command"
        decided_root = Path(site.cfg["paths"]["candidates"]) / question_store.DECIDED
        assert all((decided_root / r[4] / "unit.png").is_file() for r in ml_rows)
        # D6.6: ML Auto-JUNK writes signature key(s) only (no wording key).
        for did, *_ in ml_rows:
            kinds = {k for (k,) in site.rows("SELECT key_kind FROM decision_key WHERE decision_id = %s", did)}
            assert kinds == {"signature"}, "D6.6: ML Auto-JUNK writes signature keys only"
        # Dossier persists real positive decision ids (never negative placeholders).
        neg = site.rows("SELECT count(*) FROM judged_unit WHERE decision_id < 0")
        assert neg == [(0,)]
        assert any("junk ml:auto-junk" in r.message for r in caplog.records)


@budget(load="pool", seconds=30)
def test_the_gates_inputs_are_what_training_reads_back_from_info_json(tmp_path, monkeypatch):
    """Train/serve parity: the gate's inputs are those the trainer builds from the unit's folder.

    Each scored unit's tabular, context and text inputs, against its written question folder (unit.png and
    info.json, read by prep_row into the cache).
    """
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    texts = iter([KEYWORD_TEXT])
    monkeypatch.setattr(ocr, "texts", lambda ims, _device, _workers: [next(texts, "") for _ in ims])
    site = Site(tmp_path, monkeypatch)
    bundle = _make_bundle(Path(site.cfg["paths"]["ml_models"]))
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 0)
    site.cfg["junk"]["ml_model"] = "clip_test"
    site.cfg["junk"]["ml_auto_junk"] = False  # shadow: the scored units stay questions with their folders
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
    qs = site.rows("SELECT folder, meta::jsonb->>'unit_kind', key_value, series_key FROM question ORDER BY id")
    rows = [db.row(id=i, images=folder) for i, (folder, *_) in enumerate(qs, 1)]
    c = tr.build_cache(rows, root, _FakeClipSession())
    assert len(c.ids) == len(qs) == len(served), "every scored unit has its folder, read back"
    n = len(c.ids)
    cp = tr.Corpus(
        c,
        np.array([r[1] for r in qs], dtype=object),
        np.array([r[2] for r in qs], dtype=object),
        np.array([r[3] for r in qs], dtype=object),
        np.zeros(n, dtype=np.int8),
        np.ones(n, dtype=bool),
        np.ones(n, dtype=bool),
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=bool),
        np.ones(n, dtype=bool),
    )
    text_model = ml_scorer.read_text_model(bundle / "text.npz")
    tab = tr.tabular(cp, decision_store.index_of([], []), ocr.word_lists(site.cfg["junk"]))  # empty index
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
        "last",
        None,
        text="",
        rows=None,
        height=None,
        removed=(),
        chapters=0,
    )
    with pytest.raises(errors.Unreachable, match="embedding bank"):
        ml_scorer.score(cfg, _bank(ml_scorer.MIN_BANK - 1), decision_store.index_of([], []), WORDS, inp)
    assert ml_scorer.score(cfg, _bank(), decision_store.index_of([], []), WORDS, inp).verdict is None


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
    decided = Path(base["paths"]["candidates"]) / question_store.DECIDED / "img-1"
    decided.mkdir(parents=True)
    Image.new("RGB", (32, 32), "white").save(decided / "unit.png")
    with closing(db.connect(base)) as conn:
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="claude",
                    decided_at="2026-12-10T00:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", "c1d84387cf25a7a5|1.0"),),
                    images="img-1",
                ),
            )
        assert ml_embeddings.sync_missing(cfgs[0], conn) == 1
        assert ml_embeddings.sync_missing(cfgs[1], conn) == 0, "the retrained head reads the bank v1 embedded"
        assert decision_store.embeddings(conn, ml_scorer.clip_sha256(cfgs[1])).matrix.shape == (1, 4)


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
    decided_dir = Path(cfg["paths"]["candidates"]) / question_store.DECIDED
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
            for i in (1, 2, 3):
                decision_store.upsert(
                    conn,
                    decision_store.DecisionWrite(
                        series_key="S",
                        nature="junk",
                        determiner="claude",
                        decided_at="2026-12-10T00:00:00+00:00",
                        keys=(decision_store.KeySpec("signature", f"c1d84387cf25a7a{i}|1.0"),),
                        images=f"b-{i}",
                    ),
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
        assert decision_store.embeddings(conn, CLIP_SHA).matrix.shape == (3, 4)


@budget(load="db")
def test_status_reports_ml_model_freshness_and_missing_embeddings(tmp_path):
    base = site_cfg(tmp_path)
    cfg_off: config.Config = {**base, "junk": {**base["junk"], "ml_model": ""}}
    with closing(db.connect(cfg_off)) as conn, db.transaction(conn):
        for w in (
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="claude",
                decided_at="2026-12-09T00:00:00+00:00",
                keys=(decision_store.KeySpec("signature", "c1d84387cf25a7a5|1.0"),),
                images="old-1",
            ),
            decision_store.DecisionWrite(
                series_key="S",
                nature="content",
                determiner="claude",
                decided_at="2026-12-11T12:00:00+00:00",
                keys=(decision_store.KeySpec("signature", "a1b2c3d4e5f60718|1.0"),),
                images="new-1",
            ),
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner=decision_store.ML,
                decided_at="2026-12-11T13:00:00+00:00",
                keys=(decision_store.KeySpec("signature", "1122334455667788|1.0"),),
                images="ml-1",
            ),
        ):
            decision_store.upsert(conn, w)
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
            "INSERT INTO embedding (images, model_sha, embedding) VALUES (%s, %s, %s)",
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

    def write(
        key: str, nature: str, determiner: str = "claude", decided_at: str = after
    ) -> decision_store.DecisionWrite:
        return decision_store.DecisionWrite(
            series_key="S",
            nature=nature,
            determiner=determiner,
            decided_at=decided_at,
            keys=(decision_store.KeySpec("signature", key),),
        )

    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        for w in (
            write(keys[0], "content"),  # agrees
            write(keys[1], "content"),  # agrees
            write(keys[2], "junk"),  # disagrees
            write(keys[4], "junk", decision_store.ML),  # an ml decision is no reviewer's verdict
            write(keys[5], "junk"),  # agrees with the audit junk
            write(keys[7], "junk"),  # would disagree with the acted content, were acted rows judged
            write(keys[8], "content"),  # disagrees with the shadow junk
            write(keys[9], "junk", decided_at="2026-12-11T09:00:00+00:00"),  # decided before prediction: undecided
        ):
            decision_store.upsert(conn, w)
        ret = decision_store.upsert(conn, write(keys[6], "content"))
        assert ret.decision_id is not None
        act = decision_store.new_act(conn, "undo", after)
        decision_store.retire(conn, [ret.decision_id], act)
        rows = [
            ml_scorer.PredictionRow("S", "signature", keys[0], "clip_a", 0.5, "content", "audit", 1, before),
            ml_scorer.PredictionRow("S", "signature", keys[1], "clip_a", 0.5, "content", "audit", 1, before),
            ml_scorer.PredictionRow("S", "signature", keys[2], "clip_a", 0.5, "content", "audit", 1, before),
            ml_scorer.PredictionRow(
                "S", "signature", keys[3], "clip_a", 0.5, "content", "audit", 1, before
            ),  # undecided
            ml_scorer.PredictionRow("S", "signature", keys[4], "clip_a", 0.5, "content", "audit", 1, before),  # ml only
            ml_scorer.PredictionRow("S", "signature", keys[6], "clip_a", 0.5, "content", "audit", 1, before),  # retired
            ml_scorer.PredictionRow("S", "signature", keys[0], "clip_b", 0.5, "content", "audit", 1, before),  # other
            ml_scorer.PredictionRow("S", "signature", keys[8], "clip_a", 0.5, "junk", "shadow", 1, before),
            ml_scorer.PredictionRow("S", "signature", keys[9], "clip_a", 0.5, "junk", "shadow", 1, before),  # older
            ml_scorer.PredictionRow("S", "signature", keys[5], "clip_a", 0.5, "junk", "audit", 1, before),
            ml_scorer.PredictionRow("S", "signature", keys[7], "clip_a", 0.5, "content", "acted", 1, before),  # acted
        ]
        ml_scorer.record_predictions(conn, rows)
    lines = status.run(cfg)
    section = lines[lines.index("ML junk model:") + 2 : lines.index("ML junk model:") + 5]
    assert section == [
        "  audit content: 2/3 agreed (signature 2/3), 3 undecided, precision 0.33-0.67, 95% lower bound 0.21",
        "  audit junk: 1/1 agreed (signature 1/1), 0 undecided, precision 1.00-1.00, 95% lower bound 0.21",
        "  shadow junk: 0/1 agreed (signature 0/1), 1 undecided, precision 0.00-0.00, 95% lower bound 0.00",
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
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="claude",
                    decided_at="2026-12-11T00:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", "c1d84387cf25a7a5|1.0"),),
                    images="w-1",
                ),
            )
        assert incidents.queue_ml_retrain(cfg, conn) == [], "below threshold"
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="content",
                    determiner="claude",
                    decided_at="2026-12-11T01:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", "a1b2c3d4e5f60718|1.0"),),
                    images="w-2",
                ),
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
        "last",
        None,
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
            ml_scorer.score(cfg, _bank(), decision_store.index_of([], []), WORDS, inp)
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
        "last",
        None,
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
            ml_scorer.score(cfg, _bank(), decision_store.index_of([], []), WORDS, inp)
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

    # 6. Leaf linear probe triggers on 'leaf' only, never on 'block', and works on empty (0, 0) bank
    empty_bank = _make_semantic_bank([])
    spec_high = ml_scorer.SemanticSpec("clip_v2", CLIP_SHA, np.array([4.0, 0.0, 0.0, 0.0], dtype=np.float32), 0.0)
    assert ml_scorer.semantic_match(q, "MySeries", "block", empty_bank, spec_high) is None
    page_hit = ml_scorer.semantic_match(q, "MySeries", "leaf", empty_bank, spec_high)
    assert page_hit is not None
    assert not page_hit.own_series
    assert page_hit.cited == []
    assert any("CLIP linear score" in r and "(clip_v2)" in r for r in page_hit.reasons)

    # 7. Wrong embedding dim raises ValueError
    with pytest.raises(ValueError, match="invalid CLIP embedding shape"):
        ml_scorer.semantic_match(np.array([1.0, 0.0], dtype=np.float32), "MySeries", "leaf", empty_bank, spec_zero)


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
    nature: str,
    vec: np.ndarray,
    *,
    images_folder: str = "seed-folder-1",
) -> int:
    """Insert 1 active non-ML `decision` + `decision_key` + `embedding` row; return decision id."""
    at = "2026-01-01T00:00:00+00:00"
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature=nature,
                determiner="claude",
                decided_at=at,
                keys=(decision_store.KeySpec("signature", "aaaaaaaaaaaaaaaa|1.0"),),
                command="seed",
                images=images_folder,
            ),
        )
        assert res.decision_id is not None
        conn.execute(
            "INSERT INTO embedding (images, model_sha, embedding) VALUES (%s, %s, %s)",
            (images_folder, CLIP_SHA, vec.astype(np.float16).tobytes()),
        )
        return res.decision_id


@budget(load="pool", seconds=30)
def test_semantic_clip_strip_candidate_never_auto_junks_and_records_cited(tmp_path, monkeypatch):
    """Semantic-only strip candidate cites bank decision in info.json and is held (never Auto-JUNK'd)."""
    monkeypatch.setattr(ocr, "texts", lambda ims, _device, _workers: ["" for _ in ims])  # 0 OCR keywords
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
    did = _seed_bank_row(site, series_key="OtherSeries", nature="junk", vec=_unit_vec(0.6, 0.8))
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, panels_cbz(["p1", "p2", "p3", "p4", "p5", "p6"]))
    site.parts()

    assert site.chapters() == [("junk", "waiting", "junk_decision")], "semantic-only pick is NEVER Auto-JUNK'd"
    assert site.rows("SELECT id FROM decision WHERE determiner = 'ml'") == []
    qs = site.rows("SELECT folder, reasons FROM question WHERE closed_at IS NULL")
    assert qs, "semantic CLIP opened question(s)"
    info_path = Path(site.cfg["paths"]["candidates"]) / qs[0][0] / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    assert any(f"CLIP similarity to decision {did} (OtherSeries)" in r for r in info["reasons"])
    assert did in info["cited"]
    preds = site.rows("SELECT DISTINCT nature, outcome, model_id FROM ml_prediction")
    assert preds == [("junk", "held", "clip_test")], "semantic-only junk prediction is logged as held for calibration"


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("own_series", [True, False], ids=["own-protected", "other-auto-keep"])
def test_semantic_clip_own_series_protected_from_auto_keep_while_other_series_fp_auto_keeps(
    tmp_path, monkeypatch, own_series
):
    """own_semantic hits are held from Auto-KEEP (other-series head); other-series semantic-only FPs still Auto-KEEP."""
    monkeypatch.setattr(ocr, "texts", lambda ims, _device, _workers: ["" for _ in ims])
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
    _seed_bank_row(
        site,
        series_key="Long" if own_series else "OtherSeries",
        nature="junk",
        vec=_unit_vec(0.6, 0.8),
        images_folder=f"seed-{'own' if own_series else 'other'}",
    )
    site.parts()
    preds = site.rows("SELECT DISTINCT nature, outcome FROM ml_prediction")
    if own_series:
        assert site.chapters() == [("junk", "waiting", "junk_decision")], "own_semantic is protected from Auto-KEEP"
        assert preds == [("content", "held")]
    else:
        assert site.chapters() == [("comicinfo", "ready", None)], "other-series semantic-only FP is Auto-KEEP'd"
        assert preds == [("content", "acted")]


@budget(load="pool", seconds=30)
def test_semantic_clip_page_linear_probe_triggers_and_clean_chapters_skip_small_bank(tmp_path, monkeypatch):
    """Page linear probe triggers on unframed uncropped edge pages (never Auto-JUNK'd) and clean scans skip MIN_BANK."""
    monkeypatch.setattr(ocr, "texts", lambda ims, _device, _workers: ["" for _ in ims])
    site = Site(tmp_path, monkeypatch)
    folder = _make_bundle(Path(site.cfg["paths"]["ml_models"]), model_id="clip_page")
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

    assert site.chapters() == [("junk", "waiting", "junk_decision")], "linear probe opens question, never Auto-JUNKs"
    qs = site.rows("SELECT folder, meta::jsonb->>'unit_kind' FROM question WHERE closed_at IS NULL")
    assert qs
    for q_folder, ukind in qs:
        assert ukind == "leaf"
        info = json.loads((Path(site.cfg["paths"]["candidates"]) / q_folder / "info.json").read_text(encoding="utf-8"))
        assert any("CLIP linear score" in r and "(clip_page)" in r for r in info["reasons"])
    assert site.rows("SELECT id FROM decision WHERE determiner = 'ml'") == []

    # Decide all open questions content, restore MIN_BANK=1000 with empty bank: already-decided chapter still clears!
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        for series_key, key_kind, key_value in conn.execute(
            "SELECT series_key, key_kind, key_value FROM question WHERE closed_at IS NULL"
        ).fetchall():
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=str(series_key),
                    nature="content",
                    determiner="human",
                    decided_at="2026-01-01T00:00:00+00:00",
                    keys=(decision_store.KeySpec(str(key_kind), str(key_value)),),
                    command="t",
                ),
            )
    monkeypatch.setattr(ml_scorer, "MIN_BANK", 1000)
    site.parts()
    assert site.chapters() == [("comicinfo", "ready", None)], "already-decided chapter never touches small bank"


@budget(load="pool", seconds=30)
def test_hybrid_ocr_plus_semantic_candidate_is_not_semantic_only_and_can_auto_junk(tmp_path, monkeypatch):
    """A hybrid OCR+semantic block has semantic_only=False and Auto-JUNKs, while pure semantic siblings stay held."""
    calls = 0

    def ocr_first(ims: Any, _device: str, _workers: int) -> list[str]:
        nonlocal calls
        out: list[str] = []
        for _ in ims:
            calls += 1
            out.append(KEYWORD_TEXT if calls == 1 else "")
        return out

    monkeypatch.setattr(ocr, "texts", ocr_first)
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
    _seed_bank_row(site, series_key="OtherSeries", nature="junk", vec=_unit_vec(0.6, 0.8), images_folder="seed-hyb")
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, _short_panels_cbz(["p1", "p2", "p3", "p4", "p5", "p6"]))
    site.parts()
    assert site.rows("SELECT determiner, command FROM decision WHERE determiner = 'ml'") == [("ml", "clip_test")], (
        "only the 1 hybrid OCR+semantic block Auto-JUNKs; semantic-only siblings remain held"
    )
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "remaining semantic-only blocks wait for Claude"
    outcomes = {o for (o,) in site.rows("SELECT outcome FROM ml_prediction")}
    assert outcomes == {"acted", "held"}
    ((img_folder,),) = site.rows("SELECT images FROM decision WHERE determiner = 'ml'")
    assert img_folder
    decided_unit = Path(site.cfg["paths"]["candidates"]) / question_store.DECIDED / img_folder / "unit.png"
    assert decided_unit.is_file(), "Waiting.after_commit moved staged ML decided/ images"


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
            scan_store.save_scan(
                conn,
                scan_store.ScanRow(
                    chapter_id=cid,
                    series_id=sid,
                    series_key="S",
                    layout="pages",
                    content_digest="d1",
                    segment_version=segment.SEGMENT_VERSION,
                    ocr_version=ocr.OCR_VERSION,
                    embedding_version=None,
                    scanned_at="2026-01-01T00:00:00+00:00",
                    questions=(),
                    document={},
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
    monkeypatch.setattr(ocr, "texts", lambda ims, _device, _workers: [KEYWORD_TEXT for _ in ims])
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
    page_paths: list[Path] = []
    page_names: list[str] = []
    page_sizes: list[tuple[int, int]] = []
    page_dir = tmp_path / "band_probe"
    page_dir.mkdir()
    for n in range(8):
        im = banded if n == 0 else _plain_page(n)
        p = page_dir / f"{n + 1:03}.png"
        p.write_bytes(fx.png(im))
        page_paths.append(p)
        page_names.append(p.name)
        page_sizes.append(im.size)
    probe_seg = segment.segment_chapter(page_paths, page_names, page_sizes, layout="pages")
    band_units = [u for u in probe_seg.units if u["kind"] == "block" and u["page_end"] is not None]
    assert len(band_units) == 1, "expected 1 page_end band block on page 0"
    band_sig = band_units[0]["signature"]
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Book",
                nature="junk",
                determiner="human",
                decided_at="2026-01-01T00:00:00+00:00",
                keys=(decision_store.KeySpec("signature", band_sig),),
                command="t",
            ),
        )
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for p in page_paths:
            z.writestr(p.name, p.read_bytes())
    site.download("Book", 2, data.getvalue())
    site.parts()
    held = site.rows("SELECT key_value FROM ml_prediction WHERE outcome = 'held'")
    outcome = "acted" if auto_junk else "shadow"
    acted = site.rows("SELECT key_value FROM ml_prediction WHERE outcome = %s", outcome)
    ml_keys = {
        k
        for (k,) in site.rows(
            "SELECT dk.key_value FROM decision d JOIN decision_key dk ON dk.decision_id = d.id AND dk.active"
            " WHERE d.determiner = 'ml' AND d.active"
        )
    }
    assert len(held) == 1, "the page holding a band is scored junk but held: its band may sit beside story"
    assert held[0][0] not in ml_keys, "no ml decision drops the banded page whole"
    assert held[0] in site.rows("SELECT key_value FROM question WHERE closed_at IS NULL")
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the chapter waits for Claude, page 0 undropped"
    assert acted, "unbanded pages are still Auto-JUNKed, or logged shadow while Auto-JUNK is off"
    if auto_junk:
        parsed_ml = [images.sig_from_str(mk) for mk in ml_keys]
        assert all(any(images.matches(pm, images.sig_from_str(ak)) for pm in parsed_ml) for (ak,) in acted)
    else:
        assert not ml_keys, "shadow mode writes no ml decisions"
