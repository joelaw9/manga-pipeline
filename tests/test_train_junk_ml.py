"""Tests for scripts/train_junk_ml.py (plan ml-audit, PR 3a): the trainer's pure parts and its cache build."""

import json
import math

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import config, db
from manga_pipeline.junk import ml_features, ml_scorer, ocr, store
from scripts import train_junk_ml as tr

from tests.builders import present
from tests.timing import budget

KEY = "c1d84387cf25a7a5|1.0"
DIM = 512


def _brute_knn(e_q, ser_q, e_b, y_b, ser_b):
    """Return the 7 kNN features of each query, 1 bank row at a time."""
    rows = []
    for q, s in zip(e_q, ser_q, strict=True):
        sims = {"j": [], "k": []}
        near = {"j": set(), "k": set()}
        for b, y, sb in zip(e_b, y_b, ser_b, strict=True):
            if sb == s:
                continue
            v = float(np.dot(q, b))
            side = "j" if y == 1 else "k"
            sims[side].append(v)
            if v >= tr.KNN_NEAR:
                near[side].add(sb)
        mx = {k: max(v) if v else -1.0 for k, v in sims.items()}
        t3 = {k: float(np.mean(sorted(v)[-3:])) if len(v) >= 3 else mx[k] for k, v in sims.items()}
        rows.append([mx["j"], mx["k"], t3["j"], t3["k"], len(near["j"]), len(near["k"]), mx["j"] - mx["k"]])
    return np.array(rows, dtype=np.float32)


@budget()
def test_wilson_lb():
    assert tr.wilson_lb(0, 0) == 0.0, "no trials: a lower bound of 0"
    assert math.isclose(tr.wilson_lb(50, 100), 0.41885, abs_tol=1e-4), "50 of 100 at z 1.6449"
    assert tr.wilson_lb(0, 10) == 0.0, "the bound is clamped at 0"


@budget()
def test_pick_threshold_high():
    probs = np.array([0.9, 0.8, 0.7, 0.6])
    y = np.array([1, 1, 0, 1], dtype=np.int8)
    assert tr.pick_threshold_high(probs, y, 1.0, min_hits=2) == 0.8, "the lowest cut whose hits are all junk"
    assert tr.pick_threshold_high(probs, y, 0.75, min_hits=2) == 0.6, "3 of 4 reaches 75%"
    assert tr.pick_threshold_high(probs, 1 - y, 1.0, min_hits=2) == 1.01, "no cut reaches the target: none"


@budget()
def test_pick_threshold_low():
    probs = np.array([0.1, 0.2, 0.3, 0.4])
    y = np.array([0, 0, 1, 0], dtype=np.int8)
    assert tr.pick_threshold_low(probs, y, 1.0, min_hits=2) == 0.2, "the highest cut whose hits are all keep"
    assert tr.pick_threshold_low(probs, y, 0.75, min_hits=2) == 0.4, "3 of 4 reaches 75%"
    assert tr.pick_threshold_low(probs, 1 - y, 1.0, min_hits=2) == -0.01, "no cut reaches the target: none"


@budget()
def test_knn_matrix_features_matches_brute_force():
    rng = np.random.default_rng(7)
    e = rng.standard_normal((50, 8)).astype(np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    e[1] = e[0]  # a near pair in 2 series
    y = (rng.random(50) < 0.4).astype(np.int8)
    ser = np.array([f"s{i % 7}" for i in range(50)], dtype=object)
    got = tr.knn_matrix_features(e, ser, tr.Bank(e, y, ser))
    assert np.allclose(got, _brute_knn(e, ser, e, y, ser), atol=1e-5), "vectorised kNN equals the row-by-row rule"


@budget(load="fs")
def test_load_clip_224(tmp_path):
    good = tmp_path / "unit.png"
    Image.new("RGB", (40, 30), (255, 0, 0)).save(good)
    rgb, clip_in = present(tr.load_clip_224(good))
    assert rgb.shape == (30, 40, 3), "the RGB pixels keep the image's size"
    assert clip_in.shape == (3, 224, 224), "CLIP's input is 224x224, channels first"
    assert clip_in.dtype == np.float32, "CLIP's input is float32"
    assert math.isclose(float(clip_in[0, 0, 0]), (1.0 - tr.CLIP_MEAN[0, 0, 0]) / tr.CLIP_STD[0, 0, 0], rel_tol=1e-6)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")
    assert tr.load_clip_224(bad) is None, "an unreadable image is left out"


def _folder(root, name, info):
    d = root / name
    d.mkdir()
    Image.new("RGB", (32, 48), "white").save(d / "unit.png")
    if info is not None:
        (d / "info.json").write_bytes(info)
    return d


def _src(tmp_path):
    return tr.RowSource(tmp_path, store.index_of([]), ocr.word_lists(config.load()["junk"]))


def _expected(where, text, has_info):
    rgb = np.asarray(Image.new("RGB", (32, 48), "white"), dtype=np.uint8)
    phash = ml_features.phash_features("block", KEY, "s", store.index_of([]))
    inp = ml_features.TabularInput(
        kind="block", rgb=rgb, where=where, is_joined=False, text=text, phash=phash, has_info=has_info
    )
    return ml_features.tabular_vector(inp, ocr.word_lists(config.load()["junk"]))


@pytest.mark.parametrize(
    ("info", "where", "text", "has_info"),
    [
        (json.dumps({"text": "visit site", "position": {"where": "bottom"}}).encode(), "bottom", "visit site", True),
        (json.dumps({"text": None}).encode(), "", "", True),
        (None, "", "", False),
        (b"{not json", "", "", False),
    ],
    ids=["info", "null-text", "missing", "corrupt"],
)
@budget(load="fs")
def test_prep_row_reads_the_decided_folder(tmp_path, info, where, text, has_info):
    _folder(tmp_path, "u1", info)
    row = db.row(images="u1", kind="block", key=KEY, series_key="s", verdict="junk")
    got = tr.prep_row(row, _src(tmp_path))
    assert got is not None, "a readable unit is prepped"
    assert np.array_equal(got.tab, _expected(where, text, has_info)), "tabular features from info.json, as stored"
    assert got.joined == 0, "no decided info.json holds a join: is_joined is False, as serving passes it"


class _FakeClip:
    """A CLIP session that embeds each input as its first 512 pixel values, as (batch, 1, 512)."""

    def __init__(self):
        self.calls = 0

    def get_inputs(self):
        return [_Arg("pixel_values")]

    def get_outputs(self):
        return [_Arg("last_hidden_state"), _Arg("image_embeds")]

    def run(self, output_names, input_feed):
        self.calls += 1
        assert output_names == ["image_embeds"], "the image embedding output is read"
        x = input_feed["pixel_values"]
        return [x.reshape(len(x), -1)[:, None, :DIM] + 3.0]


class _Arg:
    def __init__(self, name: str):
        self.name = name


@budget(load="fs")
def test_build_dataset_round_trips_the_cache(tmp_path):
    rng = np.random.default_rng(3)
    for name in ("a", "b", "c"):
        d = tmp_path / name
        d.mkdir()
        Image.fromarray(rng.integers(0, 255, (24, 24, 3), dtype=np.uint8)).save(d / "unit.png")
    (tmp_path / "c" / "unit.png").write_bytes(b"broken")
    rows = [
        db.row(images="a", kind="block", key=KEY, series_key="s1", verdict="junk"),
        db.row(images="b", kind="band", key=KEY, series_key="s2", verdict="keep"),
        db.row(images="c", kind="page", key=KEY, series_key="s1", verdict="keep"),
    ]
    ds = tr.build_dataset(rows, {"s1"}, _src(tmp_path), _FakeClip())
    assert ds.y.tolist() == [1, 0], "the unreadable unit is left out; junk is 1"
    assert ds.is_test.tolist() == [0, 1], "a train series' row is 0, another's 1"
    assert ds.series.tolist() == ["s1", "s2"], "series kept per row"
    assert ds.e_all.dtype == np.float32, "embeddings come back as float32"
    assert np.allclose(np.linalg.norm(ds.e_all, axis=1), 1.0, atol=1e-3), "embeddings are unit length"
    assert np.array_equal(ds.e_all, ds.e_all.astype(np.float16).astype(np.float32)), "rounded to float16, as cached"
    cache = tmp_path / "cache.npz"
    tr.save_dataset(cache, ds)
    with np.load(cache, allow_pickle=True) as stored:
        assert stored["E_all"].dtype == np.float16, "the cache stores embeddings as float16"
    back = tr.load_dataset(cache)
    for name, a, b in zip(tr.Dataset._fields, ds, back, strict=True):
        assert np.array_equal(a, b), f"{name} round-trips the cache"
        assert a.dtype == b.dtype, f"{name} keeps its type through the cache"


@budget(load="pool")
def test_check_parity_raises_on_a_mismatch():
    rng = np.random.default_rng(5)
    x = rng.random((200, 4), dtype=np.float32)
    y = (x[:, 0] > 0.5).astype(np.int8)
    clf = tr.classifier().fit(x, y)
    probs = clf.predict_proba(x)[:, 1]
    head = tr.head_onnx(clf, 4)
    tr.check_parity(head, x, probs)
    with pytest.raises(tr.ParityError, match="ONNX parity failed"):
        tr.check_parity(head, x, probs + 0.01)


def _corpus(n_series=20, per=30):
    """Return a separable synthetic corpus: 20 series of 30 rows, the first 16 train; half junk."""
    rng = np.random.default_rng(11)
    n = n_series * per
    y = (np.arange(n) % 2).astype(np.int8)
    x_tab = rng.random((n, 32), dtype=np.float32)
    x_tab[:, 0] += y
    x_tab[:, 2] = 100.0  # short units: eligible blocks
    e = rng.standard_normal((n, 16)).astype(np.float32)
    e[:, 0] += 3 * y
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    series = np.array([f"s{i // per}" for i in range(n)], dtype=object)
    is_test = (np.arange(n) // per >= 16).astype(np.int8)
    kinds = np.array(["block"] * n, dtype=object)
    return tr.Dataset(x_tab, e.astype(np.float16).astype(np.float32), y, is_test, series, kinds, np.zeros(n, np.int8))


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """Return a prebuilt cache and a stand-in CLIP file; the database must not be read."""
    clip = tmp_path / "clip.onnx"
    clip.write_bytes(b"clip")
    monkeypatch.setattr(tr, "hf_hub_download", lambda **_: str(clip))

    def no_db(_cfg):
        msg = "a cache hit reads no database"
        raise AssertionError(msg)

    monkeypatch.setattr(tr.db, "read_only_snapshot", no_db)
    cache = tmp_path / "cache"
    cache.mkdir()
    tr.save_dataset(cache / "full_dataset_test_v1.npz", _corpus())
    return tmp_path, cache


@budget(seconds=30.0, load="pool")
def test_main_on_a_cache_writes_a_bundle(cached):
    tmp_path, cache = cached
    out = tmp_path / "bundle"
    code = tr.main(["--cache", str(cache), "--model-id", "test_v1", "--out", str(out)])
    assert code == 0, "a cache hit trains, reports and writes the bundle"
    manifest = json.loads((out / ml_scorer.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert set(manifest) == set(ml_scorer.Manifest.__annotations__), "every manifest field written"
    assert manifest["model_id"] == "test_v1", "the manifest names the model"
    assert manifest["clip_sha256"] == tr.sha256_file(out / tr.CLIP_OUT_NAME), "the CLIP file copied and hashed"
    assert len(manifest["linear_weights"]) == 16, "the linear probe's weights, 1 per embedding dimension"
    assert (out / tr.HEAD_OUT_NAME).is_file(), "the head written"


@budget(seconds=30.0, load="pool")
def test_main_exits_1_on_a_parity_failure(cached, monkeypatch):
    _, cache = cached

    def fail(*_):
        msg = "ONNX parity failed: 1.0"
        raise tr.ParityError(msg)

    monkeypatch.setattr(tr, "check_parity", fail)
    assert tr.main(["--cache", str(cache), "--model-id", "test_v1"]) == 1, "a parity failure exits 1"


@budget(load="fs")
def test_main_exits_2_on_a_bad_config(tmp_path):
    assert tr.main(["--config", str(tmp_path / "missing.yaml")]) == 2, "a config that does not load exits 2"


@budget(load="fs")
def test_cache_build_indexes_train_series_only(tmp_path, monkeypatch):
    rows = [
        db.row(series_key="old", decided_at="2026-01-01"),
        db.row(series_key="new", decided_at="2026-06-01"),
    ]
    monkeypatch.setattr(tr, "load_rows", lambda _cfg: rows)
    indexed = []
    empty = store.index_of([])
    monkeypatch.setattr(tr.store, "index_of", lambda rs: indexed.append(list(rs)) or empty)
    monkeypatch.setattr(tr.ort, "InferenceSession", lambda *_, **__: _FakeClip())
    built = _corpus()
    monkeypatch.setattr(tr, "build_dataset", lambda *_: built)
    cache = tmp_path / "c.npz"
    ds = tr.dataset(config.load(), cache, tmp_path / "clip.onnx")
    assert indexed == [[rows[0]]], "the pHash index holds the train series' rows only: no test-series leak"
    assert ds is built, "the built corpus is returned"
    assert cache.is_file(), "and cached"
