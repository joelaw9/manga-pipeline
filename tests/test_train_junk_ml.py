"""Tests for scripts/train_junk_ml.py (plan ml-audit, PRs 3a and 3b): the trainer's parts, its cache and its bundle."""

import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image

from manga_pipeline import config, db
from manga_pipeline.junk import candidates, ml_features, ml_scorer, ocr, store
from scripts import train_junk_ml as tr

from tests.builders import config_file, site_cfg
from tests.timing import budget

KEY = "c1d84387cf25a7a5|1.0"
DIM = 16  # the synthetic corpus' embedding width
N_SERIES, PER = 20, 30  # the synthetic corpus: series of rows, the first 16 series train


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
def test_thresholds_are_picked_on_eligible_rows_only():
    # 40 eligible rows: junk above 0.5 only; 200 probes (never scored) where junk sits low and keep high
    oof = np.concatenate([np.linspace(0.0, 1.0, 40), np.linspace(0.0, 1.0, 200)])
    y = np.concatenate([(np.linspace(0.0, 1.0, 40) > 0.5).astype(np.int8), np.r_[np.ones(100), np.zeros(100)]])
    y = y.astype(np.int8)
    eligible = np.r_[np.ones(40, dtype=bool), np.zeros(200, dtype=bool)]
    junk_t, keep_t = tr.thresholds(oof, y, eligible, (1.0, 1.0))
    want = (tr.pick_threshold_high(oof[:40], y[:40], 1.0), tr.pick_threshold_low(oof[:40], y[:40], 1.0))
    assert (junk_t, keep_t) == want, "the thresholds come from the units the gate scores"
    assert (junk_t, keep_t) != (
        tr.pick_threshold_high(oof, y, 1.0),
        tr.pick_threshold_low(oof, y, 1.0),
    ), "the probes would move them"


def _folder(root, name, info):
    d = root / name
    d.mkdir()
    Image.new("RGB", (32, 48), "white").save(d / "unit.png")
    if info is not None:
        (d / "info.json").write_bytes(info)
    return d


@pytest.mark.parametrize(
    ("info", "want"),
    [
        (
            {"text": "visit site", "reason": "kw", "position": {"where": "bottom", "rows": [100, 260]}},
            ("visit site", "bottom", True, 160, False),
        ),
        ({"text": None, "reason": f"x; {candidates.REST_REASON}"}, ("", "", True, -1, True)),
        (None, ("", "", False, -1, False)),
        (b"{not json", ("", "", False, -1, False)),
    ],
    ids=["info", "rest-no-position", "missing", "corrupt"],
)
@budget(load="fs")
def test_prep_row_reads_the_decided_folder(tmp_path, info, want):
    _folder(tmp_path, "u1", json.dumps(info).encode() if isinstance(info, dict) else info)
    got = tr.prep_row(db.row(id=7, images="u1"), tmp_path)
    assert got is not None, "a readable unit is prepped"
    u = got.unit
    assert (u.text, u.where, u.has_info, u.span, u.rest) == want, "info.json fields as stored"
    assert u.row_id == 7, "the row's id"
    assert got.clip_in.shape == (1, 3, 224, 224), "CLIP's input batch of 1 (ml_scorer.prep_clip)"
    assert (u.pix.width, u.pix.height) == (32, 48), "the unit's size"
    want_red = (1.0 - 0.48145466) / 0.26862954  # (1 - CLIP's red mean) / its std: a white pixel's red input
    assert abs(float(got.clip_in[0, 0, 0, 0]) - want_red) < 1e-6, "CLIP's normalisation, channels first"
    assert got.clip_in.dtype == np.float32, "CLIP's input is float32"


@budget(load="fs")
def test_prep_row_leaves_out_an_unreadable_unit(tmp_path):
    (tmp_path / "u1").mkdir()
    (tmp_path / "u1" / "unit.png").write_bytes(b"broken")
    assert tr.prep_row(db.row(id=1, images="u1"), tmp_path) is None, "an unreadable unit is left out"


class _FakeClip:
    """A CLIP session that embeds each input as its first 512 values, as (batch, 1, 512)."""

    def __init__(self):
        self.shapes = []

    def get_inputs(self):
        return [_Arg("pixel_values")]

    def get_outputs(self):
        return [_Arg("last_hidden_state"), _Arg("image_embeds")]

    def run(self, output_names, input_feed):
        assert output_names == ["image_embeds"], "the image embedding output is read"
        x = input_feed["pixel_values"]
        self.shapes.append(x.shape)
        return [x.reshape(len(x), -1)[:, None, :512] + 3.0]


class _Arg:
    def __init__(self, name: str):
        self.name = name


@budget(load="fs")
def test_build_cache_round_trips(tmp_path):
    rng = np.random.default_rng(3)
    for name in ("a", "b", "c"):
        d = tmp_path / name
        d.mkdir()
        Image.fromarray(rng.integers(0, 255, (24, 24, 3), dtype=np.uint8)).save(d / "unit.png")
    (tmp_path / "c" / "unit.png").write_bytes(b"broken")
    rows = [db.row(id=1, images="a"), db.row(id=2, images="b"), db.row(id=3, images="c")]
    clip = _FakeClip()
    c = tr.build_cache(rows, tmp_path, clip)
    assert clip.shapes == [(2, 3, 224, 224)], "a batch is (n, 3, 224, 224): prep_clip's batches of 1 joined"
    assert c.ids.tolist() == [1, 2], "the unreadable unit is left out"
    assert np.allclose(np.linalg.norm(c.emb, axis=1), 1.0, atol=1e-3), "embeddings are unit length"
    assert np.array_equal(c.emb, c.emb.astype(np.float16).astype(np.float32)), "rounded to float16, as cached"
    cache = tmp_path / "cache.npz"
    tr.save_cache(cache, c)
    with np.load(cache, allow_pickle=True) as stored:
        assert stored["emb"].dtype == np.float16, "the cache stores embeddings as float16"
    back = tr.load_cache(cache)
    for name, a, b in zip(tr.Cached._fields, c, back, strict=True):
        assert np.array_equal(a, b), f"{name} round-trips the cache"
        assert a.dtype == b.dtype, f"{name} keeps its type through the cache"


@budget()
def test_cache_name_follows_the_rows_clip_and_layout(monkeypatch):
    rows = [db.row(id=1, verdict="junk", images="a"), db.row(id=2, verdict="keep", images="b")]
    name = tr.cache_name(rows)
    assert tr.cache_name(rows) == name, "the same rows: the same cache"
    assert tr.cache_name(rows[:1]) != name, "a row gone: another cache"
    assert tr.cache_name([rows[0], db.row(id=2, verdict="junk", images="b")]) != name, "a verdict changed"
    monkeypatch.setattr(tr, "CACHE_VERSION", tr.CACHE_VERSION + 1)
    assert tr.cache_name(rows) != name, "another cache layout"
    monkeypatch.setattr(tr, "CLIP_REVISION", "0" * 40)
    assert "_000000000000_" in tr.cache_name(rows), "the CLIP revision names the cache"


@budget(load="fs")
def test_save_cache_deletes_older_caches(tmp_path):
    old = tmp_path / "full_dataset_old.npz"
    old.write_bytes(b"old")
    other = tmp_path / "keep.txt"
    other.write_bytes(b"x")
    c = _cached(np.arange(2), np.zeros((2, DIM), dtype=np.float32))
    tr.save_cache(tmp_path / "full_dataset_new.npz", c)
    assert not old.exists(), "an older cache is deleted"
    assert other.exists(), "a file that is no cache stays"
    assert (tmp_path / "full_dataset_new.npz").exists(), "the new cache stays"


@budget(load="fs", seconds=2.0)
def test_cached_rows_rebuild_reloads_updated_info_json(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path, built=False)
    decided = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED
    decided.mkdir(parents=True, exist_ok=True)
    _folder(decided, "u1", json.dumps({"text": ""}).encode("utf-8"))
    rows = [db.row(id=1, verdict="junk", images="u1")]
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(tr.ort, "InferenceSession", lambda *_a, **_kw: _FakeClip())

    first = tr.cached_rows(cfg, rows, cache_dir, tmp_path / "clip.onnx")
    assert first.text.tolist() == [""]

    (decided / "u1" / "info.json").write_bytes(json.dumps({"text": "원작작화"}).encode("utf-8"))
    stale = tr.cached_rows(cfg, rows, cache_dir, tmp_path / "clip.onnx")
    assert stale.text.tolist() == [""], "without rebuild, existing cache is reused"

    rebuilt = tr.cached_rows(cfg, rows, cache_dir, tmp_path / "clip.onnx", rebuild=True)
    assert rebuilt.text.tolist() == ["원작작화"], "rebuild=True re-reads updated info.json and replaces cache"
    reloaded = tr.cached_rows(cfg, rows, cache_dir, tmp_path / "clip.onnx")
    assert reloaded.text.tolist() == ["원작작화"], "replaced cache holds updated text on subsequent loads"


@budget(load="fs", seconds=2.0)
def test_main_passes_rebuild_cache_flag_to_cached_rows(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path, built=False)
    cfg_path = config_file(tmp_path, cfg)
    clip_path = tmp_path / "clip.onnx"
    clip_path.write_bytes(b"fake")
    seen_rebuild = []
    rows = [_row(1, "s1", "junk", images="u1")]
    c = _cached(np.array([1], dtype=np.int64), np.ones((1, DIM), dtype=np.float32))

    monkeypatch.setattr(tr, "hf_hub_download", lambda **_kw: str(clip_path))
    monkeypatch.setattr(tr, "load_rows", lambda _cfg: (rows, [r for r in rows if r["images"] is not None]))

    def fake_cached_rows(_cfg, _rows, _cache_dir, _clip, *, rebuild=False):
        seen_rebuild.append(rebuild)
        return c

    monkeypatch.setattr(tr, "cached_rows", fake_cached_rows)
    monkeypatch.setattr(tr, "tabular", lambda *_a: np.zeros((1, 32), dtype=np.float32))
    monkeypatch.setattr(tr, "evaluate", lambda *_a: None)

    assert tr.main(["--config", str(cfg_path), "--cache", str(tmp_path / "cache")]) == 0
    assert tr.main(["--config", str(cfg_path), "--cache", str(tmp_path / "cache"), "--rebuild-cache"]) == 0
    assert seen_rebuild == [False, True], "CLI --rebuild-cache wires through main() to cached_rows"


def _row(i, series, verdict, **cols):
    """Return a decision row as ROWS reads it; cols: images, kind, decided_at."""
    return db.row(
        id=i,
        series_key=series,
        kind=cols.get("kind", "block"),
        key=KEY,
        verdict=verdict,
        decider="claude",
        decided_at=cols.get("decided_at", "2026-01-01"),
        images=cols.get("images"),
        superseded_by=None,
        retired_by=None,
        source=None,
        chain=None,
        credit=False,
        bundle=False,
        written_by=None,
    )


def _cached(ids, emb, *, text=None, span=100):
    n = len(ids)
    return tr.Cached(
        np.asarray(ids, dtype=np.int64),
        np.full((n, 11), 0.5, dtype=np.float32),
        np.tile(np.array([[100, 50]], dtype=np.int32), (n, 1)),
        np.array(text if text is not None else [""] * n, dtype=object),
        np.array(["tail"] * n, dtype=object),
        np.ones(n, dtype=np.int8),
        np.full(n, span, dtype=np.int32),
        np.zeros(n, dtype=np.int8),
        np.asarray(emb, dtype=np.float32),
    )


@budget()
def test_tabular_reads_the_index_and_the_current_words():
    rows = [_row(1, "s1", "keep", images="u1")]
    lone_junk = _row(2, "s2", "junk")  # imageless (an import): the only near neighbour
    cp = tr.corpus(_cached([1], np.zeros((1, DIM)), text=["join our discord"]), rows)
    words = ocr.word_lists(config.load()["junk"])
    without = tr.tabular(cp, store.index_of(rows), words)
    with_import = tr.tabular(cp, store.index_of([*rows, lone_junk]), words)
    assert without[0, -4] == 64.0, "no other-series junk row: the max distance"
    assert with_import[0, -4] == 0.0, "the imageless junk row is the pHash index's, as serving's"
    assert with_import[0, -2] == 1.0, "and counts as a near junk row"
    no_words: ocr.WordLists = {"keywords": [], "weak": [], "paired": [], "suppress": []}
    assert tr.tabular(cp, store.index_of(rows), no_words)[0, 25] != without[0, 25], "text features use today's words"


@budget()
def test_corpus_marks_the_units_the_gate_scores():
    kinds = ["block", "block", "block", "probe", "band", "piece"]
    rows = [_row(i, "s1", "junk", images=f"u{i}", kind=k) for i, k in enumerate(kinds)]
    c = _cached(range(6), np.zeros((6, DIM)))
    c = c._replace(span=np.array([100, 900, -1, 100, -1, 20], dtype=np.int32))
    c = c._replace(rest=np.array([0, 0, 0, 0, 0, 0], dtype=np.int8))
    assert tr.corpus(c, rows).eligible.tolist() == [True, False, False, False, True, True], (
        "a block of 40 to 800 rows, never a probe; band and piece always"
    )
    c = c._replace(rest=np.array([1, 0, 0, 0, 0, 0], dtype=np.int8))
    assert not tr.corpus(c, rows).eligible[0], "a rest block is never scored"


def _tiny_clip(path):
    """Write a real ONNX CLIP stand-in: the first DIM values of each flattened input, named image_embeds."""
    nodes = [
        helper.make_node("Flatten", ["pixel_values"], ["flat"], axis=1),
        helper.make_node("Slice", ["flat", "starts", "ends", "axes"], ["image_embeds"]),
    ]
    inits = [
        helper.make_tensor("starts", TensorProto.INT64, [1], [0]),
        helper.make_tensor("ends", TensorProto.INT64, [1], [DIM]),
        helper.make_tensor("axes", TensorProto.INT64, [1], [1]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_clip",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [None, 3, 224, 224])],
        [helper.make_tensor_value_info("image_embeds", TensorProto.FLOAT, [None, DIM])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def _synthetic():
    """Return a separable corpus (rows and cache): N_SERIES series of PER rows with images, half junk, 1 import."""
    rng = np.random.default_rng(11)
    n = N_SERIES * PER
    y = (np.arange(n) % 2).astype(np.int8)
    rows = [
        _row(
            i + 1,
            f"s{i // PER:02d}",
            "junk" if y[i] else "keep",
            images=f"u{i}",
            decided_at=f"2026-01-{1 + i // PER:02d}",
        )
        for i in range(n)
    ]
    rows.append(_row(n + 1, store.GLOBAL, "junk"))  # an imageless global decision
    e = rng.standard_normal((n, DIM)).astype(np.float32)
    e[:, 0] += 3 * y
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    c = _cached(np.arange(1, n + 1), e.astype(np.float16).astype(np.float32))
    c = c._replace(stats=(c.stats + y[:, None]).astype(np.float32))
    return rows, c


SEPARABLE_TARGETS = ("--junk-oof-target", "1.0", "--keep-oof-target", "1.0")  # ordered cuts on separable data


@pytest.fixture
def trained(tmp_path, monkeypatch):
    """Return a cache of the synthetic rows, the rows load_rows returns, and a real tiny CLIP."""
    rows, c = _synthetic()
    clip = tmp_path / "clip.onnx"
    _tiny_clip(clip)
    monkeypatch.setattr(tr, "hf_hub_download", lambda **_: str(clip))
    monkeypatch.setattr(tr, "load_rows", lambda _cfg: (rows, [r for r in rows if r["images"] is not None]))
    cache = tmp_path / "cache"
    cache.mkdir()
    tr.save_cache(cache / tr.cache_name([r for r in rows if r["images"] is not None]), c)
    return tmp_path, cache


@budget(seconds=30.0, load="pool")
def test_main_writes_a_bundle_the_program_loads(trained):
    tmp_path, cache = trained
    out = tmp_path / "clip_b32_v9"
    args = ["--cache", str(cache), "--out", str(out), *SEPARABLE_TARGETS]
    assert tr.main(args) == 0, "trains, reports and writes the bundle"
    manifest = json.loads((out / ml_scorer.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert set(manifest) == set(ml_scorer.Manifest.__annotations__), "every manifest field written"
    assert manifest["model_id"] == "clip_b32_v9", "the model id is the folder's name"
    assert len(manifest["linear_weights"]) == DIM, "the linear probe's weights, 1 per embedding dimension"
    ml_scorer.open_bundle(out, "clip_b32_v9")  # the program loads it
    assert not out.with_name("clip_b32_v9.part").exists(), "the staging folder was renamed"


@budget(load="fs")
def test_main_refuses_an_existing_out(trained):
    tmp_path, cache = trained
    live = tmp_path / "clip_b32_v1"
    live.mkdir()
    (live / "manifest.json").write_text("{}", encoding="utf-8")
    assert tr.main(["--cache", str(cache), "--out", str(live)]) == 2, "an existing bundle folder exits 2"
    assert (live / "manifest.json").read_text(encoding="utf-8") == "{}", "and is left untouched"
    (tmp_path / "clip_b32_v2.part").mkdir()
    assert tr.main(["--cache", str(cache), "--out", str(tmp_path / "clip_b32_v2")]) == 2, "a staging folder too"


@budget(seconds=30.0, load="pool")
def test_main_exits_1_on_a_refused_bundle(trained, monkeypatch):
    tmp_path, cache = trained

    def refuse(folder, want_id):
        msg = f"ML manifest model_id {want_id!r} refused in {folder}"
        raise ValueError(msg)

    monkeypatch.setattr(tr.ml_scorer, "open_bundle", refuse)
    out = tmp_path / "clip_b32_v2"
    assert tr.main(["--cache", str(cache), "--out", str(out)]) == 1, "a bundle the program refuses exits 1"
    assert not out.exists(), "no bundle written"
    assert not out.with_name("clip_b32_v2.part").exists(), "and no staging folder left"


@budget(seconds=30.0, load="pool")
def test_main_exits_1_on_a_parity_failure(trained, monkeypatch):
    _, cache = trained

    def fail(*_):
        msg = "ONNX parity failed: 1.0"
        raise tr.ParityError(msg)

    monkeypatch.setattr(tr, "check_parity", fail)
    assert tr.main(["--cache", str(cache)]) == 1, "a parity failure exits 1"


@budget(seconds=30.0, load="pool")
def test_evaluation_index_leaves_out_only_the_test_series(trained, monkeypatch):
    _, cache = trained
    indexed = []
    real = store.index_of
    monkeypatch.setattr(tr.store, "index_of", lambda rs: indexed.append(list(rs)) or real(indexed[-1]))
    assert tr.main(["--cache", str(cache)]) == 0
    keys = {r["series_key"] for r in indexed[0]}
    assert store.GLOBAL in keys, "the global decisions are in the evaluation index"
    assert keys == {f"s{i:02d}" for i in range(16)} | {store.GLOBAL}, "every series but the test series"
    assert len(indexed) == 1, "without --out the full index is not built"


@budget(seconds=30.0, load="pool")
def test_the_bundle_is_built_on_every_index_row(trained, monkeypatch):
    tmp_path, cache = trained
    indexed = []
    real = store.index_of
    monkeypatch.setattr(tr.store, "index_of", lambda rs: indexed.append(list(rs)) or real(indexed[-1]))
    assert tr.main(["--cache", str(cache), "--out", str(tmp_path / "clip_b32_v3"), *SEPARABLE_TARGETS]) == 0
    assert len(indexed) == 2, "the evaluation's index, then the bundle's"
    keys = {r["series_key"] for r in indexed[1]}
    assert keys == {f"s{i:02d}" for i in range(N_SERIES)} | {store.GLOBAL}, "the bundle's index holds every row"


@budget(load="fs")
def test_main_exits_2_on_a_bad_config(tmp_path):
    assert tr.main(["--config", str(tmp_path / "missing.yaml")]) == 2, "a config that does not load exits 2"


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


def _old_knn(emb, series_key, matrix, verdicts, series):
    """Return serving's kNN as it was before plan ml-audit 3b, 1 bank row at a time: knn_matrix's reference."""
    if matrix.shape[0] == 0:
        return (-1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0)
    sims = matrix @ emb
    junk, keep, junk_ser, keep_ser = [], [], set(), set()
    for s_val, verd, sk in zip(sims.tolist(), verdicts, series, strict=True):
        if sk == series_key:
            continue
        if verd == "junk":
            junk.append(s_val)
            if s_val >= 0.85:
                junk_ser.add(sk)
        else:
            keep.append(s_val)
            if s_val >= 0.85:
                keep_ser.add(sk)
    max_j = max(junk) if junk else -1.0
    max_k = max(keep) if keep else -1.0
    top_j = sum(sorted(junk, reverse=True)[:3]) / 3 if len(junk) >= 3 else max_j
    top_k = sum(sorted(keep, reverse=True)[:3]) / 3 if len(keep) >= 3 else max_k
    return (max_j, max_k, top_j, top_k, float(len(junk_ser)), float(len(keep_ser)), max_j - max_k)


def _clustered(rng, n_centres, per, dim, spread):
    centres = rng.standard_normal((n_centres, dim))
    pts = np.repeat(centres, per, axis=0) + spread * rng.standard_normal((n_centres * per, dim))
    return (pts / np.linalg.norm(pts, axis=1, keepdims=True)).astype(np.float32)


@budget()
def test_knn_matrix_matches_the_old_serving_loop():
    rng = np.random.default_rng(7)
    bank = _clustered(rng, 6, 20, 32, 0.15)  # 6 tight clusters: many similarities above 0.85
    ser = np.array([f"s{i % 9}" for i in range(len(bank))], dtype=object)
    y = (rng.random(len(bank)) < 0.4).astype(np.int8)
    verdicts = ["junk" if v else "keep" for v in y.tolist()]
    # own rows included (same-series duplicates); over 512 queries: more than 1 chunk
    queries = np.vstack([bank[:40], _clustered(rng, 30, 20, 32, 0.15)])
    q_ser = np.array([f"s{i % 11}" for i in range(len(queries))], dtype=object)
    codes, _ = store.series_codes(np.concatenate([ser, q_ser]))
    got = ml_features.knn_matrix(queries, codes[len(ser) :], bank, y, codes[: len(ser)])
    want = np.array([_old_knn(q, s, bank, verdicts, ser.tolist()) for q, s in zip(queries, q_ser, strict=True)])
    assert np.abs(got - want).max() <= 1e-5, "the vectorised kNN equals the old loop"
    assert got[:, 4].max() >= 2, "the series counts are exercised"


@pytest.mark.parametrize(
    ("bank_ser", "bank_y"),
    [([], []), (["own", "own"], [1, 0]), (["a", "b"], [1, 1]), (["a"], [0])],
    ids=["empty", "own-series-only", "fewer-than-3-junk", "keep-only"],
)
@budget()
def test_knn_matrix_edge_banks(bank_ser, bank_y):
    rng = np.random.default_rng(3)
    q = _clustered(rng, 1, 1, 8, 0.0)
    bank = _clustered(rng, len(bank_ser), 1, 8, 0.0) if bank_ser else np.zeros((0, 0), dtype=np.float32)
    codes, _ = store.series_codes(np.array([*bank_ser, "own"], dtype=object))
    got = ml_features.knn_matrix(q, codes[-1:], bank, np.array(bank_y, dtype=np.int8), codes[:-1])
    want = _old_knn(q[0], "own", bank, ["junk" if v else "keep" for v in bank_y], bank_ser)
    assert np.allclose(got[0], want, atol=1e-6), "the edge cases give the old loop's values"


@budget(load="db")
def test_load_rows_leaves_a_marked_image_out_of_training_but_in_every_row(tmp_path):
    """The pHash index takes every row; training drops each row whose image a no-train mark names."""
    cfg = site_cfg(tmp_path)
    with db.connect(cfg) as conn, db.transaction(conn):
        store.upsert(
            conn,
            [
                {
                    "series_key": s,
                    "kind": "block",
                    "key": KEY,
                    "verdict": v,
                    "decider": "claude",
                    "decided_at": "2026-11-01T00:00:00+00:00",
                    "source": None,
                    "images": img,
                }
                for s, v, img in [("S1", "junk", "shared"), ("S2", "keep", "shared"), ("S3", "junk", "own")]
            ],
        )
        conn.execute("UPDATE junk_decision SET no_train = TRUE WHERE series_key = 'S1'")
    rows, train_rows = tr.load_rows(cfg)
    assert len(rows) == 3, "every active row is kept for the pHash index"
    assert [r["images"] for r in train_rows] == ["own"], "both rows naming the marked image leave training"
