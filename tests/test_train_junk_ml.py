"""Tests for scripts/train_junk_ml.py (v3 features, decision store, both `info.json` forms)."""

import json

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper
from PIL import Image

from manga_pipeline import config, db
from manga_pipeline.junk import decision_store, ml_features, ml_scorer, ocr, question_store
from scripts import train_junk_ml as tr

from tests import base_cfg
from tests.builders import config_file, site_cfg
from tests.timing import budget

KEY = "c1d84387cf25a7a5|1.0"
MARK_EVERY = 20  # 1 row in 20 of the synthetic corpus is contains junk
DIM = 16  # the synthetic corpus' embedding width
N_SERIES, PER = 20, 30  # the synthetic corpus: series of rows, the first 16 series train
NO_WORDS: ocr.WordLists = {"keywords": [], "weak": [], "paired": [], "suppress": []}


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
def test_matched_strings_are_pinned():
    assert tr.KEEP_SKIPPED_REASONS == (
        "CLIP similarity to own decision",
        "offered by a person",
        "offered",
        "cut by junk cut at row",
        "rewrite crop-page",
        "rewrite remove-pages",
        "rewrite cut-strip",
    ), "keep-skipped reasons are stored text: a new wording needs the stored rows migrated"
    assert tr.REWRITE_SOURCES == ("rewrite crop-page", "rewrite remove-pages", "rewrite cut-strip")
    assert tr.REST_REASON == "the rest of a block whose edge piece is junk"
    assert tr.CACHE_VERSION == 5


@budget()
def test_thresholds_are_picked_on_eligible_rows_only():
    oof = np.concatenate([np.linspace(0.0, 1.0, 40), np.linspace(0.0, 1.0, 200)])
    y = np.concatenate([(np.linspace(0.0, 1.0, 40) > 0.5).astype(np.int8), np.r_[np.ones(100), np.zeros(100)]])
    y = y.astype(np.int8)
    eligible = np.r_[np.ones(40, dtype=bool), np.zeros(200, dtype=bool)]
    junk_t, keep_t = tr.thresholds(tr.OofSplit(oof, y, y, eligible, eligible, eligible), (1.0, 1.0))
    want = (tr.pick_threshold_high(oof[:40], y[:40], 1.0), tr.pick_threshold_low(oof[:40], y[:40], 1.0))
    assert (junk_t, keep_t) == want
    assert (junk_t, keep_t) != (
        tr.pick_threshold_high(oof, y, 1.0),
        tr.pick_threshold_low(oof, y, 1.0),
    )


@budget()
def test_the_keep_threshold_is_picked_on_acted_like_rows():
    oof = np.r_[np.linspace(0.0, 1.0, 40), np.linspace(0.0, 0.9, 40)]
    y = np.r_[(np.linspace(0.0, 1.0, 40) > 0.5), np.zeros(40)].astype(np.int8)
    eligible = np.ones(80, dtype=bool)
    acted_like = np.r_[np.ones(40, dtype=bool), np.zeros(40, dtype=bool)]
    junk_t, keep_t = tr.thresholds(tr.OofSplit(oof, y, y, eligible, acted_like, eligible), (0.9, 0.9))
    assert keep_t == tr.pick_threshold_low(oof[:40], y[:40], 0.9)
    assert keep_t < tr.pick_threshold_low(oof, y, 0.9)
    assert junk_t == tr.pick_threshold_high(oof, y, 0.9)


@budget()
def test_a_contains_junk_row_is_not_junk_and_an_error_when_kept():
    oof = np.linspace(0.0, 1.0, 60)
    y = (oof > 0.6).astype(np.int8)
    not_content = (oof > 0.4).astype(np.int8)  # 0.4 to 0.6: contains junk
    every = np.ones(60, dtype=bool)
    split = tr.OofSplit(oof, y, not_content, every, every, every)
    junk_t, keep_t = tr.thresholds(split, (1.0, 1.0))
    assert 0.6 < junk_t < 0.7, "contains junk is an error when auto-junked"
    assert keep_t == tr.pick_threshold_low(oof, not_content, 1.0), "and an error when auto-kept"
    assert keep_t < tr.pick_threshold_low(oof, y, 1.0)
    run = next(line for line in tr.keep_lines(split, oof, not_content, every, 0.95) if line.run)
    assert run.hits > run.ok == int((not_content == 0).sum()), "the report counts the kept contains junk rows as errors"


def _folder(root, name, info):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 48), "white").save(d / "unit.png")
    if info is not None:
        (d / "info.json").write_bytes(info)
    return d


@pytest.mark.parametrize(
    ("info", "want"),
    [
        # QuestionInfo: block keeps rows/height/unit_height; leaf/page_end drop rows/height
        (
            {
                "unit_kind": "block",
                "zone": "last",
                "page_end": None,
                "text": "visit site",
                "reasons": ["ocr"],
                "unit_height": 222,
                "chapters": 2,
                "position": {"chapter": 1, "page": 0, "rows": [100, 260], "box": None, "height": 900},
                "removed": [{"start": 10, "end": 90, "label": "d1"}],
                "semantic_own_series": False,
            },
            ("block", "last", None, "visit site", True, (100, 260), 900, 222, ((10, 90),), 2, False, False),
        ),
        (
            {
                "unit_kind": "leaf",
                "zone": "first",
                "page_end": None,
                "text": "cover",
                "reasons": ["semantic"],
                "chapters": 1,
                "position": {"chapter": 1, "page": 0, "rows": [0, 1200], "box": None, "height": 5000},
                "removed": [],
                "semantic_own_series": True,
            },
            ("leaf", "first", None, "cover", True, (-1, -1), -1, -1, (), 1, False, True),
        ),
        (
            {
                "unit_kind": "page_end",
                "zone": "body",
                "page_end": "top",
                "text": "",
                "reasons": ["offered"],
                "chapters": 3,
                "position": {"chapter": 1, "page": 0, "rows": [0, 120], "box": None, "height": 5000},
                "removed": [],
            },
            ("page_end", "body", "top", "", True, (-1, -1), -1, -1, (), 3, False, True),
        ),
        # Legacy info.json translation
        (
            {
                "kind": "band",
                "text": "",
                "reason": "kw",
                "chapters": 2,
                "position": {"where": "bottom", "rows": [100, 260], "height": 900},
                "removed": [{"start": 10, "end": 90, "why": "join"}],
            },
            ("page_end", "body", "bottom", "", True, (-1, -1), -1, -1, ((10, 90),), 2, False, False),
        ),
        (
            {"kind": "piece", "text": None, "reason": f"x; {tr.REST_REASON}"},
            ("block", "body", None, "", True, (-1, -1), -1, -1, (), -1, True, False),
        ),
        (
            {
                "kind": "page",
                "text": "",
                "reason": f"{ml_scorer.OWN_SEMANTIC_REASON} 12 0.970, margin +0.040",
                "chapters": 1,
            },
            ("leaf", "body", None, "", True, (-1, -1), -1, -1, (), 1, False, True),
        ),
        (
            {
                "kind": "block",
                "text": "",
                "reason": "rewrite cut-strip",
                "chapters": 1,
                "position": {"where": "head", "rows": [0, 9]},
            },
            ("block", "first", None, "", True, (0, 9), -1, -1, (), 1, False, True),
        ),
        (None, ("", "body", None, "", False, (-1, -1), -1, -1, (), -1, False, False)),
        (b"{not json", ("", "body", None, "", False, (-1, -1), -1, -1, (), -1, False, False)),
    ],
    ids=[
        "v3-block",
        "v3-leaf-own-sem",
        "v3-page-end-offered",
        "legacy-band",
        "legacy-piece-rest",
        "legacy-page-own-sem",
        "legacy-block-rewrite",
        "missing",
        "corrupt",
    ],
)
@budget(load="fs")
def test_prep_row_reads_redesigned_and_legacy_folders(tmp_path, info, want):
    _folder(tmp_path, "u1", json.dumps(info).encode() if isinstance(info, dict) else info)
    got = tr.prep_row(db.row(id=7, images="u1"), tmp_path)
    assert got is not None
    u = got.unit
    got_fields = (
        u.unit_kind,
        u.zone,
        u.page_end,
        u.text,
        u.has_info,
        u.rows,
        u.height,
        u.unit_height,
        u.removed,
        u.chapters,
        u.rest,
        u.keep_skipped,
    )
    assert got_fields == want
    assert got.clip_in.shape == (1, 3, 224, 224)
    want_red = (1.0 - 0.48145466) / 0.26862954
    assert abs(float(got.clip_in[0, 0, 0, 0]) - want_red) < 1e-6


@budget(load="fs")
def test_prep_row_raises_on_malformed_info_fields(tmp_path):
    bad = {"unit_kind": "block", "chapters": "not-an-int"}
    _folder(tmp_path, "bad-field", json.dumps(bad).encode("utf-8"))
    with pytest.raises(ValueError, match="malformed field"):
        tr.prep_row(db.row(id=1, images="bad-field"), tmp_path)


@budget(load="fs")
def test_prep_row_searches_extra_decided_dirs_and_skips_unreadable(tmp_path):
    primary = tmp_path / "primary"
    extra = tmp_path / "extra"
    primary.mkdir()
    _folder(extra, "u-extra", json.dumps({"unit_kind": "leaf", "zone": "last", "text": "credits"}).encode())
    got = tr.prep_row(db.row(id=9, images="u-extra"), (primary, extra))
    assert got is not None
    assert (got.unit.unit_kind, got.unit.zone, got.unit.text) == ("leaf", "last", "credits")

    (primary / "bad").mkdir()
    (primary / "bad" / "unit.png").write_bytes(b"broken")
    assert tr.prep_row(db.row(id=1, images="bad"), (primary, extra)) is None


class _FakeClip:
    def __init__(self):
        self.shapes = []

    def get_inputs(self):
        return [_Arg("pixel_values")]

    def get_outputs(self):
        return [_Arg("last_hidden_state"), _Arg("image_embeds")]

    def run(self, output_names, input_feed):
        assert output_names == ["image_embeds"]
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
    info = {
        "unit_kind": "block",
        "zone": "last",
        "chapters": 2,
        "unit_height": 120,
        "position": {"rows": [5, 9], "height": 40},
        "removed": [{"start": 1, "end": 4}],
    }
    (tmp_path / "a" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    rows = [db.row(id=1, images="a"), db.row(id=2, images="b"), db.row(id=3, images="c")]
    clip = _FakeClip()
    c = tr.build_cache(rows, tmp_path, clip)
    assert clip.shapes == [(1, 3, 224, 224)] * 2
    assert c.ids.tolist() == [1, 2]
    assert c.removed.tolist() == [((1, 4),), ()]
    assert c.unit_height.tolist() == [120, -1]
    assert np.allclose(np.linalg.norm(c.emb, axis=1), 1.0, atol=1e-3)
    assert np.array_equal(c.emb, c.emb.astype(np.float16).astype(np.float32))
    cache = tmp_path / "cache.npz"
    tr.save_cache(cache, c)
    with np.load(cache, allow_pickle=True) as stored:
        assert stored["emb"].dtype == np.float16, "the cache stores embeddings as float16"
    back = tr.load_cache(cache)
    for name, a, b in zip(tr.Cached._fields, c, back, strict=True):
        assert np.array_equal(a, b), f"{name} round-trips"
        assert a.dtype == b.dtype


@budget()
def test_cache_name_follows_the_rows_roots_clip_and_layout(tmp_path, monkeypatch):
    rows = [db.row(id=1, nature="junk", images="a"), db.row(id=2, nature="content", images="b")]
    r1, r2 = tmp_path / "d1", tmp_path / "d2"
    name = tr.cache_name(rows, (r1,))
    assert tr.cache_name(rows, (r1,)) == name
    assert tr.cache_name(rows, (r1, r2)) != name, "adding --extra-decided-dir changes cache key"
    assert tr.cache_name(rows[:1], (r1,)) != name
    assert tr.cache_name([rows[0], db.row(id=2, nature="junk", images="b")], (r1,)) != name
    monkeypatch.setattr(tr, "CACHE_VERSION", tr.CACHE_VERSION + 1)
    assert tr.cache_name(rows, (r1,)) != name
    monkeypatch.setattr(tr, "CLIP_REVISION", "0" * 40)
    assert "_000000000000_" in tr.cache_name(rows, (r1,))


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
    decided = tmp_path / question_store.DECIDED
    _folder(decided, "u1", json.dumps({"unit_kind": "block", "text": ""}).encode("utf-8"))
    rows = [db.row(id=1, nature="junk", images="u1")]
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(tr.ort, "InferenceSession", lambda *_a, **_kw: _FakeClip())

    target = tr.CacheTarget(cache_dir, tmp_path / "clip.onnx")
    assert tr.cached_rows((decided,), rows, target).text.tolist() == [""]
    (decided / "u1" / "info.json").write_bytes(json.dumps({"unit_kind": "block", "text": "원작작화"}).encode("utf-8"))
    assert tr.cached_rows((decided,), rows, target).text.tolist() == [""]
    assert tr.cached_rows((decided,), rows, target._replace(rebuild=True)).text.tolist() == ["원작작화"]


@budget(load="fs", seconds=2.0)
def test_main_passes_rebuild_cache_flag_to_cached_rows(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    cfg_path = config_file(tmp_path, cfg)
    clip_path = tmp_path / "clip.onnx"
    clip_path.write_bytes(b"fake")
    seen_rebuild = []
    rows = [_row(1, "s1", "junk", images="u1")]
    loaded = tr.LoadedRows(rows, rows, tr.IndexData([], []))
    c = _cached(np.array([1], dtype=np.int64), np.ones((1, DIM), dtype=np.float32))

    monkeypatch.setattr(tr, "hf_hub_download", lambda **_kw: str(clip_path))
    monkeypatch.setattr(tr, "load_rows", lambda _cfg, **_kw: loaded)

    def fake_cached_rows(_roots, _rows, target):
        seen_rebuild.append(target.rebuild)
        return c

    monkeypatch.setattr(tr, "cached_rows", fake_cached_rows)
    monkeypatch.setattr(tr, "tabular", lambda *_a: np.zeros((1, 32), dtype=np.float32))
    monkeypatch.setattr(tr, "evaluate", lambda *_a: None)

    assert tr.main(["--config", str(cfg_path), "--cache", str(tmp_path / "cache")]) == 0
    assert tr.main(["--config", str(cfg_path), "--cache", str(tmp_path / "cache"), "--rebuild-cache"]) == 0
    assert seen_rebuild == [False, True]


def _row(i, series, nature, **cols):
    return db.row(
        id=i,
        series_key=series,
        nature=nature,
        determiner="claude",
        command=cols.get("command"),
        decided_at=cols.get("decided_at", "2026-01-01"),
        images=cols.get("images"),
        key_value=cols.get("key_value", KEY),
    )


def _drow(i, series, nature, *, images=None):
    return decision_store.DecisionRow(
        id=i,
        series_key=series,
        nature=nature,
        determiner="claude",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by=None,
        resolves=None,
        images=images,
        decided_at="2026-01-01",
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=None,
    )


def _rows(spans):
    return np.array([(1000, 1000 + s) if s >= 0 else (-1, -1) for s in spans], dtype=np.int32)


def _cached(ids, emb, *, text=None, span=100, unit_kind="block"):
    n = len(ids)
    return tr.Cached(
        np.asarray(ids, dtype=np.int64),
        np.full((n, 11), 0.5, dtype=np.float32),
        np.tile(np.array([[1000, max(span, 50)]], dtype=np.int32), (n, 1)),
        np.array([unit_kind] * n, dtype=object),
        np.array(["last"] * n, dtype=object),
        np.array([None] * n, dtype=object),
        np.array(text if text is not None else [""] * n, dtype=object),
        np.ones(n, dtype=np.int8),
        _rows([span] * n),
        np.full(n, 5000, dtype=np.int32),
        np.full(n, -1, dtype=np.int32),
        tr.object_array([((0, 10),)] * n),
        np.ones(n, dtype=np.int32),
        np.zeros(n, dtype=np.int8),
        np.zeros(n, dtype=np.int8),
        np.asarray(emb, dtype=np.float32),
    )


@budget()
def test_tabular_reads_the_index_and_the_current_words():
    rows = [_row(1, "s1", "content", images="u1")]
    cp = tr.corpus(_cached([1], np.zeros((1, DIM)), text=["join our discord"]), rows, NO_WORDS)
    words = ocr.word_lists(base_cfg()["junk"])
    idx_own = decision_store.index_of([_drow(1, "s1", "content", images="u1")], [(1, "signature", KEY, None)])
    idx_with_junk = decision_store.index_of(
        [_drow(1, "s1", "content", images="u1"), _drow(2, "s2", "junk")],
        [(1, "signature", KEY, None), (2, "signature", KEY, None)],
    )
    without = tr.tabular(cp, idx_own, words)
    with_import = tr.tabular(cp, idx_with_junk, words)
    assert without[0, -4] == 64.0
    assert with_import[0, -4] == 0.0
    assert with_import[0, -2] == 1.0
    assert tr.tabular(cp, idx_own, NO_WORDS)[0, 25] != without[0, 25]


@budget()
def test_corpus_marks_d61_eligible_norm_height_rest_and_no_context():
    rows = [
        _row(i, "s1", "junk", images=f"u{i}", command=cmd)
        for i, cmd in enumerate([None, *tr.REWRITE_SOURCES, None, None, None])
    ]
    c = _cached(range(7), np.zeros((7, DIM)))
    # Row 0: 1000x100 -> eligible; Row 1: 720x1400 -> norm_h 1944 > 1600 -> ineligible;
    # Row 2: 1000x1125 (1600px strip fitted) -> norm_h 1125 <= 1600 -> eligible;
    # Row 3: rest=1 -> ineligible; Row 4: leaf -> eligible; Row 5: page_end -> eligible; Row 6: probe -> ineligible.
    c = c._replace(
        unit_kind=np.array(["block", "block", "block", "block", "leaf", "page_end", "probe"], dtype=object),
        size=np.array(
            [[1000, 100], [720, 1400], [1000, 1125], [1000, 100], [1000, 2000], [1000, 200], [1000, 100]],
            dtype=np.int32,
        ),
        rows=_rows([100, 1400, 1800, 100, -1, -1, 100]),
        unit_height=np.array([-1, -1, -1, -1, -1, -1, -1], dtype=np.int32),
        rest=np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.int8),
    )
    cp = tr.corpus(c, rows, NO_WORDS)
    assert cp.eligible.tolist() == [True, False, True, False, True, True, False]
    assert cp.junk_eligible.tolist() == [True, False, False, False, True, True, False], (
        "800-1600 px block (row 2, 1125 px) is eligible for Auto-KEEP but excluded from junk_eligible"
    )
    assert cp.acted_like[2]
    # Explicit stored unit_height overrides pixel size.
    cp_ov = tr.corpus(
        c._replace(unit_height=np.array([1700, 1200, -1, -1, -1, -1, -1], dtype=np.int32)), rows, NO_WORDS
    )
    assert cp_ov.eligible[:2].tolist() == [False, True]
    assert cp_ov.junk_eligible[:2].tolist() == [False, False]
    cp_edge = tr.corpus(
        c._replace(unit_height=np.array([800, 801, -1, -1, -1, -1, -1], dtype=np.int32)), rows, NO_WORDS
    )
    assert cp_edge.junk_eligible[:2].tolist() == [True, False]
    assert cp.no_context.tolist() == [False, True, True, True, False, False, False]
    ctx = tr.context(cp)
    assert (ctx[1:4] == -1).all()


@budget()
def test_corpus_marks_the_rows_auto_keep_acts_on():
    rows = [_row(i, "s1", "content", images=f"u{i}") for i in range(5)]
    c = _cached(range(5), np.zeros((5, DIM)), unit_kind="leaf")
    c = c._replace(chapters=np.array([0, 2, 3, -1, 1], dtype=np.int32))
    c = c._replace(keep_skipped=np.array([0, 0, 0, 0, 1], dtype=np.int8))
    assert tr.corpus(c, rows, NO_WORDS).acted_like.tolist() == [True, True, False, False, False]
    c = c._replace(
        unit_kind=np.array(["block", "probe", "block", "probe", "page_end"], dtype=object),
        chapters=np.zeros(5, dtype=np.int32),
        keep_skipped=np.zeros(5, dtype=np.int8),
    )
    assert tr.corpus(c, rows, NO_WORDS).acted_like.tolist() == [True, False, True, False, True]


@budget()
def test_a_row_whose_text_names_junk_is_not_acted_like():
    rows = [_row(i, "s1", "content", images=f"u{i}") for i in range(4)]
    words = ocr.WordLists(keywords=["discord", "chapter"], weak=["chapter"], paired=[], suppress=[])
    texts = ["the end", "join our discord", "next chapter", "asuracomic.net"]
    c = _cached(range(4), np.zeros((4, DIM)), text=texts, span=1000)
    assert tr.corpus(c, rows, words).acted_like.tolist() == [True, False, False, False], (
        "a listed word at any unit height or a pure-junk domain: Auto-KEEP holds the unit at runtime"
    )


@budget()
def test_corpus_labels_contains_junk_as_not_junk_not_content_and_outside_the_bank():
    rows = [_row(i, "s1", n, images=f"u{i}") for i, n in enumerate(("content", "junk", "contains junk"))]
    cp = tr.corpus(_cached(range(3), np.zeros((3, DIM))), rows, NO_WORDS)
    assert (cp.y.tolist(), cp.not_content.tolist(), cp.in_bank.tolist()) == ([0, 1, 0], [0, 1, 1], [True, True, False])


def _tiny_clip(path):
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


def quant_clip(path, dim):
    nodes = [
        helper.make_node("Flatten", ["pixel_values"], ["flat"], axis=1),
        helper.make_node("DynamicQuantizeLinear", ["flat"], ["q", "scale", "zero"]),
        helper.make_node("DequantizeLinear", ["q", "scale", "zero"], ["deq"]),
        helper.make_node("Slice", ["deq", "starts", "ends", "axes"], ["image_embeds"]),
    ]
    inits = [
        helper.make_tensor("starts", TensorProto.INT64, [1], [0]),
        helper.make_tensor("ends", TensorProto.INT64, [1], [dim]),
        helper.make_tensor("axes", TensorProto.INT64, [1], [1]),
    ]
    graph = helper.make_graph(
        nodes,
        "quant_clip",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [None, 3, 224, 224])],
        [helper.make_tensor_value_info("image_embeds", TensorProto.FLOAT, [None, dim])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def ranged_images():
    rng = np.random.default_rng(5)
    return rng.integers(0, 40, (224, 224, 3), dtype=np.uint8), rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)


@budget(load="fs")
def test_build_cache_embeds_each_image_alone(tmp_path):
    clip_path = tmp_path / "clip.onnx"
    quant_clip(clip_path, DIM)
    sess = ort.InferenceSession(str(clip_path), providers=["CPUExecutionProvider"])
    for name, rgb in zip(("a", "b"), ranged_images(), strict=True):
        (tmp_path / name).mkdir()
        Image.fromarray(rgb).save(tmp_path / name / "unit.png")
    c = tr.build_cache([db.row(id=1, images="a"), db.row(id=2, images="b")], tmp_path, sess)
    for i, rgb in enumerate(ranged_images()):
        alone = ml_scorer.embed_one(ml_scorer.clip_run(sess, "pixel_values", "image_embeds"), ml_scorer.prep_clip(rgb))
        assert np.array_equal(c.emb[i], alone.astype(np.float16).astype(np.float32))


def _synthetic():
    rng = np.random.default_rng(11)
    n = N_SERIES * PER
    y = (np.arange(n) % 2).astype(np.int8)
    natures = ["junk" if y[i] else "contains junk" if i % MARK_EVERY == 6 else "content" for i in range(n)]
    rows = [
        _row(
            i + 1,
            f"s{i // PER:02d}",
            natures[i],
            images=f"u{i}",
            decided_at=f"2026-01-{1 + i // PER:02d}",
        )
        for i in range(n)
    ]
    decs = [_drow(i + 1, f"s{i // PER:02d}", natures[i], images=f"u{i}") for i in range(n)]
    keys = [(i + 1, "signature", KEY, None) for i in range(n)]
    e = rng.standard_normal((n, DIM)).astype(np.float32)
    e[:, 0] += 3 * y
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    texts = [
        "read more at scans.com"
        if y[i]
        else "to be continued scans.com"
        if natures[i] == "contains junk"
        else "the end"
        for i in range(n)
    ]
    texts[::4] = [""] * len(texts[::4])
    c = _cached(np.arange(1, n + 1), e.astype(np.float16).astype(np.float32), text=texts)
    c = c._replace(stats=(c.stats + y[:, None]).astype(np.float32))
    return tr.LoadedRows(rows, rows, tr.IndexData(decs, keys)), c


@budget(seconds=30.0, load="pool")
def test_contains_junk_rows_are_trained_on_but_never_in_the_knn_bank(trained, monkeypatch):
    tmp_path, cache, loaded, cfg_path = trained
    c = tr.load_cache(next(cache.glob("*.npz")))
    marks = {e.tobytes() for e, r in zip(c.emb, loaded.train_rows, strict=True) if r["nature"] == "contains junk"}
    banks, queries = [], []
    real = tr.knn

    def spy(e_q, c_q, e_b, y_b, c_b):
        queries.append({e.tobytes() for e in e_q})
        banks.append({e.tobytes() for e in e_b})
        return real(e_q, c_q, e_b, y_b, c_b)

    monkeypatch.setattr(tr, "knn", spy)
    args = ["--config", str(cfg_path), "--cache", str(cache), "--out", str(tmp_path / "b"), *SEPARABLE_TARGETS]
    assert tr.main(args) == 0
    assert len(banks) == 3, "the evaluation's train and test rows, and the bundle"
    assert all(marks.isdisjoint(b) for b in banks), "the runtime bank holds content and junk only"
    assert marks <= queries[-1], "the bundle's head trains on them"


SEPARABLE_TARGETS = ("--junk-oof-target", "1.0", "--keep-oof-target", "1.0")


@pytest.fixture
def trained(tmp_path, monkeypatch):
    loaded, c = _synthetic()
    clip = tmp_path / "clip.onnx"
    _tiny_clip(clip)
    monkeypatch.setattr(tr, "hf_hub_download", lambda **_: str(clip))
    monkeypatch.setattr(tr, "load_rows", lambda _cfg, **_kw: loaded)
    cfg = site_cfg(tmp_path)
    cfg_path = config_file(tmp_path, cfg)
    decided = config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED
    cache = tmp_path / "cache"
    cache.mkdir()
    tr.save_cache(cache / tr.cache_name(loaded.train_rows, (decided,)), c)
    return tmp_path, cache, loaded, cfg_path


@budget(seconds=30.0, load="pool")
def test_main_writes_v3_bundle_and_reports_d61_and_a2(trained, capsys):
    tmp_path, cache, loaded, cfg_path = trained
    decided = config.abs_path(site_cfg(tmp_path)["paths"]["candidates"]) / question_store.DECIDED
    tr.save_cache(
        cache / tr.cache_name(loaded.train_rows, (decided, tmp_path)), tr.load_cache(next(cache.glob("*.npz")))
    )
    out = tmp_path / "clip_b32_v3"
    args = [
        "--config",
        str(cfg_path),
        "--cache",
        str(cache),
        "--out",
        str(out),
        "--extra-decided-dir",
        str(tmp_path),
        *SEPARABLE_TARGETS,
    ]
    assert tr.main(args) == 0
    manifest = json.loads((out / ml_scorer.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["feature_version"] == 3
    assert set(manifest) == set(ml_scorer.Manifest.__annotations__)
    assert ml_scorer.open_bundle(out, "clip_b32_v3").head.get_inputs()[0].shape[-1] == ml_features.HEAD_DIM
    assert (out / manifest["text_file"]).is_file()
    assert not out.with_name("clip_b32_v3.part").exists()
    report = capsys.readouterr().out
    assert "A2 leaf linear probe" in report
    assert "D6.1 block height breakdown" in report
    assert f"RESULTS, {ml_features.HEAD_DIM} inputs" in report


@budget(load="fs")
def test_main_refuses_an_existing_out(trained):
    tmp_path, cache, _, cfg_path = trained
    live = tmp_path / "clip_b32_v1"
    live.mkdir()
    (live / "manifest.json").write_text("{}", encoding="utf-8")
    assert tr.main(["--config", str(cfg_path), "--cache", str(cache), "--out", str(live)]) == 2
    assert (live / "manifest.json").read_text(encoding="utf-8") == "{}"
    (tmp_path / "clip_b32_v2.part").mkdir()
    assert tr.main(["--config", str(cfg_path), "--cache", str(cache), "--out", str(tmp_path / "clip_b32_v2")]) == 2


@budget(seconds=30.0, load="pool")
def test_main_exits_1_on_a_refused_bundle(trained, monkeypatch):
    tmp_path, cache, _, cfg_path = trained

    def refuse(folder, want_id):
        msg = f"ML manifest model_id {want_id!r} refused in {folder}"
        raise ValueError(msg)

    monkeypatch.setattr(tr.ml_scorer, "open_bundle", refuse)
    out = tmp_path / "clip_b32_v2"
    assert tr.main(["--config", str(cfg_path), "--cache", str(cache), "--out", str(out)]) == 1
    assert not out.exists()
    assert not out.with_name("clip_b32_v2.part").exists()


@budget(seconds=30.0, load="pool")
def test_main_exits_1_on_a_parity_failure(trained, monkeypatch):
    _, cache, _, cfg_path = trained

    def fail(*_):
        msg = "ONNX parity failed: 1.0"
        raise tr.ParityError(msg)

    monkeypatch.setattr(tr, "check_parity", fail)
    assert tr.main(["--config", str(cfg_path), "--cache", str(cache)]) == 1


@budget(seconds=30.0, load="pool")
def test_main_exits_1_on_a_text_parity_failure(trained, monkeypatch):
    tmp_path, cache, _, cfg_path = trained
    monkeypatch.setattr(tr.ml_features, "text_score", lambda *_: 0.5)
    out = tmp_path / "clip_b32_v4"
    assert tr.main(["--config", str(cfg_path), "--cache", str(cache), "--out", str(out), *SEPARABLE_TARGETS]) == 1
    assert not out.exists()


@budget(load="pure")
def test_compare_counts_errors_at_the_base_heads_counts():
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.int8)
    base = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    new = np.array([0.1, 0.2, 0.5, 0.15, 0.6, 0.7, 0.95, 0.9])
    every = np.ones(8, dtype=bool)
    not_content = np.r_[1, y[1:]].astype(np.int8)  # row 0: contains junk
    line = tr.compare(tr.Compared(new, base, y, not_content, every, every), junk_t=0.75, keep_t=0.35)
    assert line == (
        "Equal-count vs the 40-input head: keep errors at 3 auto-keeps 1 (40-input 2); "
        "junk errors at 2 auto-junks 1 (40-input 1)"
    )


@budget(seconds=30.0, load="pool")
def test_evaluation_index_leaves_out_only_the_test_series(trained, monkeypatch):
    _, cache, _, cfg_path = trained
    indexed = []
    real = tr.decision_store.index_of

    def spy(decs, keys):
        indexed.append(list(decs))
        return real(decs, keys)

    monkeypatch.setattr(tr.decision_store, "index_of", spy)
    assert tr.main(["--config", str(cfg_path), "--cache", str(cache)]) == 0
    assert len(indexed) == 1, "without --out the full index is not built"
    assert {d.series_key for d in indexed[0]} == {f"s{i:02d}" for i in range(16)}


@budget(seconds=30.0, load="pool")
def test_the_bundle_is_built_on_every_index_row(trained, monkeypatch):
    tmp_path, cache, _, cfg_path = trained
    indexed = []
    real = tr.decision_store.index_of

    def spy(decs, keys):
        indexed.append(list(decs))
        return real(decs, keys)

    monkeypatch.setattr(tr.decision_store, "index_of", spy)
    out = tmp_path / "clip_b32_v3"
    assert tr.main(["--config", str(cfg_path), "--cache", str(cache), "--out", str(out), *SEPARABLE_TARGETS]) == 0
    assert len(indexed) == 2
    assert {d.series_key for d in indexed[1]} == {f"s{i:02d}" for i in range(N_SERIES)}


@budget(load="fs")
def test_main_exits_2_on_a_bad_config(tmp_path):
    assert tr.main(["--config", str(tmp_path / "missing.yaml")]) == 2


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
    bank = _clustered(rng, 6, 20, 32, 0.15)
    ser = np.array([f"s{i % 9}" for i in range(len(bank))], dtype=object)
    y = (rng.random(len(bank)) < 0.4).astype(np.int8)
    verdicts = ["junk" if v else "keep" for v in y.tolist()]
    queries = np.vstack([bank[:40], _clustered(rng, 30, 20, 32, 0.15)])
    q_ser = np.array([f"s{i % 11}" for i in range(len(queries))], dtype=object)
    codes, _ = decision_store.series_codes(np.concatenate([ser, q_ser]))
    got = ml_features.knn_matrix(queries, codes[len(ser) :], bank, y, codes[: len(ser)])
    want = np.array([_old_knn(q, s, bank, verdicts, ser.tolist()) for q, s in zip(queries, q_ser, strict=True)])
    assert np.abs(got - want).max() <= 1e-5
    assert got[:, 4].max() >= 2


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
    codes, _ = decision_store.series_codes(np.array([*bank_ser, "own"], dtype=object))
    got = ml_features.knn_matrix(q, codes[-1:], bank, np.array(bank_y, dtype=np.int8), codes[:-1])
    want = _old_knn(q[0], "own", bank, ["junk" if v else "keep" for v in bank_y], bank_ser)
    assert np.allclose(got[0], want, atol=1e-6)


@budget()
def test_keep_lines_judge_every_threshold_on_the_acted_like_test_rows():
    oof = np.r_[np.linspace(0.0, 1.0, 30), np.linspace(0.0, 0.9, 30)]
    y = np.r_[(np.linspace(0.0, 1.0, 30) > 0.5), np.zeros(30)].astype(np.int8)
    split = tr.OofSplit(
        oof,
        y,
        y,
        np.ones(60, dtype=bool),
        np.r_[np.ones(30, dtype=bool), np.zeros(30, dtype=bool)],
        np.ones(60, dtype=bool),
    )
    probs = np.array([0.1, 0.3, 0.6, 0.8, 0.1, 0.1])
    y_te = np.array([0, 0, 1, 1, 1, 1], dtype=np.int8)
    al_te = np.array([True, True, True, True, False, False])
    lines = tr.keep_lines(split, probs, y_te, al_te, 0.99)
    today = lines[-1]
    assert today.label.startswith("today")
    assert today.threshold == tr.pick_threshold_low(oof, y, tr.TODAY_KEEP)
    run = [line for line in lines if line.run]
    assert len(run) == 1
    assert run[0].threshold == tr.pick_threshold_low(oof[:30], y[:30], 0.99)
    for line in lines:
        want = int(((probs <= line.threshold) & al_te).sum())
        assert line.hits == want
        assert line.ok == int(((probs <= line.threshold) & al_te & (y_te == 0)).sum())
    assert today.hits > run[0].hits


@budget()
def test_report_uses_junk_eligible_for_auto_junk_and_eligible_for_auc_and_today(capsys):
    n = 60
    # Rows 0..39: block <=800 (junk_eligible=True); rows 40..59: block 800-1600 (eligible=True, junk_eligible=False).
    y_tr = np.r_[np.zeros(20), np.ones(20), np.zeros(20)].astype(np.int8)
    oof_tr = np.r_[np.linspace(0.0, 0.4, 20), np.linspace(0.6, 0.95, 20), np.full(20, 0.99)]
    el_tr = np.ones(n, dtype=bool)
    je_tr = np.r_[np.ones(40, dtype=bool), np.zeros(20, dtype=bool)]
    mark = np.arange(n) == 5  # contains junk, kept
    not_content = np.where(mark, 1, y_tr).astype(np.int8)
    split = tr.OofSplit(oof_tr, y_tr, not_content, el_tr, el_tr, je_tr)

    c = _cached(np.arange(1, n + 1), np.zeros((n, DIM)))
    cp = tr.Corpus(
        c,
        np.array(["block"] * n, dtype=object),
        np.array([KEY] * n, dtype=object),
        np.array(["s1"] * n, dtype=object),
        y_tr,
        not_content,
        ~mark,
        el_tr,
        el_tr,
        el_tr,
        np.zeros(n, dtype=bool),
        je_tr,
    )
    tr.report("48 inputs", cp, split, oof_tr, (0.995, 0.95))
    text = capsys.readouterr().out
    assert "eligible=60, junk_eligible=40" in text
    assert "--- Auto-JUNK on JUNK-ELIGIBLE unseen-series items ---" in text
    # With 20 misranked 800-1600 false positives (p=0.99) excluded from junk_eligible, all 20 junk <=800 pass at 100%.
    assert "OOF>= 99.5% (t=0.6000) |   20/  20 (100.00%" in text
    assert "today 95.0%" in text
    # AUC sees eligible (including the 20 misranked 800-1600 rows), so Eligible AUC < 1.0.
    auc_line = next(line for line in text.splitlines() if "Test ROC-AUC" in line)
    assert "Eligible: 1.00000" not in auc_line
    run = next(line for line in text.splitlines() if "OOF>= 95.0%" in line and "run target" in line)
    assert "  19/  20 (95.00%" in run
    assert "1 err, 1 contains junk" in run
    assert "block:19/20" in run
    tr.report_block_heights(cp, oof_tr, 0.6, 0.4)
    assert "Auto-KEEP 19/20" in capsys.readouterr().out, "a kept contains junk block is an error"


@budget(seconds=30.0, load="pool")
def test_write_bundle_passes_junk_eligible_to_thresholds(trained, monkeypatch):
    tmp_path, cache, _, cfg_path = trained
    seen_masks: list[tuple[np.ndarray, np.ndarray]] = []
    seen_labels: list[tuple[np.ndarray, np.ndarray]] = []
    real_thresholds = tr.thresholds

    def spy_thresholds(split, targets):
        seen_masks.append((split.junk_eligible.copy(), split.acted_like.copy()))
        seen_labels.append((split.y, split.not_content))
        return real_thresholds(split, targets)

    real_corpus = tr.corpus
    flipped: list[np.ndarray] = []

    def wrap_corpus(*args):
        cp = real_corpus(*args)
        je = cp.junk_eligible.copy()
        assert cp.eligible[0]
        assert cp.acted_like[0]
        assert je[0]
        je[0] = False
        flipped.append(je)
        return cp._replace(junk_eligible=je)

    monkeypatch.setattr(tr, "corpus", wrap_corpus)
    monkeypatch.setattr(tr, "thresholds", spy_thresholds)
    out = tmp_path / "clip_b32_je"
    assert tr.main(["--config", str(cfg_path), "--cache", str(cache), "--out", str(out), *SEPARABLE_TARGETS]) == 0
    assert seen_masks, "thresholds called during evaluate and write_bundle"
    assert np.array_equal(seen_masks[-1][0], flipped[0]), "write_bundle passed cp.junk_eligible"
    assert all((nc != y).any() for y, nc in seen_labels), "each caller passes not_content: contains junk is an error"
    assert seen_masks[-1][1][0], "write_bundle kept cp.acted_like[0] True"


@budget(load="db")
def test_load_rows_excludes_no_train_and_dedups_dual_key(tmp_path):
    cfg = site_cfg(tmp_path)
    with db.connect(cfg) as conn, db.transaction(conn):
        for s, nature, img, tags in (
            ("S1", "junk", "shared", (decision_store.NO_TRAIN,)),
            ("S2", "content", "shared", ()),
            ("S3", "junk", "own", ()),
            ("S4", "contains junk", "cj", ()),
            ("S5", "contains junk", None, ()),
            ("S6", "contains junk", "cj-out", (decision_store.NO_TRAIN,)),
        ):
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=s,
                    nature=nature,
                    determiner="claude",
                    decided_at="2026-11-01T00:00:00+00:00",
                    keys=(
                        decision_store.KeySpec("signature", KEY),
                        decision_store.KeySpec("signature", "a1b2c3d4e5f60718|1.0"),
                    ),
                    tags=tags,
                    images=img,
                ),
            )
        # Historical unsignable sliver without no-train, inserted directly past upsert's guard.
        sliver_id = int(
            db.one_row(
                conn,
                """INSERT INTO decision
                    (series_key, nature, determiner, tags, images, decided_at)
                VALUES ('S7', 'junk', 'claude', '{}', 'sliver-img', '2026-11-01T00:00:00+00:00')
                RETURNING id""",
                (),
            )[0]
        )
        conn.execute(
            """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value, unit_height)
            VALUES (%s, 'S7', TRUE, 'signature', '0f0f0f0f0f0f0f0f|0.01', NULL)""",
            (sliver_id,),
        )
    loaded = tr.load_rows(cfg)
    assert len(loaded.rows) == 7, "DISTINCT ON (d.id) keeps 1 row per decision"
    assert [r["images"] for r in loaded.train_rows] == ["own", "cj"], (
        "contains junk trains; no-image, no-train, and unsignable sliver rows do not"
    )
    assert len(loaded.index_data.decisions) == 7, "index keeps all active non-ML decisions"
