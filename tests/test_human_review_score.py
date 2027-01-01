"""The review tool's ML scores v3 over `decision`, `decision_key`, and `embedding`."""

import gc
import hashlib
import json
import weakref
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import config, db
from manga_pipeline.junk import decision_store, ml_features, ml_scorer, question_store
from scripts.human_review import refresh, score, server

from tests import base_cfg
from tests.builders import AT, add_series, adopted
from tests.test_junk_ml import _FakeClipSession, _FakeHeadSession, _make_bundle
from tests.timing import budget

META = score.Meta(model_id="clip_a", trained_at="t", keep_threshold=0.1, junk_threshold=0.9)
SIG = "0f0f0f0f0f0f0f0f|0.7"


def _write_unit(folder: Path, *, unit_kind: str = "block", command: str | None = None, text: str = "discord") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 120), "white").save(folder / "unit.png")
    if command is None:
        info = {
            "series": "S",
            "unit_kind": unit_kind,
            "ground": "own",
            "zone": "last",
            "reasons": ["keyword"],
            "text": text,
            "wording": None,
            "unit_height": 120 if unit_kind == "block" else None,
            "chapters": 2,
            "position": {"chapter": 1, "page": 0, "rows": [0, 120], "box": None, "height": 1000},
            "removed": [{"start": 120, "end": 220, "label": "removed 120:220 decision 1"}],
            "cited": [],
            "page_end": None,
            "semantic_own_series": False,
        }
        (folder / "info.json").write_text(json.dumps(info), encoding="utf-8")


class _BatchHead(_FakeHeadSession):
    def run(self, _outs, feed):
        arr = feed["input"]
        self.seen_shape = arr.shape
        self.inputs.append(arr.copy())
        n = arr.shape[0]
        return [np.ones(n, dtype=np.int64), np.tile([1.0 - self.prob, self.prob], (n, 1)).astype(np.float32)]


@budget(load="fs")
@pytest.mark.parametrize(("where", "zone"), [("head", "first"), ("tail", "last")])
def test_a_legacy_piece_of_an_end_zone_is_read_as_a_block_of_that_zone(tmp_path, where, zone):
    _write_unit(tmp_path, command="junk decide")
    info = {"kind": "piece", "position": {"where": where, "rows": [0, 120]}}
    (tmp_path / "info.json").write_text(json.dumps(info), encoding="utf-8")
    got = score.read_inputs(tmp_path)
    assert (got.unit_kind, got.zone, got.page_end) == ("block", zone, None)


@budget(load="pure")
def test_ml_of_reports_v3_statuses_for_signature_and_non_signature():
    assert server.ml_of(None, "template", "junk", "own", META)["status"] == "not_scorable"
    assert server.ml_of(None, "wording", "junk", "own", META)["status"] == "not_scorable"
    assert server.ml_of(None, "signature", "junk", "none", META)["status"] == "no_image"
    assert server.ml_of(None, "signature", "junk", "own", META)["status"] == "pending"
    err: score.Entry = {"source": "own:d1", "error": "boom"}
    assert server.ml_of(err, "signature", "junk", "own", META)["status"] == "error"

    hi: score.Entry = {"source": "own:d1", "prob": 0.95, "lin": 0.8, "gate": True}
    assert server.ml_of(hi, "signature", "junk", "own", META)["status"] == "agrees"
    assert server.ml_of(hi, "signature", "content", "own", META)["status"] == "disagrees"
    assert server.ml_of(hi, "signature", "content", "own", META)["ml_verdict"] == "junk"
    assert server.ml_of(hi, "signature", "contains junk", "own", META)["status"] == "undecided"

    lo: score.Entry = {"source": "own:d1", "prob": 0.05, "lin": 0.1, "gate": True}
    assert server.ml_of(lo, "signature", "content", "own", META)["status"] == "agrees"
    assert server.ml_of(lo, "signature", "content", "own", META)["ml_verdict"] == "content"
    assert server.ml_of(lo, "signature", "junk", "own", META)["status"] == "disagrees"

    mid: score.Entry = {"source": "own:d1", "prob": 0.5, "lin": 0.5, "gate": True}
    assert server.ml_of(mid, "signature", "junk", "own", META)["status"] == "undecided"
    assert server.ml_of(mid, "signature", "junk", "own", META)["ml_verdict"] == "undecided"


@budget(load="fs")
def test_scorer_is_disabled_noop_when_ml_model_empty(tmp_path):
    cfg = base_cfg()
    scorer = score.Scorer(cfg, tmp_path / "review", dict)
    assert scorer.state() == score.State(None, off=True, done=False, error="")
    assert scorer.scores() == {}
    assert scorer.once() == 0
    assert scorer.rescore(("S", "signature", "0" * 32)) is None


@budget(load="fs")
def test_score_file_read_write_and_validation(tmp_path):
    path = tmp_path / score.FILE
    assert score.read(path, "clip_a") == {}
    entries: dict[str, score.Entry] = {
        "u1": {"source": "own:d1", "prob": 0.95, "lin": 0.88, "gate": True},
        "u2": {"source": "recovered", "error": "ValueError: bad"},
    }
    score.write(path, META, entries)
    assert score.read(path, "clip_a") == entries
    assert score.read(path, "other_model") == {}
    path.write_text(json.dumps({"model_id": "clip_a", "scores": {"u1": {"bad": 1}}}), encoding="utf-8")
    with pytest.raises(score.ScoresError):
        score.read(path, "clip_a")


@budget(load="fs")
def test_image_of_prefers_own_then_twin_then_recovered(tmp_path):
    root = tmp_path / "candidates"
    recovered = tmp_path / "recovered"
    for dest in (root / "decided" / "own1", root / "twin1", recovered / "u1"):
        dest.mkdir(parents=True)
        Image.new("RGB", (10, 10), "white").save(dest / "unit.png")
    assert score.image_of(root, recovered, "own1", "twin1", "u1") == score.Found("own:own1", root / "decided" / "own1")
    assert score.image_of(root, recovered, None, "twin1", "u1") == score.Found("twin:twin1", root / "twin1")
    assert score.image_of(root, recovered, None, None, "u1") == score.Found("recovered", recovered / "u1")
    assert score.image_of(root, recovered, None, None, "missing") is None


@budget(load="db", seconds=15)
def test_scorer_once_and_rescore_with_empty_bank_and_rewrite_context(tmp_path, monkeypatch):
    base = adopted(tmp_path)
    models_dir = tmp_path / "ml-models"
    _make_bundle(models_dir, model_id="clip_hr")
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(models_dir)},
        "junk": {**base["junk"], "ml_model": "clip_hr"},
    }

    head = _BatchHead(0.95)
    monkeypatch.setattr(
        ml_scorer, "_cpu_session", lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else head
    )
    review_dir = server.check_folder(cfg)
    review_dir.mkdir(parents=True, exist_ok=True)
    decided = config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED
    _write_unit(decided / "d1", unit_kind="block")
    _write_unit(decided / "d2", unit_kind="leaf", command="rewrite crop-page")

    with closing(db.connect(cfg)) as conn:
        add_series(conn, "S")
        with db.transaction(conn):
            r1 = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="claude",
                    decided_at=AT,
                    keys=(decision_store.KeySpec("signature", SIG),),
                    images="d1",
                ),
            )
            r2 = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="content",
                    determiner="human",
                    decided_at=AT,
                    keys=(decision_store.KeySpec("signature", "0f0f0f0f0f0f0f00|0.7"),),
                    command="rewrite crop-page",
                    images="d2",
                ),
            )
        assert r1.decision_id is not None
        assert r2.decision_id is not None

    scorer = score.Scorer(cfg, review_dir, dict)
    assert scorer.once() == 2
    saved = score.read(review_dir / score.FILE, "clip_hr")
    assert len(saved) == 2
    assert all(e.get("prob") == pytest.approx(0.95) for e in saved.values())
    assert all(e.get("gate") is True for e in saved.values())

    # Rewrite row's 7 context features must be all -1.0 (unknown).
    ctx_start = ml_features.TABULAR_DIM + 1 + ml_features.KNN_DIM
    ctx_end = ctx_start + ml_features.CONTEXT_DIM
    real_batch = [inp for inp in head.inputs if inp.shape[0] == 2]
    assert real_batch
    assert np.all(real_batch[0][1, ctx_start:ctx_end] == -1.0)

    # Incremental once() skips already-scored fresh entries.
    assert scorer.once() == 0

    # rescore() scores 1 unit immediately.
    unit = refresh.unit_key("S", "signature", hashlib.md5(SIG.encode(), usedforsecurity=False).hexdigest(), 1)
    entry = scorer.rescore(unit)
    assert entry is not None
    assert entry.get("prob") == pytest.approx(0.95)

    # Non-signature keys are excluded by UNIT_ROW and skipped by rescore() without scoring.
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            r3 = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="human",
                    decided_at=AT,
                    keys=(
                        decision_store.KeySpec("signature", "0000ffff0000ffff|1.0"),
                        decision_store.KeySpec("wording", "translator credit page", unit_height=200),
                    ),
                    images="d1",
                ),
            )
        assert r3.decision_id is not None
        wording_unit = refresh.unit_key(
            "S", "wording", hashlib.md5(b"translator credit page", usedforsecurity=False).hexdigest(), r3.decision_id
        )
        assert conn.execute(score.UNIT_ROW, wording_unit).fetchall() == []
    before_calls = len(head.inputs)
    assert scorer.rescore(wording_unit) is None
    assert len(head.inputs) == before_calls


@budget(load="db", seconds=15)
def test_the_model_is_loaded_only_to_score_and_held_only_during_a_pass(tmp_path, monkeypatch):
    base = adopted(tmp_path)
    models_dir = tmp_path / "ml-models"
    _make_bundle(models_dir, model_id="clip_hr")
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(models_dir)},
        "junk": {**base["junk"], "ml_model": "clip_hr"},
    }
    sessions = []

    def session(path, _threads):
        made = _FakeClipSession() if path.name == "clip.onnx" else _BatchHead(0.95)
        sessions.append(weakref.ref(made))
        return made

    def held():
        gc.collect()  # a caught error's traceback holds its frames
        return [s() for s in sessions if s() is not None]

    monkeypatch.setattr(ml_scorer, "_cpu_session", session)
    embeddings, loads = decision_store.embeddings, []

    def counted(*args):
        loads.append(args)
        return embeddings(*args)

    monkeypatch.setattr(decision_store, "embeddings", counted)
    review_dir = server.check_folder(cfg)
    review_dir.mkdir(parents=True, exist_ok=True)

    first = score.Scorer(cfg, review_dir, dict)
    assert first.once() == 0
    assert len(loads) == 1, "the first pass loads the model with nothing to score too"
    meta = first.state().meta
    assert meta is not None, "the page shows the model's thresholds from the first pass on"
    assert first.once() == 0
    assert len(loads) == 1, "a later pass without jobs loads no model"
    assert held() == [], "no model is held after a pass"

    _write_unit(config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED / "d1")
    with closing(db.connect(cfg)) as conn:
        add_series(conn, "S")
        with db.transaction(conn):
            written = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="junk",
                    determiner="claude",
                    decided_at=AT,
                    keys=(decision_store.KeySpec("signature", SIG),),
                    images="d1",
                ),
            )
    assert written.decision_id is not None

    def broken(*_args):
        msg = "boom"
        raise RuntimeError(msg)

    with monkeypatch.context() as m:
        m.setattr(score, "score_jobs", broken)
        with pytest.raises(RuntimeError, match="boom"):
            first.once()
    assert held() == [], "a failed pass holds no model"
    with monkeypatch.context() as m:
        m.setattr(decision_store, "embeddings", broken)
        with pytest.raises(RuntimeError, match="boom"):
            first.once()
    assert first.once() == 1, "the pass after a failed one scores"
    assert held() == [], "no model is held after a pass that scored"

    unit = refresh.unit_key(
        "S", "signature", hashlib.md5(SIG.encode(), usedforsecurity=False).hexdigest(), written.decision_id
    )
    entry = first.rescore(unit)
    assert entry is not None, "a recovery after a pass is scored"
    assert entry.get("prob") == pytest.approx(0.95)
    assert held() == [], "no model is held after a recovery"
