"""The review tool's ML scores stub (Phase 5 / D5.7): disabled cleanly until Phase 6 ML retrain."""

import json

import pytest
from PIL import Image

from manga_pipeline import config
from scripts.human_review import score, server

from tests.timing import budget

META = score.Meta(model_id="clip_a", trained_at="t", keep_threshold=0.1, junk_threshold=0.9)


@budget(load="pure")
def test_ml_of_reports_not_scorable_while_disabled_in_phase_5():
    assert server.ml_of(None, "own", None) == {
        "status": "not_scorable",
        "ml_verdict": None,
        "prob": None,
        "lin_prob": None,
    }


@budget(load="fs")
def test_scorer_is_disabled_noop_in_phase_5(tmp_path):
    cfg = config.load()
    scorer = score.Scorer(cfg, tmp_path / "review", dict)
    assert scorer.state() == score.State(None, off=True, done=True, error="")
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
