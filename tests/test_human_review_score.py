"""The review tool's ML scores (plan human-review, Plan B, step 1b): serving's score, the file, the image picked."""

import json

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import config, db
from manga_pipeline.junk import candidates, ml_features, ml_scorer, store
from scripts import train_junk_ml as tr
from scripts.human_review import score, server

from tests.test_junk_ml import WORDS, _bank, _FakeClipSession, _FakeHeadSession, _make_bundle
from tests.timing import budget

KEY = "0000000000000000|1.0"
META = score.Meta(model_id="clip_a", trained_at="t", keep_threshold=0.1, junk_threshold=0.9)


def unit_folder(folder, info=None):
    """Write a unit folder: a unit.png with some ink, and info.json when given."""
    folder.mkdir(parents=True)
    rgb = np.full((60, 120, 3), 240, dtype=np.uint8)
    rgb[20:40, 30:90] = 10
    Image.fromarray(rgb).save(folder / "unit.png")
    if info is not None:
        (folder / "info.json").write_text(json.dumps(info), encoding="utf-8")
    return folder


INFO = {
    "position": {"where": "tail", "rows": [500, 560], "height": 900},
    "text": "Join our Discord!",
    "reason": "credit",
    "removed": [{"start": 400, "end": 450}],
    "chapters": 7,
}


def decision_row(source=None, decision_id=1):
    return db.row(
        id=decision_id, series_key="S", kind="block", key=KEY, digest="d", source=source, images="d1", verdict="junk"
    )


@pytest.fixture
def heads(tmp_path, monkeypatch):
    """Return (cfg, bundle, head) of a test bundle whose head records every input row."""
    head = _FakeHeadSession(0.5)
    monkeypatch.setattr(
        ml_scorer, "_cpu_session", lambda path, _threads: _FakeClipSession() if path.name == "clip.onnx" else head
    )
    base = config.load()
    cfg: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(tmp_path / "models")},
        "junk": {**base["junk"], "ml_model": "clip_hr_parity"},
    }
    folder = _make_bundle(tmp_path / "models", model_id="clip_hr_parity")
    return cfg, ml_scorer.open_bundle(folder, "clip_hr_parity"), head


@budget(load="fs")
def test_a_unit_is_scored_as_serving_scores_it(tmp_path, heads):
    cfg, bundle, head = heads
    folder = unit_folder(tmp_path / "u", INFO)
    model = score.Model(bundle, _bank(), store.index_of([]), WORDS)
    got = score.score_jobs(model, [score.Job("u1", decision_row(), score.Found(score.RECOVERED, folder))])
    ours = head.inputs[-1]

    with Image.open(folder / "unit.png") as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    inp = ml_scorer.ScoreInput(
        "block", KEY, "S", rgb, "tail", is_joined=False, text=INFO["text"], rows=(500, 560), height=900,
        removed=((400, 450),), chapters=7,
    )  # fmt: skip
    served = ml_scorer.score(cfg, _bank(), store.index_of([]), WORDS, inp)
    assert np.array_equal(ours, head.inputs[-1]), "the head's input is serving's, feature for feature"
    assert got["u1"].get("prob") == served.prob, "the stored probability is serving's, unrounded"
    assert got["u1"]["source"] == score.RECOVERED, "a score names the image it was made from"


@budget(load="fs")
def test_a_rewrite_decision_holds_its_context_unknown_and_a_bad_image_is_an_error(tmp_path, heads):
    _, bundle, head = heads
    folder = unit_folder(tmp_path / "u", INFO)
    model = score.Model(bundle, _bank(), store.index_of([]), WORDS)
    job = score.Job("u1", decision_row(source=score.REWRITE_SOURCES[0]), score.Found(score.RECOVERED, folder))
    score.score_jobs(model, [job])
    ctx = head.inputs[-1][0, -ml_features.CONTEXT_DIM - 1 : -1]
    assert ctx.tolist() == [-1.0] * ml_features.CONTEXT_DIM, "a rewrite's --decide row: context unknown, as training"

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "unit.png").write_bytes(b"not a png")
    got = score.score_jobs(model, [score.Job("u2", decision_row(), score.Found(score.RECOVERED, broken))])
    assert "error" in got["u2"], "an unreadable image is stored as its error, not scored"


@budget(load="pure")
def test_rewrite_sources_are_the_trainers():
    assert score.REWRITE_SOURCES == tr.REWRITE_SOURCES, "the rows whose context is unknown are training's"


@budget(load="fs")
@pytest.mark.parametrize("info", [INFO, {"text": "x"}, None], ids=["strip", "page", "no-info"])
def test_a_folder_is_read_as_training_reads_it(tmp_path, info):
    root = tmp_path / "decided"
    unit_folder(root / "d1", info)
    ours = score.read_inputs(root / "d1")
    prepped = tr.prep_row(db.row(id=1, images="d1"), root)
    assert prepped is not None, "a readable folder"
    theirs = prepped.unit
    assert (ours.where, ours.text, ours.has_info, ours.rest, tuple(ours.removed)) == (
        theirs.where,
        theirs.text,
        theirs.has_info,
        theirs.rest,
        tuple(theirs.removed),
    ), "position, text, info and removed ranges as training reads them"
    assert (ours.rows or (-1, -1), ours.height or -1, -1 if ours.chapters is None else ours.chapters) == (
        theirs.rows,
        theirs.height,
        theirs.chapters,
    ), "rows, height and chapters as training reads them (None for its -1)"
    assert ml_features.pixels(ours.rgb) == theirs.pix, "the same pixels"


@budget(load="fs")
def test_the_file_keeps_1_models_scores(tmp_path):
    path = tmp_path / score.FILE
    assert score.read(path, "clip_a") == {}, "no file: no scores"
    scores = {
        "u1": score.Entry(source="own:d1", prob=0.5, lin=0.25, gate=True),
        "u2": score.Entry(source="x", error="e"),
    }
    score.write(path, META, scores)
    assert score.read(path, "clip_a") == scores, "written and read back whole"
    assert score.read(path, "clip_b") == {}, "another model's scores are dropped whole"
    assert not list(tmp_path.glob("*.part")), "written through a .part"

    path.write_text(json.dumps({**META, "scores": {"u1": {"source": "own:d1", "prob": 1}}}), encoding="utf-8")
    with pytest.raises(score.ScoresError, match="u1"):
        score.read(path, "clip_a")
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(score.ScoresError, match="no scores file"):
        score.read(path, "clip_b")


@budget(load="fs")
def test_a_unit_shows_its_own_images_then_its_twins_then_recovered_ones(tmp_path):
    root, recovered = tmp_path / "candidates", tmp_path / "recovered"
    unit_folder(root / candidates.DECIDED / "own")
    unit_folder(root / "twin")
    unit_folder(recovered / "u1")
    assert score.image_of(root, recovered, "own", "twin", "u1") == score.Found(
        "own:own", (root / candidates.DECIDED / "own").resolve()
    ), "a decision's own kept images first"
    assert score.image_of(root, recovered, "gone", "twin", "u1") == score.Found(
        "twin:twin", (root / "twin").resolve()
    ), "a missing own folder: its twin's"
    assert score.image_of(root, recovered, None, None, "u1") == score.Found(score.RECOVERED, recovered / "u1"), (
        "neither: the recovered images"
    )
    assert score.image_of(root, recovered, "../recovered/u1", None, "u2") is None, "a name never leaves its root"


@budget(load="pure")
@pytest.mark.parametrize(
    ("entry", "kind", "image", "status"),
    [
        (None, "cut", "none", "not_scorable"),
        (None, "block", "none", "no_image"),
        (None, "block", "own", "pending"),
        (score.Entry(source="own:d1", error="OSError"), "block", "own", "error"),
        (score.Entry(source="own:d1", prob=0.95, lin=0.5, gate=True), "block", "own", "agrees"),
        (score.Entry(source="own:d1", prob=0.05, lin=0.5, gate=True), "block", "own", "disagrees"),
        (score.Entry(source="own:d1", prob=0.5, lin=0.5, gate=True), "block", "own", "undecided"),
    ],
)
def test_the_page_is_told_each_units_ml_state(entry, kind, image, status):
    assert server.ml_of(entry, kind, "junk", image, META)["status"] == status, f"a junk decision's state: {status}"


@budget(load="pure")
def test_a_unit_is_scored_again_after_a_failure_or_for_another_image():
    scored = score.Entry(source="own:d1", prob=0.5, lin=0.5, gate=True)
    assert score.stale(None, "own:d1"), "no score: scored"
    assert not score.stale(scored, "own:d1"), "a score of the image shown: kept"
    assert score.stale(scored, score.RECOVERED), "another image shown: scored again"
    assert score.stale(score.Entry(source="own:d1", error="OSError"), "own:d1"), "a failed score: tried again"
