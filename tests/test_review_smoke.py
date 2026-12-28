"""scripts/review_smoke.py."""

import io
import json
import os
import subprocess
import zipfile
from contextlib import closing
from pathlib import Path

import pytest
from PIL import Image

from manga_pipeline import config, db, settings
from manga_pipeline.junk import decision_store, ocr, propose, question_store, segment
from scripts import review_smoke

from tests import base_cfg, pg
from tests.builders import AT, adopted, config_file
from tests.timing import budget

OK = "ok: 4 turn(s), 10 s, 42000 tokens, start 12000, peak 16000 of 1000000, reads 2, shown 0"  # a real line


def unit(cfg, conn, n, text, verdict):
    """Add a question showing text at strip rows 0-50, decided verdict (None: undecided); return its id."""
    return placed(cfg, conn, n, (text, (0, 50)), verdict)


TILES = (
    0x0F0F0F0F0F0F0F0F,
    0xF0F0F0F0F0F0F0F0,
    0x00FF00FF00FF00FF,
    0xFF00FF00FF00FF00,
    0x3333333333333333,
)


def placed(cfg, conn, n, shown, verdict):
    """Add a question showing (text, strip rows), decided verdict (None: undecided); return its id."""
    text, rows = shown
    key_val = f"{TILES[n - 1]:016x}|0.7"
    with db.transaction(conn):
        qid = db.one_row(
            conn,
            """INSERT INTO question (series_key, key_kind, key_value, reasons, folder, created_at, meta)
            VALUES (%s, 'signature', %s, '["r"]', %s, %s, %s) RETURNING id""",
            (review_smoke.SERIES, key_val, f"f{n}", AT, json.dumps({"unit_kind": "block"})),
        )[0]
    folder = question_store.folder(cfg, f"f{n}")
    folder.mkdir(parents=True)
    info = {
        "series": review_smoke.SERIES,
        "unit_kind": "block",
        "reasons": ["r"],
        "text": text,
        "chapters": 3,
        "position": {"chapter": 1, "page": 0, "rows": list(rows), "box": None},
    }
    (folder / "info.json").write_bytes(json.dumps(info).encode())
    if verdict is not None:
        nature = "content" if verdict == "keep" else verdict
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=review_smoke.SERIES,
                    nature=nature,
                    determiner="claude",
                    decided_at=AT,
                    keys=(decision_store.KeySpec("signature", key_val),),
                ),
            )
    return qid


@pytest.mark.parametrize(
    ("result", "verdicts", "outcome"),
    [
        (OK, ("junk", "keep", "keep"), (True, False)),
        (OK, ("keep", "keep", "keep"), (False, True)),  # a verdict miss: run again
        (OK, ("junk", "junk", "keep"), (False, True)),  # a featureless unit junked: a verdict miss
        (OK, ("junk", "keep", None), (False, True)),
        (OK, ("junk", None, "keep"), (False, True)),  # the ornament left undecided: a verdict miss
        (OK.replace("reads 2", "reads 1"), ("junk", "keep", "keep"), (False, False)),  # read too few images
        (OK.replace("ok: 4 turn(s),", "error: claude exited 1;"), ("junk", "keep", "keep"), (False, False)),
        (
            f"{OK.replace('ok: 4 turn(s),', 'error: claude exited 1;')}; stderr: boom, shown bad",
            ("junk", "keep", "keep"),
            (False, False),
        ),
    ],
)
@budget(load="db", seconds=10)
def test_the_smoke_passes_on_an_ok_review_that_read_both_and_judged_each_right(tmp_path, result, verdicts, outcome):
    credit, ornament, localization = verdicts
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        unit(cfg, conn, 1, " ".join(review_smoke.CREDIT), credit)
        placed(cfg, conn, 2, ("", review_smoke.ORNAMENT), ornament)  # the ornament: no text, at its rows
        unit(cfg, conn, 3, " ".join(review_smoke.LOCALIZATION), localization)
        with db.transaction(conn):
            conn.execute("INSERT INTO meta (key, value) VALUES ('junk-review.last_result', %s)", (result,))
    lines, passed, verdict_miss = review_smoke.judge(cfg)
    assert (passed, verdict_miss) == outcome, lines
    assert f"review: {result}" in lines, "the result line is printed"


@budget()
def test_a_verdict_miss_runs_it_once_more_and_a_second_miss_fails(monkeypatch):
    answers = iter([(["first"], False, True), (["second"], False, True)])
    monkeypatch.setattr(review_smoke, "attempt", lambda _machine, _model, _run: next(answers))
    assert review_smoke.smoke(base_cfg(), "m", print) == (["first", "a verdict missed: run again", "second"], False)
    answers = iter([(["first"], False, False)])
    assert review_smoke.smoke(base_cfg(), "m", print) == (["first"], False), "any other failure is not run again"


@budget(load="db", seconds=10)
def test_an_unexpected_candidate_fails_the_smoke(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        unit(cfg, conn, 1, " ".join(review_smoke.CREDIT), "junk")
        placed(cfg, conn, 2, ("", review_smoke.ORNAMENT), "keep")
        unit(cfg, conn, 3, " ".join(review_smoke.LOCALIZATION), "keep")
        unit(cfg, conn, 4, "", "keep")  # textless but not at the ornament's rows: another candidate
        with db.transaction(conn):
            conn.execute("INSERT INTO meta (key, value) VALUES ('junk-review.last_result', %s)", (OK,))
    lines, passed, verdict_miss = review_smoke.judge(cfg)
    assert (passed, verdict_miss) == (False, False), "the fixture opens exactly its 3 candidates"
    assert "other questions: content" in lines


@budget()
def test_the_scratch_config_holds_the_test_login_and_every_path_under_its_folder(tmp_path):
    folder = tmp_path / "smoke"
    folder.mkdir()
    machine = base_cfg()
    cfg = config.load_machine(review_smoke.scratch_config(machine, folder), env={})
    assert dict(cfg["database"]) == {**review_smoke.LOGIN, "name": review_smoke.DATABASE}, "the test server only"
    paths = {k: str(v) for k, v in cfg["paths"].items() if k not in {"kavita_path_map", "ml_models"}}
    assert paths, "it has paths"
    assert all(Path(v).is_relative_to(folder) for v in paths.values()), paths
    assert cfg["paths"]["ml_models"] == config.abs_path(machine["paths"]["ml_models"]).as_posix()
    assert Path(cfg["logging"]["dir"]).is_relative_to(folder)


@budget(load="db", seconds=30)
def test_a_failed_run_leaves_no_scratch_database_or_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(review_smoke, "DATABASE", f"mp_test_smoke_{os.getpid()}")  # not a hand run's
    monkeypatch.setattr(review_smoke.fleet, "store", lambda _conn, _cfg: None)  # the test machine's tools are no tools
    seen = []
    models = []

    def fail(cfg_path, args):
        seen.append(Path(cfg_path).parent)
        models.append(settings.load(config.load_machine(cfg_path, env={}))["junk"]["claude_model"])
        msg = f"{args} failed"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="process"):
        review_smoke.attempt(adopted(tmp_path), "claude-x", fail)
    assert models == ["claude-x"], "the commands read the model given, from the scratch database"
    assert not seen[0].exists(), "the scratch folder is removed"
    with closing(pg.connect(db.MAINTENANCE_DATABASE)) as conn:
        left = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (review_smoke.DATABASE,)).fetchone()
    assert left is None, "the scratch database is dropped"


@budget()
def test_the_commands_get_the_token_alone_of_the_pipelines_variables(monkeypatch, tmp_path):
    monkeypatch.setenv(review_smoke.TOKEN, "from the environment")
    monkeypatch.setenv(f"{config.ENV_PREFIX}_DATABASE_HOST", "the pipeline's server")
    monkeypatch.setenv("SMOKE_OTHER", "kept")
    monkeypatch.setenv(f"{config.ENV_PREFIX.lower()}_database_name", "the pipeline's")
    got = {}
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: got.update(argv=argv, env=kw["env"], check=kw["check"]))
    review_smoke.command(tmp_path / "config.yaml", ["process"], "the machine's")
    assert [k for k in got["env"] if k.startswith(config.ENV_PREFIX)] == [review_smoke.TOKEN], (
        "no other MANGA_PIPELINE_ variable reaches a command: the scratch config alone says where it works"
    )
    assert got["env"][review_smoke.TOKEN] == "the machine's", "the token is the machine config's"
    assert got["check"] is False, "a failed command is judged from what it recorded, not raised"
    assert got["env"]["SMOKE_OTHER"] == "kept", "every other variable is kept: Python and Claude need them"
    assert got["argv"][-3:] == ["--config", str(tmp_path / "config.yaml"), "process"], "the scratch config's command"


@budget()
def test_a_machine_that_cannot_start_claude_is_refused_before_anything_is_built(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(review_smoke, "smoke", lambda *_a: pytest.fail("nothing runs"))
    cfg: config.Config = {**base_cfg(), "junk": {**base_cfg()["junk"], "claude_token": "  "}}
    assert review_smoke.main(["--model", "m", "--config", str(config_file(tmp_path, cfg))]) == 2, (
        "a blank token: preflight's Claude check"
    )
    assert "junk.claude_token" in capsys.readouterr().err


@budget(load="db")
def test_review_smoke_chapter_through_segment_seams_propose(tmp_path: Path) -> None:
    cfg = adopted(tmp_path)
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    paths: list[Path] = []
    names: list[str] = []
    sizes: list[tuple[int, int]] = []
    with zipfile.ZipFile(io.BytesIO(review_smoke.chapter_cbz(1))) as zf:
        for name in sorted(zf.namelist()):
            data = zf.read(name)
            p = pages_dir / name
            p.write_bytes(data)
            with Image.open(io.BytesIO(data)) as im:
                sizes.append(im.size)
            paths.append(p)
            names.append(name)

    seg = segment.segment_chapter(paths, names, sizes, layout="strip")
    assert seg.units, "chapter_cbz(1) must produce segmented units"
    assert seg.canvas_seams.blank.shape[0] == seg.cv.height

    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            act_id = decision_store.new_act(conn, "review_smoke_test", AT)
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=review_smoke.SERIES,
                    nature="junk",
                    determiner="human",
                    decided_at=AT,
                    keys=(decision_store.KeySpec("signature", review_smoke.band_key()),),
                    command="review_smoke",
                ),
                act_id=act_id,
            )
        decisions = decision_store.Decisions(conn, review_smoke.SERIES)

    empty_words: ocr.WordLists = {"keywords": [], "weak": [], "paired": [], "suppress": []}
    res = propose.run(
        seg.cv,
        seg.units,
        decisions,
        propose.ProposeOptions(
            words=empty_words,
            blank_rows=seg.canvas_seams.blank,
            qr_fn=lambda _arr: [],
        ),
    )
    judged_junk = [uid for uid, j in res.lookup.judgements.items() if j.nature == "junk"]
    assert judged_junk, "smoke band must match its decided junk signature"
    assert any(propose.REASON_BESIDE_TAKEN in p.reasons for p in res.proposals.values()), (
        "ornament rule line below the decided band must be proposed as beside_taken"
    )
