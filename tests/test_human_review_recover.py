"""The review tool's recovery (plan human-review, Plan B, step 1b): the files tried, the folder written whole."""

import json
from contextlib import closing

from PIL import Image

from manga_pipeline import config, db
from manga_pipeline.junk import ocr, store
from scripts.human_review import recover

from tests.builders import add_chapter, add_series, one, site_cfg
from tests.timing import budget

KEY = "0f0f0f0f0f0f0f0f|0.7"


@budget(load="db")
def test_cited_downloads_come_first_then_the_samples_files(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        series = add_series(conn, "S")
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = 'S' WHERE id = %s", (series,))
            store.upsert(
                conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": KEY,
                        "verdict": "keep",
                        "decider": "claude",
                        "decided_at": "2026-11-25T00:00:00+00:00",
                        "source": None,
                    }
                ],
            )
            decision = one(conn, "SELECT id FROM junk_decision")
        cited = add_chapter(conn, series, "c1", download_path="downloads/S/c1.cbz")
        with db.transaction(conn):
            edit = {"strip_removed": [{"decision": decision, "start": 10, "end": 20}, {"decision": "x"}]}
            conn.execute("INSERT INTO chapter_edit (chapter_id, edit) VALUES (%s, %s)", (cited, json.dumps(edit)))
            for identity in ("c1", "c2"):
                conn.execute(
                    """INSERT INTO published_file (library_path, series_id, identity, state, origin, original)
                    VALUES (%s, %s, %s, 'confirmed', 'pipeline', %s)""",
                    (f"library/S/{identity}.cbz", series, identity, f"retention/S/{identity}.cbz"),
                )
        unit = recover.Unit(decision, "S", "block", KEY, "keep", "claude")
        with closing(db.read_only(cfg)) as ro, ro.transaction():
            got = recover.sources(cfg, ro, unit, [("S", "c2"), ("S", "c1")])
        local = config.to_local
        assert [(s.identity, s.kind, s.path, s.rows) for s in got] == [
            ("c1", "download", local(cfg, "downloads/S/c1.cbz"), (10, 20)),
            ("c1", "original", local(cfg, "retention/S/c1.cbz"), (10, 20)),
            ("c2", "library", local(cfg, "library/S/c2.cbz"), None),
            ("c2", "original", local(cfg, "retention/S/c2.cbz"), None),
            ("c1", "library", local(cfg, "library/S/c1.cbz"), None),
        ], "the edit's download and original with its rows, then each sample's files (a keep: library first), once each"

        junk = unit._replace(verdict="junk")
        with closing(db.read_only(cfg)) as ro, ro.transaction():
            kinds = [s.kind for s in recover.sources(cfg, ro, junk, [("S", "c2")])]
        assert "library" not in kinds, "a junk unit is not in the library files: their originals only"


@budget(load="fs")
def test_a_recovered_folder_is_replaced_whole(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device: "scan by x")
    recoverer = recover.Recoverer(site_cfg(tmp_path, built=False), tmp_path / "review")
    unit = recover.Unit(1, "S", "block", KEY, "keep", "claude")
    source = recover.Source("S", "c1", "original", tmp_path / "c1.cbz", None, "strip", None)
    found = recover.Found(
        Image.new("RGB", (40, 20), "black"), Image.new("RGB", (40, 60), "white"), {"where": "tail"}, "strip tail"
    )
    dest = recoverer.folder / "u1"
    recoverer.write(unit, dest, found, source)
    (dest / "stray.txt").write_text("from an earlier recovery", encoding="utf-8")
    meta = recoverer.write(unit._replace(decider=store.ML), dest, found._replace(note="again"), source)
    assert sorted(p.name for p in dest.iterdir()) == ["context.png", "info.json", "meta.json", "unit.png"], (
        "the folder is the new one whole: nothing of the earlier one left"
    )
    assert meta["note"] == "again", "with the new note"
    assert not meta["eligible_for_decided"], "an ML decision's recovered images are never backfill's"
    assert json.loads((dest / "info.json").read_text(encoding="utf-8"))["text"] == "scan by x", "OCR text kept"
    assert [p.name for p in recoverer.folder.iterdir()] == ["u1"], "no part or old folder left beside it"


@budget(load="db")
def test_a_unit_no_file_shows_is_not_recovered(tmp_path):
    cfg = site_cfg(tmp_path)
    recoverer = recover.Recoverer(cfg, tmp_path / "review")
    outcome = recoverer.recover(
        recover.Unit(1, "S", "block", KEY, "keep", "claude"), [], use_suwayomi=False, force=False
    )
    assert outcome == recover.Outcome(ok=False, note="no chapter file of the unit was found"), "says why"
    assert not recoverer.folder.exists(), "nothing written"
