"""The one-off backfill of migrate.py's OK marks into the reviewed tag (plan junk-tags, step 2)."""

import json
from contextlib import closing

import pytest

from manga_pipeline import db
from manga_pipeline.junk import redecide, store
from scripts.human_review import backfill_reviewed, marks, refresh, server

from tests.builders import adopted, one
from tests.timing import budget

AT = "2026-11-25T00:00:00+00:00"
KEYS = ("0f0f0f0f0f0f0f0f|0.7", "f0f0f0f0f0f0f0f0|0.7", "00ff00ff00ff00ff|0.7")  # >= 32 bits apart


def decide(conn, tile, verdict):
    with db.transaction(conn):
        store.upsert(
            conn,
            [
                {
                    "series_key": "S",
                    "kind": "block",
                    "key": tile,
                    "verdict": verdict,
                    "decider": "claude",
                    "decided_at": AT,
                    "source": None,
                }
            ],
        )
    return one(conn, "SELECT max(id) FROM junk_decision")


def uid(tile):
    return refresh.unit_id(("S", "block", refresh.md5(tile)))


def mark(kind, verdict, note=""):
    return {"mark": kind, "verdict": verdict, "decider": "claude", "at": AT, "note": note}


@pytest.fixture
def site(tmp_path):
    """Units: KEYS[0] junk with an OK on junk, KEYS[1] flipped to keep since its OK, KEYS[2] a Later; 1 unknown OK."""
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        decide(conn, KEYS[0], "junk")
        redecide.redecide(conn, [decide(conn, KEYS[1], "junk")], "keep", AT)
        decide(conn, KEYS[2], "keep")
        review = server.check_folder(cfg)
        review.mkdir()
        file = review / marks.FILE
        file.write_text(
            json.dumps(
                {
                    uid(KEYS[0]): mark("ok", "junk", "credit page"),
                    uid(KEYS[1]): mark("ok", "junk"),
                    uid(KEYS[2]): mark("later", "keep", "unsure"),
                    "gone": mark("ok", "keep"),
                }
            ),
            encoding="utf-8",
        )
        yield cfg, conn, file


def reviewed_count(conn):
    return one(conn, "SELECT count(*) FROM junk_decision WHERE 'reviewed' = ANY(tags)")


@budget(load="db", seconds=10)
def test_an_ok_on_its_verdict_is_tagged_the_rest_listed_as_later(site):
    cfg, conn, file = site
    outcome = backfill_reviewed.backfill(cfg, dry_run=False)
    tagged = one(conn, "SELECT id FROM junk_decision WHERE 'reviewed' = ANY(tags)")
    assert outcome.tagged == {uid(KEYS[0]): tagged}, "the OK whose unit's active decision holds its verdict is tagged"
    assert outcome.listed == {
        uid(KEYS[1]): "verdict now keep, OK was on junk",
        "gone": "no active decision",
    }, "an OK on another verdict and one with no active decision are listed"
    assert len(outcome.tagged) + len(outcome.listed) == outcome.read == 3, "tagged + listed = the ok marks read"
    after = marks.read(file)
    assert after[uid(KEYS[0])]["mark"] is None, "a tagged OK leaves marks.json, its note kept alone"
    assert after[uid(KEYS[0])]["note"] == "credit page", "with its note"
    assert after[uid(KEYS[1])]["mark"] == "later", "a listed OK is kept as Later"
    assert after[uid(KEYS[1])]["note"] == "was OK at verdict junk.", "noted with the verdict it was made on"
    assert after[uid(KEYS[2])] == mark("later", "keep", "unsure"), "another mark is left as it is"
    assert after["gone"]["mark"] == "later", "an OK with no active decision is kept as Later too"


@budget(load="db", seconds=10)
def test_a_rerun_and_a_dry_run_write_nothing_more(site):
    cfg, conn, file = site
    before = file.read_bytes()
    outcome = backfill_reviewed.backfill(cfg, dry_run=True)
    assert (len(outcome.tagged), len(outcome.listed)) == (1, 2), "a dry run sorts the marks the same"
    assert (reviewed_count(conn), file.read_bytes()) == (0, before), "and writes nothing"
    backfill_reviewed.backfill(cfg, dry_run=False)
    after = file.read_bytes()
    again = backfill_reviewed.backfill(cfg, dry_run=False)
    assert again.read == 0, "no ok mark is left to read"
    assert (reviewed_count(conn), file.read_bytes()) == (1, after), "a rerun changes nothing"


@budget(load="db", seconds=10)
def test_main_prints_the_listed_and_the_counts_and_refuses_a_bad_marks_file(site, capsys, monkeypatch):
    cfg, _, file = site
    monkeypatch.setattr(backfill_reviewed.config, "load", lambda _path: cfg)
    assert backfill_reviewed.main(["--dry-run"]) == 0, "a dry run exits 0"
    out = capsys.readouterr().out
    assert "listed gone: no active decision" in out, "each listed unit is printed with why"
    assert out.endswith("3 ok marks: 1 would be tagged reviewed, 2 would be listed (kept as Later)\n"), "the counts"
    file.write_text("[]", encoding="utf-8")
    assert backfill_reviewed.main([]) == 2, "a marks.json that is no marks file is refused"
    assert "refused, nothing written" in capsys.readouterr().err, "it says why"


@budget(load="db", seconds=10)
def test_a_recount_that_does_not_add_up_writes_nothing(site, monkeypatch):
    cfg, conn, file = site
    before = file.read_bytes()
    real = marks.read

    def lossy(path, *, old_ok=False):
        read = real(path, old_ok=old_ok)
        del read["gone"]  # a reader that loses an ok mark: the file still holds it
        return read

    monkeypatch.setattr(backfill_reviewed.marks, "read", lossy)
    with pytest.raises(RuntimeError, match="recount: 3 ok marks"):
        backfill_reviewed.backfill(cfg, dry_run=False)
    assert (reviewed_count(conn), file.read_bytes()) == (0, before), "the tags are rolled back, marks.json untouched"


@budget(load="db", seconds=10)
def test_a_rerun_after_a_failed_marks_write_finishes(site, monkeypatch):
    cfg, conn, file = site

    def broken(path, marks_):
        del path, marks_
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(backfill_reviewed.marks, "write", broken)
    with pytest.raises(OSError, match="disk full"):
        backfill_reviewed.backfill(cfg, dry_run=False)
    monkeypatch.undo()
    assert reviewed_count(conn) == 1, "the tags were committed before marks.json"
    again = backfill_reviewed.backfill(cfg, dry_run=False)
    assert (len(again.tagged), len(again.listed), reviewed_count(conn)) == (1, 2, 1), "a rerun tags nothing more"
    assert all(m["mark"] != marks.OK for m in marks.read(file).values()), "and writes marks.json"


@budget(load="db", seconds=10)
def test_a_tag_that_did_not_land_fails_the_recount_and_no_marks_file_is_nothing_to_do(site, monkeypatch):
    cfg, conn, file = site
    before = file.read_bytes()

    def lost(conn, ids, *, on):
        del conn, ids, on
        return []  # a write that did not land

    monkeypatch.setattr(backfill_reviewed.reviewed, "set_reviewed", lost)
    with pytest.raises(RuntimeError, match="not active with the tag"):
        backfill_reviewed.backfill(cfg, dry_run=False)
    assert file.read_bytes() == before, "marks.json untouched"
    monkeypatch.undo()
    file.unlink()
    assert backfill_reviewed.backfill(cfg, dry_run=False) == (0, {}, {}), "no marks.json: no ok mark to backfill"
    assert (reviewed_count(conn), file.exists()) == (0, False), "and nothing written"
