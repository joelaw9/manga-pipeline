"""The review tool's one-off migration of the old tool's files (plan human-review, Plan B, step 1a)."""

import json
from contextlib import closing

import pytest

from manga_pipeline import config, db
from manga_pipeline.junk import redecide, store
from scripts.human_review import marks, migrate, refresh

from tests.builders import adopted, one
from tests.timing import budget

AT = "2026-11-25T00:00:00+00:00"
KEY = "0f0f0f0f0f0f0f0f|0.7"


def decide(conn, verdict, decider="import", tile=KEY):
    with db.transaction(conn):
        store.upsert(
            conn,
            [
                {
                    "series_key": "S",
                    "kind": "block",
                    "key": tile,
                    "verdict": verdict,
                    "decider": decider,
                    "decided_at": AT,
                    "source": None,
                }
            ],
        )
    return one(conn, "SELECT max(id) FROM junk_decision")


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        yield cfg, conn, tmp_path / "old"


def old_tool(folder, marks_=None, translations=None, recovered=()):
    folder.mkdir()
    if marks_ is not None:
        (folder / migrate.OLD_MARKS).write_text(json.dumps(marks_), encoding="utf-8")
    if translations is not None:
        (folder / migrate.OLD_TRANSLATIONS).write_text(json.dumps(translations), encoding="utf-8")
    for did in recovered:
        (folder / "recovered" / str(did)).mkdir(parents=True)
        (folder / "recovered" / str(did) / "unit.png").write_bytes(f"png {did}".encode())


def uid(tile=KEY):
    return refresh.unit_id(("S", "block", refresh.md5(tile)))


@budget(load="db", seconds=5)
def test_a_mark_moves_to_its_unit_with_the_verdict_it_was_made_on(site):
    cfg, conn, old = site
    first = decide(conn, "junk")
    act = redecide.redecide(conn, [first], "keep", AT)  # the unit's decision is now another id, verdict keep
    del act
    old_tool(old, {str(first): {"action": "ok", "note": "n"}})
    migrate.migrate(cfg, old)
    got = marks.read(config.abs_path(cfg["paths"]["review"]) / marks.FILE, old_ok=True)
    assert got[uid()]["verdict"] == "junk", "the mark keeps the verdict of the row it was made on: changed since"
    assert (got[uid()]["mark"], got[uid()]["note"], got[uid()].get("decision")) == ("ok", "n", first)


@budget(load="db", seconds=5)
def test_a_flip_mark_becomes_later_with_its_note(site):
    cfg, conn, old = site
    did = decide(conn, "junk")
    old_tool(old, {str(did): {"action": "flip", "note": "logo"}})
    migrate.migrate(cfg, old)
    got = marks.read(config.abs_path(cfg["paths"]["review"]) / marks.FILE, old_ok=True)[uid()]
    assert got["mark"] == "later", "a flip the old tool queued and never ran is kept as Later"
    assert "flip" in got["note"], "the note says it was a flip"
    assert "logo" in got["note"], "the note keeps the person's own note"


@budget(load="db", seconds=5)
def test_two_ids_of_one_unit_keep_the_newest(site, capsys):
    cfg, conn, old = site
    first = decide(conn, "junk")
    redecide.redecide(conn, [first], "keep", AT)
    second = one(conn, "SELECT max(id) FROM junk_decision")
    old_tool(
        old,
        {str(first): {"action": "flag", "note": "old"}, str(second): {"action": "ok", "note": "new"}},
        {str(first): {"english": "a"}, str(second): {"english": "b"}},
        [first, second],
    )
    counts = migrate.migrate(cfg, old)
    review = config.abs_path(cfg["paths"]["review"])
    assert counts == {"marks": 1, "translations": 1, "recovered": 1}, "1 unit: 1 of each"
    assert marks.read(review / marks.FILE, old_ok=True)[uid()]["note"] == "new", "the newest id's mark is kept"
    translations = json.loads((review / migrate.TRANSLATIONS).read_text(encoding="utf-8"))
    assert translations == {uid(): {"english": "b"}}, "the newest id's translation is kept, by unit"
    image = (review / migrate.RECOVERED / uid() / "unit.png").read_bytes()
    assert image == f"png {second}".encode(), "the newest id's recovered folder is kept, by unit"
    assert f"{first} and {second}" in capsys.readouterr().out, "each pair is printed"


@budget(load="db", seconds=5)
def test_an_id_with_no_row_refuses_all(site):
    cfg, conn, old = site
    did = decide(conn, "junk")
    old_tool(old, {str(did): {"action": "ok", "note": ""}, "999999": {"action": "ok", "note": ""}})
    with pytest.raises(migrate.RefusedError, match="999999"):
        migrate.migrate(cfg, old)
    assert not (config.abs_path(cfg["paths"]["review"]) / marks.FILE).exists(), "nothing is written"


@budget(load="db", seconds=5)
def test_existing_marks_are_not_overwritten(site):
    cfg, conn, old = site
    did = decide(conn, "junk")
    old_tool(old, {str(did): {"action": "ok", "note": ""}})
    review = config.abs_path(cfg["paths"]["review"])
    review.mkdir(parents=True)
    (review / marks.FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(migrate.RefusedError, match="already there"):
        migrate.migrate(cfg, old)
