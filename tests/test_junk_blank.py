"""`junk blank` (SPEC "Junk decisions", decision commands; junk/blank.py): a named box made a badge decision."""

from contextlib import closing

import pytest

from manga_pipeline import config, db, intake, process, workflow
from manga_pipeline.junk import blank, candidates, ocr, store

from tests.builders import run_part
from tests.test_junk_stage import INK_AT, INK_BOX, Site, inked_cbz
from tests.timing import budget

BOX = ",".join(
    map(str, (INK_AT[0] + INK_BOX[0], INK_AT[1] + INK_BOX[1], INK_AT[0] + INK_BOX[2], INK_AT[1] + INK_BOX[3]))
)


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device: "")
    s = Site(tmp_path, monkeypatch)
    s.download("Alpha", 2, inked_cbz(2, {1, 2}))
    run_part(s.cfg, intake)
    run_part(s.cfg, process)
    return s


def chapter_id(site):
    return site.rows("SELECT id FROM chapter")[0][0]


def digest_of(lines):
    (line,) = [x for x in lines if x.startswith("digest: ")]
    return line.split()[1]


@budget(load="db", seconds=20)
def test_a_proposal_finds_the_mark_and_its_record_writes_1_badge_decision_with_its_images(site):
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None)
    lines = blank.propose(site.cfg, args)
    assert any(x.startswith("found 2 times in the chapter: page 1 (1), page 2 (1)") for x in lines), lines
    with closing(db.connect(site.cfg)) as conn:
        act, out = blank.record(site.cfg, conn, args, digest_of(lines))
        row = db.one_row(conn, "SELECT * FROM junk_decision WHERE kind = 'badge'")
    assert (row["verdict"], row["decider"], row["series_key"], row["source"]) == (
        "junk",
        "human",
        "Alpha",
        "junk blank",
    )
    assert f"junk act {act}: undo it with junk undo {act}" in out, out
    folder = config.abs_path(site.cfg["paths"]["candidates"]) / candidates.DECIDED / row["images"]
    assert {p.name for p in folder.iterdir()} >= {"unit.png", "context.png", "info.json"}, "its kept images"


@budget(load="db", seconds=20)
def test_a_stale_digest_or_a_recorded_badge_is_refused(site):
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None)
    digest = digest_of(blank.propose(site.cfg, args))
    with closing(db.connect(site.cfg)) as conn:
        with pytest.raises(workflow.Refused, match="stale"):
            blank.record(site.cfg, conn, args, "0" * 16)
        blank.record(site.cfg, conn, args, digest)
    with pytest.raises(workflow.Refused, match="recorded already"):
        blank.propose(site.cfg, args)
    with closing(db.connect(site.cfg)) as conn:
        assert store.Decisions(conn, "Alpha").badges(), "the 1 badge stays"


@budget(load="db", seconds=20)
@pytest.mark.parametrize(
    ("where", "box", "fill", "why"),
    [
        ("{c}", BOX, None, "strip series"),
        ("{c}:9", BOX, None, "no content page"),
        ("{c}:1", BOX, "1,2", "R,G,B"),
        ("{c}:1", "10,10,5,40", None, "past its left"),
    ],
)
def test_a_box_that_names_no_badge_is_refused(site, where, box, fill, why):
    with pytest.raises(workflow.Refused, match=why):
        blank.propose(site.cfg, blank.parse(where.format(c=chapter_id(site)), box, fill))
