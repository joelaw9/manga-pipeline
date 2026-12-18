"""`junk blank` (SPEC "Junk decisions", decision commands; junk/blank.py): a named box made a badge decision."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from manga_pipeline import config, db, intake, process, workflow
from manga_pipeline.junk import blank, candidates, ocr, store

from tests.builders import run_part
from tests.pages import manga_page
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
def test_a_box_on_art_is_refused_unless_filled(site):
    with pytest.raises(
        workflow.Refused, match=r"mark lies on art here .* give --fill"
    ):  # the page's art rings the mark
        blank.propose(site.cfg, blank.parse(f"{chapter_id(site)}:1", BOX, None, None))
    lines = blank.propose(site.cfg, blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0"))
    assert any(x.startswith("on page 1: box ") and " fill 0,0,0 " in x for x in lines), (
        f"painted with its fill: {lines}"
    )


@budget(load="db", seconds=20)
def test_a_proposal_finds_the_mark_and_its_record_writes_1_badge_decision_with_its_images(site):
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0")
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
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0")
    digest = digest_of(blank.propose(site.cfg, args))
    with closing(db.connect(site.cfg)) as conn:
        with pytest.raises(workflow.Refused, match="stale"):
            blank.record(site.cfg, conn, args, "0" * 16)
        blank.record(site.cfg, conn, args, digest)
    with pytest.raises(workflow.Refused, match="already blanks this mark"):
        blank.propose(site.cfg, args)
    with pytest.raises(workflow.Refused, match="already blanks this mark"):
        blank.propose(
            site.cfg, blank.parse(f"{chapter_id(site)}:2", BOX, None, "255,0,0")
        )  # another fill: still the mark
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
        blank.propose(site.cfg, blank.parse(where.format(c=chapter_id(site)), box, None, fill))


@budget(load="db", seconds=20)
def test_a_badge_written_between_the_proposal_rebuilt_and_its_transaction_is_refused(site, monkeypatch):
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0")
    digest = digest_of(blank.propose(site.cfg, args))
    real, calls = blank.state, []

    def state(conn, key):
        calls.append(key)
        return real(conn, key) if len(calls) == 1 else [-1]  # the 2nd read, in the transaction, sees another badge

    monkeypatch.setattr(blank, "state", state)
    with closing(db.connect(site.cfg)) as conn:
        with pytest.raises(workflow.Refused, match="stale"):
            blank.record(site.cfg, conn, args, digest)
        assert not store.Decisions(conn, "Alpha").badges(), "nothing is written"


@budget(load="db", seconds=20)
def test_a_strip_box_in_strip_rows_names_its_page_and_finds_the_mark(site):
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE series_conversion SET layout = 'strip'")
    h = inked_cbz_page_height()
    x0, y0, x1, y1 = map(int, BOX.split(","))
    args = blank.parse(str(chapter_id(site)), f"{x0},{y0 + h},{x1},{y1 + h}", None, "0,0,0")
    lines = blank.propose(site.cfg, args)
    assert lines[0].startswith(f"chapter {chapter_id(site)} page 1:"), f"rows inside page 1 name page 1: {lines}"
    assert any(x.startswith("found 2 times in the chapter") for x in lines), lines


def inked_cbz_page_height():
    """Return the height of the fixture's manga pages (all the same size, so a strip lays them at their own size)."""
    return np.asarray(manga_page(seed=0)).shape[0]


def corners(box):
    """Return a box's 4 corners as --shape points (inside its right and bottom edges)."""
    x0, y0, x1, y1 = map(int, box.split(","))
    return [f"{x0},{y0}", f"{x1 - 1},{y0}", f"{x1 - 1},{y1 - 1}", f"{x0},{y1 - 1}"]


@pytest.mark.parametrize(
    ("box", "shape", "why"),
    [
        (None, None, "1 of them"),
        (BOX, ["1,1", "5,1", "5,5"], "1 of them"),
        (None, ["1,1", "5,1"], "at least 3"),
        (None, ["1,1", "5", "5,5"], "points X,Y"),
    ],
)
@budget(load="pure")
def test_parse_refuses_a_malformed_shape(box, shape, why):
    with pytest.raises(workflow.Refused, match=why):
        blank.parse("7:1", box, shape, None)


@budget(load="pure")
def test_a_shapes_command_names_its_points():
    args = blank.parse("7:1", None, ["10,20", "30,20", "20,40"], "1,2,3")
    assert args.box == (10, 20, 31, 41), "a shape's box is its points' bounds"
    assert blank.command_text(args) == "junk blank 7:1 --shape 10,20 30,20 20,40 --fill 1,2,3", "the act's command"


@budget(load="db", seconds=20)
def test_a_shape_proposal_finds_the_mark_and_writes_its_matches_sheet(site):
    on_art = blank.parse(f"{chapter_id(site)}:1", None, corners(BOX), None)
    with pytest.raises(workflow.Refused, match="lies on art"):  # the fixture's page art rings the mark
        blank.propose(site.cfg, on_art)
    args = blank.parse(f"{chapter_id(site)}:1", None, corners(BOX), "0,0,0")
    lines = blank.propose(site.cfg, args)
    assert lines[0].startswith(f"chapter {chapter_id(site)} page 1: shape"), lines
    assert any(x.startswith("found 2 times in the chapter: page 1 (1), page 2 (1)") for x in lines), lines
    assert any(" shape fill 0,0,0 " in x for x in lines if x.startswith("on page 1:")), f"filled flat: {lines}"
    (sheet,) = [x.split(": ", 1)[1] for x in lines if x.startswith("matches: ")]
    assert Path(sheet).is_file(), "the matches sheet is written"
    with closing(db.connect(site.cfg)) as conn:
        _, out = blank.record(site.cfg, conn, args, digest_of(lines))
        key = db.one_row(conn, "SELECT key FROM junk_decision WHERE kind = 'badge'")["key"]
    assert key.endswith("|shape"), "a shape badge decision"
    assert any("recorded" in x for x in out), out


@budget(load="db", seconds=20)
def test_a_strip_shape_past_the_strips_width_is_refused(site):
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE series_conversion SET layout = 'strip'")
    with pytest.raises(workflow.Refused, match="strip's width"):
        blank.propose(site.cfg, blank.parse(str(chapter_id(site)), None, ["10,10", "5000,10", "10,40"], None))


@budget(load="db", seconds=20)
def test_a_shape_over_a_recorded_box_badges_mark_is_refused(site):
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0")
    with closing(db.connect(site.cfg)) as conn:
        blank.record(site.cfg, conn, args, digest_of(blank.propose(site.cfg, args)))
    shape = blank.parse(f"{chapter_id(site)}:1", None, corners(BOX), "0,0,0")
    with pytest.raises(workflow.Refused, match="already blanks this mark"):
        blank.propose(site.cfg, shape)
