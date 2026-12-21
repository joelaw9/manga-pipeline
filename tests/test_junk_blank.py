"""`junk blank` (PR 5.2; junk-redesign-spec "Geometry commands"): paint templates on `decision_store`."""

import io
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import archive, config, db, intake, process, workflow
from manga_pipeline.junk import badges, blank, decision_store, ocr, outcome, question_store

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


def _seed_cut_decision(site, key="Alpha"):
    """Insert an active remembered cut decision in `decision_store` with the same fixture mark."""
    arr = np.full((60, 60, 3), 255, np.uint8)
    arr[10:50, 10:50] = 0
    tpl = badges.make(arr, (0, 0, 60, 60), 800, None)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        at = db.now(conn)
        act = decision_store.new_act(conn, "junk cut 1:1 0:60", at)
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=key,
                nature="junk",
                determiner="human",
                decided_at=at,
                keys=(decision_store.KeySpec("template", badges.search_key(tpl)),),
                command="junk cut 1:1 0:60",
                found_by="search",
                geometry=json.dumps({"kind": "cut", "pad_top": 0, "pad_bottom": 0}, separators=(",", ":")),
            ),
            act_id=act,
        )
    return res.decision_id


@budget(load="db", seconds=20)
def test_a_box_on_art_is_refused_unless_filled(site):
    with pytest.raises(workflow.Refused, match=r"mark lies on art here .* give --fill or --infill"):
        blank.propose(site.cfg, blank.parse(f"{chapter_id(site)}:1", BOX, None, None))
    lines = blank.propose(site.cfg, blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0"))
    assert any(x.startswith("on page 1: box ") and " fill 0,0,0 " in x for x in lines), lines


@budget(load="db", seconds=20)
def test_infill_accepts_safe_art_match_and_refuses_unsafe(site, monkeypatch):
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, None, blank.BlankOptions(infill=True))
    monkeypatch.setattr(outcome, "infill_safety", lambda *_a, **_kw: (False, "too busy", 0.30, 5))
    with pytest.raises(workflow.Refused, match="--infill refused"):
        blank.propose(site.cfg, args)

    monkeypatch.setattr(outcome, "infill_safety", lambda *_a, **_kw: (True, None, 0.90, 1))
    lines = blank.propose(site.cfg, args)
    assert any("infill enabled" in x for x in lines), lines
    with closing(db.connect(site.cfg)) as conn:
        act, _ = blank.record(site.cfg, conn, args, digest_of(lines))
        row = db.one_row(conn, "SELECT * FROM decision WHERE found_by = 'search'")
    assert act > 0
    geom = json.loads(row["geometry"])
    assert geom == {"kind": "paint", "fill": None, "shape": False, "infill": True}


@budget(load="db", seconds=20)
def test_a_proposal_finds_the_mark_and_records_decision_with_images_and_resolves(site):
    target_id = _seed_cut_decision(site)
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0", blank.BlankOptions(resolves=target_id))
    lines = blank.propose(site.cfg, args)
    assert any(x.startswith("found 2 times in the chapter: page 1 (1), page 2 (1)") for x in lines), lines
    with closing(db.connect(site.cfg)) as conn:
        act, out = blank.record(site.cfg, conn, args, digest_of(lines))
        row = db.one_row(conn, "SELECT * FROM decision WHERE id <> %s", (target_id,))
        key_row = db.one_row(conn, "SELECT key_kind, key_value FROM decision_key WHERE decision_id = %s", (row["id"],))
        scan_count = db.one_row(conn, "SELECT count(*) FROM scan")[0]
    assert (row["nature"], row["determiner"], row["series_key"], row["found_by"], row["resolves"]) == (
        "junk",
        "human",
        "Alpha",
        "search",
        target_id,
    )
    assert key_row["key_kind"] == "template"
    assert len(key_row["key_value"].split("|")) == 2
    assert json.loads(row["geometry"]) == {"kind": "paint", "fill": [0, 0, 0], "shape": False, "infill": False}
    assert scan_count == 0
    assert f"junk act {act}: undo it with junk undo {act}" in out, out
    folder = config.abs_path(site.cfg["paths"]["candidates"]) / question_store.DECIDED / row["images"]
    assert {p.name for p in folder.iterdir()} >= {"unit.png", "context.png", "info.json"}


@budget(load="db", seconds=20)
def test_paint_overlap_is_scoped_only_to_paint_templates(site):
    # Insert an active `cut` decision sharing the exact same mark pixels: must NOT block `junk blank`.
    arr = np.asarray(manga_page(seed=1))
    x0, y0, x1, y1 = map(int, BOX.split(","))
    cut_tpl = badges.make(arr, (x0, y0, x1, y1), arr.shape[1], (0, 0, 0))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        at = db.now(conn)
        act = decision_store.new_act(conn, "junk cut", at)
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Alpha",
                nature="junk",
                determiner="human",
                decided_at=at,
                keys=(decision_store.KeySpec("template", badges.search_key(cut_tpl)),),
                command="junk cut",
                found_by="search",
                geometry=json.dumps({"kind": "cut", "pad_top": 0, "pad_bottom": 0}, separators=(",", ":")),
            ),
            act_id=act,
        )
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0")
    lines = blank.propose(site.cfg, args)
    digest = digest_of(lines)
    with closing(db.connect(site.cfg)) as conn:
        blank.record(site.cfg, conn, args, digest)
    # Now the recorded paint template MUST block a second overlapping paint proposal.
    with pytest.raises(workflow.Refused, match=r"paint decision .* already blanks this mark"):
        blank.propose(site.cfg, blank.parse(f"{chapter_id(site)}:2", BOX, None, "255,0,0"))


@budget(load="db", seconds=20)
def test_a_stale_digest_or_invalid_resolves_is_refused(site):
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0")
    digest = digest_of(blank.propose(site.cfg, args))
    with closing(db.connect(site.cfg)) as conn:
        with pytest.raises(workflow.Refused, match="stale"):
            blank.record(site.cfg, conn, args, "0" * 16)
        blank.record(site.cfg, conn, args, digest)
    with pytest.raises(workflow.Refused, match="not an active decision"):
        blank.propose(
            site.cfg,
            blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0", blank.BlankOptions(resolves=99999)),
        )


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
def test_a_paint_written_between_proposal_rebuilt_and_tx_is_refused(site, monkeypatch):
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0")
    digest = digest_of(blank.propose(site.cfg, args))
    real, calls = blank.state, []

    def state(conn, key):
        calls.append(key)
        return real(conn, key) if len(calls) == 1 else [-1]

    monkeypatch.setattr(blank, "state", state)
    with closing(db.connect(site.cfg)) as conn:
        with pytest.raises(workflow.Refused, match="stale"):
            blank.record(site.cfg, conn, args, digest)
        assert not decision_store.Decisions(conn, "Alpha").search_templates()


@budget(load="db", seconds=20)
def test_a_strip_box_in_strip_rows_names_its_page_and_finds_the_mark(site):
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE series_conversion SET layout = 'strip'")
    h = np.asarray(manga_page(seed=0)).shape[0]
    x0, y0, x1, y1 = map(int, BOX.split(","))
    args = blank.parse(str(chapter_id(site)), f"{x0},{y0 + h},{x1},{y1 + h}", None, "0,0,0")
    lines = blank.propose(site.cfg, args)
    assert lines[0].startswith(f"chapter {chapter_id(site)} page 1:"), lines
    assert any(x.startswith("found 2 times in the chapter") for x in lines), lines


def corners(box):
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
def test_a_shapes_command_names_its_points_and_flags():
    args = blank.parse("7:1", None, ["10,20", "30,20", "20,40"], "1,2,3", blank.BlankOptions(infill=True, resolves=5))
    assert args.box == (10, 20, 31, 41)
    assert blank.command_text(args) == "junk blank 7:1 --shape 10,20 30,20 20,40 --fill 1,2,3 --infill --resolves 5"


@budget(load="db", seconds=20)
def test_a_shape_proposal_finds_the_mark_and_records_geometry(site):
    on_art = blank.parse(f"{chapter_id(site)}:1", None, corners(BOX), None)
    with pytest.raises(workflow.Refused, match="lies on art"):
        blank.propose(site.cfg, on_art)
    args = blank.parse(f"{chapter_id(site)}:1", None, corners(BOX), "0,0,0")
    lines = blank.propose(site.cfg, args)
    assert lines[0].startswith(f"chapter {chapter_id(site)} page 1: shape"), lines
    assert any(" shape fill 0,0,0 " in x for x in lines if x.startswith("on page 1:")), lines
    (sheet,) = [x.split(": ", 1)[1] for x in lines if x.startswith("matches: ")]
    assert Path(sheet).is_file()
    with closing(db.connect(site.cfg)) as conn:
        _, out = blank.record(site.cfg, conn, args, digest_of(lines))
        row = db.one_row(conn, "SELECT geometry FROM decision WHERE found_by = 'search'")
    assert json.loads(row["geometry"]) == {"kind": "paint", "fill": [0, 0, 0], "shape": True, "infill": False}
    assert any("recorded" in x for x in out), out


@budget(load="db", seconds=20)
def test_a_strip_shape_past_the_strips_width_is_refused(site):
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE series_conversion SET layout = 'strip'")
    with pytest.raises(workflow.Refused, match="strip's width"):
        blank.propose(site.cfg, blank.parse(str(chapter_id(site)), None, ["10,10", "5000,10", "10,40"], None))


@budget(load="db", seconds=20)
def test_a_shape_over_a_recorded_box_paint_mark_is_refused(site):
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0")
    with closing(db.connect(site.cfg)) as conn:
        blank.record(site.cfg, conn, args, digest_of(blank.propose(site.cfg, args)))
    shape = blank.parse(f"{chapter_id(site)}:1", None, corners(BOX), "0,0,0")
    with pytest.raises(workflow.Refused, match="already blanks this mark"):
        blank.propose(site.cfg, shape)


@budget(load="db", seconds=20)
def test_exact_template_key_collision_with_cut_refuses_cleanly(site):
    # Seed a cut decision owning the exact same `badges.search_key` that `blank.record` produces on page 1.
    with closing(db.connect(site.cfg)) as conn:
        stored = db.one_row(conn, "SELECT download_path FROM chapter WHERE id = %s", (chapter_id(site),))[0]
    pages = archive.pages(config.to_local(site.cfg, stored))
    arr = np.asarray(Image.open(io.BytesIO(pages[1][1])).convert("RGB"))
    x0, y0, x1, y1 = map(int, BOX.split(","))
    cut_tpl = badges.make(arr, (x0, y0, x1, y1), arr.shape[1], (0, 0, 0))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        at = db.now(conn)
        act = decision_store.new_act(conn, "junk cut", at)
        cut_id = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Alpha",
                nature="junk",
                determiner="human",
                decided_at=at,
                keys=(decision_store.KeySpec("template", badges.search_key(cut_tpl)),),
                command="junk cut",
                found_by="search",
                geometry=json.dumps({"kind": "cut", "pad_top": 0, "pad_bottom": 0}, separators=(",", ":")),
            ),
            act_id=act,
        ).decision_id
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0")
    digest = digest_of(blank.propose(site.cfg, args))
    decided_root = config.abs_path(site.cfg["paths"]["candidates"]) / question_store.DECIDED
    before_dirs = set(decided_root.iterdir()) if decided_root.exists() else set()
    with closing(db.connect(site.cfg)) as conn:
        with pytest.raises(workflow.Refused, match=f"decision {cut_id} already owns this exact template key"):
            blank.record(site.cfg, conn, args, digest)
        assert db.one_row(conn, "SELECT count(*) FROM act")[0] == 1, "no orphan act committed"
    after_dirs = set(decided_root.iterdir()) if decided_root.exists() else set()
    assert after_dirs == before_dirs, "refused write must clean up its decided/ folder"
