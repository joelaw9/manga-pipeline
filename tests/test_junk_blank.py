"""`junk blank` (SPEC "Junk decisions", decision commands): paint templates on `decision_store`."""

import io
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from manga_pipeline import archive, config, db, images, intake, process, workflow
from manga_pipeline.junk import (
    badges,
    blank,
    decision_store,
    geometry_cmd,
    groups,
    ocr,
    outcome,
    question_store,
    resolver_store,
)

from tests.builders import add_junk_scans, run_part
from tests.pages import manga_page
from tests.test_junk_badges import icon_stamp
from tests.test_junk_stage import INK_AT, INK_BOX, Site, inked_cbz
from tests.timing import budget

BOX = ",".join(
    map(str, (INK_AT[0] + INK_BOX[0], INK_AT[1] + INK_BOX[1], INK_AT[0] + INK_BOX[2], INK_AT[1] + INK_BOX[3]))
)


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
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
    monkeypatch.setattr(outcome, "infill_safety", lambda *_a, **_kw: (False, "too busy"))
    with pytest.raises(workflow.Refused, match=r"--infill refused \(too busy\)"):
        blank.propose(site.cfg, args)

    monkeypatch.setattr(outcome, "infill_safety", lambda *_a, **_kw: (True, None))
    lines = blank.propose(site.cfg, args)
    assert any("infill enabled" in x for x in lines), lines
    with closing(db.connect(site.cfg)) as conn:
        act, _ = blank.record(site.cfg, conn, args, digest_of(lines))
        row = db.one_row(conn, "SELECT * FROM decision WHERE found_by = 'search'")
    assert act > 0
    geom = json.loads(row["geometry"])
    assert geom == {"kind": "paint", "fill": None, "shape": True, "infill": True, "solid": True}


@budget(load="pure")
def test_fill_and_infill_together_are_refused():
    """Combining --fill with --infill is refused because --fill overrides art checks."""
    with pytest.raises(workflow.Refused, match="--infill cannot be combined with --fill"):
        blank.parse("7:1", BOX, None, "0,0,0", blank.BlankOptions(infill=True))


@budget(load="pure")
def test_unit_pair_and_stacked_sheets_layout_and_pagination():
    """Infill previews stack vertically with 48 px pad and paginate within groups image caps."""
    rgb = np.full((300, 500, 3), 240, dtype=np.uint8)
    box = [100, 80, 260, 140]
    bw, bh = box[2] - box[0], box[3] - box[1]
    full_mask = images.mask_text(np.ones((bh, bw), dtype=bool))
    flat_m: badges.Found = {
        "id": "b",
        "page": 0,
        "tight": list(box),
        "box": list(box),
        "fill": [0, 0, 0],
        "ring_frac": 1.0,
        "mask": full_mask,
        "flat": True,
        "shape": True,
    }
    infill_m: badges.Found = {**flat_m, "flat": False}

    def stub_inp(patch_rgb, _mask):
        return patch_rgb.copy()

    flat_pair = blank.unit_pair(rgb, flat_m)
    flat_vertical = blank.unit_pair(rgb, flat_m, vertical=True)
    infill_pair = blank.unit_pair(rgb, infill_m, inpainter=stub_inp)
    assert flat_pair.size == (2 * (bw + 32) + 4, bh + 32)
    assert flat_vertical.size == (bw + 96, 2 * (bh + 96) + 4)
    assert infill_pair.size == (bw + 96, 2 * (bh + 96) + 4)

    tiles = [(f"match {i}", infill_pair) for i in range(10)]
    sheets = geometry_cmd.stacked_sheets(tiles)
    assert len(sheets) >= 2
    for sh in sheets:
        assert sh.height <= groups.SHEET_LONG_EDGE
        assert sh.width * sh.height <= groups.SHEET_PIXELS

    # Exact-fit (+4 bottom margin) and single over-tall tiles must stay within groups image caps.
    edge_tiles = [(f"e{i}", Image.new("RGB", (492, 295), "white")) for i in range(5)]
    edge_sheets = geometry_cmd.stacked_sheets(edge_tiles)
    assert len(edge_sheets) == 2
    assert all(sh.height <= groups.SHEET_LONG_EDGE for sh in edge_sheets)
    assert all(sh.width * sh.height <= groups.SHEET_PIXELS for sh in edge_sheets)

    px_tiles = [(f"p{i}", Image.new("RGB", (960, 279), "white")) for i in range(4)]
    px_sheets = geometry_cmd.stacked_sheets(px_tiles)
    assert len(px_sheets) == 2
    assert all(sh.width * sh.height <= groups.SHEET_PIXELS for sh in px_sheets)

    for size in [(696, 1576), (960, 1296)]:
        tall_sheets = geometry_cmd.stacked_sheets([("tall", Image.new("RGB", size, "white"))])
        assert len(tall_sheets) == 1
        assert tall_sheets[0].height <= groups.SHEET_LONG_EDGE
        assert tall_sheets[0].width * tall_sheets[0].height <= groups.SHEET_PIXELS


@budget(load="db", seconds=20)
def test_solid_box_and_shape_record_solid_and_preview_uses_inpaint(site, monkeypatch):
    """--infill writes shape+solid geometry, omits --solid from command_text, and uses inpainter in unit.png."""
    calls: list[int] = []

    def _stub_inpainter(patch_rgb, patch_mask):
        calls.append(1)
        out = patch_rgb.copy()
        out[patch_mask] = (12, 34, 56)
        return out

    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: _stub_inpainter)
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, None, blank.BlankOptions(infill=True))
    assert "--solid" not in blank.command_text(args)
    lines = blank.propose(site.cfg, args)
    assert calls, "propose matches sheet renders LaMa preview"
    calls.clear()
    with closing(db.connect(site.cfg)) as conn:
        _, _ = blank.record(site.cfg, conn, args, digest_of(lines))
        row = db.one_row(conn, "SELECT geometry, images FROM decision WHERE found_by = 'search'")
    assert json.loads(row["geometry"]) == {"kind": "paint", "fill": None, "shape": True, "infill": True, "solid": True}
    assert len(calls) == 1, "record renders unit.png with inpainter and builds 0 matches-sheet tiles"


@budget(load="db", seconds=20)
def test_apply_if_clean_on_plain_ground_skips_preview_tiles(site, monkeypatch):
    """Clean --apply-if-clean with --fill builds 0 preview tiles and never loads the inpainter."""
    calls: list[str] = []
    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: calls.append("inpaint"))
    monkeypatch.setattr(blank, "_save_sheets", lambda *_a, **_kw: calls.append("save_sheets"))
    monkeypatch.setattr(blank, "page_tiles", lambda *_a, **_kw: calls.append("page_tiles"))
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0")
    with closing(db.connect(site.cfg)) as conn:
        act, _ = blank.apply_if_clean(site.cfg, conn, args)
    assert act is not None
    assert calls == []


@budget(load="db", seconds=20)
def test_apply_if_clean_with_infill_records_in_one_call_outside_resolve(site, monkeypatch):
    """Outside junk resolve, blank --infill --apply-if-clean records directly in 1 call."""
    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: lambda patch_rgb, _mask: patch_rgb.copy())
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, None, blank.BlankOptions(infill=True))
    with closing(db.connect(site.cfg)) as conn:
        act, out = blank.apply_if_clean(site.cfg, conn, args)
        row = db.one_row(conn, "SELECT geometry FROM decision WHERE found_by = 'search'")
    assert act is not None
    assert any("paint decision" in line and "recorded" in line for line in out)
    assert json.loads(row["geometry"]) == {"kind": "paint", "fill": None, "shape": True, "infill": True, "solid": True}


@budget(load="db", seconds=20)
def test_solid_variants_record_shape_and_solid_geometry(site):
    """--shape --infill persists shape=true, solid=true."""
    args = blank.parse(f"{chapter_id(site)}:1", None, corners(BOX), None, blank.BlankOptions(infill=True))
    want = {"kind": "paint", "fill": None, "shape": True, "infill": True, "solid": True}
    lines = blank.propose(site.cfg, args)
    with closing(db.connect(site.cfg)) as conn:
        _, _ = blank.record(site.cfg, conn, args, digest_of(lines))
        row = db.one_row(conn, "SELECT geometry FROM decision WHERE found_by = 'search'")
    assert json.loads(row["geometry"]) == want


@budget(load="db", seconds=20)
def test_a_proposal_finds_the_mark_and_records_decision_with_images_and_resolves(site):
    target_id = _seed_cut_decision(site)
    args = blank.parse(f"{chapter_id(site)}:1", BOX, None, "0,0,0", blank.BlankOptions(resolves=target_id))
    ready, _, _ = add_junk_scans(site.cfg, "Alpha")
    lines = blank.propose(site.cfg, args)
    assert any(x.startswith("found 2 times in the chapter: page 1 (1), page 2 (1)") for x in lines), lines
    with closing(db.connect(site.cfg)) as conn:
        act, out = blank.record(site.cfg, conn, args, digest_of(lines))
        row = db.one_row(conn, "SELECT * FROM decision WHERE id <> %s", (target_id,))
        key_row = db.one_row(conn, "SELECT key_kind, key_value FROM decision_key WHERE decision_id = %s", (row["id"],))
        scans = [r[0] for r in conn.execute("SELECT chapter_id FROM scan")]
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
    assert scans == [ready], "only the chapters held at junk are scanned again"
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
    fill_args = blank.parse("7:1", None, ["10,20", "30,20", "20,40"], "1,2,3", blank.BlankOptions(resolves=5))
    assert fill_args.box == (10, 20, 31, 41)
    assert blank.command_text(fill_args) == "junk blank 7:1 --shape 10,20 30,20 20,40 --fill 1,2,3 --resolves 5"
    inf_args = blank.parse("7:1", None, ["10,20", "30,20", "20,40"], None, blank.BlankOptions(infill=True, resolves=5))
    assert blank.command_text(inf_args) == "junk blank 7:1 --shape 10,20 30,20 20,40 --infill --resolves 5"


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
    with pytest.raises(workflow.Refused, match="overlaps this mark only partially"):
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
        with pytest.raises(workflow.Refused, match=f"decision {cut_id} already owns this exact template key$"):
            blank.record(site.cfg, conn, args, digest)
        assert db.one_row(conn, "SELECT count(*) FROM act")[0] == 1, "no orphan act committed"
    after_dirs = set(decided_root.iterdir()) if decided_root.exists() else set()
    assert after_dirs == before_dirs, "refused write must clean up its decided/ folder"


@budget(load="db", seconds=20)
def test_blank_checks_all_published_files_caches_scan_and_populates_reach(site, monkeypatch):
    ch_id = chapter_id(site)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        sid = db.one_row(conn, "SELECT id FROM series WHERE rules_key = 'Alpha'")[0]
        stored = db.one_row(conn, "SELECT download_path FROM chapter WHERE id = %s", (ch_id,))[0]
        lib_dir = config.abs_path(site.cfg["paths"]["library"]) / "Alpha"
        lib_dir.mkdir(parents=True, exist_ok=True)
        pub_path = lib_dir / "ch001.cbz"
        pub_path.write_bytes(config.to_local(site.cfg, stored).read_bytes())
        pub_id = int(
            db.one_row(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, state, origin)
                VALUES (%s, %s, %s, 'confirmed', 'pipeline') RETURNING id""",
                (sid, config.to_stored(site.cfg, pub_path), json.dumps(["", None, None, "1", ""])),
            )[0]
        )

    pub_scans = []
    real_scan = geometry_cmd.read_cbz

    def spy_scan(cbz):
        pub_scans.append(Path(cbz).name)
        return real_scan(cbz)

    monkeypatch.setattr(geometry_cmd, "read_cbz", spy_scan)

    args = blank.parse(f"{ch_id}:1", BOX, None, "0,0,0")
    lines = blank.propose(site.cfg, args)
    assert any(f"published files: checked 2, 2 clean hit(s) [{pub_id}]" in x for x in lines), lines
    after_propose = len(pub_scans)
    assert after_propose == 3, f"open chapter + 2 published files scanned once each: {pub_scans}"

    digest = digest_of(lines)
    with closing(db.connect(site.cfg)) as conn:
        _, out = blank.record(site.cfg, conn, args, digest)
        assert any("junk reach --series" in x for x in out), out
        rows = conn.execute("SELECT published_file_id, decision_id FROM reach").fetchall()
    assert len(pub_scans) == after_propose, f"record must reuse proposal cache: {pub_scans}"
    assert [int(r[0]) for r in rows] == [pub_id]

    # Cache-miss fallback: delete proposal cache and verify record re-scans.
    cache_file = (
        config.abs_path(site.cfg["paths"]["scratch"])
        / geometry_cmd.SCRATCH
        / geometry_cmd.PROPOSALS_DIR
        / f"{digest}.json"
    )
    cache_file.unlink()
    with closing(db.connect(site.cfg)) as conn:
        # Delete existing decision/act so we can re-record cleanly.
        conn.execute("DELETE FROM reach")
        conn.execute("DELETE FROM decision_key")
        conn.execute("DELETE FROM act_row")
        conn.execute("DELETE FROM decision")
        conn.execute("DELETE FROM act")
        blank.record(site.cfg, conn, args, digest)
        rows2 = conn.execute("SELECT published_file_id FROM reach").fetchall()
    assert len(pub_scans) == 2 * after_propose, f"cache miss must re-scan open + published: {pub_scans}"
    assert [int(r[0]) for r in rows2] == [pub_id]


@budget(load="db", seconds=20)
def test_paint_overlap_distinguishes_covered_and_skipped_on_art(site, monkeypatch):
    """Overlap checks report covered (incl. shifted-ground multi-word box) and skipped-on-art."""
    ch = chapter_id(site)
    bx0, by0, bx1, by1 = map(int, BOX.split(","))

    # 1. Shifted-ground multi-word box watermark: painted on white (255), checked on light grey (220).
    p_white = np.full((600, 400, 3), 255, np.uint8)
    _draw_mark(p_white, (50, 80, 100, 110))
    _draw_mark(p_white, (130, 80, 200, 110))
    p_grey = np.full((600, 400, 3), 220, np.uint8)
    _draw_mark(p_grey, (50, 80, 100, 110))
    _draw_mark(p_grey, (130, 80, 200, 110))
    mw_box = "45,75,205,115"
    with closing(db.connect(site.cfg)) as conn:
        stored = db.one_row(conn, "SELECT download_path FROM chapter WHERE id = %s", (ch,))[0]
    dl = config.to_local(site.cfg, stored)
    archive.write(
        dl,
        [
            ("001.png", _png_bytes(p_white)),
            ("002.png", _png_bytes(p_grey)),
        ],
    )
    mw_args = blank.parse(f"{ch}:0", mw_box, None, None)
    with closing(db.connect(site.cfg)) as conn:
        blank.record(site.cfg, conn, mw_args, digest_of(blank.propose(site.cfg, mw_args)))
    with pytest.raises(workflow.Refused, match="already blanks this mark"):
        blank.propose(site.cfg, blank.parse(f"{ch}:1", mw_box, None, None))

    # 2. A template on plain ground, then on art.
    small_box = f"{bx0 + 4},{by0 + 4},{bx1 - 4},{by1 - 4}"
    p_plain = np.full((1200, 900, 3), 255, np.uint8)
    _draw_mark(p_plain, (bx0 + 8, by0 + 8, bx1 - 8, by1 - 8))
    p_art = np.asarray(manga_page((900, 1200), seed=9, noise=40).convert("RGB")).copy()
    _draw_mark(p_art, (bx0 + 8, by0 + 8, bx1 - 8, by1 - 8))
    # Clear chapter decisions so each sub-case starts clean.
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE decision SET active = FALSE, retired_by = 1 WHERE found_by = 'search'")
    archive.write(
        dl,
        [
            ("001.png", _png_bytes(p_plain)),
            ("002.png", _png_bytes(p_art)),
        ],
    )
    flat_args = blank.parse(f"{ch}:0", small_box, None, None)
    with closing(db.connect(site.cfg)) as conn:
        blank.record(site.cfg, conn, flat_args, digest_of(blank.propose(site.cfg, flat_args)))

    # Non-infill flat template matching textured art page -> skipped on art.
    with pytest.raises(workflow.Refused, match="matches this mark but skips it on art"):
        blank.propose(site.cfg, blank.parse(f"{ch}:1", small_box, None, None, blank.BlankOptions(infill=True)))

    # Valid non-ML infill on art -> covered (same box).
    monkeypatch.setattr(outcome, "infill_safety", lambda *_a, **_kw: (True, None))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE decision SET active = FALSE, retired_by = 1 WHERE found_by = 'search'")
    inf_args = blank.parse(f"{ch}:1", small_box, None, None, blank.BlankOptions(infill=True))
    with closing(db.connect(site.cfg)) as conn:
        blank.record(site.cfg, conn, inf_args, digest_of(blank.propose(site.cfg, inf_args)))
    with pytest.raises(workflow.Refused, match="already blanks this mark"):
        blank.propose(site.cfg, inf_args)

    # ML determiner on infill template -> matches but skips it on art.
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE decision SET determiner = 'ml' WHERE found_by = 'search' AND active")
    with pytest.raises(workflow.Refused, match="matches this mark but skips it on art"):
        blank.propose(site.cfg, inf_args)


@budget(load="db", seconds=20)
def test_plain_apply_if_clean_prints_skipped_on_art_lines(site, monkeypatch):
    """Plain `blank --apply-if-clean` lists skipped art pages; `--infill` counts eligible art pages as found."""
    ch = chapter_id(site)
    bx0, by0, bx1, by1 = map(int, BOX.split(","))
    p_plain = np.full((1200, 900, 3), 255, np.uint8)
    _draw_mark(p_plain, (bx0 + 6, by0 + 6, bx1 - 6, by1 - 6))
    p_art = np.asarray(manga_page((900, 1200), seed=15, noise=40).convert("RGB")).copy()
    _draw_mark(p_art, (bx0 + 6, by0 + 6, bx1 - 6, by1 - 6))
    with closing(db.connect(site.cfg)) as conn:
        stored = db.one_row(conn, "SELECT download_path FROM chapter WHERE id = %s", (ch,))[0]
    archive.write(config.to_local(site.cfg, stored), [("001.png", _png_bytes(p_plain)), ("002.png", _png_bytes(p_art))])
    with closing(db.connect(site.cfg)) as conn:
        act, out = blank.apply_if_clean(site.cfg, conn, blank.parse(f"{ch}:0", BOX, None, None))
    assert act is not None
    joined = "\n".join(out)
    assert "paint decision" in joined
    assert "recorded" in joined
    assert "skipped on art 1 times: page 1 (1)" in joined, joined

    # With --infill, the eligible art match on page 1 counts as found, never skipped on art.
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE decision SET active = FALSE, retired_by = 1 WHERE found_by = 'search'")
    monkeypatch.setattr(outcome, "infill_safety_for_size", lambda *_a, **_kw: (True, None))
    with closing(db.connect(site.cfg)) as conn:
        act_inf, out_inf = blank.apply_if_clean(
            site.cfg, conn, blank.parse(f"{ch}:1", BOX, None, None, blank.BlankOptions(infill=True))
        )
    assert act_inf is not None
    joined_inf = "\n".join(out_inf)
    assert "found 2 times in the chapter: page 0 (1), page 1 (1)" in joined_inf, joined_inf
    assert not any(ln.startswith("skipped on art ") for ln in out_inf), joined_inf
    assert "0 skipped on art" in joined_inf, joined_inf


WHITE = "255,255,255"
INFILL = blank.BlankOptions(infill=True)


def _speckled(patch: np.ndarray) -> np.ndarray:
    """Return a patch up to 12 levels darker, pixel by pixel: the same mark after another compression."""
    return patch - np.random.default_rng(4).integers(0, 13, (*patch.shape[:2], 1), dtype=np.uint8) * (patch > 12)


def _stamped(patch: np.ndarray, at: tuple[int, int]) -> np.ndarray:
    """Return an 800x1000 white page with `patch` at `at` (x, y)."""
    page = np.full((1000, 800, 3), 255, np.uint8)
    x, y = at
    page[y : y + patch.shape[0], x : x + patch.shape[1]] = patch
    return page


def _write_pages(site, *pages: np.ndarray) -> int:
    """Write the site's 1 chapter's download anew with `pages`; return the chapter's id."""
    ch = chapter_id(site)
    with closing(db.connect(site.cfg)) as conn:
        stored = db.one_row(conn, "SELECT download_path FROM chapter WHERE id = %s", (ch,))[0]
    members = [(f"{n:03}.png", _png_bytes(p)) for n, p in enumerate(pages, 1)]
    archive.write(config.to_local(site.cfg, stored), members)
    return ch


def _record(site, args: blank.BlankArgs) -> tuple[int, str]:
    """Propose and record a paint template; return its decision id and the proposal's text."""
    lines = blank.propose(site.cfg, args)
    with closing(db.connect(site.cfg)) as conn:
        blank.record(site.cfg, conn, args, digest_of(lines))
        newest = db.one_row(conn, "SELECT max(id) FROM decision WHERE found_by = 'search'")[0]
    return int(newest), "\n".join(lines)


def _clean_and_speckled_stamps(site) -> int:
    """Write the icon stamp clean at (100, 100) of page 0 and speckled at (300, 500) of page 1; return the chapter."""
    stamp = icon_stamp(mirrored=False)
    return _write_pages(site, _stamped(stamp, (100, 100)), _stamped(_speckled(stamp), (300, 500)))


LEFT_CLEAN = "100,100,209,140"  # the stamp's icon and first letters on page 0
RIGHT_CLEAN = "209,100,291,140"  # its last letters there
LEFT_SPECKLED = "300,500,409,540"
WHOLE_SPECKLED = "300,500,490,540"  # the whole stamp on page 1


@budget(load="db", seconds=20)
def test_a_solid_template_is_recorded_beside_a_solid_one_that_covers_its_mark_partly(site):
    ch = _clean_and_speckled_stamps(site)
    old, _ = _record(site, blank.parse(f"{ch}:0", LEFT_CLEAN, None, None, INFILL))
    # Keep overlap coverage for pre-existing stored fill+solid rows (infill=False, solid=True).
    stored_geom = json.dumps({"kind": "paint", "fill": [1, 2, 3], "shape": True, "infill": False, "solid": True})
    with closing(db.connect(site.cfg)) as conn:
        with db.transaction(conn):
            conn.execute("UPDATE decision SET geometry = %s WHERE id = %s", (stored_geom, old))
        loaded = next(t for t in decision_store.search_templates(conn, "Alpha").values() if t.decision.id == old)
    assert (loaded.badge.fill, loaded.badge.solid, loaded.infill) == ((1, 2, 3), True, False)
    new, text = _record(site, blank.parse(f"{ch}:1", WHOLE_SPECKLED, None, None, INFILL))
    active = [r[0] for r in site.rows("SELECT id FROM decision WHERE found_by = 'search' AND active ORDER BY id")]
    assert active == [old, new], "both templates stand side by side"
    assert "found 1 times in the chapter: page 1 (1)" in text, "page 0, which the old template wins, is not counted"


@budget(load="db", seconds=20)
def test_a_solid_template_over_a_partly_covering_one_is_refused_inside_junk_resolve(site, tmp_path, monkeypatch):
    ch = _clean_and_speckled_stamps(site)
    old, _ = _record(site, blank.parse(f"{ch}:0", LEFT_CLEAN, None, None, INFILL))
    resolve_dir = tmp_path / "resolve"
    resolver_store.write_scope(resolve_dir, "r1", ["Alpha"], [])
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, "r1")
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(resolve_dir))
    args = blank.parse(f"{ch}:1", WHOLE_SPECKLED, None, None, blank.BlankOptions(infill=True))
    with pytest.raises(workflow.Refused, match=rf"decision {old} overlaps this mark only partially \(covers [\d,]+\)$"):
        blank.propose(site.cfg, args)


@budget(load="db", seconds=20)
def test_a_solid_template_over_a_box_template_is_refused_past_a_partly_covering_solid_one(site):
    """An old solid template on the mark's left half (listed first: its exact pixels) and a box one on the right."""
    ch = _clean_and_speckled_stamps(site)
    _record(site, blank.parse(f"{ch}:1", LEFT_SPECKLED, None, None, INFILL))
    box, _ = _record(site, blank.parse(f"{ch}:0", RIGHT_CLEAN, None, WHITE))
    with pytest.raises(workflow.Refused, match=rf"decision {box} overlaps this mark only partially"):
        blank.propose(site.cfg, blank.parse(f"{ch}:1", WHOLE_SPECKLED, None, None, INFILL))


@budget(load="db", seconds=30)
@pytest.mark.parametrize("narrow", ["300,500,409,540", "304,504,420,536", "310,502,440,538", "330,500,430,540"])
def test_a_wider_solid_template_cut_from_the_old_ones_own_page_is_recorded(site, narrow):
    """Both score the same on that page: the larger one takes the mark."""
    ch = _clean_and_speckled_stamps(site)
    old, _ = _record(site, blank.parse(f"{ch}:1", narrow, None, None, INFILL))
    new, text = _record(site, blank.parse(f"{ch}:1", WHOLE_SPECKLED, None, None, INFILL))
    assert new > old, "a decision of its own"
    assert "page 1 (1)" in text, "it wins its own mark"


@budget(load="db", seconds=20)
def test_a_smaller_solid_template_crossing_one_from_its_own_page_is_refused(site):
    """Both score the same there, so the larger old one would take the mark: the new one would never paint."""
    ch = _clean_and_speckled_stamps(site)
    old, _ = _record(site, blank.parse(f"{ch}:1", "300,500,430,540", None, None, INFILL))
    args = blank.parse(f"{ch}:1", "400,500,490,540", None, None, INFILL)
    why = rf"decision {old} .*undo its act first, or cut the template from another page"
    with pytest.raises(workflow.Refused, match=why):
        blank.propose(site.cfg, args)


@pytest.mark.parametrize(
    ("left_at", "why"),
    [
        ("0", r": paint decision 2 covers this mark .*: undo its act first, "),
        ("1", r": paint decisions (1, 2|2, 1) cover this mark .*: undo their acts first, "),
    ],
    ids=["left-from-clean-pixels", "both-from-this-page"],
)
@budget(load="db", seconds=20)
def test_the_refusal_names_only_the_templates_that_take_the_mark(site, left_at, why):
    """2 solid templates each cover a part; the smaller new one outscores only one cut from another page's pixels."""
    ch = _clean_and_speckled_stamps(site)
    left_box = {"0": "100,100,200,140", "1": "300,500,400,540"}[left_at]
    left, _ = _record(site, blank.parse(f"{ch}:{left_at}", left_box, None, None, INFILL))
    right, _ = _record(site, blank.parse(f"{ch}:1", "400,500,490,540", None, None, INFILL))
    assert (left, right) == (1, 2), "the ids the refusals name"
    args = blank.parse(f"{ch}:1", "360,500,440,540", None, None, INFILL)
    with pytest.raises(workflow.Refused, match=why):
        blank.propose(site.cfg, args)


@budget(load="db", seconds=20)
def test_a_published_file_whose_stamp_the_old_template_wins_is_not_counted_or_reached(site):
    stamp = icon_stamp(mirrored=False)
    stamp[:, :34] = 0  # a large black icon: the old template does not fit the letters alone
    letters = _speckled(stamp[:, 36:])
    ch = _write_pages(site, _stamped(stamp, (100, 100)), _stamped(letters, (300, 500)))
    path = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "ch001.cbz"
    path.parent.mkdir(parents=True, exist_ok=True)
    archive.write(path, [("001.png", _png_bytes(_stamped(stamp, (200, 300))))])
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute(
            """INSERT INTO published_file (series_id, library_path, identity, state, origin)
            SELECT id, %s, %s, 'confirmed', 'pipeline' FROM series WHERE rules_key = 'Alpha'""",
            (config.to_stored(site.cfg, path), json.dumps(["", None, None, "1", ""])),
        )
    old, _ = _record(site, blank.parse(f"{ch}:0", "100,100,290,140", None, None, INFILL))
    _, text = _record(site, blank.parse(f"{ch}:1", "300,500,454,540", None, None, INFILL))
    assert "published files: checked 2, 0 clean hit(s)" in text, "the old template wins the file's only stamp"
    reached = [r[0] for r in site.rows("SELECT decision_id FROM reach")]
    assert reached == [old], "only the template that paints the file puts it on the reach list"


def _draw_mark(page: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Paint a multi-tone patterned mark inside `box` so normalized correlation finds it."""
    x0, y0, x1, y1 = box
    page[y0:y1, x0:x1] = (200, 30, 30)
    page[y0 + 5 : y1 - 5, x0 + 6 : x1 - 6] = (240, 220, 40)
    page[y0 + 9 : y1 - 9, x0 + 12 : x1 - 12] = (30, 30, 180)


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@budget(load="db", seconds=30)
def test_resolve_infill_preview_caps_lama_keeps_flat_and_target_1to1_and_paginates_outlined_grid(
    site, tmp_path, monkeypatch
):
    """Call 1 caps CPU LaMa at 6 infill hits, keeps flat/target 1:1, and paginates remaining outlined crops."""
    mark_box = (60, 60, 140, 120)
    plain_target = np.full((300, 300, 3), 255, np.uint8)
    _draw_mark(plain_target, mark_box)
    art_pages = []
    for _ in range(10):
        pg = np.full((300, 300, 3), 200, np.uint8)
        pg[::4, :] = 60  # textured art -> ring < 98% -> infill hit
        _draw_mark(pg, mark_box)
        art_pages.append(pg)

    ch = _write_pages(site, plain_target, *art_pages)
    resolve_dir = tmp_path / "resolve"
    resolver_store.write_scope(resolve_dir, "r1", ["Alpha"], [])
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, "r1")
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(resolve_dir))

    inpaint_calls: list[int] = []

    def _stub_inpainter(patch_rgb, _mask):
        inpaint_calls.append(1)
        return patch_rgb.copy()

    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: _stub_inpainter)
    args = blank.parse(f"{ch}:0", "60,60,140,120", None, None, blank.BlankOptions(infill=True))
    with closing(db.connect(site.cfg)) as conn:
        act, lines = blank.apply_if_clean(site.cfg, conn, args)
    assert act is None
    assert len(inpaint_calls) == blank.INFILL_PREVIEW_MAX
    assert any("LaMa rendered 6 of 10 infill hits (remaining 4 shown as outlined crops)" in ln for ln in lines), lines
    match_paths = [Path(ln.split("matches: ", 1)[1]) for ln in lines if ln.startswith("matches: ")]
    other_paths = [p for p in match_paths if "other-matches" in p.name]
    stacked_paths = [p for p in match_paths if "other-matches" not in p.name]
    assert stacked_paths, match_paths
    assert other_paths, match_paths
    for op in other_paths:
        with Image.open(op) as im:
            assert max(im.size) <= groups.SHEET_LONG_EDGE
            assert im.width * im.height <= groups.SHEET_PIXELS

    # Flat-only chapter with 0 infill hits writes matches.png and omits other-matches, never loading LaMa.
    for ok_marker in resolve_dir.glob("*.ok"):
        ok_marker.unlink()
    inpaint_calls.clear()
    flat_ch = _write_pages(site, plain_target, plain_target)
    flat_args = blank.parse(f"{flat_ch}:0", "60,60,140,120", None, None, blank.BlankOptions(infill=True))
    with closing(db.connect(site.cfg)) as conn:
        act, flat_lines = blank.apply_if_clean(site.cfg, conn, flat_args)
    assert act is None
    assert inpaint_calls == []
    flat_match_paths = [Path(ln.split("matches: ", 1)[1]) for ln in flat_lines if ln.startswith("matches: ")]
    assert flat_match_paths
    assert not any("other-matches" in p.name for p in flat_match_paths)
    with Image.open(flat_match_paths[0]) as im:
        assert im.height > im.width, "flat hits remain stacked vertically at 1:1"


@budget(load="db", seconds=30)
def test_resolve_infill_ranking_ineligible_orange_and_other_matches_pagination(site, tmp_path, monkeypatch):
    """Named infill target wins slot 0; lowest grad fills next 5; overflow=red, ineligible=orange, paginated >= 2."""
    mask_ok = images.mask_text(np.ones((60, 80), bool))
    mask_big = images.mask_text(np.ones((680, 280), bool))
    grads = [0.95, 0.90, 0.30, 0.85, 0.40, 0.80, 0.50, 0.99, 0.60]
    pages_arr: list[np.ndarray] = []
    for i in range(9):
        pg = np.full((300, 300, 3), (100 + i, 120, 140), np.uint8)
        if i == 7:
            _draw_mark(pg, (60, 60, 140, 120))
        pages_arr.append(pg)
    pages_arr.extend(np.full((700, 300, 3), (100 + i, 120, 140), np.uint8) for i in (9, 10))

    ch = _write_pages(site, *pages_arr)
    resolve_dir = tmp_path / "resolve"
    resolver_store.write_scope(resolve_dir, "r1", ["Alpha"], [])
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, "r1")
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(resolve_dir))

    def _fake_find(rgb, _badges, _width):
        idx = int(rgb[0, 0, 0]) - 100
        if idx in (9, 10):
            m = badges.Match(
                badge=0,
                tight=(10, 10, 290, 690),
                box=(10, 10, 290, 690),
                fill=(100, 120, 140),
                ring_frac=0.5,
                delta=5.0,
                corr=0.9,
                mask=mask_big,
                flat=False,
                shape=False,
                grad=0.10,
            )
            return badges.Finds([], [m])
        m = badges.Match(
            badge=0,
            tight=(60, 60, 140, 120),
            box=(60, 60, 140, 120),
            fill=(100, 120, 140),
            ring_frac=0.5,
            delta=5.0,
            corr=0.9,
            mask=mask_ok,
            flat=False,
            shape=False,
            grad=grads[idx],
        )
        return badges.Finds([], [m])

    rendered_pages: list[int] = []

    def _stub_inpainter(patch_rgb, _mask):
        rendered_pages.append(int(patch_rgb[0, 0, 0]) - 100)
        return patch_rgb.copy()

    monkeypatch.setattr(badges, "find", _fake_find)
    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: _stub_inpainter)
    args = blank.parse(f"{ch}:7", "60,60,140,120", None, None, blank.BlankOptions(infill=True))
    with closing(db.connect(site.cfg)) as conn:
        act, lines = blank.apply_if_clean(site.cfg, conn, args)
    assert act is None
    # Target page 7 (grad 0.99) + 5 lowest grads: 2 (0.30), 4 (0.40), 6 (0.50), 8 (0.60), 5 (0.80).
    assert sorted(rendered_pages) == [2, 4, 5, 6, 7, 8]
    assert any("LaMa rendered 6 of 9 infill hits (remaining 3 shown as outlined crops)" in ln for ln in lines), lines
    other_paths = [Path(ln.split("matches: ", 1)[1]) for ln in lines if "other-matches" in ln]
    assert len(other_paths) >= 2, other_paths
    has_red = False
    has_orange = False
    for op in other_paths:
        with Image.open(op) as im:
            assert max(im.size) <= groups.SHEET_LONG_EDGE
            assert im.width * im.height <= groups.SHEET_PIXELS
            arr = np.asarray(im)
            has_red = has_red or bool(np.all(arr == blank.FOUND, axis=2).any())
            has_orange = has_orange or bool(np.all(arr == blank.SKIPPED, axis=2).any())
    assert has_red, "overflow eligible hits must be outlined in FOUND red"
    assert has_orange, "ineligible hits must be outlined in SKIPPED orange"


def _enter_resolve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    resolve_dir = tmp_path / "resolve"
    resolver_store.write_scope(resolve_dir, "r1", ["Alpha"], [])
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, "r1")
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(resolve_dir))
    return resolve_dir


def _publish_alpha(site: Site, name: str, arr: np.ndarray) -> int:
    path = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    archive.write(path, [("001.png", _png_bytes(arr))])
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        return int(
            db.one_row(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, state, origin)
                SELECT id, %s, %s, 'confirmed', 'pipeline' FROM series WHERE rules_key = 'Alpha' RETURNING id""",
                (config.to_stored(site.cfg, path), json.dumps(["", None, None, name, ""])),
            )[0]
        )


def _match_for(
    box: tuple[int, int, int, int], mask: str, *, grad: float, ring_frac: float, flat: bool = True
) -> badges.Match:
    return badges.Match(
        badge=0,
        tight=box,
        box=box,
        fill=(255, 255, 255),
        ring_frac=ring_frac,
        delta=5.0,
        corr=0.9,
        mask=mask,
        flat=flat,
        shape=False,
        grad=grad,
    )


@budget(load="db", seconds=30)
def test_resolve_infill_call1_edge_ink_prioritizes_labels_and_warns(site, tmp_path, monkeypatch):
    """Call 1 checks own-file `edge_ink` without ring gate, prioritizes it after target, and warns with pages."""
    box = (60, 60, 140, 120)
    mask_ok = images.mask_text(np.ones((60, 80), bool))
    pages_arr: list[np.ndarray] = []
    for i in range(9):
        pg = np.full((300, 300, 3), 255, np.uint8)
        pg[0, 0, 0] = 100 + i
        if i == 0:
            _draw_mark(pg, box)
        if i in (1, 2, 3, 4, 5, 6, 8):
            pg[80:88, 54:60] = 0  # black ink bar crossing the left mask edge on plain white ground
        pages_arr.append(pg)
    ch = _write_pages(site, *pages_arr)
    _enter_resolve(tmp_path, monkeypatch)

    def _fake_find(rgb, _badges, _width):
        idx = int(rgb[0, 0, 0]) - 100
        if idx == 8:
            # Flat hit with ring >= 98% still triggers edge_ink warning (no ring < 98% gate).
            return badges.Finds([_match_for(box, mask_ok, grad=0.95, ring_frac=0.99)], [])
        grad = 0.99 if idx == 0 else (0.10 if idx == 7 else 0.80 + idx * 0.01)
        return badges.Finds([], [_match_for(box, mask_ok, grad=grad, ring_frac=0.50)])

    rendered: list[int] = []
    monkeypatch.setattr(badges, "find", _fake_find)
    monkeypatch.setattr(
        blank.inpaint, "for_config", lambda _cfg: lambda prgb, _m: (rendered.append(int(prgb[0, 0, 0]) - 100), prgb)[1]
    )
    args = blank.parse(f"{ch}:0", "60,60,140,120", None, None, blank.BlankOptions(infill=True))
    with closing(db.connect(site.cfg)) as conn:
        act, lines = blank.apply_if_clean(site.cfg, conn, args)
    assert act is None
    assert sorted(rendered) == [0, 1, 2, 3, 4, 5], "target + 5 own edge_ink beats lower-grad page 7"
    assert any(
        "warning: 7 hit(s) on this file have ink crossing the mask edge (pages: 1, 2, 3, 4, 5, 6, 8)" in ln
        for ln in lines
    ), lines
    assert any("LaMa rendered 6 of 8 infill hits" in ln for ln in lines), lines


@budget(load="db", seconds=30)
def test_resolve_infill_call2_flags_weak_and_edge_ink_and_reuses_cache_on_call3(site, tmp_path, monkeypatch):
    """Call 2 flags cross-file weak/edge_ink (excluding own_label), caches, and Call 3 scans only delta files."""
    box = (60, 60, 140, 120)
    mask_ok = images.mask_text(np.ones((60, 80), bool))
    target_pg = np.full((300, 300, 3), 255, np.uint8)
    target_pg[0, 0, 0] = 100
    _draw_mark(target_pg, box)
    target_pg[80:88, 54:60] = 0  # own-file edge_ink must be excluded by own_label guard on Call 2
    ch = _write_pages(site, target_pg)
    pub_ids: list[int] = []
    for i in range(1, 9):
        pg = np.full((300, 300, 3), 255, np.uint8)
        pg[0, 0, 0] = 100 + i
        if 1 <= i <= 6:
            pg[80:88, 54:60] = 0  # flat edge_ink -> no LaMa needed when top 6 are all flat
        pub_ids.append(_publish_alpha(site, f"ch{i:02d}.cbz", pg))
    resolve_dir = _enter_resolve(tmp_path, monkeypatch)

    def _fake_find(rgb, _badges, _width):
        if rgb.shape[0] < 300 or rgb.shape[1] < 300:
            return badges.Finds([], [])
        idx = int(rgb[0, 0, 0]) - 100
        if idx == 0:
            return badges.Finds([_match_for(box, mask_ok, grad=0.90, ring_frac=0.99)], [])
        if 1 <= idx <= 6:
            return badges.Finds([_match_for(box, mask_ok, grad=0.85, ring_frac=0.99)], [])
        if idx == 7:
            return badges.Finds(
                [
                    _match_for(box, mask_ok, grad=0.25, ring_frac=0.99),
                    _match_for((150, 60, 230, 120), mask_ok, grad=0.28, ring_frac=0.99),
                ],
                [],
            )
        return badges.Finds([_match_for(box, mask_ok, grad=0.90, ring_frac=0.99)], [])  # idx 8 clean

    lama_loads: list[int] = []
    monkeypatch.setattr(badges, "find", _fake_find)
    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: (lama_loads.append(1), (lambda prgb, _m: prgb))[1])
    opened: list[str] = []
    real_read = geometry_cmd.read_cbz
    monkeypatch.setattr(geometry_cmd, "read_cbz", lambda cbz, **kw: (opened.append(cbz.name), real_read(cbz, **kw))[1])
    args = blank.parse(f"{ch}:0", "60,60,140,120", None, None, blank.BlankOptions(infill=True))
    with closing(db.connect(site.cfg)) as conn:
        assert blank.apply_if_clean(site.cfg, conn, args)[0] is None  # Call 1
        act2, lines2 = blank.apply_if_clean(site.cfg, conn, args)  # Call 2
        assert act2 is None
        assert lama_loads == [], "top 6 flagged cross-file hits are flat so LaMa is not loaded"
        assert any("flagged 7 other file(s) for inspection (6 edge ink, 1 grad < 0.32)" in ln for ln in lines2), lines2
        assert any(
            f"other flagged files not shown (1): published file {pub_ids[6]} page 0 (2 flagged hits)" in ln
            for ln in lines2
        ), lines2
        assert any("-others" in ln for ln in lines2), lines2
        assert list(resolve_dir.glob("others-*.ok"))

        # Add pf9 and unconfirm pf8 before Call 3 -> scans only pf9 and drops pf8 from reach.
        pg9 = np.full((300, 300, 3), 255, np.uint8)
        pg9[0, 0, 0] = 109
        pf9 = _publish_alpha(site, "ch09.cbz", pg9)
        conn.execute("UPDATE published_file SET state = 'unconfirmed' WHERE id = %s", (pub_ids[7],))
        opened.clear()
        act3, lines3 = blank.apply_if_clean(site.cfg, conn, args)  # Call 3
        assert act3 is not None
        assert any("series check reused from previous call; 1 new file(s) checked" in ln for ln in lines3), lines3
        assert opened == ["ch09.cbz"], opened
        reached = {r[0] for r in conn.execute("SELECT published_file_id FROM reach").fetchall()}
        assert reached == {*pub_ids[:7], pf9}
        assert not list(resolve_dir.glob("*.ok"))


def _clear_search_state(conn) -> None:
    conn.execute("DELETE FROM reach")
    conn.execute("DELETE FROM act_row")
    conn.execute("DELETE FROM decision_key")
    conn.execute("DELETE FROM decision WHERE found_by = 'search'")
    conn.execute("DELETE FROM act")


def _assert_fallback_full_scan(site, conn, args, marker_ctx: tuple, *, legacy: bool) -> None:
    resolve_dir, dig = marker_ctx
    _clear_search_state(conn)
    geometry_cmd.marker_path(resolve_dir, dig, "preview").write_text("ok\n", encoding="utf-8")
    geometry_cmd.marker_path(resolve_dir, dig, "others").write_text("ok\n", encoding="utf-8")
    if legacy:
        geometry_cmd.save_proposal_cache(
            site.cfg, dig, "Alpha", blank.state(conn, "Alpha"), geometry_cmd.ProposalCache([])
        )
    else:
        geometry_cmd.proposal_cache_path(site.cfg, dig).unlink(missing_ok=True)
    act, lines = blank.apply_if_clean(site.cfg, conn, args)
    assert act is not None
    assert not any("series check reused" in ln for ln in lines), lines
    assert any("published files: checked 4, 3 clean hit(s)" in ln for ln in lines), lines


@budget(load="db", seconds=30)
def test_resolve_infill_call2_clean_records_in_2_calls_and_call3_legacy_cache_falls_back(site, tmp_path, monkeypatch):
    """Single-file records on Call 2; clean other-file shows infill sanity check; legacy cache falls back."""
    box = (60, 60, 140, 120)
    mask_ok = images.mask_text(np.ones((60, 80), bool))
    target_pg = np.full((300, 300, 3), 255, np.uint8)
    target_pg[0, 0, 0] = 100
    _draw_mark(target_pg, box)
    ch = _write_pages(site, target_pg)
    resolve_dir = _enter_resolve(tmp_path, monkeypatch)

    # 1. With 0 other matching files, Call 2 records directly with no -others sheet.
    monkeypatch.setattr(
        badges,
        "find",
        lambda rgb, _b, _w: (
            badges.Finds([], [])
            if rgb.shape[0] < 300 or rgb.shape[1] < 300 or int(rgb[0, 0, 0]) != 100
            else badges.Finds([_match_for(box, mask_ok, grad=0.90, ring_frac=0.99)], [])
        ),
    )
    args = blank.parse(f"{ch}:0", "60,60,140,120", None, None, blank.BlankOptions(infill=True))
    with closing(db.connect(site.cfg)) as conn:
        assert blank.apply_if_clean(site.cfg, conn, args)[0] is None  # Call 1
        act_single, lines_single = blank.apply_if_clean(site.cfg, conn, args)  # Call 2
        assert act_single is not None
        assert not any("-others" in ln for ln in lines_single), lines_single
        assert not list(resolve_dir.glob("*.ok"))

        # 2. Clean other-file matches (1 flat, 1 infill): Call 2 shows infill sanity check, Call 3 reuses cache.
        _clear_search_state(conn)
        flat_pg, infill_pg = np.full((300, 300, 3), 255, np.uint8), np.full((300, 300, 3), 255, np.uint8)
        flat_pg[0, 0, 0], infill_pg[0, 0, 0] = 101, 102
        infill_pg2 = np.full((300, 300, 3), 255, np.uint8)
        infill_pg2[0, 0, 0] = 103
        _publish_alpha(site, "clean_flat.cbz", flat_pg)
        pf_infill = _publish_alpha(site, "clean_infill.cbz", infill_pg)
        _publish_alpha(site, "clean_infill_hi.cbz", infill_pg2)

        def _find_clean_others(rgb, _b, _w):
            if rgb.shape[0] < 300 or rgb.shape[1] < 300:
                return badges.Finds([], [])
            tag = int(rgb[0, 0, 0])
            if tag == 101:
                return badges.Finds([_match_for(box, mask_ok, grad=0.60, ring_frac=0.99)], [])
            if tag == 102:
                return badges.Finds([], [_match_for(box, mask_ok, grad=0.80, ring_frac=0.50)])
            if tag == 103:
                return badges.Finds([], [_match_for(box, mask_ok, grad=0.95, ring_frac=0.50)])
            return badges.Finds([_match_for(box, mask_ok, grad=0.90, ring_frac=0.99)], [])

        monkeypatch.setattr(badges, "find", _find_clean_others)
        monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: lambda prgb, _m: prgb)
        _, lines1 = blank.apply_if_clean(site.cfg, conn, args)  # Call 1
        dig = next(ln.split("digest: ", 1)[1] for ln in lines1 if ln.startswith("digest: "))
        act2, lines2 = blank.apply_if_clean(site.cfg, conn, args)  # Call 2
        assert act2 is None
        assert any(
            f"other-file sanity check (0 flagged): published file {pf_infill} page 0 infill grad=0.80" in ln
            for ln in lines2
        ), lines2
        assert any("-others" in ln for ln in lines2), lines2
        act2_confirm, lines2_confirm = blank.apply_if_clean(site.cfg, conn, args)  # Call 3
        assert act2_confirm is not None
        assert any("series check reused from previous call; 0 new file(s) checked" in ln for ln in lines2_confirm)
        assert not list(resolve_dir.glob("*.ok"))

        # 3 & 4. Legacy cache and missing cache both fall back to full scan on Call 3.
        _assert_fallback_full_scan(site, conn, args, (resolve_dir, dig), legacy=True)
        _assert_fallback_full_scan(site, conn, args, (resolve_dir, dig), legacy=False)


@budget(load="pure")
def test_stacked_sheets_widens_for_edge_ink_label_within_tile_cap():
    """Narrow tiles widen `geometry_cmd.stacked_sheets` so `[edge ink!]` labels fit without clipping."""
    tiny = Image.new("RGB", (80, 60), "white")
    long_lbl = "[edge ink!] published file 123 page 45 infill grad=0.12 (3 flagged hits)"
    sheet = geometry_cmd.stacked_sheets([(long_lbl, tiny)])[0]
    need_w = int(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(long_lbl)) + 6
    assert sheet.width >= need_w
    assert sheet.width <= geometry_cmd.TILE_W + 8


@budget(load="db", seconds=30)
def test_resolve_infill_call2_infill_and_ineligible_and_flagged_count(site, tmp_path, monkeypatch):
    """Call 2 invokes LaMa lazily for `infill=True`, skips ineligible cross-files, and counts multi-hit files."""
    box = (60, 60, 140, 120)
    mask_ok = images.mask_text(np.ones((60, 80), bool))
    mask_big = images.mask_text(np.ones((680, 280), bool))
    target_pg = np.full((300, 300, 3), 255, np.uint8)
    target_pg[0, 0, 0] = 100
    _draw_mark(target_pg, box)
    ch = _write_pages(site, target_pg)
    inf_pg = np.full((300, 300, 3), 255, np.uint8)
    inf_pg[0, 0, 0] = 101
    other_pf = _publish_alpha(site, "infill_weak.cbz", inf_pg)
    big_pg = np.full((700, 300, 3), 255, np.uint8)
    big_pg[0, 0, 0] = 102
    _publish_alpha(site, "ineligible.cbz", big_pg)
    _enter_resolve(tmp_path, monkeypatch)

    def _fake_find(rgb, _badges, _width):
        if rgb.shape[0] < 300 or rgb.shape[1] < 300:
            return badges.Finds([], [])
        idx = int(rgb[0, 0, 0]) - 100
        if idx == 0:
            return badges.Finds([_match_for(box, mask_ok, grad=0.90, ring_frac=0.99)], [])
        if idx == 1:
            m1 = _match_for(box, mask_ok, grad=0.20, ring_frac=0.50, flat=False)
            m2 = _match_for((150, 60, 230, 120), mask_ok, grad=0.25, ring_frac=0.50, flat=False)
            return badges.Finds([], [m1, m2])
        return badges.Finds([], [_match_for((10, 10, 290, 690), mask_big, grad=0.10, ring_frac=0.50, flat=False)])

    lama_calls: list[int] = []
    monkeypatch.setattr(badges, "find", _fake_find)
    monkeypatch.setattr(
        blank.inpaint, "for_config", lambda _cfg: lambda prgb, _m: (lama_calls.append(1), prgb.copy())[1]
    )
    args = blank.parse(f"{ch}:0", "60,60,140,120", None, None, blank.BlankOptions(infill=True))
    with closing(db.connect(site.cfg)) as conn:
        assert blank.apply_if_clean(site.cfg, conn, args)[0] is None
        act2, lines2 = blank.apply_if_clean(site.cfg, conn, args)
    assert act2 is None
    assert lama_calls == [1], "Call 2 must run LaMa for the flagged infill=True cross-file hit"
    assert any("flagged 1 other file(s) for inspection (0 edge ink, 1 grad < 0.32)" in ln for ln in lines2), lines2
    other_paths = [Path(ln.split("matches: ", 1)[1]) for ln in lines2 if "-others" in ln]
    assert len(other_paths) == 1
    expected_lbl = f"published file {other_pf} page 0 infill grad=0.20 (2 flagged hits)"
    need_w = int(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(expected_lbl)) + 6
    with Image.open(other_paths[0]) as im:
        assert im.width >= need_w


@budget(load="db", seconds=30)
def test_resolve_infill_file_mode_excludes_own_label_and_refuses_unreadable_other(site, tmp_path, monkeypatch):
    """`--file` mode excludes own published file on Call 2; unreadable other CBZ raises Refused before `shown`."""
    box = (60, 60, 140, 120)
    mask_ok = images.mask_text(np.ones((60, 80), bool))
    target_pg = np.full((300, 300, 3), 255, np.uint8)
    target_pg[0, 0, :2] = (100, 77)
    _draw_mark(target_pg, box)
    target_pg[80:88, 54:60] = 0
    pf_own = _publish_alpha(site, "own.cbz", target_pg)
    other_pg = np.full((300, 300, 3), 255, np.uint8)
    other_pg[0, 0, :2] = (101, 77)
    other_pg[80:88, 54:60] = 0
    _publish_alpha(site, "other.cbz", other_pg)
    resolve_dir = _enter_resolve(tmp_path, monkeypatch)

    monkeypatch.setattr(
        badges,
        "find",
        lambda rgb, _b, _w: (
            badges.Finds([], [])
            if rgb.shape[0] < 300 or rgb.shape[1] < 300 or int(rgb[0, 0, 1]) != 77
            else badges.Finds([_match_for(box, mask_ok, grad=0.85, ring_frac=0.99)], [])
        ),
    )
    args = blank.parse(f"{pf_own}:0", "60,60,140,120", None, None, blank.BlankOptions(infill=True, is_file=True))
    with closing(db.connect(site.cfg)) as conn:
        assert blank.apply_if_clean(site.cfg, conn, args)[0] is None
        orig_read = geometry_cmd.read_cbz
        call_n = 0

        def _break_on_render(cbz, **kw):
            nonlocal call_n
            if cbz.name == "other.cbz":
                call_n += 1
                if call_n >= 2:
                    return None
            return orig_read(cbz, **kw)

        monkeypatch.setattr(geometry_cmd, "read_cbz", _break_on_render)
        with pytest.raises(workflow.Refused, match="archive cannot be read"):
            blank.apply_if_clean(site.cfg, conn, args)
    assert not list(resolve_dir.glob("others-*.ok"))

    # Without the read failure, only `other.cbz` is flagged (own published file excluded).
    monkeypatch.setattr(geometry_cmd, "read_cbz", orig_read)
    with closing(db.connect(site.cfg)) as conn:
        act2, lines2 = blank.apply_if_clean(site.cfg, conn, args)
    assert act2 is None
    assert any("flagged 1 other file(s) for inspection (1 edge ink, 0 grad < 0.32)" in ln for ln in lines2), lines2


@budget(load="db", seconds=30)
def test_human_blank_infill_propose_caps_lama_warns_edge_ink_and_paginates_other_matches(site, monkeypatch):
    """Outside `junk resolve`, `blank.propose(..., infill=True)` caps LaMa at 6, warns on edge ink, and paginates."""
    box = (60, 60, 140, 120)
    mask_ok = images.mask_text(np.ones((60, 80), bool))
    pages_arr: list[np.ndarray] = []
    for i in range(9):
        pg = np.full((300, 300, 3), 255, np.uint8)
        pg[0, 0, :2] = (100 + i, 55)
        if i == 0:
            _draw_mark(pg, box)
        if i in (1, 2):
            pg[80:88, 54:60] = 0
        pages_arr.append(pg)
    ch = _write_pages(site, *pages_arr)
    monkeypatch.setattr(
        badges,
        "find",
        lambda rgb, _b, _w: (
            badges.Finds([], [])
            if rgb.shape[0] < 300 or rgb.shape[1] < 300 or int(rgb[0, 0, 1]) != 55
            else badges.Finds([], [_match_for(box, mask_ok, grad=0.80, ring_frac=0.50)])
        ),
    )
    inpaint_calls: list[int] = []
    monkeypatch.setattr(
        blank.inpaint, "for_config", lambda _cfg: lambda prgb, _m: (inpaint_calls.append(1), prgb.copy())[1]
    )
    args = blank.parse(f"{ch}:0", "60,60,140,120", None, None, blank.BlankOptions(infill=True))
    lines = blank.propose(site.cfg, args)
    assert len(inpaint_calls) == blank.INFILL_PREVIEW_MAX
    assert any("preview: LaMa rendered 6 of 9 infill hits (remaining 3 shown as outlined crops)" in ln for ln in lines)
    assert any("warning: 2 hit(s) on this file have ink crossing the mask edge (pages: 1, 2)" in ln for ln in lines)
    other_paths = [Path(ln.split("matches: ", 1)[1]) for ln in lines if "other-matches" in ln]
    assert other_paths
    for op in other_paths:
        with Image.open(op) as im:
            assert max(im.size) <= groups.SHEET_LONG_EDGE
            assert im.width * im.height <= groups.SHEET_PIXELS


@budget(load="db", seconds=30)
def test_flat_blank_propose_paginates_matches_sheets_and_scales_tall_tiles(site, monkeypatch):
    """Flat `blank.propose` paginates large match sets via `matches_sheets`, and tall tiles scale to sheet caps."""
    tall_tile = Image.new("RGB", (400, 1400), "white")
    tall_sheets = blank.matches_sheets([("tall", tall_tile)])
    assert len(tall_sheets) == 1
    assert tall_sheets[0].height <= groups.SHEET_LONG_EDGE
    assert tall_sheets[0].width * tall_sheets[0].height <= groups.SHEET_PIXELS

    box = (60, 60, 140, 120)
    mask_ok = images.mask_text(np.ones((60, 80), bool))
    pages_arr: list[np.ndarray] = []
    for i in range(24):
        pg = np.full((300, 300, 3), 255, np.uint8)
        pg[0, 0, :2] = (100 + i, 66)
        if i == 0:
            _draw_mark(pg, box)
        pages_arr.append(pg)
    ch = _write_pages(site, *pages_arr)
    monkeypatch.setattr(
        badges,
        "find",
        lambda rgb, _b, _w: (
            badges.Finds([], [])
            if rgb.shape[0] < 300 or rgb.shape[1] < 300 or int(rgb[0, 0, 1]) != 66
            else badges.Finds([_match_for(box, mask_ok, grad=0.90, ring_frac=0.99)], [])
        ),
    )
    args = blank.parse(f"{ch}:0", "60,60,140,120", None, "255,255,255")
    lines = blank.propose(site.cfg, args)
    match_paths = [Path(ln.split("matches: ", 1)[1]) for ln in lines if ln.startswith("matches: ")]
    assert len(match_paths) >= 2, match_paths
    assert match_paths[0].name.endswith("-matches.png")
    assert match_paths[1].name.endswith("-matches-2.png")
    for mp in match_paths:
        with Image.open(mp) as im:
            assert max(im.size) <= groups.SHEET_LONG_EDGE
            assert im.width * im.height <= groups.SHEET_PIXELS


@budget(load="db", seconds=20)
def test_infill_refuses_plain_ground_match_failing_infill_safety(site, tmp_path, monkeypatch):
    """`blank --infill` runs coverage and `infill_safety` on plain-ground matches too, using `target_label`."""
    box = (60, 60, 140, 120)
    mask_ok = images.mask_text(np.ones((60, 80), bool))
    pg = np.full((300, 300, 3), 255, np.uint8)
    _draw_mark(pg, box)
    pf_id = _publish_alpha(site, "plain_own.cbz", pg)
    _enter_resolve(tmp_path, monkeypatch)
    monkeypatch.setattr(
        badges,
        "find",
        lambda *_a, **_kw: badges.Finds([_match_for(box, mask_ok, grad=0.90, ring_frac=0.99)], []),
    )
    monkeypatch.setattr(outcome, "paint_mask_covers_search", lambda *_a, **_kw: False)
    args = blank.parse(f"{pf_id}:0", "60,60,140,120", None, None, blank.BlankOptions(is_file=True, infill=True))
    with (
        closing(db.connect(site.cfg)) as conn,
        pytest.raises(workflow.Refused, match=rf"file {pf_id}: --infill refused \(paint mask does not cover"),
    ):
        blank.apply_if_clean(site.cfg, conn, args)

    monkeypatch.setattr(outcome, "paint_mask_covers_search", lambda *_a, **_kw: True)
    monkeypatch.setattr(outcome, "infill_safety", lambda *_a, **_kw: (False, "box too wide"))
    with (
        closing(db.connect(site.cfg)) as conn,
        pytest.raises(workflow.Refused, match=rf"file {pf_id}: --infill refused \(box too wide\)"),
    ):
        blank.apply_if_clean(site.cfg, conn, args)


@budget(load="db", seconds=30)
@pytest.mark.parametrize(
    "case",
    [
        (False, 1, 3, "pf7", "pf6"),
        (True, 1, 5, "pf6", "pf7"),
        (False, 1, 2, "pf6", "pf7"),
        (False, 3, 3, "pf6", "pf7"),
    ],
    ids=[
        "promotes-3-hit-outlier",
        "keeps-edge-ink-slot6",
        "ignores-under-min-hits",
        "ignores-tie-with-shown-max",
    ],
)
def test_resolve_paint_check_slot6_outlier_promotion(site, tmp_path, monkeypatch, case):
    """Call 2 swaps the top overflow outlier (>= 3 hits, > shown max) into slot 6 only when slot 6 lacks `edge_ink`."""
    slot6_edge_ink, pf2_hits, overflow_hits, expected_slot6, expected_overflow = case
    boxes = (
        (60, 60, 140, 120),
        (180, 60, 260, 120),
        (60, 160, 140, 220),
        (180, 160, 260, 220),
        (60, 260, 140, 320),
    )
    mask_ok = images.mask_text(np.ones((60, 80), bool))
    target_pg = np.full((400, 400, 3), 255, np.uint8)
    target_pg[0, 0, 0] = 100
    _draw_mark(target_pg, boxes[0])
    ch = _write_pages(site, target_pg)
    pub_ids: dict[str, int] = {}
    for i in range(1, 9):
        pg = np.full((400, 400, 3), 255, np.uint8)
        pg[0, 0, 0] = 100 + i
        if 1 <= i <= 5 or (i == 6 and slot6_edge_ink):
            pg[80:88, 54:60] = 0
        pub_ids[f"pf{i}"] = _publish_alpha(site, f"ch{i:02d}.cbz", pg)
    _enter_resolve(tmp_path, monkeypatch)

    def _matches(count: int, grad: float) -> list[badges.Match]:
        return [_match_for(boxes[k], mask_ok, grad=grad, ring_frac=0.99) for k in range(count)]

    def _fake_find(rgb, _badges, _width):
        if rgb.shape[0] < 400 or rgb.shape[1] < 400:
            return badges.Finds([], [])
        idx = int(rgb[0, 0, 0]) - 100
        if idx == 0:
            return badges.Finds(_matches(1, 0.90), [])
        if 1 <= idx <= 5:
            return badges.Finds(_matches(pf2_hits if idx == 2 else 1, 0.10 + idx * 0.01), [])
        if idx == 6:
            return badges.Finds(_matches(2, 0.20), [])
        if idx == 7:
            return badges.Finds(_matches(overflow_hits, 0.25), [])
        return badges.Finds(_matches(1, 0.26), [])

    monkeypatch.setattr(badges, "find", _fake_find)
    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: lambda prgb, _m: prgb)
    args = blank.parse(f"{ch}:0", "60,60,140,120", None, None, blank.BlankOptions(infill=True))
    with closing(db.connect(site.cfg)) as conn:
        assert blank.apply_if_clean(site.cfg, conn, args)[0] is None
        act2, lines2 = blank.apply_if_clean(site.cfg, conn, args)
    assert act2 is None
    not_shown = [ln for ln in lines2 if "other flagged files not shown (2):" in ln]
    assert len(not_shown) == 1, lines2
    assert f"published file {pub_ids[expected_overflow]} page 0" in not_shown[0], not_shown[0]
    assert f"published file {pub_ids[expected_slot6]} page 0" not in not_shown[0], not_shown[0]


WIDE = (100, 400, 660, 470)  # a banner 70% of the page's width
WIDE_ARGS = ",".join(map(str, WIDE))
TOO_WIDE_ARGS = "20,400,780,470"


def _banner_page(seed: int) -> np.ndarray:
    """Return an 800x1000 page of art with a banner at WIDE."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 256, (250, 200, 3), dtype=np.uint8))
    im = small.resize((800, 1000), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(im)
    for n in range(14):
        x = WIDE[0] + 40 * n
        draw.rectangle((x, WIDE[1], x + 18 + n, WIDE[3] - 1), fill=(255, 255, 255), outline=(0, 0, 0), width=4)
    draw.line((WIDE[0], 435, WIDE[2] - 1, 435), fill=(0, 0, 0), width=5)
    return np.asarray(im).copy()


def _wide(target: str, options: blank.BlankOptions = INFILL) -> blank.BlankArgs:
    return blank.parse(target, WIDE_ARGS, None, None, options)


@budget(load="db", seconds=20)
def test_a_wide_infill_is_recorded_as_exact_and_paints_its_own_page_only(site, monkeypatch):
    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: lambda rgb, _m: rgb)
    page = _banner_page(1)
    sibling = _banner_page(2)
    ch = _write_pages(site, page, sibling)
    first, text = _record(site, _wide(f"{ch}:0"))
    assert "page 1" not in text, "the sibling page is no match"
    second, _ = _record(site, _wide(f"{ch}:1"))
    with closing(db.connect(site.cfg)) as conn:
        by_id = {t.decision.id: t for t in decision_store.search_templates(conn, "Alpha").values()}
    assert by_id[first].badge.exact
    assert by_id[second].badge.exact, "the first one does not stand in its way"
    small, _ = _record(
        site, blank.parse(f"{_write_pages(site, _small_mark(page))}:0", "300,700,420,760", None, None, INFILL)
    )
    with closing(db.connect(site.cfg)) as conn:
        by_id = {t.decision.id: t for t in decision_store.search_templates(conn, "Alpha").values()}
    assert not by_id[small].badge.exact, "a paint within the usual limits stays usual"


def _small_mark(page: np.ndarray) -> np.ndarray:
    out = page.copy()
    _draw_mark(out, (300, 700, 420, 760))
    return out


@budget(load="db", seconds=20)
def test_a_wide_infill_of_a_file_needs_its_original_on_disk(site, monkeypatch):
    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: lambda rgb, _m: rgb)
    fid = _publish_alpha(site, "wide.cbz", _banner_page(1))
    args = blank.parse(f"{fid}:0", WIDE_ARGS, None, None, blank.BlankOptions(infill=True, is_file=True))
    with pytest.raises(workflow.Refused, match=rf"file {fid}: a paint this large needs the file's original"):
        blank.propose(site.cfg, args)
    _keep_original(site, fid, _banner_page(1))
    blank.propose(site.cfg, args)
    twin = _publish_alpha(site, "twin.cbz", _banner_page(1))
    with pytest.raises(workflow.Refused, match=rf"file {twin}: a paint this large"):
        blank.propose(site.cfg, args)


def _keep_original(site, fid: int, page: np.ndarray) -> None:
    original = config.abs_path(site.cfg["paths"]["retention"]) / f"{fid}.cbz"
    archive.write(original, [("001.png", _png_bytes(page))])
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE published_file SET original = %s, source_name = 'wide' WHERE id = %s",
            (config.to_stored(site.cfg, original), fid),
        )


@budget(load="db", seconds=20)
def test_a_wide_infill_of_a_published_chapter_needs_its_files_original_too(site, monkeypatch):
    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: lambda rgb, _m: rgb)
    page = _banner_page(1)
    ch = _write_pages(site, page)
    fid = _publish_alpha(site, "chapter.cbz", page)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET published_file_id = %s WHERE id = %s", (fid, ch))
    with pytest.raises(workflow.Refused, match=rf"file {fid}: a paint this large needs the file's original"):
        blank.propose(site.cfg, _wide(f"{ch}:0"))
    _keep_original(site, fid, page)
    digest_of(blank.propose(site.cfg, _wide(f"{ch}:0")))


@budget(load="db", seconds=20)
def test_an_infill_past_the_wide_limits_is_refused_with_those_limits(site):
    ch = _write_pages(site, _banner_page(1))
    with pytest.raises(workflow.Refused, match="exceeds 90% of page width"):
        blank.propose(site.cfg, blank.parse(f"{ch}:0", TOO_WIDE_ARGS, None, None, INFILL))


@budget(load="db", seconds=20)
def test_a_wide_infill_inside_junk_resolve_is_for_a_mark_in_the_named_file_alone(site, tmp_path, monkeypatch):
    monkeypatch.setattr(blank.inpaint, "for_config", lambda _cfg: lambda rgb, _m: rgb)
    page = _banner_page(1)
    fid = _publish_alpha(site, "wide.cbz", page)
    _keep_original(site, fid, page)
    args = blank.parse(f"{fid}:0", WIDE_ARGS, None, None, blank.BlankOptions(infill=True, is_file=True))
    folder = _enter_resolve(tmp_path, monkeypatch)

    def scoped(decision_id: int | None, only_file: int | None) -> None:
        item = resolver_store.ScopeItem(1, "Alpha", "signature", "k", decision_id, only_file)
        resolver_store.write_scope(folder, "r1", ["Alpha"], [item])

    for only_file in (None, fid + 1):
        scoped(None, only_file)
        with pytest.raises(workflow.Refused, match="when no other file holds its mark"):
            blank.propose(site.cfg, args)
    scoped(7, fid)
    with pytest.raises(workflow.Refused, match="needs --resolves"):
        blank.propose(site.cfg, args)
    scoped(None, fid)
    digest_of(blank.propose(site.cfg, args))
