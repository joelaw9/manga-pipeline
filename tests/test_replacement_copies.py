"""Search templates on replacement copies (SPEC "Junk decisions", Decisions: learned on).

A mark made on 1 copy of a chapter is not painted on a download of another source or group that replaces a library file.
"""

import dataclasses
import json
from contextlib import closing
from typing import cast

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import config, db, export, intake, library_copy, process, rewrite, source_sample, workflow
from manga_pipeline.junk import backup, badges, blank, check, cut, decision_store, geometry_cmd, locate, redecide
from manga_pipeline.junk import sweep as junk_sweep
from manga_pipeline.stages import junk as junk_stage
from scripts import junk_journal

from tests import pages as fx
from tests import test_source_sample as sampling
from tests.builders import WinFileNotFoundError, add_chapter, add_series, present, site_cfg
from tests.test_better_copies import copy as better_copy
from tests.test_better_copies import library as bulk_library
from tests.test_better_copies import row as file_named
from tests.test_better_copies import through
from tests.test_junk_locate import (
    _item_for,
    _mock_boxes,
    _seed_search_decision,
    _textured_stamp,
    key_of_red,
    publish,
    write_cbz,
)
from tests.test_junk_stage import INK_AT, INK_BOX, Site, inked, inked_cbz
from tests.test_junk_stages import run_main
from tests.test_junk_sweep import _add_file, _create_series
from tests.test_rebuilds import file_row, rebuild, run_rebuild
from tests.test_restore import reread, restore
from tests.test_rewrites import crash_after
from tests.timing import budget
from tests.world import World, bulk_record

FAN, OTHER_SOURCE = '["Src (EN)", "fan"]', '["Elsewhere", "fan"]'
LIBRARY_FILE = '[null, ""]'
SERIES_NAME = "Alpha"
MARK = (INK_AT[0] + INK_BOX[0], INK_AT[1] + INK_BOX[1], INK_AT[0] + INK_BOX[2], INK_AT[1] + INK_BOX[3])


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def _before(tpl, other_key):
    """Return the template with 1 pixel changed so that it is searched before `other_key`'s on every platform.

    Templates are searched by the hash of their PNG, whose bytes differ between zlib builds.
    """
    for value in range(256):
        luma = tpl.luma.copy()
        luma[0, 0] = value
        found = dataclasses.replace(tpl, luma=luma)
        ids = [decision_store.search_template_id(k) for k in (badges.search_key(found), other_key)]
        if ids[0] < ids[1]:
            return found
    pytest.fail("no such template")


def add_mark(cfg, learned_on, *, key=SERIES_NAME, seed=21, before=None):
    """Store a paint template of the ink mark, learned on a copy; return its decision id. before: as `_before`."""
    page = inked(seed)
    tpl = present(badges.make(page, MARK, page.shape[1], (0, 0, 0)))
    tpl = tpl if before is None else _before(tpl, before)
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        return present(
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=key,
                    nature="junk",
                    determiner="human",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("template", badges.search_key(tpl)),),
                    found_by="search",
                    geometry=json.dumps({"kind": "paint", "fill": [0, 0, 0], "shape": False, "infill": False}),
                    learned_on=learned_on,
                ),
            ).decision_id
        )


# the copy a chapter or file is


def _identity(group, number="1", season=None):
    return json.dumps([group, season, "", number, ""])


def _seed_chapter(cfg, conn, sid, **columns):
    """Add a chapter of Src's Fan group whose download is on disk, at junk."""
    path = config.abs_path(cfg["paths"]["downloads"]) / "mangas" / "Src (EN)" / SERIES_NAME / "Fan_Chapter 1.cbz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fx.png_cbz([np.zeros((8, 8, 3), np.uint8)]))
    given = {"source": "Src (EN)", "download_path": config.to_stored(cfg, path), **columns}
    identity = given.pop("identity", _identity("fan"))
    kind = given.pop("kind", "download")
    cid = add_chapter(conn, sid, identity, "junk", **given)
    with db.transaction(conn):
        conn.execute("UPDATE chapter SET kind = %s WHERE id = %s", (kind, cid))
    return db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))


def _seed_file(cfg, conn, sid, number="1", **options):
    """Add a confirmed file holding chapter `number`; options: group, source, replaced, name, on_disk."""
    group, source, replaced = options.get("group", ""), options.get("source"), options.get("replaced", False)
    name = options.get("name")
    path = config.abs_path(cfg["paths"]["library"]) / SERIES_NAME / (name or f"Ch.{number}.cbz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if options.get("on_disk", True):
        path.write_bytes(fx.png_cbz([np.zeros((8, 8, 3), np.uint8)]))
    with db.transaction(conn):
        return int(
            db.one_row(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, source, replaced, state, origin)
                VALUES (%s, %s, %s, %s, %s, 'confirmed', 'pipeline') RETURNING id""",
                (sid, config.to_stored(cfg, path), _identity(group, number), source, replaced),
            )[0]
        )


REPLACED_FAN = {"source": "Src (EN)", "group": "fan", "replaced": True}


@budget(load="db", seconds=10)
@pytest.mark.parametrize(
    ("files", "columns", "want"),
    [
        ([{"number": "2"}], {}, None),
        ([{}], {}, FAN),
        ([{"source": "Src (EN)", "group": "official"}], {}, FAN),
        ([{"on_disk": False}], {}, None),
        ([{}, {"name": "Ch.1 (2).cbz"}], {}, FAN),
        ([{}], {"published_file_id": 1}, FAN),
        ([{}], {"published_file_id": 1, "download_path": "staging/adopted/1/Ch.1.cbz"}, None),
        ([REPLACED_FAN], {"published_file_id": 1, "download_path": "staging/adopted/1/Ch.1.cbz"}, FAN),
        ([{}], {"published_file_id": 1, "download_path": None, "kind": "rewrite"}, None),
        ([REPLACED_FAN], {"published_file_id": 1, "download_path": None, "kind": "rewrite"}, FAN),
        ([{}], {"identity": _identity("fan", season=2)}, None),
        ([{"source": "Src (EN)", "group": "fan"}], {"status": "done"}, None),
        ([REPLACED_FAN], {"status": "done"}, FAN),
        ([{}], {"status": "done"}, FAN),
    ],
    ids=[
        "continuing",
        "over-a-library-file",
        "over-another-group",
        "file-gone",
        "2-files",
        "took-its-file",
        "conversion",
        "rebuild-of-a-replaced-file",
        "rework",
        "rework-of-a-replaced-file",
        "another-season",
        "published-as-its-file",
        "published-over-a-file",
        "done-beside-another-copy",
    ],
)
def test_the_copy_a_chapters_templates_are_limited_to(tmp_path, files, columns, want):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, SERIES_NAME)
        ids = [_seed_file(cfg, conn, sid, **f) for f in files]
        assert ids[0] == 1, "the cases name the first file"
        chapter = _seed_chapter(cfg, conn, sid, **columns)
        assert library_copy.copy_limit(cfg, chapter, library_copy.confirmed_files(conn, sid)) == want


@budget(load="db", seconds=10)
@pytest.mark.parametrize(("volume", "want"), [("1", FAN), ("2", None)], ids=["same-volume", "another-volume"])
def test_the_same_number_of_another_volume_is_a_continuing_download(tmp_path, volume, want):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, SERIES_NAME)
        fid = _seed_file(cfg, conn, sid)
        with db.transaction(conn):
            conn.execute(
                "UPDATE published_file SET comicinfo_volume = '1', volume_source = 'filename' WHERE id = %s", (fid,)
            )
        chapter = _seed_chapter(cfg, conn, sid, download_comicinfo=json.dumps({"Volume": volume}))
        assert library_copy.copy_limit(cfg, chapter, library_copy.confirmed_files(conn, sid)) == want


# the junk stage


def blanks(site, chapter_id):
    """Return the pages the newest dossier of a chapter paints."""
    ((document,),) = site.rows(
        "SELECT document FROM dossier WHERE chapter_id = %s ORDER BY id DESC LIMIT 1", chapter_id
    )
    return [op["page"] for op in json.loads(document)["edit"]["ops"] if op["op"] == "blank"]


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(junk_stage.ocr, "text", lambda _im, _device, _model_dir: "")
    return Site(tmp_path, monkeypatch)


def arrive(site, number, scanlator):
    """Add a 4 page chapter with 2 pages bearing the mark and take it to junk; return its chapter id."""
    kid = site.world.kavita_series(SERIES_NAME, bulk=(("Ch.1.cbz", "Old_Chapter 1", "1"),))
    # the library's chapter 1: the same art, narrower
    old = fx.png_cbz(
        [
            np.asarray(Image.fromarray(p).resize((p.shape[1] * 4 // 5, p.shape[0] * 4 // 5)))
            for p in map(inked, range(20, 24))
        ]
    )
    (site.world.library / SERIES_NAME / "Ch.1.cbz").write_bytes(old)
    chapters = [("Ch.1.cbz", "Old_Chapter 1.cbz", "1", old)]
    site.world.write_record(SERIES_NAME, bulk_record(SERIES_NAME, kid, chapters))
    site.world.download(site.world.manga(SERIES_NAME), f"Chapter {number}", scanlator, inked_cbz(2, {1, 2}))
    site.world.run(intake)
    return site.rows("SELECT max(id) FROM chapter")[0][0]


@budget(load="pool", seconds=40)
@pytest.mark.parametrize(
    ("number", "scanlator", "learned_on", "painted"),
    [
        (1, "Fan", LIBRARY_FILE, False),
        (1, "Fan", None, False),
        (1, "Official", FAN, False),
        (1, "Fan", OTHER_SOURCE, False),
        (1, "Fan", FAN, True),
        (2, "Fan", LIBRARY_FILE, True),
        (2, "Official", FAN, True),
    ],
    ids=[
        "library-file",
        "unknown",
        "fan-on-official",
        "another-source",
        "its-own",
        "continuing",
        "continuing-other-group",
    ],
)
def test_a_mark_paints_a_replacing_download_only_when_learned_on_it(site, number, scanlator, learned_on, painted):
    cid = arrive(site, number, scanlator)
    add_mark(site.cfg, learned_on)
    site.world.run(process)
    assert blanks(site, cid) == ([1, 2] if painted else [])


def stage_pass(site, cid, copy):
    """Run and record 1 junk stage pass; return its outcome."""
    with closing(db.connect(site.cfg)) as conn:
        chapter = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        out = junk_stage.run(site.world.context(conn, "process"), chapter, copy)
        if isinstance(out, workflow.Ready):
            with db.transaction(conn):
                present(out.record)(conn)
        return out


@budget(load="pool", seconds=40)
@pytest.mark.parametrize(("limits", "painted"), [((FAN, FAN), False), ((FAN, None), True), ((None, FAN), False)])
def test_the_decide_pass_searches_by_its_own_copy_whatever_the_scan_used(site, monkeypatch, limits, painted):
    """A library file that goes away (or comes) between the passes changes what applies."""
    cid = arrive(site, 2, "Fan")
    add_mark(site.cfg, LIBRARY_FILE)
    searched = []
    real = junk_stage.decision_store.Decisions.search_templates
    monkeypatch.setattr(
        junk_stage.decision_store.Decisions,
        "search_templates",
        lambda self: (searched.append(len(real(self))), real(self))[1],
    )
    assert isinstance(stage_pass(site, cid, limits[0]), workflow.Ready)
    assert set(searched) == {0 if limits[0] else 1}, "the scan pass"
    out = stage_pass(site, cid, limits[1])
    assert isinstance(out, junk_stage.Finished), out
    assert bool([op for op in out.edit["ops"] if op["op"] == "blank"]) == painted


# the files of a series: sweep, blank, cut, the repeat check


def two_files(world):
    """Add 2 published files bearing the mark: 1 kept by the library, 1 a download replaced; return their ids."""
    sid = _create_series(world, SERIES_NAME)
    kept, replaced = (_add_file(world, sid, SERIES_NAME, inked_cbz(n, {1, 2}), number=str(n)) for n in (1, 2))
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE published_file SET source = NULL WHERE id = %s", (kept,))
        conn.execute(
            "UPDATE published_file SET replaced = true, source = 'Src (EN)', identity = %s WHERE id = %s",
            (_identity("fan", "2"), replaced),
        )
    return sid, kept, replaced


@budget(load="db", seconds=40)
def test_a_sweep_reads_a_replaced_file_by_its_own_marks(world):
    sid, kept, replaced = two_files(world)
    add_mark(world.cfg, LIBRARY_FILE)
    with closing(db.read_only(world.cfg)) as conn:
        found = {e.file.id: bool(e.ops) for e in junk_sweep.open_sweep(world.cfg, conn, sid)[1]}
    assert found == {kept: True, replaced: False}


@budget(load="db", seconds=40)
def test_blanks_series_check_skips_a_replacement_of_another_copy_and_stores_the_copy(world):
    _sid, kept, replaced = two_files(world)
    box = ",".join(map(str, MARK))
    with closing(db.connect(world.cfg)) as conn:
        for target, copy, matched in ((kept, LIBRARY_FILE, [kept]), (replaced, FAN, [kept, replaced])):
            args = blank.parse(f"{target}:1", box, None, "0,0,0", blank.BlankOptions(is_file=True))
            lines = blank.propose(world.cfg, args)
            assert any(f"clean hit(s) [{', '.join(map(str, matched))}]" in x for x in lines), lines
            (line,) = [x for x in lines if x.startswith("digest: ")]
            _act, said = blank.record(world.cfg, conn, args, line.split()[1])
            stored = conn.execute("SELECT learned_on FROM decision ORDER BY id DESC LIMIT 1").fetchone()
            assert present(stored)[0] == copy, said
            with db.transaction(conn):  # the 2nd template is the same mark
                conn.execute("TRUNCATE reach, act_row, decision_key, decision, act CASCADE")


def _record(world, conn, command, args):
    (line,) = [x for x in command.propose(world.cfg, args) if x.startswith("digest: ")]
    return command.record(world.cfg, conn, args, line.split()[1])


OTHER_COPYS_KEY = "learned on another copy, or on one not recorded, and does not apply here"


@budget(load="db", seconds=40)
@pytest.mark.parametrize("plain", [True, False], ids=["plain-ground", "art"])
def test_blank_says_when_its_template_is_another_copys_and_what_records(world, plain):
    sid, kept, replaced = two_files(world)
    for n, r in enumerate(world.rows("SELECT library_path FROM published_file WHERE series_id = %s ORDER BY id", sid)):
        config.to_local(world.cfg, r[0]).write_bytes(inked_cbz(n + 1, {1, 2}, plain=plain))
    x0, y0, x1, y1 = MARK
    box, grown = f"{x0},{y0},{x1},{y1}", f"{x0 - 2},{y0 - 2},{x1 + 2},{y1 + 2}"
    shape = [f"{x0},{y0}", f"{x1},{y0}", f"{x1},{y1}", f"{x0},{y1}"]
    refused, works = ([(box, None), (grown, None)], (None, shape)) if plain else ([(box, None)], (grown, None))
    options = blank.BlankOptions(is_file=True)
    with closing(db.connect(world.cfg)) as conn:
        _record(world, conn, blank, blank.parse(f"{kept}:1", box, None, "0,0,0", options))
        owner = db.one_row(conn, "SELECT id FROM decision")[0]
        for mark in refused:
            with pytest.raises(workflow.Refused, match=f"decision {owner} .*{OTHER_COPYS_KEY}.*different box.*--shape"):
                _record(world, conn, blank, blank.parse(f"{replaced}:1", *mark, "0,0,0", options))
        _record(world, conn, blank, blank.parse(f"{replaced}:1", *works, "0,0,0", options))
        assert [r[0] for r in conn.execute("SELECT learned_on FROM decision ORDER BY id")] == [LIBRARY_FILE, FAN]


@budget(load="db", seconds=40)
def test_cut_stores_the_copy_and_its_series_check_skips_a_replacement_of_another(world):
    banner = np.full((600, 400, 3), 255, np.uint8)
    banner[300:560, 20:380] = np.random.default_rng(3).integers(0, 200, (260, 360, 3), np.uint8)
    banner[60:100, 40:200] = 0
    banner[70:90, 60:180] = 255
    sid, kept, replaced = two_files(world)
    for r in world.rows("SELECT library_path FROM published_file WHERE series_id = %s", sid):
        config.to_local(world.cfg, r[0]).write_bytes(fx.png_cbz([banner, banner]))
    with closing(db.connect(world.cfg)) as conn:
        args = cut.parse(f"{kept}:0", "40:120", is_file=True)
        lines = cut.propose(world.cfg, args)
        assert any(f"published files: checked 1, 2 clean hit(s) [{kept}]" in x for x in lines), (replaced, lines)
        (line,) = [x for x in lines if x.startswith("digest: ")]
        cut.record(world.cfg, conn, args, line.split()[1])
        assert [r[0] for r in conn.execute("SELECT learned_on FROM decision")] == [LIBRARY_FILE]
        # the recorded cut holds the rows in its own copy, and does not apply to the replacement
        with pytest.raises(workflow.Refused, match="decision"):
            cut.propose(world.cfg, cut.parse(f"{kept}:0", "50:130", is_file=True))
        assert cut.propose(world.cfg, cut.parse(f"{replaced}:0", "50:130", is_file=True))
        for rows in ("40:120", "50:130"):  # the rows' mark is the same: the key of the other copy's decision
            with pytest.raises(workflow.Refused, match=f"{OTHER_COPYS_KEY}.*different --box"):
                _record(world, conn, cut, cut.parse(f"{replaced}:0", rows, is_file=True))
        _record(world, conn, cut, cut.parse(f"{replaced}:0", "40:120", box="38,58,202,102", is_file=True))
        assert [r[0] for r in conn.execute("SELECT learned_on FROM decision ORDER BY id")] == [LIBRARY_FILE, FAN]


@budget(load="db", seconds=20)
def test_the_repeat_check_skips_the_files_the_first_check_skipped(world):
    sid, kept, replaced = two_files(world)
    nothing_checked = geometry_cmd.ProposalCache([], [], [])
    for copy, want in ((LIBRARY_FILE, {kept}), (FAN, {kept, replaced})):
        first = geometry_cmd.load_series_chapters(world.cfg, sid, copy)
        files, current = present(geometry_cmd.delta_series_rows(world.cfg, sid, copy, nothing_checked))
        assert {r["id"] for r in first.pub_rows} == {r["id"] for r in files.pub_rows} == current == want


@budget(load="db", seconds=40)
def test_a_new_mark_competes_in_a_file_only_with_the_marks_that_file_uses(world):
    """The library file's mark of the same place neither refuses the replacement's own nor hides it in its file."""
    _sid, kept, replaced = two_files(world)
    x0, y0, x1, y1 = MARK
    page = inked(21)
    new = badges.make(page, (x0 - 6, y0 - 6, x1 + 6, y1 + 6), page.shape[1], (0, 0, 0))
    add_mark(world.cfg, LIBRARY_FILE, before=badges.search_key(new))
    for target, want in ((replaced, f" [{replaced}]"), (kept, None)):
        args = blank.parse(
            f"{target}:1", f"{x0 - 6},{y0 - 6},{x1 + 6},{y1 + 6}", None, "0,0,0", blank.BlankOptions(is_file=True)
        )
        if want is None:
            with pytest.raises(workflow.Refused, match="covers"):
                blank.propose(world.cfg, args)
        else:
            lines = blank.propose(world.cfg, args)
            assert any("published files: checked 2" in x and want in x for x in lines), lines
            assert any(x.startswith("found 2 times in the chapter") for x in lines), lines


@budget(load="db", seconds=20)
def test_an_open_replacement_download_is_left_out_of_another_copys_check(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, SERIES_NAME)
        _seed_file(cfg, conn, sid)
        cid = _seed_chapter(cfg, conn, sid)["id"]
        others = _seed_chapter(cfg, conn, sid, identity=_identity("fan", "2"))["id"]
    for copy, want in ((LIBRARY_FILE, [others]), (FAN, [cid, others])):
        assert [r["id"] for r in geometry_cmd.load_series_chapters(cfg, sid, copy).open_rows] == want


@budget(load="db", seconds=40)
def test_a_resolver_item_of_a_replaced_file_is_covered_only_by_its_own_marks(site, tmp_path, monkeypatch):
    page = np.full((1200, 400, 3), 255, np.uint8)
    page[300:344, 100:300] = _textured_stamp()
    cbz = config.abs_path(site.cfg["paths"]["library"]) / SERIES_NAME / f"{SERIES_NAME}.cbz"
    write_cbz(cbz, [("000.png", page)])
    _mock_boxes(monkeypatch, [(105, 305, 295, 339)])
    tpl = present(badges.make(page, (90, 290, 310, 354), 400, None))
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        did = _seed_search_decision(
            conn, SERIES_NAME, tpl, {"kind": "paint", "fill": None, "shape": False, "infill": False}
        )
        it = _item_for(SERIES_NAME, fid, key_of_red(cbz, tmp_path, "pages"))
        for n, (learned_on, replaced, covered) in enumerate(
            [(LIBRARY_FILE, False, True), (LIBRARY_FILE, True, False), (FAN, True, True)]
        ):
            conn.execute("UPDATE decision SET learned_on = %s", (learned_on,))
            conn.execute(
                "UPDATE published_file SET replaced = %s, source = 'Src (EN)', identity = %s",
                (replaced, _identity("fan")),
            )
            (found,) = locate.locate(site.cfg, conn, [it], tmp_path / f"w{n}", dest)
            assert found.covered_by == ((did,) if covered else ()), n


@budget(load="pool", seconds=40)
@pytest.mark.parametrize(("learned_on", "painted"), [(LIBRARY_FILE, False), (FAN, True)])
def test_junk_check_predicts_a_replacement_by_its_own_marks(site, learned_on, painted):
    cid = arrive(site, 1, "Fan")
    assert isinstance(stage_pass(site, cid, FAN), workflow.Ready)
    add_mark(site.cfg, learned_on)
    with closing(db.read_only(site.cfg)) as conn:
        lines = check.run(site.cfg, conn, [cid])
    assert any("blank" in x for x in lines) == painted, lines


@budget(load="pool", seconds=40)
def test_junk_check_reports_a_share_that_drops_while_it_looks_for_the_library_copy(site, monkeypatch):
    cid = arrive(site, 1, "Fan")
    assert isinstance(stage_pass(site, cid, FAN), workflow.Ready)
    gone = WinFileNotFoundError("share gone")
    gone.winerror = 53

    def drop(*_args, **_kwargs):
        raise gone

    monkeypatch.setattr(library_copy, "_in_library", drop)
    with closing(db.read_only(site.cfg)) as conn, pytest.raises(workflow.Unreachable, match="share gone"):
        check.run(site.cfg, conn, [cid])


@budget(load="pool", seconds=40)
@pytest.mark.parametrize(("learned_on", "painted"), [(LIBRARY_FILE, False), (FAN, True)])
def test_the_stages_report_runs_a_replacement_by_its_own_marks(site, tmp_path, learned_on, painted):
    cid = arrive(site, 1, "Fan")
    add_mark(site.cfg, learned_on)
    code, report = run_main(site, tmp_path, "--chapter", str(cid))
    assert code == 0, report
    assert ("blank page" in report) == painted, report


@budget(load="db", seconds=20)
def test_a_source_sample_is_judged_as_the_replacement_it_would_be(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(junk_stage.ocr, "text", lambda _im, _device, _model_dir: "")
    world = sampling.make_world(tmp_path, monkeypatch)
    manga, _ = sampling.offered(world, lambda n: sampling.pages(24, seed=str(n)))
    judged = []
    real = decision_store.Decisions

    def spy(conn, key, copy=None):
        judged.append(copy)
        return real(conn, key, copy)

    monkeypatch.setattr(source_sample.decision_store, "Decisions", spy)
    assert sampling.sample(world, capsys, manga, "--chapters", "1").code == 0
    source = present(present(world.suwayomi.manga(manga))["source"])["displayName"]
    assert judged == [json.dumps([source, "better"])]


# decision.learned_on carried


def _learned(conn):
    return [r[0] for r in conn.execute("SELECT learned_on FROM decision WHERE active ORDER BY id")]


@budget(load="db", seconds=10)
def test_a_rewritten_decision_keeps_the_copy_it_was_learned_on(tmp_path):
    cfg = site_cfg(tmp_path)
    did = add_mark(cfg, FAN)
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                "UPDATE decision SET geometry = %s",
                (json.dumps({"kind": "paint", "fill": None, "shape": False, "infill": True}),),
            )
            act = decision_store.new_act(conn, "disable infill", db.now(conn))
            assert decision_store.set_infill(conn, did, on=False, act_id=act) != did
        assert _learned(conn) == [FAN]
        with db.transaction(conn):
            conn.execute("TRUNCATE act_row, decision_key, decision, act CASCADE")
            unit = present(
                decision_store.upsert(
                    conn,
                    decision_store.DecisionWrite(
                        series_key=SERIES_NAME,
                        nature="junk",
                        determiner="human",
                        decided_at=db.now(conn),
                        keys=(decision_store.KeySpec("signature", "0f0f0f0f0f0f0f0f|0.7"),),
                        learned_on=FAN,
                    ),
                ).decision_id
            )
        redecide.redecide(conn, [unit], "content", db.now(conn))
        assert _learned(conn) == [FAN]
        ((unit,),) = conn.execute("SELECT id FROM decision WHERE active").fetchall()
        redecide.no_train(conn, [unit], db.now(conn))
        assert _learned(conn) == [FAN]


@budget(load="db", seconds=10)
def test_the_journal_and_a_backup_carry_the_copy_and_an_older_ones_rows_get_none(tmp_path):
    cfg = site_cfg(tmp_path / "a")
    add_mark(cfg, FAN)
    with closing(db.connect(cfg)) as conn:
        journal = junk_journal.export_journal(conn)
    for n, old in enumerate((False, True)):
        if old:
            for entry in cast("list[dict[str, object]]", journal["entries"]):
                del entry["learned_on"]
            with closing(db.connect(cfg)) as conn:
                conn.execute("ALTER TABLE decision DROP COLUMN learned_on")
        folder = backup.backup(cfg, tmp_path / f"backups{n}")
        replayed, restored = site_cfg(tmp_path / f"r{n}"), site_cfg(tmp_path / f"b{n}")
        want = [None] if old else [FAN]
        with closing(db.connect(replayed)) as conn:
            junk_journal.replay_journal(conn, journal)
            assert _learned(conn) == want
        with closing(db.connect(restored)) as conn:
            backup.restore(conn, folder)
            assert _learned(conn) == want


# published_file.replaced


@budget(load="db", seconds=90)
def test_a_replacing_download_marks_its_file_until_the_file_is_restored(world, monkeypatch):
    bulk_library(world)
    fid = file_named(world)["id"]
    better_copy(world, width=20)
    with monkeypatch.context() as m:
        crash_after(m, rewrite.STEP_RETAINED, "Vol.1 Ch.2.cbz")
        with pytest.raises(KeyboardInterrupt):
            through(world)
    waiting = file_row(world, fid)
    assert waiting["pending_copy"]["values"]["replaced"], "set up: the swap is queued"
    assert not waiting["replaced"], "the old copy is still the file: every mark applies"
    world.run(export)
    assert file_row(world, fid)["replaced"]
    reread(world)
    assert rebuild(world, fid) == (1, [])
    run_rebuild(world)
    assert file_row(world, fid)["replaced"], "a rebuild is the same copy"
    reread(world)
    with closing(db.connect(world.cfg)) as conn:
        workflow.reset(conn)
    assert file_row(world, fid)["replaced"], "kept by state reset"


@budget(load="db", seconds=90)
@pytest.mark.parametrize("stored", [True, False], ids=["stored", "stored-without-it"])
def test_a_restored_old_version_is_no_replacement_and_the_swap_back_is(world, stored):
    bulk_library(world)
    fid = file_named(world)["id"]
    better_copy(world, width=20)
    through(world)
    reread(world)
    assert file_row(world, fid)["replaced"], "set up"
    if not stored:
        world.rows(
            """UPDATE published_file SET previous_values = previous_values #- '{before,replaced}' WHERE id = %s
            RETURNING 1""",
            fid,
        )
    assert restore(world, fid) == (1, [])
    world.run(export)
    assert not file_row(world, fid)["replaced"]
    reread(world)
    assert restore(world, fid) == (1, [])
    world.run(export)
    assert file_row(world, fid)["replaced"], "the download's version back"


@budget(load="db", seconds=90)
def test_a_restore_to_a_replacements_version_from_before_step_0119_is_a_replacement(world):
    bulk_library(world)
    fid = file_named(world)["id"]
    better_copy(world, width=20)
    through(world)
    reread(world)
    assert rebuild(world, fid) == (1, [])
    run_rebuild(world)
    reread(world)
    step = (db.SCHEMA / "0119_replacement_copies.sql").read_bytes()
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):  # the rows as step 0119 finds them
        conn.execute("UPDATE published_file SET previous_values = previous_values #- '{before,replaced}'")
        conn.execute("ALTER TABLE published_file DROP COLUMN replaced")
        conn.execute("ALTER TABLE decision DROP COLUMN learned_on")
        conn.execute(step)
    assert restore(world, fid) == (1, [])
    world.run(export)
    assert file_row(world, fid)["replaced"], "the version the download brought, before its rebuild"
