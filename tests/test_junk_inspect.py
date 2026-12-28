"""Tests for `junk inspect CHAPTER [PAGE]` (SPEC "Junk decisions", decision commands)."""

import errno
import io
import itertools
import os
import time
import zipfile
from contextlib import closing
from pathlib import Path

import pytest
from PIL import Image

from manga_pipeline import cli, config, db, images, retention
from manga_pipeline.junk import cut, decision_store, groups, inspect_pages, ocr, question_store, review, sheet_draw

from tests import pages as fx
from tests.builders import config_file, site_cfg
from tests.test_junk_stage import Site, band_cbz, band_ocr, open_questions
from tests.timing import budget
from tests.world import cbz, logo_cbz


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    return Site(tmp_path, monkeypatch)


def _sheets(out: str) -> list[Path]:
    return [Path(line.removeprefix("sheet: ")) for line in out.splitlines() if line.startswith("sheet: ")]


@budget(load="pool", seconds=30)
def test_inspect_chapter_renders_edge_and_middle_question_pages_and_marks_open_questions(
    site, tmp_path, monkeypatch, capsys
):
    """Without PAGE, draws edge non-cover pages unioned with any middle page matching an open question."""
    monkeypatch.setattr(ocr, "text", band_ocr)
    site.download("Alpha", 2, band_cbz("insp1", on=4, pages=9))
    site.parts()
    ((ch_id,),) = site.rows("SELECT id FROM chapter")
    (q,) = open_questions(site)
    stale_dir = config.abs_path(site.cfg["paths"]["scratch"]) / inspect_pages.SCRATCH / "old-pid"
    stale_dir.mkdir(parents=True)
    old_time = time.time() - groups.SCRATCH_AGE - 60
    os.utime(stale_dir, (old_time, old_time))

    cfg_path = str(config_file(tmp_path, site.cfg))
    code = cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id)])
    out = capsys.readouterr().out
    assert code == 0, out
    assert f"chapter {ch_id}: 9 pages (6 drawn)" in out, out
    assert f"page 4: 600x1120 #{q.id}" in out, "middle band page is included and tagged with its #QID"
    for p in (0, 1, 6, 7, 8):
        assert f"  page {p}: " in out, out
    sheets = _sheets(out)
    assert sheets, out
    for sheet in sheets:
        assert sheet.exists()
        assert sheet.parent == config.abs_path(site.cfg["paths"]["scratch"]) / inspect_pages.SCRATCH / str(os.getpid())
        with Image.open(sheet) as im:
            assert max(im.size) <= groups.SHEET_LONG_EDGE
            assert im.width * im.height <= groups.SHEET_PIXELS
    assert not stale_dir.exists(), "manual scratch folders older than 24h are swept"


@budget(load="pool", seconds=30)
def test_inspect_single_page_renders_page_with_neighbours(site, tmp_path, monkeypatch, capsys):
    """With PAGE, renders page PAGE among its neighbours boxed red (including 0 and last-page boundaries)."""
    monkeypatch.setattr(ocr, "text", band_ocr)
    site.download("Alpha", 2, band_cbz("insp2", on=4, pages=8))
    site.parts()
    ((ch_id,),) = site.rows("SELECT id FROM chapter")
    (q,) = open_questions(site)

    cfg_path = str(config_file(tmp_path, site.cfg))
    code = cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id), "4"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert f"chapter {ch_id}: 8 pages (page 4 with neighbours)" in out, out
    assert f"  page 4: 600x1120 #{q.id}" in out, out
    (sheet,) = _sheets(out)
    assert sheet.name == f"inspect-{ch_id}-p4.png"
    with Image.open(sheet) as im:
        assert im.width <= question_store.UNIT_WIDTH
        assert im.getpixel((im.width // 2, 1)) == sheet_draw.RED, "target page boxed red among neighbours"

    for edge_page in (0, 7):
        assert cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id), str(edge_page)]) == 0
        edge_out = capsys.readouterr().out
        assert f"page {edge_page} with neighbours" in edge_out, edge_out
        assert _sheets(edge_out)[0].exists()


@budget(load="pool", seconds=30)
def test_inspect_uses_retention_original_when_download_is_gone_and_skips_retention_without_digest(
    site, tmp_path, capsys
):
    """Falls back to retention when download is gone and content_digest is set; skips retention when digest is null."""
    dl = site.download("Alpha", 2, cbz(seed="ret1"))
    site.parts()
    ((ch_id,),) = site.rows("SELECT id FROM chapter")
    retention.put(site.cfg, dl)
    assert not dl.exists(), "original download moved into retention"

    cfg_path = str(config_file(tmp_path, site.cfg))
    code = cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id)])
    out = capsys.readouterr().out
    assert code == 0, out
    assert _sheets(out), "retention original rendered"

    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET content_digest = NULL WHERE id = %s", (ch_id,))
    code = cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id)])
    err = capsys.readouterr().err
    assert code == 2, err
    assert "no usable download" in err, "null content_digest skips retention.find"


@budget(load="pool", seconds=30)
def test_inspect_under_review_writes_to_review_folder_enforces_scope_and_cleans_up(site, tmp_path, monkeypatch, capsys):
    """Inside a review, enforces listed-series scope, handles null rules_key, writes to review folder, cleans up."""
    monkeypatch.setattr(ocr, "text", band_ocr)
    site.download("Alpha", 2, band_cbz("rev1", on=3))
    site.download("Beta", 2, cbz(seed="rev2"))
    site.parts()
    rows = dict(site.rows("SELECT s.name, c.id FROM chapter c JOIN series s ON s.id = c.series_id"))
    with closing(db.connect(site.cfg)) as conn:
        review.listing(conn, site.cfg, "rev-inspect-1")
        with db.transaction(conn):
            conn.execute("UPDATE series SET folder = NULL, rules_key = NULL WHERE name = 'Beta'")

    cfg_path = str(config_file(tmp_path, site.cfg))
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "rev-inspect-1")

    code = cli.main(["--config", cfg_path, "junk", "inspect", str(rows["Alpha"])])
    out = capsys.readouterr().out
    assert code == 0, out
    sheets = _sheets(out)
    assert sheets
    expected_dir = groups.folder(site.cfg, "rev-inspect-1-inspect")
    assert all(p.parent == expected_dir for p in sheets), sheets

    # Null rules_key series refused under review_id
    code = cli.main(["--config", cfg_path, "junk", "inspect", str(rows["Beta"])])
    err = capsys.readouterr().err
    assert code == 2, err
    assert "no rules key" in err, err

    # Non-null rules_key series not listed by review also refused
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET rules_key = 'Beta' WHERE name = 'Beta'")
    code = cli.main(["--config", cfg_path, "junk", "inspect", str(rows["Beta"])])
    err = capsys.readouterr().err
    assert code == 2, err
    assert "listed no question" in err, err

    # Outside review, null rules_key series succeeds with 0 questions mapped
    monkeypatch.delenv(review.REVIEW_ID_VARIABLE)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET folder = NULL, rules_key = NULL WHERE name = 'Beta'")
    code = cli.main(["--config", cfg_path, "junk", "inspect", str(rows["Beta"])])
    assert code == 0, capsys.readouterr().err

    groups.remove_all(site.cfg)
    assert not expected_dir.exists(), "groups.remove_all sweeps review-<id>-inspect/"


def _assert_refused(cfg_path: str, capsys, *args: str, needle: str, not_in: str | None = None, code: int = 2) -> None:
    assert cli.main(["--config", cfg_path, "junk", "inspect", *args]) == code
    err = capsys.readouterr().err
    assert needle in err.lower(), err
    if not_in is not None:
        assert not_in not in err.lower(), err


@budget(load="pool", seconds=30)
def test_inspect_refuses_no_db_unknown_chapter_empty_cover_only_out_of_range_page_corrupt_image_or_missing_archive(
    site, tmp_path, capsys
):
    """All invalid inputs and unreadable archives/images exit 2 (never uncaught exit 1/4)."""
    dl = site.download("Alpha", 2, cbz(seed="err1"))
    site.parts()
    ((ch_id,),) = site.rows("SELECT id FROM chapter")
    cfg_path = str(config_file(tmp_path, site.cfg))

    _assert_refused(cfg_path, capsys, "99999", needle="no chapter 99999")
    _assert_refused(cfg_path, capsys, str(ch_id), "99", needle="out of range", not_in="cannot read")
    _assert_refused(cfg_path, capsys, str(ch_id), "-1", needle="out of range", not_in="cannot read")

    # Empty 0-page CBZ (both PAGE omitted and PAGE=0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w"):
        pass
    dl.write_bytes(buf.getvalue())
    _assert_refused(cfg_path, capsys, str(ch_id), needle="no non-cover pages", not_in="cannot read")
    _assert_refused(cfg_path, capsys, str(ch_id), "0", needle="has no pages", not_in="cannot read")

    # Cover-only CBZ with PAGE omitted
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        out_img = io.BytesIO()
        Image.new("RGB", (200, 300), "white").save(out_img, "PNG")
        z.writestr("000_cover.png", out_img.getvalue())
    dl.write_bytes(buf.getvalue())
    _assert_refused(cfg_path, capsys, str(ch_id), needle="no non-cover pages", not_in="cannot read")

    # Corrupt image bytes inside a valid ZIP
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("001.png", b"not-a-valid-image")
    dl.write_bytes(buf.getvalue())
    _assert_refused(cfg_path, capsys, str(ch_id), needle="cannot read archive or page image")

    # Missing archive (no download, no retention)
    dl.unlink()
    _assert_refused(cfg_path, capsys, str(ch_id), needle="no usable download")

    # No database built (real unbuilt database name, no monkeypatch)
    unbuilt = {**site.cfg, "database": {**site.cfg["database"], "name": "mp_test_unbuilt_inspect"}}
    unbuilt_dir = tmp_path / "unbuilt"
    unbuilt_dir.mkdir()
    _assert_refused(str(config_file(unbuilt_dir, unbuilt)), capsys, str(ch_id), needle="no database", code=4)


@budget(load="pool", seconds=30)
def test_inspect_handles_spot_missing_scan_and_reraises_share_errors(site, monkeypatch):
    """Spot question matching works; missing scan never crashes; share OSErrors re-raise."""
    site.download("Logo", 2, logo_cbz("logo1", pages=8, at=3))
    site.download("Alpha", 2, band_cbz("scan1", on=3))
    site.parts()
    by_series = dict(site.rows("SELECT s.name, c.id FROM chapter c JOIN series s ON s.id = c.series_id"))
    logo_ch, ch_id = by_series["Logo"], by_series["Alpha"]
    (spot_q,) = [q for q in open_questions(site) if q.series_key == "Logo"]

    logo_lines = inspect_pages.inspect_chapter(site.cfg, logo_ch, None)
    assert any("page 3:" in line and f"#{spot_q.id}" in line for line in logo_lines), logo_lines

    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("DELETE FROM scan WHERE chapter_id = %s", (ch_id,))
    lines = inspect_pages.inspect_chapter(site.cfg, ch_id, None)
    assert any(line.startswith("sheet: ") for line in lines), lines
    assert not any("page 3:" in line for line in lines), lines

    def raise_share(*_a, **_kw):
        raise OSError(errno.EIO, "share dropped")

    monkeypatch.setattr(inspect_pages.zipfile, "ZipFile", raise_share)
    with pytest.raises(OSError, match="share dropped"):
        inspect_pages.inspect_chapter(site.cfg, ch_id, None)


@budget(load="fs")
def test_a_scratch_folder_sweeps_other_calls_old_folders_only(tmp_path):
    cfg = site_cfg(tmp_path, built=False)
    root = config.abs_path(cfg["paths"]["scratch"]) / "some-command"
    own, old, young = root / str(os.getpid()), root / "1", root / "2"
    stray = root / "note.txt"
    for d in (own, old, young):
        d.mkdir(parents=True)
    stray.write_bytes(b"")
    aged = time.time() - groups.SCRATCH_AGE - 60
    for p in (own, old, stray):
        os.utime(p, (aged, aged))
    got = groups.scratch_folder(cfg, "some-command")
    assert got == own, "this process's folder, <scratch>/<name>/<pid>"
    assert own.is_dir(), "its own folder is kept, however old"
    assert not old.exists(), "another call's folder over SCRATCH_AGE is removed"
    assert young.is_dir(), "a younger one is kept"
    assert stray.exists(), "only folders are swept"


@budget(load="pool", seconds=30)
def test_inspect_draws_and_tags_open_question_on_activated_reserve_page(site):
    """When p0 drops and activates reserve p2 as an open question, `junk inspect` draws and tags page 2."""
    ims = [fx.manga_page((600, 852), seed=i + 1, noise=3) for i in range(8)]
    ims[2] = fx.manga_page((450, 852), seed=99, noise=3)  # off-width reserve p2
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i, im in enumerate(ims):
            b = io.BytesIO()
            im.save(b, format="PNG")
            z.writestr(f"{i:03d}.png", b.getvalue())
    site.download("Alpha", 2, buf.getvalue())
    p0_sig = images.junk_key(ims[0])
    assert p0_sig is not None
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Alpha",
                nature="junk",
                determiner="human",
                decided_at=db.now(conn),
                keys=(decision_store.KeySpec("signature", p0_sig),),
            ),
        )
    site.parts()
    ((ch_id,),) = site.rows("SELECT id FROM chapter")
    (q,) = open_questions(site)
    lines = inspect_pages.inspect_chapter(site.cfg, ch_id, None)
    assert any(f"page 2: 450x852 #{q.id}" in line for line in lines), lines


def _rulers_cbz(tall: Image.Image, wide: Image.Image) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for idx, im in enumerate((tall, wide)):
            b = io.BytesIO()
            im.save(b, format="PNG")
            z.writestr(f"{idx:03d}.png", b.getvalue())
        z.writestr("002.png", b"not-a-valid-image")
    return buf.getvalue()


@budget(load="pool", seconds=30)
def test_inspect_rulers_refusals_and_sizing(site, tmp_path, capsys):
    """`--rulers [--rows START:END]` validates args, caps size, draws narrow ticks, and ignores corrupt neighbours."""
    data = _rulers_cbz(Image.new("RGB", (800, 3500), "white"), Image.new("RGB", (2000, 1200), "white"))
    dl = site.download("Alpha", 2, data)
    site.parts()
    ((ch_id,),) = site.rows("SELECT id FROM chapter")
    cfg_path = str(config_file(tmp_path, site.cfg))

    _assert_refused(cfg_path, capsys, str(ch_id), "--rulers", needle="--rulers requires page")
    _assert_refused(cfg_path, capsys, str(ch_id), "0", "--rows", "10:20", needle="--rows requires --rulers")
    _assert_refused(cfg_path, capsys, str(ch_id), "0", "--rulers", "--rows", "bad", needle="takes start:end")
    _assert_refused(
        cfg_path, capsys, str(ch_id), "0", "--rulers", "--rows", "500:400", needle="start must be below end"
    )
    _assert_refused(cfg_path, capsys, str(ch_id), "0", "--rulers", "--rows", "0:9999", needle="out of range")

    assert cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id), "1", "--rulers"]) == 0
    wide_out = capsys.readouterr().out
    assert f"chapter {ch_id}: 3 pages (page 1 with native rulers, rows 0:1200; pass with {ch_id}:1)" in wide_out
    (wide_sheet,) = _sheets(wide_out)
    assert wide_sheet.name == f"inspect-{ch_id}-p1-rulers.png"
    with Image.open(wide_sheet) as im:
        assert max(im.size) <= groups.SHEET_LONG_EDGE
        assert im.width * im.height <= groups.SHEET_PIXELS

    assert cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id), "0", "--rulers"]) == 0
    (tall_sheet,) = _sheets(capsys.readouterr().out)
    with Image.open(tall_sheet) as im:
        assert max(im.size) <= groups.SHEET_LONG_EDGE
        assert im.width * im.height <= groups.SHEET_PIXELS

    assert cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id), "0", "--rulers", "--rows", "500:1200"]) == 0
    crop_out = capsys.readouterr().out
    assert "rows 500:1200" in crop_out
    assert _sheets(crop_out)[0].name == f"inspect-{ch_id}-p0-r500-1200.png"

    assert cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id), "0", "--rulers", "--rows", "1010:1080"]) == 0
    (narrow_sheet,) = _sheets(capsys.readouterr().out)
    with Image.open(narrow_sheet) as im:
        ruler_lane = im.crop((0, 0, 64, im.height - 20))
        assert any(px != (255, 255, 255) for px in ruler_lane.get_flattened_data()), (
            "narrow crop must draw pg.a fallback tick"
        )

    empty_buf = io.BytesIO()
    with zipfile.ZipFile(empty_buf, "w"):
        pass
    dl.write_bytes(empty_buf.getvalue())
    _assert_refused(cfg_path, capsys, str(ch_id), "0", "--rulers", needle="has no pages")


@budget(load="pool", seconds=30)
def test_inspect_rulers_file_routes_to_resolve_dir(site, tmp_path, monkeypatch):
    """`inspect_file(..., opts=InspectOptions(rulers=True))` routes to resolve dir and prints `--file ID:PAGE`."""
    data = _rulers_cbz(Image.new("RGB", (800, 1200), "white"), Image.new("RGB", (800, 1200), "white"))
    site.download("Alpha", 2, data)
    site.parts()
    lib_dir = config.abs_path(site.cfg["paths"]["library"]) / "Alpha"
    lib_dir.mkdir(parents=True, exist_ok=True)
    lib_cbz = lib_dir / "pub.cbz"
    lib_cbz.write_bytes(data)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        sid = int(db.one_row(conn, "SELECT id FROM series WHERE name = 'Alpha'")[0])
        pf_id = int(
            db.one_row(
                conn,
                """INSERT INTO published_file (series_id, identity, library_path, state, origin)
                   VALUES (%s, '["",null,null,"2",""]', %s, 'confirmed', 'pipeline') RETURNING id""",
                (sid, config.to_stored(site.cfg, lib_cbz)),
            )[0]
        )
    resolve_dir = tmp_path / "resolve-rulers"
    resolve_dir.mkdir()
    monkeypatch.setenv("MANGA_JUNK_RESOLVE_ID", "res-r1")
    monkeypatch.setenv("MANGA_JUNK_RESOLVE_DIR", str(resolve_dir))
    (resolve_dir / "scope.json").write_text(
        '{"resolve_id":"res-r1","series_keys":["Alpha"],"items":[]}',
        encoding="utf-8",
    )
    f_lines = inspect_pages.inspect_file(site.cfg, pf_id, 0, opts=inspect_pages.InspectOptions(rulers=True))
    assert f"pass with --file {pf_id}:0" in f_lines[0], f_lines
    (f_sheet,) = [Path(line.removeprefix("sheet: ")) for line in f_lines if line.startswith("sheet: ")]
    assert f_sheet.parent == resolve_dir

    # Ultra-tall page (800x14000) stays within sheet caps and uses a coarser ruler step (>100) to avoid overlap.
    ultra_sheet, ultra_scale = cut.ruled_crop(Image.new("RGB", (800, 14000), "white"))
    assert max(ultra_sheet.size) <= groups.SHEET_LONG_EDGE
    assert ultra_sheet.width * ultra_sheet.height <= groups.SHEET_PIXELS
    assert ultra_scale * 100 < 18
    ruler_lane = ultra_sheet.crop((0, 0, cut.RULER_W, ultra_sheet.height - cut.X_RULER_H))
    tick_rows = [y for y in range(ruler_lane.height) if ruler_lane.getpixel((cut.RULER_W - 1, y)) == cut.BLACK]
    assert len(tick_rows) >= 2
    assert all(b - a >= 18 for a, b in itertools.pairwise(tick_rows)), tick_rows
