"""Tests for `junk inspect CHAPTER [PAGE]` (SPEC "Junk decisions", decision commands)."""

import errno
import io
import json
import os
import time
import zipfile
from contextlib import closing
from pathlib import Path

import pytest
from PIL import Image

from manga_pipeline import cli, config, db, images, retention
from manga_pipeline.junk import candidates, groups, inspect_pages, review, sheet_draw, store

from tests import pages as fx
from tests.builders import config_file, site_cfg
from tests.test_junk_stage import Site, band_cbz, open_candidates
from tests.timing import budget
from tests.world import cbz, logo_cbz


@pytest.fixture
def site(tmp_path, monkeypatch):
    return Site(tmp_path, monkeypatch)


def _sheets(out: str) -> list[Path]:
    return [Path(line.removeprefix("sheet: ")) for line in out.splitlines() if line.startswith("sheet: ")]


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
def test_inspect_chapter_renders_edge_and_middle_candidate_pages_and_marks_open_candidates(site, tmp_path, capsys):
    """Without PAGE, draws edge non-cover pages unioned with any middle page matching an open candidate."""
    site.download("Alpha", 2, band_cbz("insp1", on=4, pages=9))
    site.parts()
    ((ch_id,),) = site.rows("SELECT id FROM chapter")
    (cand,) = open_candidates(site)
    stale_dir = config.abs_path(site.cfg["paths"]["scratch"]) / inspect_pages.SCRATCH / "old-pid"
    stale_dir.mkdir(parents=True)
    old_time = time.time() - groups.SCRATCH_AGE - 60
    os.utime(stale_dir, (old_time, old_time))

    cfg_path = str(config_file(tmp_path, site.cfg))
    code = cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id)])
    out = capsys.readouterr().out
    assert code == 0, out
    assert f"chapter {ch_id}: 9 pages (6 drawn)" in out, out
    assert f"page 4: 600x1120 #{cand['id']}" in out, "middle band page is included and tagged with its #CID"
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


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
def test_inspect_single_page_renders_page_with_neighbours(site, tmp_path, capsys):
    """With PAGE, renders page PAGE among its neighbours boxed red (including 0 and last-page boundaries)."""
    site.download("Alpha", 2, band_cbz("insp2", on=4, pages=8))
    site.parts()
    ((ch_id,),) = site.rows("SELECT id FROM chapter")
    (cand,) = open_candidates(site)

    cfg_path = str(config_file(tmp_path, site.cfg))
    code = cli.main(["--config", cfg_path, "junk", "inspect", str(ch_id), "4"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert f"chapter {ch_id}: 8 pages (page 4 with neighbours)" in out, out
    assert f"  page 4: 600x1120 #{cand['id']}" in out, out
    (sheet,) = _sheets(out)
    assert sheet.name == f"inspect-{ch_id}-p4.png"
    with Image.open(sheet) as im:
        assert im.width <= candidates.UNIT_WIDTH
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


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
def test_inspect_under_review_writes_to_review_folder_enforces_scope_and_cleans_up(site, tmp_path, monkeypatch, capsys):
    """Inside a review, enforces listed-series scope, handles null rules_key, writes to review folder, cleans up."""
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
    assert "listed no candidate" in err, err

    # Outside review, null rules_key series succeeds with 0 candidates mapped
    monkeypatch.delenv(review.REVIEW_ID_VARIABLE)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET folder = NULL, rules_key = NULL WHERE name = 'Beta'")
    code = cli.main(["--config", cfg_path, "junk", "inspect", str(rows["Beta"])])
    assert code == 0, capsys.readouterr().err

    groups.remove_all(site.cfg)
    assert not expected_dir.exists(), "groups.remove_all sweeps review-<id>-inspect/"


def _assert_refused(cfg_path: str, capsys, *args: str, needle: str, not_in: str | None = None) -> None:
    assert cli.main(["--config", cfg_path, "junk", "inspect", *args]) == 2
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
    _assert_refused(str(config_file(unbuilt_dir, unbuilt)), capsys, str(ch_id), needle="no database")


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
def test_inspect_handles_logo_split_strip_and_stale_scans_and_reraises_share_errors(site, monkeypatch):
    """Logo matching works; stale, split, and strip junk_scan rows never crash; share OSErrors re-raise."""
    site.download("Logo", 2, logo_cbz("logo1", pages=8, at=3))
    site.download("Alpha", 2, band_cbz("scan1", on=3))
    site.parts()
    by_series = dict(site.rows("SELECT s.name, c.id FROM chapter c JOIN series s ON s.id = c.series_id"))
    logo_ch, ch_id = by_series["Logo"], by_series["Alpha"]
    (logo_cid,) = [c["id"] for c in open_candidates(site) if c["kind"] == "logo"]

    # Middle-page logo candidate is included and tagged via asymmetric store.matches(stored, unit)
    logo_lines = inspect_pages.inspect_chapter(site.cfg, logo_ch, None)
    assert any("page 3:" in line and f"#{logo_cid}" in line for line in logo_lines), logo_lines

    # Stale scan (content_digest mismatch) — middle candidate page 3 is not included
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE junk_scan SET content_digest = 'stale' WHERE chapter_id = %s", (ch_id,))
    lines = inspect_pages.inspect_chapter(site.cfg, ch_id, None)
    assert any(line.startswith("sheet: ") for line in lines), lines
    assert not any("page 3:" in line for line in lines), lines

    # Split page scan (no edges/bands keys)
    split_scan = json.dumps({"layout": "pages", "split": True, "pages": None, "marks": []})
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE junk_scan SET content_digest = (SELECT content_digest FROM chapter WHERE id = %s), scan = %s"
            " WHERE chapter_id = %s",
            (ch_id, split_scan, ch_id),
        )
    lines = inspect_pages.inspect_chapter(site.cfg, ch_id, None)
    assert any(line.startswith("sheet: ") for line in lines), lines
    assert not any("page 3:" in line for line in lines), lines

    # Stitched scan whose offered band on page 3 is the open candidate's unit: it is listed
    (band_key,) = [c["key"] for c in open_candidates(site) if c["kind"] == "band"]
    offered = {"edges": [], "bands": {"3": [{"sig": band_key}]}, "sizes": {"3": [100, 142]}}
    stitched = json.dumps(
        {
            "layout": "pages",
            "split": True,
            "pages": None,
            "marks": [],
            "badge_keys": [],
            "badges": [],
            "badge_skipped": [],
            "offers": offered,
        }
    )
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE junk_scan SET scan = %s WHERE chapter_id = %s", (stitched, ch_id))
    lines = inspect_pages.inspect_chapter(site.cfg, ch_id, None)
    assert any("page 3:" in line for line in lines), lines

    # Strip scan with matching series_conversion.layout = 'strip' so current_scan returns it
    strip_scan = json.dumps({"layout": "strip", "marks": []})
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE series_conversion SET layout = 'strip'"
            " WHERE series_id = (SELECT series_id FROM chapter WHERE id = %s)",
            (ch_id,),
        )
        conn.execute("UPDATE junk_scan SET scan = %s WHERE chapter_id = %s", (strip_scan, ch_id))
    lines = inspect_pages.inspect_chapter(site.cfg, ch_id, None)
    assert any(line.startswith("sheet: ") for line in lines), lines
    assert not any("page 3:" in line for line in lines), lines

    # Share error during archive read re-raises OSError (not swallowed into Refused)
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


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
def test_inspect_draws_and_tags_open_candidate_on_activated_reserve_page(site):
    """When p0 drops and activates reserve p2 as an open candidate, `junk inspect` draws and tags page 2."""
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
        at = db.now(conn)
        act = store.new_act(conn, "test", at)
        store.write(
            conn,
            [
                {
                    "series_key": "Alpha",
                    "kind": "page",
                    "key": p0_sig,
                    "verdict": "junk",
                    "decider": "human",
                    "decided_at": at,
                    "source": "t",
                }
            ],
            act,
        )
    site.parts()
    ((ch_id,),) = site.rows("SELECT id FROM chapter")
    (cand,) = open_candidates(site)
    lines = inspect_pages.inspect_chapter(site.cfg, ch_id, None)
    assert any(f"page 2: 450x852 #{cand['id']}" in line for line in lines), lines
