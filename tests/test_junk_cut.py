"""`junk cut` (SPEC "Junk decisions", decision commands): unified strip & pages remembered cuts."""

import io
import json
import threading
import time
import zipfile
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import pytest
from PIL import Image, ImageCms

from manga_pipeline import archive, cli, config, db, edit, images, workflow
from manga_pipeline.junk import (
    badges,
    cut,
    decision_store,
    dossier_store,
    ocr,
    question_store,
    reach,
    resolver_store,
    sheet_draw,
    staff_credits,
)

from tests.builders import config_file
from tests.test_junk_stage import Site
from tests.timing import budget

FIX = Path(__file__).parent / "fixtures_pages" / "junk" / "s5_2_real_head_c0003"
CROP = 111380


def _banner_page(height=1800, width=400, *, y=100, banner_h=80, seed=1):
    """Plain white RGB page with a structured high-contrast banner at `[y, y + banner_h)` and blank surroundings."""
    page = np.full((height, width, 3), 255, np.uint8)
    by0, by1 = y + 10, y + banner_h - 10
    shade = 10 + (seed * 7) % 40
    # Structured horizontal/vertical strokes (like real credit banners/logos) that survive 4x search downscaling.
    page[by0 : by0 + 14, 100:300] = shade
    page[by1 - 14 : by1, 120:280] = shade + 35
    page[by0:by1, 100:114] = shade
    page[by0:by1, 286:300] = shade + 15
    bar_x = 160 + (seed * 13) % 60
    page[by0:by1, bar_x : bar_x + 18] = shade + 55
    return page


def _dirty_banner_page(height=1800, width=400, *, y=100, banner_h=80, seed=1):
    """Add dark art outside the banner box on the same rows (fails `cut_rows_blank_outside_mask`)."""
    page = _banner_page(height, width, y=y, banner_h=banner_h, seed=seed)
    page[y : y + banner_h, 0:60] = 20
    return page


def _cbz(arrays):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i, arr in enumerate(arrays):
            img = io.BytesIO()
            Image.fromarray(arr).save(img, format="PNG")
            z.writestr(f"{i:03d}.png", img.getvalue())
    return buf.getvalue()


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    monkeypatch.setattr(ocr, "lines", lambda _im, _device: [])
    return Site(tmp_path, monkeypatch)


class Cli:
    """Invoke `cli.main` against the site's config file and capture stdout/stderr."""

    def __init__(self, site, tmp_path, capsys):
        """Write the site's config file."""
        self.path, self.capsys = str(config_file(tmp_path, site.cfg)), capsys

    def __call__(self, *argv):
        """Run 1 command line."""
        self.capsys.readouterr()
        code = cli.main(["--config", self.path, *argv])
        got = self.capsys.readouterr()
        return code, got.out, got.err


@pytest.fixture
def run(site, tmp_path, capsys):
    return Cli(site, tmp_path, capsys)


def _download_chapter(site, data, *, series="Long", layout="strip", number=2):
    if series not in site.mangas:
        site.world.kavita_series(series, layout=layout)
        site.mangas[series] = site.world.manga(series)
    site.download(series, number, data)
    site.parts()
    return max(r[0] for r in site.rows("SELECT id FROM chapter"))


def _publish_cbz(site, series, data, *, name="ch001.cbz"):
    """Insert a confirmed `published_file` pointing at a real CBZ under `paths.library`."""
    folder = config.abs_path(site.cfg["paths"]["library"]) / series
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        sid = db.one_row(conn, "SELECT id FROM series WHERE rules_key = %s", (series,))[0]
        identity = json.dumps(["", None, None, name, ""])
        fid = db.one_row(
            conn,
            """INSERT INTO published_file (series_id, library_path, identity, state, origin)
            VALUES (%s, %s, %s, 'confirmed', 'pipeline') RETURNING id""",
            (sid, config.to_stored(site.cfg, path), identity),
        )[0]
    return int(fid)


def _digest(out):
    return next(ln.split()[1] for ln in out.splitlines() if ln.startswith("digest: "))


def _seed_paint_decision(site, key, page_arr, box):
    tpl = badges.make(page_arr, box, page_arr.shape[1], (0, 0, 0))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        at = db.now(conn)
        act = decision_store.new_act(conn, "junk blank", at)
        return decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=key,
                nature="junk",
                determiner="human",
                decided_at=at,
                keys=(decision_store.KeySpec("template", badges.search_key(tpl)),),
                command="junk blank",
                found_by="search",
                geometry=json.dumps({"kind": "paint", "fill": [0, 0, 0], "shape": False, "infill": False}),
            ),
            act_id=act,
        ).decision_id


# ---------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    ("where", "rng", "box", "resolves", "why"),
    [
        ("bad", "10:20", None, None, "CHAPTER or CHAPTER:PAGE"),
        ("1:2:3", "10:20", None, None, "CHAPTER or CHAPTER:PAGE"),
        ("1", "20:10", None, None, "START must be below END"),
        ("1", "10", None, None, "START:END"),
        ("1", "10:20", "1,2,3", None, "X0,Y0,X1,Y1"),
        ("1", "10:20", "10,10,5,20", None, "exceed left and top"),
        ("1", "10:20", None, 0, "positive decision id"),
    ],
)
@budget(load="pure")
def test_parse_refuses_invalid_arguments(where, rng, box, resolves, why):
    with pytest.raises(workflow.Refused, match=why):
        cut.parse(where, rng, box, resolves)


@budget(load="pure")
def test_command_text_formats_all_options():
    assert cut.command_text(cut.parse("42", "100:200")) == "junk cut 42 100:200"
    assert (
        cut.command_text(cut.parse("42:1", "100:200", "10,110,90,190", 7))
        == "junk cut 42:1 100:200 --box 10,110,90,190 --resolves 7"
    )


def sheets_of(out):
    out_paths = [Path(ln.split(" ", 1)[1]) for ln in out.splitlines() if ln.startswith("sheet: ")]
    assert out_paths, out
    return out_paths


# ---------------------------------------------------------------- --seams


@budget(load="db", seconds=30)
def test_seams_pages_shows_both_ends_and_leaf_internal_voids(site):
    page0 = np.full((600, 400, 3), 255, np.uint8)
    page0[100:200, 50:350] = 30
    # 90 px white void inside page0 between rows 200 and 290
    page0[290:500, 50:350] = 60
    page1 = np.full((600, 400, 3), 255, np.uint8)
    page1[150:450, 50:350] = 90
    ch = _download_chapter(site, _cbz([page0, page1]), series="Book", layout="pages")
    lines = cut.seams_sheet(site.cfg, [str(ch)])
    sheets = sheets_of("\n".join(lines))
    assert len(sheets) == 2, "CHAPTER on pages series draws both ends"
    assert all(p.is_file() for p in sheets)
    assert any("void 200:290" in ln for ln in lines), lines
    single = cut.seams_sheet(site.cfg, [str(ch), "0"])
    assert len(sheets_of("\n".join(single))) == 1


@budget(load="db", seconds=30)
def test_seams_strip_window_and_question_id(site):
    p0 = _banner_page(height=800, y=100, banner_h=80, seed=10)
    p1 = _banner_page(height=800, y=400, banner_h=80, seed=11)
    ch = _download_chapter(site, _cbz([p0, p1]), series="Long", layout="strip")
    lines = cut.seams_sheet(site.cfg, [str(ch), "50:250"])
    assert any("strip rows 0:550" in ln for ln in lines), lines
    assert any("sheet: " in ln for ln in lines), lines
    assert len(sheets_of("\n".join(lines))) == 1

    # Question id lookup finds the chapter via scan.questions.
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        at = db.now(conn)
        qid = db.one_row(
            conn,
            """INSERT INTO question
                (series_key, key_kind, key_value, reasons, folder, created_at, meta)
            VALUES ('Long', 'wording', 'test wording', '[]', 'q-test', %s, '{"unit_kind":"block"}')
            RETURNING id""",
            (at,),
        )[0]
        conn.execute(
            """INSERT INTO scan
                (chapter_id, series_id, series_key, layout, content_digest, segment_version, scanned_at,
                 questions, document)
            SELECT id, series_id, 'Long', 'strip', content_digest, 1, %s, %s, '{}'
            FROM chapter WHERE id = %s
            ON CONFLICT (chapter_id) DO UPDATE SET questions = EXCLUDED.questions""",
            (at, json.dumps([int(qid)]), ch),
        )
    q_lines = cut.seams_sheet(site.cfg, [str(qid)])
    assert any("sheet: " in ln for ln in q_lines), q_lines


# ---------------------------------------------------------------- propose / record / apply-if-clean


@budget(load="db", seconds=30)
def test_cut_strip_propose_record_writes_decision_images_and_clears_scans(site, run):
    p0 = _banner_page(height=1800, y=100, banner_h=80, seed=20)
    ch = _download_chapter(site, _cbz([p0]), series="Long", layout="strip")
    paint_id = _seed_paint_decision(site, "Long", p0, (80, 90, 320, 190))

    code, out, err = run("junk", "cut", str(ch), "100:180", "--resolves", str(paint_id))
    assert code == 0, err
    digest = _digest(out)

    # Stale digest refused
    code, _, err = run("junk", "cut", str(ch), "100:180", "--resolves", str(paint_id), "--record", "0" * 16)
    assert code == 2
    assert "stale" in err

    # Record with matching digest succeeds even though a paint template overlaps the same mark.
    code, out, err = run("junk", "cut", str(ch), "100:180", "--resolves", str(paint_id), "--record", digest)
    assert code == 0, err
    assert "cut decision" in out
    assert "junk act" in out

    with closing(db.connect(site.cfg)) as conn:
        row = db.one_row(conn, "SELECT * FROM decision WHERE id <> %s", (paint_id,))
        k = db.one_row(conn, "SELECT key_kind, key_value FROM decision_key WHERE decision_id = %s", (row["id"],))
        scans = db.one_row(conn, "SELECT count(*) FROM scan")[0]
    assert (row["nature"], row["determiner"], row["found_by"], row["resolves"]) == (
        "junk",
        "human",
        "search",
        paint_id,
    )
    assert k["key_kind"] == "template"
    assert len(k["key_value"].split("|")) == 2
    geom = json.loads(row["geometry"])
    assert geom["kind"] == "cut"
    assert geom["pad_top"] >= 0
    assert geom["pad_bottom"] >= 0
    assert scans == 0
    folder = config.abs_path(site.cfg["paths"]["candidates"]) / question_store.DECIDED / row["images"]
    assert {p.name for p in folder.iterdir()} >= {"unit.png", "context.png", "info.json"}

    # Second overlapping cut decision MUST be refused.
    code, _, err = run("junk", "cut", str(ch), "100:180")
    assert code == 2
    assert "already cuts this anchor" in err


@budget(load="db", seconds=30)
def test_cut_pages_native_coords_and_box(site, run):
    p0 = np.full((1200, 400, 3), 255, np.uint8)
    p1 = _banner_page(height=1200, y=100, banner_h=80, seed=30)
    ch = _download_chapter(site, _cbz([p0, p1]), series="Book", layout="pages")
    code, out, err = run("junk", "cut", f"{ch}:1", "100:180", "--box", "100,110,300,170", "--apply-if-clean")
    assert code == 0, err
    assert "cut decision" in out
    with closing(db.connect(site.cfg)) as conn:
        row = db.one_row(conn, "SELECT geometry FROM decision WHERE found_by = 'search'")
    assert json.loads(row["geometry"]) == {"kind": "cut", "pad_top": 10, "pad_bottom": 10}


@budget(load="db", seconds=30)
def test_cut_refuses_cross_page_boundary_and_dirty_outside_mask(site, run):
    p0 = _banner_page(height=1000, y=900, banner_h=80, seed=40)
    p1 = _banner_page(height=1000, y=20, banner_h=80, seed=41)
    ch = _download_chapter(site, _cbz([p0, p1]), series="Long", layout="strip")
    code, _, err = run("junk", "cut", str(ch), "950:1060")
    assert code == 2
    assert "cross page boundary at row 1000" in err

    dirty = _dirty_banner_page(height=1800, y=100, banner_h=80, seed=42)
    ch2 = _download_chapter(site, _cbz([dirty]), series="Dirty", layout="strip")
    code, _, err = run("junk", "cut", str(ch2), "100:180", "--box", "100,110,300,170")
    assert code == 2
    assert "non-blank pixels outside mask" in err


@budget(load="db", seconds=30)
def test_two_stage_check_counts_open_and_published_files_and_blocks_kept_violation(site, run):
    p0 = _banner_page(height=1800, y=100, banner_h=80, seed=50)
    p1_dirty = _dirty_banner_page(height=1800, y=100, banner_h=80, seed=50)
    ch = _download_chapter(site, _cbz([p0]), series="Long", layout="strip", number=2)
    pub_id = _publish_cbz(site, "Long", _cbz([p0, p1_dirty]), name="ch001.cbz")

    code, out, err = run("junk", "cut", str(ch), "100:180")
    assert code == 0, err
    assert f"1 clean hit(s) [{pub_id}], 1 non-blank skipped" in out, out
    assert "published files: checked 2," in out, out

    # Pages series where cutting the only page drops all content pages -> stage 2 blocks --apply-if-clean.
    tiny = _banner_page(height=100, y=0, banner_h=100, seed=51)
    ch_tiny = _download_chapter(site, _cbz([tiny]), series="Tiny", layout="pages", number=2)
    code, out, err = run("junk", "cut", str(ch_tiny), "0:100", "--apply-if-clean")
    assert code == 0, err
    assert "stage 2 refused" in out
    assert "would drop all 1 content pages" in out
    assert "did not record" in out
    with closing(db.connect(site.cfg)) as conn:
        assert db.one_row(conn, "SELECT count(*) FROM decision WHERE series_key = 'Tiny'")[0] == 0


@budget(load="db", seconds=30)
def test_staff_credit_warning_blocks_apply_if_clean_but_allows_manual_record(site, run, monkeypatch):
    p0 = _banner_page(height=1800, y=100, banner_h=80, seed=60)
    ch = _download_chapter(site, _cbz([p0]), series="Long", layout="strip")
    monkeypatch.setattr(
        staff_credits,
        "runs_over",
        lambda *_a, **_kw: [staff_credits.CreditRun(110, 160, ("원작", "작화"))],
    )
    code, out, err = run("junk", "cut", str(ch), "100:180", "--apply-if-clean")
    assert code == 0, err
    assert "warning: official staff credit" in out
    assert "did not record" in out
    digest = _digest(out)
    with closing(db.connect(site.cfg)) as conn:
        assert db.one_row(conn, "SELECT count(*) FROM decision WHERE found_by = 'search'")[0] == 0
    # Manual --record DIGEST still records it and opens only the named chapter CBZ (skips 2-stage check).
    opened = []
    real_zip = zipfile.ZipFile

    def spy_zip(path, *a, **kw):
        opened.append(Path(path).name)
        return real_zip(path, *a, **kw)

    monkeypatch.setattr(zipfile, "ZipFile", spy_zip)
    code, out, err = run("junk", "cut", str(ch), "100:180", "--record", digest)
    assert code == 0, err
    assert "cut decision" in out
    assert "open chapters: checked" not in out
    assert "published files: checked" not in out
    assert len(opened) == 1, f"--record must only open the named chapter CBZ, opened {opened}"


@budget(load="db", seconds=30)
def test_pre_store_check_scales_padding_to_target_file_width(site, run):
    # Template built at 400 px width with pad_top=100 (clean white rows 100..200 above anchor at 200..260).
    p0 = _banner_page(height=1800, width=400, y=190, banner_h=80, seed=70)
    ch = _download_chapter(site, _cbz([p0]), series="Long", layout="strip", number=2)
    # Scaled 2x published file (800 px wide): scaled pad_top=200 covers rows 200..400 above anchor at 400..520.
    # Place dark art at rows 230..270 (outside UNSCALED pad_top=100 -> rows 300..400, inside SCALED pad_top=200).
    im_2x = np.asarray(Image.fromarray(p0).resize((800, 3600), Image.Resampling.BILINEAR)).copy()
    im_2x[230:270, 0:120] = 20
    _publish_cbz(site, "Long", _cbz([im_2x]), name="wide.cbz")
    code, out, err = run("junk", "cut", str(ch), "100:270")
    assert code == 0, err
    assert "published files: checked 2, 0 clean hit(s), 1 non-blank skipped" in out, out


@budget(load="pure")
def test_series_scan_on_threads_gives_the_serial_summary_and_raises_a_share_error(monkeypatch, tmp_path):
    """The files are read several at once, yet counted in their own order; an error of 1 file ends the scan."""
    cfg: Any = {"convert": {"workers": 4}}
    results = {
        "chapter 1": cut.Scan(1, 0, None),
        "chapter 2": cut.Scan(0, 2, "chapter 2: would drop all 1 content pages"),
        "published file 11": cut.Scan(2, 1, None),
        "published file 12": None,
        "published file 14": cut.Scan(1, 0, "published file 14: would leave 0 px"),
    }
    monkeypatch.setattr(cut, "_chapter_cbz", lambda _cfg, _row: tmp_path)
    monkeypatch.setattr(cut, "published_cbz", lambda _cfg, row: None if row["id"] == 13 else tmp_path)
    open_rows = [db.row(id=i) for i in (1, 2)]
    pub_rows = [db.row(id=i) for i in (11, 12, 13, 14)]

    def scan_one(label, _cbz):
        time.sleep(0.02 if label == "chapter 1" else 0)  # the first file finishes last
        return results[label]

    got = cut.scan_series_cbzs(cfg, open_rows, pub_rows, scan_one)
    assert got == cut.CheckSummary(
        open_checked=2,
        open_hits=1,
        open_rejected=2,
        pub_checked=2,
        pub_hits=3,
        pub_rejected=1,
        matched_pub_ids=[11, 14],
        stage2_failures=["chapter 2: would drop all 1 content pages", "published file 14: would leave 0 px"],
        skipped=["published file 12 (unreadable)", "published file 13 (unavailable)"],
        checked_open_ids=(1, 2),
        checked_pub_ids=(11, 14),
    )

    def lost(label, _cbz):
        if label == "published file 11":
            raise ConnectionError(label)
        return results[label]

    with pytest.raises(ConnectionError, match="published file 11"):
        cut.scan_series_cbzs(cfg, open_rows, pub_rows, lost)


@budget(load="pure")
def test_in_threads_runs_calls_at_once_and_starts_none_after_an_error(request):
    """`convert.workers` calls overlap, OpenCV's own threads off; after an error the waiting calls never run."""
    request.addfinalizer(partial(cv2.setNumThreads, cv2.getNumThreads()))
    cv2.setNumThreads(3)
    both = threading.Barrier(2, timeout=10)

    def meet(_item):
        both.wait()
        return cv2.getNumThreads()

    assert cut.in_threads(cast("Any", {"convert": {"workers": 2}}), meet, [1, 2]) == [1, 1]
    ran = []

    def fail(item):
        ran.append(item)
        time.sleep(0.01)
        raise ConnectionError(item)

    with pytest.raises(ConnectionError, match="0"):
        cut.in_threads(cast("Any", {"convert": {"workers": 1}}), fail, list(range(50)))
    assert len(ran) < 25
    assert cv2.getNumThreads() == 3, "OpenCV's own threads are given back, after an error too"


@budget(load="pure")
def test_unlike_lays_2_cuts_anchor_on_anchor_whatever_rows_are_clipped():
    """The same banner is alike when a page edge clips its rows, and a cut a few rows high still has a share."""

    def band(rgb, y0, y1, anchor):
        return cut.band(rgb, cut.Place(0, y0, y1, (0, anchor, rgb.shape[1], y1)))

    rng = np.random.default_rng(3)
    page = np.repeat(rng.choice([0, 255], (1000, 1, 1)), 400, axis=1).repeat(3, axis=2).astype(np.uint8)
    page = page.repeat(8, axis=0)[:1000]
    whole = band(page, 200, 400, 300)
    assert cut.unlike(whole, whole) == 0
    assert cut.unlike(whole, band(page[260:], 0, 140, 40)) == 0, "60 rows above the anchor are cut off"
    other = page.copy()
    other[320:360, 200:] = 255 - other[320:360, 200:]
    assert cut.unlike(whole, band(other, 200, 400, 300)) == pytest.approx(0.1, abs=0.02)
    thin = band(page, 300, 308, 302)
    assert len(thin.gray) == 4
    assert cut.unlike(thin, thin) == 0
    assert cut.unlike(thin, band(255 - page, 300, 308, 302)) > cut.UNLIKE_MAX
    line = np.full((28, 800, 3), 255, np.uint8)  # 7 rows once small: blank, 5 of text, blank
    line[4:24, 100:500] = 0
    more = line.copy()
    more[4:24, 600:700] = 0
    assert cut.unlike(band(line, 0, 28, 0), band(more, 0, 28, 0)) > cut.UNLIKE_MAX, "a blank row must not stand for all"


@budget(load="db", seconds=30)
def test_corrupt_pixel_stream_in_other_published_file_is_skipped_not_fatal(site, run):
    p0 = _banner_page(height=1800, y=100, banner_h=80, seed=71)
    ch = _download_chapter(site, _cbz([p0]), series="Long", layout="strip", number=2)
    # Build a PNG with valid IHDR header (images.dimensions succeeds) but truncated/corrupt IDAT payload.
    good_buf = io.BytesIO()
    Image.fromarray(p0).save(good_buf, format="PNG")
    truncated = good_buf.getvalue()[:120]
    corrupt_cbz = io.BytesIO()
    with zipfile.ZipFile(corrupt_cbz, "w") as z:
        z.writestr("000.png", truncated)
    _publish_cbz(site, "Long", corrupt_cbz.getvalue(), name="corrupt.cbz")
    code, out, err = run("junk", "cut", str(ch), "100:180")
    assert code == 0, err
    assert "(unreadable)" in out, out


@budget(load="db", seconds=30)
def test_exact_template_key_collision_with_paint_refuses_cleanly(site, run):
    # Non-flat dark block where EVERY pixel differs from white 255 by > MASK_TOL (40):
    # badges.make and badges.make_cut_template both produce an identical all-ones mask and search_key.
    page = np.full((1800, 400, 3), 255, np.uint8)
    page[110:150, 150:250] = 20
    page[124:136, 170:230] = 100
    ch = _download_chapter(site, _cbz([page]), series="Long", layout="strip", number=2)
    paint_id = _seed_paint_decision(site, "Long", page, (140, 100, 260, 160))
    decided_root = config.abs_path(site.cfg["paths"]["candidates"]) / question_store.DECIDED
    before_dirs = set(decided_root.iterdir()) if decided_root.exists() else set()
    code, _, err = run("junk", "cut", str(ch), "110:150", "--box", "150,110,250,150", "--apply-if-clean")
    assert code == 2, err
    assert f"decision {paint_id} already owns this exact template key" in err
    after_dirs = set(decided_root.iterdir()) if decided_root.exists() else set()
    assert after_dirs == before_dirs, "refused write must clean up its decided/ folder"
    with closing(db.connect(site.cfg)) as conn:
        assert db.one_row(conn, "SELECT count(*) FROM act")[0] == 1, "no orphan act committed"


@budget(load="db", seconds=30)
def test_cut_caches_published_scan_populates_reach_and_rescans_on_miss(site, run, monkeypatch):
    p0 = _banner_page(height=1800, y=100, banner_h=80, seed=81)
    ch = _download_chapter(site, _cbz([p0]), series="Long", layout="strip", number=2)
    pub_id = _publish_cbz(site, "Long", _cbz([p0]), name="ch001.cbz")

    pub_scans = []
    real_scan = cut.scan_series_cbzs

    def spy_scan(cfg, open_rows, pub_rows, scan_one):
        def wrapped(label, cbz):
            if label.startswith("published file"):
                pub_scans.append(label)
            return scan_one(label, cbz)

        return real_scan(cfg, open_rows, pub_rows, wrapped)

    monkeypatch.setattr(cut, "scan_series_cbzs", spy_scan)

    code, out, err = run("junk", "cut", str(ch), "100:180")
    assert code == 0, err
    digest = _digest(out)
    assert len(pub_scans) == 2, f"propose scans both published files once: {pub_scans}"

    code, out, err = run("junk", "cut", str(ch), "100:180", "--record", digest)
    assert code == 0, err
    assert "junk reach --series" in out
    assert len(pub_scans) == 2, f"record must reuse proposal cache (0 extra published scans): {pub_scans}"

    with closing(db.connect(site.cfg)) as conn:
        reach_rows = conn.execute(
            "SELECT published_file_id, decision_id FROM reach ORDER BY published_file_id"
        ).fetchall()
        assert [int(r[0]) for r in reach_rows] == [pub_id]
        did = int(reach_rows[0][1])
        with db.transaction(conn):
            assert reach.record_for_files(conn, [int(r[0]) for r in reach_rows], did) == 0
        assert db.one_row(conn, "SELECT count(*) FROM reach")[0] == 1

    # Cache-miss fallback: delete cache file and verify record re-scans cleanly.
    p1 = _banner_page(height=1800, y=100, banner_h=80, seed=82)
    ch2 = _download_chapter(site, _cbz([p1]), series="Miss", layout="strip", number=2)
    _publish_cbz(site, "Miss", _cbz([p1]), name="ch001.cbz")
    pub_scans.clear()
    code, out, err = run("junk", "cut", str(ch2), "100:180")
    assert code == 0, err
    digest2 = _digest(out)
    assert len(pub_scans) == 2
    cache_file = config.abs_path(site.cfg["paths"]["scratch"]) / cut.SCRATCH / cut.PROPOSALS_DIR / f"{digest2}.json"
    assert cache_file.is_file()
    cache_file.unlink()

    code, out, err = run("junk", "cut", str(ch2), "100:180", "--record", digest2)
    assert code == 0, err
    assert len(pub_scans) == 4, f"cache miss must re-scan published files: {pub_scans}"
    with closing(db.connect(site.cfg)) as conn:
        miss_sid = db.one_row(conn, "SELECT id FROM series WHERE rules_key = 'Miss'")[0]
        sql_cnt = (
            "SELECT count(*) FROM reach r JOIN published_file pf ON pf.id = r.published_file_id WHERE pf.series_id = %s"
        )
        cnt = db.one_row(conn, sql_cnt, (miss_sid,))[0]
    assert cnt == 1


@budget(load="pure")
@pytest.mark.parametrize(
    ("pg", "start", "end", "expected"),
    [
        pytest.param(sheet_draw.SheetPage(0, 100, 1.0, 100), 0, 100, (0, 99), id="full-unscaled"),
        pytest.param(sheet_draw.SheetPage(0, 100, 1.0, 100), 10, 20, (10, 19), id="interior-unscaled"),
        pytest.param(sheet_draw.SheetPage(0, 1000, 0.4, 400), 100, 101, (40, 40), id="thin-downscaled"),
        pytest.param(sheet_draw.SheetPage(0, 1000, 0.4, 400), 0, 1, (0, 0), id="top-edge-thin-downscaled"),
        pytest.param(sheet_draw.SheetPage(199, 500, 0.5, 151), 0, 200, (0, 0), id="clipped-before-a"),
        pytest.param(sheet_draw.SheetPage(0, 500, 0.5, 250), 499, 600, (249, 249), id="clipped-past-b"),
        pytest.param(sheet_draw.SheetPage(0, 10, 1.0, 5), 0, 10, (0, 4), id="bottom-clamped-to-height"),
        pytest.param(sheet_draw.SheetPage(0, 100, 0.5, 50), 120, 150, (49, 49), id="start-past-b"),
    ],
)
def test_sheet_page_span_clamps_downscaled_and_clipped_ranges(pg, start, end, expected):
    """Returns inclusive sheet y bounds with 0 <= top <= bottom <= height - 1 even when downscaled or clipped."""
    assert pg.span(start, end) == expected


@budget(load="pure")
def test_sheet_page_y_clamps_to_sheet_bounds():
    """Clamps rows before pg.a to 0 and rows past pg.b to height - 1."""
    pg = sheet_draw.SheetPage(100, 200, 0.5, 50)
    assert pg.y(50) == 0
    assert pg.y(250) == 49


@budget(load="db", seconds=30)
def test_seams_pages_draws_thin_gutter_and_clipped_void_when_downscaled(site):
    """Downscaled pages seam sheet draws 1-px gutters and a 1-px top-clipped void without inverting y bounds."""
    stripe = np.where(((np.arange(800) // 40) % 2) == 0, 20, 220).astype(np.uint8)
    textured = np.broadcast_to(stripe[None, :, None], (400, 800, 3)).copy()
    page0 = textured.copy()
    page0[350:400, :] = 255  # 50-px white tail continues into row 0 of page1 (51-px void across seam)
    page1 = textured.copy()
    page1[0:1, :] = 255  # clipped void 0:1 on page1 (under 1 sheet px at scale 0.5)
    page1[200:201, :] = 255  # 1-px interior gutter on page1 (under 1 sheet px at scale 0.5)
    ch = _download_chapter(site, _cbz([page0, page1]), series="WideBook", layout="pages")

    lines = cut.seams_sheet(site.cfg, [str(ch), "1"])
    (sheet,) = sheets_of("\n".join(lines))
    assert "  void 0:1 (1 px)" in lines
    assert any("gutter" in line and "at row 200" in line for line in lines), lines
    with Image.open(sheet) as im:
        blue_px = sum(1 for px in im.get_flattened_data() if px == cut.BLUE)
    assert blue_px > 0, "downscaled thin void and gutter must paint blue pixels"


@budget(load="db", seconds=30)
def test_seams_strip_draws_thin_gutter_and_clipped_void_when_downscaled(site):
    """Downscaled strip seam sheet draws 1-px gutters and a 1-px top-clipped void without raising ValueError."""
    stripe = np.where(((np.arange(800) // 40) % 2) == 0, 20, 220).astype(np.uint8)
    page = np.broadcast_to(stripe[None, :, None], (1200, 800, 3)).copy()
    page[241:301, :] = 255  # 60-px white void; window 600:900 starts at row 300 so only 300:301 shows
    page[400:401, :] = 255  # 1-px interior gutter (under 1 sheet px at scale 0.5)
    ch = _download_chapter(site, _cbz([page]), series="WideLong", layout="strip")

    lines = cut.seams_sheet(site.cfg, [str(ch), "600:900"])
    (sheet,) = sheets_of("\n".join(lines))
    assert "  void 241:301 (60 px)" in lines
    assert "  gutter 400:401 (1 px)" in lines
    with Image.open(sheet) as im:
        blue_px = sum(1 for px in im.get_flattened_data() if px == cut.BLUE)
    assert blue_px > 0, "downscaled thin gutter and clipped void must paint blue pixels"


def _seed_dossier_for_file(site, pf_id, content_digest, ops):
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        sid = int(db.one_row(conn, "SELECT series_id FROM published_file WHERE id = %s", (pf_id,))[0])
        skey = str(db.one_row(conn, "SELECT rules_key FROM series WHERE id = %s", (sid,))[0])
        draft = dossier_store.DossierDraft(
            series_key=skey,
            chapter_id=None,
            content_digest=content_digest,
            decided_at=db.now(conn),
            rounds=1,
            units=1,
            proposals=1,
            natures={"junk": 1},
            resolutions={"removed": 1},
            segment_version=3,
            ocr_version="v1",
            document={"edit": {"version": edit.EDIT_VERSION, "ops": ops}},
            judged_units=(),
        )
        did = dossier_store.save_dossier(conn, draft)
        conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (did, pf_id))
        return did


def _setup_wash_file(site, series, layout, arrays, ops):
    name = f"{series.lower()}.cbz"
    data = _cbz(arrays)
    site.world.kavita_series(series, layout=layout)
    site.mangas[series] = site.world.manga(series)
    site.download(series, 1, data)
    site.parts()
    pf_id = _publish_cbz(site, series, data, name=name)
    cbz = config.abs_path(site.cfg["paths"]["library"]) / series / name
    digest = archive.pages_digest(cbz)
    assert digest is not None
    did = _seed_dossier_for_file(site, pf_id, digest, ops)
    return pf_id, did


@budget(load="db", seconds=30)
def test_seams_file_washes_and_lists_dossier_removed_ranges_and_notes_digest_mismatch(site):
    """`cut --file --seams` washes dossier-removed rows before paste on strip/pages and skips on digest mismatch."""
    pf_pages, did_pages = _setup_wash_file(
        site,
        "BookWash",
        "pages",
        [np.full((400, 400, 3), 250, np.uint8), np.full((400, 400, 3), 250, np.uint8)],
        [
            {"op": "remove_page", "page": 0, "cause": {"kind": "unit", "unit": 0, "decision": 1, "rule": None}},
            {
                "op": "remove_rows",
                "page": 1,
                "rows": [50, 150],
                "cause": {"kind": "unit", "unit": 1, "decision": 2, "rule": None},
            },
        ],
    )
    lines = cut.seams_sheet(site.cfg, [str(pf_pages), "0"], is_file=True)
    assert any("  already removed " in ln and "0:400" in ln for ln in lines), lines
    (sheet0,) = sheets_of("\n".join(lines))
    with Image.open(sheet0) as im:
        assert im.getpixel((cut.RULER_W + 20, 200)) == (189, 189, 189), "removed page pixels must wash toward GREY"
        assert im.getpixel((2, 200)) in {cut.WHITE, cut.BLACK}, "ruler lane must not wash"
        assert im.getpixel((cut.RULER_W + 400 + 20, 200)) == cut.WHITE, "label lane must not wash"

    lines1 = cut.seams_sheet(site.cfg, [str(pf_pages), "1"], is_file=True)
    assert any("  already removed " in ln and "50:150" in ln for ln in lines1), lines1
    (sheet1,) = sheets_of("\n".join(lines1))
    with Image.open(sheet1) as im:
        assert im.getpixel((cut.RULER_W + 20, 100)) == (189, 189, 189)
        assert im.getpixel((cut.RULER_W + 20, 250)) == (250, 250, 250)

    # Digest mismatch on pages skips wash and prints note
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE dossier SET content_digest = 'mismatch-digest' WHERE id = %s", (did_pages,))
    lines_mm = cut.seams_sheet(site.cfg, [str(pf_pages), "1"], is_file=True)
    note = "note: opened archive differs from junk_dossier; already-removed overlay skipped"
    assert any(note in ln for ln in lines_mm)
    assert not any("  already removed " in ln for ln in lines_mm)
    (sheet_mm,) = sheets_of("\n".join(lines_mm))
    with Image.open(sheet_mm) as im:
        assert im.getpixel((cut.RULER_W + 20, 100)) == (250, 250, 250)

    # Strip layout
    pf_strip, _ = _setup_wash_file(
        site,
        "StripWash",
        "strip",
        [np.full((600, 400, 3), 250, np.uint8)],
        [
            {
                "op": "remove_rows",
                "page": 0,
                "rows": [100, 220],
                "cause": {"kind": "unit", "unit": 0, "decision": 3, "rule": None},
            },
        ],
    )
    s_lines = cut.seams_sheet(site.cfg, [str(pf_strip), "0:400"], is_file=True)
    assert any("  already removed " in ln and "100:220" in ln for ln in s_lines), s_lines
    (s_sheet,) = sheets_of("\n".join(s_lines))
    with Image.open(s_sheet) as im:
        assert im.getpixel((cut.RULER_W + 20, 150)) == (189, 189, 189)
        assert im.getpixel((cut.RULER_W + 20, 300)) == (250, 250, 250)
        assert im.getpixel((cut.RULER_W + 400 + 20, 150)) == cut.WHITE


@budget(load="db", seconds=30)
def test_cut_refuses_already_removed_rows_and_anchor_before_two_stage_check(site, tmp_path, monkeypatch):
    """`cut` refuses covered rows/anchor when `--resolves` is set or inside `junk resolve`, before stage-2 check."""
    page = _banner_page(height=1200, width=400, y=100, banner_h=80, seed=1)
    # 2nd unremoved banner at y=500..580
    page2 = _banner_page(height=1200, width=400, y=500, banner_h=80, seed=2)
    page[500:580, :] = page2[500:580, :]
    data = _cbz([page])
    ch = _download_chapter(site, data, series="CutGuard", layout="strip", number=1)
    pf_id = _publish_cbz(site, "CutGuard", data, name="g001.cbz")
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "CutGuard" / "g001.cbz"
    digest = archive.pages_digest(cbz)
    assert digest is not None

    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        dec_id = decision_store.new_act(conn, "seed", db.now(conn))
        res_dec = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="CutGuard",
                nature="contains junk",
                determiner="claude",
                decided_at=db.now(conn),
                keys=(decision_store.KeySpec("signature", images.sig_to_str(images.signature(Image.fromarray(page)))),),
                command="seed",
            ),
            act_id=dec_id,
        )
        assert res_dec.decision_id is not None
        resolves_id = res_dec.decision_id
        did = dossier_store.save_dossier(
            conn,
            dossier_store.DossierDraft(
                series_key="CutGuard",
                chapter_id=ch,
                content_digest=digest,
                decided_at=db.now(conn),
                rounds=1,
                units=1,
                proposals=1,
                natures={"junk": 1},
                resolutions={"removed": 1},
                segment_version=3,
                ocr_version="v1",
                document={
                    "edit": {
                        "version": edit.EDIT_VERSION,
                        "ops": [
                            {
                                "op": "remove_rows",
                                "page": 0,
                                "rows": [110, 170],  # covers anchor [110, 170) inside cut [100, 180)
                                "cause": {"kind": "unit", "unit": 0, "decision": 1, "rule": None},
                            },
                            {
                                "op": "remove_rows",
                                "page": 0,
                                "rows": [550, 600],  # partial overlap on 2nd banner bottom only (anchor 510:570)
                                "cause": {"kind": "unit", "unit": 1, "decision": 2, "rule": None},
                            },
                        ],
                    }
                },
                judged_units=(),
            ),
        )
        conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (did, pf_id))
        conn.execute("UPDATE chapter SET published_file_id = %s WHERE id = %s", (pf_id, ch))

    stage2_calls = 0

    def _fake_stage2(*_args, **_kwargs):
        nonlocal stage2_calls
        stage2_calls += 1
        return cut.CheckSummary(0, 0, 0, 0, 0, 0, [], [], [])

    monkeypatch.setattr(cut, "_run_two_stage_check", _fake_stage2)

    # A & B: --file with --resolves refuses when anchor [110, 170) is covered (even if cut rows 100:180 extend out).
    with pytest.raises(workflow.Refused, match="already removed"):
        cut.propose(site.cfg, cut.parse(f"{pf_id}:0", "100:180", resolves=resolves_id, is_file=True))
    assert stage2_calls == 0

    # C: inside junk resolve with --resolves omitted still refuses.
    resolve_dir = tmp_path / "r-guard"
    resolver_store.write_scope(resolve_dir, "rg", ["CutGuard"], [])
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, "rg")
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(resolve_dir))
    with pytest.raises(workflow.Refused, match="already removed"):
        cut.propose(site.cfg, cut.parse(f"{pf_id}:0", "100:180", is_file=True))
    assert stage2_calls == 0
    monkeypatch.delenv(resolver_store.RESOLVE_ID_VARIABLE)
    monkeypatch.delenv(resolver_store.RESOLVE_DIR_VARIABLE)

    # D: chapter-ID with pub_fallback dossier + --resolves refuses.
    with pytest.raises(workflow.Refused, match="already removed"):
        cut.propose(site.cfg, cut.parse(f"{ch}:0", "110:170", resolves=resolves_id, is_file=False))
    assert stage2_calls == 0

    # E: outside junk resolve with --resolves omitted is allowed.
    cut.propose(site.cfg, cut.parse(f"{pf_id}:0", "100:180", is_file=True))
    assert stage2_calls == 1

    # F: unremoved rows (500:580) are allowed even with --resolves.
    cut.propose(site.cfg, cut.parse(f"{pf_id}:0", "500:580", resolves=resolves_id, is_file=True))
    assert stage2_calls == 2

    # G: digest mismatch skips refusal and allows cut.
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE dossier SET content_digest = 'mismatch' WHERE id = %s", (did,))
    cut.propose(site.cfg, cut.parse(f"{pf_id}:0", "100:180", resolves=resolves_id, is_file=True))
    assert stage2_calls == 3


@budget(load="db", seconds=30)
def test_seams_strip_skips_removed_zero_height_sliver_page_and_default_read_skips_cover(site, tmp_path):
    """Strip seam sheet skips a removed `th == 0` sliver page instead of crashing; default `read_cbz` omits digest."""
    sliver = np.full((1, 1600, 3), 255, np.uint8)  # at modal width 400: round(1 * 400 / 1600) == 0
    body_a = np.full((600, 400, 3), 250, np.uint8)
    body_b = np.full((600, 400, 3), 250, np.uint8)
    pf_id, _ = _setup_wash_file(
        site,
        "SliverStrip",
        "strip",
        [sliver, body_a, body_b],
        [
            {"op": "remove_page", "page": 0, "cause": {"kind": "cleanup", "reason": "blank_end"}},
            {
                "op": "remove_rows",
                "page": 1,
                "rows": [50, 150],
                "cause": {"kind": "unit", "unit": 0, "decision": 1, "rule": None},
            },
        ],
    )
    lines = cut.seams_sheet(site.cfg, [str(pf_id), "0:300"], is_file=True)
    assert any("  already removed 50:150 (100 px)" in ln for ln in lines), lines

    # Default read_cbz(cbz) skips cover member reads and digest hashing.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("cover.png", b"not-a-valid-image-cover")
        img = io.BytesIO()
        Image.fromarray(body_a).save(img, format="PNG")
        z.writestr("001.png", img.getvalue())
    cbz = tmp_path / "with_cover.cbz"
    cbz.write_bytes(buf.getvalue())
    pages = cut.read_cbz(cbz)
    assert pages is not None
    assert pages.digest is None
    assert pages.indexes == [0]
    assert pages.names[pages.indexes[0]] == "001.png"


@budget(load="db", seconds=30)
def test_check_cut_overlap_distinguishes_covered_failing_and_partial(site, run, monkeypatch):
    """`_check_cut_overlap` reports covered (even with different blank margins), failing, and partial cuts."""
    page = _banner_page(height=1200, y=100, banner_h=80, seed=55)
    ch = _download_chapter(site, _cbz([page]), series="OverlapCut", layout="strip")
    code, _, err = run("junk", "cut", str(ch), "100:180", "--apply-if-clean")
    assert code == 0, err

    # Different blank margins around the same anchor still count as covered.
    code, _, err = run("junk", "cut", str(ch), "95:185")
    assert code == 2
    assert "already cuts this anchor" in err

    # Failing old cut (non-blank outside mask) reports skipped, not already cuts.
    calls = 0

    def _fail_second(*_a, **_kw):
        nonlocal calls
        calls += 1
        return (True, None) if calls == 1 else (False, "non-blank test")

    monkeypatch.setattr(cut.outcome, "cut_rows_blank_outside_mask", _fail_second)
    with pytest.raises(workflow.Refused, match=r"matches this anchor but skips it here \(non-blank test\)"):
        cut.propose(site.cfg, cut.parse(str(ch), "100:180"))

    # Passing old cut whose row span does not contain own.tight reports partial.
    monkeypatch.setattr(cut.outcome, "cut_rows_blank_outside_mask", lambda *_a, **_kw: (True, None))
    monkeypatch.setattr(cut.propose_lookup, "cut_row_span", lambda *_a, **_kw: (115, 165))
    with pytest.raises(workflow.Refused, match=r"matches this anchor but cuts only rows 115:165"):
        cut.propose(site.cfg, cut.parse(str(ch), "100:180"))


@budget(load="db", seconds=30)
def test_seams_strip_cover_page_reports_archive_junction_indexes(site):
    """Strip seam sheet prints archive indexes (p1->p2) when a 000_cover page precedes content."""
    cover = np.full((600, 400, 3), 120, np.uint8)
    body_a = np.full((600, 400, 3), 250, np.uint8)
    body_b = np.full((600, 400, 3), 250, np.uint8)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, arr in (("000_cover.png", cover), ("001.png", body_a), ("002.png", body_b)):
            img = io.BytesIO()
            Image.fromarray(arr).save(img, format="PNG")
            z.writestr(name, img.getvalue())
    site.world.kavita_series("CoverStrip", layout="strip")
    site.mangas["CoverStrip"] = site.world.manga("CoverStrip")
    site.download("CoverStrip", 1, buf.getvalue())
    site.parts()
    pf_id = _publish_cbz(site, "CoverStrip", buf.getvalue())
    lines = cut.seams_sheet(site.cfg, [str(pf_id), "500:700"], is_file=True)
    assert any("(p1->p2)" in ln for ln in lines), lines
    assert not any("(p2->p3)" in ln for ln in lines), lines


def _encode_vp8_and_zero_flag_vp8x() -> tuple[np.ndarray, bytes, bytes]:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, (65, 83, 3), dtype=np.uint8)
    vp8_buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(vp8_buf, format="WEBP", quality=85)
    vp8_raw = vp8_buf.getvalue()
    vp8x_chunk = (
        b"VP8X" + (10).to_bytes(4, "little") + b"\x00" * 4 + (82).to_bytes(3, "little") + (64).to_bytes(3, "little")
    )
    vp8x_body = b"WEBP" + vp8x_chunk + vp8_raw[12:]
    vp8x_zero = b"RIFF" + len(vp8x_body).to_bytes(4, "little") + vp8x_body
    return arr, vp8_raw, vp8x_zero


def _spy_decoders(monkeypatch) -> tuple[list[int], list[int]]:
    cv_calls: list[int] = []
    pil_calls: list[int] = []
    real_imdecode = cut.cv2.imdecode
    real_open_flat = cut.images.open_flat
    monkeypatch.setattr(cut.cv2, "imdecode", lambda buf, flags: (cv_calls.append(flags), real_imdecode(buf, flags))[1])
    monkeypatch.setattr(cut.images, "open_flat", lambda raw: (pil_calls.append(1), real_open_flat(raw))[1])
    return cv_calls, pil_calls


@budget(load="pure")
def test_decode_scan_page_uses_cv2_fast_path_for_static_vp8_and_zero_flag_vp8x(monkeypatch):
    """Static VP8 (odd dims) and zero-flag VP8X use OpenCV matching open_flat without calling Pillow."""
    _, vp8_raw, vp8x_zero = _encode_vp8_and_zero_flag_vp8x()
    real_open_flat = cut.images.open_flat
    expected_vp8 = np.asarray(real_open_flat(vp8_raw)[0].convert("RGB"))
    expected_vp8x = np.asarray(real_open_flat(vp8x_zero)[0].convert("RGB"))
    cv_calls, pil_calls = _spy_decoders(monkeypatch)

    assert vp8_raw[12:16] == b"VP8 "
    np.testing.assert_array_equal(cut.decode_scan_page(vp8_raw), expected_vp8)
    assert cv_calls == [cv2.IMREAD_COLOR_RGB]
    assert pil_calls == []

    cv_calls.clear()
    assert vp8x_zero[12:16] == b"VP8X"
    assert vp8x_zero[20] == 0
    np.testing.assert_array_equal(cut.decode_scan_page(vp8x_zero), expected_vp8x)
    assert cv_calls == [cv2.IMREAD_COLOR_RGB]
    assert pil_calls == []


@budget(load="pure")
def test_decode_scan_page_falls_back_to_open_flat_on_flagged_vp8x_png_errors_and_corrupt(monkeypatch):
    """Flagged VP8X (alpha/ICC), PNG, and cv2.error fall back to open_flat; corrupt WebP raises DECODE_ERRORS."""
    arr, vp8_raw, _ = _encode_vp8_and_zero_flag_vp8x()
    im = Image.fromarray(arr, mode="RGB")
    real_imdecode = cut.cv2.imdecode
    real_open_flat = cut.images.open_flat
    expected_vp8 = np.asarray(real_open_flat(vp8_raw)[0].convert("RGB"))

    alpha_buf = io.BytesIO()
    Image.fromarray(np.full((64, 80, 4), (0, 0, 255, 128), dtype=np.uint8), mode="RGBA").save(
        alpha_buf, format="WEBP", quality=85
    )
    alpha_raw = alpha_buf.getvalue()
    expected_alpha = np.asarray(real_open_flat(alpha_raw)[0].convert("RGB"))

    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    icc_buf = io.BytesIO()
    im.save(icc_buf, format="WEBP", quality=85, icc_profile=icc)
    icc_raw = icc_buf.getvalue()
    expected_icc = np.asarray(real_open_flat(icc_raw)[0].convert("RGB"))

    png_buf = io.BytesIO()
    im.save(png_buf, format="PNG")
    cv_calls, pil_calls = _spy_decoders(monkeypatch)

    for raw, expected in [(alpha_raw, expected_alpha), (icc_raw, expected_icc)]:
        assert raw[12:16] == b"VP8X"
        assert raw[20] != 0
        cv_calls.clear()
        pil_calls.clear()
        np.testing.assert_array_equal(cut.decode_scan_page(raw), expected)
        assert cv_calls == []
        assert pil_calls == [1]

    cv_calls.clear()
    pil_calls.clear()
    np.testing.assert_array_equal(cut.decode_scan_page(png_buf.getvalue()), arr)
    assert cv_calls == []
    assert pil_calls == [1]

    def _boom(_buf, _flags):
        msg = "boom"
        raise cv2.error(msg)

    monkeypatch.setattr(cut.cv2, "imdecode", _boom)
    pil_calls.clear()
    np.testing.assert_array_equal(cut.decode_scan_page(vp8_raw), expected_vp8)
    assert pil_calls == [1]

    monkeypatch.setattr(cut.cv2, "imdecode", real_imdecode)
    corrupt = b"RIFF" + (12).to_bytes(4, "little") + b"WEBP" + b"VP8 " + b"\x00" * 4
    with pytest.raises(images.DECODE_ERRORS):
        cut.decode_scan_page(corrupt)


def _setup_cut_cache(site, tmp_path, monkeypatch):
    page = _banner_page(height=1200, y=100, banner_h=80, seed=77)
    other = page.copy()
    other[124:156, 115:182] = 205  # inside the banner mask so cut_rows_blank_outside_mask passes and unlike > 5%
    site.world.kavita_series("CutCache", layout="pages")
    site.mangas["CutCache"] = site.world.manga("CutCache")
    _download_chapter(site, _cbz([page, page]), series="CutCache", layout="pages")
    pf1 = _publish_cbz(site, "CutCache", _cbz([page, page]), name="ch001.cbz")
    pf2 = _publish_cbz(site, "CutCache", _cbz([page, other]), name="ch002.cbz")
    with closing(db.connect(site.cfg)) as conn:
        sid = db.one_row(conn, "SELECT id FROM series WHERE rules_key = 'CutCache'")[0]
        initial_open, initial_pub = cut.load_series_chapters(conn, sid)
    missing_path = config.abs_path(site.cfg["paths"]["library"]) / "CutCache" / "ch_skip.cbz"
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        pf_skip = int(
            db.one_row(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, state, origin)
                VALUES (%s, %s, %s, 'confirmed', 'pipeline') RETURNING id""",
                (sid, config.to_stored(site.cfg, missing_path), json.dumps(["", None, None, "skip", ""])),
            )[0]
        )
    resolve_dir = tmp_path / "resolve"
    resolver_store.write_scope(resolve_dir, "r1", ["CutCache"], [])
    monkeypatch.setenv(resolver_store.RESOLVE_ID_VARIABLE, "r1")
    monkeypatch.setenv(resolver_store.RESOLVE_DIR_VARIABLE, str(resolve_dir))
    return page, pf1, pf2, pf_skip, missing_path, initial_open, initial_pub


def _reset_cut_rows(conn) -> None:
    conn.execute("DELETE FROM reach")
    conn.execute("DELETE FROM act_row")
    conn.execute("DELETE FROM decision_key")
    conn.execute("DELETE FROM decision WHERE found_by = 'search'")
    conn.execute("DELETE FROM act")


def _record_three_calls(cfg, conn, args, opened: list[Path], *, mutate=None) -> tuple[int | None, list[str]]:
    assert cut.apply_if_clean(cfg, conn, args)[0] is None
    opened.clear()
    assert cut.apply_if_clean(cfg, conn, args)[0] is None
    if mutate is not None:
        mutate()
    opened.clear()
    return cut.apply_if_clean(cfg, conn, args)


@budget(load="db", seconds=30)
def test_apply_previewed_reuses_cache_scans_only_new_or_skipped_files_and_falls_back_when_missing(
    site, tmp_path, monkeypatch
):
    """Call 3 reuses ProposalCache, rescans only newly added or previously skipped files, and falls back if deleted."""
    page, pf1, pf2, pf_skip, missing_path, initial_open, initial_pub = _setup_cut_cache(site, tmp_path, monkeypatch)
    args = cut.parse(f"{pf1}:0", "90:190", is_file=True)
    opened: list[Path] = []
    real_read = cut.read_cbz
    monkeypatch.setattr(cut, "read_cbz", lambda cbz, **kw: (opened.append(cbz), real_read(cbz, **kw))[1])
    band_calls: list[int] = []
    real_band = cut.band
    monkeypatch.setattr(cut, "band", lambda rgb, p: (band_calls.append(1), real_band(rgb, p))[1])
    assert len(initial_open) == 1
    assert len(initial_pub) >= 2

    with closing(db.connect(site.cfg)) as conn:
        # Case A: unchanged series with pf_skip still unavailable -> Call 3 checks 0 CBZs and prints skipped line.
        act, lines = _record_three_calls(site.cfg, conn, args, opened)
        assert act is not None
        assert {p.name for p in opened} == {"ch001.cbz"}
        assert any("series check reused from previous call; 0 new file(s) checked" in ln for ln in lines), lines
        assert any(f"skipped: published file {pf_skip} (unavailable)" in ln for ln in lines), lines
        assert {r[0] for r in conn.execute("SELECT published_file_id FROM reach").fetchall()} == {pf1, pf2}
        _reset_cut_rows(conn)

        # Case B: previously skipped pf_skip becomes readable + new pf3 confirmed -> Call 3 scans both only.
        pf3_ids: list[int] = []

        def _add_files() -> None:
            missing_path.write_bytes(_cbz([page, page]))
            pf3_ids.append(_publish_cbz(site, "CutCache", _cbz([page, page]), name="ch003.cbz"))

        act, lines = _record_three_calls(site.cfg, conn, args, opened, mutate=_add_files)
        assert act is not None
        assert {p.name for p in opened} == {"ch001.cbz", "ch_skip.cbz", "ch003.cbz"}
        assert any("series check reused from previous call; 2 new file(s) checked" in ln for ln in lines), lines
        assert {r[0] for r in conn.execute("SELECT published_file_id FROM reach").fetchall()} == {
            pf1,
            pf2,
            pf_skip,
            pf3_ids[0],
        }
        _reset_cut_rows(conn)

        # Case C: unchanged series with no skipped files -> Call 3 checks 0 new files and drops unconfirmed cached IDs.
        def _drop_pf3() -> None:
            conn.execute("UPDATE published_file SET state = 'unconfirmed' WHERE id = %s", (pf3_ids[0],))

        act, lines = _record_three_calls(site.cfg, conn, args, opened, mutate=_drop_pf3)
        assert act is not None
        assert {p.name for p in opened} == {"ch001.cbz"}
        assert any("series check reused from previous call; 0 new file(s) checked" in ln for ln in lines), lines
        assert {r[0] for r in conn.execute("SELECT published_file_id FROM reach").fetchall()} == {pf1, pf2, pf_skip}


@budget(load="db", seconds=30)
def test_apply_previewed_delta_refusal_and_cache_fallbacks(site, tmp_path, monkeypatch):
    """Missing or legacy cache falls back to full scan; a delta file failing Stage 2 refuses without recording."""
    _, pf1, _, _, _, initial_open, initial_pub = _setup_cut_cache(site, tmp_path, monkeypatch)
    args = cut.parse(f"{pf1}:0", "90:190", is_file=True)
    opened: list[Path] = []
    real_read = cut.read_cbz
    monkeypatch.setattr(cut, "read_cbz", lambda cbz, **kw: (opened.append(cbz), real_read(cbz, **kw))[1])
    band_calls: list[int] = []
    real_band = cut.band
    monkeypatch.setattr(cut, "band", lambda rgb, p: (band_calls.append(1), real_band(rgb, p))[1])
    assert len(initial_open) == 1
    assert len(initial_pub) >= 2

    with closing(db.connect(site.cfg)) as conn:
        # Case D: missing cache JSON on Call 3 -> falls back to full scan with bands=[].
        def _drop_cache() -> None:
            cache_dir = config.abs_path(site.cfg["paths"]["scratch"]) / cut.SCRATCH / cut.PROPOSALS_DIR
            for f in cache_dir.glob("*.json"):
                f.unlink()
            band_calls.clear()

        act, lines = _record_three_calls(site.cfg, conn, args, opened, mutate=_drop_cache)
        assert act is not None
        assert band_calls == [], "fallback full scan skips unlike band computation"
        assert any("published files: checked" in ln for ln in lines), lines
        _reset_cut_rows(conn)

        # Case E: delta file failing Stage 2 on Call 3 refuses without recording.
        def _add_bad_delta() -> None:
            tiny = _banner_page(height=100, y=10, banner_h=80, seed=77)
            _publish_cbz(site, "CutCache", _cbz([tiny]), name="ch_bad.cbz")

        act, lines = _record_three_calls(site.cfg, conn, args, opened, mutate=_add_bad_delta)
        assert act is None
        assert any("would drop all 1 content pages" in ln for ln in lines), lines
        count_row = conn.execute("SELECT count(*) FROM decision WHERE found_by = 'search'").fetchone()
        assert count_row is not None
        assert count_row[0] == 0
        for ok_marker in (tmp_path / "resolve").glob("*.ok"):
            ok_marker.unlink()

        # Case F: legacy cache lacking checked_*_ids falls back to full scan with bands=[].
        conn.execute("DELETE FROM published_file WHERE id = (SELECT max(id) FROM published_file)")

        def _write_legacy_cache() -> None:
            cache_dir = config.abs_path(site.cfg["paths"]["scratch"]) / cut.SCRATCH / cut.PROPOSALS_DIR
            for f in cache_dir.glob("*.json"):
                data = json.loads(f.read_text(encoding="utf-8"))
                data.pop("checked_open_ids", None)
                data.pop("checked_pub_ids", None)
                f.write_text(json.dumps(data), encoding="utf-8")
            band_calls.clear()

        act, lines = _record_three_calls(site.cfg, conn, args, opened, mutate=_write_legacy_cache)
        assert act is not None
        assert band_calls == []
        assert any("published files: checked" in ln for ln in lines), lines
