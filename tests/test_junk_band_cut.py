"""`junk cut --band CHAPTER:PAGE` (SPEC "Junk decisions", Units (Pages) and Decision commands) end to end.

The page: story art over a scanlator's credit block, the 2 meeting at a seam (row SEAM); a story gutter GAP_END - 10
to GAP_END above it, 60 rows away, outside the 3 % reach. The page is not taller than the series' page shape: no band
scan reaches it.
"""

import io
import json
import zipfile
from contextlib import closing
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import cli, db, intake, process
from manga_pipeline.junk import chapter_scan, page_units, review

from tests.builders import config_file, db_row, run_part
from tests.test_junk_offer import at_junk
from tests.test_junk_stage import Site, open_candidates
from tests.timing import budget
from tests.world import credit_page


def offer(site, tmp_path, capsys, *argv):
    code = cli.main(["--config", str(config_file(tmp_path, site.cfg)), "junk", "offer", *map(str, argv)])
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def decide(site, tmp_path, candidate_id, verdict):
    code = cli.main(["--config", str(config_file(tmp_path, site.cfg)), "junk", "decide", str(candidate_id), verdict])
    assert code == 0


def reviewable_ids(site):
    with closing(db.connect(site.cfg)) as conn:
        return [r["id"] for r in review.reviewable(conn, site.cfg)]


W, H = 400, 568  # every page's size: the series' shape
SEAM = 420  # the art meets the credit block here
GAP_END = 360  # the story gutter's last row (exclusive): 60 rows above the seam
PAGE = 8  # the band page: the chapter's last


def band_page(seed=0, h=H):
    """Return story art (smooth waves, a white gutter) over a green credit block with black text lines, `h` rows."""
    y, x = np.mgrid[0:h, 0:W].astype(np.float32)
    art = np.stack(
        [128 + 60 * np.sin(x / 15 + y / 40), 120 + 50 * np.cos(x / 23 - y / 30), 110 + 40 * np.sin((x + y) / 19)], -1
    )
    px = art.clip(0, 255).astype(np.uint8)
    px[GAP_END - 10 : GAP_END] = 255
    rng = np.random.default_rng(seed)
    px[SEAM:] = (np.array([40, 160, 60]) + rng.integers(-25, 25, (h - SEAM, W, 3))).clip(0, 255)
    for k, top in enumerate(range(SEAM + 24, h - 20, 28)):
        px[top : top + 12, 40 + 10 * k : 300 - 15 * k] = 0
    return px


def band_cbz(seed=1, *, credit=False, h=H):
    """Return 8 noise pages of the series' shape, then the band page (`h` rows), then the credit page when `credit`."""
    rng = np.random.default_rng(seed)
    pages = [
        np.asarray(
            Image.fromarray(rng.integers(0, 255, (142, 100, 3), dtype=np.uint8)).resize(
                (W, H), Image.Resampling.NEAREST
            )
        )
        for _ in range(8)
    ]
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for n, px in enumerate([*pages, band_page(h=h)], 1):
            buf = io.BytesIO()
            Image.fromarray(px).save(buf, "PNG")
            z.writestr(f"{n:03}.png", buf.getvalue())
        if credit:
            z.writestr("010.png", credit_page())
    return data.getvalue()


@pytest.fixture
def site(tmp_path, monkeypatch):
    return Site(tmp_path, monkeypatch)


@pytest.fixture
def run(site, tmp_path, capsys):
    path = str(config_file(tmp_path, site.cfg))

    def call(*argv):
        capsys.readouterr()
        code = cli.main(["--config", path, "junk", "cut", *map(str, argv)])
        got = capsys.readouterr()
        return code, got.out + got.err

    return call


def digest_of(out):
    return next(ln.split()[1] for ln in out.splitlines() if ln.startswith("digest: "))


def sheet_of(out):
    return Path(next(ln.split(" ", 1)[1] for ln in out.splitlines() if ln.startswith("sheet: ")))


def band_rows(site):
    return site.rows("SELECT kind, verdict, decider, source FROM junk_decision WHERE kind = 'band'")


def edit_of(site, chapter_id):
    ((text,),) = site.rows("SELECT edit FROM chapter_edit WHERE chapter_id = %s", chapter_id)
    return json.loads(text)


def stitched_band_cbz(seed=1):
    """Return a stitched chapter: 2 images of 4 pages each, the first ending in the band page (`band_page`)."""
    rng = np.random.default_rng(seed)

    def noise():
        return np.asarray(
            Image.fromarray(rng.integers(0, 255, (142, 100, 3), dtype=np.uint8)).resize(
                (W, H), Image.Resampling.NEAREST
            )
        )

    images = [np.vstack([noise(), noise(), noise(), band_page()]), np.vstack([noise() for _ in range(4)])]
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for n, px in enumerate(images, 1):
            buf = io.BytesIO()
            Image.fromarray(px).save(buf, "PNG")
            z.writestr(f"{n:03}.png", buf.getvalue())
    return data.getvalue()


def recorded(site, run, at=SEAM):
    """Return the chapter at junk with the band cut at `at` recorded, and the record's output."""
    chapter = at_junk(site, band_cbz())
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", at)
    assert code == 0, out
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", at, "--record", digest_of(out))
    assert code == 0, out
    return chapter, out


# ---------------------------------------------------------------- the page rules (no database)


@budget(load="pure", seconds=2)
def test_the_cut_points_are_the_gutter_and_the_seam_and_a_seam_on_a_gutter_is_not_listed_again():
    points = page_units.cut_points(Image.fromarray(band_page()))
    assert points.gutters == [(GAP_END - 10, GAP_END)], "the white rows are the page's 1 gutter"
    assert SEAM in [row for row, _ in points.seams], "the art meeting the credit block is a seam"
    assert all(not GAP_END - 10 <= row <= GAP_END for row, _ in points.seams), "the gutter's edges are no seam"


@budget(load="pure", seconds=2)
@pytest.mark.parametrize(("at", "cut"), [(SEAM, SEAM), (SEAM - 15, SEAM), (SEAM - 30, None)])
def test_a_band_is_cut_at_the_point_nearest_the_row_within_3_percent_of_the_page(at, cut):
    """The gutter 60 rows above the seam is past the reach: a row between them gives no band."""
    band = page_units.offered_band(Image.fromarray(band_page()), page_units.BandOffer("bottom", at))
    got = None if band is None else band["cut"]
    assert got == cut, f"row {at} cuts at {cut}"
    if band is not None:
        assert (band["box"], band.get("offered")) == ([0, SEAM, W, H], True), "the band is the block, marked offered"


@budget(load="pure", seconds=2)
def test_a_band_offer_on_a_re_sliced_scan_or_inside_a_halved_pair_is_named():
    names = [f"{n:03}.png" for n in range(1, 10)]
    bottom = page_units.BandOffer("bottom", SEAM)
    resliced = cast("chapter_scan.Scan", {"layout": "pages", "split": True, "pages": 4, "marks": []})
    assert chapter_scan.offer_problems(resliced, names, [], {PAGE: bottom}) == [
        f"page {PAGE}: the chapter is re-sliced: its images are not pages"
    ], "a re-sliced chapter's images are not pages: no band of one is cut"
    halved = cast("chapter_scan.Scan", {"layout": "pages", "split": False, "halves": [[7, 8]], "bands": {}})
    assert chapter_scan.offer_problems(halved, names, [], {7: bottom}) == [
        "page 7: its bottom edge is inside a halved pair the scan rejoins"
    ], "page 7's bottom is the pair's inner edge"


@budget(load="fs", seconds=5)
def test_a_cut_band_replaces_the_band_the_scan_found_at_its_edge(tmp_path):
    """A page taller than the shape gets a scanned bottom band; the band cut at the seam takes its place."""
    rng = np.random.default_rng(1)
    pages = [rng.integers(0, 255, (H, W, 3), dtype=np.uint8) for _ in range(8)] + [band_page(h=H + 120)]
    paths = []
    for n, px in enumerate(pages, 1):
        paths.append(tmp_path / f"{n:03}.png")
        Image.fromarray(px).save(paths[-1])
    names = [p.name for p in paths]
    sizes = [(W, len(px)) for px in pages]
    sc = page_units.scan(paths, names, sizes, [False] * 9, [H / W])
    assert sc["split"] is False
    scanned = [b for b in sc["bands"].get(str(PAGE), []) if b["where"] == "bottom"]
    assert scanned, "the scan finds a bottom band on the tall page"
    offers = page_units.PageOffers((), {PAGE: page_units.BandOffer("bottom", SEAM)})
    out = page_units.with_offers(sc, paths, sc["content"], [False] * 9, offers)
    assert out["split"] is False
    got = [(b["where"], b["cut"], b.get("offered", False)) for b in out["bands"][str(PAGE)]]
    assert got == [("bottom", SEAM, True)], "1 bottom band: the cut one"
    no_offer = page_units.with_offers(sc, paths, sc["content"], [False] * 9, page_units.PageOffers())
    assert no_offer == sc, "no band offer: the scan as it was"


@budget(load="pure")
def test_the_reach_is_3_percent_of_a_page_and_of_twice_the_width_of_a_taller_image():
    assert page_units.band_reach((W, H)) == pytest.approx(0.03 * H), "a page: 3 % of its height, as before"
    assert page_units.band_reach((800, 14970)) == pytest.approx(48), "a stitched image: 3 % of twice its width"
    tall = Image.fromarray(band_page(h=2000))  # reach 24 rows; the gutter and the seam are 30 rows from SEAM - 30
    assert page_units.offered_band(tall, page_units.BandOffer("bottom", SEAM - 30)) is None, "neither is in reach"


@budget(load="fs", seconds=5)
def test_a_stitched_band_offer_is_an_undecided_band_unit_and_a_dropped_image_keeps_no_band(tmp_path):
    paths = []
    with zipfile.ZipFile(io.BytesIO(stitched_band_cbz())) as z:
        for name in z.namelist():
            paths.append(tmp_path / name)
            paths[-1].write_bytes(z.read(name))
    sizes = [Image.open(p).size for p in paths]
    sc = page_units.scan(paths, [p.name for p in paths], sizes, [False, False], [H / W])
    assert (sc["split"], sc.get("pages")) == (True, None), "the chapter is stitched"
    at = 3 * H + SEAM
    band = page_units.PageOffers((), {0: page_units.BandOffer("bottom", at)})
    out = page_units.decide(page_units.with_offers(sc, paths, [0, 1], [False, False], band), lambda _k, _t: None)
    (unit,) = out["undecided"]
    assert (unit["kind"], unit["page"], unit.get("offered")) == ("band", 0, True), "an undecided offered band unit"
    assert out["edit"]["bands"] == [], "undecided, nothing is cropped"
    both = page_units.PageOffers({0}, {0: page_units.BandOffer("bottom", at)})
    sc2 = page_units.with_offers(sc, paths, [0, 1], [False, False], both)
    (image,) = page_units.scan_edges(sc2)
    junk = db_row(id=1, verdict="junk", series_key="S", key="k1", decider="human", decided_at="2026-01-01")
    out = page_units.decide(sc2, lambda kind, text: junk if (kind, text) == ("page", image["sig"]) else None)
    assert (out["edit"]["drop_pages"], out["edit"]["bands"], out["undecided"]) == ([0], [], []), (
        "a dropped image's band is not decided or cropped"
    )


# ---------------------------------------------------------------- the command


@budget(load="pool", seconds=30)
def test_the_ruler_lists_the_cut_points_and_draws_the_page(site, run):
    chapter = at_junk(site, band_cbz())
    code, out = run("--band", f"{chapter}:{PAGE}")
    assert code == 0, out
    assert f"{W}x{H}" in out, out
    assert f"gutters (rows): {GAP_END - 10}:{GAP_END}" in out, out
    assert f"seams (row, score): {SEAM} (" in out, out
    assert sheet_of(out).is_file(), "the ruled page is drawn"
    assert "digest" not in out, "the ruler proposes nothing"


@budget(load="pool", seconds=30)
def test_a_row_with_no_cut_point_near_is_refused_with_the_ruled_page_and_the_points(site, run):
    chapter = at_junk(site, band_cbz())
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM - 30)
    assert code == 2, out
    assert f"no band near row {SEAM - 30}" in out, out
    assert f"gutters (rows): {GAP_END - 10}:{GAP_END}" in out, "the refusal lists the cut points"
    assert sheet_of(out).is_file(), "the refusal draws the ruled page"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=60)
def test_a_recorded_band_crops_the_page_and_keeps_it(site, run):
    """The record writes the offer, 1 junk band decision in 1 act and deletes the scan; process crops the page."""
    chapter, out = recorded(site, run, SEAM - 15)
    assert "junk act " in out, out
    assert site.rows("SELECT page, band_where, band_at FROM junk_offer") == [(PAGE, "bottom", SEAM - 15)]
    assert band_rows(site) == [("band", "junk", "human", "junk cut")], "1 junk band decision"
    assert site.rows("SELECT count(*) FROM junk_act") == [(1,)], "in 1 act"
    assert site.rows("SELECT 1 FROM junk_scan") == [], "the chapter is scanned again"
    run_part(site.cfg, process)
    edit = edit_of(site, chapter)
    assert {"page": PAGE, "box": [0, 0, W, SEAM]} in edit["bands"], "the page keeps its story part"
    assert PAGE not in edit["drop_pages"], "the page is kept"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=60)
def test_a_band_cut_off_a_stitched_image_is_cropped_before_the_chapter_is_cut_into_pages(site, run):
    """A stitched chapter's image is a page for a band: its rows are taken out, and the chapter goes on to convert."""
    chapter = at_junk(site, stitched_band_cbz())
    at = 3 * H + SEAM
    code, out = run("--band", f"{chapter}:0", "bottom", at)
    assert code == 0, out
    code, out = run("--band", f"{chapter}:0", "bottom", at, "--record", digest_of(out))
    assert code == 0, out
    run_part(site.cfg, process)
    edit = edit_of(site, chapter)
    assert (edit["split"], edit["split_pages"]) == (True, None), "the chapter is stitched"
    assert edit["bands"] == [{"page": 0, "box": [0, 0, W, at]}], "the band is cropped off its image"
    ((stage, status),) = site.rows("SELECT stage, status FROM chapter")
    assert stage not in {"junk", "convert"}, f"convert cuts the cropped image into pages ({stage}, {status})"
    assert status != "needs_human", "the chapter goes on"


@budget(load="pool", seconds=60)
def test_a_band_on_a_chapter_scanned_re_sliced_is_refused(site, run):
    chapter = at_junk(site, band_cbz())
    resliced = json.dumps(
        {
            "layout": "pages",
            "split": True,
            "pages": 12,
            "marks": [],
            "badge_keys": [],
            "badges": [],
            "badge_skipped": [],
        }
    )
    with closing(db.connect(site.cfg)) as conn:
        conn.execute(
            """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at)
            SELECT id, series_id, content_digest, %s, '2026-12-12T00:00:00+00:00' FROM chapter WHERE id = %s""",
            (resliced, chapter),
        )
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM)
    assert code != 0, out
    assert chapter_scan.SPLIT in out, out


@budget(load="pool", seconds=60)
def test_recording_the_same_band_again_is_refused(site, run):
    chapter, _ = recorded(site, run)
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM)
    assert (code, "recorded already" in out) == (2, True), out


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=60)
def test_undone_the_band_is_an_offered_candidate_no_review_lists(site, run, tmp_path, capsys):
    chapter, out = recorded(site, run)
    act = next(ln.split()[2].rstrip(":") for ln in out.splitlines() if ln.startswith("junk act "))
    code = cli.main(["--config", str(config_file(tmp_path, site.cfg)), "junk", "undo", act])
    assert code == 0, capsys.readouterr()
    run_part(site.cfg, process)
    (cand,) = [c for c in open_candidates(site) if c["kind"] == "band"]
    assert (cand["offered"], cand["reason"]) == (True, f"{page_units.CUT_BAND} {SEAM}"), cand
    assert cand["id"] not in reviewable_ids(site), "no review lists it"
    decide(site, tmp_path, cand["id"], "junk")
    run_part(site.cfg, process)
    assert {"page": PAGE, "box": [0, 0, W, SEAM]} in edit_of(site, chapter)["bands"], "a person's junk crops it"


@budget(load="pool", seconds=60)
def test_a_band_a_junk_decision_already_decides_is_recorded_with_no_act(site, run):
    """The 2nd chapter's same block: the 1st chapter's decision decides it; the offer alone is written."""
    first, _ = recorded(site, run)
    site.download("Alpha", 3, band_cbz(2))
    run_part(site.cfg, intake)
    ((other,),) = site.rows("SELECT id FROM chapter WHERE id <> %s", first)
    code, out = run("--band", f"{other}:{PAGE}", "bottom", SEAM)
    assert (code, "decided junk by decision" in out) == (0, True), out
    code, out = run("--band", f"{other}:{PAGE}", "bottom", SEAM, "--record", digest_of(out))
    assert code == 0, out
    assert "already removes it: no act" in out, out
    assert site.rows("SELECT count(*) FROM junk_act") == [(1,)], "no 2nd act"
    assert len(site.rows("SELECT 1 FROM junk_offer")) == 2, "the offer is written"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=60)
def test_inside_a_review_claude_decides(site, run, monkeypatch, tmp_path):
    chapter = at_junk(site, band_cbz(credit=True))
    run_part(site.cfg, process)  # the credit page is a candidate: a review lists it, its series is in scope
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "r1")
    code = cli.main(["--config", str(config_file(tmp_path, site.cfg)), "junk", "list"])
    assert code == 0, "the review lists the credit page"
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM)
    assert code == 0, out
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM, "--record", digest_of(out))
    assert code == 0, out
    assert band_rows(site) == [("band", "junk", "claude", "junk cut")]


@budget(load="pool", seconds=60)
def test_a_changed_input_between_proposal_and_record_is_stale(site, run):
    chapter = at_junk(site, band_cbz())
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM)
    assert code == 0, out
    given = digest_of(out)
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM - 15, "--record", given)
    assert (code, "stale" in out) == (2, True), "other arguments are another proposal"
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE chapter SET content_digest = 'other' WHERE id = %s", (chapter,))
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM, "--record", given)
    assert (code, "stale" in out) == (2, True), out
    assert band_rows(site) == [], "a stale record writes nothing"


@budget(load="pool", seconds=60)
@pytest.mark.parametrize(
    ("argv", "want"),
    [
        (["bottom", 10], "is under 16"),
        (["bottom", H - 10], f"is over {H - 16}"),
        (["left", SEAM], "top|bottom"),
        (["bottom", SEAM, "--apply-if-clean"], "--record only"),
        (["bottom", SEAM, "--edge", "1", "below"], "1 of --spans, --edge, --band or ranges"),
        (["--record", "0" * 16], "--record goes with a proposal"),
    ],
    ids=["row-low", "row-high", "side", "apply-if-clean", "edge", "ruler-record"],
)
def test_malformed_band_calls_are_refused(site, run, argv, want):
    chapter = at_junk(site, band_cbz())
    code, out = run("--band", f"{chapter}:{PAGE}", *argv)
    assert (code, want in out) == (2, True), out
    assert site.rows("SELECT * FROM junk_offer") == [], "a refusal writes nothing"


@pytest.mark.skip(reason="band_cut deleted in PR 5.2")
@budget(load="pool", seconds=60)
def test_a_page_offer_or_a_strip_series_is_refused(site, run, tmp_path, capsys):
    chapter = at_junk(site, band_cbz())
    assert offer(site, tmp_path, capsys, chapter, PAGE)[0] == 0
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM)
    assert (code, f"junk offer {chapter} {PAGE} --withdraw" in out) == (2, True), out
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE series_conversion SET layout = 'strip'")
    code, out = run("--band", f"{chapter}:{PAGE}")
    assert (code, "a strip" in out) == (2, True), out
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("DELETE FROM series_conversion")
    code, out = run("--band", f"{chapter}:{PAGE}")
    assert (code, "not decided yet" in out) == (2, True), out


@pytest.mark.skip(reason="band_cut deleted in PR 5.2")
@budget(load="pool", seconds=60)
def test_junk_offer_replaces_a_band_and_withdraw_removes_one(site, run, tmp_path, capsys):
    chapter, _ = recorded(site, run)
    code, out = offer(site, tmp_path, capsys, chapter, PAGE)
    assert (code, "it replaces the band junk cut --band cut off the page" in out) == (0, True), out
    assert site.rows("SELECT band_where, band_at FROM junk_offer") == [(None, None)], "a page offer clears the band"
    assert offer(site, tmp_path, capsys, chapter, PAGE, "--withdraw")[0] == 0
    assert site.rows("SELECT 1 FROM junk_offer") == [], "the withdrawal deletes the offer"
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM)
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM, "--record", digest_of(out))
    assert code == 0, out
    code, out = offer(site, tmp_path, capsys, chapter, PAGE, "--withdraw")
    assert (code, "withdrawn: its band (bottom at row" in out) == (0, True), out


SHORT = 540  # the real case's page: shorter than the series' shape (800 x 1118 among 800 x 1500)


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=60)
def test_a_short_last_page_candidate_is_cut_and_its_chapter_goes_on(site, run):
    """The real case: the short page's candidate names --band; cut, the chapter leaves it and the page is cropped."""
    chapter = at_junk(site, band_cbz(h=SHORT))
    run_part(site.cfg, process)
    (cand,) = [c for c in open_candidates(site) if c["kind"] in ("page", "frame")]
    code, out = run("--spans", cand["id"])
    assert (code, "cut its page with junk cut --band CHAPTER:PAGE" in out) == (2, True), out
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM)
    assert code == 0, out
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM, "--record", digest_of(out))
    assert code == 0, out
    run_part(site.cfg, process)
    assert ("junk", "waiting", "junk_decision") not in site.chapters(), "nothing holds the chapter any more"
    edit = edit_of(site, chapter)
    assert {"page": PAGE, "box": [0, 0, W, SEAM]} in edit["bands"], "the story part stays"
    assert PAGE not in edit["drop_pages"], "the page is kept"
    ((scan,),) = site.rows("SELECT scan FROM chapter_edit WHERE chapter_id = %s", chapter)  # kept at Done
    (unit,) = [u for u in json.loads(scan)["edges"] if u["page"] == PAGE]
    assert unit["frame"] is None, "a cut page's border takes in the block: it holds no frame key"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=60)
def test_a_band_a_keep_decision_decides_is_refused(site, run, tmp_path, capsys):
    chapter, out = recorded(site, run)
    act = next(ln.split()[2].rstrip(":") for ln in out.splitlines() if ln.startswith("junk act "))
    assert cli.main(["--config", str(config_file(tmp_path, site.cfg)), "junk", "undo", act]) == 0
    run_part(site.cfg, process)
    (cand,) = [c for c in open_candidates(site) if c["kind"] == "band"]
    decide(site, tmp_path, cand["id"], "keep")
    capsys.readouterr()
    code, out = run("--band", f"{chapter}:{PAGE}", "bottom", SEAM)
    assert (code, "its band is kept" in out) == (2, True), out
