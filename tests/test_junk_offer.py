"""`junk offer CHAPTER PAGE` end to end (SPEC "Junk decisions", Units, Candidates, Review and Decision commands)."""

import io
import json
import zipfile
from contextlib import closing
from typing import cast

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import cli, db, intake, process
from manga_pipeline.junk import candidates, page_units, review

from tests.builders import config_file, run_part
from tests.test_junk_stage import Site, open_candidates
from tests.timing import budget
from tests.world import credit_page


def pages_cbz(seed, *, credit=False, cover=False, white=None):
    """Return 8 noise pages of 1 size (no rule offers any), then the credit page when `credit` (a size candidate).

    cover: the first page is named as a cover (000_cover.png); white: that page (0-indexed) is plain white.
    """
    rng = np.random.default_rng(seed)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for n in range(1, 9):
            pixels = rng.integers(0, 255, (142, 100, 3), dtype=np.uint8)
            if n - 1 == white:
                pixels[:] = 255
            buf = io.BytesIO()
            Image.fromarray(pixels).save(buf, "PNG")
            z.writestr("000_cover.png" if cover and n == 1 else f"{n:03}.png", buf.getvalue())
        if credit:
            z.writestr("009.png", credit_page())
    return data.getvalue()


def stitched_cbz(seed):
    """Return a stitched chapter: 3 images of 4 noise pages (142 x 100) each, stacked (568 x 100)."""
    rng = np.random.default_rng(seed)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for n in range(1, 4):
            pixels = rng.integers(0, 255, (4 * 142, 100, 3), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(pixels).save(buf, "PNG")
            z.writestr(f"{n:03}.png", buf.getvalue())
    return data.getvalue()


@pytest.fixture
def site(tmp_path, monkeypatch):
    return Site(tmp_path, monkeypatch)


def at_junk(site, data=None):
    """Download chapter 2 of Alpha (8 plain pages by default) and run intake: the chapter is ready at junk."""
    site.download("Alpha", 2, data or pages_cbz(1))
    run_part(site.cfg, intake)
    ((chapter_id,),) = site.rows("SELECT id FROM chapter")
    assert site.chapters() == [("junk", "ready", None)], "intake leaves the chapter ready at junk"
    return chapter_id


def offer(site, tmp_path, capsys, *argv):
    """Run `junk offer ARGV`; return its exit code and its output."""
    code = cli.main(["--config", str(config_file(tmp_path, site.cfg)), "junk", "offer", *map(str, argv)])
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def decide(site, tmp_path, candidate_id, verdict):
    code = cli.main(["--config", str(config_file(tmp_path, site.cfg)), "junk", "decide", str(candidate_id), verdict])
    assert code == 0, f"junk decide {candidate_id} {verdict} is recorded"


def drops(site, chapter_id):
    ((text,),) = site.rows("SELECT edit FROM chapter_edit WHERE chapter_id = %s", chapter_id)
    return json.loads(text)["drop_pages"]


def reviewable_ids(site):
    with closing(db.connect(site.cfg)) as conn:
        return [r["id"] for r in review.reviewable(conn, site.cfg)]


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
@pytest.mark.parametrize("page", [3, 7], ids=["middle-page", "edge-page"])
def test_an_offered_page_is_a_page_candidate_a_person_decides_and_junk_drops_it(site, tmp_path, capsys, page):
    """The scan makes the offered page a unit; it waits as an offered page candidate no review lists; junk drops it."""
    chapter_id = at_junk(site)
    code, out = offer(site, tmp_path, capsys, chapter_id, page)
    assert code == 0, out
    assert "its scan offers it as a page candidate" in out, out
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the chapter waits on the offered page"
    (cand,) = open_candidates(site)
    assert (cand["kind"], cand["offered"], cand["reason"]) == ("page", True, page_units.OFFERED), (
        "an offered page is a page candidate (never by its frame), marked offered"
    )
    assert reviewable_ids(site) == [], "no review lists an offered candidate"
    decide(site, tmp_path, cand["id"], "junk")
    run_part(site.cfg, process)
    assert page in drops(site, chapter_id), "the junk verdict drops the offered page"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
def test_an_offer_on_a_scanned_chapter_waiting_on_a_candidate_scans_it_again(site, tmp_path, capsys):
    """Its scan is deleted: process scans it again and it waits on its old candidate and the offered page."""
    chapter_id = at_junk(site, pages_cbz(1, credit=True))
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the credit page holds the chapter"
    code, out = offer(site, tmp_path, capsys, chapter_id, 3)
    assert code == 0, out
    assert "process scans it again" in out, out
    assert site.rows("SELECT 1 FROM junk_scan") == [], "the offer deletes the chapter's scan"
    run_part(site.cfg, process)
    kinds = sorted((c["offered"], c["kind"]) for c in open_candidates(site))
    assert len(kinds) == 2, "it waits on the credit page and the offered page"
    assert kinds[1] == (True, "page"), "the offered page is an offered page candidate"


@budget(load="pool", seconds=30)
def test_a_dry_run_checks_and_writes_nothing(site, tmp_path, capsys):
    chapter_id = at_junk(site, pages_cbz(1, credit=True))
    run_part(site.cfg, process)
    scans = site.rows("SELECT scanned_at FROM junk_scan")
    code, out = offer(site, tmp_path, capsys, chapter_id, 3, "--dry-run")
    assert code == 0, out
    assert "dry run: nothing written" in out, out
    assert site.rows("SELECT * FROM junk_offer") == [], "a dry run records no offer"
    assert site.rows("SELECT scanned_at FROM junk_scan") == scans, "a dry run deletes no scan"


@budget(load="pool", seconds=30)
@pytest.mark.parametrize(
    ("page", "want"),
    [(8, "out of range (0..7)"), (99, "out of range (0..7)"), (-1, "pages count from 0")],
    ids=["one-past", "far-past", "negative"],
)
def test_a_page_out_of_range_is_refused(site, tmp_path, capsys, page, want):
    chapter_id = at_junk(site)
    code, out = offer(site, tmp_path, capsys, chapter_id, page)
    assert code == 2, out
    assert want in out, out
    assert site.rows("SELECT * FROM junk_offer") == [], "a refusal writes nothing"


@budget(load="pool", seconds=30)
def test_a_page_offered_twice_and_a_withdrawal_of_none_are_refused(site, tmp_path, capsys):
    chapter_id = at_junk(site)
    assert offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    code, out = offer(site, tmp_path, capsys, chapter_id, 3)
    assert (code, "offered already" in out) == (2, True), out
    code, out = offer(site, tmp_path, capsys, chapter_id, 4, "--withdraw")
    assert (code, "is not offered" in out) == (2, True), out
    code, out = offer(site, tmp_path, capsys, chapter_id, 3, "--withdraw")
    assert code == 0, out
    assert site.rows("SELECT * FROM junk_offer") == [], "the withdrawal deletes the offer"


@budget(load="pool", seconds=30)
def test_a_chapter_past_junk_or_claimed_at_junk_or_unknown_is_refused(site, tmp_path, capsys):
    chapter_id = at_junk(site)
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE chapter SET status = 'claimed', claimed_by = 'process@Luna' WHERE id = %s", (chapter_id,))
    code, out = offer(site, tmp_path, capsys, chapter_id, 3)
    assert (code, "claimed at junk" in out) == (2, True), out
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE chapter SET status = 'ready', claimed_by = NULL WHERE id = %s", (chapter_id,))
    run_part(site.cfg, process)
    (stage,) = site.rows("SELECT stage FROM chapter")
    assert stage[0] != "junk", "a plain chapter leaves junk in 1 process run"
    code, out = offer(site, tmp_path, capsys, chapter_id, 3)
    assert (code, "past junk" in out) == (2, True), out
    code, out = offer(site, tmp_path, capsys, chapter_id + 100, 3)
    assert (code, f"no chapter {chapter_id + 100}" in out) == (2, True), out


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
@pytest.mark.parametrize("verdict", ["keep", "junk"])
def test_a_page_a_decision_keeps_is_refused_and_one_it_drops_needs_no_candidate(site, tmp_path, capsys, verdict):
    """Offered again after its candidate's verdict: a kept page is refused, a junk page is printed as dropped."""
    chapter_id = at_junk(site, pages_cbz(1, credit=True))  # the credit page keeps it waiting
    assert offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    run_part(site.cfg, process)
    (offered,) = [c for c in open_candidates(site) if c["offered"]]
    decide(site, tmp_path, offered["id"], verdict)
    assert offer(site, tmp_path, capsys, chapter_id, 3, "--withdraw")[0] == 0
    code, out = offer(site, tmp_path, capsys, chapter_id, 3)
    if verdict == "keep":
        assert (code, "is kept: decision" in out) == (2, True), out
    else:
        assert (code, "(junk) drops it: no candidate needed" in out) == (0, True), out


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
def test_an_offer_the_scan_cannot_apply_holds_the_chapter_until_withdrawn(site, tmp_path, capsys):
    """An offer made before validate (no measures to check) of a page the download lacks: needs_human, withdraw."""
    chapter_id = at_junk(site)
    with closing(db.connect(site.cfg)) as conn:  # as junk offer records one on a chapter not yet measured
        conn.execute(
            "INSERT INTO junk_offer (chapter_id, page, content_digest, offered_at) "
            "SELECT id, 20, content_digest, '2026-12-07T00:00:00+00:00' FROM chapter WHERE id = %s",
            (chapter_id,),
        )
    run_part(site.cfg, process)
    ((status, error),) = site.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human", "an offer the scan cannot apply holds the chapter"
    assert "page 20: out of range" in error, error
    assert f"junk offer {chapter_id} PAGE --withdraw" in error, error
    code, out = offer(site, tmp_path, capsys, chapter_id, 20, "--withdraw")
    assert code == 0, out
    assert cli.main(["--config", str(config_file(tmp_path, site.cfg)), "retry", str(chapter_id)]) == 0
    run_part(site.cfg, process)
    (stage,) = site.rows("SELECT stage FROM chapter")
    assert stage[0] != "junk", "withdrawn and retried, the chapter leaves junk"


@budget(load="pool", seconds=30)
@pytest.mark.parametrize(
    "case",
    [(pages_cbz(1, cover=True), 0, "is a cover page"), (pages_cbz(1, white=3), 3, "is uniform or unsignable")],
    ids=["cover-page", "uniform-page"],
)
def test_a_page_that_can_be_no_unit_is_refused(site, tmp_path, capsys, case):
    data, page, want = case
    chapter_id = at_junk(site, data)
    code, out = offer(site, tmp_path, capsys, chapter_id, page)
    assert (code, want in out) == (2, True), out
    assert site.rows("SELECT * FROM junk_offer") == [], "a refusal writes nothing"


@budget(load="pool", seconds=30)
def test_an_offer_on_a_strip_series_is_refused_but_a_withdrawal_is_not(site, tmp_path, capsys):
    """A strip has no page units (junk cut cuts it); an offer made before the series was a strip is withdrawn."""
    chapter_id = at_junk(site)
    assert offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE series_conversion SET layout = 'strip'")
    code, out = offer(site, tmp_path, capsys, chapter_id, 4)
    assert (code, "its series is a strip" in out) == (2, True), out
    code, out = offer(site, tmp_path, capsys, chapter_id, 3, "--withdraw")
    assert code == 0, out


@budget(load="pool", seconds=30)
def test_an_offer_made_for_another_download_is_replaced(site, tmp_path, capsys):
    """The scan ignores an offer of another content digest; offering the page again replaces it."""
    chapter_id = at_junk(site)
    assert offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE junk_offer SET content_digest = 'an earlier download'")
    code, out = offer(site, tmp_path, capsys, chapter_id, 3)
    assert code == 0, out
    assert "replaces an offer of the page made for another download" in out, out
    rows = site.rows(
        "SELECT o.content_digest = c.content_digest FROM junk_offer o JOIN chapter c ON c.id = o.chapter_id"
    )
    assert rows == [(True,)], "the offer now holds the chapter's download"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=60)
def test_an_offer_before_validate_is_checked_by_the_scan(site, tmp_path, capsys):
    """A chapter not measured yet: the command cannot check the page; validate measures it and the scan offers it."""
    chapter_id = at_junk(site)
    with closing(db.connect(site.cfg)) as conn:  # as a chapter ready at validate, its pages not measured
        conn.execute("DELETE FROM page WHERE chapter_id = %s", (chapter_id,))
        conn.execute("UPDATE chapter SET stage = 'validate' WHERE id = %s", (chapter_id,))
    code, out = offer(site, tmp_path, capsys, chapter_id, 3)
    assert code == 0, out
    assert "not measured yet: its junk scan checks the page" in out, out
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    (cand,) = open_candidates(site)
    assert (cand["kind"], cand["offered"]) == ("page", True), "the scan offers the page once it is measured"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
def test_an_offered_pick_marks_the_candidate_it_joins_offered(site, tmp_path, capsys):
    """A candidate not offered that an offered page joins becomes offered: no review lists it."""
    chapter_id = at_junk(site)
    assert offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    run_part(site.cfg, process)
    (cand,) = open_candidates(site)
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE junk_candidate SET offered = FALSE")  # as a rule opened it
        ((series_key,),) = conn.execute("SELECT series_key FROM junk_candidate").fetchall()
        unit = cast("candidates.Unit", {})  # join reads no unit
        pick: candidates.Candidate = {
            "kind": "page",
            "key": cand["key"],
            "unit": unit,
            "reason": page_units.OFFERED,
            "offered": True,
        }
        with db.transaction(conn):
            joined = candidates.join(conn, series_key, [pick], "2026-12-07T00:00:00+00:00")
    assert joined == [cand["id"]], "the offered pick joins the candidate"
    assert site.rows("SELECT offered FROM junk_candidate") == [(True,)], "the candidate it joins is marked offered"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=60)
def test_an_offer_before_validate_of_a_page_a_decision_keeps_holds_the_chapter(site, tmp_path, capsys):
    """Not measured, the command cannot see the keep; the scan holds the chapter naming the decision."""
    chapter_id = at_junk(site, pages_cbz(1, credit=True))  # the credit page keeps it waiting
    assert offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    run_part(site.cfg, process)
    (offered,) = [c for c in open_candidates(site) if c["offered"]]
    decide(site, tmp_path, offered["id"], "keep")
    assert offer(site, tmp_path, capsys, chapter_id, 3, "--withdraw")[0] == 0
    with closing(db.connect(site.cfg)) as conn:  # as a chapter ready at validate, its pages not measured
        conn.execute("DELETE FROM page WHERE chapter_id = %s", (chapter_id,))
        conn.execute(
            "UPDATE chapter SET stage = 'validate', status = 'ready', waiting_on = NULL WHERE id = %s", (chapter_id,)
        )
    code, out = offer(site, tmp_path, capsys, chapter_id, 3)
    assert code == 0, out
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    ((status, error),) = site.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human", "a kept offered page holds the chapter: it would pass junk silently"
    assert "page 3: kept: decision" in error, error
    assert f"junk offer {chapter_id} PAGE --withdraw" in error, error


@budget(load="pool", seconds=30)
def test_an_offer_needs_a_content_digest_but_a_withdrawal_does_not(site, tmp_path, capsys):
    """A rebuild's offer is recorded before discover: it can be withdrawn at once."""
    chapter_id = at_junk(site)
    assert offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    with closing(db.connect(site.cfg)) as conn:  # as a rebuild chapter before discover
        conn.execute("UPDATE chapter SET stage = 'discover', content_digest = NULL WHERE id = %s", (chapter_id,))
    code, out = offer(site, tmp_path, capsys, chapter_id, 4)
    assert (code, "has no content digest yet" in out) == (2, True), out
    code, out = offer(site, tmp_path, capsys, chapter_id, 3, "--withdraw")
    assert code == 0, out
    assert site.rows("SELECT * FROM junk_offer") == [], "the offer is withdrawn"


def edit(site, chapter_id):
    ((text,),) = site.rows("SELECT edit FROM chapter_edit WHERE chapter_id = %s", chapter_id)
    return json.loads(text)


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=30)
def test_an_offered_image_of_a_stitched_chapter_is_a_candidate_and_junk_drops_it(site, tmp_path, capsys):
    """A stitched chapter's image is a page for an offer: a page candidate; junk drops it, the chapter still split."""
    chapter_id = at_junk(site, stitched_cbz(1))
    code, out = offer(site, tmp_path, capsys, chapter_id, 0)
    assert code == 0, out
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the chapter waits on the offered image"
    (cand,) = open_candidates(site)
    assert (cand["kind"], cand["offered"], cand["reason"]) == ("page", True, page_units.OFFERED), (
        "the offered image is an offered page candidate"
    )
    decide(site, tmp_path, cand["id"], "junk")
    run_part(site.cfg, process)
    got = edit(site, chapter_id)
    assert (got["split"], got["split_pages"], got["drop_pages"]) == (True, None, [0]), "the image is dropped"


@pytest.mark.skip(reason="ported in Phase 5")
@budget(load="pool", seconds=60)
def test_an_offered_image_a_decision_keeps_holds_a_stitched_chapter(site, tmp_path, capsys):
    """Kept, an offered image would pass junk silently: the scan holds the chapter naming the decision."""
    first = at_junk(site, stitched_cbz(1))
    assert offer(site, tmp_path, capsys, first, 0)[0] == 0
    run_part(site.cfg, process)
    (cand,) = open_candidates(site)
    decide(site, tmp_path, cand["id"], "keep")
    site.download("Alpha", 3, stitched_cbz(1))  # the same images: its image 0 is the kept one
    run_part(site.cfg, intake)
    ((second,),) = site.rows("SELECT id FROM chapter WHERE id <> %s", first)
    with closing(db.connect(site.cfg)) as conn:  # an offer made before validate: the command did not check it
        conn.execute(
            "INSERT INTO junk_offer (chapter_id, page, content_digest, offered_at) "
            "SELECT id, 0, content_digest, '2026-12-07T00:00:00+00:00' FROM chapter WHERE id = %s",
            (second,),
        )
    run_part(site.cfg, process)
    ((status, error),) = site.rows("SELECT status, last_error FROM chapter WHERE id = %s", second)
    assert status == "needs_human", "a kept offered image holds the chapter"
    assert "page 0: kept: decision" in error, error
