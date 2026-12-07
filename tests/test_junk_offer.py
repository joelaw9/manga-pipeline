"""`junk offer CHAPTER PAGE` end to end (SPEC "Junk decisions", Units, Candidates, Review and Decision commands)."""

import io
import json
import zipfile
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import cli, db, intake, process
from manga_pipeline.junk import page_units, review

from tests.builders import config_file, run_part
from tests.test_junk_stage import Site, open_candidates
from tests.timing import budget
from tests.world import credit_page


def pages_cbz(seed, *, credit=False):
    """Return 8 noise pages of 1 size (no rule offers any), then the credit page when `credit` (a size candidate)."""
    rng = np.random.default_rng(seed)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for n in range(1, 9):
            buf = io.BytesIO()
            Image.fromarray(rng.integers(0, 255, (142, 100, 3), dtype=np.uint8)).save(buf, "PNG")
            z.writestr(f"{n:03}.png", buf.getvalue())
        if credit:
            z.writestr("009.png", credit_page())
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
    [(8, "out of range (0..7)"), (99, "out of range (0..7)")],
    ids=["one-past", "far-past"],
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
