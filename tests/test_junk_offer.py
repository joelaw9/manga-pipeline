"""`junk offer CHAPTER PAGE [START:END]` end to end (`offer` + `question` tables)."""

import io
import json
import zipfile
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import cli, config, db, intake, process
from manga_pipeline.junk import decision_store, ocr, propose, question_store, scan_store
from manga_pipeline.junk import offer as offer_mod

from tests.builders import add_series, config_file, one, run_part
from tests.test_junk_stage import Site
from tests.timing import budget
from tests.world import credit_page


def pages_cbz(seed, *, credit=False, cover=False, white=None):
    """Return 8 noise pages of 1 size (no rule offers any), then the credit page when `credit`.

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
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    return Site(tmp_path, monkeypatch)


def at_junk(site, data=None):
    """Download chapter 2 of Alpha (8 plain pages by default) and run intake: the chapter is ready at junk."""
    site.download("Alpha", 2, data or pages_cbz(1))
    run_part(site.cfg, intake)
    ((chapter_id,),) = site.rows("SELECT id FROM chapter")
    assert site.chapters() == [("junk", "ready", None)], "intake leaves the chapter ready at junk"
    return chapter_id


def run_offer(site, tmp_path, capsys, *argv):
    """Run `junk offer ARGV`; return its exit code and combined output."""
    code = cli.main(["--config", str(config_file(tmp_path, site.cfg)), "junk", "offer", *map(str, argv)])
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def open_questions(site) -> list[question_store.QuestionRow]:
    with closing(db.connect(site.cfg)) as conn:
        ids = [
            int(r[0]) for r in conn.execute("SELECT id FROM question WHERE closed_at IS NULL ORDER BY id").fetchall()
        ]
        return question_store.open_by_ids(conn, ids)


def decide_question(site, q: question_store.QuestionRow, nature: str, *, decided_at: str | None = None) -> int:
    """Write a decision directly via `decision_store.upsert` (no `junk decide` run)."""
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        at = decided_at or db.now(conn)
        act_id = decision_store.new_act(conn, "test", at)
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=q.series_key,
                nature=nature,
                determiner="human",
                decided_at=at,
                keys=(decision_store.KeySpec(q.key_kind, q.key_value),),
                found_by=q.meta.found_by,
                command=f"question {q.id}",
            ),
            act_id=act_id,
        )
        assert res.decision_id is not None
        return res.decision_id


def edit_ops(site, chapter_id: int) -> list[dict[str, object]]:
    with closing(db.connect(site.cfg)) as conn:
        doc = json.loads(
            one(conn, "SELECT document FROM dossier WHERE chapter_id = %s ORDER BY id DESC LIMIT 1", (chapter_id,))
        )
    return doc["edit"]["ops"]


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("page", [3, 7], ids=["middle-page", "edge-page"])
def test_an_offered_page_opens_an_offered_question_and_junk_drops_it(site, tmp_path, capsys, page):
    """The scan opens the offered page as an `offered=True` question; deciding it `junk` drops that page."""
    chapter_id = at_junk(site)
    code, out = run_offer(site, tmp_path, capsys, chapter_id, page)
    assert code == 0, out
    assert "its junk scan evaluates the offered page" in out, out
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the chapter waits on the offered page"
    (q,) = open_questions(site)
    assert (q.meta.unit_kind, q.offered, q.unsure) == ("leaf", True, False)
    assert propose.REASON_OFFERED in q.reasons
    decide_question(site, q, "junk")
    run_part(site.cfg, process)
    assert site.chapters()[0][0] != "junk"
    assert any(op["op"] == "remove_page" and op["page"] == page for op in edit_ops(site, chapter_id))


@budget(load="pool", seconds=30)
def test_an_offer_on_a_scanned_chapter_waiting_on_a_question_scans_it_again(site, tmp_path, capsys):
    """Offering deletes `scan`: process scans again and waits on both the credit page and the offered page."""
    chapter_id = at_junk(site, pages_cbz(1, credit=True))
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the credit page holds the chapter"
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3)
    assert code == 0, out
    assert "process scans it again" in out, out
    assert site.rows("SELECT 1 FROM scan") == [], "the offer deletes the chapter's scan"
    run_part(site.cfg, process)
    flags = sorted((q.offered, q.meta.unit_kind) for q in open_questions(site))
    assert len(flags) == 2, "it waits on the credit page and the offered page"
    assert flags[1] == (True, "leaf"), "the offered page is an offered leaf question"


@budget(load="pool", seconds=30)
def test_a_dry_run_checks_and_writes_nothing(site, tmp_path, capsys):
    chapter_id = at_junk(site, pages_cbz(1, credit=True))
    run_part(site.cfg, process)
    scans = site.rows("SELECT scanned_at FROM scan")
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3, "--dry-run")
    assert code == 0, out
    assert "dry run: nothing written" in out, out
    assert site.rows("SELECT * FROM offer") == [], "a dry run records no offer"
    assert site.rows("SELECT scanned_at FROM scan") == scans, "a dry run deletes no scan"


@budget(load="pool", seconds=30)
@pytest.mark.parametrize(
    ("page", "want"),
    [(8, "out of range (0..7)"), (99, "out of range (0..7)"), (-1, "pages count from 0")],
    ids=["one-past", "far-past", "negative"],
)
def test_a_page_out_of_range_is_refused(site, tmp_path, capsys, page, want):
    chapter_id = at_junk(site)
    code, out = run_offer(site, tmp_path, capsys, chapter_id, page)
    assert code == 2, out
    assert want in out, out
    assert site.rows("SELECT * FROM offer") == [], "a refusal writes nothing"


@budget(load="pool", seconds=30)
def test_duplicate_and_overlap_offer_rules_and_withdraw(site, tmp_path, capsys):
    """Exact duplicate and row-under-whole-page are refused; whole-page replaces row offers; withdraw removes."""
    chapter_id = at_junk(site)
    assert run_offer(site, tmp_path, capsys, chapter_id, 3, "10:80")[0] == 0
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3, "10:80")
    assert (code, "offered already" in out) == (2, True), out
    # Whole-page offer replaces existing row offer on the same page.
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3)
    assert (code, "replaces 1 row offer" in out) == (0, True), out
    assert site.rows("SELECT region FROM offer WHERE page = 3") == [('{"kind": "page"}',)]
    # Row offer while whole page is already offered is refused.
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3, "10:80")
    assert (code, "already offered whole" in out) == (2, True), out
    # Withdrawing non-offered page is refused.
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 4, "--withdraw")
    assert (code, "is not offered" in out) == (2, True), out
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3, "--withdraw")
    assert code == 0, out
    assert site.rows("SELECT * FROM offer") == [], "the withdrawal deletes the offer"


@budget(load="pool", seconds=30)
def test_a_chapter_past_junk_or_claimed_at_junk_or_unknown_is_refused(site, tmp_path, capsys):
    chapter_id = at_junk(site)
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE chapter SET status = 'claimed', claimed_by = 'process@Luna' WHERE id = %s", (chapter_id,))
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3)
    assert (code, "claimed at junk" in out) == (2, True), out
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE chapter SET status = 'ready', claimed_by = NULL WHERE id = %s", (chapter_id,))
    run_part(site.cfg, process)
    (stage,) = site.rows("SELECT stage FROM chapter")
    assert stage[0] != "junk", "a plain chapter leaves junk in 1 process run"
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3)
    assert (code, "past junk" in out) == (2, True), out
    code, out = run_offer(site, tmp_path, capsys, chapter_id + 100, 3)
    assert (code, f"no chapter {chapter_id + 100}" in out) == (2, True), out


@budget(load="pool", seconds=30)
def test_d18_offer_on_stored_content_decision_opens_unsure_question_and_preserves_scan(site, tmp_path, capsys):
    """Offer accepted when `content` predates it; scan opens `offered=True, unsure=True` question + needs_human."""
    chapter_id = at_junk(site)
    assert run_offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    run_part(site.cfg, process)
    (q_first,) = open_questions(site)
    # Record a content decision BEFORE the new offer.
    decide_question(site, q_first, "content", decided_at="2020-01-01T00:00:00+00:00")
    assert run_offer(site, tmp_path, capsys, chapter_id, 3, "--withdraw")[0] == 0
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3)
    assert code == 0, out
    assert "its junk scan evaluates the offered page" in out, out
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "needs_human", None)], "D18 conflict holds the chapter needs_human"
    with closing(db.connect(site.cfg)) as conn:
        scan_row = scan_store.load_scan(conn, chapter_id)
        assert scan_row is not None, "scan preserved on D18 needs_human"
        assert scan_row.questions, "scan.questions preserved on D18 needs_human"
        q = question_store.open_by_ids(conn, scan_row.questions)[0]
        assert (q.offered, q.unsure, q.closed_at) == (True, True, None)
        latest = offer_mod.chapter_offers(conn, chapter_id, scan_row.content_digest)[0].offered_at
        assert question_store.is_open(
            q,
            decision_store.Decisions(conn, q.series_key),
            offer_state=question_store.ActiveOfferState(latest),
        )


@budget(load="pool", seconds=30)
def test_an_offer_the_scan_cannot_apply_holds_the_chapter_until_withdrawn(site, tmp_path, capsys):
    """An offer made before validate of a page the download lacks holds the chapter needs_human until withdrawn."""
    chapter_id = at_junk(site)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        offer_mod.write_page_offer(
            conn,
            chapter_id,
            one(conn, "SELECT content_digest FROM chapter WHERE id = %s", (chapter_id,)),
            20,
            offer_mod.OfferRegion("page"),
        )
    run_part(site.cfg, process)
    ((status, error),) = site.rows("SELECT status, last_error FROM chapter")
    assert status == "needs_human", "an offer the scan cannot apply holds the chapter"
    assert "page 20:" in error, error
    assert "--withdraw" in error, error
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 20, "--withdraw")
    assert code == 0, out
    assert cli.main(["--config", str(config_file(tmp_path, site.cfg)), "retry", str(chapter_id)]) == 0
    run_part(site.cfg, process)
    (stage,) = site.rows("SELECT stage FROM chapter")
    assert stage[0] != "junk", "withdrawn and retried, the chapter leaves junk"


@budget(load="pool", seconds=30)
@pytest.mark.parametrize(
    "case",
    [(pages_cbz(1, cover=True), 0, "is a cover page"), (pages_cbz(1, white=3), 3, "measured as blank")],
    ids=["cover-page", "uniform-page"],
)
def test_a_page_that_can_be_no_unit_is_refused(site, tmp_path, capsys, case):
    data, page, want = case
    chapter_id = at_junk(site, data)
    code, out = run_offer(site, tmp_path, capsys, chapter_id, page)
    assert (code, want in out) == (2, True), out
    assert site.rows("SELECT * FROM offer") == [], "a refusal writes nothing"


@budget(load="pool", seconds=30)
def test_an_offer_on_a_strip_series_is_accepted_with_whole_page_or_row_range(site, tmp_path, capsys):
    """`junk offer` accepts both whole-page and `START:END` row-range offers on strip chapters."""
    chapter_id = at_junk(site)
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE series_conversion SET layout = 'strip'")
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3, "10:120")
    assert code == 0, out
    assert site.rows("SELECT page, region FROM offer") == [(3, '{"kind": "rows", "start": 10, "end": 120}')]
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3, "10:120", "--withdraw")
    assert code == 0, out
    assert site.rows("SELECT * FROM offer") == []


@budget(load="pool", seconds=30)
def test_an_offer_made_for_another_download_is_replaced(site, tmp_path, capsys):
    """The scan ignores an offer of another content digest; offering the page again replaces it."""
    chapter_id = at_junk(site)
    assert run_offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE offer SET content_digest = 'an earlier download'")
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3)
    assert code == 0, out
    assert "replaces 1 offer(s) made for another download" in out, out
    rows = site.rows("SELECT o.content_digest = c.content_digest FROM offer o JOIN chapter c ON c.id = o.chapter_id")
    assert rows == [(True,)], "the offer now holds the chapter's download"


@budget(load="pool", seconds=60)
def test_an_offer_before_validate_is_checked_by_the_scan(site, tmp_path, capsys):
    """A chapter not measured yet: validate measures it and the scan opens the offered question."""
    chapter_id = at_junk(site)
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("DELETE FROM page WHERE chapter_id = %s", (chapter_id,))
        conn.execute("UPDATE chapter SET stage = 'validate' WHERE id = %s", (chapter_id,))
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3)
    assert code == 0, out
    assert "not measured yet: its junk scan checks the page" in out, out
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    (q,) = open_questions(site)
    assert (q.meta.unit_kind, q.offered) == ("leaf", True), "the scan opens the page once measured"


@budget(load="pool", seconds=30)
def test_an_offered_question_join_marks_existing_open_question_offered(site, tmp_path, capsys):
    """Joining an open non-offered question with an offered draft sets `offered = True`."""
    chapter_id = at_junk(site)
    assert run_offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    run_part(site.cfg, process)
    (q,) = open_questions(site)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE question SET offered = FALSE WHERE id = %s", (q.id,))
        draft = question_store.QuestionDraft(
            series_key=q.series_key,
            key_kind=q.key_kind,
            key_value=q.key_value,
            reasons=(propose.REASON_OFFERED,),
            folder="q-ignored",
            meta=q.meta,
            offered=True,
        )
        joined, is_new = question_store.open_or_join(conn, draft, db.now(conn))
    assert (is_new, joined.id, joined.offered) == (False, q.id, True)


@budget(load="pool", seconds=30)
def test_an_offer_needs_a_content_digest_but_a_withdrawal_does_not(site, tmp_path, capsys):
    """A rebuild's offer is recorded before discover: it can be withdrawn at once."""
    chapter_id = at_junk(site)
    assert run_offer(site, tmp_path, capsys, chapter_id, 3)[0] == 0
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE chapter SET stage = 'discover', content_digest = NULL WHERE id = %s", (chapter_id,))
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 4)
    assert (code, "has no content digest yet" in out) == (2, True), out
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3, "--withdraw")
    assert code == 0, out
    assert site.rows("SELECT * FROM offer") == [], "the offer is withdrawn"


@budget(load="pool", seconds=30)
def test_an_offered_image_of_a_stitched_chapter_opens_a_question_and_junk_drops_it(site, tmp_path, capsys):
    """A stitched chapter's offered image opens a question; deciding it `junk` removes it via `edit.ops`."""
    chapter_id = at_junk(site, stitched_cbz(1))
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 0)
    assert code == 0, out
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the chapter waits on the offered image"
    (q,) = open_questions(site)
    assert (q.offered, propose.REASON_OFFERED in q.reasons) == (True, True)
    decide_question(site, q, "junk")
    run_part(site.cfg, process)
    assert site.chapters()[0][0] != "junk"
    assert any(op["op"] == "remove_page" and op["page"] == 0 for op in edit_ops(site, chapter_id))


@budget(load="pool", seconds=60)
def test_an_offered_image_with_prior_content_decision_holds_stitched_chapter_d18(site, tmp_path, capsys):
    """On a stitched chapter, a prior `content` decision causes `offered=True, unsure=True` question + needs_human."""
    first = at_junk(site, stitched_cbz(1))
    assert run_offer(site, tmp_path, capsys, first, 0)[0] == 0
    run_part(site.cfg, process)
    (q,) = open_questions(site)
    decide_question(site, q, "content", decided_at="2020-01-01T00:00:00+00:00")
    site.download("Alpha", 3, stitched_cbz(1))
    run_part(site.cfg, intake)
    ((second,),) = site.rows("SELECT id FROM chapter WHERE id <> %s", first)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        offer_mod.write_page_offer(
            conn,
            second,
            one(conn, "SELECT content_digest FROM chapter WHERE id = %s", (second,)),
            0,
            offer_mod.OfferRegion("page"),
        )
    run_part(site.cfg, process)
    ((status, error),) = site.rows("SELECT status, last_error FROM chapter WHERE id = %s", second)
    assert status == "needs_human", "D18 holds the stitched chapter"
    assert "D18" in error, error
    with closing(db.connect(site.cfg)) as conn:
        scan_row = scan_store.load_scan(conn, second)
        assert scan_row is not None, "scan preserved on D18"
        assert scan_row.questions, "scan.questions preserved on D18"


@budget(load="pool", seconds=30)
def test_row_range_offer_runs_end_to_end_and_removes_rows(site, tmp_path, capsys):
    """`junk offer CHAPTER PAGE START:END` opens a block question; deciding it junk removes those rows."""
    chapter_id = at_junk(site)
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3, "10:100")
    assert code == 0, out
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "waiting", "junk_decision")]
    (q,) = open_questions(site)
    assert (q.meta.unit_kind, q.offered) == ("block", True)
    q_dir = question_store.folder(site.cfg, q.folder)
    assert (q_dir / "unit.png").is_file()
    assert (q_dir / "context.png").is_file()
    decide_question(site, q, "junk")
    run_part(site.cfg, process)
    assert site.chapters()[0][0] != "junk"
    assert any(op["op"] == "remove_rows" and op["page"] == 3 for op in edit_ops(site, chapter_id))


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("rng_str", ["100:250", "200:300"], ids=["partially-past", "wholly-past"])
def test_pre_validate_out_of_height_row_offer_holds_needs_human(site, tmp_path, capsys, rng_str):
    """An unmeasured `START:END` exceeding page height holds `needs_human` without crashing."""
    chapter_id = at_junk(site)
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("DELETE FROM page WHERE chapter_id = %s", (chapter_id,))
        conn.execute("UPDATE chapter SET stage = 'validate' WHERE id = %s", (chapter_id,))
    code, out = run_offer(site, tmp_path, capsys, chapter_id, 3, rng_str)
    assert code == 0, out
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    ((status, error),) = site.rows("SELECT status, last_error FROM chapter WHERE id = %s", chapter_id)
    assert status == "needs_human"
    assert f"rows {rng_str} exceed height" in error
    assert "--withdraw" in error


def _seed_offer_files(site):
    lib_dir = config.abs_path(site.cfg["paths"]["library"]) / "Alpha"
    ret_dir = config.abs_path(site.cfg["paths"]["retention"]) / "src" / "Alpha"
    lib_dir.mkdir(parents=True, exist_ok=True)
    ret_dir.mkdir(parents=True, exist_ok=True)
    raw = pages_cbz(7)
    f_orig_path, ret_path, f_no_orig_path, f_lib_path = (
        lib_dir / "Ch.1.cbz",
        ret_dir / "Ch.1.cbz",
        lib_dir / "Ch.2.cbz",
        lib_dir / "Ch.3.cbz",
    )
    for path in (f_orig_path, ret_path, f_no_orig_path, f_lib_path):
        path.write_bytes(raw)
    with closing(db.connect(site.cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute(
                "UPDATE series SET folder = 'library/Alpha', rules_key = 'alpha', comicinfo_series = 'Alpha'"
                " WHERE id = %s",
                (sid,),
            )
            pf_orig = int(
                one(
                    conn,
                    "INSERT INTO published_file (series_id, library_path, identity, state, origin, original,"
                    " source_name) VALUES (%s, %s, %s, 'confirmed', 'pipeline', %s, 'Ch.1') RETURNING id",
                    (
                        sid,
                        config.to_stored(site.cfg, f_orig_path),
                        json.dumps(["", None, "", "1", ""]),
                        config.to_stored(site.cfg, ret_path),
                    ),
                )
            )
            pf_no_orig = int(
                one(
                    conn,
                    "INSERT INTO published_file (series_id, library_path, identity, state, origin)"
                    " VALUES (%s, %s, %s, 'confirmed', 'pipeline') RETURNING id",
                    (sid, config.to_stored(site.cfg, f_no_orig_path), json.dumps(["", None, "", "2", ""])),
                )
            )
            pf_lib = int(
                one(
                    conn,
                    "INSERT INTO published_file (series_id, library_path, identity, state, origin)"
                    " VALUES (%s, %s, %s, 'confirmed', 'library') RETURNING id",
                    (sid, config.to_stored(site.cfg, f_lib_path), json.dumps(["", None, "", "3", ""])),
                )
            )
    return pf_orig, pf_no_orig, pf_lib


@budget(load="pool", seconds=30)
def test_offer_file_refuses_original_queues_rework_attaches_and_withdraws(site, tmp_path, capsys):
    """`junk offer --file` refuses files with originals, queues 1-tx rework+offer otherwise, and attaches."""
    pf_orig, pf_no_orig, pf_lib = _seed_offer_files(site)
    # Retained original -> refused with rebuild --offer hint
    code, out = run_offer(site, tmp_path, capsys, "--file", pf_orig, 3)
    assert code == 2
    assert f"rewrite rebuild {pf_orig} --offer 3" in out
    # No original -> queues rework chapter + offer in 1 transaction
    code, out = run_offer(site, tmp_path, capsys, "--file", pf_no_orig, 3, "--dry-run")
    assert code == 0
    assert "dry run" in out
    assert site.rows("SELECT count(*) FROM chapter")[0][0] == 0
    code, out = run_offer(site, tmp_path, capsys, "--file", pf_no_orig, 3)
    assert code == 0
    assert "rework chapter" in out
    ((ch_id,),) = site.rows("SELECT id FROM chapter WHERE published_file_id = %s", pf_no_orig)
    assert site.rows("SELECT chapter_id, published_file_id, page FROM offer") == [(ch_id, None, 3)]
    # Attach another page to the open rework chapter
    code, out = run_offer(site, tmp_path, capsys, "--file", pf_no_orig, 4)
    assert code == 0
    assert f"chapter {ch_id}: page 4" in out
    # Withdraw page 4 via --file
    code, out = run_offer(site, tmp_path, capsys, "--file", pf_no_orig, 4, "--withdraw")
    assert code == 0
    assert "withdrawn" in out
    assert site.rows("SELECT page FROM offer WHERE chapter_id = %s", ch_id) == [(3,)]
    # Row-range offer can be withdrawn with bare `--file ID PAGE --withdraw`
    code, out = run_offer(site, tmp_path, capsys, "--file", pf_no_orig, 5, "10:40")
    assert code == 0
    code, out = run_offer(site, tmp_path, capsys, "--file", pf_no_orig, 5, "--withdraw")
    assert code == 0
    assert "withdrawn" in out
    # Pipeline file with on-disk original but source_name IS NULL is NOT refused as retained original
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE published_file SET source_name = NULL WHERE id = %s", (pf_orig,))
    code, out = run_offer(site, tmp_path, capsys, "--file", pf_orig, 2)
    assert code == 0
    assert "rework chapter" in out
    # Origin='library' file refused on non-withdraw
    code, out = run_offer(site, tmp_path, capsys, "--file", pf_lib, 2)
    assert code == 2
    assert "adopted" in out


@budget(load="db")
def test_offer_dry_run_uses_snapshot_on_rw_connection_and_rescan_requires_transaction(site, monkeypatch):
    """offer/withdraw dry_run uses repeatable-read read-only snapshot on rw conn; rescan requires a transaction."""
    chapter_id = at_junk(site)
    seen_tx: list[tuple[str, str]] = []
    real_lookup = offer_mod.chapter_for_offer

    def record_tx(conn, cid, *, withdraw=False):
        iso = str(db.one_row(conn, "SHOW transaction_isolation")[0])
        ro = str(db.one_row(conn, "SHOW transaction_read_only")[0])
        seen_tx.append((iso, ro))
        return real_lookup(conn, cid, withdraw=withdraw)

    monkeypatch.setattr(offer_mod, "chapter_for_offer", record_tx)
    with closing(db.connect(site.cfg)) as conn:
        lines = offer_mod.offer(conn, chapter_id, 2, offer_mod.OfferOptions(dry_run=True))
        assert any("dry run" in line for line in lines)
        assert site.rows("SELECT count(*) FROM offer WHERE chapter_id = %s", chapter_id) == [(0,)]
        offer_mod.offer(conn, chapter_id, 2)
        wlines = offer_mod.withdraw(conn, chapter_id, 2, dry_run=True)
        assert any("dry run" in line for line in wlines)
        assert site.rows("SELECT count(*) FROM offer WHERE chapter_id = %s", chapter_id) == [(1,)]
        with pytest.raises(RuntimeError, match="rescan runs inside the caller's transaction"):
            offer_mod.rescan(conn, chapter_id)
    assert seen_tx == [
        ("repeatable read", "on"),
        ("read committed", "off"),
        ("repeatable read", "on"),
    ]
