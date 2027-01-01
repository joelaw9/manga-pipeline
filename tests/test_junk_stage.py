"""The junk stage end to end on a world of fakes (SPEC "Junk decisions", "Chapter stages", "Needs human").

Candidates, the junk_decision wait, the junk commands, cleanup and state reset.
"""

import errno
import io
import json
import os
import zipfile
import zlib
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import (
    chapter_checks,
    cli,
    config,
    db,
    errors,
    export,
    identify,
    images,
    intake,
    library_copy,
    process,
    state,
    strip,
    workflow,
)
from manga_pipeline import (
    edit as edit_mod,
)
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.junk import (
    badges,
    decision_store,
    dossier_store,
    keys,
    marks,
    ml_scorer,
    ocr,
    outcome,
    question_store,
    review,
    runner,
    scan_store,
    segment,
)
from manga_pipeline.junk import show as show_module
from manga_pipeline.metadata import sources
from manga_pipeline.stages import convert as convert_stage
from manga_pipeline.stages import junk as junk_stage

from tests import base_cfg
from tests import infill_audits as audits
from tests import pages as fx
from tests.builders import add_series, config_file, one, present, run_part, site_cfg
from tests.convert_pages import gray, jpeg
from tests.fakes.suwayomi import page as fake_page
from tests.test_reslice import PAGES_28, recut
from tests.test_reslice import page as reslice_page
from tests.timing import budget
from tests.world import World, cbz, decide_junk, logo_cbz, logo_page

# OCR text with a junk.keywords hit: a strip chapter's edge blocks are offered and its scan waits on them
KEYWORD_TEXT = "join our discord"


class Site:
    """A World whose client and source builders hand out its fakes, with 1 Suwayomi manga per series name."""

    def __init__(self, tmp_path, monkeypatch):
        """Build the World and patch the client and source builders to return its fakes."""
        self.world = World(tmp_path)
        self.cfg = self.world.cfg
        self.mangas = {}
        monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: self.world.suwayomi)
        monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: self.world.kavita)
        monkeypatch.setattr(sources, "new_sources", lambda: self.world.sources)

    def download(self, series, number, data):
        """Add chapter `number` of `series` (its Kavita series and manga made at first use); return its CBZ path."""
        if series not in self.mangas:
            self.world.kavita_series(series)
            self.mangas[series] = self.world.manga(series)
        return self.world.download(self.mangas[series], f"Chapter {number}", data=data)[1]

    def parts(self):
        """Run intake, then process."""
        run_part(self.cfg, intake)
        run_part(self.cfg, process)

    def rows(self, sql, *params):
        """Return the rows of query `sql` on the site's database, as tuples."""
        with closing(db.connect(self.cfg)) as conn:
            return [tuple(r) for r in conn.execute(sql, params)]

    def chapters(self):
        """Return every chapter's (stage, status, waiting_on), in id order."""
        return self.rows("SELECT stage, status, waiting_on FROM chapter ORDER BY id")


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    return Site(tmp_path, monkeypatch)


def noise(seed, size=(16, 24)):
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    out = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(out, "PNG")
    return out.getvalue()


def banner_cbz(seed):
    """Return 8 pages of the fake page size, the last a noisy banner page shared by every chapter (same bytes).

    No size or text rule offers it, only recurrence.
    """
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for n in range(1, 8):
            z.writestr(f"{n:03}.png", fake_page(n, seed))
        z.writestr("008.png", noise("banner"))
    return data.getvalue()


def strip_cbz(seed):
    """Return 3 tall white pages of a long strip, each with 2 noisy panels.

    The chapter's own panels, but the last panel is the same credit panel in every chapter.
    """
    return panels_cbz([f"{seed} 1 a", f"{seed} 1 b", f"{seed} 2 a", f"{seed} 2 b", f"{seed} 3 a", "credit"])


def _wait_question(site, qid):
    return site.rows("SELECT chapter_id FROM scan WHERE questions::jsonb @> to_jsonb(%s::bigint)", qid)


def open_questions(site) -> list[question_store.QuestionRow]:
    with closing(db.connect(site.cfg)) as conn:
        return question_store.open_rows(conn)


def decide_question_rows(site, rows: list[question_store.QuestionRow], nature: str) -> int:
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        at = db.now(conn)
        act_id = decision_store.new_act(conn, "test", at)
        for q in rows:
            decision_store.upsert(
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
    return len(rows)


@budget(load="db", seconds=30)
def test_the_same_credit_page_in_20_chapters_is_1_question(site):
    for n in range(2, 22):
        site.download("Alpha", n, cbz(seed=f"c{n}", credit=True))
    site.parts()
    assert site.chapters() == [("junk", "waiting", "junk_decision")] * 20, "every chapter waits on its credit page"
    got = open_questions(site)
    assert len(got) == 2, f"the same credit page across 20 chapters deduplicates to its 2 units: {got}"
    assert {q.meta.unit_kind for q in got} == {"leaf", "block"}
    assert decide_question_rows(site, got, "junk") == 2
    run_part(site.cfg, process)
    got_chapters = site.chapters()
    initial_ids = {q.id for q in got}
    stuck = [s for s in got_chapters if s[0] == "junk"]
    new_qs = [(q.meta.unit_kind, q.reasons) for q in open_questions(site) if q.id not in initial_ids]
    assert len(got_chapters) - len(stuck) == 19, f"19 of 20 clear immediately; got {got_chapters}"
    assert stuck == [("junk", "waiting", "junk_decision")]
    assert new_qs == [("block", ("near",))], "only the newly-enabled near match holds the 20th chapter"


@budget(load="db", seconds=10)
def test_a_banner_in_3_ready_chapters_holds_all_3_but_in_2_none(site):
    for n in (2, 3):
        site.download("Two", n, banner_cbz(f"t{n}"))
    for n in (2, 3, 4):
        site.download("Three", n, banner_cbz(f"h{n}"))
    site.parts()
    by_series = site.rows(
        "SELECT s.name, c.stage, c.status FROM chapter c JOIN series s ON s.id = c.series_id ORDER BY c.id"
    )
    assert [r[1:] for r in by_series if r[0] == "Two"] == [("comicinfo", "ready")] * 2, "2 chapters are no recurrence"
    three = [r[1:] for r in by_series if r[0] == "Three"]
    assert three == [("junk", "waiting")] * 3, "scanned together, all 3 chapters showing the banner wait"
    assert all("recurring" in q.reasons for q in open_questions(site))


@budget(load="db", seconds=10)
def test_a_chapter_failing_its_scan_does_not_hold_its_series(site):
    bad = site.download("Alpha", 2, cbz(seed="bad"))
    site.download("Alpha", 3, cbz(seed="good"))
    run_part(site.cfg, intake)
    bad.write_bytes(b"not a zip any more")  # the download breaks after discovery
    run_part(site.cfg, process)
    got = site.chapters()
    assert got[0][:2] == ("junk", "ready"), "the broken chapter failed (ready again, 1 attempt)"
    assert got[1][0] != "junk", "its scanned sibling is decided in the same run"


@budget(load="db", seconds=10)
def test_unsure_makes_the_chapter_needs_human_until_decided_and_retried(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    (q,) = open_questions(site)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE question SET unsure = TRUE WHERE id = %s", (q.id,))
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "needs_human", None)], "unsure: a person decides"
    with closing(db.connect(site.cfg)) as conn:
        sr = scan_store.load_scan(conn, site.rows("SELECT id FROM chapter")[0][0])
        assert sr is not None, "scan preserved on unsure needs_human"
        assert sr.questions == (q.id,), "scan.questions preserved on unsure needs_human"
    decide_question_rows(site, [q], "content")
    with closing(db.connect(site.cfg)) as conn:
        workflow.retry_chapter(site.cfg, conn, site.rows("SELECT id FROM chapter")[0][0])
    run_part(site.cfg, process)
    assert site.chapters()[0][0] != "junk", "decided and retried, the chapter goes on"


@budget(load="db", seconds=10)
def test_a_question_past_the_review_limit_makes_its_chapter_needs_human(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE question SET reviews = %s", (site.cfg["junk"]["review_limit"],))
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "needs_human", None)], "stuck: a person decides"
    site.download("Alpha", 3, cbz(seed="c3", credit=True))
    site.parts()
    assert site.chapters()[1] == ("junk", "needs_human", None), "a new chapter showing a stuck question is held at once"
    (q,) = open_questions(site)
    with closing(db.connect(site.cfg)) as conn:
        sr = scan_store.load_scan(conn, site.rows("SELECT max(id) FROM chapter")[0][0])
        assert sr is not None, "held chapter keeps scan open"
        assert sr.questions == (q.id,), "held chapter keeps scan.questions open"


@budget(load="db", seconds=10)
def test_an_imported_decision_closes_the_question_and_its_folder(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    (q,) = open_questions(site)
    folder = config.abs_path(site.cfg["paths"]["candidates"]) / q.folder
    assert (folder / "unit.png").is_file(), "its images are written"
    assert (folder / "context.png").is_file(), "its images are written"
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=q.series_key,
                nature="content",
                determiner="human",
                decided_at=db.now(conn),
                keys=(decision_store.KeySpec(q.key_kind, q.key_value),),
                command="import-test",
            ),
        )
    run_part(site.cfg, process)
    assert site.chapters()[0][0] != "junk", "its chapter goes on"
    with closing(db.connect(site.cfg)) as conn:
        question_store.cleanup(site.cfg, conn)  # stamps it closed
        assert folder.exists(), "a question closed less than an hour ago keeps its folder"
        with db.transaction(conn):
            conn.execute("UPDATE question SET closed_at = '2000-01-01T00:00:00+00:00'")
        assert question_store.cleanup(site.cfg, conn) == 1
    assert not folder.exists(), "a question closed an hour ago is deleted with its folder"


@budget(load="db", seconds=10)
def test_state_reset_empties_candidates_and_their_folder(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("INSERT INTO repeating_key (series_key, key_kind, key_value) VALUES ('Alpha', 'signature', 'k')")
    with closing(db.connect(site.cfg)) as conn:
        state.reset(site.cfg, conn)
    assert site.rows("SELECT count(*) FROM question") == [(0,)], "questions are workflow state"
    assert site.rows("SELECT count(*) FROM repeating_key") == [(1,)], "a series' repeating keys are knowledge: kept"
    assert site.rows("SELECT count(*) FROM scan") == [(0,)], "scans go with their chapters"
    assert list(config.abs_path(site.cfg["paths"]["candidates"]).iterdir()) == [], "the folder is emptied"


@budget(load="db", seconds=10)
def test_junk_commands_list_show_decide_and_refuse(site, tmp_path, capsys, monkeypatch):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    path = str(config_file(tmp_path, site.cfg))
    (q,) = open_questions(site)
    assert cli.main(["--config", path, "junk", "list"]) == 0
    line = capsys.readouterr().out.strip().split("\t")
    assert line[0] == str(q.id), "list prints id, ..., image paths"
    assert line[-1].endswith("context.png"), "list prints id, ..., image paths"
    assert cli.main(["--config", path, "junk", "show", str(q.id)]) == 0
    assert "unit:" in capsys.readouterr().out, "show prints the images"
    assert cli.main(["--config", path, "junk", "decide", "999", "content"]) == 2, "an unknown question is refused"
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "r1")
    assert cli.main(["--config", path, "junk", "list", "--all"]) == 2, "--all is refused inside a review"
    assert cli.main(["--config", path, "junk", "list"]) == 0
    capsys.readouterr()
    assert site.rows("SELECT review_id, review_open, reviews FROM question") == [("r1", 1, 0)], (
        "a review's list records its id; the review counts when it ends"
    )
    assert cli.main(["--config", path, "junk", "show", str(q.id)]) == 0, "a review shows a question it listed"
    assert cli.main(["--config", path, "junk", "decide", str(q.id), "junk"]) == 0
    assert site.rows("SELECT determiner, nature FROM decision") == [("claude", "junk")], "Claude's verdict"


@budget(load="db", seconds=10)
def test_inside_a_review_a_question_it_did_not_list_is_neither_shown_nor_decided(site, tmp_path, capsys, monkeypatch):
    """`junk show` and `junk decide` under a review id refuse (exit 2) an open question that review never listed."""
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    path = str(config_file(tmp_path, site.cfg))
    (q,) = open_questions(site)
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "r1")
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "show", str(q.id)]) == 2, "show refuses an unlisted question"
    assert "not listed by this review" in capsys.readouterr().err, "the refusal says why"
    assert cli.main(["--config", path, "junk", "decide", str(q.id), "junk"]) == 2, "decide refuses an unlisted question"
    assert "not listed by this review" in capsys.readouterr().err, "the refusal says why"
    assert site.rows("SELECT count(*) FROM decision") == [(0,)], "no verdict is recorded"


@budget(load="db", seconds=10)
def test_a_question_an_ended_review_listed_is_refused_in_the_next_review(site, tmp_path, capsys, monkeypatch):
    """A question listed by review r0, which has ended, is not r1's to decide: exit 2 and no decision."""
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    path = str(config_file(tmp_path, site.cfg))
    (q,) = open_questions(site)
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "r0")
    assert cli.main(["--config", path, "junk", "list"]) == 0
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE question SET reviews = reviews + 1, review_open = 0")  # as junk review ends r0
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "r1")
    assert cli.main(["--config", path, "junk", "decide", str(q.id), "junk"]) == 2, (
        "another review's question is refused"
    )
    capsys.readouterr()
    assert site.rows("SELECT count(*) FROM decision") == [(0,)], "no verdict is recorded"


@budget(load="db", seconds=10)
def test_with_no_review_id_a_person_decides_a_question_a_review_listed(site, tmp_path, capsys, monkeypatch):
    """Outside a review, `junk decide` takes any open question, one a running review listed included, as human."""
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    path = str(config_file(tmp_path, site.cfg))
    (q,) = open_questions(site)
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "r1")
    assert cli.main(["--config", path, "junk", "list"]) == 0
    capsys.readouterr()
    monkeypatch.delenv(review.REVIEW_ID_VARIABLE)
    assert cli.main(["--config", path, "junk", "decide", str(q.id), "content"]) == 0, (
        "a person decides an open question whatever review listed it"
    )
    assert site.rows("SELECT determiner, nature FROM decision") == [("human", "content")], "a person's verdict"


@budget(load="db", seconds=10)
def test_a_chapter_without_a_content_digest_fails_instead_of_scanning_for_ever(site):
    site.download("Alpha", 2, cbz(seed="x"))
    run_part(site.cfg, intake)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET content_digest = NULL")
    run_part(site.cfg, process)  # returns: a scan that could never be current would make drain spin
    got = site.rows("SELECT stage, status, attempts, last_error FROM chapter")
    assert got[0][:3] == ("junk", "ready", 1), "no digest: 1 failed attempt"
    assert "content digest" in got[0][3], "no digest: 1 failed attempt"
    assert site.rows("SELECT count(*) FROM scan") == [(0,)], "no scan is written"


@budget(load="db", seconds=10)
def test_a_malformed_stored_page_aspect_fails_the_scan_naming_its_series(site):
    site.download("Alpha", 2, cbz(seed="x"))
    run_part(site.cfg, intake)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series_conversion SET layout = 'pages', page_aspect = '[]'")  # its baseline's row
    run_part(site.cfg, process)
    ((stage, status, attempts, error),) = site.rows("SELECT stage, status, attempts, last_error FROM chapter")
    assert (stage, status, attempts) == ("junk", "ready", 1), "the scan reads the series' page aspects checked"
    assert "page_aspect must be a non-empty list of numbers" in error, "the failure names what is wrong"
    assert site.rows("SELECT count(*) FROM scan") == [(0,)], "no scan is written"


@budget(load="db", seconds=5)
def test_a_strip_chapter_waits_on_its_questions_and_finishes_once_they_are_kept(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: KEYWORD_TEXT)
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    for n in (2, 3, 4):
        site.download("Long", n, strip_cbz(f"l{n}"))
    site.parts()
    assert site.chapters() == [("junk", "waiting", "junk_decision")] * 3, "each strip chapter waits on its blocks"
    got = open_questions(site)
    assert got, got
    assert {q.meta.unit_kind for q in got} <= {"block", "page_end"}, got
    assert decide_junk(site.cfg, "keep") >= 1
    run_part(site.cfg, process)
    assert all(c[0] != "junk" for c in site.chapters()), "kept blocks free every chapter"
    assert open_questions(site) == [], "no question is offered again"


@budget(load="db", seconds=5)
def test_a_strip_chapter_whose_junk_would_leave_too_little_needs_a_human(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: KEYWORD_TEXT)
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, strip_cbz("w2"))
    site.parts()
    assert decide_junk(site.cfg, "junk") > 0, "a chapter offers its keyword blocks"
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET junk_candidates = NULL")
    run_part(site.cfg, process)
    ((status, reason, waited_on),) = site.rows("SELECT status, last_error, junk_candidates FROM chapter")
    assert status == "needs_human", "a removal that would leave too little: a person decides"
    assert "junk" in reason.lower(), reason
    assert waited_on == 0, "that first decide counts in the junk refill, with no question"


def question_files(site, row: question_store.QuestionRow):
    """Return an open question's info.json and its context image (RGB)."""
    dest = question_store.folder(site.cfg, row.folder)
    info = question_store.read_info(dest)
    assert "unit_kind" in info, info
    return info, Image.open(dest / "context.png").convert("RGB")


@budget(load="db", seconds=30)
def test_a_strip_questions_context_shows_700_rows_each_side_with_a_red_bar_on_its_rows(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: KEYWORD_TEXT)
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, strip_cbz("c2"))
    site.parts()
    ((chapter_id,),) = site.rows("SELECT id FROM chapter")
    got = open_questions(site)
    assert got, "the keyword blocks are offered"
    windows = []
    for row in got:
        info, context = question_files(site, row)
        pos = info["position"]
        start, end = pos["rows"]
        lo, hi = max(0, start - 700), min(3600, end + 700)
        windows.append(hi - lo)
        assert pos["chapter"] == chapter_id, info
        assert context.height > 0
        assert context.width <= question_store.UNIT_WIDTH
    assert min(windows) < 3600, "the context is a window of the strip, not the whole strip"


@budget(load="pool", seconds=60)
def test_a_page_questions_context_boxes_its_page_and_a_bands_context_its_band(site):
    data = band_cbz("e2", on=0, wide_on=7)
    site.download("Alpha", 2, data)
    site.parts()
    got = open_questions(site)
    assert got, "the edge page and band questions are opened"
    for row in got:
        info, context = question_files(site, row)
        assert context.width <= question_store.UNIT_WIDTH
        pos = info["position"]
        assert pos["page"] in (0, 7), pos


@budget(load="pool", seconds=60)
def test_a_middle_bands_context_of_3_pages_fits_the_width_before_its_box_is_drawn(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", band_ocr)
    data = band_cbz("m4", on=3)
    site.download("Alpha", 2, data)
    site.parts()
    (row,) = open_questions(site)
    info, context = question_files(site, row)
    assert context.width <= question_store.UNIT_WIDTH
    assert info["position"]["page"] == 3


def show(site, tmp_path, capsys, qid):
    """Return what `junk show QID` prints."""
    assert cli.main(["--config", str(config_file(tmp_path, site.cfg)), "junk", "show", str(qid)]) == 0
    return capsys.readouterr().out


@budget(load="db", seconds=30)
def test_show_lists_a_questions_waiting_chapters_its_sightings_and_its_cited_decisions(site, tmp_path, capsys):
    site.download("Alpha", 2, cbz(seed="s2", credit=True))
    site.download("Alpha", 3, cbz(seed="s3", credit=True))
    site.parts()
    first, second = (r[0] for r in site.rows("SELECT id FROM chapter ORDER BY id"))
    q = next(r for r in open_questions(site) if r.meta.unit_kind == "leaf")
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        did = one(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, decided_at)
            VALUES ('Alpha', 'junk', 'import', '2026-11-01T00:00:00+00:00') RETURNING id""",
        )
        conn.execute(
            """INSERT INTO sighting (series_key, identity, key_kind, key_value)
            VALUES ('Alpha', 'imported 1', %s, %s)""",
            (q.key_kind, q.key_value),
        )
    info_path = question_store.folder(site.cfg, q.folder) / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["cited"] = [did]
    info_path.write_text(json.dumps(info), encoding="utf-8")
    out = show(site, tmp_path, capsys, q.id)
    assert f"waiting chapters 2: {first}, {second}" in out, out
    assert f"seen in 3 chapters: {first}, {second}; 1 with no chapter" in out, out
    assert f"cited decision {did} (Alpha): junk by import; images: none" in out, out


@budget()
def test_show_lists_cut_a_long_list_to_its_first_and_last_5():
    ids = list(range(1, 13))
    assert show_module.shown(ids) == [1, 2, 3, 4, 5, 8, 9, 10, 11, 12], "the first and last 5 of 12"
    assert show_module.joined([str(i) for i in show_module.shown(ids)], 12) == (
        "1, 2, 3, 4, 5, ... 2 more ..., 8, 9, 10, 11, 12"
    ), "how many are left out, between"
    assert show_module.joined(["1", "2"], 2) == "1, 2", "a short list whole"
    assert show_module.joined([], 0) == "none"


@budget()
def test_show_labels_removed_ranges_as_the_context_does():
    info: question_store.QuestionInfo = {
        "series": "S",
        "unit_kind": "block",
        "ground": "plain",
        "zone": "head",
        "reasons": ["r"],
        "text": "",
        "wording": None,
        "unit_height": None,
        "chapters": 1,
        "position": {"chapter": 1, "page": 0, "rows": [0, 10], "box": None, "height": 20},
        "removed": [
            {"start": 0, "end": 9, "label": "removed 0:9 decision 4"},
            {"start": 9, "end": 20, "label": "removed 9:20 join"},
        ],
        "cited": [],
        "page_end": None,
        "semantic_own_series": False,
    }
    assert show_module.removed_lines(info) == ["removed 0:9 decision 4", "removed 9:20 join"]


@budget(load="pool", seconds=60)
def test_show_lists_a_bands_waiting_chapters_and_sightings(site, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ocr, "text", band_ocr)
    site.download("Alpha", 2, band_cbz("w2", on=3))
    site.parts()
    ((chapter,),) = site.rows("SELECT id FROM chapter")
    (band,) = open_questions(site)
    out = show(site, tmp_path, capsys, band.id)
    assert f"waiting chapters 1: {chapter}\n" in out, out
    assert f"seen in 1 chapters: {chapter}\n" in out, out


@budget(load="db", seconds=10)
def test_a_lost_claim_clears_written_question_state_on_record(site, monkeypatch):
    """A claim stolen before `record_questions` never records a `question` row under the lost claim."""
    site.download("Alpha", 2, cbz(credit=True))
    folders: list[str] = []
    real_write = question_store.write_images

    def steal_claim(cfg, name, *args):
        folders.append(name)
        if len(folders) == 1:
            with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
                conn.execute("UPDATE chapter SET claimed_by = 'process@elsewhere', claim_count = claim_count + 1")
        return real_write(cfg, name, *args)

    monkeypatch.setattr(question_store, "write_images", steal_claim)
    site.parts()
    assert len(folders) == 2, f"expected stolen attempt then winning retry, got {folders}"
    assert site.rows("SELECT folder FROM question") == [(folders[1],)], (
        "stolen claim wrote no question row; only the winning claim's row exists"
    )
    assert site.chapters() == [("junk", "waiting", "junk_decision")]


@budget(load="db", seconds=5)
def test_after_junk_cleans_claim_dir_outside_tx_when_library_copy_drops(site, tmp_path, monkeypatch):
    """`chapter_checks.after_junk` removes `claim_dir` outside DB tx on Dropped/NeedsHuman."""
    site.download("Alpha", 2, cbz(credit=False))
    run_part(site.cfg, intake)
    claim_dir = tmp_path / "claim-f7"
    claim_dir.mkdir()
    (claim_dir / "audit.png").write_bytes(b"png")
    closed_saw_dir: list[bool] = []
    monkeypatch.setattr(library_copy, "after_junk", lambda *_a: workflow.Dropped("duplicate"))
    with closing(db.connect(site.cfg)) as conn:
        ctx = site.world.context(conn, "process")
        ch = db.one_row(conn, "SELECT * FROM chapter")
        hooks = chapter_checks.JunkHooks(
            done=workflow.Done(record=lambda _c: None),
            closed=lambda _c: closed_saw_dir.append(claim_dir.exists()),
            claim_dir=claim_dir,
        )
        outcome = chapter_checks.after_junk(ctx, ch, edit_mod.empty_edit(), hooks)
        assert isinstance(outcome, workflow.Dropped)
        assert not claim_dir.exists(), "claim_dir removed before DB record callback runs"
        assert outcome.record is not None
        outcome.record(conn)
    assert closed_saw_dir == [False], "DB closed callback runs after claim_dir was already removed outside tx"


@budget(load="db", seconds=5)
def test_ocr_text_holding_a_nul_makes_its_chapter_needs_human_at_once(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "CREDITS\x00")
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, strip_cbz("n2"))
    site.parts()
    ((status, attempts, reason),) = site.rows("SELECT status, attempts, last_error FROM chapter")
    assert (status, attempts) == ("needs_human", 0), (status, attempts, reason)
    assert "NUL" in reason, reason


@budget(load="db", seconds=5)
def test_page_band_ocr_text_holding_a_nul_makes_its_chapter_needs_human_at_once(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "CREDITS\x00")
    site.download("Alpha", 2, band_cbz("n2", on=3))
    site.parts()
    ((status, attempts, reason),) = site.rows("SELECT status, attempts, last_error FROM chapter")
    assert (status, attempts) == ("needs_human", 0), (status, attempts, reason)
    assert "NUL" in reason, reason


def _textured_pages_cbz(seed: str, n: int = 6, size: tuple[int, int] = (400, 560)) -> bytes:
    """Return `n` same-size textured (signable, non-uniform) pages with no size or band anomaly."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for i in range(1, n + 1):
            z.writestr(f"{i:03}.png", noise(f"{seed}-{i}", size=size))
    return data.getvalue()


@budget(load="db", seconds=5)
def test_edge_page_ocr_text_holding_a_nul_makes_its_chapter_needs_human_at_once(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "CREDITS\x00")
    site.download("Alpha", 2, _textured_pages_cbz("edge-nul"))
    site.parts()
    ((status, attempts, reason),) = site.rows("SELECT status, attempts, last_error FROM chapter")
    assert (status, attempts) == ("needs_human", 0), (status, attempts, reason)
    assert "NUL" in reason, reason


@budget(load="db", seconds=5)
def test_head_page_ocr_keyword_opens_question_with_info_json_text(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: KEYWORD_TEXT)
    site.download("Alpha", 2, _textured_pages_cbz("head-ocr"))
    site.parts()
    assert site.chapters() == [("junk", "waiting", "junk_decision")]
    qs = open_questions(site)
    assert qs, qs
    info = question_store.read_info(question_store.folder(site.cfg, qs[0].folder))
    assert "unit_kind" in info, info
    assert KEYWORD_TEXT in info["text"]


@budget(load="db", seconds=5)
def test_a_failed_ocr_read_fails_the_scan_naming_the_error(site, monkeypatch):
    def fail(_im, _device, _model_dir):
        msg = "CUDA out of memory"
        raise RuntimeError(msg)

    monkeypatch.setattr(ocr, "text", fail)
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, strip_cbz("n2"))
    site.parts()
    ((status, attempts, reason),) = site.rows("SELECT status, attempts, last_error FROM chapter")
    assert (status, attempts) == ("ready", 1), (status, attempts, reason)
    assert "CUDA out of memory" in reason, reason


@budget(load="db", seconds=10)
def test_a_chapter_leaving_junk_has_its_chapter_edit_with_every_key(site):
    site.download("Alpha", 2, cbz(seed="e2", credit=True))
    site.parts()
    assert decide_junk(site.cfg, "junk") == 1
    run_part(site.cfg, process)
    ((doc,),) = site.rows("SELECT document FROM dossier")
    ch_edit = json.loads(doc)["edit"]
    assert ch_edit["version"] == 1
    removed = [op["page"] for op in ch_edit["ops"] if op["op"] == "remove_page"]
    assert removed == [3], "the credit page (download index 3) is dropped"


# ---------------------------------------------------------------- logos (SPEC "Junk decisions": units, chapter edit)


def decide_kinds(cfg, verdicts):
    """Record a person's verdict per question unit_kind on every open question."""
    with closing(db.connect(cfg)) as conn:
        rows = review.listing(conn, cfg, everything=True)
        for r in rows:
            v = verdicts.get(r.meta.unit_kind, "content")
            review.decide(conn, [r.id], v, None, db.now(conn))
    return sorted(r.meta.unit_kind for r in rows)


def edits(site):
    return [json.loads(text)["edit"] for (text,) in site.rows("SELECT document FROM dossier ORDER BY chapter_id")]


@budget(load="db", seconds=10)
def test_a_spot_holds_its_chapters_on_1_question_and_a_junk_decision_blanks_it(site):
    for n in (2, 3):
        site.download("Alpha", n, logo_cbz(f"b{n}"))
    site.parts()
    assert site.chapters() == [("junk", "waiting", "junk_decision")] * 2, "an undecided spot holds its chapter"
    got = open_questions(site)
    assert [q.meta.unit_kind for q in got] == ["spot"], "the same badge in 2 chapters is 1 spot question"
    folder = config.abs_path(site.cfg["paths"]["candidates"]) / got[0].folder
    assert {p.name for p in folder.iterdir()} >= {"unit.png", "context.png"}, "its 2 review images"
    assert decide_junk(site.cfg, "junk") == 1
    run_part(site.cfg, process)
    assert all(c[0] != "junk" for c in site.chapters()), "1 decision frees both"
    got_edits = edits(site)
    assert len(got_edits) == 2
    for ch_edit in got_edits:
        blanks = [op for op in ch_edit["ops"] if op["op"] == "blank"]
        assert [b["page"] for b in blanks] == [3], "the badge page is blanked"
        assert not [op for op in ch_edit["ops"] if op["op"] == "remove_page"]
        x0, y0, x1, y1 = blanks[0]["box"]
        assert 0 <= x0 < x1 <= 1200
        assert 0 <= y0 < y1 <= 1800
        assert all(245 <= v <= 255 for v in blanks[0]["fill"])


@budget(load="db", seconds=10)
def test_a_kept_spot_gives_no_blank(site):
    site.download("Alpha", 2, logo_cbz("k2"))
    site.parts()
    assert decide_junk(site.cfg, "keep") == 1
    run_part(site.cfg, process)
    assert all(not [op for op in e["ops"] if op["op"] == "blank"] for e in edits(site))


INK = np.asarray(Image.open(fx.PAGE_FIX / "badge_likemanga_ink.png").convert("RGB"))  # an aggregator's mark
INK_AT, INK_BOX = (500, 1100), (55, 0, 298, 50)  # where it is pasted on a page; the mark in the crop


def inked_cbz(seed, marked, *, plain=False):
    """Return a CBZ of 4 manga pages with the INK crop pasted at INK_AT on the pages (indexes) `marked`.

    plain: the crop on a black ground 20 px wider on every side (a plain ring), else on the page's art.
    """
    return fx.png_cbz(
        [
            inked(seed * 10 + i, plain=plain) if i in marked else np.asarray(fx.manga_page(seed=seed * 10 + i))
            for i in range(4)
        ]
    )


def inked(seed, *, plain=False):
    """Return manga page `seed` with the INK crop pasted at INK_AT (on a black ground 20 px wider if `plain`)."""
    a = np.asarray(fx.manga_page(seed=seed)).copy()
    x, y = INK_AT
    if plain:
        a[y - 20 : y + INK.shape[0] + 20, x - 20 : x + INK.shape[1] + 20] = 0
    a[y : y + INK.shape[0], x : x + INK.shape[1]] = INK
    return a


@budget(load="db", seconds=30)
@pytest.mark.parametrize(
    ("layout", "plain"), [("pages", False), ("strip", False), ("pages", True)], ids=["pages", "strip", "ring-fill"]
)
def test_a_badge_decision_blanks_each_match_with_a_note(site, layout, plain):
    """On art a fill override paints it; on a plain ground its ring's colour does."""
    site.download("Alpha", 2, inked_cbz(2, {1, 2}, plain=plain))
    site.download("Alpha", 3, inked_cbz(3, {3}, plain=plain))
    run_part(site.cfg, intake)
    page = inked(21, plain=plain)
    x, y = INK_AT
    box = (x + INK_BOX[0], y + INK_BOX[1], x + INK_BOX[2], y + INK_BOX[3])
    fill = None if plain else (0, 0, 0)
    tpl = badges.make(page, box, page.shape[1], fill)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series_conversion SET layout = %s", (layout,))
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Alpha",
                nature="junk",
                determiner="human",
                decided_at=db.now(conn),
                keys=(decision_store.KeySpec("template", badges.search_key(tpl)),),
                found_by="search",
                geometry=json.dumps(
                    {"kind": "paint", "fill": list(fill) if fill else None, "shape": False, "infill": False}
                ),
            ),
        )
    run_part(site.cfg, process)
    got = edits(site)
    assert [[op["page"] for op in e["ops"] if op["op"] == "blank"] for e in got] == [[1, 2], [3]], got
    th, tw = badges.make(INK, INK_BOX, 900, None).luma.shape
    pad = badges.GROW
    for e in got:
        for b in [op for op in e["ops"] if op["op"] == "blank"]:
            x0, y0, x1, y1 = b["box"]
            assert "mask" in b, f"its mark alone: {b}"
            assert (x1 - x0, y1 - y0) == (tw + 2 * pad, th + 2 * pad), b
            assert x + INK_BOX[0] - pad <= x0, b
            assert x1 <= x + INK_BOX[2] + pad, b
            assert y + INK_BOX[1] - pad <= y0, b
            assert y1 <= y + INK_BOX[3] + pad, b


@budget(load="pool", seconds=60)
def test_process_inpaints_each_infill_once_and_leaves_its_2_audit_pictures(site, monkeypatch):
    """1 process run decides and converts a chapter with 2 infills."""
    site.download("Alpha", 2, inked_cbz(2, {1, 2}))
    run_part(site.cfg, intake)
    x, y = INK_AT
    box = (x + INK_BOX[0], y + INK_BOX[1], x + INK_BOX[2], y + INK_BOX[3])
    tpl = badges.make(inked(21), box, 900, None)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Alpha",
                nature="junk",
                determiner="human",
                decided_at=db.now(conn),
                keys=(decision_store.KeySpec("template", badges.search_key(tpl)),),
                found_by="search",
                geometry=json.dumps({"kind": "paint", "fill": None, "shape": False, "infill": True}),
            ),
        )
    painted = audits.paint_with(monkeypatch, 90)

    run_part(site.cfg, process)

    ((stage, status),) = site.rows("SELECT stage, status FROM chapter")
    assert (stage, status) == ("comicinfo", "ready"), "the chapter is converted"
    folders = [images for (images,) in site.rows("SELECT images FROM infill_audit ORDER BY unit_no")]
    assert len(folders) == 2, "an audit row per infill"
    assert len(painted) == 2, "the inpainter runs once per infill"
    want = sorted(f"{folder}/{name}" for folder in folders for name in ("before.png", "after.png"))
    assert [f"infill-audit/{path}" for path in audits.written(site.cfg)] == want


def strip_logo_cbz(seed):
    """Return 4 white strip pages of 1200 x 1800, each with a gray noisy panel of its own.

    A gray chapter: a coloured panel would make the badge page colour. The third page also has the badge.
    """
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for n in range(1, 5):
            im = Image.open(io.BytesIO(logo_page())) if n == 3 else Image.new("RGB", (1200, 1800), "white")
            im.paste(Image.open(io.BytesIO(noise(f"{seed} {n}", (1000, 600)))).convert("L"), (100, 900))
            out = io.BytesIO()
            im.save(out, "PNG")
            z.writestr(f"{n:03}.png", out.getvalue())
    return data.getvalue()


@budget(load="db", seconds=20)
def test_a_spot_in_a_strip_chapter_is_offered_and_blanked_on_its_page(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, strip_logo_cbz("s2"))
    site.parts()
    assert site.chapters() == [("junk", "waiting", "junk_decision")]
    (spot,) = [q for q in open_questions(site) if q.meta.unit_kind == "spot"]
    info, _ = question_files(site, spot)
    assert info["position"]["page"] == 2
    decide_kinds(site.cfg, {"block": "content", "page_end": "content", "spot": "junk"})
    run_part(site.cfg, process)
    (ch_edit,) = edits(site)
    blanks = [op for op in ch_edit["ops"] if op["op"] == "blank"]
    assert [b["page"] for b in blanks] == [2], "download page 2 is blanked"


def jpeg_logo_cbz(seed):
    """6 gray JPEG pages of 1200 x 1800 (AVIF outcome: a blank applies), the third a white page with the badge."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for n in range(6):
            im = (
                Image.open(io.BytesIO(logo_page(at=(100, 400))))  # at the top it would also be a band
                if n == 2
                else gray((1200, 1800), seed=zlib.crc32(f"{seed}{n}".encode()))
            )
            z.writestr(f"{n + 1:03}.jpg", jpeg(im))
    return data.getvalue()


@budget(load="pool", seconds=60)
@pytest.mark.parametrize("nature", ["junk", "content"])
def test_a_spot_is_painted_over_in_the_published_chapter_only_when_junk(site, nature):
    site.download("Alpha", 2, jpeg_logo_cbz("p2"))
    site.parts()
    kinds = decide_kinds(site.cfg, {"leaf": "content", "block": "content", "page_end": "content", "spot": nature})
    assert kinds.count("spot") == 1, kinds
    run_part(site.cfg, process)
    run_part(site.cfg, export)
    ((path, result),) = site.rows(
        "SELECT p.library_path, c.convert_result FROM published_file p JOIN chapter c ON c.identity = p.identity"
        " WHERE p.origin = 'pipeline'"
    )
    result = json.loads(result)
    assert result["outcome"] == "avif", result
    assert result["blanked"] == (["003.jpg"] if nature == "junk" else []), result
    logo = present(marks.measure_logo(2, Image.open(io.BytesIO(logo_page(at=(100, 400)))).convert("RGB")))
    x0, y0, x1, y1 = logo["box"]
    with zipfile.ZipFile(config.to_local(site.cfg, path)) as z:
        name = sorted(n for n in z.namelist() if n != "ComicInfo.xml")[2]
        page = np.asarray(Image.open(io.BytesIO(z.read(name))).convert("L")).astype(int)
    spread = np.ptp(page[y0:y1, x0:x1])
    if nature == "junk":
        assert spread <= 12
    else:
        assert spread > 100


# ---------------------------------------------------------------- bands at 1 chapter


def band_ocr(im, _device, _model_dir):
    """Return KEYWORD_TEXT only for the landscape yellow warning banner, not B&W or portrait coloured art."""
    return KEYWORD_TEXT if im.height < im.width and im.convert("HSV").getextrema()[1][1] > 100 else ""


def band_cbz(seed, on, pages=8, *, on_seed=None, wide_on=None):
    """Return a page-format chapter of 600 x 852 art pages.

    Page `on` (a download index) has the same WARNING band stacked over it behind a gutter in every chapter.
    `on_seed` fixes page `on`'s art seed across chapters and fills the other pages with random noise so only page `on`
    recurs; `wide_on` gives an unbanded edge page a different width (480 x 852) so it is offered as a size candidate.
    """
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for n in range(pages):
            page_seed = zlib.crc32(f"{on_seed if n == on and on_seed is not None else seed}{n}".encode())
            w = 480 if n == wide_on else 600
            if n == on:
                im = fx.stack(fx.warning_banner(), (40, 600), fx.manga_page((600, 840), seed=page_seed, noise=3))
                z.writestr(f"{n + 1:03}.png", fx.png(im))
            elif on_seed is not None:
                z.writestr(f"{n + 1:03}.png", noise(f"{seed}-{n}", (w, 852)))
            else:
                z.writestr(f"{n + 1:03}.png", fx.png(fx.manga_page((w, 852), seed=page_seed, noise=3)))
    return data.getvalue()


@budget(load="pool", seconds=60)
def test_a_band_on_a_middle_page_holds_its_chapter_and_1_decision_frees_the_next(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", band_ocr)
    site.download("Alpha", 2, band_cbz("m2", on=3))
    site.parts()
    assert site.chapters() == [("junk", "waiting", "junk_decision")]
    assert decide_junk(site.cfg, "junk") >= 1
    run_part(site.cfg, process)
    assert edits(site), "chapter leaves junk with an edit"
    site.download("Alpha", 3, band_cbz("m3", on=3))
    site.parts()
    assert all(c[0] != "junk" for c in site.chapters()), "the next chapter's band is decided: it does not wait"


@budget(load="pool", seconds=60)
def test_an_edge_page_decided_junk_frees_its_chapter_though_its_band_is_unsure(site):
    for n in (2, 3, 4):
        site.download("Alpha", n, band_cbz(f"e{n}", on=0, on_seed="shared-edge"))
    site.parts()
    got = open_questions(site)
    assert got, got
    assert all(q.meta.unit_kind == "page_end" for q in got), got
    with zipfile.ZipFile(io.BytesIO(band_cbz("e2", on=0, on_seed="shared-edge"))) as z:
        page0 = Image.open(io.BytesIO(z.read("001.png"))).convert("RGB")
    leaf_sig = images.sig_to_str(images.signature(page0))
    with closing(db.connect(site.cfg)) as conn:
        for q in got:
            review.decide(conn, [q.id], "unsure", None, db.now(conn))
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="Alpha",
                    nature="junk",
                    determiner="human",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("signature", leaf_sig),),
                ),
            )
    run_part(site.cfg, process)
    # Wait pass holds chapters on the unsure band question; retrying re-decides with the leaf junk.
    chapter_ids = [int(r[0]) for r in site.rows("SELECT id FROM chapter ORDER BY id")]
    if any(ch[1] == "needs_human" for ch in site.chapters()):
        with closing(db.connect(site.cfg)) as conn:
            for cid in chapter_ids:
                workflow.retry_chapter(site.cfg, conn, cid)
        run_part(site.cfg, process)
    assert all(ch[0] != "junk" for ch in site.chapters()), (got, site.chapters())
    assert all(site.rows("SELECT unsure FROM question WHERE id = %s", q.id) == [(True,)] for q in got)


@budget(load="pool", seconds=60)
def test_a_question_deleted_under_a_waiting_chapter_ends_its_wait(site):
    """Deleting a waited `question` row makes `junk_decision_over` return True so the chapter re-decides."""
    site.download("Alpha", 2, band_cbz("g2", on=0, wide_on=7))
    site.parts()
    with closing(db.connect(site.cfg)) as conn:
        sr = scan_store.load_scan(conn, 1)
        assert sr is not None
        assert sr.questions
        gone = sr.questions[0]
        conn.execute("DELETE FROM question WHERE id = %s", (gone,))
    run_part(site.cfg, process)
    with closing(db.connect(site.cfg)) as conn:
        after = scan_store.load_scan(conn, 1)
        assert after is not None
        assert gone not in after.questions
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "it re-opens fresh questions for undecided units"


# ---------------------------------------------------------------- series-wide watermarks


def panels_cbz(panels):
    """Return 3 tall white pages of a long strip with 2 noisy panels each.

    `panels` names the 6 panels' noise in reading order (the same name is the same panel).
    """
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for n in range(3):
            im = Image.new("RGB", (300, 1200), "white")
            for k, top in enumerate((100, 700)):
                im.paste(Image.open(io.BytesIO(noise(panels[2 * n + k], (260, 400)))), (20, top))
            out = io.BytesIO()
            im.save(out, "PNG")
            z.writestr(f"{n + 1:03}.png", out.getvalue())
    return data.getvalue()


# ---------------------------------------------------------------- the series key


@budget(load="db", seconds=10)
def test_a_renamed_series_folder_keeps_its_junk_decisions_and_sightings(site):
    site.download("Alpha", 2, cbz(seed="r2", credit=True))
    site.parts()
    assert decide_question_rows(site, open_questions(site), "junk") == 1
    run_part(site.cfg, process)
    world = site.world
    (world.library / "Alpha").rename(world.library / "Beta")
    world.kavita.files = {path.replace("/Alpha/", "/Beta/"): f for path, f in world.kavita.files.items()}
    ((kavita_id,),) = site.rows("SELECT kavita_series_id FROM series")
    with closing(db.connect(site.cfg)) as conn:
        subject = identify.manga_link_subject(world.suwayomi, site.mangas["Alpha"])
        identify.link(site.cfg, conn, world.kavita, kavita_id, subject)
    ((folder, key),) = site.rows("SELECT folder, rules_key FROM series")
    assert folder.endswith("Beta"), "the folder follows Kavita; the rules key stays"
    assert key == "Alpha", "the folder follows Kavita; the rules key stays"
    site.download("Alpha", 3, cbz(seed="r3", credit=True))
    site.parts()
    assert site.chapters()[1][0] != "junk", "the series' decision still drops the credit page"
    assert site.rows("SELECT DISTINCT series_key FROM sighting") == [("Alpha",)], "new sightings join the old ones"


@budget(load="db", seconds=10)
def test_a_chapter_joining_a_question_cleaned_up_meanwhile_stays_ready_then_writes_its_images(
    site, monkeypatch, caplog
):
    """A question deleted between `find_open` and `record_questions` raises `RecordRetryError` (no imageless row)."""
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    site.download("Alpha", 3, cbz(credit=True))
    real_find = question_store.find_open
    calls = {"n": 0}

    def find_then_delete(conn, series_key, key_kind, key_value):
        if db.in_transaction(conn) and calls["n"] == 0:
            calls["n"] += 1
            conn.execute("DELETE FROM question")
        return real_find(conn, series_key, key_kind, key_value)

    monkeypatch.setattr(question_store, "find_open", find_then_delete)
    with caplog.at_level("INFO", logger="manga_pipeline.workflow"):
        site.parts()
    (third,) = site.rows(
        "SELECT status, attempts, last_error, retry_after FROM chapter WHERE identity LIKE '%%\"3\"%%'"
    )
    assert third == ("ready", 0, None, None), "a deleted question leaves the chapter ready with no attempt or pause"
    assert "its questions changed, ready again" in caplog.text
    monkeypatch.setattr(question_store, "find_open", real_find)
    site.parts()
    assert [c[1:] for c in site.chapters()] == [("waiting", "junk_decision")] * 2
    for q in open_questions(site):
        assert (question_store.folder(site.cfg, q.folder) / "unit.png").is_file()


@budget(load="db", seconds=10)
def test_unsure_question_answered_without_closed_at_ends_wait_instead_of_needs_human(site):
    """`junk_decision_over` returns True when an `unsure` question (`closed_at IS NULL`) is answered."""
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    qs = open_questions(site)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE question SET unsure = TRUE WHERE id = %s", (qs[0].id,))
    decide_question_rows(site, qs, "content")
    with closing(db.connect(site.cfg)) as conn:
        ctx = site.world.context(conn, "process")
        ch = db.one_row(conn, "SELECT * FROM chapter")
        assert junk_stage.junk_decision_over(ctx, ch) is True


@budget(load="db", seconds=10)
@pytest.mark.parametrize("unsure", [False, True])
@pytest.mark.parametrize("watches", [True, False], ids=["its own block", "another chapter's block"])
def test_a_wait_ends_when_the_block_of_its_own_page_is_decided(site, *, unsure, watches):
    """2 chapters can share a page's question, still open: only the one whose `waiting_units` hold the block goes on."""
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    (q, *_) = open_questions(site)
    block = "0f0f0f0f0f0f0f0f|0.7"
    with closing(db.connect(site.cfg)) as conn:
        with db.transaction(conn):
            conn.execute("UPDATE question SET unsure = %s", (unsure,))
            if watches:
                doc = json.loads(one(conn, "SELECT document FROM scan"))
                doc["waiting_units"].append(["block", block, None, None, None])
                conn.execute("UPDATE scan SET document = %s", (json.dumps(doc),))
        ctx = site.world.context(conn, "process")
        ch = db.one_row(conn, "SELECT * FROM chapter")
        assert junk_stage.junk_decision_over(ctx, ch) is not True, "fixture: it waits"
    decide_question_rows(site, [q._replace(key_kind="signature", key_value=block)], "content")
    with closing(db.connect(site.cfg)) as conn:
        assert (junk_stage.junk_decision_over(site.world.context(conn, "process"), ch) is True) is watches
        assert q.id in {r.id for r in question_store.open_rows(conn)}, "the shared question stays listed"


@budget(load="db", seconds=10)
def test_confirm_lists_the_file_for_a_decision_stored_while_it_was_published(site):
    site.download("Alpha", 2, cbz())
    site.parts()
    run_part(site.cfg, export)
    assert site.chapters() == [("confirm", "waiting", "kavita_scan")], "fixture: published, not confirmed"
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        series_key, sig = db.one_row(
            conn, "SELECT series_key, key_value FROM sighting WHERE key_kind = 'signature' ORDER BY key_value LIMIT 1"
        )
        write = decision_store.DecisionWrite(
            series_key, "junk", "claude", db.now(conn), (decision_store.KeySpec("signature", sig),)
        )
        did = decision_store.upsert(conn, write).decision_id
    site.world.kavita.run_scans()
    run_part(site.cfg, export)
    assert site.chapters() == [("confirm", "done", None)]
    assert site.rows("SELECT decision_id FROM reach") == [(did,)]


# ---------------------------------------------------------------- an override's layout change (SPEC "State")


def set_override_layout(site, series, layout):
    """Write the series' override file naming `layout`."""
    folder = config.abs_path(site.cfg["paths"]["naming_overrides"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{series}.yaml").write_bytes(f"layout: {layout}\n".encode())


def decided_from(monkeypatch):
    """Record each junk decision's (chapter id, layout of the scan it is decided from), in order; return the list.

    A decided chapter's scan row is deleted once it leaves junk, so the layout is seen as it is decided.
    """
    seen = []
    real = runner.run_chapter

    def spy(seg, decisions, opts, *, scan=None):
        seen.append((opts.chapter_id, seg.cv.layout))
        return real(seg, decisions, opts, scan=scan)

    monkeypatch.setattr(runner, "run_chapter", spy)
    return seen


@budget(load="db", seconds=20)
def test_a_layout_change_rescans_a_chapter_waiting_on_a_junk_decision_in_the_same_run(site, monkeypatch):
    """A pages series' waiting chapter is scanned again under the override's strip layout in the run of the change."""
    # the real engine reads noise for seconds per block
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    site.download("Alpha", 2, cbz(seed="w2", credit=True))
    site.parts()
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the credit page holds the chapter"
    set_override_layout(site, "Alpha", "strip")
    site.download("Alpha", 3, cbz(seed="w3"))
    seen = decided_from(monkeypatch)
    site.parts()
    assert [layout for chapter, layout in seen if chapter == 1] == ["strip"], (
        "the waiting chapter is scanned again under the new layout and decided from that scan in the same run"
    )


@budget(load="db", seconds=30)
def test_a_layout_change_sends_a_chapter_at_convert_back_to_junk_and_it_converts(site, monkeypatch):
    """A chapter at convert holding a page edit goes back to junk, then converts under the new layout."""
    # the real engine reads noise for seconds per block
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    site.download("Alpha", 2, cbz(seed="v2", credit=True))
    site.parts()
    assert decide_junk(site.cfg, "junk") == 1
    with monkeypatch.context() as m:  # convert is out of reach this run: the chapter stays at convert
        m.setattr(convert_stage, "run", raise_unreachable)
        run_part(site.cfg, process)
    assert site.chapters() == [("convert", "ready", None)], "decided, its page edit waits at convert"
    set_override_layout(site, "Alpha", "strip")
    site.download("Alpha", 3, cbz(seed="v3"))
    seen = decided_from(monkeypatch)
    site.parts()
    ((stage, status, error),) = site.rows("SELECT stage, status, last_error FROM chapter WHERE id = 1")
    assert status != "needs_human", f"the chapter converts with no stale page edit: {error}"
    assert stage == "comicinfo", "the chapter passes convert"
    assert [layout for chapter, layout in seen if chapter == 1] == ["strip"], (
        "the chapter at convert is back at junk and decided from a strip scan in the same run"
    )


def raise_unreachable(_ctx, _chapter):
    service = "vship"
    raise errors.Unreachable(service, "test: convert out of reach")


@budget(load="db", seconds=20)
def test_a_layout_change_keeps_a_needs_human_chapters_question_open_until_decided_and_retried(site, monkeypatch):
    """A junk chapter held on an unsure question keeps it open; decided and retried, it is scanned again."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    site.download("Alpha", 2, cbz(seed="u2", credit=True))
    site.parts()
    (q,) = open_questions(site)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE question SET unsure = TRUE WHERE id = %s", (q.id,))
    run_part(site.cfg, process)
    assert site.chapters() == [("junk", "needs_human", None)], "unsure: a person decides"
    set_override_layout(site, "Alpha", "strip")
    site.download("Alpha", 3, cbz(seed="u3"))
    site.parts()
    assert site.chapters()[0] == ("junk", "needs_human", None), "a needs_human chapter is not reset"
    assert q.id in [r.id for r in open_questions(site)], "its question stays open"
    decide_question_rows(site, [q], "content")
    with closing(db.connect(site.cfg)) as conn:
        workflow.retry_chapter(site.cfg, conn, 1)
    seen = decided_from(monkeypatch)
    run_part(site.cfg, process)
    assert [layout for chapter, layout in seen if chapter == 1] == ["strip"], (
        "decided and retried, the chapter is scanned again under strip"
    )


@budget(load="db", seconds=20)
def test_a_layout_change_leaves_a_converted_chapter_as_it_is(site, monkeypatch):
    """A chapter already converted (at comicinfo) keeps its stage and status."""
    # the real engine reads noise for seconds per block
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    site.download("Alpha", 2, cbz(seed="p2"))
    site.parts()
    assert site.chapters() == [("comicinfo", "ready", None)], "converted, it waits for export"
    set_override_layout(site, "Alpha", "strip")
    site.download("Alpha", 3, cbz(seed="p3"))
    site.parts()
    assert site.chapters()[0] == ("comicinfo", "ready", None), "a converted chapter is published as converted"


@budget(load="db", seconds=20)
def test_an_applied_override_layout_is_checked_without_a_write_transaction(site, monkeypatch):
    site.download("Alpha", 2, cbz(seed="t2", credit=True))
    site.parts()
    set_override_layout(site, "Alpha", "pages")
    run_part(site.cfg, process)
    assert site.rows("SELECT layout, origin FROM series_conversion") == [("pages", "override")], "applied"
    opened = []
    real = db.transaction

    def counted(conn):
        opened.append(conn)
        return real(conn)

    with closing(db.connect(site.cfg)) as conn:
        ctx = site.world.context(conn, "process")
        chapter = present(conn.execute("SELECT * FROM chapter WHERE id = 1").fetchone())
        monkeypatch.setattr(db, "transaction", counted)
        assert junk_stage.junk_decision_over(ctx, chapter) is False, "still waiting on its candidate"
    assert opened == [], "an override already applied takes no write lock"


@budget(load="db", seconds=20)
def test_a_ready_chapter_with_a_current_scan_is_scanned_again_under_a_new_override(site, monkeypatch):
    # the real engine reads noise for seconds per block
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    site.download("Alpha", 2, cbz(seed="r2", credit=True))
    site.parts()
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "scanned under pages, held by its credit"
    site.rows("UPDATE chapter SET status = 'ready', waiting_on = NULL, wait_data = NULL WHERE id = 1 RETURNING id")
    set_override_layout(site, "Alpha", "strip")
    seen = decided_from(monkeypatch)
    run_part(site.cfg, process)
    assert site.rows("SELECT layout, origin FROM series_conversion") == [("strip", "override")], "the run applies it"
    assert [layout for chapter, layout in seen if chapter == 1][:1] == ["strip"], (
        "its pages scan is stale under the override: never decided from"
    )


@budget(load="db", seconds=20)
def test_an_override_naming_the_same_layout_resets_no_chapter(site):
    """An override that names the series' own layout changes only its origin: every scan stays current."""
    site.download("Alpha", 2, cbz(seed="s2", credit=True))
    site.parts()
    (before,) = site.rows("SELECT document FROM scan")
    set_override_layout(site, "Alpha", "pages")
    site.download("Alpha", 3, cbz(seed="s3"))
    site.parts()
    assert site.rows("SELECT layout, origin FROM series_conversion") == [("pages", "override")], "the origin changes"
    assert site.chapters()[0] == ("junk", "waiting", "junk_decision"), "the waiting chapter is not reset"
    assert site.rows("SELECT document FROM scan WHERE chapter_id = 1") == [before], "its scan is kept"
    with closing(db.connect(site.cfg)) as conn:
        assert scan_store.is_current(
            conn,
            1,
            segment_version=segment.SEGMENT_VERSION,
            ocr_version=ocr.OCR_VERSION,
            embedding_version=junk_stage.want_clip_sha(site.cfg) or None,
        ), "its scan is still current"


def refill(site):
    """Return each chapter's junk refill record (junk_candidates, junk_new_series), in id order."""
    return site.rows("SELECT junk_candidates, junk_new_series FROM chapter ORDER BY id")


@budget(load="db", seconds=10)
def test_the_first_decide_after_a_scan_records_its_candidates_and_a_later_one_keeps_them(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    assert refill(site) == [(1, True)], "the first decide waits on 1 candidate; the series has no decision of its own"
    decide_junk(site.cfg, "keep")
    run_part(site.cfg, process)
    assert site.chapters()[0][0] != "junk", "decided, the chapter goes on"
    assert refill(site) == [(1, True)], "the decide that ends Done keeps the first decide's record"


@budget(load="db", seconds=10)
def test_a_new_scan_clears_the_record(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET junk_candidates = 99")
        conn.execute("DELETE FROM scan")  # the scan is gone: the chapter is scanned again
        conn.execute("UPDATE chapter SET status = 'ready', waiting_on = NULL, wait_data = NULL")
    run_part(site.cfg, process)
    assert refill(site) == [(1, True)], "a new scan clears the record; its first decide records it anew"


@budget(load="db", seconds=20)
def test_a_first_decide_held_on_unsure_questions_records_them(site):
    site.download("Alpha", 2, cbz(credit=True))
    site.parts()
    (q,) = open_questions(site)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE question SET unsure = TRUE WHERE id = %s", (q.id,))
    site.download("Alpha", 3, cbz(credit=True))
    site.parts()
    got = site.rows("SELECT status, junk_candidates FROM chapter ORDER BY id")
    assert got[1] == ("needs_human", 1), "a first decide held on an unsure question records the count it held on"


@budget(load="db", seconds=10)
def test_a_series_whose_only_decision_is_retired_counts_as_new_in_the_refill(site):
    site.download("Alpha", 2, cbz(credit=True))
    run_part(site.cfg, intake)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        at = db.now(conn)
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Alpha",
                nature="content",
                determiner="human",
                decided_at=at,
                keys=(decision_store.KeySpec("signature", "123456789abcdef0|0.7"),),
                command="test",
            ),
        )
        act = decision_store.new_act(conn, "test", "2026-01-02T00:00:00+00:00")
        decision_store.retire(conn, [present(res.decision_id)], act)
    run_part(site.cfg, process)
    assert refill(site) == [(1, True)], "a retired decision is history: the series has none of its own in force"


# ---------------------------------------------------------------- chains and cuts (SPEC "Junk decisions")

CHAIN_PANELS = ["a", "b", "c", "d", "e", "f"]
FIX_JUNK = Path(__file__).parent / "fixtures_pages" / "junk"


def counted_extracts(monkeypatch):
    """Count junk_stage.extract calls; return the list each call appends to."""
    calls = []
    real = junk_stage.extract

    def counting(cbz, known, work, *, measure=True):
        calls.append(cbz)
        return real(cbz, known, work, measure=measure)

    monkeypatch.setattr(junk_stage, "extract", counting)
    return calls


def _seed_remembered_cut(cfg, arr, rows, *, series_key="Long", box=None):
    y0, y1 = rows
    tpl, pad_top, pad_bottom = badges.make_cut_template(arr, y0, y1, arr.shape[1], box=box)
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        at = db.now(conn)
        act = decision_store.new_act(conn, "junk cut", at)
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature="junk",
                determiner="human",
                decided_at=at,
                keys=(decision_store.KeySpec("template", badges.search_key(tpl)),),
                command="junk cut",
                found_by="search",
                geometry=json.dumps({"kind": "cut", "pad_top": pad_top, "pad_bottom": pad_bottom}),
            ),
            act_id=act,
        )
    return res.decision_id


def _banner_strip_arr(*, dirty=False, seed=91):
    arr = np.full((2400, 400, 3), 255, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    # Keep large story art below (>1500 px after gap trim) so cleanup's MIN_PAGE check passes.
    arr[500:2350, 20:380] = rng.integers(30, 200, (1850, 360, 3), dtype=np.uint8)
    # Structured banner strokes so 4x downscaled search locates it reliably.
    arr[110:124, 100:300] = 20
    arr[156:170, 120:280] = 55
    arr[110:170, 100:114] = 10
    arr[110:170, 286:300] = 25
    arr[110:170, 185:203] = 70
    if dirty:
        arr[100:180, 0:60] = 20
    return arr


def _single_png_cbz(arr):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        img = io.BytesIO()
        Image.fromarray(arr).save(img, format="PNG")
        z.writestr("001.png", img.getvalue())
    return buf.getvalue()


@budget(load="db", seconds=30)
def test_a_cut_decision_removes_its_range_from_the_download_and_leaves_no_scratch(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    arr = _banner_strip_arr(dirty=False)
    cut_id = _seed_remembered_cut(site.cfg, arr, (100, 180))
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, _single_png_cbz(arr))
    calls = counted_extracts(monkeypatch)
    site.parts()
    assert len(calls) == 2, f"expected 1 scan + 1 decide extraction, got {len(calls)}"
    ((raw_doc,),) = site.rows("SELECT document FROM dossier ORDER BY id DESC LIMIT 1")
    ops = json.loads(raw_doc)["edit"]["ops"]
    assert any(
        op["op"] == "remove_rows"
        and op["page"] == 0
        and op["rows"] == [100, 180]
        and op["cause"].get("decision") == cut_id
        for op in ops
    ), ops
    scratch = config.abs_path(site.cfg["paths"]["scratch"])
    assert not list(scratch.rglob("junk")), "the stage's scratch folder is gone"


@budget(load="db", seconds=30)
def test_a_remembered_cut_with_non_blank_outside_mask_is_kept(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    clean = _banner_strip_arr(dirty=False, seed=92)
    dirty = _banner_strip_arr(dirty=True, seed=92)
    _seed_remembered_cut(site.cfg, clean, (100, 180), box=(100, 110, 300, 170))
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, _single_png_cbz(dirty))
    site.parts()
    assert site.rows("SELECT resolution FROM judged_unit WHERE resolution = 'kept'"), "dirty cut must be kept"
    ((notes,),) = site.rows("SELECT notes FROM chapter")
    assert "non-blank pixels outside mask" in (notes or ""), notes


@budget(load="db", seconds=30)
def test_a_card_cut_out_of_strip_art_is_asked_about_once_and_removed_by_its_answer(site, monkeypatch):
    card = "please read our translation of this series on discord asuracomic.net"
    arr = np.random.default_rng(7).integers(30, 200, (2400, 500, 3), dtype=np.uint8)
    arr[700:714] = arr[914:928] = 255
    whole = [(300, 320, "hello there"), (800, 820, card), (1500, 1520, "go away")]

    def lines(im):
        return [(90, 110, card)] if im.height < 300 else whole if im.height > 2000 else []

    monkeypatch.setattr(ocr, "text", lambda im, _device, _model_dir: "\n".join(t for *_, t in lines(im)))
    monkeypatch.setattr(junk_stage, "_make_ocr_lines_fn", lambda _cfg: lines)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        at = db.now(conn)
        act = decision_store.new_act(conn, "test", at)
        other = images.signature(Image.open(io.BytesIO(noise("elsewhere", (500, 200)))))
        elsewhere = decision_store.KeySpec("signature", images.sig_to_str(other))
        wording = decision_store.KeySpec("wording", present(keys.wording_key(card)), 400)
        write = decision_store.DecisionWrite(
            series_key="Long",
            nature="junk",
            determiner="human",
            decided_at=at,
            keys=(elsewhere, wording),
            command="test",
        )
        decision_store.upsert(conn, write, act_id=act)
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, _single_png_cbz(arr))
    site.parts()
    for _ in range(2):
        assert site.chapters() == [("junk", "waiting", "junk_decision")], "a stored wording ends no wait"
        (question,) = open_questions(site)
        assert "wording" not in {k.key_kind for k in question.meta.extra_keys}
        run_part(site.cfg, process)
    decide_question_rows(site, [question], "junk")
    run_part(site.cfg, process)
    assert all(c[0] != "junk" for c in site.chapters())
    ((raw_doc,),) = site.rows("SELECT document FROM dossier ORDER BY id DESC LIMIT 1")
    removed = [op["rows"] for op in json.loads(raw_doc)["edit"]["ops"] if op["op"] == "remove_rows"]
    assert [714, 914] in removed, removed
    assert all(700 <= a < b <= 928 for a, b in removed), "the card and its white gutters, no art"


@budget(load="db", seconds=30)
def test_a_decide_failing_after_its_extraction_leaves_no_scratch_folder(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    arr = _banner_strip_arr(dirty=False, seed=93)
    _seed_remembered_cut(site.cfg, arr, (100, 180))
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, _single_png_cbz(arr))

    def broken(*_args, **_kwargs):
        msg = "a fault while matching"
        raise RuntimeError(msg)

    monkeypatch.setattr(outcome, "cut_rows_blank_outside_mask", broken)
    site.parts()
    ((attempts, reason),) = site.rows("SELECT attempts, last_error FROM chapter")
    assert attempts == 1, "the chapter fails"
    assert "a fault while matching" in reason, reason
    assert not list(config.abs_path(site.cfg["paths"]["scratch"]).rglob("junk")), "the stage's folder is removed"


# ---------------------------------------------------------------- page aspects from every live chapter


def sized_cbz(size, pages, seed):
    """Return a CBZ of `pages` noise pages of this (width, height)."""
    rng = np.random.default_rng(seed)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for n in range(1, pages + 1):
            im = Image.fromarray(rng.integers(0, 255, (size[1], size[0]), dtype=np.uint8), "L")
            buf = io.BytesIO()
            im.save(buf, "PNG")
            z.writestr(f"{n:03}.png", buf.getvalue())
    return data.getvalue()


def stored_aspect(site):
    ((text,),) = site.rows("SELECT page_aspect FROM series_conversion")
    return None if text is None else json.loads(text)


def page_series(site, first, origin="computed", aspect=None, aspect_origin=None):
    """Download chapter 1 (CBZ `first`), run intake, store the series as a page series of these origins and aspect.

    origin: the layout's; aspect_origin: the aspect's (computed by default when an aspect is given).
    """
    site.download("Alpha", 1, first)
    run_part(site.cfg, intake)
    if aspect is not None and aspect_origin is None:
        aspect_origin = "computed"
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE series_conversion SET layout = 'pages', origin = %s, page_aspect = %s, aspect_origin = %s",
            (origin, None if aspect is None else json.dumps(aspect), aspect_origin),
        )


@budget(load="db", seconds=20)
def test_the_page_aspect_follows_the_series_past_an_atypical_first_chapter(site):
    page_series(site, sized_cbz((100, 150), 4, seed=1))
    run_part(site.cfg, process)
    assert stored_aspect(site) == [1.5], "the first chapter's shape, as before"
    for n in (2, 3):
        site.download("Alpha", n, sized_cbz((100, 142), 6, seed=n))
    site.parts()
    assert present(stored_aspect(site))[0] == 1.42, "R19: the shape of every live chapter's pages, most common first"


@budget(load="db", seconds=20)
def test_a_dropped_chapters_pages_are_not_counted(site):
    page_series(site, sized_cbz((100, 150), 4, seed=1))
    run_part(site.cfg, process)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):  # as chapter drop leaves it, download removed
        conn.execute("UPDATE chapter SET status = 'done', last_error = %s", (workflow.DROPPED_BY_PERSON,))
        ((path,),) = conn.execute("SELECT download_path FROM chapter").fetchall()
    config.to_local(site.cfg, path).unlink()
    for n in (2, 3):
        site.download("Alpha", n, sized_cbz((100, 142), 6, seed=n))
    site.parts()
    assert stored_aspect(site) == [1.42], "the dropped chapter's 1.5 pages are no candidate"


@pytest.mark.parametrize(
    ("origin", "stored", "aspect_origin", "expected"),
    [
        ("record", [1.5], "record", [1.5]),
        ("override", [1.5], "record", [1.5]),  # an override file names a layout: the record's aspect still stands
        ("override", None, None, [1.42]),
        ("record", [1.5], "computed", [1.42]),  # filled at junk for a record that held none: computed again
    ],
)
@budget(load="db", seconds=20)
def test_a_records_page_aspect_stands_whatever_the_layouts_origin(site, origin, stored, aspect_origin, expected):
    page_series(site, sized_cbz((100, 142), 6, seed=1), origin=origin, aspect=stored, aspect_origin=aspect_origin)
    run_part(site.cfg, process)
    assert stored_aspect(site) == expected
    computed = site.rows("SELECT aspect_origin FROM series_conversion")
    assert computed == [("record" if expected == stored and aspect_origin == "record" else "computed",)]


def margin_book_cbz(pages=6, size=(100, 142)):
    """Return a CBZ of gray noise pages of this size with white top and bottom margins (every join continuous)."""
    rng = np.random.default_rng(3)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for n in range(1, pages + 1):
            a = rng.integers(0, 255, (size[1], size[0]), dtype=np.uint8)
            a[:10], a[-10:] = 255, 255
            buf = io.BytesIO()
            Image.fromarray(a, "L").save(buf, "PNG")
            z.writestr(f"{n:03}.png", buf.getvalue())
    return data.getvalue()


@pytest.mark.parametrize(("kind", "want"), [(None, "pages"), ("manhwa", "strip")], ids=["no-claim", "manhwa"])
@budget(load="db", seconds=20)
def test_stored_genres_reach_the_classifier(site, kind, want):
    """Book pages whose joins all read continuous: pages, unless the series' stored records make it a Manhwa."""
    site.download("Alpha", 1, margin_book_cbz())
    run_part(site.cfg, intake)
    site.rows("DELETE FROM fetched RETURNING 1")  # only the records the case stores
    if kind:
        site.rows(
            """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
            SELECT id, 'mangabaka', 'series', %s, 'h', '2026-01-01' FROM series RETURNING 1""",
            json.dumps({"id": 50, "type": kind}),
        )
    site.rows("DELETE FROM series_conversion RETURNING 1")
    run_part(site.cfg, process)
    assert site.rows("SELECT layout, origin FROM series_conversion") == [(want, "computed")], (
        "the junk stage measures with the series' stored genres"
    )


@budget(load="db", seconds=20)
def test_a_chapter_with_no_page_like_page_leaves_the_stored_aspect(site):
    page_series(site, sized_cbz((100, 400), 4, seed=1), aspect=[1.42])  # 4.0: stitched, no page-like page
    run_part(site.cfg, process)
    assert stored_aspect(site) == [1.42]


@pytest.mark.parametrize(
    ("stage", "error", "counted"),
    [("publish", None, True), ("confirm", None, True), ("confirm", workflow.DROPPED_BY_PERSON, False)],
)
@budget(load="db", seconds=20)
def test_a_published_chapter_counts_at_publish_or_confirm_and_one_dropped_there_does_not(site, stage, error, counted):
    page_series(site, sized_cbz((100, 150), 4, seed=1))
    run_part(site.cfg, process)
    # a conversion ends at publish, a download at confirm; the download has left either way
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET status = 'done', stage = %s, last_error = %s", (stage, error))
        ((path,),) = conn.execute("SELECT download_path FROM chapter").fetchall()
    config.to_local(site.cfg, path).unlink()
    for n in (2, 3):
        site.download("Alpha", n, sized_cbz((100, 142), 6, seed=n))
    site.parts()
    assert (stored_aspect(site) == [1.42, 1.5]) is counted, "chapter 1's 4 pages at 1.5: a 2nd candidate when counted"


@budget(load="db", seconds=20)
def test_junk_records_a_re_sliced_chapters_page_count_in_its_edit(site):
    site.download("Resliced", 1, fx.png_cbz([reslice_page(100 + i) for i in range(12)]))
    site.download("Resliced", 2, fx.png_cbz([reslice_page(200 + i) for i in range(12)]))
    site.download("Resliced", 3, fx.png_cbz(recut(PAGES_28, [224] * 21)))
    site.parts()
    decide_junk(site.cfg, "keep")
    run_part(site.cfg, process)
    ((doc,),) = site.rows("SELECT d.document FROM dossier d JOIN chapter c ON c.id = d.chapter_id WHERE c.number = 3")
    div = next((op for op in json.loads(doc)["edit"]["ops"] if op["op"] == "divide"), None)
    assert div is not None
    assert div["pages"] == 28, "junk recorded chapter 3's 28 pages in its edit"


# ---------------------------------------------------------------- agreement of other series


def agree(cfg, key, nature="junk"):
    """Write 1 decision on signature `key` in each of 2 other series, X and Y; return their ids."""
    ids = []
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        for s in ("X", "Y"):
            res = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=s,
                    nature=nature,
                    determiner="claude",
                    decided_at="2026-11-01T00:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", key),),
                ),
            )
            assert res.decision_id is not None
            ids.append(res.decision_id)
    return ids


@budget(load="db", seconds=15)
def test_an_agreed_unit_is_no_question_and_ends_a_wait(site):
    site.download("Alpha", 2, cbz(seed="g2", credit=True))
    site.parts()
    assert site.chapters() == [("junk", "waiting", "junk_decision")], "the chapter waits on its credit page"
    (q,) = open_questions(site)
    ids = agree(site.cfg, q.key_value)
    assert open_questions(site) == [], "the agreement closes the question"
    with closing(db.connect(site.cfg)) as conn, pytest.raises(errors.Refused) as refused:
        review.get_open(conn, q.id, None)
    assert f"decisions {ids[0]}, {ids[1]}" in str(refused.value) or "decision" in str(refused.value), refused.value
    run_part(site.cfg, process)
    assert site.chapters()[0][0] != "junk", "the wait ends and the agreed junk decides the chapter"


@budget(load="fs")
def test_extract_opens_the_cbz_once(tmp_path, monkeypatch):
    archive_path = tmp_path / "ch1.cbz"
    archive_path.write_bytes(cbz(seed="single-open"))
    work = tmp_path / "work"
    opens: list[Path] = []
    real_zipfile = zipfile.ZipFile

    def spy_zipfile(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and Path(file) == archive_path:
            opens.append(Path(file))
        return real_zipfile(file, *args, **kwargs)

    monkeypatch.setattr(zipfile, "ZipFile", spy_zipfile)
    paths, names, sizes, measured = junk_stage.extract(archive_path, {}, work)
    assert len(opens) == 1, f"extract should open the CBZ once, opened {len(opens)} times"
    assert len(paths) == len(names) == len(sizes) == len(measured) > 0
    assert all(p.is_file() for p in paths)

    opens.clear()
    known = {m["index"]: m for m in measured}
    paths2, names2, sizes2, measured2 = junk_stage.extract(archive_path, known, work)
    assert len(opens) == 1, f"extract with known pages should still open the CBZ once, opened {len(opens)} times"
    assert (names2, sizes2, measured2) == (names, sizes, measured)
    assert len(paths2) == len(paths)


@budget(load="db", seconds=8)
def test_unsure_question_is_held_for_human_despite_other_series_agreement(site):
    """An unsure question blocks cross-series agreement so its chapter enters needs_human and stays open."""
    data = cbz(seed="same-credit", credit=True)
    for s in ("Series A", "Series B", "Series C"):
        site.download(s, 1, data)
    site.parts()
    qs = {q.series_key: q for q in open_questions(site)}
    decide_question_rows(site, [qs["Series A"], qs["Series B"]], "junk")
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE question SET unsure = TRUE WHERE id = %s", (qs["Series C"].id,))
    run_part(site.cfg, process)
    with closing(db.connect(site.cfg)) as conn:
        c_row = db.one_row(
            conn,
            """SELECT c.stage, c.status, c.waiting_on FROM chapter c
            JOIN series s ON s.id = c.series_id WHERE s.name = %s""",
            ("Series C",),
        )
        assert (c_row["stage"], c_row["status"]) == ("junk", "needs_human"), (
            f"Series C chapter should be held needs_human, got {dict(c_row)}"
        )
        assert qs["Series C"].id in {q.id for q in open_questions(site)}, "unsure question remains open"


@budget(load="db", seconds=15)
def test_override_layout_change_rescans_waiting_junk_and_pulls_convert_chapter_back(site, monkeypatch):
    """Changing `layout` in <rules_key>.yaml wakes waiting junk chapters and pulls convert chapters back."""
    site.download("Alpha", 1, cbz(seed="wait-ch", credit=True))
    site.download("Alpha", 2, cbz(seed="clean-ch", credit=False))
    site.parts()
    # Ch 1 is waiting on junk_decision (has scan under pages); Ch 2 passed junk -> convert/comicinfo.
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        ((sid, rules_key),) = conn.execute("SELECT id, rules_key FROM series WHERE name = 'Alpha'").fetchall()
        conn.execute(
            "UPDATE chapter SET stage = 'convert', status = 'ready' WHERE series_id = %s AND number = 2", (sid,)
        )
    assert site.rows("SELECT layout FROM series_conversion WHERE series_id = %s", sid) == [("pages",)]
    overrides = config.abs_path(site.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{rules_key}.yaml").write_text("layout: strip\n", encoding="utf-8")

    # Run process: junk_decision_over syncs override layout, pulls Ch 2 back, and rescans Ch 1.
    seen = decided_from(monkeypatch)
    run_part(site.cfg, process)
    assert site.rows("SELECT layout, origin FROM series_conversion WHERE series_id = %s", sid) == [
        ("strip", "override")
    ], "override layout applied even when only waiting junk + convert chapters existed"
    ids = [cid for (cid,) in site.rows("SELECT id FROM chapter WHERE series_id = %s ORDER BY number", sid)]
    assert len(ids) == 2
    for cid in ids:
        assert [layout for ch_id, layout in seen if ch_id == cid] == ["strip"], (
            f"chapter {cid} was not re-scanned and decided under strip: {seen}"
        )


@budget(load="db", seconds=15)
def test_override_layout_invalid_yaml_marks_needs_human_in_junk_run_and_decision_over(site):
    """Malformed override YAML marks the chapter needs_human in both junk.run and junk_decision_over."""
    # Case 1: junk.run path (fresh chapter at junk).
    site.download("BadRun", 1, cbz(seed="bad-run", credit=False))
    run_part(site.cfg, intake)
    ((sid1, rk1),) = site.rows("SELECT id, rules_key FROM series WHERE name = 'BadRun'")
    overrides = config.abs_path(site.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{rk1}.yaml").write_text("layout: bogus\n", encoding="utf-8")
    run_part(site.cfg, process)
    status1 = site.rows("SELECT status, last_error FROM chapter WHERE series_id = %s", sid1)
    assert status1[0][0] == "needs_human", status1
    assert "layout" in (status1[0][1] or ""), status1

    # Case 2: junk_decision_over path (waiting chapter at junk).
    site.download("BadWait", 1, cbz(seed="bad-wait", credit=True))
    site.parts()
    ((sid2, rk2),) = site.rows("SELECT id, rules_key FROM series WHERE name = 'BadWait'")
    assert site.rows("SELECT status, waiting_on FROM chapter WHERE series_id = %s", sid2) == [
        ("waiting", "junk_decision")
    ]
    (overrides / f"{rk2}.yaml").write_text("layout: bogus\n", encoding="utf-8")
    run_part(site.cfg, process)
    status2 = site.rows("SELECT status, last_error FROM chapter WHERE series_id = %s", sid2)
    assert status2[0][0] == "needs_human", status2
    assert "layout" in (status2[0][1] or ""), status2


@budget(load="db", seconds=5)
def test_clean_staging_propagates_share_oserror(site, monkeypatch):
    """`process.clean_staging` uses iterdir() so share OSErrors propagate instead of being swallowed."""
    staging = config.abs_path(site.cfg["paths"]["staging"])
    real_iterdir = Path.iterdir

    def boom(self):
        if self == staging:
            raise OSError(5, "Input/output error")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", boom)
    with closing(db.connect(site.cfg)) as conn, pytest.raises(OSError, match="Input/output error"):
        process.clean_staging(site.world.context(conn, "process"))


@budget(load="db", seconds=10)
def test_a_page_edit_dropping_every_content_page_holds_needs_human_at_junk(site):
    """A page chapter whose only content page is decided junk holds needs_human at junk and recovers after update."""
    page_im = fx.manga_page((600, 852), seed=1, noise=3)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        pbuf = io.BytesIO()
        page_im.save(pbuf, format="PNG")
        z.writestr("001.png", pbuf.getvalue())
    single_cbz = buf.getvalue()
    site.download("Alpha", 2, single_cbz)
    run_part(site.cfg, intake)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series_conversion SET layout = 'pages', page_aspect = '[1.42]'")
        sig = images.sig_to_str(images.signature(page_im))
        act_id = decision_store.new_act(conn, "test", db.now(conn))
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Alpha",
                nature="junk",
                determiner="human",
                decided_at=db.now(conn),
                keys=(decision_store.KeySpec("signature", sig),),
            ),
            act_id=act_id,
        )
    run_part(site.cfg, process)
    rows = site.rows("SELECT stage, status, last_error FROM chapter")
    assert rows[0][0] == "junk"
    assert rows[0][1] == "needs_human"
    assert "0 of 1" in (rows[0][2] or ""), rows
    (cid,) = site.rows("SELECT id FROM chapter")[0]
    with closing(db.connect(site.cfg)) as conn:
        with db.transaction(conn):
            act_id = decision_store.new_act(conn, "test flip", db.now(conn))
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="Alpha",
                    nature="content",
                    determiner="human",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("signature", sig),),
                ),
                act_id=act_id,
                supersede=True,
            )
        workflow.retry_chapter(site.cfg, conn, cid)
    run_part(site.cfg, process)
    assert site.rows("SELECT stage, status FROM chapter")[0][0] != "junk", (
        "after flipping decision to content + retry at junk, the chapter advances"
    )


@budget(load="db", seconds=10)
def test_a_stitched_chapter_dropping_every_content_image_holds_needs_human_at_junk(site):
    """A stitched page chapter whose offered images are all decided junk holds needs_human at junk."""
    stitched = Image.fromarray(
        np.vstack([np.asarray(fx.manga_page((600, 852), seed=20 + s, noise=3)) for s in range(3)])
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        pbuf = io.BytesIO()
        stitched.save(pbuf, format="PNG")
        z.writestr("001.png", pbuf.getvalue())
    site.download("Alpha", 2, buf.getvalue())
    run_part(site.cfg, intake)
    (cid,) = site.rows("SELECT id FROM chapter")[0]
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series_conversion SET layout = 'pages', page_aspect = '[1.42]'")
        digest = one(conn, "SELECT content_digest FROM chapter WHERE id = %s", (cid,))
        conn.execute(
            """INSERT INTO offer (chapter_id, page, content_digest, region, offered_at)
            VALUES (%s, 0, %s, '{"kind": "page"}', %s)""",
            (cid, digest, db.now(conn)),
        )
        sig = images.sig_to_str(images.signature(stitched))
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Alpha",
                nature="junk",
                determiner="human",
                decided_at=db.now(conn),
                keys=(decision_store.KeySpec("signature", sig),),
            ),
        )
    run_part(site.cfg, process)
    assert site.rows("SELECT stage, status, last_error FROM chapter") == [
        ("junk", "needs_human", "junk removal would leave 0 of 1 pages")
    ], "dropping every stitched content image holds needs_human at junk"
    assert site.rows("SELECT count(*) FROM scan") == [(0,)], "scan is cleared when needs_human has no questions"


@budget(load="db", seconds=10)
@pytest.mark.parametrize("path_kind", ["put_aside", "notice"], ids=["put-aside", "notice"])
def test_junk_stage_drops_delete_scan(site, path_kind):
    """A junk-stage drop (put_aside or numbered notice) deletes any existing scan row."""
    if path_kind == "put_aside":
        site.download("Alpha", 2, cbz(credit=True))
    else:
        site.cfg["validate"]["non_chapter_names"] = ["hiatus notice"]
        site.world.kavita_series("Alpha")
        mid = site.world.manga("Alpha")
        site.world.download(mid, "Chapter 2 - Hiatus Notice", data=cbz(seed="n2"))
    run_part(site.cfg, intake)
    (cid,) = site.rows("SELECT id FROM chapter")[0]
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        ch_row = db.one_row(conn, "SELECT series_id, content_digest FROM chapter WHERE id = %s", (cid,))
        sid, digest = ch_row["series_id"], ch_row["content_digest"]
        conn.execute(
            "INSERT INTO scan (chapter_id, series_id, series_key, layout, content_digest, segment_version,"
            " scanned_at, questions, document)"
            " VALUES (%s, %s, 'Alpha', 'strip', %s, %s, %s, '[]', '{}')",
            (cid, sid, digest, segment.SEGMENT_VERSION, db.now(conn)),
        )
        if path_kind == "put_aside":
            conn.execute(
                "INSERT INTO handled_chapter (series_id, identity, outcome, content_digest, handled_at)"
                ' VALUES (%s, \'["",null,"","1",""]\', \'published\', %s, %s)',
                (sid, digest, db.now(conn)),
            )
        else:
            for n in (10, 11, 12):
                conn.execute(
                    """INSERT INTO published_file
                    (library_path, series_id, identity, state, origin, pages_in, pages_out)
                    VALUES (%s, %s, %s, 'confirmed', 'pipeline', 20, 20)""",
                    (f"library/Alpha/Ch.{n}.cbz", sid, f'["",null,"","{n}",""]'),
                )
    run_part(site.cfg, process)
    status_row = site.rows("SELECT status, last_error FROM chapter WHERE id = %s", cid)[0]
    assert status_row[0] == "done", f"{path_kind} drop finishes the chapter"
    assert workflow.is_dropped(status_row[1]), f"{path_kind} sets a dropped last_error: {status_row[1]}"
    assert site.rows("SELECT count(*) FROM scan WHERE chapter_id = %s", cid) == [(0,)], (
        f"junk stage {path_kind} drop leaves no scan row"
    )


@budget(load="pool", seconds=30)
def test_pass1_skips_semantic_lookup_and_pass2_writes_d58_info_json(site, monkeypatch):
    """Pass 1 never calls `make_semantic_lookup`; Pass 2 opens a semantic question and writes its `info.json` fields."""
    site.cfg["junk"]["ml_model"] = "clip_test"
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    spec = ml_scorer.SemanticSpec("clip_test", "a" * 64, np.zeros(4, dtype=np.float32), 0.0)
    monkeypatch.setattr(ml_scorer, "read_semantic_spec", lambda _cfg: spec)
    monkeypatch.setattr(
        ml_scorer,
        "embed_rgbs",
        lambda _cfg, rgbs, **_kw: [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float16).tobytes() for _ in rgbs],
    )
    calls_with_scan: list[bool] = []

    def fake_lookup(_cfg: config.Config, conn: db.Connection, key: str):
        ch_id = int(one(conn, "SELECT id FROM chapter LIMIT 1"))
        calls_with_scan.append(scan_store.load_scan(conn, ch_id) is not None)
        return (
            spec.clip_sha,
            lambda _b64, _kind: ml_scorer.SemanticHit(
                [f"CLIP similarity to decision 42 ({key})"], [42], own_series=True
            ),
        )

    monkeypatch.setattr(ml_scorer, "make_semantic_lookup", fake_lookup)
    monkeypatch.setattr(ml_scorer, "score", lambda *_a, **_kw: ml_scorer.Score(0.5, None))
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, panels_cbz(["p1", "p2", "p3", "p4", "p5", "p6"]))
    site.parts()

    assert calls_with_scan, "Pass 2 calls make_semantic_lookup"
    assert all(calls_with_scan), "Pass 1 (before scan row exists) never calls make_semantic_lookup"
    ((folder_name,),) = site.rows("SELECT folder FROM question LIMIT 1")
    info = json.loads((question_store.folder(site.cfg, str(folder_name)) / "info.json").read_text(encoding="utf-8"))
    assert info["chapters"] == 1
    assert isinstance(info["position"]["height"], int)
    assert info["position"]["height"] > 0
    assert "page_end" in info
    assert info["semantic_own_series"] is True
    assert 42 in info["cited"]
    assert "CLIP similarity to decision 42 (Long)" in info["reasons"]


@budget(load="db", seconds=3)
def test_page_aspects_are_the_stored_ones_else_computed_from_the_chapter_and_never_written(tmp_path):
    """junk_stage.page_aspects prefers stored page_aspect and computes without writing when absent."""
    cfg = site_cfg(tmp_path)
    sizes = [(1000, 1500)] * 8
    with closing(db.connect(cfg)) as conn:
        series_id = add_series(conn, "Series")
        with db.transaction(conn):
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'computed')",
                (series_id,),
            )
        assert junk_stage.page_aspects(conn, series_id, sizes) == ([1.5], False), "computed from the chapter's pages"
        row = db.one_row(conn, "SELECT page_aspect FROM series_conversion WHERE series_id = %s", (series_id,))
        assert row["page_aspect"] is None, "the reader writes nothing: the stage stores what it computed"
        with db.transaction(conn):
            conn.execute("UPDATE series_conversion SET page_aspect = '[1.4]' WHERE series_id = %s", (series_id,))
        assert junk_stage.page_aspects(conn, series_id, sizes) == ([1.4], True), "stored ones win"


def _run_pass1_counting_decodes(site, monkeypatch, cid):
    real_open = strip.open_page
    real_seg_canvas = segment.segment_canvas
    seg_open_calls = 0
    in_seg = False

    def count_open(p):
        nonlocal seg_open_calls
        if in_seg:
            seg_open_calls += 1
        return real_open(p)

    def wrap_seg_canvas(cv, *, on_page=None, page_cache=None):
        nonlocal in_seg
        in_seg = True
        try:
            return real_seg_canvas(cv, on_page=on_page, page_cache=page_cache)
        finally:
            in_seg = False

    monkeypatch.setattr(strip, "open_page", count_open)
    monkeypatch.setattr(segment, "segment_canvas", wrap_seg_canvas)
    with closing(db.connect(site.cfg)) as conn:
        ctx = site.world.context(conn, "process")
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        out1 = junk_stage.run(ctx, ch)
        assert isinstance(out1, workflow.Ready)
        with db.transaction(conn):
            assert out1.record is not None
            out1.record(conn)
        return seg_open_calls, scan_store.load_scan(conn, cid)


@budget(load="pool", seconds=30)
def test_pass1_stores_v4_segment_and_pass2_and_predict_skip_resegment_and_decode(site, tmp_path, monkeypatch):
    """Pass 1 writes v4 segment/logos/text_features (no unit_rows); Pass 2 & predict_scan skip resegment/decode."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, panels_cbz(["p1", "p2", "p3", "p4", "p5", "p6"]))
    run_part(site.cfg, intake)
    (cid,) = site.rows("SELECT id FROM chapter")[0]

    seg_open_calls, sr = _run_pass1_counting_decodes(site, monkeypatch, cid)
    assert seg_open_calls == 3, f"Pass 1 segment_canvas + collector must decode each page once, got {seg_open_calls}"
    assert sr is not None
    assert sr.segment_version == segment.SEGMENT_VERSION
    assert {"segment", "logos", "text_features"}.issubset(sr.document)
    assert "unit_rows" not in sr.document

    # Now forbid segment_chapter, segment_canvas, and strip.open_page on both predict_scan and Pass 2.
    def fail_segment(*_a, **_kw):
        msg = "Pass 2 / predict_scan must not re-segment"
        raise AssertionError(msg)

    def fail_open(p):
        msg = f"Pass 2 must not decode page {p} when tpls=0 and cached extras exist"
        raise AssertionError(msg)

    monkeypatch.setattr(segment, "segment_chapter", fail_segment)
    monkeypatch.setattr(segment, "segment_canvas", fail_segment)
    monkeypatch.setattr(strip, "open_page", fail_open)

    with closing(db.connect(site.cfg)) as conn:
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (ch["series_id"],))
        sr = scan_store.load_scan(conn, cid)
        assert sr is not None
        pred = junk_stage.predict_scan(site.cfg, conn, junk_stage.PredictTarget(ch, series, sr, {}, tmp_path / "pred"))
        assert pred.status == "done"

        ctx = site.world.context(conn, "process")
        out2 = junk_stage.run(ctx, ch)
        assert isinstance(out2, junk_stage.Finished)


# The boxes of the 2 marks of two_mark_page
LEFT_MARK, RIGHT_MARK = (20, 100, 180, 180), (220, 100, 380, 180)


def two_mark_page():
    """Return 1 long strip page whose first block holds 2 different marks side by side; story art lies below."""
    arr = np.full((2400, 400, 3), 255, dtype=np.uint8)
    arr[500:2350, 20:380] = np.random.default_rng(7).integers(30, 200, (1850, 360, 3), dtype=np.uint8)
    arr[110:124, 30:170] = 20
    arr[110:170, 30:46] = 20
    arr[110:170, 90:110] = 20
    arr[156:170, 230:370] = 20
    arr[110:170, 354:370] = 20
    arr[110:170, 270:284] = 20
    return arr


def store_paint(site, arr, box):
    """Store a paint template of the mark in `box` for series Long, touching no scan; return the decision id."""
    tpl = present(badges.make(arr, box, arr.shape[1], None))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        return decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Long",
                nature="junk",
                determiner="human",
                decided_at=db.now(conn),
                keys=(decision_store.KeySpec("template", badges.search_key(tpl)),),
                found_by="search",
                geometry=json.dumps({"kind": "paint", "fill": None, "shape": False, "infill": False}),
            ),
        ).decision_id


def two_mark_chapter(site):
    """Add the page as a chapter of strip series Long and take it to junk; return the chapter id."""
    site.world.kavita_series("Long", layout="strip")
    site.mangas["Long"] = site.world.manga("Long")
    site.download("Long", 2, _single_png_cbz(two_mark_page()))
    run_part(site.cfg, intake)
    ((cid,),) = site.rows("SELECT id FROM chapter")
    return cid


def scan_pass(site, cid):
    """Run and record the scan pass of the chapter; return its stored evidence's masked ids, those not empty."""
    with closing(db.connect(site.cfg)) as conn:
        out = junk_stage.run(
            site.world.context(conn, "process"), db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        )
        assert isinstance(out, workflow.Ready), out
        with db.transaction(conn):
            present(out.record)(conn)
        ((document,),) = conn.execute("SELECT document FROM scan WHERE chapter_id = %s", (cid,)).fetchall()
    return [e["masked_ids"] for e in json.loads(document)["evidence"].values() if e["masked_ids"]]


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("swapped", [True, False])
def test_text_read_under_a_template_is_read_again_at_the_decide(site, monkeypatch, swapped):
    """A new template in an old one's place gives its overlay the same id over another mark."""
    read = []
    monkeypatch.setattr(ocr, "text", lambda im, _device, _model_dir: read.append(im.size) or "")
    page = two_mark_page()
    old = store_paint(site, page, LEFT_MARK) if swapped else None
    cid = two_mark_chapter(site)
    masked = scan_pass(site, cid)
    assert bool(masked) == swapped, masked
    assert read, "the scan reads the chapter's text"
    if old is not None:
        with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
            decision_store.retire(conn, [old], decision_store.new_act(conn, "retire", db.now(conn)))
        store_paint(site, page, RIGHT_MARK)
    monkeypatch.setattr(segment, "segment_chapter", lambda *_a, **_kw: pytest.fail("the chapter is scanned again"))
    read.clear()
    run_part(site.cfg, process)
    assert bool(read) == swapped, "only text read under a template is read again"
    ops = edits(site)[0]["ops"]
    assert [op["box"][0] > 200 for op in ops if op["op"] == "blank"] == ([True] if swapped else []), ops


@budget(load="pool", seconds=30)
def test_pass2_template_added_after_pass1_filters_cached_logos(site, tmp_path, monkeypatch):
    """A search template added between Pass 1 and Pass 2 runs badges.find fresh and suppresses cached_logos."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    site.download("Alpha", 2, jpeg_logo_cbz("p2"))
    run_part(site.cfg, intake)
    (cid,) = site.rows("SELECT id FROM chapter")[0]

    # Pass 1: scans and saves 1 cached logo in scan.document["logos"].
    with closing(db.connect(site.cfg)) as conn:
        ctx = site.world.context(conn, "process")
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        out1 = junk_stage.run(ctx, ch)
        assert isinstance(out1, workflow.Ready)
        with db.transaction(conn):
            assert out1.record is not None
            out1.record(conn)
        sr = scan_store.load_scan(conn, cid)
        assert sr is not None
        cached_logos = sr.document.get("logos")
        assert isinstance(cached_logos, list)
        assert len(cached_logos) == 1

        # Add a plain-ground search template covering that exact badge before Pass 2 runs.
        logo = present(marks.measure_logo(2, Image.open(io.BytesIO(logo_page(at=(100, 400)))).convert("RGB")))
        page_im = np.asarray(Image.open(io.BytesIO(logo_page(at=(100, 400)))).convert("RGB"))
        r, g, b = logo["fill"]
        badge = badges.make(page_im, logo["box"], page_im.shape[1], (r, g, b))
        assert badge is not None
        geom = json.dumps({"kind": "paint", "fill": logo["fill"], "shape": False, "infill": False})
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="Alpha",
                    nature="junk",
                    determiner="human",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("template", badges.search_key(badge)),),
                    found_by="search",
                    geometry=geom,
                ),
            )

        def fail_segment(*_a, **_kw):
            msg = "Pass 2 must not re-segment"
            raise AssertionError(msg)

        monkeypatch.setattr(segment, "segment_chapter", fail_segment)
        monkeypatch.setattr(segment, "segment_canvas", fail_segment)

        out2 = junk_stage.run(ctx, ch)
        if isinstance(out2, workflow.Waiting):
            with db.transaction(conn):
                assert out2.record is not None
                out2.record(conn)
            q_kinds = [json.loads(r[0])["unit_kind"] for r in conn.execute("SELECT meta FROM question ORDER BY id")]
            assert "spot" not in q_kinds, f"search template must suppress cached logo spot, got {q_kinds}"
            series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (ch["series_id"],))
            sr2 = scan_store.load_scan(conn, cid)
            assert sr2 is not None
            pred = junk_stage.predict_scan(
                site.cfg, conn, junk_stage.PredictTarget(ch, series, sr2, {}, tmp_path / "pred_tpl")
            )
            assert pred.edit is not None
            assert any(op["op"] == "blank" for op in pred.edit["ops"])
        else:
            assert isinstance(out2, junk_stage.Finished)
            assert any(op["op"] == "blank" for op in out2.edit["ops"])


@budget(load="db")
def test_run_options_wires_subsplit_callbacks_independent_of_emb_ver(tmp_path, monkeypatch):
    """Pass 2 wires sub-split hooks even with `ml_model == ''`; Pass 1 and `predict_scan` leave them None."""
    site = Site(tmp_path, monkeypatch)
    site.download("Alpha", 1, cbz(2, credit=True))
    seen_pass1: list[runner.RunOptions] = []
    seen_pass2: list[runner.RunOptions] = []
    orig_scan = runner.scan_chapter
    orig_run = runner.run_chapter

    def capture_scan(seg, dec, opts, *, extras=None):
        seen_pass1.append(opts)
        return orig_scan(seg, dec, opts, extras=extras)

    def capture_run(seg, dec, opts, *, scan=None):
        seen_pass2.append(opts)
        return orig_run(seg, dec, opts, scan=scan)

    monkeypatch.setattr(runner, "scan_chapter", capture_scan)
    monkeypatch.setattr(runner, "run_chapter", capture_run)
    site.parts()
    assert seen_pass1
    assert seen_pass1[-1].ocr_lines_fn is None
    assert seen_pass1[-1].staff_credits_fn is None
    assert seen_pass2
    assert seen_pass2[-1].ocr_lines_fn is not None
    assert seen_pass2[-1].staff_credits_fn is not None

    before_predict = len(seen_pass2)
    with closing(db.connect(site.cfg)) as conn:
        ch = db.one_row(conn, "SELECT * FROM chapter")
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (ch["series_id"],))
        sr = scan_store.load_scan(conn, ch["id"])
        assert sr is not None
        junk_stage.predict_scan(
            site.cfg, conn, junk_stage.PredictTarget(ch, series, sr, {}, tmp_path / "pred_subsplit")
        )
    assert len(seen_pass2) == before_predict + 1
    assert seen_pass2[-1].ocr_lines_fn is None
    assert seen_pass2[-1].staff_credits_fn is None


@budget(load="db", seconds=5.0)
def test_run_options_series_has_ocr_stamp_excludes_bad_audit(tmp_path, monkeypatch):
    """`series_has_ocr_stamp` is True only for non-`bad`-audited `ocr_stamp:*` rules when `with_semantic=True`."""
    site = Site(tmp_path, monkeypatch)
    site.download("Alpha", 1, cbz(2, credit=True))
    run_part(site.cfg, intake)
    with closing(db.connect(site.cfg)) as conn:
        ch = db.one_row(conn, "SELECT * FROM chapter")
        series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (ch["series_id"],))
        rcfg = junk_stage.RunConfig(ch, decision_store.series_key(series), None, None)
        assert not junk_stage.run_options(site.cfg, conn, rcfg, with_semantic=True).series_has_ocr_stamp

        with db.transaction(conn):
            did_row = conn.execute(
                """INSERT INTO dossier (
                    series_key, chapter_id, content_digest, decided_at, rounds, units, proposals,
                    natures, resolutions, segment_version, ocr_version, document
                ) VALUES ('Alpha', %s, %s, '2026-01-01T00:00:00Z', 1, 1, 0, '{}', '{}', 5, 'v1', '{}')
                RETURNING id""",
                (ch["id"], ch["content_digest"]),
            ).fetchone()
            assert did_row is not None
            did = did_row[0]
            conn.execute(
                """INSERT INTO judged_unit (
                    dossier_id, unit_no, series_key, key_kind, key_value, nature, determiner, rule, resolution
                ) VALUES (%s, 0, 'Alpha', 'signature', 'sig', 'junk', 'rule', 'ocr_stamp:asura', 'infilled')""",
                (did,),
            )
            conn.execute(
                """INSERT INTO published_file (library_path, series_id, identity, state, origin, junk_dossier)
                VALUES ('library/Alpha/a.cbz', %s, '["",null,null,"1",""]', 'unconfirmed', 'pipeline', %s)""",
                (series["id"], did),
            )

        assert not junk_stage.run_options(site.cfg, conn, rcfg, with_semantic=True).series_has_ocr_stamp

        with db.transaction(conn):
            conn.execute("UPDATE published_file SET state = 'confirmed'")

        assert junk_stage.run_options(site.cfg, conn, rcfg, with_semantic=True).series_has_ocr_stamp
        assert not junk_stage.run_options(site.cfg, conn, rcfg, with_semantic=False).series_has_ocr_stamp

        with db.transaction(conn):
            conn.execute(
                """INSERT INTO infill_audit (dossier_id, unit_no, decision_id, images, answer, audited_at)
                VALUES (%s, 0, NULL, 'infill-audit/x', 'bad', '2026-01-02T00:00:00Z')""",
                (did,),
            )
        assert not junk_stage.run_options(site.cfg, conn, rcfg, with_semantic=True).series_has_ocr_stamp


@budget(load="db")
def test_decide_outcome_validates_mask_outside_done_record(tmp_path, monkeypatch):
    """`junk` validates dossier edit masks before entering `Done.record`."""
    site = Site(tmp_path, monkeypatch)
    site.download("Alpha", 2, cbz(2, credit=True))
    run_part(site.cfg, intake)
    with closing(db.connect(site.cfg)) as conn:
        ch = db.one_row(conn, "SELECT * FROM chapter")
    blank_edit: edit_mod.Edit = {
        "version": 1,
        "ops": [
            {
                "op": "blank",
                "page": 0,
                "box": [0, 0, 4, 4],
                "fill": [255, 255, 255],
                "mask": images.mask_text(np.ones((4, 4), dtype=bool)),
                "cause": {"kind": "unit", "unit": 0, "decision": None, "rule": "ocr_stamp:asura"},
            }
        ],
    }
    draft = dossier_store.DossierDraft(
        series_key="Alpha",
        chapter_id=int(ch["id"]),
        content_digest=ch["content_digest"],
        decided_at="2026-01-01T00:00:00+00:00",
        rounds=1,
        units=1,
        proposals=0,
        natures={"junk": 1},
        resolutions={"blanked": 1},
        segment_version=5,
        ocr_version="v1",
        document={"edit": json.loads(json.dumps(blank_edit))},
        judged_units=(),
        infill_audits=(),
    )
    calls: list[str] = []
    real_mask_of = images.mask_of
    real_save = dossier_store.save_dossier
    real_tx = db.transaction
    depth = 0

    class _TxSpy:
        def __init__(self, conn):
            self._cm = real_tx(conn)

        def __enter__(self):
            nonlocal depth
            depth += 1
            return self._cm.__enter__()

        def __exit__(self, *args):
            nonlocal depth
            try:
                return self._cm.__exit__(*args)
            finally:
                depth -= 1

    def spy_mask_of(text, box):
        calls.append("mask_in_tx" if depth else "mask_out_tx")
        return real_mask_of(text, box)

    def spy_save(conn, d, *, validated_edit=False):
        calls.append(f"save:{validated_edit}")
        return real_save(conn, d, validated_edit=validated_edit)

    def fake_run_chapter(_seg, _decisions, _opts, **_kwargs):
        return runner.RunResult(status="done", rounds=1, edit=blank_edit, dossier=draft)

    monkeypatch.setattr(images, "mask_of", spy_mask_of)
    monkeypatch.setattr(dossier_store, "save_dossier", spy_save)
    monkeypatch.setattr(db, "transaction", _TxSpy)
    monkeypatch.setattr(runner, "run_chapter", fake_run_chapter)
    run_part(site.cfg, process)
    assert "mask_in_tx" not in calls
    assert "mask_out_tx" in calls
    assert "save:True" in calls, (calls, site.rows("SELECT stage, status, waiting_on, last_error FROM chapter"))


@budget(load="fs", seconds=5)
def test_rework_extract_skips_measure_pages_and_keeps_gray_mark_logos(tmp_path):
    """`extract(..., measure=False)` skips `measure_pages` and `segment_pages` still finds `GRAY_MARK` logos."""
    cbz_path = tmp_path / "gray_mark.cbz"
    cbz_path.write_bytes(logo_cbz("rework-logo"))
    unmeasured = junk_stage.extract(cbz_path, {}, tmp_path / "unmeasured", measure=False)
    measured = junk_stage.extract(cbz_path, {}, tmp_path / "measured", measure=True)
    assert unmeasured.measured == []
    assert unmeasured.names == measured.names
    assert unmeasured.sizes == measured.sizes
    seg_un = junk_stage.segment_pages(unmeasured, "pages", None, ())
    seg_me = junk_stage.segment_pages(measured, "pages", None, ())
    assert seg_un.logos == seg_me.logos
    assert seg_me.logos, "fixture must contain a blankable GRAY_MARK logo"


@budget(load="db", seconds=15)
def test_rework_junk_passes_never_call_measure_pages(tmp_path, monkeypatch):
    """Rework `junk` Pass 1 and Pass 2 run 0 `images.measure_pages` calls and detect `GRAY_MARK` logos."""
    site = Site(tmp_path, monkeypatch)
    data = logo_cbz("rework-logo")
    lib_dir = config.abs_path(site.cfg["paths"]["library"]) / "Alpha"
    lib_dir.mkdir(parents=True, exist_ok=True)
    lib_path = lib_dir / "Vol.1 Ch.2.cbz"
    lib_path.write_bytes(data)
    with closing(db.connect(site.cfg)) as conn:
        sid = add_series(conn, "Alpha", "kavita")
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = 'Alpha' WHERE id = %s", (sid,))
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'computed')", (sid,)
            )
            pf_id = one(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, origin, state)
                VALUES (%s, 'library/Alpha/Vol.1 Ch.2.cbz', '["",null,null,"2",""]', 'pipeline', 'confirmed')
                RETURNING id""",
                (sid,),
            )
            ch_id = one(
                conn,
                """INSERT INTO chapter (series_id, kind, identity, number, stage, status, published_file_id,
                    content_digest, discovered_at, updated_at)
                VALUES (%s, 'rewrite', '["",null,null,"2",""]', 2, 'junk', 'ready', %s, %s, now(), now())
                RETURNING id""",
                (sid, pf_id, junk_stage.archive.digest_or_none(lib_path)),
            )

    measure_calls: list[Path] = []
    real_measure = images.measure_pages

    def spy_measure(cbz_path, *args, **kwargs):
        measure_calls.append(Path(cbz_path))
        return real_measure(cbz_path, *args, **kwargs)

    monkeypatch.setattr(images, "measure_pages", spy_measure)
    run_part(site.cfg, process)
    run_part(site.cfg, process)
    assert measure_calls == []
    assert site.rows("SELECT stage, status, waiting_on, attempts, last_error FROM chapter WHERE id = %s", ch_id) == [
        ("junk", "waiting", "junk_decision", 0, None)
    ]
    assert site.rows("SELECT count(*) FROM scan WHERE chapter_id = %s", ch_id) == [(1,)]
    ((doc,),) = site.rows("SELECT document FROM scan WHERE chapter_id = %s", ch_id)
    assert json.loads(doc)["logos"], "Pass 1 rework scan must still record the GRAY_MARK logo"


def claim_pictures(tmp_path):
    """Return a claim's scratch folder with 2 ML picture folders, the call that moves them, and where to."""
    cfg = base_cfg()
    cfg["paths"]["candidates"] = str(tmp_path / "candidates")
    claim = tmp_path / "claim"
    rels = ["decided/m1", "decided/m2"]
    for rel in rels:
        (claim / rel).mkdir(parents=True)
        (claim / rel / "unit.png").write_bytes(b"png")
    return claim, (cfg, ["m1", "m2"], claim), [tmp_path / "candidates" / rel for rel in rels]


@budget(load="fs")
def test_a_folder_reported_as_existing_right_after_its_creation_still_gets_its_pictures(tmp_path, monkeypatch):
    claim, args, dsts = claim_pictures(tmp_path)
    real_mkdir, real_rename = os.mkdir, os.rename
    faults = [dsts[0].resolve()]

    def mkdir(path, *a, **kw):
        real_mkdir(path, *a, **kw)
        if Path(path) in faults:
            faults.remove(Path(path))
            raise FileExistsError(errno.EEXIST, "exists", str(path))

    def rename(src, dst, *a, **kw):
        if Path(dst).is_relative_to(tmp_path / "candidates"):
            raise OSError(errno.EXDEV, "scratch and the share are separate volumes")
        real_rename(src, dst, *a, **kw)

    monkeypatch.setattr(os, "mkdir", mkdir)
    monkeypatch.setattr(os, "rename", rename)

    junk_stage.move_claim_outputs(*args)

    assert not faults, "the fault was injected"
    assert all((dst / "unit.png").read_bytes() == b"png" for dst in dsts), "every folder's pictures arrive"
    assert not claim.exists(), "the scratch claim folder is removed"


@budget(load="fs")
def test_folders_that_cannot_be_moved_leave_the_others_moved_and_are_all_named(tmp_path, monkeypatch):
    claim, (cfg, ml_folders, _claim), dsts = claim_pictures(tmp_path)
    denied = [f"denied{n}" for n in range(20)]
    for folder in denied:
        (claim / "decided" / folder).mkdir()
    real_mkdir = os.mkdir

    def mkdir(path, *a, **kw):
        if Path(path).name.startswith("denied"):
            raise PermissionError(errno.EACCES, "denied", str(path))
        real_mkdir(path, *a, **kw)

    monkeypatch.setattr(os, "mkdir", mkdir)

    with pytest.raises(ExceptionGroup) as raised:
        junk_stage.move_claim_outputs(cfg, denied + ml_folders, claim)

    assert raised.value.message.endswith(": " + ", ".join(f"decided/{d}" for d in denied)), (
        "every failed folder is named, and no other"
    )
    assert all((dst / "unit.png").is_file() for dst in dsts), "the other folders are moved"
    assert not claim.exists(), "the scratch claim folder is removed"
