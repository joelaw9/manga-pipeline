"""The 3 part loops run in turn in-process on a world of fakes (SPEC "Parts", "Chapter stages")."""

import copy
import errno
import logging
import os
from contextlib import closing
from pathlib import Path

import pytest

from manga_pipeline import cli, config, db, export, intake, lock, process, redownload, workflow
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.metadata import sources
from manga_pipeline.stages import comicinfo, confirm, junk, publish

from tests.builders import add_chapter, add_series, config_file, present, run_part
from tests.timing import budget
from tests.world import World, cbz, decide_junk


class Site:
    """A World whose fakes every part run gets (from_config patched), with series made on first use."""

    def __init__(self, tmp_path, monkeypatch, **changes):
        """Build the World (config `changes` applied) and patch the client and source builders to return its fakes."""
        self.world = World(tmp_path, **changes)
        self.cfg = self.world.cfg
        self.mangas = {}
        monkeypatch.setattr(suwayomi_client, "from_config", lambda _cfg: self.world.suwayomi)
        monkeypatch.setattr(kavita_client, "from_config", lambda _cfg: self.world.kavita)
        monkeypatch.setattr(sources, "new_sources", lambda: self.world.sources)

    def download(self, series, number, data=None):
        """Add a complete download "Chapter <number>" of series (a Kavita series with bulk Ch.1 and a record)."""
        if series not in self.mangas:
            self.world.kavita_series(series)
            self.mangas[series] = self.world.manga(series)
        return self.world.download(self.mangas[series], f"Chapter {number}", data=data)[1]

    def run_all(self):
        """intake, process, export, then Kavita runs the scans and export confirms."""
        for part in (intake, process, export):
            run_part(self.cfg, part)
        self.world.kavita.run_scans()
        run_part(self.cfg, export)


@pytest.fixture
def site(tmp_path, monkeypatch):
    return Site(tmp_path, monkeypatch)


def rows(cfg, sql, *params):
    with closing(db.connect(cfg)) as conn:
        return [tuple(r) for r in conn.execute(sql, params or None)]  # none: a literal % stays %


def published(cfg):
    """Return the library's pipeline-published files (bulk Ch.1.cbz and records aside), as <series>/<name>."""
    library = config.abs_path(cfg["paths"]["library"])
    files = (p.relative_to(library).as_posix() for p in library.rglob("*.cbz") if p.name != "Ch.1.cbz")
    return sorted(files)


def chapter_of(cfg, path):
    return rows(
        cfg,
        "SELECT stage, status, attempts, last_error, waiting_on FROM chapter WHERE download_path = %s",
        config.to_stored(cfg, path),
    )


@budget(load="db", seconds=6)
def test_parts_in_turn_publish_every_chapter_once_and_remove_the_downloads(site):
    downloads = [site.download(series, n) for series in ("Alpha", "Beta") for n in range(2, 5)]
    site.run_all()
    site.run_all()  # a second round finds nothing new and publishes nothing twice
    assert published(site.cfg) == [f"{s}/Ch.{n}.cbz" for s in ("Alpha", "Beta") for n in range(2, 5)]
    assert not any(p.exists() for p in downloads), "confirm removes each download"
    assert rows(site.cfg, "SELECT DISTINCT stage, status FROM chapter") == [("confirm", "done")]
    assert rows(
        site.cfg,
        "SELECT count(*), count(DISTINCT library_path) FROM published_file"
        " WHERE state = 'confirmed' AND origin = 'pipeline'",
    ) == [(6, 6)]
    staging = config.abs_path(site.cfg["paths"]["staging"])
    assert [p.name for p in staging.iterdir()] == [".pipeline-owner"], "nothing is left in staging"


@budget(load="db", seconds=6)
def test_publish_fails_on_a_malformed_chapter_edit_naming_what_is_wrong(site):
    site.download("Alpha", 2)
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("""UPDATE dossier SET document = '{"edit": {"version": 99, "ops": []}}'""")
    run_part(site.cfg, export)
    ((stage, status, attempts, error, _),) = rows(
        site.cfg, "SELECT stage, status, attempts, last_error, waiting_on FROM chapter"
    )
    assert (stage, status, attempts) == ("publish", "ready", 1), "publish checks the edit it measures junk from"
    assert "EditError:" in error, "the failure names what is wrong with the edit"


@budget(load="db", seconds=3)
def test_waiting_chapter_moves_on_once_its_candidate_is_decided(site):
    held = site.download("Alpha", 2, data=cbz(credit=True))
    site.download("Alpha", 3)
    site.run_all()
    assert published(site.cfg) == ["Alpha/Ch.3.cbz"], "a waiting chapter never holds back the chapters after it"
    assert chapter_of(site.cfg, held)[0][1::3] == ("waiting", "junk_decision")
    site.run_all()
    assert published(site.cfg) == ["Alpha/Ch.3.cbz"], "the wait holds while its candidate is undecided"
    assert decide_junk(site.cfg) == 1, "the credit page is 1 candidate"
    site.run_all()
    assert published(site.cfg) == ["Alpha/Ch.2.cbz", "Alpha/Ch.3.cbz"]


@budget(load="db", seconds=3)
def test_failing_chapter_does_not_stop_the_chapters_after_it(site, monkeypatch):
    bad = site.download("Alpha", 2)
    for n in (3, 4):
        site.download("Alpha", n)
    real = process.STAGES["convert"]

    def convert(ctx, chapter):
        if chapter["download_path"] == config.to_stored(site.cfg, bad):
            msg = "cannot decode page 3"
            raise ValueError(msg)
        return real(ctx, chapter)

    monkeypatch.setitem(process.STAGES, "convert", convert)
    site.run_all()
    assert published(site.cfg) == ["Alpha/Ch.3.cbz", "Alpha/Ch.4.cbz"]
    assert chapter_of(site.cfg, bad) == [("convert", "ready", 1, "ValueError: cannot decode page 3", None)]


@budget(load="db", seconds=2)
def test_new_chapter_of_a_known_series_is_worked_next(site, monkeypatch):
    cfg = site.cfg
    with closing(db.connect(cfg)) as conn:
        big = add_series(conn, "Big new series", "new")
        for n in range(50):
            add_chapter(conn, big, f"big{n:02}", "junk", "2026-01-01T00:00:00+00:00", number=1)
        known = add_series(conn, "Ongoing", "kavita")
    order = []

    def recording_junk(ctx, chapter):
        order.append(chapter["identity"])
        if len(order) == 1:  # the new chapter arrives while process works the big series
            add_chapter(ctx.conn, known, "ongoing-ch9", "junk", number=1)
        return workflow.Done()

    monkeypatch.setitem(process.STAGES, "junk", recording_junk)
    monkeypatch.setitem(process.STAGES, "convert", lambda _ctx, _chapter: workflow.Done())
    run_part(cfg, process)
    assert order[:3] == ["big00", "ongoing-ch9", "big01"], "process picks again by priority after every chapter"
    assert len(order) == 51


@budget(load="db", seconds=3)
def test_out_of_scope_series_is_untouched_by_every_part(tmp_path, monkeypatch):
    site = Site(tmp_path, monkeypatch, series={"only": ["Alpha"]})
    site.download("Alpha", 2)
    outside = site.download("Beta", 2)
    with closing(db.connect(site.cfg)) as conn:
        beta = add_series(conn, "Beta")
        seeded = {stage: add_chapter(conn, beta, f"seed-{stage}", stage, number=1) for stage in workflow.STAGES}
    before = rows(site.cfg, "SELECT * FROM chapter WHERE series_id = %s", beta)
    site.run_all()
    assert published(site.cfg) == ["Alpha/Ch.2.cbz"]
    assert rows(site.cfg, "SELECT * FROM chapter WHERE series_id = %s", beta) == before, "no Beta row is written"
    assert rows(site.cfg, "SELECT count(*) FROM series") == [(2,)], "Beta's manga is never identified"
    assert len(before) == len(seeded)
    assert outside.exists()


@budget(load="db", seconds=2)
def test_unreachable_share_is_the_runs_result_with_exit_0(site, tmp_path, monkeypatch):
    cfg = site.cfg
    site.download("Alpha", 2)
    run_part(cfg, intake)
    run_part(cfg, process)  # the chapter is now done with junk
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET stage = 'junk'")
    before = ("junk", "ready", 0)

    def eio(*_args):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setitem(process.STAGES, "junk", eio)
    assert cli.main(["--config", str(config_file(tmp_path, cfg)), "process"]) == 0
    for handler in logging.getLogger("manga_pipeline").handlers[:]:  # close the log file cli.main opened
        logging.getLogger("manga_pipeline").removeHandler(handler)
        handler.close()
    assert meta(cfg, "process")["process.last_result"] == "unreachable: share"
    assert rows(cfg, "SELECT stage, status, attempts FROM chapter") == [before]


def meta(cfg, part):
    """Return the run records of the part on this machine (workflow.owner), named by part ("process.last_result")."""
    owner = workflow.owner(part)
    return {
        k.replace(owner, part, 1): v
        for k, v in rows(cfg, "SELECT key, value FROM meta WHERE key LIKE %s", f"{owner}.%")
    }


def failing_scan(monkeypatch, cfg, error):
    """os.scandir of the downloads' mangas folder raises error (errno, text)."""
    mangas = config.abs_path(cfg["paths"]["downloads"]) / "mangas"
    real = os.scandir

    def scandir(path="."):
        if Path(path) == mangas:
            raise OSError(*error, str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)


@budget(load="db")
def test_unreadable_downloads_folder_is_an_unreachable_share(site, monkeypatch):
    site.download("Alpha", 2)
    failing_scan(monkeypatch, site.cfg, (errno.EIO, "Input/output error"))
    run_part(site.cfg, intake)
    got = meta(site.cfg, "intake")
    assert got["intake.last_result"] == "unreachable: share"
    assert "intake.last_success" not in got
    assert rows(site.cfg, "SELECT count(*) FROM chapter") == [(0,)]


@budget(load="db")
def test_other_scan_error_fails_the_run_loudly(site, monkeypatch):
    failing_scan(monkeypatch, site.cfg, (errno.EACCES, "Permission denied"))
    with pytest.raises(PermissionError, match="Permission denied"):
        run_part(site.cfg, intake)
    assert meta(site.cfg, "intake")["intake.last_result"] == "error"


@budget(load="db", seconds=2)
def test_leftover_staged_files_are_not_taken_for_a_chapters_output(site):
    source = site.download("Alpha", 2, data=cbz(seed="the real chapter"))
    staging = config.abs_path(site.cfg["paths"]["staging"])
    leftovers = {staging / "1.cbz": b"other database!!", staging / "0123abcd-1.cbz": b"another database"}
    for path, data in leftovers.items():
        path.write_bytes(data)
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    ((staged,),) = rows(site.cfg, "SELECT staged_path FROM chapter")
    assert Path(staged).name not in {p.name for p in leftovers}
    with closing(db.connect(site.cfg)) as conn:
        assert Path(staged).name.startswith(db.database_id(conn)[:8]), "the staged name carries this database's id"
    assert source.exists()
    assert all(path.read_bytes() == data for path, data in leftovers.items()), "files of others are left alone"


@budget(load="db", seconds=3)
def test_an_export_stage_that_lost_its_claim_leaves_every_file_untouched(site):
    download = site.download("Alpha", 2)
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    with closing(db.connect(site.cfg)) as conn:
        ctx = workflow.context(site.cfg, conn, "export")

        def lost(stage, run):
            """Lose the chapter's claim at stage: freed and taken by another run before the stage's act."""
            row = workflow.claim(ctx, (stage,))
            assert row is not None, f"the chapter is ready at {stage}"
            with db.transaction(conn):
                conn.execute(
                    "UPDATE chapter SET claimed_by = 'export@elsewhere', claim_count = claim_count + 1 WHERE id = %s",
                    (row["id"],),
                )
            with pytest.raises(workflow.ClaimLost):
                run(ctx, row)
            with db.transaction(conn):  # handed back, as the other run would
                conn.execute("UPDATE chapter SET status = 'ready', claimed_by = NULL WHERE id = %s", (row["id"],))

        def done(stage, run):
            assert isinstance(workflow.work(ctx, present(workflow.claim(ctx, (stage,))), run), workflow.Done)

        ((stored,),) = rows(site.cfg, "SELECT staged_path FROM chapter")
        staged = config.to_local(site.cfg, stored)
        before = staged.read_bytes()
        lost("comicinfo", comicinfo.run)
        assert staged.read_bytes() == before, "no ComicInfo.xml is written under a lost claim"
        done("comicinfo", comicinfo.run)
        lost("publish", publish.run)
        assert staged.exists(), "nothing is moved into the library under a lost claim"
        assert not published(site.cfg), "nothing is moved into the library under a lost claim"
        done("publish", publish.run)
        export.request_scan(ctx)
        site.world.kavita.run_scans()
        lost("confirm", confirm.run)
        assert download.exists(), "no download is put aside under a lost claim"


@budget(load="db")
def test_each_outcome_and_the_run_counts_are_logged(site, caplog):
    site.download("Alpha", 2)
    with caplog.at_level(logging.INFO, logger="manga_pipeline"):
        run_part(site.cfg, intake)
    identity = '["", null, "", "2", ""]'
    assert f"intake: chapter 1 (series 1, {identity}, at discover) done" in caplog.text
    assert f"intake: chapter 1 (series 1, {identity}, at validate) done" in caplog.text
    assert "intake: run ended: ok (2 done, 0 waiting, 0 failed)" in caplog.text


@budget(load="db", seconds=2)
@pytest.mark.parametrize("error", [workflow.Unreachable("share"), OSError(errno.EIO, "io")], ids=["unreachable", "eio"])
def test_unreachable_share_in_a_wait_pass_skips_the_pass_and_the_drain_goes_on(site, monkeypatch, caplog, error):
    held = site.download("Alpha", 2, data=cbz(credit=True))
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    site.download("Beta", 2)
    run_part(site.cfg, intake)

    def wait_over(_ctx, _chapter):
        raise error

    monkeypatch.setattr(junk, "junk_decision_over", wait_over)
    with caplog.at_level(logging.INFO, logger="manga_pipeline"):
        run_part(site.cfg, process)
    assert caplog.text.count("process: wait pass skipped") == 1, (
        "a skipped pass is tried again 5 minutes on, not at once"
    )
    assert meta(site.cfg, "process")["process.last_result"] == "ok", "SPEC 'Parts': a skipped pass ends no drain"
    assert rows(site.cfg, "SELECT stage, status FROM chapter WHERE series_id <> %s", one_series(site.cfg, held)) == [
        ("comicinfo", "ready")
    ], "the other series' chapter is still worked"
    assert chapter_of(site.cfg, held)[0][1:3] == ("waiting", 0), "a skipped pass charges no attempt"


def one_series(cfg, path):
    """Return the series id of the chapter whose download is path."""
    return rows(cfg, "SELECT series_id FROM chapter WHERE download_path = %s", config.to_stored(cfg, path))[0][0]


@budget(load="db", seconds=3)
@pytest.mark.parametrize(("step", "freed"), [(process.WAIT_CHECK_S + 1, True), (process.WAIT_CHECK_S - 1, False)])
def test_a_decision_during_a_drain_frees_its_chapter_at_the_next_wait_pass(site, monkeypatch, caplog, step, freed):
    held = site.download("Alpha", 2, data=cbz(credit=True))
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    assert chapter_of(site.cfg, held)[0][1::3] == ("waiting", "junk_decision")
    site.download("Beta", 2)
    run_part(site.cfg, intake)
    clock = [0.0]
    real = process.STAGES["junk"]

    def junk_stage(ctx, chapter):
        """Take `step` seconds in all for the other chapter's junk work, while a review decides the candidate."""
        if not clock[0]:
            decide_junk(site.cfg)
            clock[0] += step
        return real(ctx, chapter)

    monkeypatch.setitem(process.STAGES, "junk", junk_stage)
    monkeypatch.setattr(process, "_clock", lambda: clock[0])
    with caplog.at_level(logging.INFO, logger="manga_pipeline"):
        run_part(site.cfg, process)
    if freed:
        assert chapter_of(site.cfg, held)[0][:2] == ("comicinfo", "ready"), (
            "SPEC 'Parts': a wait pass every 5 minutes of a drain frees a decided chapter, worked in the same run"
        )
        assert "process: wait pass: 1 junk_decision and 0 open_copy made ready" in caplog.text
    else:
        assert chapter_of(site.cfg, held)[0][1] == "waiting", "no wait pass before 5 minutes have passed"


@budget(load="db", seconds=3)
@pytest.mark.parametrize(
    ("budget_min", "spent"),
    [(180, 180 * 60), (180, 180 * 60 - 1), (90, 90 * 60)],
)
def test_a_process_run_stops_claiming_once_its_budget_is_spent_and_ends_ok(
    site, monkeypatch, caplog, budget_min, spent
):
    stopped = spent >= budget_min * 60
    site.cfg["convert"]["run_budget_minutes"] = budget_min
    site.download("Alpha", 1)
    site.download("Beta", 1)
    run_part(site.cfg, intake)
    clock = [0.0]
    real = process.STAGES["junk"]
    worked = []

    def junk_stage(ctx, chapter):
        """Spend `spent` seconds of the run on the first chapter's junk work."""
        worked.append(chapter["id"])
        clock[0] = spent
        return real(ctx, chapter)

    monkeypatch.setitem(process.STAGES, "junk", junk_stage)
    monkeypatch.setattr(process, "_clock", lambda: clock[0])
    with caplog.at_level(logging.INFO, logger="manga_pipeline"):
        run_part(site.cfg, process)
    assert meta(site.cfg, "process")["process.last_result"] == "ok", "SPEC 'Parts': a run whose budget is spent ends ok"
    if stopped:
        assert len(worked) == 1, "SPEC 'Parts': no chapter is claimed once the run budget is spent"
        assert f"process: run budget of {budget_min} min spent: stopping before the next claim" in caplog.text
    else:
        assert len(set(worked)) == 2, "under the budget the drain goes on"
        assert "run budget" not in caplog.text


@budget(load="db", seconds=2)
def test_run_end_line_counts_waiting_and_failed(site, monkeypatch, caplog):
    site.download("Alpha", 2, data=cbz(credit=True))
    bad = site.download("Beta", 2)
    site.download("Gamma", 2)
    run_part(site.cfg, intake)
    real = process.STAGES["convert"]

    def convert(ctx, chapter):
        if chapter["download_path"] == config.to_stored(site.cfg, bad):
            msg = "cannot decode page 3"
            raise ValueError(msg)
        return real(ctx, chapter)

    monkeypatch.setitem(process.STAGES, "convert", convert)
    with caplog.at_level(logging.INFO, logger="manga_pipeline"):
        run_part(site.cfg, process)
    assert f"{workflow.owner('process')}: run ended: ok (3 done, 1 waiting, 1 failed)" in caplog.text


@budget(load="db", seconds=5)
def test_clean_staging_removes_day_old_cd_bak_and_part_files(site):
    site.download("Alpha", 2)
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    ((active_stored,),) = rows(site.cfg, "SELECT staged_path FROM chapter WHERE staged_path IS NOT NULL")
    active_cbz = config.to_local(site.cfg, active_stored)
    active_bak = active_cbz.with_name(active_cbz.name + ".cd.bak")
    staging = config.abs_path(site.cfg["paths"]["staging"])
    old_bak = staging / "old.cbz.cd.bak"
    old_part = staging / "old.cbz.cd.bak.part"
    fresh_bak = staging / "fresh.cbz.cd.bak"
    for p in (active_bak, old_bak, old_part, fresh_bak):
        p.write_bytes(b"bak")
    old_time = old_bak.stat().st_mtime - process.STAGED_KEEP_S - 60
    for p in (active_bak, old_bak, old_part):
        os.utime(p, (old_time, old_time))
    run_part(site.cfg, process)
    assert active_bak.exists(), "day-old .cbz.cd.bak for an active staged .cbz on disk is kept for crash recovery"
    assert not old_bak.exists(), "day-old abandoned .cbz.cd.bak is removed"
    assert not old_part.exists(), "day-old abandoned .cbz.cd.bak.part is removed"
    assert fresh_bak.exists(), "fresh .cbz.cd.bak is kept"


@budget(load="db", seconds=3)
@pytest.mark.parametrize(
    "error",
    [
        workflow.Unreachable("suwayomi"),
        http.HttpError(500, "http://suwayomi/api/graphql", b""),
        http.HttpTimeoutError("timed out"),
        suwayomi_client.GraphQLError([{"message": "boom"}]),
    ],
    ids=["unreachable", "http", "timeout", "graphql"],
)
def test_suwayomi_failure_in_redownload_wait_check_does_not_abort_intake(site, monkeypatch, error):
    site.download("Alpha", 2)
    run_part(site.cfg, intake)
    site.download("Alpha", 3)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET stage = 'validate', status = 'waiting', waiting_on = 'suwayomi_download'")

    called: list[str] = []
    real_bulk = intake.validate.baseline_over
    real_check = intake.check.completed
    real_queue = intake.conversions.queue

    def boom(_ctx, _chapter):
        raise error

    def spy_bulk(ctx, chapter):
        called.append("baseline")
        return real_bulk(ctx, chapter)

    def spy_check(ctx, chapter):
        called.append("metadata_check")
        return real_check(ctx, chapter)

    def spy_queue(cfg, conn):
        called.append("conversions.queue")
        return real_queue(cfg, conn)

    monkeypatch.setattr(redownload, "wait_over", boom)
    monkeypatch.setattr(intake.validate, "baseline_over", spy_bulk)
    monkeypatch.setattr(intake.check, "completed", spy_check)
    monkeypatch.setattr(intake.conversions, "queue", spy_queue)
    with closing(db.connect(site.cfg)) as conn:
        sid = add_series(conn, "Beta")
        c_bulk = add_chapter(conn, sid, "b1", "validate", number=1)
        c_meta = add_chapter(conn, sid, "b2", "validate", number=2)
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'waiting', waiting_on = 'baseline' WHERE id = %s", (c_bulk,))
            conn.execute(
                "UPDATE chapter SET status = 'waiting', waiting_on = 'metadata_check' WHERE id = %s", (c_meta,)
            )
    run_part(site.cfg, intake)
    got = meta(site.cfg, "intake")
    assert got["intake.last_result"] == "ok", "Suwayomi failure in suwayomi_download wait skips only that wait check"
    assert {"baseline", "metadata_check", "conversions.queue"} <= set(called), (
        "downstream intake steps still run when suwayomi_download wait check fails"
    )
    assert rows(
        site.cfg,
        "SELECT c.number, c.stage, c.status, c.attempts FROM chapter c JOIN series s ON s.id = c.series_id "
        "WHERE s.name = 'Alpha' ORDER BY c.number",
    ) == [
        (2.0, "validate", "waiting", 0),
        (3.0, "junk", "ready", 0),
    ], "other chapters still discover and validate while waiting re-download burns 0 attempts"


@budget(load="db", seconds=3)
def test_share_unreachable_in_redownload_wait_check_still_ends_intake(site, monkeypatch):
    site.download("Alpha", 2)
    run_part(site.cfg, intake)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET stage = 'validate', status = 'waiting', waiting_on = 'suwayomi_download'")

    def boom(_ctx, _chapter):
        raise workflow.Unreachable(workflow.SHARE)

    monkeypatch.setattr(redownload, "wait_over", boom)
    run_part(site.cfg, intake)
    assert meta(site.cfg, "intake")["intake.last_result"] == "unreachable: share"


@budget(load="db", seconds=3)
def test_idle_wait_pass_logs_debug_and_nonzero_logs_info(site, caplog):
    with closing(db.connect(site.cfg)) as conn:
        ctx = workflow.context(site.cfg, conn, "process")
        with caplog.at_level(logging.DEBUG, logger="manga_pipeline.process"):
            process.wait_pass(ctx)
        idle = [r for r in caplog.records if "process: wait pass:" in r.getMessage()]
        assert len(idle) == 1
        assert idle[0].levelno == logging.DEBUG

    site.download("Alpha", 2, data=cbz(credit=True))
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    decide_junk(site.cfg)
    caplog.clear()
    with closing(db.connect(site.cfg)) as conn:
        ctx = workflow.context(site.cfg, conn, "process")
        with caplog.at_level(logging.DEBUG, logger="manga_pipeline.process"):
            process.wait_pass(ctx)
    active = [r for r in caplog.records if "process: wait pass:" in r.getMessage()]
    assert len(active) == 1
    assert active[0].levelno == logging.INFO


@budget(load="db", seconds=3)
def test_export_retention_purge_daily_gate_and_zero_days(site, monkeypatch):
    """Export runs retention.purge at most once per 24 h when retention_days > 0 and every run when 0."""
    calls: list[int] = []
    monkeypatch.setattr(export.retention, "purge", lambda cfg, **_kw: calls.append(cfg["export"]["retention_days"]))
    run_part(site.cfg, export)
    assert calls == [7]
    run_part(site.cfg, export)
    assert calls == [7], "skipped within 24 h"
    with closing(db.connect(site.cfg)) as conn:
        old = workflow.after(db.now(conn), -export.PURGE_INTERVAL)
        with db.transaction(conn):
            db.meta_set(conn, export.RETENTION_PURGED_AT, old)
    run_part(site.cfg, export)
    assert calls == [7, 7], "runs again at >= 24 h"
    site.cfg["export"]["retention_days"] = 0
    run_part(site.cfg, export)
    run_part(site.cfg, export)
    assert calls == [7, 7, 0, 0], "runs every time at retention_days 0"


@budget(load="db", seconds=3)
def test_export_still_awaited_logs_at_debug(site, caplog):
    """request_scan logs 'still awaited' at DEBUG, not INFO."""
    site.download("Alpha", 2)
    run_part(site.cfg, intake)
    run_part(site.cfg, process)
    run_part(site.cfg, export)
    caplog.clear()
    with closing(db.connect(site.cfg)) as conn:
        ctx = workflow.context(site.cfg, conn, "export")
        with caplog.at_level(logging.DEBUG, logger="manga_pipeline.export"):
            export.request_scan(ctx)
    awaited = [r for r in caplog.records if "still awaited" in r.getMessage()]
    assert len(awaited) == 1
    assert awaited[0].levelno == logging.DEBUG


@budget(load="db", seconds=5)
def test_folder_moved_http_error_skips_only_failing_series(site, monkeypatch):
    """HttpError during folder_moved leaves the series ok and skips only that series for the run."""
    site.download("Alpha", 2)
    site.download("Beta", 2)
    for part in (intake, process):
        run_part(site.cfg, part)
    ((alpha_kid,),) = rows(site.cfg, "SELECT kavita_series_id FROM series WHERE name = 'Alpha'")
    real_folder = site.world.kavita.series_folder

    def flaky_folder(kid):
        if kid == alpha_kid:
            raise http.HttpError(500, "http://kavita/folder", b"boom")
        return real_folder(kid)

    # HttpError from series_folder skips only Alpha for this run
    monkeypatch.setattr(site.world.kavita, "series_folder", flaky_folder)
    run_part(site.cfg, export)
    assert rows(site.cfg, "SELECT name, status FROM series ORDER BY name") == [("Alpha", "ok"), ("Beta", "ok")]
    assert rows(
        site.cfg,
        "SELECT s.name, c.stage, c.status FROM chapter c JOIN series s ON s.id = c.series_id ORDER BY s.name",
    ) == [("Alpha", "publish", "ready"), ("Beta", "confirm", "waiting")]

    # HttpError from kavita.series() also skips only Alpha for this run
    real_series = site.world.kavita.series

    def flaky_series(kid):
        if kid == alpha_kid:
            raise http.HttpError(500, "http://kavita/series", b"boom")
        return real_series(kid)

    monkeypatch.setattr(site.world.kavita, "series_folder", real_folder)
    monkeypatch.setattr(site.world.kavita, "series", flaky_series)
    run_part(site.cfg, export)
    assert rows(site.cfg, "SELECT name, status FROM series WHERE name = 'Alpha'") == [("Alpha", "ok")]
    monkeypatch.setattr(site.world.kavita, "series", real_series)

    # FolderError from series_folder still marks the series needs_human rather than aborting export
    def bad_folder(kid):
        if kid == alpha_kid:
            msg = "no single folder"
            raise kavita_client.FolderError(msg)
        return real_folder(kid)

    monkeypatch.setattr(site.world.kavita, "series_folder", bad_folder)
    run_part(site.cfg, export)
    assert rows(site.cfg, "SELECT name, status FROM series WHERE name = 'Alpha'") == [("Alpha", "needs_human")]


@budget(load="db", seconds=5)
def test_export_kavita_write_incident_wiring(site, monkeypatch):
    """Export queues KAVITA_WRITE_FAILING at threshold, ignores None, and clears sent row below threshold."""
    queued: list[str] = []
    cleared: list[str] = []
    mode: list[int | None] = [5]

    def fake_run(_ctx, *, on_threshold=None, threshold=5):
        if mode[0] is not None and mode[0] >= threshold and on_threshold is not None:
            on_threshold()
        return mode[0]

    monkeypatch.setattr(export.kavita_write, "run", fake_run)
    monkeypatch.setattr(export.incidents, "queue_kavita_write_failing", lambda _c: queued.append("q"))
    monkeypatch.setattr(export.incidents, "clear_kavita_write_failing", lambda _c: cleared.append("c"))

    run_part(site.cfg, export)
    assert (queued, cleared) == (["q"], [])

    mode[0] = None
    run_part(site.cfg, export)
    assert (queued, cleared) == (["q"], []), "duplicate_series HttpError neither queues nor clears"

    mode[0] = 4
    run_part(site.cfg, export)
    assert (queued, cleared) == (["q"], ["c"]), "pass below threshold clears sent incident"


@budget(load="db", seconds=5)
def test_process_targeted_series_works_only_named_series(site):
    alpha_dl = site.download("Alpha", 2)
    beta_dl = site.download("Beta", 2, data=cbz(credit=True))
    run_part(site.cfg, intake)
    beta_sid = one_series(site.cfg, beta_dl)

    with closing(db.connect(site.cfg)) as conn:
        process.run(site.cfg, conn, series_ids=[beta_sid])
    assert chapter_of(site.cfg, alpha_dl)[0][:2] == ("junk", "ready"), "untargeted Alpha untouched"
    assert chapter_of(site.cfg, beta_dl)[0][1::3] == ("waiting", "junk_decision")
    assert meta(site.cfg, "process") == {}, "targeted run writes no meta run records"

    decide_junk(site.cfg)
    with closing(db.connect(site.cfg)) as conn:
        process.run(site.cfg, conn, series_ids=[beta_sid])
    assert chapter_of(site.cfg, alpha_dl)[0][:2] == ("junk", "ready"), "untargeted Alpha still untouched"
    assert chapter_of(site.cfg, beta_dl)[0][:2] == ("comicinfo", "ready"), "wait pass + convert finished Beta"


@budget(load="db", seconds=5)
def test_process_targeted_chapter_speedruns_past_other_series_chapters(site, caplog):
    c1_dl = site.download("Alpha", 2)
    c2_dl = site.download("Alpha", 3)
    run_part(site.cfg, intake)
    ((c1_id,),) = rows(site.cfg, "SELECT id FROM chapter WHERE download_path = %s", config.to_stored(site.cfg, c1_dl))

    with closing(db.connect(site.cfg)) as conn:
        process.run(site.cfg, conn, chapter_ids=[c1_id])
    assert chapter_of(site.cfg, c1_dl)[0][:2] == ("comicinfo", "ready"), "targeted chapter finished junk and convert"
    assert chapter_of(site.cfg, c2_dl)[0][:2] == ("junk", "ready"), "sibling chapter left untouched"

    caplog.clear()
    with closing(db.connect(site.cfg)) as conn, caplog.at_level(logging.INFO, logger="manga_pipeline.process"):
        process.run(site.cfg, conn, chapter_ids=[c1_id])
    assert f"target chapter {c1_id}" in caplog.text
    assert "ready at comicinfo" in caplog.text


@budget(load="db", seconds=5)
def test_process_targeted_mixed_chapters_logs_non_process_target_even_when_other_finishes(site, caplog):
    c1_dl = site.download("Alpha", 2)
    c2_dl = site.download("Alpha", 3)
    run_part(site.cfg, intake)
    ((c1_id,),) = rows(site.cfg, "SELECT id FROM chapter WHERE download_path = %s", config.to_stored(site.cfg, c1_dl))
    ((c2_id,),) = rows(site.cfg, "SELECT id FROM chapter WHERE download_path = %s", config.to_stored(site.cfg, c2_dl))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET stage = 'validate' WHERE id = %s", (c2_id,))

    with closing(db.connect(site.cfg)) as conn, caplog.at_level(logging.INFO, logger="manga_pipeline.process"):
        process.run(site.cfg, conn, chapter_ids=[c1_id, c2_id])
    assert chapter_of(site.cfg, c1_dl)[0][:2] == ("comicinfo", "ready")
    assert f"target chapter {c2_id}" in caplog.text
    assert "ready at validate" in caplog.text


@budget(load="db", seconds=5)
def test_process_targeted_logs_blocker_when_series_claimed_by_other_owner(site, caplog):
    c1_dl = site.download("Alpha", 2)
    c2_dl = site.download("Alpha", 3)
    run_part(site.cfg, intake)
    ((c1_id,),) = rows(site.cfg, "SELECT id FROM chapter WHERE download_path = %s", config.to_stored(site.cfg, c1_dl))
    ((c2_id,),) = rows(site.cfg, "SELECT id FROM chapter WHERE download_path = %s", config.to_stored(site.cfg, c2_dl))
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE chapter SET status = 'claimed', claimed_by = 'process@other' WHERE id = %s", (c2_id,))

    with (
        closing(db.connect(site.cfg)) as other_conn,
        lock.held(other_conn, ("process@other",)),
        closing(db.connect(site.cfg)) as conn,
        caplog.at_level(logging.INFO, logger="manga_pipeline.process"),
    ):
        process.run(site.cfg, conn, chapter_ids=[c1_id])
    assert chapter_of(site.cfg, c1_dl)[0][:2] == ("junk", "ready"), "blocked chapter stayed ready"
    assert "series claimed by process@other" in caplog.text


@budget(load="db")
@pytest.mark.parametrize(
    "case",
    [
        ({"status": "claimed", "claimed_by": "process@a"}, None, {}, {}, "claimed by process@a"),
        ({"status": "waiting", "waiting_on": "open_copy"}, None, {}, {}, "waiting on open_copy"),
        ({"status": "needs_human", "last_error": "bad"}, None, {}, {}, "needs_human: bad"),
        ({}, "failed", {}, {}, "failed in this run"),
        ({}, "deferred", {}, {}, "deferred in this run"),
        ({}, "unreachable", {}, {}, "stage junk skipped (share unreachable)"),
        ({"retry_after": "2999-01-01T00:00:00+00:00"}, None, {}, {}, "retry pause until 2999-01-01T00:00:00+00:00"),
        ({}, None, {}, {"rk": "process@b"}, "rules_key claimed by process@b"),
        ({"rules_key": None}, None, {}, {"None": "process@b"}, "ready at junk"),
    ],
)
def test_process_blocker_reason_reports_plain_facts(site, case):
    overrides, ctx_mut, claimed_series, claimed_rules, want = case
    with closing(db.connect(site.cfg)) as conn:
        ctx = workflow.context(site.cfg, conn, "process")
        if ctx_mut == "failed":
            ctx.failed.add(10)
        elif ctx_mut == "deferred":
            ctx.deferred.add(10)
        elif ctx_mut == "unreachable":
            ctx.unreachable["junk"] = "share"
        fields = {
            "id": 10,
            "series_id": 1,
            "stage": "junk",
            "status": "ready",
            "claimed_by": None,
            "waiting_on": None,
            "retry_after": None,
            "last_error": None,
            "download_path": "downloads/a.cbz",
            "library_path": None,
            "series_folder": "library/A",
            "rules_key": "rk",
            **overrides,
        }
        got = process.blocker_reason(
            ctx,
            db.row(**fields),
            now="2026-01-01T00:00:00+00:00",
            claimed_series=claimed_series,
            claimed_rules=claimed_rules,
        )
    assert got == want


@budget(load="db", seconds=3)
def test_process_targeted_refuses_unknown_or_ineligible_targets(site):
    alpha_dl = site.download("Alpha", 2)
    run_part(site.cfg, intake)
    alpha_sid = one_series(site.cfg, alpha_dl)
    ((alpha_cid,),) = rows(
        site.cfg, "SELECT id FROM chapter WHERE download_path = %s", config.to_stored(site.cfg, alpha_dl)
    )

    with closing(db.connect(site.cfg)) as conn:
        with pytest.raises(workflow.Refused, match="no series 99999"):
            process.run(site.cfg, conn, series_ids=[99999])
        with pytest.raises(workflow.Refused, match="no chapter 99999"):
            process.run(site.cfg, conn, chapter_ids=[99999])
        with pytest.raises(workflow.Refused, match="invalid series id"):
            process.run(site.cfg, conn, series_ids=[1 << 63])
        with pytest.raises(workflow.Refused, match="invalid chapter id"):
            process.run(site.cfg, conn, chapter_ids=[0])

        restricted_cfg = copy.deepcopy(site.cfg)
        restricted_cfg["series"]["only"] = ["Other"]
        with pytest.raises(workflow.Refused, match="out of scope"):
            process.run(restricted_cfg, conn, series_ids=[alpha_sid])
        with pytest.raises(workflow.Refused, match="out of scope"):
            process.run(restricted_cfg, conn, chapter_ids=[alpha_cid])

        with db.transaction(conn):
            conn.execute("UPDATE series SET status = 'needs_human' WHERE id = %s", (alpha_sid,))
        with pytest.raises(workflow.Refused, match="needs_human"):
            process.run(site.cfg, conn, series_ids=[alpha_sid])

        with db.transaction(conn):
            conn.execute(
                "UPDATE series SET status = 'ok', origin = 'new', admitted_at = NULL WHERE id = %s", (alpha_sid,)
            )
        with pytest.raises(workflow.Refused, match="not admitted"):
            process.run(site.cfg, conn, chapter_ids=[alpha_cid])

    assert meta(site.cfg, "process") == {}, "refused runs write no meta run records"
