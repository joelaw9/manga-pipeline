"""workflow (SPEC "Parts", "State", "Chapter stages").

Claim by priority, outcomes, attempt limit, needs_human, share errors, guarded outcome writes, stale claims and run
records.
"""

import dataclasses
import errno
import socket
from contextlib import closing
from datetime import timedelta

import psycopg
import pytest

from manga_pipeline import config, db, errors, export, incidents, intake, lock, notify, pause, status, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import ocr, scan_store, segment
from manga_pipeline.metadata import sources as metadata_sources
from manga_pipeline.workflow import Done, Dropped, Failed, NeedsHuman, Waiting

from tests.builders import WinOSError, add_chapter, add_series, chapter, one, present, running, scope_cfg, site_cfg
from tests.timing import budget


@pytest.fixture
def ctx(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        yield workflow.context(cfg, conn, "process")


def returns(outcome):
    return lambda _ctx, _chapter: outcome


def raises(error):
    def stage(_ctx, _chapter):
        raise error

    return stage


def claimed(ctx, stage="junk"):
    """Add a new series' chapter at stage, claimed by ctx's part; return its row."""
    chapter_id = add_chapter(ctx.conn, add_series(ctx.conn, "S"), "c1", stage, number=1)
    row = present(workflow.claim(ctx, (stage,)))
    assert row["id"] == chapter_id
    return row


@budget(load="db")
def test_claim_order_is_kavita_series_first_then_oldest_then_id(ctx):
    new = add_series(ctx.conn, "New", "new")
    known = add_series(ctx.conn, "Known", "kavita")
    a = add_chapter(ctx.conn, new, "a", "junk", "2026-01-01T00:00:00+00:00", number=1)
    b = add_chapter(ctx.conn, known, "b", "junk", "2026-01-03T00:00:00+00:00", number=1)
    c = add_chapter(ctx.conn, known, "c", "junk", "2026-01-02T00:00:00+00:00", number=1)
    d = add_chapter(ctx.conn, known, "d", "junk", "2026-01-02T00:00:00+00:00", number=1)
    order = []
    while row := workflow.claim(ctx, ("junk",)):
        order.append(row["id"])
        assert chapter(ctx.conn, row["id"])["claimed_by"] == workflow.owner("process"), "a claim names its owner"
        workflow.work(ctx, row, returns(workflow.Waiting("junk_decision")))  # 1 claim per series at a time
    assert order == [c, d, b, a], "a series Kavita knows comes first, then the oldest discovery, then id"


@budget(load="db")
def test_claim_picks_only_the_parts_stages(ctx):
    add_chapter(ctx.conn, add_series(ctx.conn, "S"), "c1", "comicinfo", number=1)
    assert workflow.claim(ctx, workflow.PART_STAGES["process"]) is None


@budget(load="db")
def test_convert_waits_for_the_series_ready_junk(ctx):
    series = add_series(ctx.conn, "S")
    convert = add_chapter(ctx.conn, series, "c1", "convert", "2026-01-01T00:00:00+00:00", number=1)
    junk = add_chapter(ctx.conn, series, "c2", "junk", "2026-01-02T00:00:00+00:00", number=1)
    assert present(workflow.claim(ctx, ("junk", "convert")))["id"] == junk, (
        "a series' junk runs before any of it converts"
    )
    workflow.work(ctx, chapter(ctx.conn, junk), returns(Done()))
    assert present(workflow.claim(ctx, ("junk", "convert")))["id"] == convert


@budget(load="db")
def test_junk_that_failed_this_run_does_not_hold_its_series_conversions(ctx):
    series = add_series(ctx.conn, "S")
    junk = add_chapter(ctx.conn, series, "c1", "junk", "2026-01-01T00:00:00+00:00", number=1)
    convert = add_chapter(ctx.conn, series, "c2", "convert", "2026-01-02T00:00:00+00:00", number=1)
    workflow.work(ctx, present(workflow.claim(ctx, ("junk", "convert"))), returns(Failed("bad page")))
    assert chapter(ctx.conn, junk)["status"] == "ready"
    assert present(workflow.claim(ctx, ("junk", "convert")))["id"] == convert, (
        "1 failing chapter never holds its series"
    )


@budget(load="db")
def test_needs_human_series_holds_its_chapters(ctx):
    add_chapter(ctx.conn, add_series(ctx.conn, "S", status="needs_human"), "c1", "junk", number=1)
    assert workflow.claim(ctx, ("junk",)) is None


@budget(load="db")
def test_out_of_scope_series_is_not_claimed(ctx: workflow.Context):
    cfg: config.Config = {**ctx.cfg, "series": {"only": ["Other"]}}
    add_chapter(ctx.conn, add_series(ctx.conn, "S"), "c1", "junk", number=1)
    assert workflow.claim(workflow.context(cfg, ctx.conn, "process"), ("junk",)) is None


# (case, series.only, the series' Kavita library, in scope) with kavita.library_id 4 and the series named "S".
SCOPE_CASES = [
    ("new", [], None, True),
    ("its-library", [], 4, True),
    ("other-library", [], 5, False),
    ("named", ["S"], 4, True),
    ("named-new", ["S"], None, True),
    ("not-named", ["Other"], 4, False),
    ("named-other-library", ["S"], 5, False),
]


@budget(load="pure")
@pytest.mark.parametrize(("only", "library", "want"), [c[1:] for c in SCOPE_CASES], ids=[c[0] for c in SCOPE_CASES])
def test_in_scope_needs_the_configured_library_and_a_name_in_series_only(only, library, want):
    cfg = scope_cfg(4, only)
    assert workflow.in_scope(cfg, ["S"], library) is want, "SPEC 'Parts': its library or new, and named"


@budget(load="db")
def test_the_sql_scope_agrees_with_in_scope_on_every_case(ctx):
    with db.transaction(ctx.conn):
        ids = {
            library: one(
                ctx.conn,
                "INSERT INTO series (name, kavita_series_id, kavita_library_id, origin) VALUES ('S', %s, %s, 'kavita')"
                " RETURNING id",
                (library, library),
            )
            for library in {c[2] for c in SCOPE_CASES}
        }
    for case, only, library, want in SCOPE_CASES:
        cfg = scope_cfg(4, only)
        got = ctx.conn.execute(
            sql.SQL("SELECT 1 FROM series s WHERE s.id = %(id)s AND {}").format(workflow.SCOPE),
            {**workflow.scope_params(cfg), "id": ids[library]},
        ).fetchone()
        assert (got is not None) is want is workflow.in_scope(cfg, ["S"], library), f"{case}: SQL and Python agree"


@budget(load="db")
def test_a_run_has_1_client_of_each_service(ctx):
    assert ctx.suwayomi.base == ctx.cfg["suwayomi"]["url"], "Suwayomi's client is built from the config"
    assert ctx.kavita.base == ctx.cfg["kavita"]["url"], "Kavita's client is built from the config"
    assert isinstance(ctx.sources, metadata_sources.Sources), "the metadata sources' clients are built"
    assert ctx.owner == workflow.owner("process"), "the run's claims name the part's owner"


@budget(load="db")
def test_series_of_another_kavita_library_is_not_claimed(ctx):
    other = ctx.cfg["kavita"]["library_id"] + 1
    add_chapter(ctx.conn, add_series(ctx.conn, "Elsewhere", "kavita", kavita_library_id=other), "c1", "junk", number=1)
    assert workflow.claim(ctx, ("junk",)) is None, "SPEC 'Parts': other libraries' series are out of scope"
    mine = add_series(ctx.conn, "Mine", "kavita", kavita_library_id=ctx.cfg["kavita"]["library_id"])
    chapter_id = add_chapter(ctx.conn, mine, "c1", "junk", number=1)
    assert present(workflow.claim(ctx, ("junk",)))["id"] == chapter_id


@budget(load="db")
def test_done_moves_to_the_next_stage_with_attempts_reset(ctx):
    row = claimed(ctx)
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET attempts = 2 WHERE id = %s", (row["id"],))
    workflow.work(ctx, chapter(ctx.conn, row["id"]), returns(Done()))
    after = chapter(ctx.conn, row["id"])
    assert (after["stage"], after["status"], after["attempts"], after["claimed_by"]) == ("convert", "ready", 0, None)


@budget(load="db")
def test_done_at_the_last_stage_is_done(ctx):
    ctx = workflow.context(ctx.cfg, ctx.conn, "export")
    row = claimed(ctx, "confirm")
    workflow.work(ctx, row, returns(Done()))
    assert (chapter(ctx.conn, row["id"])["stage"], chapter(ctx.conn, row["id"])["status"]) == ("confirm", "done")


@budget(load="db")
def test_done_record_runs_with_the_outcome(ctx):
    row = claimed(ctx)
    workflow.work(ctx, row, returns(Done(lambda conn: conn.execute("INSERT INTO meta VALUES ('rec', 'x')"))))
    assert one(ctx.conn, "SELECT value FROM meta WHERE key = 'rec'") == "x"


@budget(load="db")
def test_failing_record_is_a_failed_attempt(ctx):
    row = claimed(ctx)
    workflow.work(ctx, row, returns(Done(lambda conn: conn.execute("INSERT INTO meta VALUES ('database_id', 'x')"))))
    after = chapter(ctx.conn, row["id"])
    assert (after["stage"], after["status"], after["attempts"]) == ("junk", "ready", 1), "the whole outcome rolls back"
    assert after["last_error"].startswith("recording the outcome: UniqueViolation")


@budget(load="db")
def test_waiting_records_what_it_waits_on(ctx):
    row = claimed(ctx)
    workflow.work(ctx, row, returns(Waiting("junk_decision", {"pages": [3]})))
    after = chapter(ctx.conn, row["id"])
    got = (after["stage"], after["status"], after["waiting_on"], after["wait_data"], after["claimed_by"])
    assert got == ("junk", "waiting", "junk_decision", '{"pages": [3]}', None)


@budget(load="db")
@pytest.mark.parametrize(
    "stage", [returns(Failed("bad page")), raises(ValueError("bad page"))], ids=["failed", "raise"]
)
def test_failure_counts_an_attempt_and_stays_at_the_stage(ctx, stage):
    row = claimed(ctx)
    workflow.work(ctx, row, stage)
    after = chapter(ctx.conn, row["id"])
    assert (after["stage"], after["status"], after["attempts"]) == ("junk", "ready", 1)
    assert "bad page" in after["last_error"]


@budget(load="db")
def test_attempt_limit_makes_the_chapter_needs_human(ctx, caplog):
    row = claimed(ctx)
    for _ in range(ctx.cfg["workflow"]["attempt_limit"] - 1):
        workflow.work(ctx, row, returns(Failed("bad page")))
        assert workflow.claim(ctx, ("junk",)) is None, "a chapter that failed is tried again by a later run"
        ctx = workflow.context(ctx.cfg, ctx.conn, ctx.part)  # the next run, once the retry pause is over
        with db.transaction(ctx.conn):
            ctx.conn.execute("UPDATE chapter SET retry_after = %s", (db.now(ctx.conn),))
        row = workflow.claim(ctx, ("junk",))
        assert row is not None, "the next run claims the chapter once its retry pause is over"
    workflow.work(ctx, row, returns(Failed("bad page")))
    after = chapter(ctx.conn, row["id"])
    assert (after["status"], after["attempts"]) == ("needs_human", 3)
    assert after["last_error"] == "bad page (attempt limit 3 reached)", "the reason states the limit"
    assert "needs human: chapter" in caplog.text, "needs_human is reported in the log"
    assert workflow.claim(ctx, ("junk",)) is None, "a needs_human chapter is left alone"


@budget(load="db")
@pytest.mark.parametrize(
    "error",
    [
        workflow.Unreachable("share"),
        OSError(errno.EIO, "io"),
        OSError(errno.ESTALE, "stale"),
        TimeoutError(errno.ETIMEDOUT, "t"),
        OSError(errno.ENOSPC, "No space left on device"),
        WinOSError(errno.EINVAL, "There is not enough space on the disk"),
    ],
    ids=["unreachable", "eio", "estale", "etimedout", "enospc", "winerror-39"],
)
def test_unreachable_share_leaves_attempts_unchanged_and_skips_the_stage(ctx, error):
    if isinstance(error, WinOSError):
        error.winerror = 39  # ERROR_HANDLE_DISK_FULL: Windows gives it errno EINVAL, not ENOSPC
    row = claimed(ctx)
    other = add_chapter(ctx.conn, add_series(ctx.conn, "T"), "c2", "convert", number=1)
    outcome = workflow.work(ctx, row, raises(error))
    assert isinstance(outcome, workflow.Unreachable)
    assert outcome.service == "share"
    assert isinstance(error, workflow.Unreachable) or str(error) in str(outcome), "the reason names the error"
    after = chapter(ctx.conn, row["id"])
    assert (after["stage"], after["status"], after["attempts"], after["claimed_by"]) == ("junk", "ready", 0, None)
    assert workflow.claim(ctx, ("junk",)) is None, "the stage is not claimed again in this run"
    assert present(workflow.claim(ctx, ("junk", "convert")))["id"] == other, "the part goes on with its other stages"


@budget(load="db")
def test_other_os_error_is_a_failed_attempt(ctx):
    row = claimed(ctx)
    workflow.work(ctx, row, raises(FileNotFoundError(errno.ENOENT, "gone")))
    assert chapter(ctx.conn, row["id"])["attempts"] == 1


@budget(load="db")
def test_outcome_does_not_overwrite_a_persons_change(ctx):
    row = claimed(ctx)

    def stage(ctx, _chapter):
        with db.transaction(ctx.conn):  # a person acts on the row while the stage works
            ctx.conn.execute(
                "UPDATE chapter SET status = 'ready', claimed_by = NULL, attempts = 0 WHERE id = %s", (row["id"],)
            )
        return Failed("bad page")

    workflow.work(ctx, row, stage)
    after = chapter(ctx.conn, row["id"])
    assert (after["status"], after["attempts"], after["last_error"]) == ("ready", 0, None)


@budget(load="db")
def test_no_transaction_is_open_while_a_stage_runs(ctx):
    seen = []
    workflow.work(ctx, claimed(ctx), lambda ctx, _chapter: seen.append(db.in_transaction(ctx.conn)) or Done())
    assert seen == [False]


@budget(load="db")
def test_release_own_claims_frees_only_this_parts_claims(ctx):
    mine = claimed(ctx)
    add_chapter(ctx.conn, mine["series_id"], "c2", "comicinfo", number=1)
    other = workflow.claim(workflow.context(ctx.cfg, ctx.conn, "export"), ("comicinfo",))
    assert other is not None, "export claims its ready chapter"
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET attempts = 1 WHERE id = %s", (mine["id"],))
    workflow.release_own_claims(ctx)
    assert (chapter(ctx.conn, mine["id"])["status"], chapter(ctx.conn, mine["id"])["attempts"]) == ("ready", 1)
    assert chapter(ctx.conn, other["id"])["claimed_by"] == "export", "another part's claim is not this part's to free"


@budget(load="db")
def test_release_own_claims_frees_a_claim_on_a_series_now_out_of_scope(ctx: workflow.Context):
    row = claimed(ctx)
    cfg: config.Config = {**ctx.cfg, "series": {"only": ["Other"]}}
    workflow.release_own_claims(workflow.context(cfg, ctx.conn, "process"))
    assert chapter(ctx.conn, row["id"])["status"] == "ready", "SPEC 'Parts': a dead run's claim is freed in any scope"


@budget(load="db")
def test_end_waits_readies_a_chapter_whose_condition_holds(ctx):
    row = claimed(ctx)
    workflow.work(ctx, row, returns(Waiting("junk_decision")))
    workflow.end_waits(ctx, "junk_decision", lambda _ctx, _chapter: False)
    assert chapter(ctx.conn, row["id"])["status"] == "waiting"
    workflow.end_waits(ctx, "junk_decision", lambda _ctx, _chapter: True)
    after = chapter(ctx.conn, row["id"])
    assert (after["stage"], after["status"], after["waiting_on"]) == ("junk", "ready", None)


@budget(load="db")
def test_end_waits_never_checks_a_wait_of_an_out_of_scope_series(ctx: workflow.Context):
    row = claimed(ctx)
    workflow.work(ctx, row, returns(Waiting("junk_decision")))
    cfg: config.Config = {**ctx.cfg, "series": {"only": ["Other"]}}
    asked = []

    def ask(_ctx: workflow.Context, chapter: db.Row) -> bool:
        asked.append(chapter["id"])
        return False

    workflow.end_waits(workflow.context(cfg, ctx.conn, "process"), "junk_decision", ask)
    assert asked == [], "SPEC 'Parts': nothing out of scope is read"
    assert chapter(ctx.conn, row["id"])["status"] == "waiting"


@budget(load="db")
def test_needs_human_series(ctx, caplog):
    series = add_series(ctx.conn, "S")
    with db.transaction(ctx.conn):
        workflow.needs_human(ctx.conn, "series", series, "source ids disagree")
    row = ctx.conn.execute("SELECT status, status_reason FROM series WHERE id = %s", (series,)).fetchone()
    assert tuple(row) == ("needs_human", "source ids disagree")
    assert "needs human: series" in caplog.text


def meta(ctx):
    """Return the run records of ctx's owner (process@<host>), named by part ("process.last_start").

    For the assertions.
    """
    rows = ctx.conn.execute("SELECT * FROM meta WHERE key LIKE %s", (f"{ctx.owner}.%",))
    return {r["key"].replace(ctx.owner, ctx.part, 1): r["value"] for r in rows}


@budget(load="db")
def test_run_records_start_end_result_and_success(ctx):
    workflow.run_part(ctx, lambda _ctx: None)
    got = meta(ctx)
    assert set(got) == {
        "process.last_start",
        "process.last_end",
        "process.last_result",
        "process.last_success",
        "process.last_heartbeat",
    }
    assert got["process.last_result"] == "ok"
    assert got["process.last_success"] == got["process.last_end"]
    assert got["process.last_heartbeat"] == got["process.last_end"]


@budget(load="db")
def test_unreachable_run_ends_with_its_result_and_no_success(ctx):
    def body(_ctx):
        msg = "share"
        raise workflow.Unreachable(msg)

    workflow.run_part(ctx, body)
    got = meta(ctx)
    assert got["process.last_result"] == "unreachable: share"
    assert "process.last_success" not in got, "a run that could not reach the share is not a success"


@budget(load="db")
def test_heartbeat_throttles_swallows_lock_timeout_and_propagates_other_db_errors(ctx, monkeypatch, caplog):
    clock = [100.0]
    monkeypatch.setattr(workflow, "_hb_clock", lambda: clock[0])
    hb = workflow.Heartbeat(ctx.conn, ctx.owner, interval_s=60.0)
    assert hb.beat() is True
    first = db.meta_get(ctx.conn, f"{ctx.owner}.last_heartbeat")
    assert first is not None
    clock[0] = 159.9
    assert hb.beat() is False
    clock[0] = 160.0
    real_tx = workflow.db.transaction

    def lock_busy(_conn):
        msg = "write lock timeout"
        raise db.LockNotAvailable(msg)

    monkeypatch.setattr(workflow.db, "transaction", lock_busy)
    with caplog.at_level("WARNING", logger="manga_pipeline.workflow"):
        assert hb.beat() is False
    assert "heartbeat skipped (write lock busy)" in caplog.text

    monkeypatch.setattr(workflow.db, "transaction", real_tx)
    assert hb.beat() is False, "LockNotAvailable advances _last so callbacks wait for the next interval"
    clock[0] = 220.0
    assert hb.beat() is True

    def conn_lost(_conn):
        msg = "connection terminated"
        raise db.OperationalError(msg)

    clock[0] = 280.0
    monkeypatch.setattr(workflow.db, "transaction", conn_lost)
    with pytest.raises(db.OperationalError, match="connection terminated"):
        hb.beat()


@budget(load="db")
def test_heartbeat_in_tx_only_updates_after_record_succeeds_and_targeted_writes_nothing(ctx, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(workflow, "_hb_clock", lambda: clock[0])
    ch = claimed(ctx)
    hb = workflow.Heartbeat(ctx.conn, ctx.owner, interval_s=60.0)
    ctx_hb = dataclasses.replace(ctx, heartbeat=hb)

    order: list[str] = []
    real_in_tx = hb.in_tx

    def track_in_tx(stamp: str) -> None:
        order.append("in_tx")
        real_in_tx(stamp)

    monkeypatch.setattr(hb, "in_tx", track_in_tx)

    def boom(_conn):
        order.append("record-boom")
        msg = "boom"
        raise RuntimeError(msg)

    failed = workflow.work(ctx_hb, ch, returns(Done(record=boom)))
    assert isinstance(failed, Failed)
    assert "boom" in failed.error
    assert order == ["record-boom", "in_tx"], "in_tx is not called by the rolled-back Done(record=boom) tx"

    order.clear()
    ch2 = claimed(ctx)
    with db.transaction(ctx.conn):
        ctx.conn.execute("DELETE FROM meta WHERE key LIKE %s", (f"{ctx.owner}.%",))
    clock[0] = 70.0
    assert isinstance(workflow.work(ctx_hb, ch2, returns(Done(record=lambda _c: order.append("record-ok")))), Done)
    assert order == ["record-ok", "in_tx"], "in_tx runs after outcome.record inside _finish"
    assert db.meta_get(ctx.conn, f"{ctx.owner}.last_heartbeat") is not None

    targeted = dataclasses.replace(ctx, target_series=(ch["series_id"],))
    with db.transaction(targeted.conn):
        targeted.conn.execute("DELETE FROM meta WHERE key LIKE %s", (f"{ctx.owner}.%",))
    workflow.run_part(targeted, lambda c: c.beat())
    assert meta(targeted) == {}


@budget(load="db")
def test_needs_human_clears_what_a_waiting_chapter_waits_on(ctx):
    row = claimed(ctx)
    workflow.work(ctx, row, returns(Waiting("junk_decision", {"pages": [3]})))
    with db.transaction(ctx.conn):
        workflow.needs_human(ctx.conn, "chapter", row["id"], "junk candidates unreadable")
    after = chapter(ctx.conn, row["id"])
    assert (after["status"], after["waiting_on"], after["wait_data"]) == ("needs_human", None, None)


@budget(load="db")
def test_failing_wait_check_is_logged_and_the_others_go_on(ctx, caplog):
    first = claimed(ctx)
    workflow.work(ctx, first, returns(Waiting("junk_decision")))
    add_chapter(ctx.conn, first["series_id"], "c2", "junk", number=1)
    second = present(workflow.claim(ctx, ("junk",)))
    workflow.work(ctx, second, returns(Waiting("junk_decision")))

    def holds(_ctx, chapter):
        if chapter["id"] == first["id"]:
            msg = "candidate image unreadable"
            raise ValueError(msg)
        return True

    workflow.end_waits(ctx, "junk_decision", holds)
    assert chapter(ctx.conn, first["id"])["status"] == "waiting"
    assert chapter(ctx.conn, second["id"])["status"] == "ready"
    assert f"chapter {first['id']}" in caplog.text
    assert "candidate image unreadable" in caplog.text


@budget(load="db")
def test_dropped_outcome_is_neither_logged_nor_counted(ctx, caplog):
    row = claimed(ctx)

    def stage(ctx, _chapter):
        with db.transaction(ctx.conn):  # a person acts on the row while the stage works
            ctx.conn.execute("UPDATE chapter SET status = 'ready', claimed_by = NULL WHERE id = %s", (row["id"],))
        return Failed("bad page")

    workflow.work(ctx, row, stage)
    assert (ctx.counts, ctx.failed) == ({}, set())
    assert "outcome is dropped" in caplog.text
    assert "failed: bad page" not in caplog.text


@budget(load="db")
def test_crash_after_an_unreachable_stage_records_error_and_raises(ctx):
    def body(ctx):
        workflow.work(ctx, claimed(ctx), raises(OSError(errno.EIO, "io")))
        msg = "a bug in the loop"
        raise KeyError(msg)

    with pytest.raises(KeyError, match="a bug in the loop"):
        workflow.run_part(ctx, body)
    got = meta(ctx)
    assert got["process.last_result"] == "error", "a crash is an error, whatever the run met before"


@budget(load="db")
def test_dropped_ends_the_chapter_done_where_it_stands_and_runs_its_record(ctx):
    row = claimed(ctx, "junk")
    written = []
    workflow.work(ctx, row, returns(Dropped("same pages again", lambda _conn: written.append(row["id"]))))
    after = chapter(ctx.conn, row["id"])
    assert (after["stage"], after["status"]) == ("junk", "done"), "a dropped chapter is done at its own stage"
    assert written == [row["id"]], "its record runs with the outcome"
    assert ctx.counts["dropped"] == 1


@budget(load="db")
def test_needs_human_outcome_needs_no_attempts(ctx):
    row = claimed(ctx, "junk")
    workflow.work(ctx, row, returns(NeedsHuman("target name taken")))
    after = chapter(ctx.conn, row["id"])
    assert (after["status"], after["attempts"], after["last_error"]) == ("needs_human", 0, "target name taken"), (
        "no attempt can change the result: needs_human at once"
    )


@budget(load="db")
def test_drain_returns_how_many_ended_done(ctx):
    series = add_series(ctx.conn, "S")
    for name in ("a", "b", "c"):
        add_chapter(ctx.conn, series, name, "junk", number=1)
    outcomes = iter([Done(), Failed("x"), Done()])
    assert workflow.drain(ctx, {"junk": lambda _ctx, _chapter: next(outcomes)}) == 2


@budget(load="db")
def test_drain_calls_between_before_every_claim_the_last_included(ctx):
    series = add_series(ctx.conn, "S")
    for name in ("a", "b"):
        add_chapter(ctx.conn, series, name, "junk", number=1)
    events = []

    def stage(_ctx, row):
        events.append(f"work {row['identity']}")
        return Done()

    def between():
        events.append("between")
        return True

    workflow.drain(ctx, {"junk": stage}, between=between)
    assert events == ["between", "work a", "between", "work b", "between"], (
        "a chapter the last call frees is still claimed"
    )


@budget(load="db")
def test_drain_ends_when_between_returns_false(ctx):
    series = add_series(ctx.conn, "S")
    chapter = add_chapter(ctx.conn, series, "a", "junk", number=1)
    worked = []

    def stage(_ctx, row):
        worked.append(row)
        return Done()

    assert workflow.drain(ctx, {"junk": stage}, between=lambda: False) == 0
    assert worked == [], "a False from between ends the drain before its claim"
    assert ctx.conn.execute("SELECT status FROM chapter WHERE id = %s", (chapter,)).fetchone()[0] == "ready"


@budget(load="db")
def test_drain_scheduled_stops_after_current_chapter_when_paused(ctx, caplog):
    """A scheduled drain stops before between and the next claim once pause is set during a chapter."""
    series = add_series(ctx.conn, "S")
    first = add_chapter(ctx.conn, series, "a", "junk", number=1)
    second = add_chapter(ctx.conn, series, "b", "junk", number=2)
    scheduled_ctx = workflow.context(ctx.cfg, ctx.conn, "process", scheduled=True)
    events = []

    def stage(_ctx, row):
        events.append(f"work {row['id']}")
        pause.set_pause(ctx.conn)
        return Done()

    def between():
        events.append("between")
        return True

    with caplog.at_level("INFO", logger="manga_pipeline.workflow"):
        done = workflow.drain(scheduled_ctx, {"junk": stage}, between=between)
    assert done == 1, "the chapter in hand finishes and counts as done"
    assert events == ["between", f"work {first}"], "pause stops drain before the next between call and claim"
    assert chapter(ctx.conn, second)["status"] == "ready", "the next chapter stays ready for after resume"
    assert "automation paused since" in caplog.text


@budget(load="db")
def test_drain_scheduled_already_paused_claims_nothing(ctx):
    """A scheduled drain that starts while paused skips between and claims nothing."""
    series = add_series(ctx.conn, "S")
    cid = add_chapter(ctx.conn, series, "a", "junk", number=1)
    pause.set_pause(ctx.conn)
    scheduled_ctx = workflow.context(ctx.cfg, ctx.conn, "process", scheduled=True)
    between_calls = []

    def between():
        between_calls.append(1)
        return True

    done = workflow.drain(scheduled_ctx, {"junk": returns(Done())}, between=between)
    assert done == 0
    assert between_calls == [], "pause is checked before between"
    assert chapter(ctx.conn, cid)["status"] == "ready"


@budget(load="db")
def test_drain_unscheduled_ignores_pause(ctx):
    """A manual (unscheduled) drain keeps claiming chapters even when automation is paused."""
    series = add_series(ctx.conn, "S")
    add_chapter(ctx.conn, series, "a", "junk", number=1)
    add_chapter(ctx.conn, series, "b", "junk", number=2)
    worked = []

    def stage(_ctx, row):
        worked.append(row["id"])
        pause.set_pause(ctx.conn)
        return Done()

    assert workflow.drain(ctx, {"junk": stage}) == 2, "unscheduled run drains every chapter despite pause"
    assert len(worked) == 2


@budget(load="db")
def test_charge_waits_costs_1_attempt_per_chapter_waiting_since_the_cutoff_and_ends_at_the_limit(ctx):
    series = add_series(ctx.conn, "S")
    tired = add_chapter(ctx.conn, series, "a", "confirm", attempts=2, number=1)
    fresh = add_chapter(ctx.conn, series, "b", "confirm", number=1)
    ready = add_chapter(ctx.conn, series, "c", "confirm", number=1)
    late = add_chapter(ctx.conn, series, "d", "confirm", number=1)
    other_wait = add_chapter(ctx.conn, series, "e", "junk", number=1)
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            """UPDATE chapter SET status = 'waiting', waiting_on = 'kavita_scan',
                updated_at = '2000-01-01T00:00:00+00:00'
            WHERE id = %s""",
            (tired,),
        )
        ctx.conn.execute(  # waiting since exactly the cutoff: charged
            """UPDATE chapter SET status = 'waiting', waiting_on = 'kavita_scan',
                updated_at = '2000-01-01T00:00:01+00:00' WHERE id = %s""",
            (fresh,),
        )
        ctx.conn.execute(
            """UPDATE chapter SET status = 'waiting', waiting_on = 'junk_decision',
                updated_at = '2000-01-01T00:00:00+00:00' WHERE id = %s""",
            (other_wait,),
        )
        ctx.conn.execute(
            """UPDATE chapter SET status = 'waiting', waiting_on = 'kavita_scan',
                updated_at = '2000-01-01T00:00:02+00:00'
            WHERE id = %s""",
            (late,),
        )
        assert workflow.charge_waits(ctx, "kavita_scan", "not indexed", "2000-01-01T00:00:01+00:00", "2000-01-02") == 2
    assert chapter(ctx.conn, tired)["status"] == "needs_human", "the limit reached by waiting is needs_human"
    assert (chapter(ctx.conn, fresh)["status"], chapter(ctx.conn, fresh)["attempts"]) == ("waiting", 1)
    assert chapter(ctx.conn, late)["attempts"] == 0, "a chapter that began waiting after the cutoff is not charged"
    assert chapter(ctx.conn, fresh)["updated_at"] == "2000-01-02", "its wait counts from the charge"
    assert chapter(ctx.conn, ready)["attempts"] == 0, "only waiting chapters are charged"
    assert chapter(ctx.conn, other_wait)["attempts"] == 0, "only waits on `on` are charged"


@budget(load="db")
def test_charge_waits_skips_chapters_of_out_of_scope_and_needs_human_series(ctx):
    other = ctx.cfg["kavita"]["library_id"] + 1
    elsewhere = add_chapter(
        ctx.conn, add_series(ctx.conn, "Elsewhere", "kavita", kavita_library_id=other), "a", "confirm", number=1
    )
    held = add_chapter(ctx.conn, add_series(ctx.conn, "Held", status="needs_human"), "b", "confirm", number=1)
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            """UPDATE chapter SET status = 'waiting', waiting_on = 'kavita_scan',
                updated_at = '2000-01-01T00:00:00+00:00'"""
        )
        assert workflow.charge_waits(ctx, "kavita_scan", "not indexed", "2000-01-01T00:00:01+00:00", "2000-01-02") == 0
    assert chapter(ctx.conn, elsewhere)["attempts"] == chapter(ctx.conn, held)["attempts"] == 0, (
        "only in-scope chapters of ok series are charged"
    )


SCAN_HEAD = '{"marks": [], "badge_keys": [], "badges": [], "badge_skipped": [], '  # a stored scan's keys before its own
CURRENT_PAGE_SCAN = SCAN_HEAD + '"layout": "pages", "split": false, "halves": [], "edge_ocr": {}, "real_pages": true}'
# a badge match as a scan stored it before mark-only paint (no "shape" key)
BADGE_MATCH = '{"id": "b", "page": 0, "tight": [1, 1, 5, 5], "box": [0, 0, 8, 8], "fill": [0, 0, 0], "ring_frac": 1}'


def _save_test_scan(conn, chapter_id, series_id, digest, **opts):
    layout = opts.get("layout", "pages")
    seg_ver = opts.get("seg_ver")
    ocr_ver = opts.get("ocr_ver", ocr.OCR_VERSION)
    emb_ver = opts.get("emb_ver")
    key = conn.execute("SELECT rules_key FROM series WHERE id = %s", (series_id,)).fetchone()[0]
    if key is None:
        key = f"s{series_id}"
        conn.execute("UPDATE series SET rules_key = %s WHERE id = %s", (key, series_id))
    scan_store.save_scan(
        conn,
        scan_store.ScanRow(
            chapter_id=chapter_id,
            series_id=series_id,
            series_key=key,
            layout=layout,
            content_digest=digest,
            segment_version=segment.SEGMENT_VERSION if seg_ver is None else seg_ver,
            ocr_version=ocr_ver,
            embedding_version=emb_ver,
            scanned_at="2026-01-01T00:00:00Z",
            questions=(),
            document={"waiting_keys": []},
        ),
    )


@budget(load="db")
@pytest.mark.parametrize(
    ("seg_ver", "ocr_ver", "want_other_first"),
    [
        (None, ocr.OCR_VERSION, False),
        (1, ocr.OCR_VERSION, True),
        (None, "stale-ocr", True),
    ],
    ids=["current-scan", "stale-segment-version", "stale-ocr-version"],
)
def test_a_scanned_junk_chapter_waits_while_another_of_its_series_is_unscanned(ctx, seg_ver, ocr_ver, want_other_first):
    """A scan with a stale segment or OCR version is no current scan (scan_store.scanned_sql).

    So its chapter is claimed (to be scanned) before the scanned one is decided.
    """
    series = add_series(ctx.conn, "S")
    scanned = add_chapter(ctx.conn, series, "a", "junk", "2026-01-01T00:00:00+00:00", content_digest="d1", number=1)
    other = add_chapter(ctx.conn, series, "b", "junk", "2026-01-02T00:00:00+00:00", content_digest="d2", number=1)
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'computed')", (series,)
        )
        _save_test_scan(ctx.conn, scanned, series, "d1")
        _save_test_scan(ctx.conn, other, series, "d2", seg_ver=seg_ver, ocr_ver=ocr_ver)
    first = other if want_other_first else scanned
    assert present(workflow.claim(ctx, ("junk",)))["id"] == first, (
        "a chapter with a scan that is not current is rescanned first"
    )


@budget(load="db")
def test_a_scan_whose_badge_matches_hold_their_kind_is_current(ctx):
    series = add_series(ctx.conn, "S")
    scanned = add_chapter(ctx.conn, series, "a", "junk", "2026-01-01T00:00:00+00:00", content_digest="d1", number=1)
    other = add_chapter(ctx.conn, series, "b", "junk", "2026-01-02T00:00:00+00:00", content_digest="d2", number=1)
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'computed')", (series,)
        )
        _save_test_scan(ctx.conn, scanned, series, "d1")
        _save_test_scan(ctx.conn, other, series, "d2")
    assert present(workflow.claim(ctx, ("junk",)))["id"] == scanned, (
        "both current scan rows allow the older chapter to be claimed first"
    )


@budget(load="db")
@pytest.mark.parametrize(
    ("other_emb", "want_other_first"),
    [
        (None, True),
        ("old", True),
        ("want", False),
    ],
    ids=["missing-clip-sha", "mismatched-clip-sha", "matching-clip-sha"],
)
def test_claim_with_clip_sha_treats_missing_or_mismatched_scan_as_unscanned_except_split(
    ctx, other_emb, want_other_first
):
    """When clip_sha is set, scans missing or mismatching embedding_version are unscanned."""
    series = scan_series(ctx, "S")
    scanned = add_chapter(ctx.conn, series, "a", "junk", "2026-01-01T00:00:00+00:00", content_digest="d1", number=1)
    other = add_chapter(ctx.conn, series, "b", "junk", "2026-01-02T00:00:00+00:00", content_digest="d2", number=1)
    with db.transaction(ctx.conn):
        _save_test_scan(ctx.conn, scanned, series, "d1", emb_ver="want")
        _save_test_scan(ctx.conn, other, series, "d2", emb_ver=other_emb)
    assert present(workflow.claim(ctx, ("junk",), clip_sha="want"))["id"] == (other if want_other_first else scanned)
    # Without clip_sha (ML disabled), scanned (emb_ver='want') is treated as unscanned -> claimed first
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET status = 'ready', claimed_by = NULL")
    assert present(workflow.claim(ctx, ("junk",)))["id"] == scanned


def scan_series(ctx, name):
    """Add a series with a computed pages layout: its junk chapters' scans are current under it."""
    series = add_series(ctx.conn, name)
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'pages', 'computed')", (series,)
        )
    return series


def junk(ctx, series, name, *, scanned, adopted=False):
    """Add a ready junk chapter (claimed in the order added), its content digest its name; return its id.

    scanned: it holds a current scan. adopted: it replaces an adopted file (a published file of origin library).
    """
    published = None
    if adopted:
        with db.transaction(ctx.conn):
            published = one(
                ctx.conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES (%s, %s, '["", null, "", "1", ""]', 'confirmed', 'library') RETURNING id""",
                (f"library/{series}/{name}.cbz", series),
            )
    chapter_id = add_chapter(
        ctx.conn,
        series,
        name,
        "junk",
        content_digest=name,
        number=1,
        published_file_id=published,
    )
    if scanned:
        with db.transaction(ctx.conn):
            _save_test_scan(ctx.conn, chapter_id, series, name)
    return chapter_id


@budget(load="db")
def test_a_scanned_download_ignores_an_unscanned_chapter_that_replaces_an_adopted_file(ctx):
    series = scan_series(ctx, "S")
    scanned = junk(ctx, series, "a", scanned=True)
    junk(ctx, series, "b", scanned=False, adopted=True)
    assert present(workflow.claim(ctx, ("junk",)))["id"] == scanned, (
        "a download is decided without waiting for its series' conversions to be scanned"
    )


@budget(load="db")
def test_a_scanned_chapter_that_replaces_an_adopted_file_waits_for_an_unscanned_download(ctx, monkeypatch):
    """The download is ordered first: the wait shows only where this machine cannot claim it.

    On Windows, a name Windows cannot use: still ready for the fleet, so the conversion waits for it.
    """
    series = scan_series(ctx, "S")
    adopted_cid = junk(ctx, series, "a", scanned=True, adopted=True)
    unscanned = junk(ctx, series, "b", scanned=False)
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            "UPDATE chapter SET download_path = 'downloads/mangas/Src (EN)/S/Ch 1?.cbz' WHERE id = %s", (unscanned,)
        )
    monkeypatch.setattr(workflow, "_is_windows", lambda: True)
    assert workflow.claim(ctx, ("junk",)) is None, "a conversion waits for every chapter of its series to be scanned"
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET status = 'done' WHERE id = %s", (unscanned,))
    assert present(workflow.claim(ctx, ("junk",)))["id"] == adopted_cid, (
        "once no unscanned chapter remains, the scanned adopted conversion is claimed"
    )


@budget(load="db")
def test_a_scanned_chapter_that_replaces_an_adopted_file_waits_for_an_unscanned_one_that_does(ctx):
    series = scan_series(ctx, "S")
    junk(ctx, series, "a", scanned=True, adopted=True)
    unscanned = junk(ctx, series, "b", scanned=False, adopted=True)
    assert present(workflow.claim(ctx, ("junk",)))["id"] == unscanned, (
        "a conversion waits for its series' other unscanned conversions"
    )


@budget(load="db")
def test_a_scanned_download_waits_while_its_series_holds_an_unscanned_download_beside_an_unscanned_conversion(ctx):
    series = scan_series(ctx, "S")
    junk(ctx, series, "a", scanned=True)
    junk(ctx, series, "b", scanned=False, adopted=True)
    unscanned = junk(ctx, series, "c", scanned=False)
    assert present(workflow.claim(ctx, ("junk",)))["id"] == unscanned, (
        "any unscanned download of the series holds a scanned download back, whatever else is unscanned"
    )


@budget(load="db")
def test_an_unscanned_chapter_holds_back_only_its_own_series(ctx):
    scanned = junk(ctx, scan_series(ctx, "A"), "a", scanned=True)
    junk(ctx, scan_series(ctx, "B"), "b", scanned=False)
    assert present(workflow.claim(ctx, ("junk",)))["id"] == scanned, "another series' unscanned chapter is no gate"


@budget(load="db")
@pytest.mark.parametrize("held", ["failed", "paused"])
def test_a_failed_or_paused_unscanned_chapter_does_not_hold_back_a_scanned_one(ctx, held):
    series = scan_series(ctx, "S")
    scanned = junk(ctx, series, "a", scanned=True)
    unscanned = junk(ctx, series, "b", scanned=False)
    if held == "failed":
        ctx.failed.add(unscanned)
    else:
        with db.transaction(ctx.conn):
            ctx.conn.execute("UPDATE chapter SET retry_after = '2999-01-01T00:00:00+00:00' WHERE id = %s", (unscanned,))
    assert present(workflow.claim(ctx, ("junk",)))["id"] == scanned, (
        "a chapter no machine may claim now holds back no other"
    )


@budget(load="db")
def test_a_series_claim_is_held_back_only_by_its_own_series(ctx):
    series = scan_series(ctx, "A")
    scanned = junk(ctx, series, "a", scanned=True)
    junk(ctx, scan_series(ctx, "B"), "b", scanned=False)
    assert present(workflow.claim(ctx, ("junk",), series_id=series))["id"] == scanned, (
        "a claim of 1 series is gated by that series' unscanned chapters only"
    )
    gated = scan_series(ctx, "C")
    junk(ctx, gated, "c", scanned=True)
    unscanned = junk(ctx, gated, "d", scanned=False)
    assert present(workflow.claim(ctx, ("junk",), series_id=gated))["id"] == unscanned, (
        "a claim of 1 series is gated by that series' unscanned chapters"
    )


@budget(load="db")
def test_a_new_series_without_a_layout_waits_at_junk_for_3_chapters_or_an_empty_intake(ctx):
    """SPEC "State": its layout is measured over up to 3 of its chapters."""
    series = add_series(ctx.conn, "S")
    first = add_chapter(ctx.conn, series, "c1", "junk", number=1)
    second = add_chapter(ctx.conn, series, "c2", "junk", number=1)
    later = add_chapter(ctx.conn, series, "c3", "validate", number=1)
    assert workflow.claim(ctx, ("junk",)) is None, "2 past validate and 1 still at validate: it waits"
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET stage = 'junk' WHERE id = %s", (later,))
    assert present(workflow.claim(ctx, ("junk",)))["id"] == first, "3 past validate: the first is worked"
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET status = 'ready', claimed_by = NULL WHERE id = %s", (first,))
        ctx.conn.execute("DELETE FROM chapter WHERE id IN (%s, %s)", (later, second))
    held = add_chapter(ctx.conn, series, "c4", "validate", number=1)
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET status = 'needs_human' WHERE id = %s", (held,))
    assert present(workflow.claim(ctx, ("junk",)))["id"] == first, "nothing ready at discover or validate: it goes on"


@budget(load="db")
def test_stage_failures_and_a_failed_wait_check_share_the_attempt_limit(ctx):
    row = claimed(ctx)
    limit = ctx.cfg["workflow"]["attempt_limit"]
    for _ in range(limit - 1):
        workflow.work(ctx, row, returns(Failed("bad page")))
        ctx = workflow.context(ctx.cfg, ctx.conn, ctx.part)  # the next run, once the retry pause is over
        with db.transaction(ctx.conn):
            ctx.conn.execute("UPDATE chapter SET retry_after = %s", (db.now(ctx.conn),))
        row = present(workflow.claim(ctx, ("junk",)))
    workflow.work(ctx, row, returns(Waiting("junk_decision")))
    workflow.end_waits(ctx, "junk_decision", raises(ValueError("corrupt candidate")))
    final = chapter(ctx.conn, row["id"])
    assert (final["status"], final["attempts"]) == ("needs_human", limit), "1 counter for both kinds of failure"
    assert final["last_error"] == f"ValueError: corrupt candidate (attempt limit {limit} reached)", (
        "the reason states the limit, not a count of the last kind"
    )


@budget(load="db")
def test_end_waits_counts_attempts_to_needs_human_on_persistent_error(ctx):
    row = claimed(ctx)
    workflow.work(ctx, row, returns(Waiting("junk_decision")))
    limit = ctx.cfg["workflow"]["attempt_limit"]

    def broken(_ctx, _chapter):
        msg = "corrupt candidate"
        raise ValueError(msg)

    for expected in range(1, limit):
        workflow.end_waits(ctx, "junk_decision", broken)
        ctx = workflow.context(ctx.cfg, ctx.conn, ctx.part)  # the next run: a run charges a chapter once
        cur = chapter(ctx.conn, row["id"])
        assert (cur["status"], cur["attempts"]) == ("waiting", expected)
        assert "ValueError: corrupt candidate" in cur["last_error"]
    workflow.end_waits(ctx, "junk_decision", broken)
    final = chapter(ctx.conn, row["id"])
    assert (final["status"], final["attempts"], final["waiting_on"]) == ("needs_human", limit, None)
    assert final["last_error"].endswith(f"(attempt limit {limit} reached)"), "the limit, not a count of 1 kind"


@budget(load="db")
def test_end_waits_propagates_transient_errors_without_charging_attempts(ctx):
    row = claimed(ctx)
    workflow.work(ctx, row, returns(Waiting("kavita_scan")))

    def flaky(_ctx, _chapter):
        msg = "temporary 503"
        raise TimeoutError(msg)

    with pytest.raises(TimeoutError, match="temporary 503"):
        workflow.end_waits(ctx, "kavita_scan", flaky, transient=(TimeoutError,))
    cur = chapter(ctx.conn, row["id"])
    assert (cur["status"], cur["attempts"], cur["last_error"]) == ("waiting", 0, None)


@budget(load="db")
def test_end_waits_charges_a_chapter_once_per_run_however_often_it_checks(ctx):
    row = claimed(ctx)
    workflow.work(ctx, row, returns(Waiting("junk_decision")))
    seen = []

    def broken(_ctx, chapter_row):
        seen.append(chapter_row["id"])
        msg = "corrupt candidate"
        raise ValueError(msg)

    for _ in range(3):
        workflow.end_waits(ctx, "junk_decision", broken)
    cur = chapter(ctx.conn, row["id"])
    assert (cur["status"], cur["attempts"]) == ("waiting", 1), "SPEC 'Chapter stages': tried again by a later run"
    assert seen == [row["id"]], "a chapter that failed in this run is not checked again in it"


@budget(load="db")
def test_end_waits_returns_how_many_it_made_ready(ctx):
    first, second = two_waiting(ctx, "kavita_scan")

    def moved_by_another(_ctx, row):
        if row["id"] == second:  # another machine moves it between the read and the write
            with db.transaction(ctx.conn):
                ctx.conn.execute("UPDATE chapter SET status = 'ready', waiting_on = NULL WHERE id = %s", (second,))
        return True

    assert workflow.end_waits(ctx, "kavita_scan", moved_by_another) == 1, "a row already moved is not counted"
    assert chapter(ctx.conn, first)["status"] == "ready"


def two_waiting(ctx, on):
    """Add 1 series' 2 chapters waiting on `on`; return their ids in id order."""
    series = add_series(ctx.conn, "S")
    ids = [add_chapter(ctx.conn, series, f"c{n}", "confirm", number=n) for n in (1, 2)]
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET status = 'waiting', waiting_on = %s WHERE id = ANY(%s)", (on, ids))
    return ids


def first_broken(broken_id):
    """Return a wait check raising ValueError for broken_id and holding for the others, and the ids it saw."""
    seen = []

    def check(_ctx, row):
        seen.append(row["id"])
        if row["id"] == broken_id:
            msg = "500 from Kavita"
            raise ValueError(msg)
        return True

    return check, seen


@budget(load="db")
def test_end_waits_charges_an_error_and_goes_on_to_the_next_chapter_without_stop_on(ctx):
    first, second = two_waiting(ctx, "kavita_scan")
    check, seen = first_broken(first)
    workflow.end_waits(ctx, "kavita_scan", check)
    assert seen == [first, second], "without stop_on an error ends no check"
    assert (chapter(ctx.conn, first)["status"], chapter(ctx.conn, first)["attempts"]) == ("waiting", 1)
    assert chapter(ctx.conn, second)["status"] == "ready", "the next chapter is still checked"


@budget(load="db")
def test_end_waits_charges_a_stop_on_error_then_ends_the_check_for_the_run(ctx):
    first, second = two_waiting(ctx, "kavita_scan")
    check, seen = first_broken(first)
    workflow.end_waits(ctx, "kavita_scan", check, stop_on=(ValueError,))
    assert seen == [first], "SPEC 'Chapter stages': a stop_on error ends the check for the run"
    cur = chapter(ctx.conn, first)
    assert (cur["status"], cur["attempts"]) == ("waiting", 1), "the chapter that raised is charged 1 attempt"
    assert "ValueError: 500 from Kavita" in cur["last_error"]
    later = chapter(ctx.conn, second)
    assert (later["status"], later["attempts"]) == ("waiting", 0), "a chapter after it is not checked this run"


@budget(load="db")
def test_free_dead_claims_without_part_frees_only_dead_owners(ctx):
    series = add_series(ctx.conn, "S")
    dead = add_chapter(ctx.conn, series, "c1", "junk", number=1)
    live = add_chapter(ctx.conn, series, "c2", "validate", number=2)
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            "UPDATE chapter SET status = 'claimed', claimed_by = 'process@dead-host' WHERE id = %s", (dead,)
        )
        ctx.conn.execute("UPDATE chapter SET status = 'claimed', claimed_by = 'intake' WHERE id = %s", (live,))
    with running(ctx.cfg, "intake"):
        freed = workflow.free_dead_claims(ctx.conn)
    assert freed == 1
    assert (chapter(ctx.conn, dead)["status"], chapter(ctx.conn, dead)["claimed_by"]) == ("ready", None)
    assert (chapter(ctx.conn, live)["status"], chapter(ctx.conn, live)["claimed_by"]) == ("claimed", "intake"), (
        "a live locked owner's claim stays intact"
    )


@budget(load="db")
def test_retry_series_and_reset_clear_baseline_pass_at(ctx):
    """Both retry_series and reset delete intake.baseline_pass_at from meta."""
    sid = add_series(ctx.conn, "S")
    with db.transaction(ctx.conn):
        workflow.needs_human(ctx.conn, "series", sid, "bad baseline")
        db.meta_set(ctx.conn, "intake.baseline_pass_at", "2026-01-01T00:00:00+00:00")
    workflow.retry_series(ctx.cfg, ctx.conn, sid)
    assert db.meta_get(ctx.conn, "intake.baseline_pass_at") is None
    with db.transaction(ctx.conn):
        db.meta_set(ctx.conn, "intake.baseline_pass_at", "2026-01-01T00:00:00+00:00")
    workflow.reset(ctx.conn)
    assert db.meta_get(ctx.conn, "intake.baseline_pass_at") is None


@budget(load="pure")
def test_workflow_pure_helpers_after_claim_owner_scope_unusable_and_human_line(monkeypatch):
    """Checks after, claim_name, owner, JSON readers, row_names, row_in_scope, unusable_here, and human_line."""
    assert workflow.after("2026-01-01T00:00:00+00:00", timedelta(hours=2)) == "2026-01-01T02:00:00+00:00"
    assert workflow.claim_name(db.row(id=7, claim_count=3)) == "7-3"
    assert workflow.owner("process") == f"process@{socket.gethostname()}"
    assert workflow.owner("intake") == "intake"
    assert workflow.read_notes('["n1"]') == ["n1"]
    assert workflow.read_redownload('{"tried": []}') == {"tried": []}

    srow = db.row(
        name="Main",
        alt_name="Alt",
        comicinfo_series="CI",
        localized_name="Loc",
        original_name="Orig",
        kavita_library_id=4,
    )
    assert workflow.row_names(srow) == ["Main", "Alt", "CI", "Loc", "Orig"]
    assert workflow.row_in_scope(scope_cfg(4, ["Orig"]), srow) is True
    assert workflow.row_in_scope(scope_cfg(9, ["Orig"]), srow) is False
    assert workflow.row_in_scope(scope_cfg(4, ["Other"]), srow) is False

    monkeypatch.setattr(workflow, "_is_windows", lambda: True)
    assert workflow.unusable_here("downloads/Src/A:B/ch1.cbz") is True
    assert workflow.unusable_here("downloads/Src/AB/ch1.cbz") is False
    monkeypatch.setattr(workflow, "_is_windows", lambda: False)
    assert workflow.unusable_here("downloads/Src/A:B/ch1.cbz") is False

    # human_line: chapter validate (droppable + use), convert with published_file_id (droppable), convert plain
    # (droppable when unstaged, not once staged), comicinfo plain (not droppable)
    _, fix_val = workflow.human_line(
        "chapter",
        db.row(id=5, name="S", identity="ch1", stage="validate", published_file_id=None),
        "bad",
    )
    assert fix_val == "retry 5, chapter use 5 SUWAYOMI_CHAPTER_ID, chapter drop 5"

    _, fix_conv_pub = workflow.human_line(
        "chapter",
        db.row(id=6, name="S", identity="ch2", stage="convert", published_file_id=9),
        "err",
    )
    assert fix_conv_pub == "retry 6, chapter drop 6"

    _, fix_conv_plain = workflow.human_line(
        "chapter",
        db.row(id=7, name="S", identity="ch3", stage="convert", published_file_id=None, staged_path=None),
        "err",
    )
    assert fix_conv_plain == "retry 7, chapter drop 7"

    _, fix_conv_staged = workflow.human_line(
        "chapter",
        db.row(id=8, name="S", identity="ch4", stage="convert", published_file_id=None, staged_path="staging/a.cbz"),
        "err",
    )
    assert fix_conv_staged == "retry 8"

    _, fix_comicinfo_plain = workflow.human_line(
        "chapter",
        db.row(id=9, name="S", identity="ch5", stage="comicinfo", published_file_id=None, staged_path="staging/b.cbz"),
        "err",
    )
    assert fix_comicinfo_plain == "retry 9"

    # human_line: series new unadmitted (with/without 'series new' in reason), admitted new, kavita
    _, fix_new = workflow.human_line("series", db.row(id=8, name="S", origin="new", admitted_at=None), "needs link")
    assert fix_new == "series link or series new 8"
    _, fix_new_named = workflow.human_line(
        "series", db.row(id=8, name="S", origin="new", admitted_at=None), "run series new 8"
    )
    assert fix_new_named == ""
    _, fix_admitted = workflow.human_line(
        "series", db.row(id=8, name="S", origin="new", admitted_at="2026-01-01"), "err"
    )
    assert fix_admitted == "retry --series 8"
    _, fix_kavita = workflow.human_line("series", db.row(id=8, name="S", origin="kavita", admitted_at=None), "err")
    assert fix_kavita == "retry --series 8"


@budget(load="db")
@pytest.mark.parametrize(
    ("last_error", "dropped"),
    [
        (None, False),
        (workflow.DROPPED_BY_PERSON, True),
        ("dropped: the download is gone", True),
        ("failed: no pages", False),
        ("dropped", False),
    ],
    ids=["none", "by-a-person", "by-a-stage", "failed", "bare-word"],
)
def test_is_dropped_and_not_dropped_agree(tmp_path, last_error, dropped):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        cid = add_chapter(conn, add_series(conn, name="Alpha"), '["",null,null,1,""]', last_error=last_error)
        kept = one(conn, sql.SQL("SELECT {} FROM chapter WHERE id = %s").format(workflow.NOT_DROPPED), (cid,))
    assert workflow.is_dropped(last_error) is dropped, "only the 2 forms the writers write are dropped"
    assert kept is (not dropped), "NOT_DROPPED is is_dropped's rule in SQL"


@budget(load="pure")
@pytest.mark.parametrize(
    ("stage", "file_id", "want"),
    [
        ("junk", None, True),
        ("convert", None, True),
        ("comicinfo", None, False),
        ("convert", 7, True),
        ("confirm", 7, True),
    ],
    ids=["droppable-stage", "convert-unstaged", "later-stage", "names-its-file", "names-its-file-at-confirm"],
)
def test_may_drop_at_a_droppable_stage_or_any_stage_naming_its_file(stage, file_id, want):
    assert workflow.may_drop(stage, file_id, None) is want, (
        "DROPPABLE stages, convert with nothing staged, and every stage for a chapter naming its file"
    )


@budget(load="db")
@pytest.mark.parametrize(
    ("outcome", "snippet"),
    [
        (Done(), "done elapsed=1.25s"),
        (Waiting("junk_decision"), "waits on junk_decision elapsed=1.25s"),
        (Dropped("duplicate"), "dropped: duplicate elapsed=1.25s"),
        (Failed("boom"), "failed: boom elapsed=1.25s"),
        (NeedsHuman("held"), "needs_human elapsed=1.25s"),
        (workflow.Ready(), "scanned, ready again elapsed=1.25s"),
    ],
    ids=["done", "waiting", "dropped", "failed", "needs_human", "ready"],
)
def test_work_outcome_log_lines_include_elapsed_seconds(ctx, monkeypatch, caplog, outcome, snippet):
    """workflow.work logs elapsed=<seconds>s on every recorded outcome line."""
    row = claimed(ctx)
    ticks = iter([10.0, 11.25])
    with monkeypatch.context() as mp, caplog.at_level("INFO", logger="manga_pipeline.workflow"):
        mp.setattr(workflow.time, "monotonic", lambda: next(ticks, 11.25))
        workflow.work(ctx, row, returns(outcome))
    assert snippet in caplog.text, f"expected {snippet!r} in log output: {caplog.text!r}"


@budget(load="db")
def test_rewind_publish_moves_ready_publish_chapters_to_comicinfo_and_clears_metadata_rewrite_staging(tmp_path):
    """Rewinds ready publish chapters to comicinfo and clears staging only for metadata rewrites."""
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, name="Alpha")
        dl = add_chapter(
            conn,
            sid,
            '["",null,null,1,""]',
            stage="publish",
            status="ready",
            staged_path="staging/dl.cbz",
            staged_size=100,
            library_path="library/Alpha/Ch.1.cbz",
            comicinfo_series="Alpha",
            naming_kind="main",
        )
        meta_rw = add_chapter(
            conn,
            sid,
            '["",null,null,2,""]',
            kind="rewrite",
            stage="publish",
            status="ready",
            staged_path="staging/meta.cbz",
            staged_size=200,
            library_path="library/Alpha/Vol.1 Ch.2.cbz",
            comicinfo_series="Alpha",
            naming_kind="main",
        )
        cover_rw = add_chapter(
            conn,
            sid,
            '["",null,null,3,""]',
            kind="rewrite",
            stage="publish",
            status="ready",
            staged_path="staging/cover.cbz",
            staged_size=300,
            library_path="library/Alpha/Vol.1 Ch.3.cbz",
            comicinfo_series="Alpha",
            naming_kind="main",
            convert_result='{"action":"insert","volume":"1","cover_sha256":"abc","delta":1}',
        )
        untouched = add_chapter(
            conn,
            sid,
            '["",null,null,4,""]',
            stage="confirm",
            status="waiting",
            waiting_on="kavita_scan",
            staged_path="staging/done.cbz",
            staged_size=400,
            library_path="library/Alpha/Ch.4.cbz",
            comicinfo_series="Alpha",
            naming_kind="main",
        )
        with pytest.raises(RuntimeError, match="rewind_publish"):
            workflow.rewind_publish(conn, sid)
        with db.transaction(conn):
            stale = workflow.rewind_publish(conn, sid)
        assert stale == ["staging/meta.cbz"], "only metadata-rewrite staging paths (convert_result IS NULL) are cleared"
        rows = conn.execute(
            """SELECT id, stage, status, staged_path, staged_size, library_path, comicinfo_series, naming_kind
            FROM chapter WHERE series_id = %s ORDER BY id""",
            (sid,),
        ).fetchall()
    assert [tuple(r) for r in rows] == [
        (dl, "comicinfo", "ready", "staging/dl.cbz", 100, None, None, None),
        (meta_rw, "comicinfo", "ready", None, None, "library/Alpha/Vol.1 Ch.2.cbz", "Alpha", "main"),
        (cover_rw, "comicinfo", "ready", "staging/cover.cbz", 300, "library/Alpha/Vol.1 Ch.3.cbz", "Alpha", "main"),
        (untouched, "confirm", "waiting", "staging/done.cbz", 400, "library/Alpha/Ch.4.cbz", "Alpha", "main"),
    ]


@budget(load="db")
@pytest.mark.parametrize(
    "error",
    [
        psycopg.errors.LockNotAvailable("canceling statement due to lock timeout"),
        psycopg.OperationalError("server closed the connection unexpectedly"),
    ],
    ids=["lock_not_available", "operational_error"],
)
def test_record_lock_timeout_and_operational_error_propagate_without_charging_an_attempt(ctx, error):
    """_record_outcome re-raises LockNotAvailable and OperationalError with the chapter's attempts unchanged."""
    row = claimed(ctx)

    def fail_record(_conn):
        raise error

    with pytest.raises(type(error), match=str(error)):
        workflow.work(ctx, row, returns(Done(record=fail_record)))
    after = chapter(ctx.conn, row["id"])
    assert (after["stage"], after["status"], after["attempts"], after["last_error"]) == (
        "junk",
        "claimed",
        0,
        None,
    ), "a lock timeout or operational error while recording rolls back and charges no attempt"


@budget(load="db")
def test_record_integrity_error_is_still_a_failed_attempt(ctx):
    """Deterministic database errors from record still fail the chapter and count an attempt."""
    row = claimed(ctx)

    def fail_record(_conn):
        msg = "constraint violated"
        raise psycopg.errors.IntegrityError(msg)

    outcome = workflow.work(ctx, row, returns(Done(record=fail_record)))
    assert isinstance(outcome, Failed), "deterministic record errors stay Failed so they can reach needs_human"
    after = chapter(ctx.conn, row["id"])
    assert (after["stage"], after["status"], after["attempts"]) == ("junk", "ready", 1)
    assert after["last_error"] == "recording the outcome: IntegrityError: constraint violated"


@budget(load="db")
def test_record_retry_error_leaves_chapter_ready_with_no_attempt_and_logs_reason(ctx, caplog):
    """errors.RecordRetryError makes the chapter ready again at no attempt."""
    row = claimed(ctx)

    def gone_record(_conn):
        msg = "junk question for page 1234 was cleaned up meanwhile"
        raise errors.RecordRetryError(msg)

    with caplog.at_level("INFO", logger="manga_pipeline.workflow"):
        outcome = workflow.work(ctx, row, returns(Waiting("junk_decision", record=gone_record)))
    assert isinstance(outcome, workflow.Ready), "RecordRetryError turns the outcome into Ready"
    after = chapter(ctx.conn, row["id"])
    assert (after["stage"], after["status"], after["attempts"], after["claimed_by"], after["last_error"]) == (
        "junk",
        "ready",
        0,
        None,
        None,
    ), "RecordRetryError leaves the chapter ready with no attempt charged"
    assert "its state changed, ready again" in caplog.text, "logs the state-change retry reason"
    assert ctx.counts["ready"] == 1, "RecordRetryError is counted as ready"
    assert row["id"] not in ctx.failed, "RecordRetryError is not added to the run's failed set"


@budget(load="db")
def test_drain_defers_repeating_record_retry_until_next_run(ctx):
    """Drain claims a chapter whose record raises RecordRetryError once per run; a fresh Context claims it next run."""
    cid = add_chapter(ctx.conn, add_series(ctx.conn, "S"), "c1", "junk", number=1)
    calls = 0

    def gone_record(_conn):
        msg = "junk question was cleaned up meanwhile"
        raise errors.RecordRetryError(msg)

    def stage(_ctx, _ch):
        nonlocal calls
        calls += 1
        return Waiting("junk_decision", record=gone_record)

    assert workflow.drain(ctx, {"junk": stage}) == 0, "RecordRetryError ends the chapter's work in this run"
    assert calls == 1, "drain must not spin on a repeating RecordRetryError in the same run"
    after = chapter(ctx.conn, cid)
    assert (after["status"], after["attempts"], after["retry_after"]) == ("ready", 0, None), (
        "deferred chapter stays ready with no attempt and no retry pause"
    )
    assert cid in ctx.deferred, "deferred chapter is tracked in ctx.deferred"
    assert cid not in ctx.failed, "deferred chapter is not marked failed"

    next_run = workflow.context(ctx.cfg, ctx.conn, "process")
    assert workflow.drain(next_run, {"junk": returns(Done())}) == 1, "a fresh Context claims and finishes it next run"


@budget(load="db")
@pytest.mark.parametrize(
    "error",
    [
        psycopg.errors.LockNotAvailable("canceling statement due to lock timeout"),
        psycopg.OperationalError("server closed the connection unexpectedly"),
    ],
    ids=["lock_not_available", "operational_error"],
)
def test_stage_lock_timeout_and_operational_error_propagate_without_charging_an_attempt(ctx, error):
    """workflow.work re-raises LockNotAvailable and OperationalError raised inside a stage without charging."""
    row = claimed(ctx)
    with pytest.raises(type(error), match=str(error)):
        workflow.work(ctx, row, raises(error))
    after = chapter(ctx.conn, row["id"])
    assert (after["stage"], after["status"], after["attempts"], after["last_error"]) == (
        "junk",
        "claimed",
        0,
        None,
    ), "a lock timeout or operational error inside a stage propagates without charging an attempt"


@budget(load="pure")
@pytest.mark.parametrize(
    ("stage", "file_id", "staged_path", "want"),
    [
        ("junk", None, None, True),
        ("convert", None, None, True),
        ("convert", None, "staging/abc-1-1.cbz", False),
        ("convert", 7, "staging/abc-1-1.cbz", True),
        ("comicinfo", None, None, False),
        ("confirm", 7, "staging/abc-1-1.cbz", True),
    ],
    ids=[
        "junk-plain",
        "convert-plain-unstaged",
        "convert-plain-staged",
        "convert-file-staged",
        "comicinfo-plain",
        "confirm-file",
    ],
)
def test_may_drop_allows_convert_only_without_staged_file_for_plain_downloads(stage, file_id, staged_path, want):
    """may_drop accepts a plain download at convert only when staged_path is None."""
    assert workflow.may_drop(stage, file_id, staged_path) is want, (
        "plain downloads are droppable at discover/validate/junk, or convert with nothing staged"
    )


@budget(load="db")
def test_dropped_outcome_deletes_scan(ctx):
    """Recording any Dropped outcome deletes the chapter's scan row."""
    row = claimed(ctx)
    with db.transaction(ctx.conn):
        _save_test_scan(ctx.conn, row["id"], row["series_id"], "d1", layout="strip")
    workflow.work(ctx, row, returns(Dropped("duplicate")))
    assert one(ctx.conn, "SELECT count(*) FROM scan WHERE chapter_id = %s", (row["id"],)) == 0, (
        "a Dropped outcome leaves no scan row"
    )


@budget(load="db")
def test_status_report_and_needs_human_include_chapter_drop_at_convert_only_when_unstaged(ctx):
    """Both workflow.needs_human notifications and status.report include chapter drop at convert only when unstaged."""
    sid = add_series(ctx.conn, "Alpha")
    unstaged = add_chapter(ctx.conn, sid, '["",null,"","1",""]', "convert")
    staged = add_chapter(ctx.conn, sid, '["",null,"","2",""]', "convert", staged_path="staging/abc-2-1.cbz")
    with db.transaction(ctx.conn):
        workflow.needs_human(ctx.conn, "chapter", unstaged, "drops every page")
        workflow.needs_human(ctx.conn, "chapter", staged, "staged error")
    notes = {
        r["item_id"]: r["fix"]
        for r in ctx.conn.execute("SELECT item_id, fix FROM notification WHERE kind = 'chapter'").fetchall()
    }
    assert notes[unstaged] == f"retry {unstaged}, chapter drop {unstaged}", (
        "needs_human queues chapter drop for an unstaged plain download at convert"
    )
    assert notes[staged] == f"retry {staged}", (
        "needs_human omits chapter drop for a plain download at convert once staged_path is set"
    )
    report = "\n".join(status.report(ctx.conn, ctx.cfg["workflow"]["attempt_limit"]))
    assert f"-> retry {unstaged}, chapter drop {unstaged}" in report, (
        "status.report shows chapter drop for an unstaged plain download at convert"
    )
    assert f"-> retry {staged}\n" in report + "\n", (
        "status.report omits chapter drop for a plain download at convert once staged_path is set"
    )
    assert f"chapter drop {staged}" not in report, "staged plain download at convert never offers chapter drop"


@budget(load="db")
def test_run_part_preserves_original_db_error_when_finally_fails(ctx, monkeypatch, caplog):
    original = db.LockNotAvailable("lock timeout in body")
    real_tx = db.transaction
    tx_calls = 0

    def fail_on_finally(conn):
        nonlocal tx_calls
        tx_calls += 1
        if tx_calls >= 3:
            msg = "lock timeout in finally"
            raise db.LockNotAvailable(msg)
        return real_tx(conn)

    monkeypatch.setattr(db, "transaction", fail_on_finally)
    with (
        caplog.at_level("WARNING", logger="manga_pipeline.workflow"),
        pytest.raises(db.LockNotAvailable) as exc_info,
    ):
        workflow.run_part(ctx, lambda _ctx: (_ for _ in ()).throw(original))
    assert exc_info.value is original
    assert exc_info.value.__context__ is None
    assert "could not record run end (error)" in caplog.text


@budget(load="db")
def test_run_part_preserves_original_error_on_closed_connection(ctx, caplog):
    original = db.OperationalError("admin shutdown")

    def close_and_fail(c):
        c.conn.close()
        raise original

    with (
        caplog.at_level("WARNING", logger="manga_pipeline.workflow"),
        pytest.raises(db.OperationalError) as exc_info,
    ):
        workflow.run_part(ctx, close_and_fail)
    assert exc_info.value is original
    assert "could not record run end (error)" in caplog.text


@budget(load="db")
def test_run_part_raises_finally_db_error_after_clean_body(ctx, monkeypatch):
    real_tx = db.transaction
    tx_calls = 0

    def fail_on_finally(conn):
        nonlocal tx_calls
        tx_calls += 1
        if tx_calls >= 3:
            msg = "lock timeout after ok"
            raise db.LockNotAvailable(msg)
        return real_tx(conn)

    monkeypatch.setattr(db, "transaction", fail_on_finally)
    with pytest.raises(db.LockNotAvailable, match="lock timeout after ok"):
        workflow.run_part(ctx, lambda _ctx: None)


@budget(load="db")
@pytest.mark.parametrize("part_name", ["intake", "export"])
@pytest.mark.parametrize("exc_factory", [lambda: db.OperationalError("broken"), lambda: KeyboardInterrupt("ctrl-c")])
def test_intake_and_export_finally_preserve_active_error(tmp_path, monkeypatch, caplog, part_name, exc_factory):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        ctx = workflow.context(cfg, conn, part_name)
        ctx.kavita.refused = "401"
        err = exc_factory()

        def fail_cleanup(*_a, **_kw):
            msg = "cleanup lock timeout"
            raise db.LockNotAvailable(msg)

        monkeypatch.setattr(incidents, "check_key_refused", fail_cleanup)
        if part_name == "intake":
            monkeypatch.setattr(intake.workflow, "end_waits", lambda *_a, **_kw: (_ for _ in ()).throw(err))
            target = intake.work
        else:
            monkeypatch.setattr(export, "_work", lambda _ctx: (_ for _ in ()).throw(err))
            monkeypatch.setattr(notify, "send", fail_cleanup)
            target = export.work
        with caplog.at_level("WARNING"), pytest.raises(type(err)) as exc_info:
            target(ctx)
        assert exc_info.value is err
        assert "cleanup skipped after error" in caplog.text


@budget(load="db")
@pytest.mark.parametrize("part_name", ["intake", "export"])
def test_intake_and_export_finally_still_run_on_unreachable(tmp_path, monkeypatch, part_name):
    cfg = site_cfg(tmp_path)
    seen: list[str] = []
    with closing(db.connect(cfg)) as conn:
        ctx = workflow.context(cfg, conn, part_name)
        ctx.kavita.refused = "401"
        monkeypatch.setattr(incidents, "check_key_refused", lambda *_a: seen.append("key"))
        if part_name == "intake":
            monkeypatch.setattr(incidents, "queue_unreadable_published", lambda *_a: seen.append("corrupt"))
            monkeypatch.setattr(
                intake.workflow,
                "end_waits",
                lambda *_a, **_kw: (_ for _ in ()).throw(workflow.Unreachable("share", "down")),
            )
            with pytest.raises(workflow.Unreachable):
                intake.work(ctx)
            assert seen == ["key", "corrupt"]
        else:
            monkeypatch.setattr(export, "_work", lambda _ctx: (_ for _ in ()).throw(workflow.Unreachable("kavita")))
            monkeypatch.setattr(notify, "send", lambda *_a, **_kw: seen.append("notify"))
            with pytest.raises(workflow.Unreachable):
                export.work(ctx)
            assert seen == ["key", "notify"]


@budget(load="db")
@pytest.mark.parametrize("part_name", ["intake", "export"])
@pytest.mark.parametrize("outcome", ["clean", "unreachable"])
def test_intake_and_export_finally_raises_db_error_when_not_failed(tmp_path, monkeypatch, part_name, outcome):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        ctx = workflow.context(cfg, conn, part_name)
        ctx.kavita.refused = "401"

        def fail_cleanup(*_a, **_kw):
            msg = "cleanup lock timeout"
            raise db.LockNotAvailable(msg)

        monkeypatch.setattr(incidents, "check_key_refused", fail_cleanup)
        if part_name == "intake":
            if outcome == "unreachable":
                monkeypatch.setattr(
                    intake.workflow,
                    "end_waits",
                    lambda *_a, **_kw: (_ for _ in ()).throw(workflow.Unreachable("share", "down")),
                )
            else:
                monkeypatch.setattr(intake.workflow, "end_waits", lambda *_a, **_kw: 0)
                monkeypatch.setattr(intake.step, "sync_and_sweep", lambda _ctx: False)
                monkeypatch.setattr(intake.discovery, "scan", lambda _ctx: [])
                monkeypatch.setattr(intake.conversions, "clean_links", lambda *_a: None)
                monkeypatch.setattr(intake.conversions, "queue", lambda *_a: 0)
                monkeypatch.setattr(intake.workflow, "drain", lambda *_a, **_kw: None)
            target = intake.work
        else:
            if outcome == "unreachable":
                monkeypatch.setattr(export, "_work", lambda _ctx: (_ for _ in ()).throw(workflow.Unreachable("kavita")))
            else:
                monkeypatch.setattr(export, "_work", lambda _ctx: None)
            monkeypatch.setattr(notify, "send", fail_cleanup)
            target = export.work
        with pytest.raises(db.LockNotAvailable, match="cleanup lock timeout"):
            target(ctx)


@budget(load="db")
def test_context_rejects_both_target_series_and_target_chapters(ctx):
    with pytest.raises(ValueError, match="target_series"):
        dataclasses.replace(ctx, target_series=(1,), target_chapters=(2,))


@budget(load="db")
def test_claim_filters_by_target_series(ctx):
    alpha = add_series(ctx.conn, "Alpha", "kavita")
    beta = add_series(ctx.conn, "Beta", "kavita")
    gamma = add_series(ctx.conn, "Gamma", "kavita")
    add_chapter(ctx.conn, alpha, "a1", "junk", number=1)
    b1 = add_chapter(ctx.conn, beta, "b1", "junk", number=1)
    g1 = add_chapter(ctx.conn, gamma, "g1", "junk", number=1)

    targeted = dataclasses.replace(ctx, target_series=(beta, gamma))
    assert present(workflow.claim(targeted, ("junk",)))["id"] == b1, "skips untargeted higher-priority Alpha"
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET status = 'done', claimed_by = NULL WHERE id = %s", (b1,))
    assert present(workflow.claim(targeted, ("junk",)))["id"] == g1
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET status = 'done', claimed_by = NULL WHERE id = %s", (g1,))
    assert workflow.claim(targeted, ("junk",)) is None, "Alpha remains untouched"

    with pytest.raises(ValueError, match="targeted Context"):
        workflow.claim(targeted, ("junk",), series_id=alpha)


@budget(load="db")
def test_claim_filters_by_target_chapters_and_scopes_gates(ctx):
    series = scan_series(ctx, "S")
    c1 = junk(ctx, series, "c1", scanned=True)
    c2 = junk(ctx, series, "c2", scanned=False)
    c3 = junk(ctx, series, "c3", scanned=False)

    # Single targeted chapter: scanned c1 is not held back by unscanned siblings c2/c3.
    one = dataclasses.replace(ctx, target_chapters=(c1,))
    assert present(workflow.claim(one, ("junk", "convert")))["id"] == c1
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            "UPDATE chapter SET stage = 'convert', status = 'ready', claimed_by = NULL WHERE id = %s",
            (c1,),
        )
    assert present(workflow.claim(one, ("junk", "convert")))["id"] == c1, "convert gate ignores untargeted siblings"
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            "UPDATE chapter SET stage = 'junk', status = 'ready', claimed_by = NULL WHERE id = %s",
            (c1,),
        )

    # 2 targeted chapters: unscanned c2 still holds back scanned c1 (while untargeted c3 does not).
    two = dataclasses.replace(ctx, target_chapters=(c1, c2))
    assert present(workflow.claim(two, ("junk", "convert")))["id"] == c2
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET status = 'ready', claimed_by = NULL WHERE id = %s", (c2,))
        _save_test_scan(ctx.conn, c2, series, "c2")
    assert present(workflow.claim(two, ("junk", "convert")))["id"] == c1, "untargeted unscanned c3 does not block c1"
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            "UPDATE chapter SET stage = 'convert', status = 'ready', claimed_by = NULL WHERE id = %s",
            (c1,),
        )
    assert present(workflow.claim(two, ("junk", "convert")))["id"] == c2, (
        "convert gate still holds c1 behind targeted junk chapter c2"
    )

    # Active claim by another owner on an untargeted sibling still blocks the series.
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET status = 'ready', claimed_by = NULL WHERE id = %s", (c2,))
        ctx.conn.execute("UPDATE chapter SET status = 'claimed', claimed_by = 'process@other' WHERE id = %s", (c3,))
    with db.open_connection(ctx.cfg) as other_conn, lock.held(other_conn, ("process@other",)):
        assert workflow.claim(one, ("junk", "convert")) is None, "concurrency exclusion still holds"


@budget(load="db")
def test_end_waits_filters_by_target_series_and_target_chapters(ctx):
    s1 = add_series(ctx.conn, "Alpha", "kavita")
    s2 = add_series(ctx.conn, "Beta", "kavita")
    c1 = add_chapter(ctx.conn, s1, "a1", "junk", number=1)
    c2 = add_chapter(ctx.conn, s2, "b1", "junk", number=1)
    c3 = add_chapter(ctx.conn, s2, "b2", "junk", number=2)
    with db.transaction(ctx.conn):
        ctx.conn.execute("UPDATE chapter SET status = 'waiting', waiting_on = 'junk_decision'")

    by_chapter = dataclasses.replace(ctx, target_chapters=(c2,))
    assert workflow.end_waits(by_chapter, "junk_decision", lambda _c, _r: True) == 1
    statuses = dict(ctx.conn.execute("SELECT id, status FROM chapter").fetchall())
    assert statuses == {c1: "waiting", c2: "ready", c3: "waiting"}

    by_series = dataclasses.replace(ctx, target_series=(s2,))
    assert workflow.end_waits(by_series, "junk_decision", lambda _c, _r: True) == 1
    statuses = dict(ctx.conn.execute("SELECT id, status FROM chapter").fetchall())
    assert statuses == {c1: "waiting", c2: "ready", c3: "ready"}


@budget(load="db")
def test_run_part_skips_meta_records_when_targeted(ctx):
    s1 = add_series(ctx.conn, "Alpha", "kavita")
    c1 = add_chapter(ctx.conn, s1, "a1", "junk", number=1)
    prior = {
        f"{ctx.owner}.last_start": "2026-01-01T00:00:00+00:00",
        f"{ctx.owner}.last_end": "2026-01-01T00:05:00+00:00",
        f"{ctx.owner}.last_result": "ok",
        f"{ctx.owner}.last_success": "2026-01-01T00:05:00+00:00",
    }
    with db.transaction(ctx.conn):
        db.meta_set_many(ctx.conn, list(prior.items()))
        ctx.conn.execute("UPDATE chapter SET status = 'claimed', claimed_by = %s WHERE id = %s", (ctx.owner, c1))

    targeted = dataclasses.replace(ctx, target_series=(s1,))
    workflow.run_part(targeted, lambda _ctx: None)
    got = dict(ctx.conn.execute("SELECT key, value FROM meta WHERE key LIKE %s", (f"{ctx.owner}.%",)).fetchall())
    assert got == prior, "successful targeted run leaves existing meta run records intact"
    assert ctx.conn.execute("SELECT status, claimed_by FROM chapter WHERE id = %s", (c1,)).fetchone()[:] == (
        "ready",
        None,
    ), "still releases own dead claims"

    def boom(_ctx):
        msg = "boom"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="boom"):
        workflow.run_part(targeted, boom)
    got_after_err = dict(
        ctx.conn.execute("SELECT key, value FROM meta WHERE key LIKE %s", (f"{ctx.owner}.%",)).fetchall()
    )
    assert got_after_err == prior, "failed targeted run also leaves existing meta run records intact"
