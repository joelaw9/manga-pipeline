"""The Mixed tab (plan mixed-review, Plan C step 3): its list and buttons, with a fake command for the program's CLI.

No command runs: the tab's run is a fake recording each argv and answering with an exit and output; one may change
the database as the real command would. The runner's claude, file reads and renders are World's fakes.
"""

import json

import pytest

from manga_pipeline import cli, db, errors
from scripts.human_review import mixed, mixed_tab

from tests.builders import add_chapter
from tests.test_human_review_mixed import EDIT, NEAR, World, ident, sent
from tests.timing import budget


class Command:
    """A fake command: records each argv, runs during (the command's effect) and answers with exit and output."""

    def __init__(self, code=0, output="queued", during=None):
        """Answer every call with code and output; run during(argv) first."""
        self.code, self.output, self.during = code, output, during
        self.calls: list[list[str]] = []

    def __call__(self, argv):
        """Run 1 command."""
        self.calls.append(argv)
        if self.during is not None:
            self.during(argv)
        return self.code, self.output


class TabWorld(World):
    """World with the tab over a fake command."""

    def __init__(self, tmp_path, monkeypatch):
        """Build the World, then the tab on its runner."""
        super().__init__(tmp_path, monkeypatch)
        self.command = Command()
        self.tab = mixed_tab.Tab(self.cfg, "site.yaml", self.runner, self.command)


@pytest.fixture
def tab(tmp_path, monkeypatch):
    w = TabWorld(tmp_path, monkeypatch)
    yield w
    w.conn.close()


def proposed(w):
    """Mark a unit, give it 1 file and let the runner propose its cut; return (unit, decision, file)."""
    unit, did = w.mark()
    fid = w.file("c1")
    w.seen(NEAR, "c1")
    assert w.runner.once().startswith("ok: 1 proposed"), "the runner proposes the cut"
    return unit, did, fid


def queue_rewrite(w, fid):
    """Set a rewrite pending on a file, as `rewrite cut-strip` queues it."""
    with db.transaction(w.conn):
        w.conn.execute(
            "UPDATE published_file SET pending_path = 'p', pending_staged = 's', pending_step = 0 WHERE id = %s",
            (fid,),
        )


def finish_rewrite(w, fid, *, changed=True):
    """End a file's pending rewrite, as export finishes it (changed: its file written again) or `rewrite drop` does."""
    with db.transaction(w.conn):
        w.conn.execute(
            "UPDATE published_file SET pending_path = NULL, pending_staged = NULL, pending_step = NULL,"
            " size = size + %s WHERE id = %s",
            (1 if changed else 0, fid),
        )


def state(w, unit, fid):
    return w.pairs()[unit][fid]


@budget(load="db", seconds=10)
def test_apply_runs_the_command_and_stores_its_exit_and_output(tab):
    unit, _, fid = proposed(tab)
    tab.command.during = lambda _argv: queue_rewrite(tab, fid)
    got = tab.tab.apply(unit, fid)
    (argv,) = tab.command.calls
    assert argv[1:] == [
        "-m",
        "manga_pipeline.cli",
        "--config",
        "site.yaml",
        "rewrite",
        "cut-strip",
        str(fid),
        "0:100",
    ], "the proposal's cut runs as the program's command on the server's config"
    assert (got["did"], got["exit"], got["output"]) == ("queued", 0, "queued"), "its exit and output are returned"
    pair = state(tab, unit, fid)
    assert pair["state"] == "queued", "exit 0: queued until the rewrite finishes"
    assert pair["run"] is not None, "the run is stored"
    assert (pair["run"]["argv"], pair["run"]["exit"], pair["run"]["output"]) == (argv, 0, "queued"), (
        "argv, exit, output"
    )


@budget(load="db", seconds=10)
def test_an_apply_that_exits_1_leaves_the_pair_proposed_with_its_output(tab):
    unit, _, fid = proposed(tab)
    tab.command.code, tab.command.output = 1, "refused: the file is busy"
    assert tab.tab.apply(unit, fid)["did"] == "not queued", "not queued"
    pair = state(tab, unit, fid)
    assert pair["state"] == "proposed", "an exit 1 leaves it proposed"
    assert pair["run"] is not None, "the run is stored"
    assert (pair["run"]["exit"], pair["run"]["output"]) == (1, "refused: the file is busy"), "with its output shown"


@budget(load="db", seconds=10)
def test_a_file_changed_since_the_proposal_is_not_cut_and_goes_back_to_work(tab):
    unit, _, fid = proposed(tab)
    with db.transaction(tab.conn):
        tab.conn.execute("UPDATE published_file SET size = 11 WHERE id = %s", (fid,))
    assert "changed since the proposal" in str(tab.tab.apply(unit, fid)["did"]), "the person is told"
    assert tab.command.calls == [], "no command runs"
    pair = state(tab, unit, fid)
    assert (pair["state"], pair["error"]) == (None, "file changed since the proposal"), "back as never proposed"
    with db.read_only_snapshot(tab.cfg) as conn:
        work = [(w.mark.unit, w.file.id) for w in mixed.work(tab.cfg, conn, tab.pairs())]
    assert work == [(unit, fid)], "it goes back to Claude on the next run"


@budget(load="db", seconds=10)
def test_queued_turns_applied_once_the_rewrite_is_no_longer_pending(tab):
    unit, _, fid = proposed(tab)
    tab.command.during = lambda _argv: queue_rewrite(tab, fid)
    tab.tab.apply(unit, fid)
    tab.tab.listing()
    assert state(tab, unit, fid)["state"] == "queued", "queued while pending_path is set"
    finish_rewrite(tab, fid)
    (mark,) = tab.tab.listing()["marks"]
    assert mark["files"][0]["pair"]["state"] == "applied", "applied once pending_path clears"
    assert state(tab, unit, fid)["state"] == "applied", "and stored so"


@budget(load="db", seconds=10)
def test_a_rewrite_ended_without_changing_the_file_leaves_the_pair_proposed(tab):
    unit, _, fid = proposed(tab)
    tab.command.during = lambda _argv: queue_rewrite(tab, fid)
    tab.tab.apply(unit, fid)
    finish_rewrite(tab, fid, changed=False)  # `rewrite drop`
    tab.tab.listing()
    pair = state(tab, unit, fid)
    assert (pair["state"], pair["error"]) == ("proposed", "its rewrite ended without changing the file"), "not applied"


@budget(load="db", seconds=10)
def test_revise_sends_the_note_on_the_next_run_and_resets_the_attempts(tab):
    unit, _, fid = proposed(tab)

    def failed(now):
        now[unit][fid]["state"], now[unit][fid]["attempts"] = "failed", 2

    tab.runner.store.apply(failed)
    assert tab.runner.once() == "no work", "a failed pair is not sent"
    tab.tab.revise(unit, fid, "cut 20 rows lower")
    pair = state(tab, unit, fid)
    assert (pair["state"], pair["attempts"]) == ("revise", 0), "revise, its attempts reset"
    tab.runner.once()
    assert sent(tab.fake.calls[-1]) == [(unit, fid)], "the next run sends it"
    assert "cut 20 rows lower" in tab.fake.calls[-1].manifest, "with the note"


@pytest.mark.parametrize("note", ["", "  "])
@budget(load="db", seconds=10)
def test_revise_needs_a_note(tab, note):
    unit, _, fid = proposed(tab)
    with pytest.raises(errors.Refused):
        tab.tab.revise(unit, fid, note)


@budget(load="db", seconds=10)
def test_reject_and_a_queued_pair_neither_revised_nor_rejected(tab):
    unit, _, fid = proposed(tab)
    tab.tab.reject(unit, fid)
    assert state(tab, unit, fid)["state"] == "rejected", "rejected: no cut for this file"
    assert tab.runner.once() == "no work", "and not sent again"

    def queued(now):
        now[unit][fid]["state"] = "queued"

    tab.runner.store.apply(queued)
    for button in (lambda: tab.tab.revise(unit, fid, "x"), lambda: tab.tab.reject(unit, fid)):
        with pytest.raises(errors.Refused):
            button()


@budget(load="db", seconds=10)
def test_rebuild_runs_its_command_on_a_cited_file_only(tab):
    unit, did = tab.mark()
    cited, other = tab.file("c1"), tab.file("c2")
    tab.seen(NEAR, "c2")
    chapter = add_chapter(tab.conn, tab.series, ident("c1"), stage="convert", status="done")
    with db.transaction(tab.conn):
        edit = EDIT | {"strip_removed": [{"start": 0, "end": 10, "why": "junk", "decision": did}]}
        tab.conn.execute("INSERT INTO chapter_edit (chapter_id, edit) VALUES (%s, %s)", (chapter, json.dumps(edit)))
        tab.conn.execute("UPDATE published_file SET junk_chapter = %s WHERE id = %s", (chapter, cited))
    got = tab.tab.rebuild(unit, cited)
    (argv,) = tab.command.calls
    assert argv[-3:] == ["rewrite", "rebuild", str(cited)], "rewrite rebuild FILE"
    assert (got["exit"], state(tab, unit, cited)["run"]["argv"]) == (0, argv), "its exit and output stored"
    with pytest.raises(errors.Refused):
        tab.tab.rebuild(unit, other)  # a file that lost no content with the unit


@budget(load="db", seconds=10)
def test_done_runs_junk_mixed_done_on_the_marks_decision(tab):
    unit, did, _ = proposed(tab)
    got = tab.tab.done(unit)
    (argv,) = tab.command.calls
    assert argv[-4:] == ["junk", "mixed", str(did), "--done"], "junk mixed ID --done"
    assert (got["did"], got["exit"]) == ("mark ended", 0), "its exit returned"


@budget(load="db", seconds=10)
def test_add_file_lists_a_file_the_person_names(tab):
    unit, _ = tab.mark()
    fid = tab.file("c9")  # no sighting: the database cannot find it
    assert tab.tab.listing()["marks"][0]["files"] == [], "not found by the database"
    tab.tab.add(unit, fid)
    (listed,) = tab.tab.listing()["marks"][0]["files"]
    assert (listed["id"], listed["pair"]["added"]) == (fid, True), "listed as added"
    for bad in (fid, 99999):  # listed already; no such file
        with pytest.raises(errors.Refused):
            tab.tab.add(unit, bad)


@budget(load="db", seconds=10)
def test_a_button_on_a_pair_a_command_runs_on_is_refused(tab):
    unit, _, fid = proposed(tab)
    refused: list[str] = []

    def again(_argv):
        try:
            tab.tab.reject(unit, fid)
        except errors.Refused as e:
            refused.append(str(e))

    tab.command.during = again
    tab.tab.apply(unit, fid)
    assert refused == ["a command runs on this file now: wait for it"], "1 command per pair at a time"


@budget(load="db", seconds=10)
def test_a_pair_stored_before_runs_were_kept_still_reads(tab):
    unit, _, fid = proposed(tab)
    raw = json.loads(tab.runner.store.path.read_text(encoding="utf-8"))
    del raw[unit][str(fid)]["run"]
    tab.runner.store.path.write_text(json.dumps(raw), encoding="utf-8")
    assert state(tab, unit, fid)["run"] is None, "step 2's pairs read as having no run"


@budget(load="db", seconds=10)
def test_a_list_read_while_an_apply_queues_leaves_the_pair_queued(tab, monkeypatch):
    unit, _, fid = proposed(tab)
    real = mixed.marks_and_files

    def apply_meanwhile(cfg, conn, stored):
        """End the Apply after the list's snapshot opened: its pending row unseen, its queued state seen."""
        queue_rewrite(tab, fid)

        def queued(now):
            now[unit][fid]["state"] = "queued"

        tab.runner.store.apply(queued)
        return real(cfg, conn, stored)

    monkeypatch.setattr(mixed, "marks_and_files", apply_meanwhile)
    tab.tab.listing()
    assert state(tab, unit, fid)["state"] == "queued", "a pair queued after the snapshot opened is not settled by it"


@budget(load="db", seconds=10)
def test_an_applied_file_restored_is_revised_back_to_claude(tab):
    unit, _, fid = proposed(tab)
    tab.command.during = lambda _argv: queue_rewrite(tab, fid)
    tab.tab.apply(unit, fid)
    finish_rewrite(tab, fid)
    tab.tab.listing()
    tab.tab.revise(unit, fid, "restored: the cut took art; cut 30 rows higher")
    assert state(tab, unit, fid)["state"] == "revise", "an applied pair goes back to Claude with the note"


@budget(load="db", seconds=10)
def test_adding_a_file_keeps_a_pair_stored_before(tab):
    unit, _, fid = proposed(tab)
    with db.transaction(tab.conn):  # out of the list for a while: no longer confirmed
        tab.conn.execute("UPDATE published_file SET state = 'unconfirmed' WHERE id = %s", (fid,))
    tab.tab.add(unit, fid)
    pair = state(tab, unit, fid)
    assert (pair["added"], pair["state"], pair["proposal"]["spec"]) == (True, "proposed", "0:100"), "history kept"


@budget(load="db", seconds=10)
def test_every_command_the_tab_runs_parses_as_the_program_s_cli(tab):
    unit, did = tab.mark()
    fid = tab.file("c1")
    tab.seen(NEAR, "c1")
    tab.runner.once()
    tab.tab.apply(unit, fid)
    chapter = add_chapter(tab.conn, tab.series, ident("c1"), stage="convert", status="done")
    with db.transaction(tab.conn):
        edit = EDIT | {"strip_removed": [{"start": 0, "end": 10, "why": "junk", "decision": did}]}
        tab.conn.execute("INSERT INTO chapter_edit (chapter_id, edit) VALUES (%s, %s)", (chapter, json.dumps(edit)))
        tab.conn.execute("UPDATE published_file SET junk_chapter = %s WHERE id = %s", (chapter, fid))
    tab.tab.rebuild(unit, fid)
    tab.tab.done(unit)
    assert len(tab.command.calls) == 3, "apply, rebuild, done"
    for argv in tab.command.calls:
        cli.parser().parse_args(argv[3:])  # argparse exits 2 on an argv the CLI does not take
