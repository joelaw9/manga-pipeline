"""The mixed runner (plan mixed-review, Plan C step 2): work, sessions with a fake claude, and what a reply writes.

No real claude starts: the runner's launch is a fake returning Claude's final text. The share reads (file_size) and
the preview renders (render) are fakes too: the preview commands are step 1's and tested there.
"""

import json
import sys
import zipfile

import pytest

from manga_pipeline import config, db, errors, names, pause, workflow
from manga_pipeline.junk import candidates, redecide, review_run, store
from scripts.human_review import mixed, refresh, server

from tests.builders import add_chapter, add_series, adopted, one
from tests.timing import budget

AT = "2026-11-25T00:00:00+00:00"
KEY = "0f0f0f0f0f0f0f0f|0.7"
NEAR = "0f0f0f0f0f0f0f0e|0.7"  # 1 bit from KEY: the store's rule matches them
OTHER = "f0f0f0f0f0f0f0f0|0.7"  # far from KEY


def ident(label):
    """Return the chapter identity of a label c<N>: chapter N."""
    return names.identity(names.parse(f"Ch.{label[1:]}"))


REAL_SIZE = mixed.file_size  # the world fakes it
EDIT = {
    "drop_pages": [],
    "strip_removed": [],
    "bands": [],
    "join": [],
    "split": False,
    "split_pages": None,
    "blank": [],
}


class Fake:
    """A fake claude: answers each session with the reply built from the pairs it was sent; records the calls."""

    def __init__(self, reply, status="ok: 3 turn(s)", during=None):
        """Answer with reply (a builder of the text from the pairs sent) and status; run during before answering."""
        self.reply = reply
        self.status, self.during = status, during
        self.calls: list[review_run.Call] = []

    def __call__(self, call):
        """Run 1 session: record its call, then answer."""
        self.calls.append(call)
        if self.during is not None:
            self.during()
        return review_run.Outcome(self.status, ran=True, text=str(self.reply(sent(call))))


def sent(call):
    """Return the (unit, file) pairs a session's manifest names, in order."""
    out = []
    for line in call.manifest.splitlines():
        if line.startswith("### unit "):
            unit, _, fid = line.removeprefix("### unit ").partition(", file ")
            out.append((unit, int(fid)))
    return out


def answer(kind="cut", spec=None):
    """Return a reply builder answering every pair sent with kind (spec: a cut's 0:100, else '', unless given)."""

    def build(pairs):
        given = spec if spec is not None else "0:100" if kind == "cut" else ""
        files = [{"unit": u, "file": f, "answer": kind, "spec": given, "why": "the credit"} for u, f in pairs]
        return json.dumps({"files": files})

    return build


class World:
    """1 strip series S with confirmed files; marks on block units; a runner over a fake claude."""

    def __init__(self, tmp_path, monkeypatch):
        """Build the site, series S and a runner whose file reads, renders and claude are fakes."""
        cfg = adopted(tmp_path)
        cfg["junk"]["claude_path"] = sys.executable  # an executable: claude_command checks it; launch is faked
        self.cfg = cfg
        self.conn = db.connect(cfg)
        self.series = add_series(self.conn, "S")
        with db.transaction(self.conn):
            self.conn.execute("UPDATE series SET rules_key = 'S', kavita_series_id = 7 WHERE id = %s", (self.series,))
            self.conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'strip', 'record')",
                (self.series,),
            )
        self.review = server.check_folder(cfg)
        self.review.mkdir()
        self.sizes: list[int] = []
        monkeypatch.setattr(mixed, "file_size", self._size)
        monkeypatch.setattr(mixed, "render", self._render)
        self.rendered: list[tuple[int, list[str]]] = []
        self.fake = Fake(answer())
        self.runner = mixed.Runner(cfg, self.review, lambda _conn: True, self.fake)

    def _size(self, _cfg, f):
        self.sizes.append(f.id)
        return 1000

    def _render(self, _cfg, f, tokens, into):
        self.rendered.append((f.id, tokens))
        into.mkdir(parents=True, exist_ok=True)
        (into / "cut.png").write_bytes(b"png")
        return ["cut.png"], [f"range {tokens[0]}"]

    def file(self, identity, origin="pipeline"):
        """Add a confirmed file of S with identity; return its id."""
        with db.transaction(self.conn):
            return one(
                self.conn,
                """INSERT INTO published_file (series_id, library_path, identity, state, size, comicinfo_series,
                    comicinfo_number, origin, source, source_name, kind)
                VALUES (%s, %s, %s, 'confirmed', 10, 'S', '1', %s, 'Src', %s, 'main') RETURNING id""",
                (self.series, f"library/S/{identity}.cbz", ident(identity), origin, identity),
            )

    def seen(self, key, identity):
        """Record a sighting of a block unit with key in S's chapter identity."""
        with db.transaction(self.conn):
            self.conn.execute(
                """INSERT INTO junk_seen (series_key, kind, key, identity, first_seen, origin)
                VALUES ('S', 'block', %s, %s, %s, 'pipeline')""",
                (key, ident(identity), AT),
            )

    def mark(self, key=KEY, at=AT):
        """Add a junk block decision with kept images on key and mark it mixed; return (unit id, decision id)."""
        with db.transaction(self.conn):
            row = store.write(
                self.conn,
                [
                    {
                        "series_key": "S",
                        "kind": "block",
                        "key": key,
                        "verdict": "junk",
                        "decider": "claude",
                        "decided_at": at,
                        "source": None,
                        "images": f"d-{key[:4]}",
                    }
                ],
                store.new_act(self.conn, "test", at),
            )[0]
        folder = config.abs_path(self.cfg["paths"]["candidates"]) / candidates.DECIDED / f"d-{key[:4]}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "unit.png").write_bytes(b"unit")
        (folder / "context.png").write_bytes(b"context")
        act = redecide.mixed(self.conn, [row], "the credit card over the title", at)
        did = one(self.conn, "SELECT decision FROM junk_act_row WHERE act = %s AND change = 'wrote'", (act,))
        return refresh.unit_id(("S", "block", refresh.md5(key))), did

    def pairs(self):
        """Return every stored pair."""
        return self.runner.store.all()


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    yield w
    w.conn.close()


@budget(load="db", seconds=10)
def test_work_is_the_open_marks_unproposed_and_revise_pairs_less_busy_and_cited_files(world):
    unit, _ = world.mark()
    plain, busy, cited, revised, proposed = (world.file(f"c{n}") for n in range(5))
    adopted_file = world.file("c5", origin="library")  # the previews refuse an adopted file
    for n in range(6):
        world.seen(NEAR, f"c{n}")
    chapter = add_chapter(world.conn, world.series, ident("c2"), stage="convert")
    with db.transaction(world.conn):
        world.conn.execute("UPDATE published_file SET indexed_since = %s WHERE id = %s", (AT, busy))
        decision = one(world.conn, "SELECT id FROM junk_decision WHERE key = %s ORDER BY id LIMIT 1", (KEY,))
        edit = EDIT | {"strip_removed": [{"start": 0, "end": 10, "why": "junk", "decision": decision}]}
        world.conn.execute("INSERT INTO chapter_edit (chapter_id, edit) VALUES (%s, %s)", (chapter, json.dumps(edit)))
        world.conn.execute("UPDATE published_file SET junk_chapter = %s WHERE id = %s", (chapter, cited))

    def states(now):
        now[unit] = {
            revised: mixed.new_pair() | {"state": "revise"},
            proposed: mixed.new_pair() | {"state": "proposed"},
        }

    world.runner.store.apply(states)
    with db.read_only_snapshot(world.cfg) as conn:
        got = [(w.mark.unit, w.file.id) for w in mixed.work(world.cfg, conn, world.pairs())]
        _, files, cited_by_unit, rows = mixed.marks_and_files(world.cfg, conn, world.pairs())
    assert files[unit] == [plain, busy, cited, revised, proposed, adopted_file], "every sighted file is the mark's"
    assert cited_by_unit[unit] == {cited}, "1 cited by its junk edit"
    assert "busy" in str(rows[busy].refused), "1 busy, as the previews judge it"
    assert "adopted" in str(rows[adopted_file].refused), "1 adopted, which the previews refuse"
    assert got == [(unit, plain), (unit, revised)], "the unproposed and revise pairs; the rest left out"


@budget(load="db", seconds=10)
def test_a_session_proposes_each_pair_with_its_preview_and_unchanged_values(world):
    unit, _ = world.mark()
    fid = world.file("c1")
    world.seen(NEAR, "c1")
    assert world.runner.once().startswith("ok: 1 proposed"), "1 pair proposed"
    pair = world.pairs()[unit][fid]
    assert pair["state"] == "proposed", "the answer is a proposal"
    assert pair["proposal"] == {"answer": "cut", "spec": "0:100", "why": "the credit"}, "Claude's answer kept"
    assert pair["unchanged"]["library_path"] == "library/S/c1.cbz", "the file's UNCHANGED values kept"
    assert (world.review / mixed.FOLDER / unit / str(fid) / "cut.png").read_bytes() == b"png", "its preview kept"
    (call,) = world.fake.calls
    assert f"Bash({call.prefix} mixed-preview *)" in call.cmd, "Claude may run the preview command"
    assert not any("rewrite" in part for part in call.cmd), "and no rewrite command"
    assert world.runner.once() == "no work", "a proposed pair is not sent again"


@budget(load="db", seconds=10)
def test_a_mark_keeps_its_proposals_after_an_act_gives_it_a_new_id(world):
    unit, did = world.mark()
    fid = world.file("c1")
    world.seen(NEAR, "c1")
    world.runner.once()
    done = redecide.mixed_done(world.conn, [did], AT)  # 2 acts: the mark ended, then set again, on a new row
    ended = one(world.conn, "SELECT decision FROM junk_act_row WHERE act = %s AND change = 'wrote'", (done,))
    act = redecide.mixed(world.conn, [ended], "the credit card", AT)
    new = one(world.conn, "SELECT decision FROM junk_act_row WHERE act = %s AND change = 'wrote'", (act,))
    assert new != did, "the mark is on a new row"
    assert world.runner.once() == "no work", "the proposal still stands for the unit"
    assert world.pairs()[unit][fid]["state"] == "proposed", "kept by unit"


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        json.dumps({"answers": []}),
        lambda pairs: json.dumps(
            {"files": [{"unit": pairs[0][0], "file": 999, "answer": "none", "spec": "", "why": ""}]}
        ),
        answer(spec="head:0"),  # parse_specs refuses N 0
        answer(spec="12:bottom:40"),  # a crop-page spec for a strip file
        answer("none", "head:10"),  # a spec beside no cut
    ],
)
@budget(load="db", seconds=10)
def test_a_malformed_reply_writes_nothing_and_counts_1_attempt(world, reply):
    unit, _ = world.mark()
    fid = world.file("c1")
    world.seen(NEAR, "c1")
    world.fake.reply = reply if callable(reply) else lambda _pairs: reply
    assert world.runner.once().startswith("malformed reply"), "the reply is refused"
    pair = world.pairs()[unit][fid]
    assert (pair["state"], pair["proposal"], pair["attempts"]) == (None, None, 1), "nothing written but 1 attempt"
    assert not (world.review / mixed.FOLDER).exists(), "no preview kept"


@budget(load="db", seconds=10)
def test_a_pair_failing_2_sessions_turns_failed_and_sessions_wait_30_min(world, monkeypatch):
    unit, _ = world.mark()
    fid = world.file("c1")
    world.seen(NEAR, "c1")
    world.fake.status = "error: claude exited 1"
    clock = [1000.0]
    monkeypatch.setattr(mixed.time, "monotonic", lambda: clock[0])
    assert world.runner.once().startswith("session failed"), "a failed session"
    assert world.runner.once() == "waiting after a failed session", "no session within 30 min of a failed one"
    clock[0] += mixed.FAILED_WAIT_S + 1
    world.runner.once()
    pair = world.pairs()[unit][fid]
    assert (pair["state"], pair["attempts"]) == ("failed", 2), "2 failed sessions: failed"
    clock[0] += mixed.FAILED_WAIT_S + 1
    assert world.runner.once() == "no work", "a failed pair is not resent"
    assert len(world.fake.calls) == 2, "2 sessions in all"


@budget(load="db", seconds=10)
def test_no_session_starts_while_paused(world):
    world.mark()
    world.file("c1")
    world.seen(NEAR, "c1")
    pause.set_pause(world.conn)
    assert world.runner.once().startswith("paused"), "paused: nothing starts"
    assert world.fake.calls == [], "claude not started"


@budget(load="db", seconds=10)
def test_an_answer_for_a_pair_changed_during_the_session_is_dropped(world):
    unit, _ = world.mark()
    fid = world.file("c1")
    world.seen(NEAR, "c1")

    def reject(now):
        now.setdefault(unit, {})[fid] = mixed.new_pair() | {"state": "rejected"}

    world.fake.during = lambda: world.runner.store.apply(reject)
    assert world.runner.once().startswith("ok: 0 proposed, 1 dropped"), "the answer is dropped"
    assert world.pairs()[unit][fid]["state"] == "rejected", "the person's Reject wins"


@pytest.mark.parametrize("kind", ["none", "impossible"])
@budget(load="db", seconds=10)
def test_none_and_impossible_are_proposals_not_resent(world, kind):
    unit, _ = world.mark()
    fid = world.file("c1")
    world.seen(NEAR, "c1")
    world.fake.reply = answer(kind)
    world.runner.once()
    pair = world.pairs()[unit][fid]
    assert (pair["state"], pair["proposal"]["answer"], pair["previews"]) == ("proposed", kind, []), "kept, no preview"
    assert world.runner.once() == "no work", f"{kind} waits for the person"
    assert world.rendered == [], "nothing to render"


@budget(load="db", seconds=10)
def test_a_session_takes_at_most_10_pairs_oldest_mark_first(world):
    old, _ = world.mark(OTHER, "2026-11-01T00:00:00+00:00")
    new, _ = world.mark(KEY, AT)
    files = [world.file(f"c{n}") for n in range(8)]
    for n in range(8):
        world.seen(NEAR, f"c{n}")
        world.seen(OTHER, f"c{n}")
    world.runner.once()
    first = sent(world.fake.calls[0])
    assert len(first) == mixed.PAIRS_MAX, "10 pairs per session"
    assert first[:8] == [(old, f) for f in files], "the oldest mark's pairs first"
    world.runner.once()
    assert sent(world.fake.calls[1]) == [(new, f) for f in files[2:]], "the rest in the next session"


@budget(load="db", seconds=10)
def test_a_revise_pair_is_sent_with_its_last_answer_and_notes(world):
    unit, _ = world.mark()
    fid = world.file("c1")
    world.seen(NEAR, "c1")
    world.runner.once()

    def revise(now):
        now[unit][fid]["state"] = "revise"
        now[unit][fid]["notes"].append({"at": AT, "text": "cut 20 rows lower"})

    world.runner.store.apply(revise)
    world.runner.once()
    manifest = world.fake.calls[1].manifest
    assert "your last answer:" in manifest, "the last answer goes with it"
    assert "cut 20 rows lower" in manifest, "and the person's note"
    assert world.pairs()[unit][fid]["state"] == "proposed", "answered again"


@budget(load="db", seconds=10)
def test_an_unreadable_file_is_not_sent_and_counts_1_attempt(world, monkeypatch):
    unit, _ = world.mark()
    fid = world.file("c1")
    world.seen(NEAR, "c1")

    def missing(_cfg, _f):
        msg = "its library file is missing"
        raise errors.CommandError(msg)

    monkeypatch.setattr(mixed, "file_size", missing)
    assert world.runner.once() == "no file read", "no session"
    assert world.fake.calls == [], "claude not started"
    pair = world.pairs()[unit][fid]
    assert (pair["attempts"], pair["error"]) == (1, f"file {fid} not read: its library file is missing"), "counted"


@budget(load="db", seconds=10)
def test_no_token_stops_the_runner_until_restart(world):
    world.mark()
    world.file("c1")
    world.seen(NEAR, "c1")
    world.cfg["junk"]["claude_token"] = None
    assert world.runner.once().startswith("stopped"), "a start error stops the runner"
    assert world.runner.status["stopped"], "the header shows why"
    assert world.runner.once().startswith("stopped"), "it stays stopped"
    assert world.fake.calls == [], "claude not started"


@budget(load="db", seconds=10)
def test_file_size_counts_a_pages_files_archive_pages(world):
    cbz = config.abs_path(world.cfg["paths"]["library"]) / "S" / "f.cbz"
    cbz.parent.mkdir(parents=True)
    with zipfile.ZipFile(cbz, "w") as z:
        for name in ("001.png", "002.png", "ComicInfo.xml"):
            z.writestr(name, b"x")
    f = mixed.FileRow(
        id=1,
        library_path="library/S/f.cbz",
        pending_path=None,
        pending_error=None,
        refused=None,
        layout="pages",
        edit=None,
        unchanged={},
    )
    assert REAL_SIZE(world.cfg, f) == 2, "the archive's pages, ComicInfo.xml not one"


@budget(load="db", seconds=10)
def test_a_mixed_json_that_is_no_proposals_file_is_refused(tmp_path):
    path = tmp_path / mixed.FILE
    path.write_text(json.dumps({"u": {"1": {"state": "odd"}}}), encoding="utf-8")
    with pytest.raises(mixed.MixedError):
        mixed.read(path)


@pytest.mark.parametrize("outage", ["unreachable", "unmounted"])
@budget(load="db", seconds=10)
def test_a_share_outage_charges_no_pair(world, monkeypatch, outage):
    unit, _ = world.mark()
    fid = world.file("c1")
    world.seen(NEAR, "c1")

    def fail(_cfg, _f):
        if outage == "unreachable":
            raise errors.Unreachable(workflow.SHARE, str(outage))
        msg = "its library file is missing"
        raise errors.CommandError(msg)

    monkeypatch.setattr(mixed, "file_size", fail)
    monkeypatch.setattr(mixed.preflight, "share_present", lambda _cfg: False)
    assert world.runner.once().startswith("share"), "the look ends on the share's failure"
    assert world.fake.calls == [], "claude not started"
    assert unit not in world.pairs() or fid not in world.pairs()[unit], "no attempt charged"


@budget(load="db", seconds=10)
def test_stale_code_stops_the_runner(world):
    world.mark()
    world.file("c1")
    world.seen(NEAR, "c1")
    runner = mixed.Runner(world.cfg, world.review, lambda _conn: False, world.fake)
    assert runner.once() == "stale code", "newer code in the database: no session"
    assert runner.stopped, "and the runner stops for good"
    assert world.fake.calls == [], "claude not started"


@budget(load="db", seconds=10)
def test_an_answer_for_a_pair_given_a_note_during_the_session_is_dropped(world):
    unit, _ = world.mark()
    fid = world.file("c1")
    world.seen(NEAR, "c1")
    world.runner.once()

    def revise(now):
        now[unit][fid]["state"] = "revise"
        now[unit][fid]["notes"].append({"at": AT, "text": "lower"})

    world.runner.store.apply(revise)

    def another_note(now):
        now[unit][fid]["notes"].append({"at": AT, "text": "and narrower"})

    world.fake.during = lambda: world.runner.store.apply(another_note)
    assert world.runner.once().startswith("ok: 0 proposed, 1 dropped"), "a note added meanwhile drops the answer"
    assert world.pairs()[unit][fid]["state"] == "revise", "the pair waits for the next session with both notes"
