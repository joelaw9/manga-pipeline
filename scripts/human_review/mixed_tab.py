"""The Mixed tab (plan mixed-review, Plan C step 3): the open mixed marks' files, Claude's proposals and the buttons.

The list (listing) reads the open marks and their files in 1 snapshot (mixed.marks_and_files) with each pair as
mixed.json keeps it; a `queued` pair whose rewrite is no longer pending is settled first: `applied` when its file's
page_removal.UNCHANGED values moved since the proposal, else back to `proposed` (the rewrite was dropped).

Buttons, per pair: Apply (a `proposed` cut: the file's UNCHANGED values compared with those stored, a difference sends
the pair back to Claude as never proposed; else `rewrite cut-strip` or `rewrite crop-page` FILE SPEC as a command,
whose exit and output are stored: exit 0 `queued`, else it stays `proposed`), Revise (a note: `revise`, the attempts
reset, so the runner sends it again), Reject (`rejected`), Rebuild (a cited file: `rewrite rebuild FILE` as a command,
its exit and output stored); per mark: Add file (a pair the person names) and Done (`junk mixed ID --done` as a
command). The commands run as the program's CLI on the server's config, each taking its own locks and checks (AGENTS:
locks only in the entry point); 1 command per pair at a time.
"""

import json
import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import cast

from manga_pipeline import config, db, errors, page_removal
from scripts.human_review import mixed

log = logging.getLogger("manga_pipeline.human_review")

COMMAND_TIMEOUT_S = 15 * 60  # seconds a command may run
# applied too: after `rewrite restore`, the restored file goes back to Claude with the person's note
REVISABLE: tuple[mixed.State | None, ...] = ("proposed", "failed", "rejected", "applied")
REJECTABLE: tuple[mixed.State | None, ...] = (None, "proposed", "revise", "failed")
FILE_EXISTS = "SELECT 1 FROM published_file WHERE id = %s"

type Json = mixed.Json
type Command = Callable[[list[str]], tuple[int | None, str]]  # argv -> (exit, None when timed out; output)


def run_command(argv: list[str]) -> tuple[int | None, str]:
    """Run argv; return its exit (None when it ran past COMMAND_TIMEOUT_S) and its output, stdout then stderr."""
    try:
        done = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=COMMAND_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired as e:  # its output is bytes on POSIX whatever text= says
        out = "".join(_text(part) for part in (e.stdout, e.stderr))
        return None, f"{out}\ntimed out after {COMMAND_TIMEOUT_S} s"
    return done.returncode, done.stdout + done.stderr


def _text(part: bytes | str | None) -> str:
    return part.decode("utf-8", errors="replace") if isinstance(part, bytes) else part or ""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _plain(values: dict[str, Json]) -> Json:
    """Return values as mixed.json would give them back (dates and other values through JSON)."""
    return cast("Json", json.loads(json.dumps(values, default=str)))


class Tab:
    """The tab's list and buttons over the runner's mixed.json."""

    def __init__(
        self, cfg: config.Config, config_path: str | None, runner: mixed.Runner, run: Command = run_command
    ) -> None:
        """Serve cfg's database and the runner's store; commands run with --config config_path (None: none) by run."""
        self.cfg = cfg
        self.runner = runner
        self.store = runner.store
        self._config = config_path
        self._run = run
        self._lock = threading.Lock()
        self._busy: set[tuple[str, int]] = set()  # pairs a command runs on; (unit, 0): the mark's Done

    def cli(self, *args: str) -> list[str]:
        """Return the argv of a program command on the server's config."""
        given = ["--config", self._config] if self._config else []
        return [sys.executable, "-m", "manga_pipeline.cli", *given, *args]

    @contextmanager
    def _claim(self, unit: str, fid: int) -> Generator[None]:
        """Hold a pair for 1 button; errors.Refused when a command runs on it."""
        with self._lock:
            if (unit, fid) in self._busy:
                msg = "a command runs on this file now: wait for it"
                raise errors.Refused(msg)
            self._busy.add((unit, fid))
        try:
            yield
        finally:
            with self._lock:
                self._busy.discard((unit, fid))

    def _read(
        self, stored: dict[str, dict[int, mixed.Pair]] | None = None
    ) -> tuple[list[mixed.Mark], dict[str, list[int]], dict[str, set[int]], dict[int, mixed.FileRow]]:
        """Read the open marks and their files in 1 snapshot, with stored (read now when None) as the pairs."""
        pairs = self.store.all() if stored is None else stored
        with db.read_only_snapshot(self.cfg) as conn:
            return mixed.marks_and_files(self.cfg, conn, pairs)

    def _mark(self, unit: str) -> tuple[mixed.Mark, list[int], set[int], dict[int, mixed.FileRow]]:
        """Return an open mark, its files, its cited ones and the files' rows; errors.Refused when none is open."""
        marks, files, cited, rows = self._read()
        mark = next((m for m in marks if m.unit == unit), None)
        if mark is None:
            msg = f"unit {unit} has no open mixed mark: reload"
            raise errors.Refused(msg)
        return mark, files[unit], cited[unit], rows

    def listing(self) -> dict[str, Json]:
        """Return the open marks, each with its files and their pairs; settle queued pairs first (module docstring)."""
        # the pairs read before the snapshot opens: a pair queued by then had its rewrite committed before it, so a
        # row with no pending_path is its end; a pair queued later is settled by a later list
        before = self.store.all()
        marks, files, cited, rows = self._read(before)
        due = {
            (unit, fid)
            for unit, pairs in before.items()
            for fid, pair in pairs.items()
            if pair["state"] == "queued" and fid in rows and rows[fid].pending_path is None
        }

        def settle(now: dict[str, dict[int, mixed.Pair]]) -> None:
            for unit, fid in due:
                pair = now[unit][fid]
                if pair["state"] != "queued":
                    continue
                if _plain(rows[fid].unchanged) != _plain(pair["unchanged"] or {}):
                    pair["state"] = "applied"
                    log.info("mixed tab: unit %s file %d: its rewrite finished", unit, fid)
                else:
                    pair["state"], pair["error"] = "proposed", "its rewrite ended without changing the file"

        stored = self.store.apply(settle) if due else self.store.all()
        with self._lock:
            busy = set(self._busy)
        out: list[Json] = []
        for m in marks:
            listed: list[Json] = []
            for fid in files[m.unit]:
                row = rows.get(fid)
                listed.append(
                    {
                        "id": fid,
                        "path": None if row is None else row.library_path,
                        "layout": None if row is None else row.layout,
                        "cited": fid in cited[m.unit],
                        "refused": "no such file" if row is None else row.refused,
                        "pending": row is not None and row.pending_path is not None,
                        "pending_error": None if row is None else row.pending_error,
                        "running": (m.unit, fid) in busy,
                        "pair": cast("Json", stored.get(m.unit, {}).get(fid)),
                    }
                )
            mark: dict[str, Json] = {"unit": m.unit, "decision": m.decision, "kind": m.kind, "note": m.note}
            mark["files"], mark["running"] = listed, (m.unit, 0) in busy
            out.append(mark)
        return {"marks": out, "retention_days": self.cfg["export"]["retention_days"], "runner": self.runner.status}

    def apply(self, unit: str, fid: int) -> dict[str, Json]:
        """Apply a proposed cut (module docstring); return what was done and the command's exit and output."""
        with self._claim(unit, fid):
            pair = self.store.all().get(unit, {}).get(fid)
            proposal = None if pair is None else pair["proposal"]
            if pair is None or pair["state"] != "proposed" or proposal is None or proposal["answer"] != "cut":
                msg = "only a proposed cut is applied: reload"
                raise errors.Refused(msg)
            with db.read_only_snapshot(self.cfg) as conn:
                row = conn.execute(mixed.FILES, ([fid],)).fetchone()
            if row is None:
                msg = f"file {fid} no longer exists"
                raise errors.Refused(msg)
            from_db: dict[str, Json] = {c: cast("Json", row[c]) for c in page_removal.UNCHANGED}
            if _plain(from_db) != _plain(pair["unchanged"] or {}):

                def back(now: dict[str, dict[int, mixed.Pair]]) -> None:
                    p = now[unit][fid]
                    p["state"], p["attempts"], p["error"] = None, 0, "file changed since the proposal"
                    p["proposal"], p["unchanged"], p["previews"], p["lines"] = None, None, [], []

                self.store.apply(back)
                log.info("mixed tab: unit %s file %d changed since the proposal: back to claude", unit, fid)
                return {"did": "not cut: the file changed since the proposal; it goes back to Claude"}
            argv = self.cli("rewrite", mixed.PREVIEWS[str(row["layout"])], str(fid), *proposal["spec"].split())
            code, output = self._ran(unit, fid, argv, pair)
            return {"did": "queued" if code == 0 else "not queued", "exit": code, "output": output}

    def _ran(self, unit: str, fid: int, argv: list[str], sent: mixed.Pair | None) -> tuple[int | None, str]:
        """Run argv for a pair and store its run; an Apply's (sent: the pair it ran on) exit 0 makes it `queued`."""
        log.info("mixed tab: unit %s file %d: %s", unit, fid, " ".join(argv[3:]))
        code, output = self._run(argv)

        def store(now: dict[str, dict[int, mixed.Pair]]) -> None:
            p = now.setdefault(unit, {}).get(fid) or mixed.new_pair()
            p["run"] = mixed.Run(argv=argv, exit=code, output=output, at=_now())
            if code == 0 and sent is not None and mixed.same(p, sent):
                p["state"], p["error"] = "queued", ""
            now[unit][fid] = p

        self.store.apply(store)
        log.info("mixed tab: unit %s file %d: exit %s", unit, fid, code)
        return code, output

    def revise(self, unit: str, fid: int, note: str) -> dict[str, Json]:
        """Send a pair back to Claude with a note: `revise`, its attempts reset; errors.Refused for its state."""
        if not note.strip():
            msg = "Revise needs a note for Claude"
            raise errors.Refused(msg)
        with self._claim(unit, fid):

            def change(now: dict[str, dict[int, mixed.Pair]]) -> None:
                p = now.get(unit, {}).get(fid)
                if p is None or p["state"] not in REVISABLE:
                    msg = f"a {None if p is None else p['state']} pair is not revised: reload"
                    raise errors.Refused(msg)
                p["notes"].append(mixed.Note(at=_now(), text=note.strip()))
                p["state"], p["attempts"], p["error"] = "revise", 0, ""

            self.store.apply(change)
        return {"did": "sent back to Claude with the note on its next run"}

    def reject(self, unit: str, fid: int) -> dict[str, Json]:
        """Reject a pair: no cut for this file; errors.Refused for its state or a file not the mark's."""
        with self._claim(unit, fid):
            _, files, _, _ = self._mark(unit)
            if fid not in files:
                msg = f"file {fid} is not a file of this mark"
                raise errors.Refused(msg)

            def change(now: dict[str, dict[int, mixed.Pair]]) -> None:
                p = now.setdefault(unit, {}).get(fid) or mixed.new_pair()
                if p["state"] not in REJECTABLE:
                    msg = f"a {p['state']} pair is not rejected: reload"
                    raise errors.Refused(msg)
                p["state"] = "rejected"
                now[unit][fid] = p

            self.store.apply(change)
        return {"did": "rejected"}

    def rebuild(self, unit: str, fid: int) -> dict[str, Json]:
        """Rebuild a cited file (`rewrite rebuild FILE`); return the command's exit and output."""
        with self._claim(unit, fid):
            _, _, cited, _ = self._mark(unit)
            if fid not in cited:
                msg = f"file {fid} lost no content with this unit at junk: nothing to rebuild"
                raise errors.Refused(msg)
            code, output = self._ran(unit, fid, self.cli("rewrite", "rebuild", str(fid)), None)
        return {"did": "rebuild queued" if code == 0 else "not queued", "exit": code, "output": output}

    def add(self, unit: str, fid: int) -> dict[str, Json]:
        """Add a file the person names to an open mark; errors.Refused for an unknown file or one listed already."""
        with self._claim(unit, fid):
            _, files, _, _ = self._mark(unit)
            if fid in files:
                msg = f"file {fid} is listed already"
                raise errors.Refused(msg)
            with db.read_only_snapshot(self.cfg) as conn:
                if conn.execute(FILE_EXISTS, (fid,)).fetchone() is None:
                    msg = f"no published file {fid}"
                    raise errors.Refused(msg)

            def change(now: dict[str, dict[int, mixed.Pair]]) -> None:
                p = now.setdefault(unit, {}).get(fid) or mixed.new_pair()  # a pair kept from before keeps its history
                p["added"] = True
                now[unit][fid] = p

            self.store.apply(change)
        return {"did": f"file {fid} added"}

    def done(self, unit: str) -> dict[str, Json]:
        """End a mark (`junk mixed ID --done` on its active decision); return the command's exit and output."""
        with self._claim(unit, 0):
            mark, _, _, _ = self._mark(unit)
            argv = self.cli("junk", "mixed", str(mark.decision), "--done")
            log.info("mixed tab: unit %s: %s", unit, " ".join(argv[3:]))
            code, output = self._run(argv)
            log.info("mixed tab: unit %s: exit %s", unit, code)
        return {"did": "mark ended" if code == 0 else "not ended", "exit": code, "output": output}
