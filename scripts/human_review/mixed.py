"""Mixed marks' proposals (plan mixed-review, Plan C step 2): Claude proposes the cut of each file a mark's unit is in.

A mark is an active junk decision with the mixed mark (junk_decision.mixed_note, `junk mixed`). It is found by its unit
(series key, kind, key: refresh.unit_id), so an act that gives it a new id keeps its proposals. Its files, read in 1
snapshot: the confirmed files whose junk edit (published_file.junk_chapter) cites a decision of the unit (content
removed at junk: rebuilt first, never sent), the series' confirmed files with a sighting matching the unit
(store.matches), and the files a person added. The pairs (unit, file) live in <paths.review>/mixed.json (Store) with
their previews in <paths.review>/mixed/<unit>/<file>/.

The runner (Runner, a daemon thread of the server) looks for work every POLL_S: the open marks' pairs with no state or
`revise`, whose file the previews take (page_removal.checked: confirmed, not busy, ...) and is not cited. When there
is work, the automation is not paused and the last failed session ended over FAILED_WAIT_S ago, it starts 1 `claude
-p` session (review_run.launch) over at most PAIRS_MAX pairs, oldest mark first. Claude reads its work folder (the
units' images, the child config) and the files' preview folders, and runs `junk mixed-preview` only: it never cuts.
Its last message is JSON {"files": [{"unit", "file", "answer", "spec", "why"}]}; a reply that is no such JSON, names a
pair not sent, holds a spec parse_specs refuses or one whose preview fails writes nothing. Each answer becomes
`proposed` (with the file's page_removal.UNCHANGED values as read at the session's start) only if the pair's state and
note count are still those sent. A failed session, a malformed reply or a pair left unanswered counts 1 attempt on the
pairs still as sent; a pair at ATTEMPTS_MAX turns `failed` (only a person's Revise sends it again). `none` and
`impossible` are proposals too: never sent again unasked. A launcher start error (no token, no claude) stops the
runner until the server restarts. A share outage charges nothing: the look ends (a render's: the next session waits
FAILED_WAIT_S), as does any other error after Claude ran.
"""

import json
import logging
import os
import shutil
import sys
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict, TypeIs, cast

import yaml

from manga_pipeline import archive, config, db, errors, page_crop, page_removal, pause, preflight, strip_cut, workflow
from manga_pipeline.convert import plan
from manga_pipeline.db import sql
from manga_pipeline.junk import candidates, review_run, store
from scripts.human_review import refresh

log = logging.getLogger("manga_pipeline.human_review")

FILE = "mixed.json"
FOLDER = "mixed"  # <paths.review>/mixed/<unit>/<file>/: a proposal's preview PNGs
WORK = "mixed-review"  # <paths.scratch>/mixed-review/: the sessions' output and working folder
PROMPT = Path(__file__).with_name("mixed_prompt.md")
PAIRS_MAX = 10  # pairs 1 session takes
ATTEMPTS_MAX = 2  # failed sessions before a pair turns failed
FAILED_WAIT_S = 30 * 60  # seconds after a failed session before the next one starts
POLL_S = 60  # seconds between looks for work
PREVIEWS = {"strip": "cut-strip", "pages": "crop-page"}  # a series layout's preview command and scratch folder

type Json = bool | int | float | str | list["Json"] | dict[str, "Json"] | None
type State = Literal["proposed", "revise", "failed", "queued", "applied", "rejected"]
type Answer = Literal["cut", "none", "impossible"]
STATES: tuple[State, ...] = ("proposed", "revise", "failed", "queued", "applied", "rejected")
ANSWERS: tuple[Answer, ...] = ("cut", "none", "impossible")

# The open marks: active decisions with the mixed mark.
MARKS = sql.SQL(
    "SELECT id, series_key, kind, key, md5(key) AS digest, mixed_note, decided_at, images FROM junk_decision"
    " WHERE mixed_note IS NOT NULL AND {} ORDER BY decided_at, id"
).format(store.ACTIVE)
# Each confirmed file whose junk edit cites a decision of a marked unit (any row of the unit, history included).
CITED = """SELECT d.series_key, d.kind, md5(d.key) AS digest, f.id
    FROM published_file f
    JOIN chapter_edit ce ON ce.chapter_id = f.junk_chapter
    CROSS JOIN LATERAL jsonb_array_elements(coalesce(ce.edit::jsonb -> 'strip_removed', '[]'::jsonb)) AS e (item)
    JOIN junk_decision d ON d.id = (e.item ->> 'decision')::bigint
    WHERE f.state = 'confirmed' AND jsonb_typeof(e.item -> 'decision') = 'number'
        AND (d.series_key, d.kind, md5(d.key)) IN (SELECT * FROM unnest(%s::text[], %s::text[], %s::text[]))"""
SEEN = "SELECT key, identity FROM junk_seen WHERE series_key = %s AND kind = %s"
SEEN_FILES = """SELECT f.id FROM published_file f JOIN series s ON s.id = f.series_id
    WHERE s.rules_key = %s AND f.identity = ANY(%s) AND f.state = 'confirmed'"""
FILES = sql.SQL(
    "SELECT f.id, f.library_path, f.pending_path, f.pending_error, c.layout, ce.edit, {unchanged}"
    " FROM published_file f LEFT JOIN series_conversion c ON c.series_id = f.series_id"
    " LEFT JOIN chapter_edit ce ON ce.chapter_id = f.junk_chapter WHERE f.id = ANY(%s)"
).format(
    unchanged=sql.SQL(", ").join(sql.Identifier("f", c) for c in page_removal.UNCHANGED),
)


class Proposal(TypedDict):
    """Claude's answer for 1 pair: cut (with its spec: the SPEC tokens), none or impossible, and why."""

    answer: Answer
    spec: str
    why: str


class Note(TypedDict):
    """A person's note on a pair (Revise), when written."""

    at: str
    text: str


class Run(TypedDict):
    """The last command the Mixed tab ran on a pair (Apply, Rebuild): argv, exit (None: timed out), output, when."""

    argv: list[str]
    exit: int | None
    output: str
    at: str


class Pair(TypedDict):
    """1 (unit, file) pair's state as mixed.json keeps it.

    state None: not proposed yet; queued: applied, its rewrite not finished yet. unchanged: the file's
    page_removal.UNCHANGED values when proposed (the tab's Apply compares them). previews: the PNG names in its preview
    folder; lines: the preview command's output. error: why the last attempt failed. added: a file a person named.
    run: the tab's last command on it.
    """

    state: State | None
    proposal: Proposal | None
    unchanged: dict[str, Json] | None
    attempts: int
    notes: list[Note]
    previews: list[str]
    lines: list[str]
    error: str
    added: bool
    run: Run | None


class MixedError(ValueError):
    """mixed.json is not a proposals file."""


def new_pair(*, added: bool = False) -> Pair:
    """Return a pair with nothing proposed."""
    return Pair(
        state=None,
        proposal=None,
        unchanged=None,
        attempts=0,
        notes=[],
        previews=[],
        lines=[],
        error="",
        added=added,
        run=None,
    )


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _is_obj_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _is_strs(value: object) -> TypeIs[list[str]]:
    return _is_obj_list(value) and all(isinstance(v, str) for v in value)


def _is_state(value: object) -> TypeIs[State | None]:
    return value is None or value in STATES


def _is_answer(value: object) -> TypeIs[Answer]:
    return value in ANSWERS


def _proposal(raw: object) -> Proposal | None:
    """Return a stored proposal checked, None when it is none of the shape."""
    if not _is_obj_dict(raw):
        return None
    answer, spec, why = raw.get("answer"), raw.get("spec"), raw.get("why")
    if not (_is_answer(answer) and isinstance(spec, str) and isinstance(why, str)):
        return None
    return Proposal(answer=answer, spec=spec, why=why)


def _note(raw: object) -> Note | None:
    if not _is_obj_dict(raw):
        return None
    at, text = raw.get("at"), raw.get("text")
    return Note(at=at, text=text) if isinstance(at, str) and isinstance(text, str) else None


def _run(raw: object) -> Run | None:
    """Return a stored run checked, None when it is none of the shape."""
    if not _is_obj_dict(raw):
        return None
    argv, code, output, at = raw.get("argv"), raw.get("exit"), raw.get("output"), raw.get("at")
    if not (_is_strs(argv) and (code is None or type(code) is int) and isinstance(output, str) and isinstance(at, str)):
        return None
    return Run(argv=argv, exit=code, output=output, at=at)


def _pair(where: str, raw: object) -> Pair:
    """Return 1 stored pair checked, MixedError naming it otherwise."""
    if not _is_obj_dict(raw):
        msg = f"{FILE}: {where}: not an object"
        raise MixedError(msg)
    f = {str(k): v for k, v in raw.items()}
    state, proposal, unchanged, attempts = f.get("state"), f.get("proposal"), f.get("unchanged"), f.get("attempts")
    notes, previews, lines, error, added = (f.get(k) for k in ("notes", "previews", "lines", "error", "added"))
    run = f.get("run")  # absent in a pair step 2 stored: none run
    checked, ran = _proposal(proposal), _run(run)
    note_list = [_note(n) for n in notes] if _is_obj_list(notes) else [None]
    if not (
        _is_state(state)
        and (proposal is None or checked is not None)
        and (unchanged is None or _is_obj_dict(unchanged))
        and type(attempts) is int
        and all(n is not None for n in note_list)
        and _is_strs(previews)
        and _is_strs(lines)
        and isinstance(error, str)
        and type(added) is bool
        and (run is None or ran is not None)
    ):
        msg = f"{FILE}: {where}: not a pair: {f}"
        raise MixedError(msg)
    return Pair(
        state=state,
        proposal=checked,
        unchanged=None if unchanged is None else cast("dict[str, Json]", {str(k): v for k, v in unchanged.items()}),
        attempts=attempts,
        notes=[n for n in note_list if n is not None],
        previews=previews,
        lines=lines,
        error=error,
        added=added,
        run=ran,
    )


def read(path: Path) -> dict[str, dict[int, Pair]]:
    """Return the pairs by unit id and file id ({} when the file does not exist); MixedError for no proposals file."""
    try:
        raw: object = json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    except ValueError as e:
        msg = f"{FILE}: {path} is not JSON: {e}"
        raise MixedError(msg) from e
    if not _is_obj_dict(raw):
        msg = f"{FILE}: {path} is not an object"
        raise MixedError(msg)
    out: dict[str, dict[int, Pair]] = {}
    for unit, files in raw.items():
        if not _is_obj_dict(files) or not all(isinstance(k, str) and k.isdecimal() for k in files):
            msg = f"{FILE}: unit {unit}: not an object of file ids"
            raise MixedError(msg)
        out[str(unit)] = {int(str(k)): _pair(f"unit {unit} file {k}", p) for k, p in files.items()}
    return out


def write(path: Path, pairs: dict[str, dict[int, Pair]]) -> None:
    """Replace mixed.json with pairs, through a .part in the same folder."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps(pairs, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    part.replace(path)


class Store:
    """mixed.json of 1 review folder, written by 1 process under 1 lock."""

    def __init__(self, folder: Path) -> None:
        """Use <folder>/mixed.json."""
        self.path = folder / FILE
        self._lock = threading.Lock()

    def all(self) -> dict[str, dict[int, Pair]]:
        """Return every pair."""
        with self._lock:
            return read(self.path)

    def apply(self, change: Callable[[dict[str, dict[int, Pair]]], None]) -> dict[str, dict[int, Pair]]:
        """Change the pairs in place with change (1 read-modify-write); return every pair."""
        with self._lock:
            now = read(self.path)
            change(now)
            write(self.path, now)
            return now


@dataclass(frozen=True)
class Mark:
    """An open mark: its unit id, active decision and what Claude is shown of it."""

    unit: str
    decision: int
    kind: str
    note: str
    images: str  # its kept images' folder under <paths.candidates>/decided/


@dataclass(frozen=True)
class FileRow:
    """A file of a mark as the runner judges it: layout, why the previews refuse it, junk edit, UNCHANGED values."""

    id: int
    library_path: str
    pending_path: str | None  # a rewrite queued on it
    pending_error: str | None  # its rewrite's last failure
    refused: str | None  # page_removal.checked's refusal (not confirmed, busy, adopted, ...), None when it takes it
    layout: str | None
    edit: str | None
    unchanged: dict[str, Json]


@dataclass(frozen=True)
class Work:
    """1 pair to send: its mark, file, and the pair as read (its state and note count are what an answer needs)."""

    mark: Mark
    file: FileRow
    pair: Pair


def marks_and_files(
    cfg: config.Config, conn: db.Connection, stored: dict[str, dict[int, Pair]]
) -> tuple[list[Mark], dict[str, list[int]], dict[str, set[int]], dict[int, FileRow]]:
    """Read in conn's snapshot the open marks, each one's files (cited, seen, added) and its cited files, and the files.

    Returns the marks (oldest first), the file ids by unit id (listed once, by id), the cited ones by unit id, and the
    files' rows.
    """
    rows = conn.execute(MARKS).fetchall()
    marks: list[Mark] = []
    files: dict[str, set[int]] = {}
    units: dict[refresh.Unit, str] = {}
    for r in rows:
        uid = refresh.unit_id((r["series_key"], r["kind"], r["digest"]))
        units[r["series_key"], r["kind"], r["digest"]] = uid
        marks.append(Mark(uid, r["id"], r["kind"], r["mixed_note"], r["images"]))
        parsed = store.parse_key(r["kind"], r["key"])
        sightings = conn.execute(SEEN, (r["series_key"], r["kind"])).fetchall()
        identities = sorted(
            {s["identity"] for s in sightings if store.matches(parsed, store.parse_key(r["kind"], s["key"]))}
        )
        seen = [f["id"] for f in conn.execute(SEEN_FILES, (r["series_key"], identities))] if identities else []
        added = [f for f, p in stored.get(uid, {}).items() if p["added"]]
        files[uid] = {*seen, *added}
    cited: dict[str, set[int]] = {uid: set() for uid in units.values()}
    if units:
        columns = ([u[0] for u in units], [u[1] for u in units], [u[2] for u in units])
        for sk, kind, digest, fid in conn.execute(CITED, columns):
            cited[units[sk, kind, digest]].add(fid)
    for uid, fids in cited.items():
        files[uid] |= fids
    ids = sorted({f for fids in files.values() for f in fids})
    by_id = {
        r["id"]: FileRow(
            id=r["id"],
            library_path=r["library_path"],
            pending_path=r["pending_path"],
            pending_error=r["pending_error"],
            refused=_refused(cfg, conn, r["id"], r["layout"]),
            layout=r["layout"],
            edit=r["edit"],
            unchanged={c: cast("Json", r[c]) for c in page_removal.UNCHANGED},
        )
        for r in conn.execute(FILES, (ids,)).fetchall()
    }
    return marks, {u: sorted(f) for u, f in files.items()}, cited, by_id


def _refused(cfg: config.Config, conn: db.Connection, file_id: int, layout: str | None) -> str | None:
    """Return why the previews refuse a file (page_removal.checked: the 1 rule of an editable file), else None."""
    if layout not in PREVIEWS:
        return f"series layout {layout}"
    try:
        page_removal.checked(cfg, conn, file_id, layout=str(layout))
    except errors.CommandError as e:
        return str(e)
    return None


def work(cfg: config.Config, conn: db.Connection, stored: dict[str, dict[int, Pair]]) -> list[Work]:
    """Return the pairs to send, oldest mark first then by file id, in conn's snapshot.

    An open mark's pair with no state or `revise`, whose file the previews take (page_removal.checked: confirmed, not
    busy, not adopted, its series ok, in scope and in Kavita) and is not cited (content removed at junk: rebuild first).
    """
    marks, files, cited, rows = marks_and_files(cfg, conn, stored)
    out: list[Work] = []
    for m in marks:
        for fid in files[m.unit]:
            f = rows.get(fid)
            pair = stored.get(m.unit, {}).get(fid) or new_pair()
            if f is not None and f.refused is None and fid not in cited[m.unit] and pair["state"] in (None, "revise"):
                out.append(Work(m, f, pair))
    return out


def file_size(cfg: config.Config, f: FileRow) -> int:
    """Return a file's strip height (strip) or page count (pages), read from the published file itself.

    errors.CommandError when it is missing or unreadable, errors.Unreachable when the share is.
    """
    source = config.to_local(cfg, f.library_path)
    with workflow.share_errors():
        if f.layout == "strip":
            return strip_cut.read_strip(source, require_comicinfo=False).height
        try:
            with zipfile.ZipFile(source) as z:
                return len(archive.archive_pages(z.namelist()))
        except FileNotFoundError as e:
            msg = f"its library file {source} is missing"
            raise errors.CommandError(msg) from e
        except archive.UNREADABLE as e:
            msg = f"its library file {source} cannot be read: {e}"
            raise errors.CommandError(msg) from e


def render(cfg: config.Config, f: FileRow, tokens: list[str], into: Path) -> tuple[list[str], list[str]]:
    """Render a cut's preview (strip_cut.preview / page_crop.preview) and copy its PNGs into `into`.

    Returns the PNG names and the preview's lines. errors.CommandError, errors.Refused or errors.Unreachable as the
    preview raises them.
    """
    how = PREVIEWS[str(f.layout)]
    preview = strip_cut.preview if f.layout == "strip" else page_crop.preview
    with db.read_only_snapshot(cfg) as conn:
        lines = preview(cfg, conn, f.id, tokens)
    made = config.abs_path(cfg["paths"]["scratch"]) / how / str(f.id)
    shutil.rmtree(into, ignore_errors=True)
    into.mkdir(parents=True)
    names: list[str] = []
    for png in sorted(made.glob("*.png")):
        shutil.copyfile(png, into / png.name)
        names.append(png.name)
    return names, lines


def parse_reply(text: str | None, sent: dict[tuple[str, int], Work]) -> dict[tuple[str, int], Proposal]:
    """Return Claude's answers by pair; ValueError naming why the reply is malformed.

    Its text must be JSON {"files": [{"unit", "file", "answer", "spec", "why"}]} naming only pairs sent, each once; a
    cut's spec the SPEC tokens its file's command takes (parse_specs), another answer's spec empty.
    """
    if text is None:
        msg = "claude gave no final message"
        raise ValueError(msg)
    raw: object = json.loads(text.strip())  # a JSONDecodeError is a ValueError
    files = raw.get("files") if _is_obj_dict(raw) else None
    if not _is_obj_list(files):
        msg = 'the reply is no {"files": [...]}'
        raise ValueError(msg)
    out: dict[tuple[str, int], Proposal] = {}
    for item in files:
        f = {str(k): v for k, v in item.items()} if _is_obj_dict(item) else {}
        unit, fid, answer, spec, why = (f.get(k) for k in ("unit", "file", "answer", "spec", "why"))
        if not (
            isinstance(unit, str)
            and type(fid) is int
            and _is_answer(answer)
            and isinstance(spec, str)
            and isinstance(why, str)
        ):
            msg = f"an entry is no {{unit, file, answer, spec, why}}: {item}"
            raise ValueError(msg)
        pair = (unit, fid)
        if pair not in sent:
            msg = f"unit {unit} file {fid} was not sent"
            raise ValueError(msg)
        if pair in out:
            msg = f"unit {unit} file {fid} answered twice"
            raise ValueError(msg)
        if answer == "cut":
            parse = strip_cut.parse_specs if sent[pair].file.layout == "strip" else page_crop.parse_specs
            try:
                parse(spec.split())
            except errors.Refused as e:
                msg = f"unit {unit} file {fid}: spec {spec!r}: {e}"
                raise ValueError(msg) from e
        elif spec.strip():
            msg = f"unit {unit} file {fid}: a spec with answer {answer}"
            raise ValueError(msg)
        out[pair] = Proposal(answer=answer, spec=" ".join(spec.split()), why=why)
    return out


def _edit_lines(text: str | None) -> list[str]:
    """Return a file's junk edit as the manifest gives it (bands, dropped pages, strip removals)."""
    if text is None:
        return ["  junk edit: none recorded"]
    edit = plan.check_edit(text)
    removed = [f"{r['start']}:{r['end']} ({r['why']})" for r in edit["strip_removed"]]
    return [
        (
            f"  junk edit: dropped pages {edit['drop_pages'] or 'none'}; bands {edit['bands'] or 'none'};"
            f" strip rows removed (download rows, before junk) {removed or 'none'}"
        )
    ]


def manifest(prefix: str, folder: Path, items: list[tuple[Work, int]]) -> str:
    """Return the session's manifest: per pair its mark, images, file, junk edit and, for a revise, its history."""
    lines = ["## Pairs to answer", ""]
    for w, size in items:
        how = PREVIEWS[str(w.file.layout)]
        lines += [
            f"### unit {w.mark.unit}, file {w.file.id}",
            f"  mark: decision {w.mark.decision}, kind {w.mark.kind}; note: {w.mark.note}",
            f"  unit image: {(folder / f'{w.mark.unit}-unit.png').as_posix()}",
            f"  context image: {(folder / f'{w.mark.unit}-context.png').as_posix()}",
            f"  file layout {w.file.layout}: "
            + (f"strip height {size} rows" if w.file.layout == "strip" else f"{size} pages, 0 to {size - 1}"),
            *_edit_lines(w.file.edit),
            f"  preview: {prefix} mixed-preview {w.file.id} {how} SPEC...",
        ]
        if w.pair["state"] == "revise":
            last = w.pair["proposal"]
            lines.append(f"  your last answer: {json.dumps(last)}" if last else "  your last answer: none")
            lines += [f"  person's note ({n['at']}): {n['text']}" for n in w.pair["notes"]]
        lines.append("")
    return "\n".join(lines)


def same(pair: Pair | None, sent: Pair) -> bool:
    """Whether a pair is still as it was sent: its state and note count."""
    now = pair or new_pair()
    return (now["state"], len(now["notes"])) == (sent["state"], len(sent["notes"]))


class Runner:
    """The runner thread: 1 Claude session at a time over the open marks' work (module docstring)."""

    def __init__(
        self,
        cfg: config.Config,
        review: Path,
        current: Callable[[db.Connection], bool],
        launch: Callable[[review_run.Call], review_run.Outcome] = review_run.launch,
    ) -> None:
        """Run sessions for cfg's database, keeping pairs in review; current: the stale-code guard; launch: Claude's."""
        self.cfg = cfg
        self.store = Store(review)
        self._previews = review / FOLDER
        self._current = current
        self._launch = launch
        self._scratch = config.abs_path(cfg["paths"]["scratch"])
        self._out = self._scratch / WORK
        self._decided = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED
        self.stopped = ""  # why the runner stopped for good (a launcher start error, stale code)
        self.failed_at: float | None = None  # time.monotonic() at the last failed session's end
        self.status: dict[str, Json] = {"running": False, "last": "", "stopped": ""}

    def run(self) -> None:
        """Empty the output folder, then look for work every POLL_S until stopped; a failure is logged and shown."""
        shutil.rmtree(self._out, ignore_errors=True)
        while not self.stopped:
            try:
                self.once()
            except Exception as e:
                log.exception("mixed runner: a look for work failed")
                self.status = self.status | {"running": False, "last": f"error: {type(e).__name__}: {e}"}
            time.sleep(POLL_S)

    def _stop(self, why: str) -> None:
        self.stopped = why
        self.status = self.status | {"running": False, "stopped": why}
        log.error("mixed runner stopped: %s", why)

    def once(self) -> str:
        """Start 1 session when there is work and nothing holds it; return what was done."""
        if self.stopped:
            return f"stopped: {self.stopped}"
        if self.failed_at is not None and time.monotonic() - self.failed_at < FAILED_WAIT_S:
            return "waiting after a failed session"
        stored = self.store.all()
        with db.read_only_snapshot(self.cfg) as conn:
            if not self._current(conn):
                self._stop("the database holds newer code")
                return "stale code"
            if paused := pause.paused(conn):
                return f"paused: {paused}"
            todo = work(self.cfg, conn, stored)
        if not todo:
            return "no work"
        return self._session(todo[:PAIRS_MAX])

    def _session(self, todo: list[Work]) -> str:
        session = uuid.uuid4().hex
        folder = self._out / session
        self.status = self.status | {"running": True}
        try:
            return self._run_session(session, folder, todo)
        except Exception:  # an error after Claude ran: no new session for FAILED_WAIT_S, none charged
            self.failed_at = time.monotonic()
            raise
        finally:
            shutil.rmtree(folder, ignore_errors=True)
            for name in (f"{session}.jsonl", f"{session}.stderr"):
                (self._out / name).unlink(missing_ok=True)
            self.status = self.status | {"running": False}

    def _run_session(self, session: str, folder: Path, todo: list[Work]) -> str:
        items: list[tuple[Work, int]] = []
        for w in todo:
            try:
                items.append((w, file_size(self.cfg, w.file)))
            except errors.Unreachable as e:  # the share's failure, not the file's: nothing charged
                return f"share unreachable: {e}"
            except errors.CommandError as e:
                if not preflight.share_present(self.cfg):  # missing because the share is not mounted
                    return "share not mounted"
                self._attempt([w], f"file {w.file.id} not read: {e}")
        if not items:
            return "no file read"
        prefix, previews = self._prepare(folder, items)
        allowed = [
            f"Read({review_run.rule_path(folder)}/**)",
            *(f"Read({review_run.rule_path(p)}/**)" for p in previews),
            f"Bash({prefix} mixed-preview *)",
        ]
        try:
            cmd = review_run.claude_command(self.cfg, allowed, [folder, *previews])
            env = review_run.child_env(self.cfg["junk"]["claude_token"], session)
        except review_run.ReviewError as e:
            self._stop(f"claude cannot start: {e}")
            return f"stopped: {e}"
        sent = {(w.mark.unit, w.file.id): w for w, _ in items}
        log.info("mixed runner: session %s over %d pair(s)", session, len(sent))
        call = review_run.Call(cmd, env, PROMPT, prefix, session, manifest(prefix, folder, items), self._out, self._out)
        return self._judge(self._launch(call), sent, folder / "previews")

    def _prepare(self, folder: Path, items: list[tuple[Work, int]]) -> tuple[str, list[Path]]:
        """Fill the work folder (units' images, the child config); return the command prefix and the preview folders."""
        folder.mkdir(parents=True)
        for m in {w.mark for w, _ in items}:
            for which in ("unit", "context"):
                image = self._decided / m.images / f"{which}.png"
                if image.is_file():
                    shutil.copyfile(image, folder / f"{m.unit}-{which}.png")
        child = folder / "config.yaml"
        child.write_bytes(yaml.safe_dump(review_run.child_config(self.cfg), sort_keys=False).encode("utf-8"))
        prefix = review_run.join_command([sys.executable, "-m", "manga_pipeline.cli", "--config", str(child), "junk"])
        previews = sorted({self._scratch / PREVIEWS[str(w.file.layout)] / str(w.file.id) for w, _ in items})
        for p in previews:
            p.mkdir(parents=True, exist_ok=True)
        return prefix, previews

    def _judge(self, outcome: review_run.Outcome, sent: dict[tuple[str, int], Work], made: Path) -> str:
        """Store a session's answers, or count its failure; return what happened."""
        if not outcome.status.startswith("ok"):
            return self._failed(sent.values(), f"session failed: {outcome.status}")
        try:
            answers = parse_reply(outcome.text, sent)
            rendered = self._render(answers, sent, made)
        except errors.Unreachable as e:  # the share's failure: nothing written or charged, the next session waits
            self.failed_at = time.monotonic()
            return f"share unreachable while rendering: {e}"
        except (ValueError, errors.CommandError, errors.Refused) as e:
            return self._failed(sent.values(), f"malformed reply: {e}")
        self.failed_at = None
        kept, dropped = self._write(answers, rendered, sent, made)
        unanswered = [w for p, w in sent.items() if p not in answers]
        if unanswered:
            self._attempt(unanswered, "left unanswered by claude")
        result = f"ok: {kept} proposed, {dropped} dropped (changed meanwhile), {len(unanswered)} unanswered"
        self.status = self.status | {"last": result}
        log.info("mixed runner: %s", result)
        return result

    def _render(
        self, answers: dict[tuple[str, int], Proposal], sent: dict[tuple[str, int], Work], into: Path
    ) -> dict[tuple[str, int], tuple[list[str], list[str]]]:
        """Render each cut's preview into <into>/<unit>/<file>/; the first failure raises (the reply is malformed)."""
        out: dict[tuple[str, int], tuple[list[str], list[str]]] = {}
        for (unit, fid), p in answers.items():
            if p["answer"] == "cut":
                out[unit, fid] = render(self.cfg, sent[unit, fid].file, p["spec"].split(), into / unit / str(fid))
        return out

    def _write(
        self,
        answers: dict[tuple[str, int], Proposal],
        rendered: dict[tuple[str, int], tuple[list[str], list[str]]],
        sent: dict[tuple[str, int], Work],
        made: Path,
    ) -> tuple[int, int]:
        """Store each answer whose pair is still as sent as `proposed`; return (stored, dropped)."""
        kept: list[tuple[str, int]] = []

        def change(now: dict[str, dict[int, Pair]]) -> None:
            for (unit, fid), p in answers.items():
                w = sent[unit, fid]
                pair = now.get(unit, {}).get(fid)
                if not same(pair, w.pair):
                    log.info("mixed runner: unit %s file %d changed during the session: answer dropped", unit, fid)
                    continue
                names, lines = rendered.get((unit, fid), ([], []))
                new = (pair or new_pair()).copy()
                new["state"], new["proposal"], new["unchanged"] = "proposed", p, w.file.unchanged
                new["attempts"], new["previews"], new["lines"], new["error"] = 0, names, lines, ""
                now.setdefault(unit, {})[fid] = new
                target = self._previews / unit / str(fid)
                shutil.rmtree(target, ignore_errors=True)
                if names:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(made / unit / str(fid), target)
                kept.append((unit, fid))

        self.store.apply(change)
        return len(kept), len(answers) - len(kept)

    def _failed(self, sent: Iterable[Work], why: str) -> str:
        """Count a failed session or malformed reply: 1 attempt per pair sent; the next session waits FAILED_WAIT_S."""
        self.failed_at = time.monotonic()
        self._attempt(list(sent), why)
        self.status = self.status | {"last": why}
        log.warning("mixed runner: %s", why)
        return why

    def _attempt(self, pairs: list[Work], why: str) -> None:
        """Count 1 attempt with why on each pair still as sent; one at ATTEMPTS_MAX turns failed."""

        def change(now: dict[str, dict[int, Pair]]) -> None:
            for w in pairs:
                pair = now.get(w.mark.unit, {}).get(w.file.id)
                if not same(pair, w.pair):
                    continue
                new = (pair or new_pair()).copy()
                new["attempts"] += 1
                new["error"] = why
                if new["attempts"] >= ATTEMPTS_MAX:
                    new["state"] = "failed"
                now.setdefault(w.mark.unit, {})[w.file.id] = new

        self.store.apply(change)
