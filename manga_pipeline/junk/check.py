"""`junk check` (SPEC "Junk decisions", decision commands): what `retry` or the next wait pass would make of chapters.

For each chapter at junk that is needs_human, ready or waiting on junk_decision: its series' state, its override
layout, its scan's currency, a waiting chapter's wait-over rule (junk_stage.wait_state), then the stage's decide on
the stored scan with today's decisions (junk_stage.verdict), its download extracted into
<paths.scratch>/junk-check/<pid>/<chapter>/ only when a chain or a cut decision is tried and removed when the chapter
is done. The stage's checks before the decide and the library copy check after it are not predicted. Read only: it
writes nothing and queues nothing.
"""

import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image

from manga_pipeline import archive, config, db, errors, images, page_store, strip, volumes, workflow
from manga_pipeline.convert import plan
from manga_pipeline.db import sql
from manga_pipeline.junk import candidates, chapter_scan, ml_scorer, store
from manga_pipeline.stages import junk as junk_stage

FOLDER = "junk-check"  # below paths.scratch: each run's folder, <pid>
NOT_PREDICTED = (
    "not predicted: the junk stage's checks before the decide (renamed, put aside, open copy, library copy, notice"
    " title), local ML gating (junk.ml_model), and the library copy check after it"
)

# The chapter c with its series s and stored layout v, and whether no part would take it (status, scope, admission)
CHAPTER = sql.SQL("""SELECT c.*, s.rules_key, s.status AS series_status, v.layout,
        ({scope} AND {admitted}) AS taken
    FROM chapter c JOIN series s ON s.id = c.series_id LEFT JOIN series_conversion v ON v.series_id = s.id
    WHERE c.id = %(chapter)s""").format(scope=workflow.SCOPE, admitted=workflow.ADMITTED)


class _UnreadableError(Exception):
    """A chapter's download cannot be read for a render: the chapter is listed with why, the run goes on."""


def run(cfg: config.Config, conn: db.Connection, chapter_ids: Sequence[int]) -> list[str]:
    """Return `junk check`'s lines: each chapter's verdict and details, then what is not predicted.

    conn: a read-only connection (db.read_only). errors.CommandError for a stored scan the decide cannot read or apply;
    Unreachable when the share drops.
    """
    store.index(conn)  # read once, outside the snapshots: each chapter's snapshot reuses it while no decision changes
    try:
        clip_sha = junk_stage.want_clip_sha(cfg)
    except errors.Unreachable as e:
        if e.service == ml_scorer.SERVICE:
            msg = f"ML model unavailable: {e}"
            raise errors.CommandError(msg) from e
        raise
    work = config.abs_path(cfg["paths"]["scratch"]) / FOLDER / str(os.getpid())
    out: list[str] = []
    try:
        for chapter_id in chapter_ids:
            out += _chapter(cfg, conn, chapter_id, work / str(chapter_id), clip_sha=clip_sha)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return [*out, NOT_PREDICTED]


class _Ready(NamedTuple):
    """A chapter whose decide is run, as 1 snapshot read it: its row, stored scan, decide inputs and page rows."""

    row: db.Row
    scan: chapter_scan.Scan
    inputs: junk_stage.DecideInputs
    known: Mapping[int, images.KnownPage]


def _chapter(cfg: config.Config, conn: db.Connection, chapter_id: int, work: Path, *, clip_sha: str = "") -> list[str]:
    """Return 1 chapter's lines: a refusal, or its verdict with what applies and what holds.

    work: the folder a strip's download is extracted into on a render, removed when the chapter is done.
    """
    with conn.transaction():
        row = conn.execute(CHAPTER, {**workflow.scope_params(cfg), "chapter": chapter_id}).fetchone()
    why = _refused(row)
    if row is None or why is not None:
        return [f"chapter {chapter_id}: {why}"]
    head = f"chapter {chapter_id} (series {row['series_id']}, {row['identity']}) {row['status']}"
    early = _not_taken(row) or _override(cfg, row)  # the override file is a share read: outside any snapshot
    if early is not None:
        return [f"{head}: {early}"]
    try:
        with conn.transaction():
            ready = _before_decide(cfg, conn, row, clip_sha=clip_sha)
        if isinstance(ready, str):
            return [f"{head}: {ready}"]
        semantic = ml_scorer.make_semantic_lookup(cfg, conn, store.series_key(row))
        inputs = ready.inputs._replace(semantic=semantic)
        strip_layout = ready.scan["layout"] == "strip"
        render = _Render(cfg, row, ready.known, work).rows if strip_layout else None
        got = junk_stage.verdict(conn, cfg, ready.scan, inputs, render)
    except _UnreadableError as e:
        return [f"{head}: {e}"]
    except errors.Unreachable as e:
        if e.service == ml_scorer.SERVICE:
            return [f"{head}: waits: {e}"]
        raise
    except db.Error:
        raise
    except Exception as e:
        msg = f"chapter {chapter_id}: its stored scan or decisions cannot be decided: {e!r}"
        raise errors.CommandError(msg) from e
    finally:
        shutil.rmtree(work, ignore_errors=True)
    idle = idle_cuts(got, ready.inputs.cuts) if strip_layout else []
    outcome = _outcome(got, cfg["junk"]["review_limit"])
    return [f"{head}: {outcome}", *_applies(got), *holds(got), *idle]


def _not_taken(row: db.Row) -> str | None:
    """Return why no part decides the chapter (its series not ok, or out of scope or not admitted), else None."""
    if row["series_status"] != "ok":
        return f"not taken: its series is {row['series_status']}"
    if not row["taken"]:
        return "not taken: its series is out of scope or not admitted"
    return None


def _before_decide(cfg: config.Config, conn: db.Connection, row: db.Row, *, clip_sha: str = "") -> str | _Ready:
    """Return the verdict reached before the decide (rescans, a wait), else the decide's inputs.

    Inside the caller's snapshot.
    """
    scan = junk_stage.current_scan(conn, row, clip_sha=clip_sha)
    if scan is None:
        return "rescans: no current scan, the decide is not predicted"
    if row["status"] == "waiting":
        over = junk_stage.wait_state(conn, scan, cfg["junk"]["review_limit"])
        if isinstance(over, workflow.NeedsHuman):
            return f"needs_human: {over.reason}"
        if not over:
            return "stays waiting: no candidate it waits on is decided or gone (a cut covers none)"
    sc = junk_stage.read_scan(scan["scan"])
    inputs = junk_stage.decide_inputs(conn, store.Decisions(conn, store.series_key(row)))
    known = page_store.load(conn, row["id"]) if sc["layout"] == "strip" else {}
    return _Ready(row, sc, inputs, known)


def _refused(row: db.Row | None) -> str | None:
    """Return why a chapter is not one `junk check` takes, else None."""
    if row is None:
        return "no such chapter"
    if row["stage"] != "junk":
        return f"at {row['stage']}, not junk"
    if row["status"] in ("done", "claimed"):
        return f"{row['status']} at junk: nothing to predict"
    if row["status"] == "waiting" and row["waiting_on"] != "junk_decision":
        return f"waiting on {row['waiting_on']}: not predicted"
    return None


def _override(cfg: config.Config, row: db.Row) -> str | None:
    """Return the verdict an override file gives (an unreadable file, a layout other than the stored one), else None."""
    if not row["rules_key"]:
        return None
    try:
        with workflow.share_errors():
            wanted = volumes.override_layout(config.abs_path(cfg["paths"]["naming_overrides"]), row["rules_key"])
    except volumes.VolumeError as e:
        return f"needs_human: {e}"
    if wanted and wanted != row["layout"]:
        stored = row["layout"] or "none stored"
        return f"rescans: the override file's layout {wanted} is not the series' ({stored})"
    return None


class _Render:
    """A strip download's pixels for 1 decide (junk_stage.Pages), each read error turned into _UnreadableError."""

    def __init__(self, cfg: config.Config, row: db.Row, known: Mapping[int, images.KnownPage], work: Path) -> None:
        """Hold the chapter whose download is extracted into `work` on the first render."""
        self._stored: str | None = row["download_path"]
        self._pages = junk_stage.Pages(cfg, row, lambda: known, work)
        self._checked = False

    def rows(self, start: int, end: int) -> Image.Image:
        """Return the image of strip rows [start, end) over the download's content pages."""
        try:
            with workflow.share_errors():  # a dropped share ends the run (Unreachable): it is no unreadable file
                if not self._checked:
                    if self._stored is None or workflow.unusable_here(self._stored):
                        msg = f"its download {self._stored} cannot be opened on this machine"
                        raise _UnreadableError(msg)
                    _, names, _ = self._pages.files()
                    if not strip.content_indexes(names):
                        msg = f"its download {self._stored} has no content pages"
                        raise _UnreadableError(msg)
                    self._checked = True
                return self._pages.render(start, end)
        except (OSError, *archive.UNREADABLE) as e:
            msg = f"its download {self._stored} cannot be read: {e}"
            raise _UnreadableError(msg) from e


def _outcome(got: junk_stage.Verdict, limit: int) -> str:
    """Return the verdict: needs_human (refused edit, held candidates), waits on N candidates, or clears."""
    if got.applied.problem:
        return f"needs_human: {got.applied.problem}"
    if got.held:
        found = [None if r is None else int(r["id"]) for r in got.rows]
        bundles = junk_stage.bundle_record(got.picks, found, got.members)
        return f"needs_human: {junk_stage.held_reason(got.held, limit, bundles)}"
    if got.picks:
        return f"waits on {len(got.picks)} candidates"
    return "clears: the decide ends Done"


def _applies(got: junk_stage.Verdict) -> list[str]:
    """Return what the decisions now remove: strip ranges with why and decision; pages, bands and blanks."""
    edit = got.applied.edit
    out = [f"  applies: rows {r['start']}:{r['end']} {_why(r)}" for r in edit["strip_removed"]]
    if edit["drop_pages"]:
        out.append(f"  applies: pages dropped {' '.join(str(p) for p in edit['drop_pages'])}")
    out += [f"  applies: band on page {b['page']} box {b['box']}" for b in edit["bands"]]
    out += [f"  applies: blank on page {b['page']} box {b['box']}" for b in edit["blank"]]
    return out


def _why(r: plan.RemovedRange) -> str:
    return f"{r['why']} (decision {r['decision']})" if "decision" in r else r["why"]


def holds(got: junk_stage.Verdict) -> list[str]:
    """Return each candidate the decide would wait on: its id or new, kind, place, and a cut covering it in part."""
    cuts = [r for r in got.applied.edit["strip_removed"] if r["why"] == "cut"]
    out: list[str] = []
    for pick, row in zip(got.picks, got.rows, strict=True):
        name = "new candidate" if row is None else f"candidate {row['id']}"
        state = "" if row is None else _state(row)
        line = f"  holds: {name} ({pick['kind']}, {_place(pick['unit'])}){state}: {pick['reason']}"
        out.append(line)
        unit = pick["unit"]
        if pick["kind"] == "piece" and "start" in unit and "end" in unit:
            for r in cuts:
                part = (max(r["start"], unit["start"]), min(r["end"], unit["end"]))
                if part[0] < part[1]:
                    out.append(
                        f"    cut decision {_why_id(r)} covers rows {part[0]}:{part[1]} of it; the rest needs a decide"
                    )
    return out


def _why_id(r: plan.RemovedRange) -> str:
    return str(r["decision"]) if "decision" in r else "?"


def _state(row: db.Row) -> str:
    """Return a candidate row's review state: its verdict, else its reviews."""
    if row["verdict"] is not None:
        return f" [verdict {row['verdict']}]"
    return f" [reviews {row['reviews']}]"


def _place(unit: candidates.Unit | candidates.ProbeUnit) -> str:
    """Return where a unit is: strip rows, page, or page and box."""
    if "start" in unit and "end" in unit:
        return f"rows {unit['start']}:{unit['end']}"
    if "box" in unit:
        return f"page {unit['page']} box {unit['box']}"
    if "logo" in unit:
        return f"page {unit['page']} box {unit['logo']['box']}"
    return f"page {unit['page']}"


def idle_cuts(got: junk_stage.Verdict, cuts: Sequence[db.Row]) -> list[str]:
    """Return the series' active cut decisions that removed nothing in a strip that does not clear (refused: none)."""
    if got.applied.problem or not got.picks:
        return []
    used = {r["decision"] for r in got.applied.edit["strip_removed"] if "decision" in r}
    return [f"  cut decision {c['id']} (key span {c['key']}) removes nothing here" for c in cuts if c["id"] not in used]
