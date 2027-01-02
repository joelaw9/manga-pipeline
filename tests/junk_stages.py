"""Shows what each junk stage does to chapters: found, decided and removed (SPEC "Junk decisions").

Runs the program's own scan and decide passes (`stages/junk.py`) on chapters of the regression packs, or on live
chapters and published files by id, and records the calls the runner makes to each stage: segment, propose, determine,
outcome, cleanup. A range of stages picks what is shown; the others run all the same, since a later round of propose
depends on what outcome removed. `segment` alone stops before any text is read.

Nothing is stored: the database session is read-only (`db.read_only`), a pack's on a scratch database dropped at the
end, and the pages lie in a temporary folder. The report (`report.txt` and a picture per page) goes to
`state/junk-stages/<time>/`.

Usage, from the project root:
    python -m tests.junk_stages --pack-chapter s105 s469/12 --ml-model clip_b32_v4
    python -m tests.junk_stages --file 65036 42498 --stages propose:outcome --page 4
    python -m tests.junk_stages --chapter 81234 --stages segment
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from PIL import Image, ImageDraw

from manga_pipeline import archive, config, db, errors, images, library_copy, names, settings, strip, workflow
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.convert import plan
from manga_pipeline.junk import (
    cleanup,
    decision_store,
    determine,
    geometry_cmd,
    ocr,
    ocr_stamps,
    outcome,
    propose,
    runner,
    scan_store,
    segment,
    sheet_draw,
    subsplit,
)
from manga_pipeline.stages import junk as junk_stage
from scripts import archive_regression_packs as archiver

from tests import e2e_regression, real_load_machine
from tests.builders import shared_values

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping, Sequence

    from manga_pipeline import edit
    from manga_pipeline.junk import canvas, propose_lookup

STAGES = ("segment", "propose", "determine", "outcome", "cleanup")
DEFAULT_OUT = config.ROOT / "state" / "junk-stages"
TEXT_SHOWN = 300  # characters of a unit's read text in the report
PAGE_W = 400  # a page's width on its picture
RED, BLUE, ORANGE, PURPLE = sheet_draw.RED, (0, 90, 200), (220, 120, 0), (150, 0, 180)
LATER_CHAPTERS_NOTE = (
    "note: in the pipeline a chapter also sees what ML removed from its series' earlier chapters, the questions they "
    "opened and what their decide pass found; here it sees only what the scans, and the decide passes of this run, "
    "found. So ML may answer here what waits on a question there."
)
# What a chapter can fail with that says nothing of the others: its file, its pages or its data.
CHAPTER_ERRORS = (*images.DECODE_ERRORS, propose.NonConvergenceError, propose.NeedsHumanError)


# ---------------------------------------------------------------- the chapters


@dataclass(frozen=True)
class Chapter:
    """1 chapter to run: its CBZ, its `chapter` row (a stand-in for a pack chapter or a file), series key and layout."""

    label: str
    cbz: Path
    row: db.Row
    key: str
    layout: str
    aspects: list[float] | None = None  # None on a `pages` chapter: computed from its series' live chapters
    asked: bool = True
    source: str = ""
    copy: str | None = None  # the only copy whose search templates apply to it; None: all do


def _stand_in(series_id: int, identity: str, digest: str, *, rework: bool = False) -> db.Row:
    return db.row(
        id=0,
        series_id=series_id,
        identity=identity,
        content_digest=digest,
        claim_count=0,
        kind="rewrite" if rework else "download",
        join_parts=None,
    )


def _numbered(entry: Mapping[str, Any], number: str) -> Mapping[str, Any]:
    """Return a pack series' chapter with this number; ValueError when none or several have it."""
    sid = entry["prod_series_id"]
    try:
        wanted = float(number)
    except ValueError:
        msg = f"s{sid}/{number}: {number!r} is no chapter number"
        raise ValueError(msg) from None
    found = [ch for ch in entry["chapters"] if ch["number"] is not None and float(ch["number"]) == wanted]
    if len(found) != 1:
        msg = f"s{sid}/{number}: {len(found)} chapters of the pack series have this number"
        raise ValueError(msg)
    return found[0]


def pack_chapters(regression_dir: Path, manifest: Mapping[str, Any], tokens: Sequence[str]) -> list[Chapter]:
    """Return the pack chapters that `s<id>` or `s<id>/<number>` tokens name, with the rest of their series.

    Each series comes whole, in the pack's order; `asked` marks the chapters a token names.
    """
    entries: dict[int, dict[str, Any]] = {}
    asked: set[tuple[int, int]] = set()
    for token in tokens:
        series, _, number = token.partition("/")
        (entry,) = e2e_regression.select_series(manifest, series_tokens=[series])
        sid = int(entry["prod_series_id"])
        entries[sid] = entry
        named = [_numbered(entry, number)] if number else entry["chapters"]
        asked |= {(sid, int(ch["orig_pf_id"])) for ch in named}
    out: list[Chapter] = []
    for sid, entry in entries.items():
        aspects = None if entry["page_aspect"] is None else plan.read_page_aspect(sid, entry["page_aspect"])
        if entry["layout"] == "pages" and aspects is None:
            msg = f"s{sid}: the manifest holds no page_aspect for this pages series"
            raise ValueError(msg)
        for ch in entry["chapters"]:
            pf_id = int(ch["orig_pf_id"])
            name = suwayomi_client.chapter_file(ch["scanlator"], ch["suwayomi_name"])
            identity = names.identity(names.parse(Path(name).stem))
            out.append(
                Chapter(
                    label=f"s{sid}-{names.fmt_num(ch['number']) or pf_id}",
                    cbz=regression_dir / "originals" / f"s{sid}" / ch["filename"],
                    row=_stand_in(sid, identity, ch["pages_digest"]),
                    key=str(entry["prod_rules_key"]),
                    layout=str(entry["layout"]),
                    aspects=aspects if entry["layout"] == "pages" else None,
                    asked=(sid, pf_id) in asked,
                    source=f"pack original of published file {pf_id}",
                )
            )
    return out


def live_chapter(cfg: config.Config, conn: db.Connection, target_id: int, *, is_file: bool) -> Chapter:
    """Return a live chapter or published file by its id; errors.Refused when it cannot be run."""
    label = geometry_cmd.target_label(target_id, is_file=is_file)
    row, series, stored_layout, published = geometry_cmd.load_target(conn, target_id, is_file=is_file, verb="run")
    files = library_copy.confirmed_files(conn, series["id"])
    if not is_file and workflow.is_rework(row):
        copy = library_copy.copy_limit(cfg, row, files)
        published = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (row["published_file_id"],))
        cbz: Path | None = config.to_local(cfg, published["library_path"])
    else:
        opened = geometry_cmd.target_archive(cfg, row, published, files, is_file=is_file)
        cbz, copy = (None, None) if opened is None else (opened.cbz, opened.limit)
    if cbz is None:
        msg = f"{label}: no file of it can be read here"
        raise errors.Refused(msg)
    from_library = cbz.is_relative_to(config.abs_path(cfg["paths"]["library"]))
    # An adopted file's conversion reads it as a download, uncut; any other library file is read by a rework.
    adopted = published is not None and published["origin"] == "library"
    if is_file or from_library:
        digest = archive.digest_or_none(cbz)
        if digest is None:
            msg = f"{label}: {cbz} cannot be read"
            raise errors.Refused(msg)
        # An offer belongs to a chapter's own row, and to the pages it was made on.
        stand_in = _stand_in(series["id"], row["identity"], digest, rework=from_library and not adopted)
        row = stand_in if is_file else db.row(**{**dict(zip(stand_in.keys(), stand_in, strict=True)), "id": target_id})
    if from_library:
        source = "the adopted library file, not converted" if adopted else "the library file, which is already cut"
    else:
        source = "the file's original" if is_file else "the chapter's own download"
    return Chapter(
        label=label.replace(" ", "-"),
        cbz=cbz,
        row=row,
        key=decision_store.series_key(series),
        layout=junk_stage.wanted_override_layout(cfg, series["rules_key"]) or stored_layout,
        source=source,
        copy=copy,
    )


# ---------------------------------------------------------------- the passes


class Event(NamedTuple):
    """1 call the runner made to a stage: the function's name, its positional arguments and its result."""

    name: str
    args: tuple[Any, ...]
    result: Any


_WATCHED = (
    (propose, "run"),
    (determine, "apply_rules"),
    (determine, "apply_ml_junk"),
    (determine, "apply_ml_keep"),
    (outcome, "resolve"),
    (subsplit, "find_subsplit"),
    (subsplit, "carve"),
    (ocr_stamps, "find_stamps"),
    (cleanup, "clean"),
)


@contextmanager
def recording(events: list[Event]) -> Generator[None]:
    """Append every call to a stage's function to `events` while the block runs; the calls do what they always do."""
    real = [(module, name, getattr(module, name)) for module, name in _WATCHED]

    def watched(name, fn):
        def call(*args, **kwargs):
            result = fn(*args, **kwargs)
            events.append(Event(name, args, result))
            return result

        return call

    for module, name, fn in real:
        setattr(module, name, watched(name, fn))
    try:
        yield
    finally:
        for module, name, fn in real:
            setattr(module, name, fn)


class Scanned(NamedTuple):
    """A chapter's extracted pages, its run config and the `scan` row the decide pass starts from."""

    pages: junk_stage.PageFiles
    rcfg: junk_stage.RunConfig
    scan_row: scan_store.ScanRow
    copy: str | None


class Decided(NamedTuple):
    """A chapter's segment, the runner's result and the stage calls that led to it."""

    seg: segment.SegmentResult
    result: runner.RunResult
    events: list[Event]


@dataclass
class Session:
    """The settings and read-only database of a run, and what its chapters showed so far, by series key.

    The pipeline stores each pass's sightings and repeating keys for the series' next chapters; here they are kept in
    memory and added to the stored ones.
    """

    cfg: config.Config
    conn: db.Connection
    work: Path
    sightings: dict[str, list[tuple[str, str, str]]] = field(default_factory=dict)
    repeating: dict[str, list[scan_store.Sighting]] = field(default_factory=dict)

    def options(self, rcfg: junk_stage.RunConfig, *, with_semantic: bool) -> runner.RunOptions:
        """Return the stage's own run options, writing nothing and with this run's sightings added."""
        opts = junk_stage.run_options(self.cfg, self.conn, rcfg, with_semantic=with_semantic)
        stored = scan_store.load_sightings(self.conn, rcfg.key)
        return opts._replace(
            write_nothing=True,
            sightings=scan_store.SightingIndex([*stored, *self.sightings.get(rcfg.key, [])]),
            known_repeating=[*opts.known_repeating, *self.repeating.get(rcfg.key, [])],
        )

    def _keep(
        self,
        rcfg: junk_stage.RunConfig,
        sightings: Iterable[scan_store.Sighting],
        repeating: Iterable[scan_store.Sighting],
    ) -> None:
        identity = rcfg.chapter["identity"]
        self.sightings.setdefault(rcfg.key, []).extend((identity, s.key_kind, s.key_value) for s in sightings)
        self.repeating.setdefault(rcfg.key, []).extend(repeating)

    def scan(self, ch: Chapter) -> Scanned:
        """Run the scan pass on a chapter."""
        pages = junk_stage.extract(ch.cbz, {}, self.work / ch.label)
        aspects = ch.aspects
        if ch.layout == "pages" and aspects is None:
            aspects = junk_stage.series_aspects(self.conn, ch.row["series_id"], pages.sizes)[0] or None
        rcfg = junk_stage.RunConfig(ch.row, ch.key, aspects, junk_stage.want_clip_sha(self.cfg) or None)
        decisions = decision_store.Decisions(self.conn, ch.key, ch.copy)
        opts = self.options(rcfg, with_semantic=False)
        templates = list(decisions.search_templates().values())
        segmented = junk_stage.segment_pages(pages, ch.layout, aspects, templates)
        scan_row, res = junk_stage.scan_pages(segmented, decisions, opts, rcfg)
        self._keep(rcfg, res.sightings, res.repeating.repeating_keys)
        return Scanned(pages, rcfg, scan_row, ch.copy)

    def decide(self, scanned: Scanned) -> Decided:
        """Run the decide pass on a scanned chapter, recording the stage calls."""
        opts = self.options(scanned.rcfg, with_semantic=True)
        decisions = decision_store.Decisions(self.conn, scanned.rcfg.key, scanned.copy)
        events: list[Event] = []
        with recording(events):
            seg, res = junk_stage.decide_pages(scanned.scan_row, scanned.pages, decisions, opts)
        self._keep(scanned.rcfg, res.sightings, res.repeating_keys)
        return Decided(seg, res, events)


# ---------------------------------------------------------------- the report


def _op_page(op: edit.EditOp, page: int) -> bool:
    return op["op"] == "divide" or op["page"] == page or (op["op"] == "merge" and op["sliver"] == page)


def op_text(op: edit.EditOp) -> str:
    """Return 1 edit operation as text, with what caused it."""
    if op["op"] == "divide":
        what = f"divide into {'the images they were stitched from' if op['pages'] is None else f'{op["pages"]} pages'}"
        what += f" at strip rows {op['cuts']}" if "cuts" in op else ""
    elif op["op"] == "merge":
        what = f"merge page {op['sliver']} into page {op['page']}"
    elif op["op"] == "remove_page":
        what = f"remove page {op['page']}"
    elif op["op"] == "remove_rows":
        what = f"remove page {op['page']} rows {op['rows'][0]}:{op['rows'][1]}"
    else:
        what = f"{op['op']} page {op['page']} box {op['box']}"
    cause = op["cause"]
    if cause["kind"] == "cleanup":
        return f"{what}  (cleanup: {cause['reason']})"
    decided = cause["rule"] or ("agreement of other series" if cause["decision"] is None else runner.cause_label(cause))
    return f"{what}  (unit {cause['unit']}, {decided})"


def _read_text(text: str) -> str:
    flat = " / ".join(line.strip() for line in text.splitlines() if line.strip())
    return f'"{flat[:TEXT_SHOWN]}{"..." if len(flat) > TEXT_SHOWN else ""}"' if flat else "no text found"


def _judged_by(j: propose_lookup.Judgement) -> str:
    if j.determiner == decision_store.ML and (j.decision_id or 0) < 0:
        by = "ml"
    elif j.decision_id is not None:
        by = f"{j.determiner} decision {j.decision_id}"
    else:
        by = j.rule or j.determiner
    extra = [f"matched {j.key_kind} ({j.matched_by})" if j.key_kind else "", j.note or ""]
    if j.from_parent is not None:
        extra.append(f"from unit {j.from_parent}")
    return ", ".join([by, *(e for e in extra if e)])


def _within(rows: tuple[int, int], span: tuple[int, int]) -> bool:
    return span[0] <= rows[0] and rows[1] <= span[1]


class Report:
    """Turns a chapter's recorded stage calls into the report's lines, for the picked stages and page."""

    def __init__(self, cv: canvas.Canvas, stages: Sequence[str], page: int | None) -> None:
        """Start an empty report of a chapter on canvas `cv`."""
        self.cv = cv
        self.stages = stages
        self.page = page
        self.lines: list[str] = []
        self.units: dict[int, segment.Unit] = {}  # every unit any round had, by id
        self.last_ids: set[int] = set()  # the units of the last round
        self.where: dict[int, tuple[str, set[int]]] = {}  # id -> its text and pages: units, placements and spots
        self.resolutions: dict[int, outcome.UnitResolution] = {}
        self.ml_kept: set[int] = set()
        self.stamped: set[int] = set()  # the units a site's stamp was painted out of
        self._judged: set[int] = set()
        self._reasons: dict[int, tuple[str, ...]] = {}
        self._unproposed: set[int] = set()
        self._cuts: list[subsplit.SubsplitCandidate] = []
        self._carvings: list[tuple[tuple[int, int], subsplit.Carving]] = []  # with the rows of the block
        self._ml_held: dict[str, str] = {}  # what `apply_ml_junk` did with each junk answer it did not act on
        self._reported: set[str] = set()
        self._round = 0

    # ---- lines

    def _shows(self, uid: int) -> bool:
        return self.page is None or uid not in self.where or self.page in self.where[uid][1]

    def _name(self, uid: int) -> str:
        return self.where[uid][0] if uid in self.where else f"[{uid}]"

    def _section(self, stage: str, title: str, lines: Sequence[str]) -> None:
        self._reported.add(stage)
        if stage in self.stages:
            self.lines += [f"  {stage}: {title}", *(f"    {line}" for line in lines)]

    def add_units(self, units: Iterable[segment.Unit]) -> None:
        """Note units, so later lines can name them."""
        for u in units:
            self.units[u["id"]] = u
            spans = ", ".join(f"page {s['page']} rows {s['y0']}:{s['y1']}" for s in u["pages"])
            height = propose.norm_height(u["rows"][1] - u["rows"][0], self.cv.width)
            end = f", page {u['page_end']} end" if u["page_end"] else ""
            text = f"[{u['id']}] {u['kind']}, {spans}, {u['zone']} zone{end}, {height} px high at 1000"
            self.where[u["id"]] = (text, {s["page"] for s in u["pages"]})

    def segment(self, units: Sequence[segment.Unit]) -> None:
        """Report the units of a round: all in the first, then what is new and what is gone."""
        ids = {u["id"] for u in units}
        gone = sorted(self.last_ids - ids)
        new = sorted(ids - self.last_ids)
        self.add_units(units)
        shown = [uid for uid in new if self._shows(uid)]
        cuts = [
            f"cut at strip row {c.split_row}: {c.side} banner {c.banner_rows[0]}:{c.banner_rows[1]} ({c.reason})"
            for c in self._cuts
            if any(
                _within(self.units[uid]["rows"], part) for uid in shown for part in (c.banner_rows, c.remainder_rows)
            )
        ]
        cuts += [
            f"carved at strip rows {', '.join(map(str, c.cuts))}: junk {', '.join(f'{a}:{b}' for a, b in c.junk_rows)}"
            for rows, c in self._carvings
            if any(_within(self.units[uid]["rows"], rows) for uid in shown)
        ]
        self._cuts = []
        self._carvings = []
        self.last_ids = ids
        lines = [
            *cuts,
            *(f"gone: {self._name(uid)}" for uid in gone if self._shows(uid)),
            *(f"{'new: ' if self._round > 1 else ''}{self._name(uid)}" for uid in shown),
        ]
        if lines or self._round <= 1:
            self._section("segment", f"{len(units)} units", lines)

    def _overlays(self, extras: propose_lookup.PageScanExtras) -> None:
        for p in extras.placements:
            text = f"[{p['id']}] placement of decision {p['decision_id']}, page {p['page']} box {list(p['box'])}"
            self.where[p["id"]] = (text, {p["page"]})
        for s in extras.spots:
            self.where[s["id"]] = (f"[{s['id']}] spot, page {s['page']} box {list(s['box'])}", {s["page"]})

    def _evidence(self, ev: propose.UnitEvidence | None) -> str:
        if ev is None:
            return "text not read"
        hits = [*ev.text_hits, *(["domain"] if ev.domain_hit else []), *ev.qr_urls, *ev.semantic_reasons]
        return _read_text(ev.ocr_text) + (f"  hits: {', '.join(hits)}" if hits else "")

    def _propose(self, ev: Event) -> None:
        res: propose.ProposeResult = ev.result
        self._overlays(res.lookup.extras)
        lines: list[str] = []
        for uid, prop in sorted(res.proposals.items()):
            if self._reasons.get(uid) != prop.reasons and self._shows(uid):
                lines += [f"proposed {self._name(uid)}", f"  because: {', '.join(prop.reasons)}"]
                lines.append(f"  {self._evidence(res.evidence.get(uid))}")
            self._reasons[uid] = prop.reasons
        silent = [u["id"] for u in ev.args[1] if u["id"] not in res.proposals and u["id"] not in self._unproposed]
        self._unproposed.update(silent)
        asked_as = {block: leaf for leaf, block in res.lookup.margined_leaves.items() if leaf in res.proposals}
        for uid in (u for u in sorted(silent) if self._shows(u)):
            j = res.lookup.judgements.get(uid)
            if j is not None:
                why = f"decided already: {j.nature}"
            elif uid in asked_as:
                why = f"asked as [{asked_as[uid]}]:"
            elif uid in res.suppressed_parents:
                why = "asked through a part of it:"
            else:
                why = "NOT proposed"
            lines += [f"{why} {self._name(uid)}", f"  {self._evidence(res.evidence.get(uid))}"]
        self._section("propose", f"{len(res.proposals)} proposed of {len(ev.args[1])} units", lines)

    def _determine(self, det: determine.DetermineResult) -> None:
        new = sorted(set(det.judgements) - self._judged)
        self._judged.update(new)
        lines = [
            f"{det.judgements[uid].nature} by {_judged_by(det.judgements[uid])}: {self._name(uid)}"
            for uid in new
            if self._shows(uid)
        ]
        lines += [f"undecided: {self._name(uid)}" for uid in sorted(det.remaining_proposals) if self._shows(uid)]
        self._section("determine", f"{len(new)} newly decided, {len(det.remaining_proposals)} undecided", lines)

    def _ml(self, ev: Event) -> None:
        """Report ML's answers of a pass: with `apply_ml_junk` when it removes something, else with `apply_ml_keep`."""
        junk_call = ev.name == "apply_ml_junk"
        scored: Sequence[determine.MlScoreCandidate] = ev.args[1]
        if junk_call:
            self._ml_held = {p.key_value: p.outcome for p in ev.result.predictions}
            if not ev.result.judgements:
                return
        acted = set(ev.result.judgements) if junk_call else set(ev.result[1])
        if not junk_call:
            self.ml_kept |= acted
        lines: list[str] = []
        for cand in scored:
            uid, verdict = cand.unit["id"], cand.score.verdict
            if uid in acted:
                text = "junk" if junk_call else "kept: no longer proposed"
            elif verdict is None:
                text = "no answer: still undecided"
            elif junk_call and verdict == "keep":
                text = "says keep, asked again once the junk is out"
            else:
                why = self._ml_held.get(cand.unit["signature"], "held") if verdict == "junk" else "not kept by ML"
                text = f"says {verdict}, not acted on ({why}): still undecided"
            if self._shows(uid):
                lines.append(f"ml {text}, junk probability {cand.score.prob:.3f}: {self._name(uid)}")
        if junk_call:
            self._judged |= acted
        self._ml_held = {}
        self._section("determine", f"ml, {len(scored)} scored", lines)

    def _outcome(self, res: outcome.OutcomeResult) -> None:
        """Report the resolutions the runner takes: a unit's first, or one that clears a `contains junk` unit."""
        new: list[int] = []
        for uid, r in res.resolutions.items():
            old = self.resolutions.get(uid)
            if old is None or (old.nature == "contains junk" and r.resolution is None and old.resolution is not None):
                self.resolutions[uid] = r
                new.append(uid)
        lines: list[str] = []
        for uid in (u for u in sorted(new) if self._shows(u)):
            r = self.resolutions[uid]
            note = f" ({r.note})" if r.note else ""
            lines.append(f"{r.nature} -> {r.resolution or 'nothing to do'}{note}: {self._name(uid)}")
            lines += [f"  {op_text(op)}" for op in r.ops]
        if lines:
            self._section("outcome", f"{len(new)} newly resolved", lines)

    def _stamps(self, ev: Event) -> None:
        unit: segment.Unit = ev.args[1]
        res: ocr_stamps.StampResult = ev.result
        if res.matches:
            self.stamped.add(unit["id"])
        if not self._shows(unit["id"]):
            return
        lines = [f"infill page {m.page} box {list(m.box)}, profile {m.profile}" for m in res.matches]
        lines = lines or [f"none ({res.refused or 'no stamp in its text'})"]
        self._section("outcome", f"site stamps in {self._name(unit['id'])}", lines)

    def _cleanup(self, ev: Event, *, waiting: bool) -> None:
        res: cleanup.CleanupResult = ev.result
        added = [op for op in res.edit["ops"] if op["cause"]["kind"] == "cleanup"]
        title = f"{len(added)} operations added to {len(ev.args[2])}"
        if waiting:
            title += " (preview: the pipeline cleans up once the questions are answered)"
        lines = [op_text(op) for op in added if self.page is None or _op_page(op, self.page)]
        if res.kept_problem is not None:
            lines.append(f"refused: {res.kept_problem}")
        self._section("cleanup", title, lines)

    def events(self, events: Sequence[Event], *, waiting: bool) -> None:
        """Report the stage calls of a decide pass, by round."""
        for ev in events:
            if ev.name == "run":
                self._round += 1
                self.lines.append(f"round {self._round}")
                self.segment(ev.args[1])
                self._propose(ev)
            elif ev.name == "apply_rules":
                self._determine(ev.result)
            elif ev.name in ("apply_ml_junk", "apply_ml_keep"):
                self._ml(ev)
            elif ev.name == "resolve":
                self._outcome(ev.result)
            elif ev.name == "find_subsplit":
                self._cuts += [] if ev.result is None else [ev.result]
            elif ev.name == "carve":
                self._carvings += [] if ev.result is None else [(ev.args[1], ev.result)]
            elif ev.name == "find_stamps":
                self._stamps(ev)
            else:
                self._cleanup(ev, waiting=waiting)
        idle = [] if self._round == 0 else [stage for stage in self.stages if stage not in self._reported]
        self.lines += [f"  {stage}: nothing to do" for stage in idle]

    def _open_contains_junk(self, res: runner.RunResult) -> list[str]:
        """Return a line per `contains junk` unit reported as kept that ends otherwise, or may yet.

        The runner clears one once its junk is cut off or painted out, after the last outcome call.
        """
        cleared: set[tuple[str, str]] = set()
        if res.dossier is not None:
            judged = res.dossier.judged_units
            cleared = {
                (u.key_kind, u.key_value) for u in judged if u.nature == "contains junk" and u.resolution is None
            }
        lines: list[str] = []
        for uid, r in sorted(self.resolutions.items()):
            if r.nature != "contains junk" or r.resolution != "kept":
                continue
            if uid in self.stamped or (r.key_kind, r.key_value) in cleared:
                self.resolutions[uid] = r._replace(resolution=None, note=None)
                text = "contains junk, cleared: its junk is out"
            elif res.status == "waiting":
                text = "contains junk, kept so far: settled once the questions are answered"
            else:
                continue
            if self._shows(uid):
                lines.append(f"  {text}: {self._name(uid)}")
        return lines

    def result(self, res: runner.RunResult) -> None:
        """Report how the chapter ends: its status, questions, final operations and notes."""
        status = {
            "done": "done",
            "waiting": f"waits on {len(res.questions)} questions",
            "needs_human": "needs a person",
        }
        self.lines.append(
            f"result: {status[res.status]}{f' ({res.reason})' if res.reason else ''}, {res.rounds} rounds"
        )
        for q in res.questions:
            if self._shows(q.unit_id):
                self.lines.append(f"  asks about {self._name(q.unit_id)}: {', '.join(q.reasons)}")
        self.lines += self._open_contains_junk(res)
        ops = [] if res.edit is None else res.edit["ops"]
        shown = [op for op in ops if self.page is None or _op_page(op, self.page)]
        self.lines.append(f"  {len(ops)} operations{'' if res.status == 'done' else ' so far'}")
        self.lines += [f"    {op_text(op)}" for op in shown]
        self.lines += [f"  note: {note}" for note in res.kept_notes]


# ---------------------------------------------------------------- the pictures


class _Mark(NamedTuple):
    rows: tuple[int, int]
    colour: tuple[int, int, int]
    label: str


def _unit_mark(rep: Report, uid: int, asked: Mapping[int, runner.WaitingQuestion]) -> tuple[str, tuple[int, int, int]]:
    res = rep.resolutions.get(uid)
    if uid in asked:
        return "question", ORANGE
    if res is not None and res.resolution == "removed":
        return "removed", RED
    if uid in rep.stamped:
        return "site stamp painted out", BLUE
    if res is not None:
        return " ".join(filter(None, (res.nature, res.resolution))), BLUE
    if uid in rep.ml_kept:
        return "kept by ml", BLUE
    return "", sheet_draw.GREY


def _page_picture(lp: canvas.CanvasPage, marks: Sequence[_Mark], ops: Sequence[edit.EditOp]) -> Image.Image:
    """Draw 1 page PAGE_W wide: removed rows washed, units outlined and labelled beside it, painted boxes in purple."""
    page = strip.open_page(lp["path"])
    scale = PAGE_W / page.width
    pg = sheet_draw.SheetPage(0, page.height, scale, max(1, round(page.height * scale)))
    removed: list[strip.Rows] = []
    boxes: list[list[int]] = []
    for op in ops:
        if op["op"] == "remove_page" and op["page"] == lp["page"]:
            removed = [(0, page.height)]
            break
        if op["op"] == "remove_rows" and op["page"] == lp["page"]:
            removed.append((op["rows"][0], op["rows"][1]))
        elif (op["op"] == "blank" or op["op"] == "infill") and op["page"] == lp["page"]:
            boxes.append(op["box"])
    im = sheet_draw.washed(page.resize((PAGE_W, pg.height)), pg, removed)
    sheet = Image.new("RGB", (PAGE_W + sheet_draw.lane_width([m.label for m in marks]), pg.height), "white")
    sheet.paste(im, (0, 0))
    draw, font, below = ImageDraw.Draw(sheet), sheet_draw.font(), 0
    for x0, y0, x1, y1 in boxes:
        top, bottom = pg.span(y0, y1)
        draw.rectangle((round(x0 * scale), top, round(x1 * scale), bottom), outline=PURPLE, width=3)
    for mark in sorted(marks):
        top, bottom = pg.span(*mark.rows)
        draw.rectangle((0, top, PAGE_W - 1, bottom), outline=mark.colour, width=2)
        at, below = sheet_draw.stacked(pg, top, below)
        draw.text((PAGE_W + sheet_draw.LABEL_X, at), mark.label, fill=mark.colour, font=font)
    return sheet


def write_pictures(folder: Path, rep: Report, res: runner.RunResult | None) -> None:
    """Write a picture per page: the last round's units, and those of earlier rounds something was decided on."""
    asked = {} if res is None else {q.unit_id: q for q in res.questions}
    if res is not None and res.edit is not None:
        ops = res.edit["ops"]
    else:
        ops = [op for r in rep.resolutions.values() for op in r.ops]
    drawn = [u for uid, u in rep.units.items() if uid in rep.last_ids or uid in rep.resolutions]
    for lp in rep.cv.pages:
        if rep.page not in (None, lp["page"]):
            continue
        marks: list[_Mark] = []
        for u in drawn:
            what, colour = _unit_mark(rep, u["id"], asked)
            marks += [
                _Mark((s["y0"], s["y1"]), colour, f"[{u['id']}] {u['kind']} {what}".rstrip())
                for s in u["pages"]
                if s["page"] == lp["page"]
            ]
        _page_picture(lp, marks, ops).save(folder / f"page-{lp['page']:04d}.png")


# ---------------------------------------------------------------- the run


@dataclass
class Output:
    """Where the report goes: every line to the screen and `report.txt`, the pictures to a folder per chapter."""

    folder: Path
    stages: Sequence[str]
    page: int | None
    failed: bool = False

    def write(self, lines: Iterable[str]) -> None:
        """Print lines and add them to report.txt."""
        text = "".join(f"{line}\n" for line in lines)
        sys.stdout.write(text)
        sys.stdout.flush()
        with (self.folder / "report.txt").open("a", encoding="utf-8", newline="\n") as out:
            out.write(text)

    def fail(self, ch: Chapter, exc: Exception) -> None:
        """Report a chapter's error; the run ends with exit code 1. An OCR failure is the machine's: raised again."""
        if isinstance(exc.__cause__, ocr.OcrError):
            raise exc
        self.failed = True
        self.write([f"\n=== {ch.label}: FAILED: {type(exc).__name__}: {exc}"])

    def chapter(self, ch: Chapter, rep: Report, res: runner.RunResult | None) -> None:
        """Write a chapter's report and pictures."""
        folder = self.folder / ch.label
        folder.mkdir()
        write_pictures(folder, rep, res)
        head = [
            f"\n=== {ch.label} ({ch.key})",
            f"read: {ch.cbz} ({ch.source})",
            f"{ch.layout} layout, {len(rep.cv.pages)} pages, strip {rep.cv.width} x {rep.cv.height}",
        ]
        self.write([*head, *rep.lines, f"pictures: {folder}"])


def show_segments(chapters: Iterable[Chapter], conn: db.Connection | None, work: Path, out: Output) -> None:
    """Segment the asked chapters and report their units; no text is read and no decision looked up."""
    for ch in (c for c in chapters if c.asked):
        try:
            pages = junk_stage.extract(ch.cbz, {}, work / ch.label)
            aspects = ch.aspects
            if conn is not None and ch.layout == "pages" and aspects is None:
                aspects = junk_stage.series_aspects(conn, ch.row["series_id"], pages.sizes)[0] or None
            seg = junk_stage.segment_pages(pages, ch.layout, aspects, []).seg
            rep = Report(seg.cv, out.stages, out.page)
            rep.segment(seg.units)
            out.chapter(ch, rep, None)
        except CHAPTER_ERRORS as e:
            out.fail(ch, e)


def show_stages(chapters: Sequence[Chapter], session: Session, out: Output) -> None:
    """Scan every chapter, then decide the asked ones and report their stages.

    As the pipeline does: a chapter is decided once all its series' chapters are scanned, so it sees their sightings.
    """
    scanned: list[tuple[Chapter, Scanned]] = []
    for i, ch in enumerate(chapters, 1):
        out.write([f"scanning {ch.label} ({i} of {len(chapters)})"])
        try:
            scanned.append((ch, session.scan(ch)))
        except CHAPTER_ERRORS as e:
            out.fail(ch, e)
    decided = [(ch, sc) for ch, sc in scanned if ch.asked]
    for ch, sc in decided:
        try:
            seg, res, events = session.decide(sc)
            rep = Report(seg.cv, out.stages, out.page)
            rep.events(events, waiting=res.status == "waiting")
            rep.result(res)
            out.chapter(ch, rep, res)
        except CHAPTER_ERRORS as e:
            out.fail(ch, e)
    if any(ch.asked and ch.key in {c.key for c in chapters[:i]} for i, ch in enumerate(chapters)):
        out.write(["", LATER_CHAPTERS_NOTE])


def _run_pack(args: argparse.Namespace, work: Path, out: Output) -> None:
    regression_dir: Path = args.regression_dir
    manifest_path = regression_dir / archiver.MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    e2e_regression.check_manifest_version(manifest, manifest_path)
    chapters = pack_chapters(regression_dir, manifest, args.pack_chapter)
    if args.stages == ("segment",):
        show_segments(chapters, None, work, out)
        return
    machine = real_load_machine(args.config, env={}, sets=args.set)
    scratch, cfg_path = e2e_regression.e2e_scratch_config(
        machine,
        work / "site",
        db_name=f"mp_test_stages_{os.getpid()}",
        ml_model=str(manifest.get("ml_model_id", "")) if args.ml_model is None else args.ml_model,
    )
    cfg = config.with_shared(real_load_machine(cfg_path, env={}, sets=args.set), shared_values(scratch), args.set)
    e2e_regression.verify_clip_sha(cfg, manifest, cfg["junk"]["ml_model"])
    out.write(["filling a scratch database with the pack's decisions"])
    e2e_regression.drop_database(cfg)
    try:
        with closing(db.connect(cfg)) as conn:
            e2e_regression.restore_knowledge(
                conn,
                regression_dir / "knowledge",
                sorted({ch.key for ch in chapters}),
                keep_series_decisions=args.keep_series_decisions,
            )
        with closing(db.read_only(cfg)) as conn:
            show_stages(chapters, Session(cfg, conn, work), out)
    finally:
        e2e_regression.drop_database(cfg)


def _run_live(args: argparse.Namespace, work: Path, out: Output) -> None:
    machine = real_load_machine(args.config, env={}, sets=args.set)
    is_file = args.file is not None
    with closing(db.read_only(machine)) as conn:
        cfg = settings.load_on(conn, machine, args.set)
        if args.ml_model is not None:
            cfg["junk"]["ml_model"] = args.ml_model
        ids = dict.fromkeys(args.file if is_file else args.chapter)
        chapters = [live_chapter(cfg, conn, target_id, is_file=is_file) for target_id in ids]
        if args.stages == ("segment",):
            show_segments(chapters, conn, work, out)
        else:
            show_stages(chapters, Session(cfg, conn, work), out)


def stage_range(text: str) -> tuple[str, ...]:
    """Return the stages that `A` or `A:B` names, in order."""
    first, _, last = text.partition(":")
    last = last or first
    if first not in STAGES or last not in STAGES or STAGES.index(first) > STAGES.index(last):
        msg = f"{text!r}: give 1 stage, or FIRST:LAST in this order: {' '.join(STAGES)}"
        raise argparse.ArgumentTypeError(msg)
    return STAGES[STAGES.index(first) : STAGES.index(last) + 1]


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show what each junk stage does to chapters. Stores nothing.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--pack-chapter", nargs="+", metavar="sID[/NUMBER]", help="chapters of a regression pack series")
    which.add_argument("--chapter", nargs="+", type=int, metavar="ID", help="live chapter ids")
    which.add_argument("--file", nargs="+", type=int, metavar="ID", help="live published file ids")
    parser.add_argument(
        "--stages", type=stage_range, default=STAGES, metavar="A[:B]", help=f"what to show, of: {' '.join(STAGES)}"
    )
    parser.add_argument("--page", type=int, help="show only this page (archive index, from 0)")
    parser.add_argument("--config", type=Path, default=config.ROOT / "config.yaml", help="machine config.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting")
    parser.add_argument("--ml-model", help="override junk.ml_model (an empty string turns ML off)")
    parser.add_argument("--regression-dir", type=Path, default=archiver.DEFAULT_OUT, help="regression archive folder")
    parser.add_argument(
        "--keep-series-decisions", action="store_true", help="keep the pack series' own decisions and sightings"
    )
    parser.add_argument("--out", type=Path, help="report folder (default: state/junk-stages/<time>)")
    args = parser.parse_args(argv)
    if args.pack_chapter is None and args.keep_series_decisions:
        parser.error("--keep-series-decisions goes with --pack-chapter")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return 1 when a chapter failed or nothing could run."""
    args = _arguments(argv)
    folder: Path = args.out or DEFAULT_OUT / datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
    if folder.exists():
        sys.stderr.write(f"{folder} exists: give --out a new folder\n")
        return 1
    folder.mkdir(parents=True)
    out = Output(folder, args.stages, args.page)
    work = Path(tempfile.mkdtemp(prefix="manga_pipeline-junk-stages-"))
    try:
        (_run_live if args.pack_chapter is None else _run_pack)(args, work, out)
    except (ValueError, RuntimeError, OSError, db.Error, errors.Unreachable) as e:
        sys.stderr.write(f"junk stages: {type(e).__name__}: {e}\n")
        return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out.write([f"\nreport: {folder}"])
    return 1 if out.failed else 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    sys.exit(main())
