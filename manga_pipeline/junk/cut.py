"""`junk cut` (SPEC "Junk decisions", decision commands): span sheets, cut and card-side proposals, and their record.

Ported from the bulk converter's optimizer/junk_cut.py, forms `new` and `edge` only: the snap (`_snap`), the anchor
(`_anchor`, at the seeds a decide leaves: strip_units.seeds_left, the old `_seed_list`), the segments (`_segments`),
`_interior_anchor`, the own-chapter check (`_check_cut_version`), `edge`'s half rule per unit (`_propose_edge`) and the
sheets (`_sheet`, `_sheets`, CONTEXT, SHEET_W, its colours); its argument forms from optimizer/junk.py (:2673-2766).

A proposal reads the database once, in 1 read-only snapshot, before its checks. Each chapter whose pixels it reads is
extracted (archive.pages, then stages.junk.write_pages) into <paths.scratch>/junk-cut/<pid>/x/ (removed when the call
ends); a named chapter holding no current scan is scanned again from its pages (OCR on), the scan kept in memory only.
Every checked chapter is decided with and without the proposed decision by strip_units.decide (the 1 owner of the decide
order). A proposal writes only sheets; `--record DIGEST` builds the decision again from the same arguments, before its
transaction, and inside it writes the decision in 1 act when the inputs digest (`state`, then `digest`: the database,
the arguments and the decision built) is unchanged.
"""

import contextlib
import hashlib
import itertools
import shutil
from collections.abc import Collection, Generator, Sequence
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple, NoReturn

from PIL import Image, ImageDraw

from manga_pipeline import archive, config, db, errors, images, page_store, retention, strip, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import anchored as an
from manga_pipeline.junk import (
    candidates,
    chains,
    chapter_scan,
    edges,
    groups,
    ocr,
    review,
    sheet_draw,
    staff_credits,
    store,
    strip_units,
)
from manga_pipeline.junk.sheet_draw import BAR_X, FONT_PX, LABEL_X, RED, SheetPage
from manga_pipeline.replies import Json
from manga_pipeline.stages import junk as junk_stage

type Side = Literal["above", "below"]
type Kind = Literal["cut", "keep"]
type Colour = tuple[int, int, int]
type Mark = tuple[int, int, Colour, int]
type Decided = strip_units.StripDecision
type UnitMark = tuple[int, int, int]  # a span sheet's marked unit: rows [start, end) and its candidate's id

NEW_ROW = 10**12  # the proposed decision's id in a decide: the newest of all (the bulk converter's NEW_ROW)
NEW_ADDED = "9999-12-31T23:59:59+00:00"  # its decided_at there (NEW_ADDED)
# D7: the scanned chapters checked besides the named or picked ones: the most recent by chapter id; the rest are
# counted "not checked". Plan phase-10-21 step 2's timing: +0.06 s per checked chapter, 1 proposal within 2 minutes;
# the largest series held 205 scans.
CHECKED_RECENT = 200
CONTEXT = 300  # strip rows shown above and below a proposal sheet's range, or a span sheet's candidate unit
SHEET_W = 400  # proposal sheet width (px)
GREEN, BLUE, ORANGE = (0, 170, 0), (0, 90, 255), (255, 140, 0)
COLOUR: dict[Kind, Colour] = {"cut": GREEN, "keep": BLUE}
DIGEST_HEX = 16  # hex digits of a digest
SCRATCH = "junk-cut"  # <paths.scratch>/junk-cut/<pid>/: a call's sheets (outside a review) and its pages (x/)
RULER_W = 64  # span sheet: the row ruler's column (px), a row number every RULER_STEP rows
RULER_STEP = 100
MARK_W = 5  # span sheet: a marked unit's green bar in the ruler (px)
# span sheet: the span labels' column is LABEL_LANES lanes (so near spans' labels do not overlap), then 1 lane of the
# removed ranges' labels (sheet_draw)
LABEL_LANES = 3
TOKEN_PARTS = 3  # CHAPTER:START:END
REGION_ARGS = 2  # --spans CHAPTER head|tail, or CHAPTER A:B
OCR_SNIPPET_MAX = 120  # max characters of cached OCR text printed per span in `--spans`
MISS_CONTEXT_MAX = 3  # print compact window/seed context when 1..MISS_CONTEXT_MAX checked chapters miss
MISS_SPANS_MAX = 12  # max spans listed per miss context window
UNIT_KINDS = ("block", "probe")  # the candidates --spans ID and --edge take (strip units with an edge)
DRAWN = ("cut", "card")  # why a range the proposed decision removes is listed: its cut or its card
CREDIT_UNLESS = "unless a scanlator card covers their block's head or mostly covers the line"
CREDIT_NOTE = f"official staff credit: keep {CREDIT_UNLESS}"
FIX_STEPS = 3  # a refusal's fix line: the known fixes applied in turn until the cut builds, at most this many


class Named(NamedTuple):
    """1 named range CHAPTER:START:END[:keep]: strip rows [start, end) of a chapter, cut or kept."""

    chapter: int
    start: int
    end: int
    kind: Kind


class CutArgs(NamedTuple):
    """A cut proposal's arguments: its ranges, in the order given, credit, --inside and --side (None: by the seeds)."""

    ranges: list[Named]
    credit: bool
    inside: bool
    side: Side | None = None


class EdgeArgs(NamedTuple):
    """A card side's arguments: the open block or probe candidate and the side."""

    candidate: int
    side: Side


def parse_range(token: str) -> Named:
    """Return a token CHAPTER:START:END[:keep] (CHAPTER: a chapter id; START < END: strip rows); Refused otherwise."""
    head, _, last = token.rpartition(":")
    kind: Kind = "keep" if last == "keep" else "cut"
    parts = (head if kind == "keep" else token).split(":")
    if len(parts) != TOKEN_PARTS or not all(p.isdecimal() for p in parts):
        msg = f"{token!r}: not CHAPTER:START:END[:keep] (CHAPTER: a chapter id; START, END: strip rows)"
        raise workflow.Refused(msg)
    chapter, start, end = (int(p) for p in parts)
    if start >= end:
        msg = f"{token!r}: START must be below END"
        raise workflow.Refused(msg)
    return Named(chapter, start, end, kind)


def parse_edge(values: Sequence[str]) -> EdgeArgs:
    """Return --edge ID above|below; Refused otherwise."""
    candidate, side = values
    if not candidate.isdecimal() or side not in chains.SIDES:
        msg = f"--edge {' '.join(values)}: not ID above|below"
        raise workflow.Refused(msg)
    return EdgeArgs(int(candidate), "above" if side == "above" else "below")


# ---------------------------------------------------------------- the snapshot


class Scanned(NamedTuple):
    """A chapter as the snapshot read it: its row, its current strip scan (None: none) and its page rows."""

    row: db.Row
    scan: strip_units.StripScan | None
    pages: dict[int, images.MeasuredPage]


class Inputs(NamedTuple):
    """What a proposal reads of the database, in 1 snapshot.

    The series and its key; the store index (store_index: every active decision, each key parsed); its watermark
    keys; the ids of every chapter of it holding a current strip scan, by id; the chapters it may use (loaded: the
    named ones, those waiting on the candidate asked about, and the CHECKED_RECENT + 1 newest scanned), the waiting
    ones' ids in id order; the ids of its chapters not done at discover, validate or junk holding no
    current scan (not named); the database part of the inputs digest (state).
    """

    series: db.Row
    key: str
    store_index: store.Index
    known: list[str]
    scanned: list[int]
    loaded: dict[int, Scanned]
    waiting: list[int]
    unscanned: list[int]
    state: Json
    words: ocr.WordLists | None = None


def checked_others(scanned: Sequence[int], hand: Collection[int], cap: int) -> tuple[list[int], int]:
    """Return the scanned chapters checked besides those in hand, the cap newest by id, and how many are left over.

    The checked run reads it with cap CHECKED_RECENT; the snapshot loads it with 1 more for a card side, whose chapter
    in hand is picked after the snapshot (D7).
    """
    others = [c for c in reversed(scanned) if c not in hand]
    return others[:cap], len(others[cap:])


def _scanned() -> sql.Composable:
    return workflow.SCANNED.format(c=sql.Identifier("c"))


def state(conn: db.Connection, series: db.Row) -> Json:
    """Return the database part of the inputs digest (plan phase-10-21 D5).

    The ids of the active decisions of the series and the global ones, the store's version (store.version: any
    decision written or changed in any series moves it), the series' watermark keys, and every series chapter holding a
    current strip scan, whether or not its download is usable: (id, content digest, scan time).
    """
    key = store.series_key(series)
    ids = conn.execute(
        sql.SQL("SELECT id FROM junk_decision WHERE series_key IN (%s, %s) AND {} ORDER BY id").format(store.ACTIVE),
        (key, store.GLOBAL),
    )
    marks = conn.execute("SELECT key FROM junk_watermark WHERE series_key = %s ORDER BY key", (key,))
    scans = conn.execute(
        sql.SQL("""SELECT c.id, c.content_digest, s.scanned_at FROM chapter c JOIN junk_scan s ON s.chapter_id = c.id
            WHERE c.series_id = %s AND {} ORDER BY c.id""").format(_scanned()),
        (series["id"],),
    )
    return [
        [r[0] for r in ids],
        list(store.version(conn)),
        [r[0] for r in marks],
        [[r["id"], r["content_digest"], str(r["scanned_at"])] for r in scans],
    ]


def digest(args: Json, db_state: Json, chapters: Sequence[tuple[int, str]]) -> str:
    """Return the inputs digest.

    Over the arguments (and the decision built), the database state, and each named or picked chapter's (id, content
    digest).
    """
    value: Json = [args, db_state, sorted([list(c) for c in chapters])]
    return hashlib.sha256(chains.text(value).encode()).hexdigest()[:DIGEST_HEX]


def _strip_scan(text: str) -> strip_units.StripScan:
    sc = junk_stage.read_scan(text)
    if sc["layout"] != "strip":
        msg = f"a current scan of layout {sc['layout']} in a strip series"
        raise ValueError(msg)
    return sc


def _inputs(
    conn: db.Connection,
    series: db.Row,
    named: Sequence[int],
    candidate: int = 0,
    words: ocr.WordLists | None = None,
) -> Inputs:
    """Read a proposal's inputs; Refused for a series that is no strip. candidate: the candidate waited on (0: none)."""
    layout = conn.execute("SELECT layout FROM series_conversion WHERE series_id = %s", (series["id"],)).fetchone()
    if layout is None or layout["layout"] != "strip":
        msg = f"series {series['id']} is not a strip (layout {layout and layout['layout']}): a cut is strip-only"
        raise workflow.Refused(msg)
    key = store.series_key(series)
    known = [r[0] for r in conn.execute("SELECT key FROM junk_watermark WHERE series_key = %s ORDER BY key", (key,))]
    rows = conn.execute(  # a waiting chapter whose scan is not current is scanned again in memory (_in_hand)
        sql.SQL("""SELECT c.id, {scanned} AS current,
                {waiting} AND s.candidates::jsonb @> to_jsonb(%s::bigint) AS waits
            FROM chapter c JOIN junk_scan s ON s.chapter_id = c.id WHERE c.series_id = %s ORDER BY c.id""").format(
            waiting=candidates.WAITING.format(c=sql.Identifier("c")), scanned=_scanned()
        ),
        (candidate, series["id"]),
    ).fetchall()
    scanned = [r["id"] for r in rows if r["current"]]
    waiting = [r["id"] for r in rows if r["waits"]]
    others, _ = checked_others(scanned, named, CHECKED_RECENT + (1 if candidate else 0))
    wanted = {*named, *waiting, *others}
    unscanned = conn.execute(
        sql.SQL("""SELECT c.id FROM chapter c WHERE c.series_id = %s AND c.status <> 'done'
            AND c.stage IN ('discover', 'validate', 'junk') AND NOT {} ORDER BY c.id""").format(_scanned()),
        (series["id"],),
    )
    return Inputs(
        series,
        key,
        store.index(conn),
        known,
        scanned,
        _loaded(conn, sorted(wanted), set(scanned)),
        waiting,
        [r[0] for r in unscanned if r[0] not in named],
        state(conn, series),
        words,
    )


def _loaded(conn: db.Connection, ids: Sequence[int], scanned: set[int]) -> dict[int, Scanned]:
    """Return the chapters of ids: each row, its current strip scan (a scanned one's) and its page rows."""
    rows = conn.execute("SELECT * FROM chapter WHERE id = ANY(%s)", (list(ids),)).fetchall()
    scans = dict(
        conn.execute(
            "SELECT chapter_id, scan FROM junk_scan WHERE chapter_id = ANY(%s)", (sorted(set(ids) & scanned),)
        ).fetchall()
    )
    pages = page_store.load_many(conn, [r["id"] for r in rows])
    return {
        r["id"]: Scanned(r, _strip_scan(scans[r["id"]]) if r["id"] in scans else None, pages[r["id"]]) for r in rows
    }


def _series_of(conn: db.Connection, chapters: Sequence[int]) -> db.Row:
    """Return the 1 series of the named chapters; Refused for an unknown chapter or chapters of 2 series."""
    rows = conn.execute("SELECT id, series_id FROM chapter WHERE id = ANY(%s)", (list(chapters),)).fetchall()
    missing = sorted(set(chapters) - {r["id"] for r in rows})
    if missing:
        msg = f"no chapter {', '.join(map(str, missing))}"
        raise workflow.Refused(msg)
    series = sorted({r["series_id"] for r in rows})
    if len(series) != 1:
        msg = f"the named chapters are of {len(series)} series ({', '.join(map(str, series))}): a cut is 1 series'"
        raise workflow.Refused(msg)
    return db.one_row(conn, "SELECT * FROM series WHERE id = %s", (series[0],))


def _in_review_scope(conn: db.Connection, series: db.Row, chapters: Sequence[int], review_id: str | None) -> db.Row:
    """Return series; under a review id, Refused unless that review listed a candidate of it and still holds it open.

    As review.get_open refuses a candidate the review did not list; outside a review nothing is checked.
    """
    return review.check_series_in_scope(conn, series, f"chapter {', '.join(map(str, chapters))}", review_id)


PAGE_KINDS = ("page", "frame", "band")  # a page chapter's page candidates: --band cuts their page


def _open_candidate(conn: db.Connection, candidate: int, review_id: str | None) -> db.Row:
    """Return an open block or probe candidate's row (review.get_open); Refused otherwise."""
    try:
        row = review.get_open(conn, candidate, review_id)
    except review.Refused as e:
        raise workflow.Refused(str(e)) from None
    if row["kind"] in PAGE_KINDS:
        msg = (
            f"junk candidate {candidate} is a {row['kind']}, not a block or probe: judge it whole, or cut its page"
            " with junk cut --band CHAPTER:PAGE"
        )
        raise workflow.Refused(msg)
    if row["kind"] not in UNIT_KINDS:
        msg = (
            f"junk candidate {candidate} is a {row['kind']}, not a block or probe: draw its chapter's head or tail"
            " (junk cut --spans CHAPTER head|tail) and name ranges"
        )
        raise workflow.Refused(msg)
    return row


def _candidate_series(conn: db.Connection, row: db.Row) -> db.Row:
    series = conn.execute("SELECT * FROM series WHERE rules_key = %s", (row["series_key"],)).fetchone()
    if series is None:
        msg = f"junk candidate {row['id']}: no series has the key {row['series_key']!r}"
        raise workflow.Refused(msg)
    return series


# ---------------------------------------------------------------- pages on local disk


def _download(cfg: config.Config, row: db.Row) -> Path | None:
    """Return a chapter's download when this machine can use it, else None."""
    stored = row["download_path"]
    if not stored or workflow.unusable_here(stored):
        return None
    path = config.to_local(cfg, stored)
    return path if errors.exists(path) else None


def _retained(cfg: config.Config, row: db.Row) -> Path | None:
    """Return a chapter's download as the retention folder keeps it (retention.find), else None."""
    stored = row["download_path"]
    if not stored or workflow.unusable_here(stored):
        return None
    return retention.find(cfg, config.to_local(cfg, stored), row["content_digest"])


class Strip(NamedTuple):
    """A chapter's strip in hand: its row, its scan, its layout and render(a, b) of strip rows [a, b)."""

    row: db.Row
    scan: strip_units.StripScan
    layout: an.Layout
    render: an.Render


class Hand(NamedTuple):
    """A named or picked chapter's strip and its decide without the proposal (read once, used by every step)."""

    strip: Strip
    before: Decided


def _pages_folder(work: Path, chapter: int) -> Path:
    return work / "x" / str(chapter)


def _read(cbz: Path) -> list[tuple[str, bytes]] | None:
    """Return a CBZ's pages (archive.pages), or None when the archive cannot be read.

    Only the zip's open and read are caught (archive.UNREADABLE, and OSError but a share's: a dropped share or a
    SHARE_ERRNOS error); measuring the pages, writing them and decoding them raise.
    """
    try:
        return archive.pages(cbz)
    except (*archive.UNREADABLE, OSError) as e:
        if errors.is_share_error(e):
            raise
        return None


def _extracted(ch: Scanned, cbz: Path, pages: Sequence[tuple[str, bytes]], work: Path) -> chapter_scan.Extracted:
    """Write a chapter's pages read from cbz under work (stages.junk.write_pages), measured with its page rows."""
    measured = images.measure_pages(cbz, ch.pages, members=pages)
    paths, names, sizes, _ = junk_stage.write_pages(pages, measured, _pages_folder(work, ch.row["id"]))
    return chapter_scan.Extracted(paths, names, sizes)


def _in_hand(cfg: config.Config, ch: Scanned, pages: chapter_scan.Extracted, decisions: store.Decisions) -> Strip:
    """Return a chapter's strip from its extracted pages: its current scan, else the strip scanned again (in memory)."""
    junk = cfg["junk"]
    sc = (
        ch.scan
        if ch.scan is not None
        else chapter_scan.scan_strip(pages, decisions, junk["ocr_device"], junk["ocr_workers"])
    )
    layout = an.Layout(sc["height"], sc["width"], sc["spans"], sc["gaps"])
    return Strip(ch.row, sc, layout, chapter_scan.renderer(pages))


def _named_strip(cfg: config.Config, inp: Inputs, chapter: int, work: Path) -> Strip:
    """Return a named chapter's strip: from its download, else its retention original.

    Refused when it has no content digest, neither is on this machine, or its pages cannot be read.
    """
    ch = inp.loaded[chapter]
    if not ch.row["content_digest"]:
        msg = f"chapter {chapter} has no content digest: discovery sets it before junk"
        raise workflow.Refused(msg)
    cbz = _download(cfg, ch.row) or _retained(cfg, ch.row)
    if cbz is None:
        msg = f"no pages for chapter {chapter}: neither its download nor a retention original is on this machine"
        raise workflow.Refused(msg)
    pages = _read(cbz)
    if pages is None:
        msg = f"chapter {chapter}: its pages cannot be read ({cbz.name} is no readable archive)"
        raise workflow.Refused(msg)
    return _in_hand(cfg, ch, _extracted(ch, cbz, pages, work), _rules(inp).decisions)


def _waiting_strips(cfg: config.Config, inp: Inputs, work: Path) -> Generator[Strip]:
    """Yield, in id order, the strip of each chapter waiting on the candidate (at junk, not done, a strip scan).

    A scan not current is scanned again in memory (_in_hand).

    Only those with a content digest and a usable, readable download; the others are passed over.
    """
    decisions = _rules(inp).decisions
    for chapter in inp.waiting:
        ch = inp.loaded[chapter]
        cbz = _download(cfg, ch.row) if ch.row["content_digest"] else None
        pages = _read(cbz) if cbz is not None else None
        if cbz is None or pages is None:
            continue
        yield _in_hand(cfg, ch, _extracted(ch, cbz, pages, work), decisions)


@contextlib.contextmanager
def workspace(cfg: config.Config) -> Generator[Path]:
    """Yield this call's scratch folder (groups.scratch_folder); its pages (x/) are removed at its end."""
    own = groups.scratch_folder(cfg, SCRATCH)
    try:
        yield own
    finally:
        shutil.rmtree(own / "x", ignore_errors=True)


def sheet_folder(cfg: config.Config, review_id: str | None, work: Path) -> Path:
    """Return where sheets go: <paths.candidates>/review-<id>-cut/ in a review (Claude reads there), else work."""
    dest = groups.folder(cfg, f"{review_id}-cut") if review_id else work
    dest.mkdir(parents=True, exist_ok=True)
    return dest


# ---------------------------------------------------------------- deciding with and without


class Rules(NamedTuple):
    """What a decide applies: the decisions, the known watermark signatures, cut decisions, and OCR word lists."""

    decisions: store.Decisions
    known: list[images.Signature]
    cuts: list[db.Row]
    words: ocr.WordLists | None = None


def _rules(inp: Inputs, proposed: store.Decision | None = None) -> Rules:
    """Return today's rules, or (proposed) those with the proposed decision the newest of all (id NEW_ROW)."""
    layered: list[store.Keyed] = []
    if proposed is not None:
        row = db.row(id=NEW_ROW, superseded_by=None, retired_by=None, written_by=None, **proposed)
        layered = [(row, store.parse_key(row["kind"], row["key"]))]
    decisions = store.Decisions.of_rows(inp.store_index, inp.key, layered)
    return Rules(decisions, [images.sig_from_str(k) for k in inp.known], decisions.cuts(), inp.words)


def _decide(s: Strip, rules: Rules) -> Decided:
    def decide_unit(kind: str, text: str) -> db.Row | None:
        return rules.decisions.decide(kind, store.parse_key(kind, text))

    opts = strip_units.StripOptions(rules.known, rules.cuts, s.render, rules.words)
    return strip_units.decide(s.scan, decide_unit, opts)


def decider(review_id: str | None) -> str:
    """Return who decides: Claude in a review (review_id), else a person."""
    return "claude" if review_id else "human"


def _cut_decision(inp: Inputs, text: str, decider: str, *, credit: bool) -> store.Decision:
    """Return a cut decision on chain text, its key the chain's key span, as store.write writes it.

    decided_at is NEW_ADDED until it is recorded.
    """
    key = chains.key_span(chains.parse(text))
    chains.check_cut(key, text)
    return {
        "series_key": inp.key,
        "kind": "cut",
        "key": key,
        "verdict": "junk",
        "decider": decider,
        "decided_at": NEW_ADDED,
        "source": "junk cut",
        "chain": text,
        "credit": credit,
    }


def _edge_decision(cand: db.Row, side: Side, refs: list[Json], decider: str) -> store.Decision:
    """Return an open candidate's junk decision (review.decision) carrying an edge version on side.

    decided_at is NEW_ADDED until it is recorded.
    """
    value: Json = {side: [{"segments": [{"kind": "edge"}], "ref": refs, "src": None}]}
    text = chains.text(value)
    chains.check_unit(text)
    out = review.decision(cand, "junk", decider, NEW_ADDED)
    out["chain"] = text
    return out


def _mine(d: Decided, why: Sequence[str] = DRAWN) -> list[strip.Rows]:
    """Return the ranges the proposed decision removes for these reasons (its cut or card), sorted."""
    return sorted((r["start"], r["end"]) for r in d["removed"] if r.get("decision") == NEW_ROW and r["why"] in why)


def lost(s: Strip, before: Decided, after: Decided) -> tuple[list[strip.Rows], list[strip.Rows]]:
    """Return (missed, blank): the rows removed without the proposal and kept with it, each part longer than 1 gutter.

    A shorter part is the join rule keeping its gutter elsewhere. missed: the parts holding a span row; blank: the
    parts of blank rows only, which a keep's card hole shields from the tail rules (its gap is no longer dropped and
    joined): no miss.
    """
    taken = [(r["start"], r["end"]) for r in after["removed"]]
    g = strip_units.gutter(s.layout.width)
    parts = [p for r in before["removed"] for p in an.uncovered(r["start"], r["end"], taken)]
    long = [(a, b) for a, b in an.merged(parts) if b - a > g]
    return [r for r in long if not s.layout.blank(*r)], [r for r in long if s.layout.blank(*r)]


def _shown(text: str) -> str:
    return text.replace(f"junk decision {NEW_ROW}", "the proposed decision")


# ---------------------------------------------------------------- a cut version from named ranges


class Piece(NamedTuple):
    """1 segment of a cut version: kind, strip rows [start, end), tile hashes, exact (its far edge inside its span)."""

    kind: Kind
    start: int
    end: int
    tiles: str
    exact: bool


class Version(NamedTuple):
    """1 version built from a chapter's named ranges.

    Its chapter, its ranges as snapped, side, anchor seed, segments, JSON value and the other end's seed its refusals
    name (_hint; None: none).
    """

    chapter: int
    ranges: list[Named]
    side: Side
    anchor: an.Seed
    pieces: list[Piece]
    value: Json
    other: an.Seed | None


class Fix(NamedTuple):
    """A refusal's known fix: the refused chapter's ranges as they should be, --side and --inside (None: unchanged)."""

    chapter: int
    ranges: list[Named] | None
    side: Side | None
    inside: bool


class _FixableError(workflow.Refused):
    """A refusal whose fix is known: `_cut_plan` prints the fixed command when it builds (SPEC: the fix line)."""

    def __init__(self, msg: str, fix: Fix) -> None:
        """Hold the refusal's text and its fix."""
        super().__init__(msg)
        self.fix = fix


def _refuse(chapter: int, msg: str, other: an.Seed | None, fix: Fix | None = None) -> NoReturn:
    """Raise a version's refusal carrying the other end's hint: its own fix, else the hint's --side, else none."""
    if fix is None and other is not None:
        fix = Fix(chapter, None, other["side"], inside=False)
    if fix is None:
        raise workflow.Refused(msg + _hint(other))
    raise _FixableError(msg + _hint(other), fix)


def _apply(args: CutArgs, fix: Fix) -> CutArgs:
    """Return the arguments with a fix applied: its chapter's ranges replaced, --side set, --inside never cleared."""
    by = _by_chapter(args.ranges)
    if fix.ranges is not None:
        by[fix.chapter] = fix.ranges
    ranges = [n for c in by for n in by[c]]
    return CutArgs(ranges, args.credit, args.inside or fix.inside, fix.side or args.side)


def _snap(layout: an.Layout, n: Named, gutter: int, *, inside: bool) -> strip.Rows:
    """Return a named range's ends snapped to the nearest span start and end within 1 gutter; Refused otherwise.

    inside (--inside): an end with no boundary within the gutter that lies strictly inside a span stays as named (an
    exact boundary).
    """
    starts, ends = [a for a, _ in layout.spans], [b for _, b in layout.spans]
    a = min(starts, key=lambda x: abs(x - n.start), default=None)
    b = min(ends, key=lambda x: abs(x - n.end), default=None)

    def within(v: int) -> bool:
        return any(x < v < y for x, y in layout.spans)

    if inside and (a is None or abs(a - n.start) > gutter) and within(n.start):
        a = n.start
    if inside and (b is None or abs(b - n.end) > gutter) and within(n.end):
        b = n.end
    if a is None or b is None or abs(a - n.start) > gutter or abs(b - n.end) > gutter or b <= a:

        def near(xs: list[int], v: int) -> list[int]:
            return sorted(xs, key=lambda x: abs(x - v))[:3]

        msg = (
            f"chapter {n.chapter} range {n.start}:{n.end}: its ends lie at no span boundary within {gutter} px"
            f" (nearest span starts {near(starts, n.start)}, ends {near(ends, n.end)})"
            + ("" if inside else "; --inside makes an end inside a span an exact boundary")
        )
        raise workflow.Refused(msg)
    return a, b


def _seed_keep(layout: an.Layout, ranges: Sequence[Named], seeds: Sequence[an.Seed], side: Side) -> Fix | None:
    """Return the fix of ranges whose end lies at no seed of side: a :keep from the nearest such seed to that end.

    The seed: of that side, beyond the end by at most strip_units.EDGE_PX rows, the nearest; the keep runs from its
    span's boundary to the ranges' end (or the span boundary next to it when the end lies at none). None: no seed.
    """
    chapter, top, bottom = ranges[0].chapter, ranges[0].start, ranges[-1].end

    def within(v: int) -> bool:
        return any(x < v < y for x, y in layout.spans)

    if side == "below":
        found = [
            (sd["pos"], sp[0])
            for sd in seeds
            if sd["side"] == "below" and 0 <= top - sd["pos"] <= strip_units.EDGE_PX
            for sp in [layout.next_span(sd["pos"], "below")]
            if sp is not None and sp[0] < top
        ]
        if not found:
            return None
        start = max(found)[1]
        end = top if within(top) else max(b for _, b in layout.spans if b <= top)
    else:
        found = [
            (sd["pos"], sp[1])
            for sd in seeds
            if sd["side"] == "above" and 0 <= sd["pos"] - bottom <= strip_units.EDGE_PX
            for sp in [layout.next_span(sd["pos"], "above")]
            if sp is not None and sp[1] > bottom
        ]
        if not found:
            return None
        end = min(found)[1]
        start = bottom if within(bottom) else min(a for a, _ in layout.spans if a >= bottom)
    keep = Named(chapter, start, end, "keep")
    return Fix(chapter, sorted([*ranges, keep]), side, inside=within(start) or within(end))


def _anchor(
    s: Strip, ranges: Sequence[Named], seeds: Sequence[an.Seed], side: Side | None
) -> tuple[Side, an.Seed, an.Seed | None]:
    """Return (side, seed, other) of snapped ranges: the end lying at a seed; Refused when none does.

    side given (--side): that side's seed only (below: at the upper end, above: at the lower end), other None; its
    refusal carries the fix _seed_keep finds. Otherwise both ends at one: the seed ranking first in SEED_RANK, then the
    upper end; other: the other end's best seed by the same ranking, else None.
    """
    top, bottom = ranges[0].start, ranges[-1].end
    at: list[tuple[int, int, Side, an.Seed]] = []
    for sd in seeds:
        sp = s.layout.next_span(sd["pos"], sd["side"])
        if sp is None:
            continue
        if sd["side"] == "below" and sd["pos"] <= top and sp[0] == top:
            at.append((an.SEED_RANK[sd["kind"]], 0, "below", sd))
        if sd["side"] == "above" and sd["pos"] >= bottom and sp[1] == bottom:
            at.append((an.SEED_RANK[sd["kind"]], 1, "above", sd))
    if side is not None:
        at = [t for t in at if t[2] == side]
        if not at:
            end, pos = ("upper", top) if side == "below" else ("lower", bottom)
            near = sorted((sd for sd in seeds if sd["side"] == side), key=lambda sd: abs(sd["pos"] - pos))[:4]
            msg = (
                f"chapter {s.row['id']} rows {top}:{bottom}: the {end} end lies at no {side} seed (nearest {side}"
                " seeds: " + ", ".join(f"{sd['kind']} at {sd['pos']}" for sd in near) + ")"
            )
            _refuse(s.row["id"], msg, None, _seed_keep(s.layout, ranges, seeds, side))
        return side, min(at, key=lambda t: t[:2])[3], None
    if not at:
        near = sorted(seeds, key=lambda sd: min(abs(sd["pos"] - top), abs(sd["pos"] - bottom)))[:4]
        msg = f"chapter {s.row['id']} rows {top}:{bottom}: neither end lies at a seed (nearest seeds: " + (
            ", ".join(f"{sd['kind']} {sd['side']} at {sd['pos']}" for sd in near) + ")"
        )
        raise workflow.Refused(msg)
    _, _, got, sd = min(at, key=lambda t: t[:2])
    others = [t for t in at if t[2] != got]
    return got, sd, (min(others, key=lambda t: t[:2])[3] if others else None)


def _hint(other: an.Seed | None) -> str:
    """Return the clause a version's refusals carry when its other end lies at a seed too (other), else ""."""
    if other is None:
        return ""
    end = "lower" if other["side"] == "above" else "upper"
    return (
        f"; the {end} end lies at the {other['kind']} seed {other['side']} at {other['pos']}:"
        f" --side {other['side']} anchors there"
    )


def _segments(
    s: Strip, ranges: Sequence[Named], side: Side, span_sig: an.SpanSig, other: an.Seed | None
) -> list[Piece]:
    """Return the segments of a chapter's snapped ranges outward from the anchor; Refused for what cannot be one.

    1 segment per span piece of a range (a uniform or unsignable piece is refused); the spans between 2 ranges must
    all be named; a piece whose far edge lies inside its span is exact and must be followed by the next piece of that
    span, the last being the span's rest (chains.exact_runs_ok): its refusal's fix names that rest :keep.
    """
    layout, chapter = s.layout, s.row["id"]
    out: list[Piece] = []
    for n, nxt in zip(ranges, [*ranges[1:], None], strict=True):
        if nxt is not None and nxt.start > n.end and not layout.blank(n.end, nxt.start):
            msg = f"chapter {chapter}: a span between rows {n.end} and {nxt.start} is not named (name it :keep)"
            raise workflow.Refused(msg)
        for x, y in [sp for sp in layout.spans if sp[0] < n.end and n.start < sp[1]]:
            a, b = max(n.start, x), min(n.end, y)
            sig = span_sig(a, b)
            if sig is None:
                msg = (
                    f"chapter {chapter} rows {a}:{b}: a uniform or unsignable span cannot be a segment (it would match"
                    " any blank or flat rows): name ranges that leave it out"
                )
                raise workflow.Refused(msg)
            out.append(Piece(n.kind, a, b, sig.split("|")[0], b < y if side == "below" else a > x))
    walk = out if side == "below" else out[::-1]
    if not chains.exact_runs_ok(["exact" if p.exact else "plain" for p in walk]):
        p = walk[-1]  # with no edge segment, only an outermost exact piece breaks the rule
        sp = next(sp for sp in layout.spans if sp[0] <= p.start and p.end <= sp[1])
        rest = (p.end, sp[1]) if side == "below" else (sp[0], p.start)
        msg = (
            f"chapter {chapter} rows {p.start}:{p.end}: an exact piece (a boundary inside span {sp[0]}-{sp[1]}) must"
            f" be followed by the next piece of its span, the last the rest of the span: name"
            f" {chapter}:{rest[0]}:{rest[1]}:keep (or as a cut range), so the span is named whole"
        )
        keep = Named(chapter, rest[0], rest[1], "keep")
        _refuse(chapter, msg, other, Fix(chapter, sorted([*ranges, keep]), None, inside=True))
    return walk


def _interior_anchor(s: Strip, sd: an.Seed, pieces: Sequence[Piece], other: an.Seed | None) -> None:
    """Refuse an anchor strictly inside a span unless the first segment is exact (it would match only there)."""
    inside = [sp for sp in s.layout.spans if sp[0] < sd["pos"] < sp[1]]
    if inside and not pieces[0].exact:
        x, y = inside[0]
        msg = (
            f"chapter {s.row['id']}: the anchor ({sd['kind']} seed {sd['side']} at {sd['pos']}) lies inside span"
            f" {x}-{y} (the edge of another removal there): only an exact piece (--inside, followed by the next piece"
            f" of its span) may start there; else name ranges anchored at a span boundary"
        )
        _refuse(s.row["id"], msg, other)


def _version(h: Hand, ranges: Sequence[Named], key: str, *, inside: bool, side: Side | None) -> Version:
    """Return the version of a chapter's named ranges: snapped, anchored, its segments, src and ref (plan D2)."""
    s = h.strip
    layout = s.layout
    for n in ranges:
        if n.end > layout.height:
            msg = f"chapter {n.chapter} range {n.start}:{n.end}: past the strip end ({layout.height})"
            raise workflow.Refused(msg)
    g = strip_units.gutter(layout.width)
    snapped = sorted(Named(n.chapter, *_snap(layout, n, g, inside=inside), n.kind) for n in ranges)
    for a, b in itertools.pairwise(snapped):
        if b.start < a.end:
            msg = f"chapter {a.chapter}: ranges {a.start}:{a.end} and {b.start}:{b.end} overlap"
            raise workflow.Refused(msg)
    side, sd, other = _anchor(s, snapped, h.before["seeds"], side)
    pieces = _segments(s, snapped, side, an.span_sigs(s.render), other)
    _interior_anchor(s, sd, pieces, other)
    segments: list[Json] = [
        {"kind": p.kind, "h": round((p.end - p.start) / layout.width, chains.DECIMALS), "tiles": p.tiles}
        | ({"exact": True} if p.exact else {})
        for p in pieces
    ]
    value: Json = {
        "segments": segments,
        "ref": [[key, str(s.row["id"]), sd["pos"]]],
        "src": {"file": PurePosixPath(s.row["download_path"]).name, "sha256": s.row["content_digest"]},
    }
    return Version(s.row["id"], snapped, side, sd, pieces, value, other)


def _already_removed(h: Hand, v: Version) -> list[str]:
    """Return a clause per named cut range (as snapped) the decide without the proposal already removes.

    Already removed: at most 1 gutter of its rows lies outside the merged removed ranges.
    """
    removed = an.merged((r["start"], r["end"]) for r in h.before["removed"])
    g = strip_units.gutter(h.strip.layout.width)
    out: list[str] = []
    for n in (n for n in v.ranges if n.kind == "cut" and an.hits(n.start, n.end, removed)):
        if sum(b - a for a, b in an.uncovered(n.start, n.end, removed)) <= g:
            by = ", ".join(f"{a}:{b}" for a, b in removed if an.hits(a, b, [(n.start, n.end)]))
            out.append(f"rows {n.start}:{n.end} are already removed (removed {by})")
    return out


def _grows_into_keep(h: Hand, v: Version) -> strip.Rows | None:
    """Return the version's cut piece whose overlap extension reaches a keep, or None.

    Tried at the version's anchor over the rows its decide without the proposal removed by matches, cards and cuts
    (the rows the matcher sees; the tail pass and the join rule run after it, and their rows would shrink its
    background sample). Approximate: a late cut's rows count too, and a block that arises only after other chains
    match is not found.
    """
    taken = [
        (r["start"], r["end"])
        for r in h.before["removed"]
        if r["why"] in ("match", "card", "cut") or r["why"].startswith("rule:")
    ]
    version = chains.versions(chains.parse(chains.text({v.side: [v.value]})))[0][1]
    view = strip_units.view(h.strip.layout, h.strip.render)
    return an.blocked_cut(view, version, v.side, v.anchor["pos"], taken)


def _keep_side(layout: an.Layout, v: Version, piece: strip.Rows) -> Fix | None:
    """Return the fix of a cut piece growing into a keep: anchored on the keep's side, the piece there exact.

    The keep: the nearest named one outside the piece's span (a keep in its own split span never blocks it). Anchored
    on its side, the piece is exact when its edge away from the keep lies inside its span; else its named range is
    split at the piece's middle row. None: no such keep or span.
    """
    a, b = piece
    span = next((sp for sp in layout.spans if sp[0] <= a and b <= sp[1]), None)
    held = next((n for n in v.ranges if n.kind == "cut" and n.start <= a and b <= n.end), None)
    if span is None or held is None:
        return None
    keeps = [n for n in v.ranges if n.kind == "keep" and (n.end <= span[0] or n.start >= span[1])]
    if not keeps:
        return None
    near = min(keeps, key=lambda n: a - n.end if n.end <= a else n.start - b)
    side: Side = "below" if near.end <= a else "above"
    ranges = v.ranges
    if (b == span[1]) if side == "below" else (a == span[0]):
        mid = (a + b) // 2
        split = [Named(held.chapter, held.start, mid, "cut"), Named(held.chapter, mid, held.end, "cut")]
        ranges = sorted([*(n for n in ranges if n != held), *split])
    return Fix(v.chapter, ranges, side, inside=True)


def _own_check(h: Hand, v: Version, inp: Inputs) -> None:
    """Refuse a version that matches nowhere in its own chapter over its named cut pieces (as snapped).

    The version is tried alone, overlap extension and its cap included. The refusal names a cut piece growing into a
    keep (_grows_into_keep; its fix: _keep_side) and the named cut ranges already removed (_already_removed), and
    carries the version's hint.
    """
    alone = _cut_decision(inp, chains.text({v.side: [v.value]}), "human", credit=False)
    got = _decide(h.strip, _rules(inp, alone))
    cuts = [(p.start, p.end) for p in v.pieces if p.kind == "cut"]
    if not any(an.hits(a, b, cuts) for a, b in _mine(got)):
        new = [_shown(t) for t in got["misses"] if t not in h.before["misses"]]
        msg = f"chapter {h.strip.row['id']}: the version matches nowhere in its own chapter over its named pieces" + (
            f" ({'; '.join(new)})" if new else ""
        )
        grows = _grows_into_keep(h, v)
        clauses = [msg, *_already_removed(h, v)]
        fix = None
        if grows is not None:
            clauses.insert(
                1,
                f"its cut piece {grows[0]}:{grows[1]} grows over ink touching it into a :keep range: split its span"
                " with --inside so the piece touching the keep is exact (an exact piece never grows), anchored with"
                " --side on the keep's side",
            )
            fix = _keep_side(h.strip.layout, v, grows)
        _refuse(v.chapter, "; ".join(clauses), v.other, fix)


# ---------------------------------------------------------------- plans


class Plan(NamedTuple):
    """A proposal built.

    Its inputs, its arguments as the digest holds them (the decision's key, chain and credit included), the proposed
    decision, the named or picked chapters in hand, the rows its sheets draw, its lines so far, and for a card side
    the candidate.
    """

    inputs: Inputs
    args: Json
    decision: store.Decision
    hand: list[Hand]
    pieces: list[Named]
    lines: list[str]
    candidate: db.Row | None


def _digest_args(form: Json, decision: store.Decision) -> Json:
    """Return the arguments the digest holds: the form's, and the decision built (key, chain, credit)."""
    return [form, decision["key"], decision.get("chain"), decision.get("credit", False)]


def _by_chapter(ranges: Sequence[Named]) -> dict[int, list[Named]]:
    out: dict[int, list[Named]] = {}
    for n in ranges:
        out.setdefault(n.chapter, []).append(n)
    return out


def _hand(s: Strip, inp: Inputs) -> Hand:
    return Hand(s, _decide(s, _rules(inp)))


def _build(
    cfg: config.Config, hand: Sequence[Hand], inp: Inputs, args: CutArgs, review_id: str | None
) -> tuple[list[Version], store.Decision]:
    """Return a cut's versions and decision from the chapters in hand; Refused (_FixableError: a known fix) otherwise.

    1 version per chapter, all on 1 side, its key span free, each matching in its own chapter.
    """
    by = _by_chapter(args.ranges)
    versions = [_version(h, by[h.strip.row["id"]], inp.key, inside=args.inside, side=args.side) for h in hand]
    side = versions[0].side
    for v in versions[1:]:
        if v.side != side:
            msg = (
                f"chapter {v.chapter}'s ranges anchor {v.side}, chapter {versions[0].chapter}'s {side}: 1 side only"
                " (--side names 1 side for all versions)"
            )
            raise workflow.Refused(msg)
    decision = _cut_decision(
        inp, chains.text({side: [v.value for v in versions]}), decider(review_id), credit=args.credit
    )
    taken = next((r for r in inp.store_index.cuts(inp.key) if r["key"] == decision["key"]), None)
    if taken is not None:
        with db.read_only_snapshot(cfg) as conn:
            raise workflow.Refused(_taken(conn, taken, list(by)))
    for h, v in zip(hand, versions, strict=True):
        _own_check(h, v, inp)
    return versions, decision


def _fixed(
    cfg: config.Config, hand: Sequence[Hand], inp: Inputs, args: CutArgs, review_id: str | None
) -> CutArgs | None:
    """Return the arguments once they build (_build), each further known fix applied (FIX_STEPS builds); else None."""
    for _ in range(FIX_STEPS):
        try:
            _build(cfg, hand, inp, args, review_id)
        except _FixableError as e:
            args = _apply(args, e.fix)
        except workflow.Refused:
            return None
        else:
            return args
    return None


def _taken(conn: db.Connection, taken: db.Row, chapters: Collection[int]) -> str:
    """Return the refusal of a cut whose key span active cut decision `taken` holds: its act, command and the way on."""
    act = taken["written_by"]
    command = db.one_row(conn, "SELECT command FROM junk_act WHERE id = %s", (act,))["command"]
    held = {int(r[1]) for _, v in chains.versions(chains.parse(taken["chain"])) for r in v["ref"]}
    both, others = sorted(held & set(chapters)), sorted(held - set(chapters))
    way = f"junk undo {act}, then 1 cut naming these ranges"
    if others:
        way += f" and its ranges of chapter {', '.join(map(str, others))} (1 version per chapter)"
    if both:
        way = f"it holds a version of chapter {', '.join(map(str, both))}: to replace it, {way}"
    else:
        way = f"to add a version: {way}"
    return (
        f"key span {taken['key']} is taken: covered by decision {taken['id']} (1 active cut per key span), recorded by"
        f" junk act {act}: {command}; {way}"
    )


def _cut_plan(cfg: config.Config, args: CutArgs, review_id: str | None, work: Path) -> Plan:
    """Build a cut proposal: 1 version per named chapter, all on 1 side; its key the first version's key span."""
    if all(n.kind == "keep" for n in args.ranges):
        msg = "a cut names at least 1 cut range (CHAPTER:START:END without :keep)"
        raise workflow.Refused(msg)
    by = _by_chapter(args.ranges)
    with db.read_only_snapshot(cfg) as conn:
        inp = _inputs(
            conn,
            _in_review_scope(conn, _series_of(conn, list(by)), list(by), review_id),
            list(by),
            words=ocr.word_lists(cfg["junk"]),
        )
    hand = [_hand(_named_strip(cfg, inp, c, work), inp) for c in by]
    try:
        versions, decision = _build(cfg, hand, inp, args, review_id)
    except _FixableError as e:
        fixed = _fixed(cfg, hand, inp, _apply(args, e.fix), review_id)
        raise workflow.Refused(str(e) + (f"\nfix: {command_text(fixed)}" if fixed else "")) from None
    side = versions[0].side
    lines = [f"cut of series {inp.key}: side {side}, key span {decision['key']}" + (", credit" if args.credit else "")]
    lines += [
        f"version {i}: chapter {v.chapter}, from the {v.anchor['kind']} seed at row {v.anchor['pos']}: "
        + ", ".join(f"{p.kind} {p.start}:{p.end}" + (" exact" if p.exact else "") for p in v.pieces)
        for i, v in enumerate(versions, 1)
    ]
    if args.credit or any(
        h.strip.layout.region(v.anchor["pos"], strip_units.EDGE_PX) == "tail"
        for h, v in zip(hand, versions, strict=True)
    ):
        lines.append(
            "warning: the cut acts in a tail region (or carries credit): the tail pass decides the pieces it uncovers"
            " (a credit cut starts the credit block); check them on the sheets"
        )
    pieces = [Named(v.chapter, p.start, p.end, p.kind) for v in versions for p in v.pieces]
    form: Json = ["cut", [list(n) for n in args.ranges], args.credit, args.inside, args.side]
    return Plan(inp, _digest_args(form, decision), decision, hand, pieces, lines, None)


def _in_half(side: Side, anchor: int, height: int) -> bool:
    """Return the bulk converter's edge rule for 1 unit (junk_cut._propose_edge): below 2 x anchor >= H, above <= H."""
    return 2 * anchor >= height if side == "below" else 2 * anchor <= height


def _edge_plan(cfg: config.Config, args: EdgeArgs, review_id: str | None, work: Path) -> Plan:
    """Build a card side: the open candidate's junk decision carrying an edge version on the side.

    From the lowest-id chapter waiting on the candidate (a strip scan, content digest, usable download) where
    the side removes rows; its refs the units there in the half toward that edge. Refused when none.
    """
    with db.read_only_snapshot(cfg) as conn:
        cand = _open_candidate(conn, args.candidate, review_id)
        inp = _inputs(conn, _candidate_series(conn, cand), [], args.candidate, words=ocr.word_lists(cfg["junk"]))
    who, why = decider(review_id), list[str]()
    trial = _rules(inp, _edge_decision(cand, args.side, [[inp.key, "0", 0]], who))  # ref: matching reads none
    for s in _waiting_strips(cfg, inp, work):
        got = _decide(s, trial)
        units, card = _mine(got, ("match",)), _mine(got, ("card",))
        anchors = [(u, u[1] if args.side == "below" else u[0]) for u in units]
        refs: list[Json] = [
            [inp.key, str(s.row["id"]), p] for _, p in anchors if _in_half(args.side, p, s.layout.height)
        ]
        if card and refs:
            lines = [
                f"card side {args.side} of candidate {cand['id']} ({cand['kind']}) of series {inp.key}: an edge from"
                f" chapter {s.row['id']}'s unit at "
                + ", ".join(f"{a}:{b}" for (a, b), p in anchors if _in_half(args.side, p, s.layout.height))
            ]
            decision = _edge_decision(cand, args.side, refs, who)
            form: Json = ["edge", cand["id"], args.side]
            pieces = [Named(s.row["id"], a, b, "cut") for a, b in card]
            return Plan(inp, _digest_args(form, decision), decision, [_hand(s, inp)], pieces, lines, cand)
        shutil.rmtree(_pages_folder(work, s.row["id"]), ignore_errors=True)
        found = ", ".join(f"{a}:{b}" for a, b in units) or "none"
        why.append(f"chapter {s.row['id']}: its unit at {found} of {s.layout.height} rows, the side removes nothing")
    msg = (
        f"junk candidate {args.candidate}: no chapter waiting on it has its unit in the {args.side} half with rows its"
        f" side removes ({'; '.join(why) or 'none waits with a strip scan and a usable download'})"
    )
    raise workflow.Refused(msg)


# ---------------------------------------------------------------- the checked run


class Outcome(NamedTuple):
    """1 checked chapter's outcome: taken, no cut or a miss, the ranges it also removes, miss context, blank rows kept.

    blank: the parts of blank rows only that the decide without the proposal removes and it keeps (lost); no miss.
    """

    chapter: int
    misses: list[str]
    taken: bool
    also: list[strip.Rows]
    miss_context: tuple[str, ...] = ()
    blank: Sequence[strip.Rows] = ()


class Checked(NamedTuple):
    """The checked run.

    Each checked chapter's outcome, the named or picked chapters' decides with the proposal (for their sheets), the
    "also removes" sheets of every checked chapter, and the line counting the chapters not checked.
    """

    outcomes: list[Outcome]
    after: dict[int, Decided]
    sheets: list[Path]
    unchecked: str


def _miss_context(s: Strip, before: Decided, misses: Sequence[an.Miss], lost: Sequence[strip.Rows]) -> tuple[str, ...]:
    """Return indented window/span/seed/removed context lines for a chapter that missed.

    The windows are around each new miss's rows (its segment for a cap with one, else its unit, as its text names
    them) and each range lost.
    """
    height = s.layout.height
    raw = [*lost, *(strip_units.miss_rows(m) for m in misses)]
    windows = an.merged((max(0, a - CONTEXT), min(height, b + CONTEXT)) for a, b in raw)
    removed = an.merged((r["start"], r["end"]) for r in before["removed"])
    lines: list[str] = []
    for lo, hi in windows:
        all_spans = [f"{a}:{b}" for a, b in s.layout.spans if b > lo and a < hi]
        spans_in = all_spans[:MISS_SPANS_MAX]
        if len(all_spans) > MISS_SPANS_MAX:
            spans_in.append(f"... (+{len(all_spans) - MISS_SPANS_MAX} more)")
        seeds_in = [f"{sd['side']} {sd['pos']} ({sd['kind']})" for sd in _in_window(before["seeds"], (lo, hi))]
        rem_in = [f"{a}:{b}" for a, b in removed if b > lo and a < hi]
        lines.append(f"  context rows {lo}:{hi} of {height}:")
        lines.append(f"    spans: {', '.join(spans_in) or 'none'}")
        lines.append(f"    seeds: {', '.join(seeds_in) or 'none'}")
        if rem_in:
            lines.append(f"    removed: {', '.join(rem_in)}")
    return tuple(lines)


def outcome(p: Plan, s: Strip, before: Decided, after: Decided) -> Outcome:
    """Return a checked chapter's outcome; Refused when the proposal changes it and its kept check fails.

    A miss: a miss text the decide with the proposal has and the one without lacks, or rows removed without it that it
    keeps holding a span row (lost); its blank rows kept are listed apart.
    """
    chapter = s.row["id"]
    if after["removed"] != before["removed"] and after["kept_problem"]:
        msg = f"chapter {chapter}: {after['kept_problem']}"
        raise workflow.Refused(msg)
    new = [t for t in after["misses"] if t not in before["misses"]]
    misses = [_shown(t) for t in new]
    gone, blank = lost(s, before, after)
    if gone:
        rows = ", ".join(f"{a}:{b}" for a, b in gone)
        misses.append(f"no longer removes rows {rows}, removed without it (it beats a chain at its seed)")
    named = [(n.start, n.end) for n in p.pieces if n.chapter == chapter]
    mine = _mine(after)
    ctx = _miss_context(s, before, [after["miss_records"][t] for t in new], gone) if misses else ()
    return Outcome(chapter, misses, bool(mine), [r for r in mine if not an.hits(*r, named)], ctx, blank)


def _also_sheets(s: Strip, before: Decided, o: Outcome, dest: Path) -> list[Path]:
    """Write a sheet per range a checked chapter's decide with the proposal also removes; return their paths.

    The range green on the left, what is removed without the proposal orange on the right.
    """
    removed: list[Mark] = [(r["start"], r["end"], ORANGE, 1) for r in before["removed"]]
    out: list[Path] = []
    for x, y in o.also:
        path = dest / f"also-{o.chapter}-{x}-{y}.png"
        images.save_png(_sheet(s, (x, y), [*removed, (x, y, GREEN, 0)]), path)
        out.append(path)
    return out


def _check(cfg: config.Config, p: Plan, work: Path, dest: Path | None) -> Checked:
    """Decide every checked chapter with and without the proposed decision (plan D0d, D7).

    When `dest` is given, each chapter's "also removes" sheets are drawn while its pages are in hand; when `dest` is
    None (`--apply-if-clean`), no `also-*.png` sheets are written.
    """
    today, proposed = _rules(p.inputs), _rules(p.inputs, p.decision)
    outcomes: list[Outcome] = []
    after: dict[int, Decided] = {}
    sheets: list[Path] = []
    for h in p.hand:
        got = _decide(h.strip, proposed)
        after[h.strip.row["id"]] = got
        outcomes.append(outcome(p, h.strip, h.before, got))
        if dest is not None:
            sheets += _also_sheets(h.strip, h.before, outcomes[-1], dest)
    others, beyond = checked_others(p.inputs.scanned, after, CHECKED_RECENT)
    unusable = 0
    for chapter in others:
        ch = p.inputs.loaded[chapter]
        cbz = _download(cfg, ch.row)
        pages = _read(cbz) if cbz is not None else None
        if cbz is None or pages is None:
            unusable += 1  # missing, or an archive it cannot read: no usable download here
            continue
        s = _in_hand(cfg, ch, _extracted(ch, cbz, pages, work), today.decisions)
        before = _decide(s, today)
        outcomes.append(outcome(p, s, before, _decide(s, proposed)))
        if dest is not None:
            sheets += _also_sheets(s, before, outcomes[-1], dest)
        shutil.rmtree(_pages_folder(work, chapter), ignore_errors=True)
    in_hand = {h.strip.row["id"] for h in p.hand}  # scanned again in memory when its scan is not current
    unscanned = len([c for c in p.inputs.unscanned if c not in in_hand])
    total = unscanned + unusable + beyond
    unchecked = (
        f"{total} not checked: {unscanned} without a current scan, {unusable} without a usable download,"
        f" {beyond} beyond the {CHECKED_RECENT} most recent scanned"
    )
    return Checked(sorted(outcomes, key=lambda o: o.chapter), after, sheets, unchecked)


# ---------------------------------------------------------------- sheets


def _sheet(s: Strip, rows: strip.Rows, marks: Sequence[Mark]) -> Image.Image:
    """Return strip rows [a, b) +- CONTEXT at SHEET_W wide, marks outlined.

    A mark is (start, end, colour, half): half 0 on the left (what is proposed), 1 on the right (what is removed).
    """
    a, b = rows
    lo, hi = max(0, a - CONTEXT), min(s.layout.height, b + CONTEXT)
    im = s.render(lo, hi)
    scale = SHEET_W / im.width
    im = im.resize((SHEET_W, max(1, round(im.height * scale)))).convert("RGB")
    draw = ImageDraw.Draw(im)
    for x, y, colour, half in marks:
        if y > lo and x < hi:
            x0, x1 = (0, SHEET_W // 2 - 1) if half == 0 else (SHEET_W // 2, SHEET_W - 1)
            top, bottom = round((max(x, lo) - lo) * scale), round((min(y, hi) - lo) * scale)
            draw.rectangle((x0, top, x1, bottom), outline=colour, width=2)
    return im


def _named_sheets(p: Plan, checked: Checked, dest: Path) -> list[Path]:
    """Write a sheet per named range (a card side: per card range) of the chapters in hand; return their paths.

    Cut green, keep blue; on the right what is removed without the proposal orange, and its own rows beyond the named
    ones red.
    """
    out: list[Path] = []
    for h in p.hand:
        chapter = h.strip.row["id"]
        removed: list[Mark] = [(r["start"], r["end"], ORANGE, 1) for r in h.before["removed"]]
        mine = _mine(checked.after[chapter])
        for n in (n for n in p.pieces if n.chapter == chapter):
            ext: list[Mark] = [
                (x, y, RED, 1) for x, y in mine if an.hits(x, y, [(n.start, n.end)]) and (x < n.start or y > n.end)
            ]
            path = dest / f"cut-{chapter}-{n.start}-{n.end}.png"
            images.save_png(
                _sheet(h.strip, (n.start, n.end), [*removed, *ext, (n.start, n.end, COLOUR[n.kind], 0)]), path
            )
            out.append(path)
    return out


def lane_widths(height: int) -> tuple[int, int]:
    """Return a span sheet's label lane width and its removed lane's, for a strip `height` rows long.

    Each fits its longest label (START:END, `removed START:END`): sheet_draw.lane_width.
    """
    return sheet_draw.lane_width([f"{height}:{height}"]), sheet_draw.lane_width([f"removed {height}:{height}"])


def _ruler(draw: ImageDraw.ImageDraw, pg: SheetPage, font: sheet_draw.Font) -> None:
    for r in range(-(-pg.a // RULER_STEP) * RULER_STEP, pg.b, RULER_STEP):
        draw.line((RULER_W - 12, pg.y(r), RULER_W - 1, pg.y(r)), fill="black")
        draw.text((2, max(0, pg.y(r) - FONT_PX // 2)), str(r), fill="black", font=font)


def _span_labels(draw: ImageDraw.ImageDraw, pg: SheetPage, spans: Sequence[strip.Rows], left: int, lane: int) -> None:
    """Label each span on the sheet START:END in blue, in lanes from x `left`, `lane` px wide."""
    font = sheet_draw.font()
    for k, (x0, x1) in enumerate(spans):
        if not pg.shows((x0, x1)):
            continue
        x = left + (k % LABEL_LANES) * lane
        top = pg.y(max(x0, pg.a))
        draw.line((x + BAR_X, top, x + BAR_X, max(top, pg.bottom(x1))), fill=BLUE, width=3)
        draw.text((x + LABEL_X, min(top, pg.last_text())), f"{x0}:{x1}", fill=BLUE, font=font)


def _span_sheets(s: Strip, window: strip.Rows, decided: Decided, dest: Path, stem: str) -> list[Path]:
    """Write the span sheets of strip rows `window` as `decided` (the decide without a proposal) leaves it.

    Each at most groups.SHEET_LONG_EDGE long and groups.SHEET_PIXELS, with a row ruler, every span labelled START:END
    (END exclusive: the range to name), the rows removed (merged) washed grey and labelled `removed START:END`, the
    seeds in the window marked in red (one at the window's end on its last row). Return their paths.
    """
    return _save_sheets(_drawn_sheets(s, window, decided), dest, stem)


class SpanSheet(NamedTuple):
    """1 span sheet drawn: the strip rows it shows (its SheetPage) and its image."""

    page: SheetPage
    image: Image.Image


def _drawn_sheets(s: Strip, window: strip.Rows, decided: Decided) -> list[SpanSheet]:
    """Draw the span sheets of strip rows `window` as `decided` leaves it (_span_sheets), not yet saved."""
    lo, hi = window
    lane, removed_lane = lane_widths(s.layout.height)
    labels = LABEL_LANES * lane + removed_lane
    scale = min(1.0, (groups.SHEET_LONG_EDGE - RULER_W - labels) / s.layout.width)
    img_w = max(1, round(s.layout.width * scale))
    sheet_w = RULER_W + img_w + labels
    per = max(1, int(min(groups.SHEET_LONG_EDGE, groups.SHEET_PIXELS // sheet_w) / scale))
    seeds = _in_window(decided["seeds"], window)
    removed = an.merged((r["start"], r["end"]) for r in decided["removed"])
    font = sheet_draw.font()
    out: list[SpanSheet] = []
    starts = list(range(lo, hi, per))
    for n, a in enumerate(starts, 1):
        b = min(hi, a + per)
        pg = SheetPage(a, b, scale, max(1, round((b - a) * scale)))
        sheet = Image.new("RGB", (sheet_w, pg.height), "white")
        sheet.paste(
            sheet_draw.washed(s.render(a, b).convert("RGB").resize((img_w, pg.height)), pg, removed), (RULER_W, 0)
        )
        draw = ImageDraw.Draw(sheet)
        _ruler(draw, pg, font)
        _span_labels(draw, pg, s.layout.spans, RULER_W + img_w, lane)
        labelled = [(r, f"removed {r[0]}:{r[1]}") for r in removed]
        sheet_draw.removed_labels(draw, pg, labelled, RULER_W + img_w + LABEL_LANES * lane)
        last = n == len(starts)
        for sd in (sd for sd in seeds if a <= sd["pos"] < b or (last and sd["pos"] == b)):
            draw.line((RULER_W, pg.y(sd["pos"]), RULER_W + img_w - 1, pg.y(sd["pos"])), fill=RED, width=2)
            label = f"seed {sd['side']} {sd['pos']} ({sd['kind']})"
            draw.text((RULER_W + 4, max(0, pg.y(sd["pos"]) - FONT_PX - 2)), label, fill=RED, font=font)
        out.append(SpanSheet(pg, sheet))
    return out


def _marked(sheets: Sequence[SpanSheet], marks: Sequence[UnitMark]) -> None:
    """Mark each unit of `marks` (in row order) on the sheets showing it: a green bar in the ruler, its candidate id.

    An id starts below the one before it, so the ids of units starting near each other do not overlap.
    """
    font = sheet_draw.font()
    for sh in sheets:
        draw = ImageDraw.Draw(sh.image)
        below = 0
        for a, b, candidate in (m for m in marks if sh.page.shows((m[0], m[1]))):
            top = sh.page.y(max(a, sh.page.a))
            draw.rectangle((RULER_W - MARK_W, top, RULER_W - 1, max(top, sh.page.bottom(b))), fill=GREEN)
            y, below = sheet_draw.stacked(sh.page, top, below)
            at = (2, y)
            draw.rectangle(draw.textbbox(at, f"#{candidate}", font=font), fill="white")
            draw.text(at, f"#{candidate}", fill=GREEN, font=font)


def _save_sheets(sheets: Sequence[SpanSheet], dest: Path, stem: str) -> list[Path]:
    """Save drawn span sheets as `<stem>-<n>.png` in dest; return their paths."""
    out: list[Path] = []
    for n, sh in enumerate(sheets, 1):
        path = dest / f"{stem}-{n}.png"
        images.save_png(sh.image, path)
        out.append(path)
    return out


def _seed_line(where: str, sd: an.Seed | None) -> str:
    return f"nearest seed {where}: " + (f"{sd['kind']} {sd['side']} at row {sd['pos']}" if sd is not None else "none")


def _in_window(seeds: Sequence[an.Seed], window: strip.Rows) -> list[an.Seed]:
    """Return the seeds in rows window, its end included (the strip-end seed of a window to the strip's end)."""
    return [sd for sd in seeds if window[0] <= sd["pos"] <= window[1]]


def _open_units(conn: db.Connection, series_key: str) -> list[tuple[int, str]]:
    """Return open block/probe candidates of `series_key` as (id, key) pairs, read inside the caller's snapshot."""
    return [
        (int(r["id"]), str(r["key"]))
        for r in candidates.open_rows(conn)
        if r["series_key"] == series_key and r["kind"] in UNIT_KINDS
    ]


def _open_marks(open_units: Sequence[tuple[int, str]], s: Strip, window: strip.Rows) -> list[UnitMark]:
    """Return open block/probe candidate marks overlapping `window` in row order."""
    return sorted(
        (a, b, cid)
        for cid, unit_key in open_units
        for a, b in strip_units.matching_units(s.scan, unit_key)
        if b > window[0] and a < window[1]
    )


def _cached_ocr(scan: strip_units.StripScan) -> list[tuple[int, int, str]]:
    """Return (start, end, normalized text) for every block or join in `scan` holding non-empty OCR text."""
    out: list[tuple[int, int, str]] = []
    for block in scan["blocks"]:
        for unit in (block, *block["joins"]):
            text = unit.get("text")
            if text:
                norm = ocr.normalize(text)
                if norm:
                    out.append((unit["start"], unit["end"], norm))
    return out


def _span_ocr(a: int, b: int, cached: Sequence[tuple[int, int, str]]) -> str | None:
    """Return a compact cached OCR snippet for span [a, b), exact unit matches first, truncated to OCR_SNIPPET_MAX."""
    exact = [t for ua, ub, t in cached if ua == a and ub == b]
    overlap = [t for ua, ub, t in cached if ub > a and ua < b and (ua != a or ub != b)]
    seen = list(dict.fromkeys([*exact, *overlap]))
    if not seen:
        return None
    joined = " | ".join(seen)
    return joined if len(joined) <= OCR_SNIPPET_MAX else joined[: OCR_SNIPPET_MAX - 3] + "..."


def _span_edges(s: Strip, kept: Sequence[strip.Rows], window: strip.Rows) -> list[tuple[int, float]]:
    """Return the straight edge rows (edges.edge_rows) of a span's kept parts in `window`, in strip rows.

    A part's first row (a span start or a removed range's end) is not listed: the table names it already.
    """
    out: list[tuple[int, float]] = []
    for x, y in kept:
        first, end = max(x + 1, window[0]), min(y, window[1])
        if first >= end:
            continue
        lo, hi = max(0, first - edges.CONTEXT), min(s.layout.height, end + edges.CONTEXT)
        out += [(lo + r, score) for r, score in edges.edge_rows(s.render(lo, hi), first - lo, end - lo)]
    return out


def _spans_table(s: Strip, window: strip.Rows, decided: Decided, marks: Sequence[UnitMark], device: str) -> list[str]:
    """Return indented lines summarizing spans, credit rows, seeds, removed ranges, candidate ids and cached OCR.

    Credit rows: the window's rows no decision removes, read by the Korean recognizer on `device` (staff_credits).
    """
    removed = an.merged((r["start"], r["end"]) for r in decided["removed"])
    cached = _cached_ocr(s.scan)
    lines: list[str] = []
    for a, b in s.layout.spans:
        if not (b > window[0] and a < window[1]):
            continue
        parts = [f"  span {a}:{b} ({b - a}px)"]
        uncovered = an.uncovered(a, b, removed)
        if not uncovered:
            parts.append("[removed]")
        elif uncovered != [(a, b)]:
            kept = ", ".join(f"{x}:{y}" for x, y in uncovered)
            parts.append(f"[part removed; kept {kept}]")
        cids = sorted({cid for ma, mb, cid in marks if mb > a and ma < b})
        parts.extend(f"[#{cid}]" for cid in cids)
        snippet = _span_ocr(a, b, cached)
        if snippet is not None:
            parts.append(f"ocr: {snippet}")
        lines.append(" ".join(parts))
        found = _span_edges(s, uncovered, window)
        if found:
            lines.append("    edges: " + ", ".join(f"{r} ({score:.2f})" for r, score in found))
    size = (s.layout.width, s.layout.height)
    lines.extend(
        f"  credit {r.start}:{r.end}: {', '.join(r.roles)} ({CREDIT_NOTE})"
        for r in staff_credits.runs_over(s.render, size, an.uncovered(window[0], window[1], removed), device)
    )
    lines.extend(f"  seed {sd['side']} {sd['pos']} ({sd['kind']})" for sd in _in_window(decided["seeds"], window))
    lines.extend(f"  removed {ra}:{rb}" for ra, rb in removed if rb > window[0] and ra < window[1])
    return lines


# ---------------------------------------------------------------- the commands


def spans(cfg: config.Config, values: Sequence[str], review_id: str | None) -> list[str]:
    """`junk cut --spans ID`, `--spans CHAPTER head|tail` or `--spans CHAPTER A:B`: draw span sheets; return lines."""
    with workspace(cfg) as work:
        if len(values) == 1 and values[0].isdecimal():
            return _candidate_spans(cfg, int(values[0]), review_id, work)
        if len(values) == REGION_ARGS and values[0].isdecimal() and values[1] in ("head", "tail"):
            return _region_spans(cfg, int(values[0]), values[1], review_id, work)
        if len(values) == REGION_ARGS and values[0].isdecimal() and (rows := _rows_arg(values[1])) is not None:
            return _window_spans(cfg, int(values[0]), rows, review_id, work)
    msg = f"--spans {' '.join(values)}: not ID, CHAPTER head|tail or CHAPTER A:B"
    raise workflow.Refused(msg)


def _candidate_spans(cfg: config.Config, candidate: int, review_id: str | None, work: Path) -> list[str]:
    """Draw each unit matching an open block or probe candidate's key, +- CONTEXT rows.

    In the lowest-id chapter waiting on it (at junk, not done, a strip scan, content digest, usable download);
    its nearest seeds above and below are named, even outside the window. Refused when no unit there matches.
    """
    with db.read_only_snapshot(cfg) as conn:
        cand = _open_candidate(conn, candidate, review_id)
        inp = _inputs(conn, _candidate_series(conn, cand), [], candidate, words=ocr.word_lists(cfg["junk"]))
        open_units = _open_units(conn, inp.key)
    s = next(_waiting_strips(cfg, inp, work), None)
    if s is None:
        msg = f"junk candidate {candidate}: no chapter waiting on it has a strip scan and a usable download"
        raise workflow.Refused(msg)
    units = strip_units.matching_units(s.scan, cand["key"])
    if not units:
        msg = f"junk candidate {candidate}: no unit of chapter {s.row['id']} matches its key"
        raise workflow.Refused(msg)
    decided = _decide(s, _rules(inp))
    seeds = decided["seeds"]
    dest = sheet_folder(cfg, review_id, work)
    lines = [f"chapter {s.row['id']}: candidate {candidate}'s units, {s.layout.height} rows"]
    for a, b in units:
        above = max((sd for sd in seeds if sd["pos"] <= a), key=lambda sd: sd["pos"], default=None)
        below = min((sd for sd in seeds if sd["pos"] >= b), key=lambda sd: sd["pos"], default=None)
        window = (max(0, a - CONTEXT), min(s.layout.height, b + CONTEXT))
        marks = _open_marks(open_units, s, window)
        lines += [f"unit {a}:{b}", _seed_line("above", above), _seed_line("below", below)]
        lines += _spans_table(s, window, decided, marks, cfg["junk"]["ocr_device"])
        stem = f"spans-{s.row['id']}-{a}-{b}"
        lines += [f"sheet: {p}" for p in _span_sheets(s, window, decided, dest, stem)]
    return lines


def _rows_arg(text: str) -> strip.Rows | None:
    """Return strip rows `A:B` (A < B, whole numbers) as (A, B), else None."""
    first, sep, last = text.partition(":")
    if not (sep and first.isdecimal() and last.isdecimal()) or int(first) >= int(last):
        return None
    return int(first), int(last)


def _window_spans(cfg: config.Config, chapter: int, rows: strip.Rows, review_id: str | None, work: Path) -> list[str]:
    """Draw a strip chapter's rows A:B (at most EDGE_PX, clamped to the strip), its seeds there marked.

    Each unit in the window matching an open block or probe candidate of its series (strip_units.matching_units) is
    marked with its candidate id.
    """
    if rows[1] - rows[0] > strip_units.EDGE_PX:
        msg = f"--spans {chapter} {rows[0]}:{rows[1]}: at most {strip_units.EDGE_PX} rows at a time"
        raise workflow.Refused(msg)
    with db.read_only_snapshot(cfg) as conn:
        series = _in_review_scope(conn, _series_of(conn, [chapter]), [chapter], review_id)
        inp = _inputs(conn, series, [chapter], words=ocr.word_lists(cfg["junk"]))
        open_units = _open_units(conn, inp.key)
    s = _named_strip(cfg, inp, chapter, work)
    window = (min(rows[0], s.layout.height), min(rows[1], s.layout.height))
    if window[0] >= window[1]:
        msg = f"chapter {chapter}: rows {rows[0]}:{rows[1]} lie past its strip's end ({s.layout.height} rows)"
        raise workflow.Refused(msg)
    marks = _open_marks(open_units, s, window)
    decided = _decide(s, _rules(inp))
    sheets = _drawn_sheets(s, window, decided)
    _marked(sheets, marks)
    saved = _save_sheets(sheets, sheet_folder(cfg, review_id, work), f"spans-{chapter}-{window[0]}-{window[1]}")
    return [
        f"chapter {chapter}: rows {window[0]}:{window[1]} of {s.layout.height}",
        *(f"candidate {cid}: unit {a}:{b}" for a, b, cid in marks),
        *_spans_table(s, window, decided, marks, cfg["junk"]["ocr_device"]),
        *(f"sheet: {p}" for p in saved),
    ]


def _region_spans(cfg: config.Config, chapter: int, region: str, review_id: str | None, work: Path) -> list[str]:
    """Draw a chapter's first or last EDGE_PX rows (an.region_bounds), its seeds and open candidates marked."""
    with db.read_only_snapshot(cfg) as conn:
        series = _in_review_scope(conn, _series_of(conn, [chapter]), [chapter], review_id)
        inp = _inputs(conn, series, [chapter], words=ocr.word_lists(cfg["junk"]))
        open_units = _open_units(conn, inp.key)
    s = _named_strip(cfg, inp, chapter, work)
    window = an.region_bounds(s.layout.height, region, strip_units.EDGE_PX)
    marks = _open_marks(open_units, s, window)
    decided = _decide(s, _rules(inp))
    sheets = _drawn_sheets(s, window, decided)
    _marked(sheets, marks)
    saved = _save_sheets(sheets, sheet_folder(cfg, review_id, work), f"spans-{chapter}-{region}")
    return [
        f"chapter {chapter}: {region} rows {window[0]}:{window[1]} of {s.layout.height}",
        *(f"candidate {cid}: unit {a}:{b}" for a, b, cid in marks),
        *_spans_table(s, window, decided, marks, cfg["junk"]["ocr_device"]),
        *(f"sheet: {p}" for p in saved),
    ]


def _plan(cfg: config.Config, args: CutArgs | EdgeArgs, review_id: str | None, work: Path) -> Plan:
    if isinstance(args, CutArgs):
        return _cut_plan(cfg, args, review_id, work)
    return _edge_plan(cfg, args, review_id, work)


def _chapters(p: Plan) -> list[tuple[int, str]]:
    return [(h.strip.row["id"], h.strip.row["content_digest"]) for h in p.hand]


def _blank_lines(outcomes: Sequence[Outcome]) -> list[str]:
    """Return a line per outcome keeping blank rows removed without the proposal (no miss)."""
    return [
        f"chapter {o.chapter}: keeps blank rows {', '.join(f'{a}:{b}' for a, b in o.blank)}, removed without it"
        " (blank rows only: no miss)"
        for o in outcomes
        if o.blank
    ]


def format_proposal(p: Plan, args: CutArgs | EdgeArgs, checked: Checked, sheets: Sequence[Path]) -> list[str]:
    """Return the proposal lines for `propose` and for a missed `apply_if_clean`."""
    missed = [o for o in checked.outcomes if o.misses]
    show_context = 1 <= len(missed) <= MISS_CONTEXT_MAX
    lines = list(p.lines)
    for o in checked.outcomes:
        text = "miss: " + "; ".join(o.misses) if o.misses else "taken" if o.taken else "no cut"
        lines.append(f"chapter {o.chapter}: {text}")
        if show_context and o.misses:
            lines.extend(o.miss_context)
        lines += _blank_lines([o])
    if show_context:
        if isinstance(args, EdgeArgs):
            lines.append(
                "  hint: --edge takes 1 version; draw --spans CHAPTER A:B (or head|tail), propose an explicit"
                " multi-version junk cut CH1:... CH2:..., and decide the candidate separately"
            )
        else:
            lines.append(
                "  hint: draw --spans CHAPTER A:B (or head|tail) on the missing chapter(s) and propose a multi-version"
                " cut"
            )
    lines += [
        f"also removes: chapter {o.chapter} rows " + ", ".join(f"{a}:{b}" for a, b in o.also)
        for o in checked.outcomes
        if o.also
    ]
    lines.append(checked.unchecked)
    lines += [f"sheet: {path}" for path in sheets]
    if missed:
        lines.append("no digest: a checked chapter's outcome is a miss; change the ranges or fix that first")
    else:
        lines.append(f"digest: {digest(p.args, p.inputs.state, _chapters(p))} (record it with --record DIGEST)")
    return lines


def credit_warnings(device: str, p: Plan, checked: Checked) -> list[str]:
    """Return a warning per credit run the proposed decision removes rows of, in the named or picked chapters.

    The rows it removes there (its cut, or a card side's unit and card; growth included) are read with the Korean
    recognizer (staff_credits.runs_over); other checked chapters are not read.
    """
    out: list[str] = []
    for h in p.hand:
        s = h.strip
        removed = _mine(checked.after[s.row["id"]], (*DRAWN, "match"))
        out += [
            f"warning: chapter {s.row['id']} rows {r.start}:{r.end} hold official staff credits ({', '.join(r.roles)}):"
            f" the cut removes them; official credits stay {CREDIT_UNLESS}"
            for r in staff_credits.runs_over(s.render, (s.layout.width, s.layout.height), removed, device)
        ]
    return out


def propose(cfg: config.Config, args: CutArgs | EdgeArgs, review_id: str | None) -> list[str]:
    """Propose a cut or a card side, writing only sheets; return the lines to print (a digest when no miss)."""
    with workspace(cfg) as work:
        p = _plan(cfg, args, review_id, work)
        dest = sheet_folder(cfg, review_id, work)
        checked = _check(cfg, p, work, dest)
        p = p._replace(lines=[*p.lines, *credit_warnings(cfg["junk"]["ocr_device"], p, checked)])
        sheets = [*_named_sheets(p, checked, dest), *checked.sheets]
    return format_proposal(p, args, checked, sheets)


def command_text(args: CutArgs | EdgeArgs) -> str:
    """Return the command an act records: junk cut with its arguments."""
    if isinstance(args, EdgeArgs):
        return f"junk cut --edge {args.candidate} {args.side}"
    ranges = [f"{n.chapter}:{n.start}:{n.end}" + (":keep" if n.kind == "keep" else "") for n in args.ranges]
    flags = [
        *(["--credit"] if args.credit else []),
        *(["--inside"] if args.inside else []),
        *(["--side", args.side] if args.side is not None else []),
    ]
    return " ".join(["junk cut", *ranges, *flags])


def _write_decision(conn: db.Connection, p: Plan, args: CutArgs | EdgeArgs, given: str, review_id: str | None) -> int:
    """Write `p.decision` in 1 transaction when key/candidate is free and the inputs digest still equals `given`."""
    with db.transaction(conn):
        if p.candidate is None:
            taken = store.active_on(conn, p.inputs.key, "cut", p.decision["key"])
            if taken is not None:
                raise workflow.Refused(_taken(conn, taken, [h.strip.row["id"] for h in p.hand]))
        else:
            _open_candidate(conn, p.candidate["id"], review_id)
        now = digest(p.args, state(conn, p.inputs.series), _chapters(p))
        if now != given:
            msg = (
                f"stale: the inputs digest is {now} now, not {given} (a decision, a watermark, a scan or a download"
                " changed since)"
            )
            raise workflow.Refused(msg)
        at = workflow.now(conn)
        act = store.new_act(conn, command_text(args), at)
        store.write(conn, [{**p.decision, "decided_at": at}], act)
    return act


def record(cfg: config.Config, conn: db.Connection, args: CutArgs | EdgeArgs, given: str, review_id: str | None) -> int:
    """Record a proposal in 1 act when its inputs digest is still `given`; return the act's id. Refused otherwise.

    The decision is built before the transaction; inside it the key span (a cut) or the candidate (a card side) is
    checked free, the digest is read again from the database, and the decision written.
    """
    with workspace(cfg) as work:
        p = _plan(cfg, args, review_id, work)
    return _write_decision(conn, p, args, given, review_id)


def apply_if_clean(
    cfg: config.Config, conn: db.Connection, args: CutArgs | EdgeArgs, review_id: str | None
) -> tuple[int | None, list[str]]:
    """Propose and immediately record in 1 call when 0 checked chapters miss, the kept check passes and no credit warns.

    Skips writing `also-*.png` sheets; when clean, skips `cut-*.png` sheets too and records after re-verifying the
    inputs digest in 1 transaction. When any chapter misses, writes the named chapters' sheets, prints miss context
    and `no digest`, and records nothing (returning act id None). When the decision removes official credit rows
    (credit_warnings), it records nothing either and prints the proposal with its warning and digest.
    """
    with workspace(cfg) as work:
        p = _plan(cfg, args, review_id, work)
        checked = _check(cfg, p, work, dest=None)
        missed = any(o.misses for o in checked.outcomes)
        warned = [] if missed else credit_warnings(cfg["junk"]["ocr_device"], p, checked)
        if missed or warned:
            p = p._replace(lines=[*p.lines, *warned])
            dest = sheet_folder(cfg, review_id, work)
            sheets = _named_sheets(p, checked, dest)
            return None, format_proposal(p, args, checked, sheets)
        expected = digest(p.args, p.inputs.state, _chapters(p))
        act = _write_decision(conn, p, args, expected, review_id)
    taken = sum(1 for o in checked.outcomes if o.taken)
    no_cut = len(checked.outcomes) - taken
    lines = [
        *p.lines,
        f"checked {len(checked.outcomes)} chapters: {taken} taken, {no_cut} no cut",
        *_blank_lines(checked.outcomes),
        checked.unchecked,
        f"junk act {act}: undo it with junk undo {act}",
    ]
    return act, lines
