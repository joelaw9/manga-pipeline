"""Stage junk (SPEC "Chapter stages", "State", "Bad downloads", "Junk decisions"): checks, then scan or decide.

First the put-aside check (the series' baseline, taken at validate, recorded what was handled), then the open-copy wait
and the library-copy check's part that no junk changes (SPEC "Library copies"), then a numbered notice title's
judgement (notices.py), then junk; the rest of the library-copy check runs once the junk is decided (_finished). A
chapter that names its published file (an adopted file's conversion, a better copy that took its file) skips the
put-aside check and the notice judgement: its file's pages are already published.

A chapter with no current scan is scanned (pages extracted to its scratch folder, measured, its units keyed, OCR on
every strip edge block and non-uniform join piece, every content page's logo measured) and stays ready (Ready), so
every ready junk chapter of a series is scanned before any is decided. A chapter with a current scan is decided from
it, its download extracted again (once per decide, removed when it ends) only when a chain or a cut decision is tried
or candidate images are written: done with its chapter edit, waiting on junk_decision with its candidates (their images
written first), or needs_human (a chain or cut decision that should apply and does not; a removal that would leave too
little; a candidate Claude was unsure of or past the review limit). Done keeps the scan and the watermark keys its
decide used on the chapter's edit row (SPEC "Junk decisions"). A strip chapter's rest-of-card bundle (W5,
strip_units.rest_members) is recorded with the candidates it waits on (junk_scan.bundles); a bundle whose members'
decisions differ gives the chapter a note at Done. A decide that ends the stage logs the units other series' agreement
removed or kept (agreed_units); a watermark an agreement removed is not remembered.
"""

import dataclasses
import json
import logging
import math
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from manga_pipeline import (
    archive,
    config,
    db,
    errors,
    handled,
    images,
    library_copy,
    notices,
    page_store,
    strip,
    volumes,
    workflow,
)
from manga_pipeline.convert import plan
from manga_pipeline.db import sql
from manga_pipeline.junk import (
    anchored,
    candidates,
    chapter_scan,
    groups,
    logo_units,
    marks,
    ml_features,
    ml_scorer,
    ocr,
    page_units,
    sheet_draw,
    store,
    strip_units,
)
from manga_pipeline.metadata import merge

log = logging.getLogger(__name__)


def read_scan(text: str) -> chapter_scan.Scan:
    """Return a chapter's stored scan (junk_scan.scan, JSON text). Unchecked."""
    return json.loads(text)


def _candidate_ids(text: str) -> list[int]:
    """Return the candidates a chapter waits on (junk_scan.candidates, JSON text): their ids. Unchecked."""
    return json.loads(text)


def run(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    """Run the renamed, put-aside, open-copy, library-copy and notice checks, then scan the chapter, or decide it.

    A chapter with no content digest fails before any check acts: the put-aside check and its scan need the digest.
    """
    if not chapter["content_digest"]:
        msg = f"chapter {chapter['id']} has no content digest: discovery sets it before junk"
        raise ValueError(msg)
    why = handled.renamed(ctx.cfg, ctx.conn, chapter)
    if why:
        return workflow.Dropped(why)
    series = db.one_row(ctx.conn, "SELECT * FROM series WHERE id = %s", (chapter["series_id"],))
    names_file = chapter["published_file_id"] is not None
    why = not names_file and handled.put_aside(ctx, chapter, chapter["content_digest"])
    if why:
        return workflow.Dropped(why)
    if library_copy.earlier_copy(ctx.conn, chapter):
        return workflow.Waiting("open_copy")
    outcome = library_copy.judge(ctx, chapter) or (None if names_file else notices.judge(ctx, chapter))
    if outcome:
        return outcome
    key = store.series_key(series)
    try:
        _sync_override_layout(ctx, series["id"], series["rules_key"])
    except volumes.VolumeError as e:
        return workflow.NeedsHuman(str(e))
    row = current_scan(ctx.conn, chapter, clip_sha=want_clip_sha(ctx.cfg))
    return scan(ctx, chapter, series, key) if row is None else decide(ctx, chapter, key, row)


def want_clip_sha(cfg: config.Config) -> str:
    """Return the configured ML bundle's CLIP sha256 (manifest-only), or '' when `junk.ml_model` is empty."""
    spec = ml_scorer.read_semantic_spec(cfg)
    return "" if spec is None else spec.clip_sha


def _clip_embedder(cfg: config.Config) -> ml_scorer.ClipEmbed | None:
    """Return the scan-time CLIP embedder for `cfg`, or None when `junk.ml_model` is empty.

    Loads the bundle upfront so a missing/corrupt bundle fails fast as `Unreachable("ml_model")` before extracting the
    download from the share.
    """
    if not cfg["junk"]["ml_model"].strip():
        return None
    sha = ml_scorer.clip_sha256(cfg)

    def embed(ims: Sequence[Image.Image]) -> list[str]:
        raw = ml_scorer.embed_rgbs(cfg, [fit_unit_rgb(im) for im in ims])
        return [ml_scorer.encode_embedding(b) for b in raw]

    return ml_scorer.ClipEmbed(sha, embed)


def current_scan(conn: db.Connection, chapter: db.Row, *, clip_sha: str = "") -> db.Row | None:
    """Return the chapter's junk_scan row when it is current (workflow.scanned_sql), else None.

    Current: same series, same content digest, holding logos (marks), for an unsplit page scan holding halved pairs
    (halves), edge OCR (edge_ocr) and edges chosen by real page (real_pages), for a stitched page scan with offered
    pages holding offers.content, for a strip scan holding short blocks (short), made under the series' layout, and
    matching `clip_sha` when non-empty.
    """
    current = workflow.scanned_sql(sql.Identifier("c"), clip_sha)
    query = sql.SQL("SELECT s.* FROM chapter c JOIN junk_scan s ON s.chapter_id = c.id WHERE c.id = %s AND {}")
    return conn.execute(query.format(current), (chapter["id"],)).fetchone()


# ---------------------------------------------------------------- pages on local disk


def _scratch(ctx: workflow.Context, chapter: db.Row) -> Path:
    return config.abs_path(ctx.cfg["paths"]["scratch"]) / workflow.claim_name(chapter) / "junk"


class Pages:
    """A download's pages for 1 decide: extracted into the claim's scratch folder on first use, at most once.

    The caller removes the claim's folder when the decide ends. render(a, b) draws strip rows [a, b) over the content
    pages as the scan laid them (the matcher's pixels, SPEC "Junk decisions": chains and cuts).
    """

    def __init__(
        self,
        cfg: config.Config,
        chapter: db.Row,
        known: Callable[[], Mapping[int, images.KnownPage]],
        work: Path,
    ) -> None:
        """Hold the chapter whose download is extracted into `work` on first use; known: its page rows' loader."""
        self._cfg, self._chapter, self._known, self._work = cfg, chapter, known, work
        self._files: tuple[list[Path], list[str], list[strip.Size]] | None = None
        self._render: Callable[[int, int], Image.Image] | None = None

    def files(self) -> tuple[list[Path], list[str], list[strip.Size]]:
        """Return the extracted pages' (paths, names, sizes), in archive order, extracting them the first time."""
        if self._files is None:
            paths, names, sizes, _ = extract(
                config.to_local(self._cfg, self._chapter["download_path"]), self._known(), self._work
            )
            self._files = (paths, names, sizes)
        return self._files

    def render(self, start: int, end: int) -> Image.Image:
        """Return the image of strip rows [start, end) over the download's content pages."""
        if self._render is None:
            self._render = chapter_scan.renderer(chapter_scan.Extracted(*self.files()))
        return self._render(start, end)


def extract(
    cbz: Path, known: Mapping[int, images.KnownPage], work: Path
) -> tuple[list[Path], list[str], list[strip.Size], list[images.MeasuredPage]]:
    """Write a CBZ's pages to `work` in archive order; return (paths, names, sizes, measurements).

    known: its page rows (page_store.load), so a page is measured only for what they lack.
    """
    members = archive.pages(cbz)
    measured = images.measure_pages(cbz, known, members=members)
    return write_pages(members, measured, work)


def write_pages(
    pages: Sequence[tuple[str, bytes]], measured: list[images.MeasuredPage], work: Path
) -> tuple[list[Path], list[str], list[strip.Size], list[images.MeasuredPage]]:
    """Write pages read from a CBZ (archive.pages) to `work`, emptied first; return extract's 4 lists."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    paths: list[Path]
    names: list[str]
    paths, names = [], []
    for i, (name, data) in enumerate(pages):
        path = work / f"{i:04d}{Path(name).suffix.lower()}"
        path.write_bytes(data)
        paths.append(path)
        names.append(name)
    sizes = [(m["width"], m["height"]) for m in measured]
    return paths, names, sizes, measured


def _sync_override_layout(ctx: workflow.Context, series_id: int, rules_key: str | None) -> str | None:
    """Apply `<rules_key>.yaml`'s `layout` override if set, calling workflow.layout_changed when it differs."""
    if not rules_key:
        return None
    wanted = volumes.override_layout(config.abs_path(ctx.cfg["paths"]["naming_overrides"]), rules_key)
    if not wanted:
        return None
    now = ctx.conn.execute("SELECT layout, origin FROM series_conversion WHERE series_id = %s", (series_id,)).fetchone()
    if now is not None and (now["layout"], now["origin"]) == (wanted, "override"):
        return wanted  # already applied: no write lock
    with db.transaction(ctx.conn):
        before = ctx.conn.execute("SELECT layout FROM series_conversion WHERE series_id = %s", (series_id,)).fetchone()
        if before is not None and before[0] != wanted:
            workflow.layout_changed(ctx.conn, series_id)
        ctx.conn.execute(
            """INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, %s, 'override')
            ON CONFLICT (series_id) DO UPDATE SET layout = excluded.layout, origin = excluded.origin
            WHERE series_conversion.layout <> excluded.layout OR series_conversion.origin <> excluded.origin""",
            (series_id, wanted),
        )
    return wanted


def _layout(ctx: workflow.Context, chapter: db.Row, series: db.Row, content_paths: list[Path]) -> str:
    """Return the series' layout (SPEC "State").

    Its override file's `layout`, stored as the series' layout; else the stored one; else measured, for a new series
    over up to strip.SAMPLE_CHAPTERS of its chapters (this one among them), for any other over this chapter.
    OverrideError for a malformed override file. An override that changes a stored layout rescans the series' open
    downloads (workflow.layout_changed).
    """
    wanted = _sync_override_layout(ctx, series["id"], series["rules_key"])
    if wanted:
        return wanted
    stored = ctx.conn.execute("SELECT layout FROM series_conversion WHERE series_id = %s", (series["id"],)).fetchone()
    if stored is not None:
        return stored[0]
    chapters = [content_paths]
    if series["origin"] == "new":
        chapters += _sample(ctx, chapter, series)
    return strip.ensure_series_layout(ctx.conn, series["id"], chapters, merge.stored_genres(ctx.conn, series["id"]))


def _sample(ctx: workflow.Context, chapter: db.Row, series: db.Row) -> list[list[Path]]:
    """Return the content pages of up to SAMPLE_CHAPTERS - 1 more of a new series' chapters past validate.

    The chapters are spread out by id (first, last, then evenly between: first, middle and last for 3), this chapter
    counting as 1 of them, each extracted to the claim's scratch folder; only chapters whose download this machine
    can use and that still exist (the claim query's count, SPEC "State").
    """
    rows = ctx.conn.execute(
        """SELECT id, download_path FROM chapter
        WHERE series_id = %s AND kind = 'download' AND status <> 'done' AND stage NOT IN ('discover', 'validate')
        ORDER BY id""",
        (series["id"],),
    ).fetchall()
    usable = [
        r
        for r in rows
        if r["download_path"]
        and not workflow.unusable_here(r["download_path"])
        and (r["id"] == chapter["id"] or errors.exists(config.to_local(ctx.cfg, r["download_path"])))
    ]
    n, last = len(usable), strip.SAMPLE_CHAPTERS - 1
    spread = [0, n - 1, *(k * n // last for k in range(1, last))]
    picked = list(dict.fromkeys(usable[i]["id"] for i in spread)) if usable else []
    others = [i for i in picked if i != chapter["id"]][: strip.SAMPLE_CHAPTERS - 1]  # this chapter is always measured
    out: list[list[Path]] = []
    for r in usable:
        if r["id"] not in others:
            continue
        work = _scratch(ctx, chapter).parent / "sample" / str(r["id"])
        work.mkdir(parents=True, exist_ok=True)
        pages = archive.pages(config.to_local(ctx.cfg, r["download_path"]))
        content = strip.content_indexes([name for name, _ in pages])
        paths: list[Path] = []
        for i in content:
            name, data = pages[i]
            path = work / f"{i:04d}{Path(name).suffix.lower()}"
            path.write_bytes(data)
            paths.append(path)
        out.append(paths)
    return out


def _aspects(ctx: workflow.Context, series: db.Row, sizes: Sequence[strip.Size]) -> list[float]:
    """Return the series' page aspect candidates, computed again from every live chapter (SPEC "State", Layout).

    A record's stored candidates stand (aspect_origin record). Else those of the measured pages of the series' live
    chapters (workflow.live_page_sizes) replace the stored ones when the 2 differ to 2 decimals; with no page-like page
    among them, the stored ones stand, else this chapter's are taken.
    """
    aspects, stored = chapter_scan.page_aspects(ctx.conn, series["id"], sizes)
    row = db.one_row(ctx.conn, "SELECT aspect_origin FROM series_conversion WHERE series_id = %s", (series["id"],))
    whole = None
    if not (stored and row["aspect_origin"] == "record"):
        whole = strip.page_aspect([workflow.live_page_sizes(ctx.conn, series["id"])])
    if whole is not None and not (stored and strip.same_aspects(aspects, whole)):
        aspects, stored = whole, False
    if aspects and not stored:
        with db.transaction(ctx.conn):
            ctx.conn.execute(
                """UPDATE series_conversion SET page_aspect = %s, aspect_origin = 'computed'
                WHERE series_id = %s AND aspect_origin IS DISTINCT FROM 'record'""",
                (json.dumps(aspects), series["id"]),
            )
    return aspects


# ---------------------------------------------------------------- scan


def scan(ctx: workflow.Context, chapter: db.Row, series: db.Row, key: str) -> workflow.OUTCOMES:
    """Scan the chapter's pages by the series' layout and record the scan; the chapter stays ready (Ready).

    The pages are extracted to the claim's scratch folder, removed afterwards. A malformed override file, OCR
    text holding a NUL character, or a page a person offered (`junk offer`, offers) that the scan cannot make a unit
    (chapter_scan.offer_problems) or that a keep decision decides (_kept_offers) is needs_human.
    """
    offered = offers(ctx.conn, chapter)
    want = chapter_scan.wanted(store.Decisions(ctx.conn, key))
    embed = _clip_embedder(ctx.cfg)
    work = _scratch(ctx, chapter)
    try:
        cbz = config.to_local(ctx.cfg, chapter["download_path"])
        paths, names, sizes, measured = extract(cbz, page_store.load(ctx.conn, chapter["id"]), work)
        content = strip.content_indexes(names)
        try:
            layout = _layout(ctx, chapter, series, [paths[i] for i in content])
        except volumes.VolumeError as e:
            return workflow.NeedsHuman(str(e))
        pages = chapter_scan.Extracted(paths, names, sizes)
        sc: chapter_scan.Scan
        if layout == "strip":
            junk = ctx.cfg["junk"]
            sc = chapter_scan.scan_strip(pages, junk["ocr_device"], junk["ocr_workers"], want=want, embed=embed)
            nul = _nul_rows(sc)
            if nul:  # PostgreSQL's jsonb cannot hold it: storing the scan would fail every claim query
                rows = ", ".join(f"{s}-{e}" for s, e in nul)
                return workflow.NeedsHuman(f"OCR text of strip rows {rows} holds a NUL character: it cannot be stored")
        else:
            junk = ctx.cfg["junk"]
            uniform = [m["junk_signature"] is None for m in measured]

            def read_ocr(ims: Sequence[Image.Image]) -> list[str]:
                return ocr.texts(ims, junk["ocr_device"], junk["ocr_workers"])

            page_sc = chapter_scan.scan_pages(
                pages,
                uniform,
                _aspects(ctx, series, sizes),
                want,
                chapter_scan.PageScanOptions(
                    page_units.PageOffers(offered.pages, offered.bands),
                    read_ocr,
                    embed,
                ),
            )
            nul_bands = _nul_bands(page_sc)
            if nul_bands:  # PostgreSQL's jsonb cannot hold it: storing the scan would fail every claim query
                bands = ", ".join(f"page {p} {where}" for p, where in nul_bands)
                return workflow.NeedsHuman(f"OCR text of band {bands} holds a NUL character: it cannot be stored")
            nul_edges = _nul_edge_pages(page_sc)
            if nul_edges:
                edge_pages = ", ".join(nul_edges)
                return workflow.NeedsHuman(
                    f"OCR text of edge page {edge_pages} holds a NUL character: it cannot be stored"
                )
            sc = page_sc
    finally:
        shutil.rmtree(work.parent, ignore_errors=True)  # the claim's folder: nothing of it is kept
    problems = [
        *chapter_scan.offer_problems(sc, names, offered.pages, offered.bands),
        *_kept_offers(ctx.conn, sc, key, offered.pages),
    ]
    if problems:
        return workflow.NeedsHuman(
            f"junk offer cannot apply: {'; '.join(problems)} -> junk offer {chapter['id']} PAGE --withdraw, then retry"
        )
    at = db.now(ctx.conn)
    seen = candidates.seen_rows(key, chapter["identity"], chapter_scan.seen_units(sc), at)

    def record(conn: db.Connection) -> None:
        conn.execute(
            """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (chapter_id) DO UPDATE SET series_id = excluded.series_id,
                content_digest = excluded.content_digest, scan = excluded.scan, scanned_at = excluded.scanned_at,
                candidates = '[]', bundles = '[]'""",
            (chapter["id"], chapter["series_id"], chapter["content_digest"], json.dumps(sc), at),
        )
        conn.execute(  # a new scan: its first decide records the refill anew
            """UPDATE chapter SET junk_decided_at = NULL, junk_candidates = NULL, junk_new_series = NULL
            WHERE id = %s""",
            (chapter["id"],),
        )
        candidates.write_seen(conn, seen)

    return workflow.Ready(record=record)


def _kept_offers(conn: db.Connection, sc: chapter_scan.Scan, key: str, offered: Sequence[int]) -> list[str]:
    """Return "page N: kept: why (...)" for each offered page whose signature a keep decision decides.

    An offer made before validate is not checked by `junk offer`: kept, the page would pass junk silently.
    """
    if not offered or sc["layout"] != "pages":
        return []
    decisions = store.Decisions(conn, key)
    out: list[str] = []
    for u in page_units.scan_edges(sc):
        if u["page"] in offered and u["sig"] is not None:
            row = decisions.decide("page", store.parse_key("page", u["sig"]))
            if row is not None and row["verdict"] == "keep":
                out.append(f"page {u['page']}: kept: {store.covered_text(row, key)}")
    return out


class Offers(NamedTuple):
    """A chapter's offers for its content digest.

    The pages a person offered (`junk offer`), in order, and the bands `junk cut --band` cut, by page.
    """

    pages: list[int]
    bands: dict[int, page_units.BandOffer]


def offers(conn: db.Connection, chapter: db.Row) -> Offers:
    """Return the chapter's offers (junk_offer rows) for its content digest."""
    rows = conn.execute(
        """SELECT page, band_where, band_at FROM junk_offer WHERE chapter_id = %s AND content_digest = %s
        ORDER BY page""",
        (chapter["id"], chapter["content_digest"]),
    ).fetchall()
    return Offers(
        [r["page"] for r in rows if r["band_where"] is None],
        {r["page"]: page_units.BandOffer(r["band_where"], r["band_at"]) for r in rows if r["band_where"] is not None},
    )


def _nul_rows(sc: strip_units.StripScan) -> list[tuple[int, int]]:
    """Return [(start, end)] of the strip units whose OCR text holds a NUL.

    Those are the edge blocks and their join pieces, the only units OCR reads.
    """
    units = [u for b in sc["blocks"] for u in (b, *b["joins"])]
    return [(u["start"], u["end"]) for u in units if "\x00" in u.get("text", "")]


def _nul_bands(sc: page_units.PageScan | page_units.SplitScan) -> list[tuple[str, str]]:
    """Return [(page, edge)] of the page bands whose OCR text holds a NUL."""
    return [
        (page, b["where"])
        for page, listed in page_units.scan_bands(sc).items()
        for b in listed
        if (meta := b.get("meta")) is not None and "\x00" in meta["ocr_text"]
    ]


def _nul_edge_pages(sc: page_units.PageScan | page_units.SplitScan) -> list[str]:
    """Return sorted page numbers of the edge/reserve pages whose `edge_ocr` text holds a NUL."""
    if sc["split"] is True:
        return []
    pages = sorted({int(key.split(":", 1)[0]) for key, txt in sc.get("edge_ocr", {}).items() if "\x00" in txt})
    return [str(p) for p in pages]


# ---------------------------------------------------------------- decide


def _refill(conn: db.Connection, chapter: db.Row, key: str, waited_on: int) -> None:
    """Record the junk refill with the outcome of the first decide after a scan (SPEC "Junk decisions", review).

    Its time, the candidates it waited on and whether the series had no decision of its own then. A later decide of
    that scan keeps it.
    """
    conn.execute(
        sql.SQL("""UPDATE chapter SET junk_decided_at = %s, junk_candidates = %s,
            junk_new_series = NOT EXISTS (SELECT 1 FROM junk_decision WHERE series_key = %s AND {active})
        WHERE id = %s AND junk_candidates IS NULL""").format(active=store.ACTIVE),
        (db.now(conn), waited_on, key, chapter["id"]),
    )


def _remember(conn: db.Connection, watermarks: Iterable[tuple[str, str]]) -> None:
    """With the outcome: the series' later chapters know these bands as watermarks."""
    db.executemany(
        conn, "INSERT INTO junk_watermark (series_key, key) VALUES (%s, %s) ON CONFLICT DO NOTHING", watermarks
    )


class Kept(NamedTuple):
    """What Done keeps on the chapter's edit row (SPEC "Junk decisions"): its scan and the series' watermark keys.

    scan: the junk_scan row's text; watermarks: the series' known watermark keys the decide was given (Done adds those
    the decide found: the keys as Done leaves them).
    """

    scan: str
    watermarks: list[str]


def _copy_closed(
    chapter: db.Row, key: str, applied: chapter_scan.Applied, copy: workflow.Dropped | workflow.NeedsHuman
) -> workflow.Dropped | workflow.NeedsHuman:
    """Return the library copy check's outcome of a chapter that offers no candidate (library_copy.after_junk).

    A duplicate dropped, or held needs_human for 2 published files, a volume that cannot be read, another chapter or a
    better copy of a busy file: no edit kept.
    """
    watermarks = [(key, k) for k in applied.watermarks]

    def closed(conn: db.Connection) -> None:
        _remember(conn, watermarks)
        _refill(conn, chapter, key, 0)  # no candidate: the copy check decides it
        if copy.record:
            copy.record(conn)

    return dataclasses.replace(copy, record=closed)


def _done(
    chapter: db.Row,
    key: str,
    applied: chapter_scan.Applied,
    members: list[strip_units.RestPiece],
    kept: Kept,
) -> workflow.Done:
    """Return Done with the chapter's edit and its kept scan with the time; its junk_scan row goes.

    Its rest-of-card note (rest_note) takes the place of an earlier one.
    """
    edit, watermarks = applied.edit, [(key, k) for k in applied.watermarks]
    left = sorted({*kept.watermarks, *applied.watermarks})  # junk late: no key of its own is learned since

    def done(conn: db.Connection) -> None:
        _remember(conn, watermarks)
        _refill(conn, chapter, key, 0)
        conn.execute(
            """INSERT INTO chapter_edit (chapter_id, edit, scan, scan_watermarks, scan_at) VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (chapter_id) DO UPDATE SET edit = excluded.edit, scan = excluded.scan,
                scan_watermarks = excluded.scan_watermarks, scan_at = excluded.scan_at""",
            (chapter["id"], json.dumps(edit), kept.scan, json.dumps(left), db.now(conn)),
        )
        conn.execute("DELETE FROM junk_scan WHERE chapter_id = %s", (chapter["id"],))
        text = db.one_row(conn, "SELECT notes FROM chapter WHERE id = %s", (chapter["id"],))[0]
        before = workflow.read_notes(text or "[]")
        notes = [
            *(n for n in with_rest_note(before, rest_note(members)) if not n.startswith(chapter_scan.BADGE_NOTE)),
            *chapter_scan.badge_notes(applied.hits, applied.skipped),
        ]
        if notes != before:
            conn.execute(
                "UPDATE chapter SET notes = %s WHERE id = %s", (json.dumps(notes) if notes else None, chapter["id"])
            )

    return workflow.Done(record=done)


def _with_take(done: workflow.Done, take: library_copy.Take | None) -> workflow.Done:
    """Wrap Done.record so a better copy's take commits in the same transaction."""
    if take is None:
        return done
    base = done.record

    def record(conn: db.Connection) -> None:
        take.record(conn)
        if base is not None:
            base(conn)

    return dataclasses.replace(done, record=record)


MIXED_NOTE = "rest of card mixed:"  # a chapter note's start: its bundle's members' decisions differ
BAR_W, BAR_LANE = 6, 14  # px: the red bar beside a strip unit's rows in its context image, and its lane
BOX_W = 4  # px: the red box round a page unit (its page, or a band) in its context image
PAGE_CONTEXT_H, PAGE_GAP = 800, 8  # px: a page unit's context pages' height (at most) and the gap between them


def rest_note(members: Sequence[strip_units.RestPiece]) -> str | None:
    """Return a chapter's rest-of-card note naming its bundle's members' rows, when every one is decided, not alike.

    None for no bundle, an undecided member, or members all junk or all kept.
    """
    verdicts = {m["verdict"] for m in members}
    if not members or None in verdicts or len(verdicts) == 1:
        return None
    return f"{MIXED_NOTE} rows " + ", ".join(f"{m['start']}-{m['end']}" for m in members)


def with_rest_note(notes: Sequence[str], note: str | None) -> list[str]:
    """Return a chapter's notes with its earlier rest-of-card note replaced by note (None: removed)."""
    return [*(n for n in notes if not n.startswith(MIXED_NOTE)), *([note] if note else [])]


def decide(ctx: workflow.Context, chapter: db.Row, key: str, row: db.Row) -> workflow.OUTCOMES:
    """Decide the chapter from its current scan; its download is extracted only when pixels are needed (Pages).

    The claim's scratch folder is removed when the decide ends.
    """
    pages = Pages(ctx.cfg, chapter, lambda: page_store.load(ctx.conn, chapter["id"]), _scratch(ctx, chapter))
    try:
        return _decided(ctx, chapter, key, row, pages)
    finally:
        shutil.rmtree(_scratch(ctx, chapter).parent, ignore_errors=True)  # the claim's folder: nothing of it is kept


def _decided(ctx: workflow.Context, chapter: db.Row, key: str, row: db.Row, pages: Pages) -> workflow.OUTCOMES:
    """Decide the chapter from its current scan (decide).

    Done with its chapter edit when no candidate is left (or the library copy check's outcome, when it has one);
    waiting on junk_decision with its candidates (their images written first); or needs_human (a chain or cut decision
    that should apply and does not; a removal that would leave too little; a candidate Claude was unsure of or past
    the review limit). A strip's chains and cut decisions read its pixels through `pages`.
    """
    sc = read_scan(row["scan"])
    decisions = store.Decisions(ctx.conn, key)
    semantic = ml_scorer.make_semantic_lookup(ctx.cfg, ctx.conn, key)
    inputs = decide_inputs(ctx.conn, decisions, semantic=semantic)
    memo = inputs.memo
    render = pages.render if sc["layout"] == "strip" else None
    v = verdict(ctx.conn, ctx.cfg, sc, inputs, render)
    cached_drawn: dict[int, Drawn] = {}
    if ctx.cfg["junk"]["ml_model"].strip() and not v.applied.problem and not v.held and v.picks:
        v, inputs, cached_drawn = ml_gate(MlContext(ctx, chapter, key, sc, pages), v, inputs)
        memo = inputs.memo
    applied, members, picks, rows, held = v.applied, v.members, v.picks, v.rows, v.held
    watermarks = [(key, k) for k in applied.watermarks]
    if applied.problem:
        _log_agreed(chapter, agreed_units(sc, applied, memo))

        def too_much(conn: db.Connection) -> None:
            _refill(conn, chapter, key, 0)  # no candidate: the edit itself needs a person

        return workflow.NeedsHuman(applied.problem, record=too_much)
    if not picks:
        _log_agreed(chapter, agreed_units(sc, applied, memo))
        copy = library_copy.after_junk(ctx, chapter, applied.edit)
        if isinstance(copy, (workflow.Dropped, workflow.NeedsHuman)):
            return _copy_closed(chapter, key, applied, copy)
        done = _done(chapter, key, applied, members, Kept(row["scan"], inputs.watermarks))
        return _with_take(done, copy)
    limit = ctx.cfg["junk"]["review_limit"]
    if held:
        # the chapter keeps the candidates it waits on open, so junk decide can name them
        found = [None if r is None else int(r["id"]) for r in rows]
        bundle = bundle_record(picks, found, members)

        def hold(conn: db.Connection) -> None:
            _remember(conn, watermarks)
            _record_candidates(conn, chapter, [i for i in found if i is not None], bundle)
            _refill(conn, chapter, key, len(picks))

        _log_agreed(chapter, agreed_units(sc, applied, memo))
        return workflow.NeedsHuman(held_reason(held, limit, bundle), record=hold)
    new = [p for p, r in zip(picks, rows, strict=True) if r is None]
    if new:
        to_draw = [p for p in new if id(p) not in cached_drawn]
        drawn_list = list(draw_candidates(ctx.conn, key, to_draw, pages, applied.edit["strip_removed"]))
        _ocr_drawn_pieces(ctx.cfg, drawn_list)
        drawn_new = {id(d.pick): d for d in drawn_list}
        rendered = {**cached_drawn, **drawn_new}
        write_images(ctx, chapter, key, [rendered[id(p)] for p in new])
    at = db.now(ctx.conn)

    def wait(conn: db.Connection) -> None:
        _remember(conn, watermarks)
        ids = candidates.join(conn, key, picks, at)
        _record_candidates(conn, chapter, ids, bundle_record(picks, ids, members))
        _refill(conn, chapter, key, len(picks))

    return workflow.Waiting("junk_decision", {"candidates": len(picks)}, record=wait)


type Memo = dict[tuple[str, str], db.Row | None]  # a decide's lookups: (unit kind, key text) -> the deciding row


class DecideInputs(NamedTuple):
    """A decide's inputs but its scan: the decision lookup, its memo, the known watermark keys, the cut decisions.

    The lookup is over the series' decisions, each answer kept in memo; the watermark keys sorted; the cut decisions as
    store.Decisions.cuts gives them.
    """

    decide_unit: store.DecideUnit
    memo: Memo
    watermarks: list[str]
    cuts: list[db.Row]
    decisions: store.Decisions
    semantic: tuple[str, ml_scorer.SemanticLookup] | None = None


def decide_inputs(
    conn: db.Connection,
    decisions: store.Decisions,
    *,
    semantic: tuple[str, ml_scorer.SemanticLookup] | None = None,
) -> DecideInputs:
    """Return a decide's inputs over a series' decisions, read now (its watermark keys)."""
    memo: Memo = {}

    def decide_unit(kind: str, text: str) -> db.Row | None:
        if (kind, text) not in memo:
            memo[kind, text] = decisions.decide(kind, store.parse_key(kind, text))
        return memo[kind, text]

    known = conn.execute(
        "SELECT key FROM junk_watermark WHERE series_key = %s ORDER BY key", (decisions.series_key,)
    ).fetchall()
    return DecideInputs(decide_unit, memo, [r["key"] for r in known], decisions.cuts(), decisions, semantic)


class Verdict(NamedTuple):
    """What a decide makes of a chapter's stored scan, before any write (verdict).

    applied: the decisions applied (its watermarks those the chapter's own removals found, own_watermarks); members:
    the rest-of-card bundle members (strip_units.rest_members); picks: the candidates it would wait on (none when the
    edit is refused); rows: each pick's open candidate row, or None (a new candidate); held: the rows Claude was unsure
    of or that are stuck (candidates.stuck), which hold the chapter for a person.
    """

    applied: chapter_scan.Applied
    members: list[strip_units.RestPiece]
    picks: list[candidates.Candidate]
    rows: list[db.Row | None]
    held: list[db.Row]


def verdict(
    conn: db.Connection,
    cfg: config.Config,
    sc: chapter_scan.Scan,
    inputs: DecideInputs,
    render: Callable[[int, int], Image.Image] | None,
) -> Verdict:
    """Return what the decide makes of a stored scan with these inputs; reads, writes nothing (the stage's held rule).

    A refused edit (applied.problem) has no picks. render: a strip's pixels (Pages.render), None for pages.
    """
    decisions = inputs.decisions
    words = ocr.word_lists(cfg["junk"])
    opts = chapter_scan.ApplyOptions(inputs.watermarks, inputs.cuts, render, words)
    applied = chapter_scan.apply(sc, inputs.decide_unit, opts)
    applied = applied._replace(
        watermarks=own_watermarks(applied.watermarks, applied.edit["strip_removed"], inputs.memo)
    )
    members = strip_units.rest_members(applied.rest, lambda sig: decisions.judged_keep(images.sig_from_str(sig)))
    if applied.problem:
        return Verdict(applied, members, [], [], [])
    lookup = inputs.semantic[1] if inputs.semantic is not None and sc.get("clip_sha") == inputs.semantic[0] else None
    picks = candidates.select(conn, decisions.series_key, applied.undecided, words, semantic=lookup)
    limit = cfg["junk"]["review_limit"]
    rows = [candidates.find(conn, decisions, p["kind"], p["key"]) for p in picks]
    held = [r for r in rows if r is not None and (r["verdict"] == "unsure" or candidates.stuck(r, limit))]
    return Verdict(applied, members, picks, rows, held)


class MlContext(NamedTuple):
    """The chapter the ML gate runs on: the run's context, the chapter row, its series key, scan and pages."""

    ctx: workflow.Context
    chapter: db.Row
    key: str
    sc: chapter_scan.Scan
    pages: Pages


def ml_eligible(
    sc: chapter_scan.Scan,
    p: candidates.Candidate,
    r: db.Row | None,
) -> bool:
    """Whether candidate `p` is eligible for local ML scoring.

    Recurring units and bundled `piece`s are scored (eligible for Auto-JUNK), while Auto-KEEP enforces the
    `RECUR_CHAPTERS` safety valve and all-or-nothing bundle suppression in `ml_keep_outcomes`.
    """
    if r is not None or p.get("offered"):
        return False
    if p["kind"] != "block":
        # a page of a joined pair may hold story above a promo: Claude cuts it (SPEC "Junk decisions", ML gate)
        return "partner" not in p["unit"] and ml_features.scorable(p["kind"], None, rest=False)
    unit = p["unit"]
    if sc["layout"] != "strip" or "start" not in unit or "end" not in unit:
        return False
    if unit.get("short") or not ml_features.scorable("block", unit["end"] - unit["start"], rest=bool(unit.get("rest"))):
        return False
    by_rows = {(b["start"], b["end"]): b for b in sc["blocks"]}
    edge = by_rows.get((unit["start"], unit["end"]))
    return edge is not None and not edge["joins"]


def fit_unit_rgb(im: Image.Image) -> NDArray[np.uint8]:
    """Return the unit as `candidates.write_images` stores it (`decided/unit.png`), as RGB: features match training."""
    return np.asarray(candidates.fit(im).convert("RGB"), dtype=np.uint8)


def _ml_score_picks(
    ml: MlContext,
    v: Verdict,
    cached: dict[int, "Drawn"],
) -> tuple[list[tuple["Drawn", ml_scorer.Score]], dict[int, "Drawn"]]:
    elig = [p for p, r in zip(v.picks, v.rows, strict=True) if ml_eligible(ml.sc, p, r)]
    if not elig:
        return [], cached
    to_draw = [p for p in elig if id(p) not in cached]
    drawn_list = list(draw_candidates(ml.ctx.conn, ml.key, to_draw, ml.pages, v.applied.edit["strip_removed"]))
    _ocr_drawn_pieces(ml.ctx.cfg, drawn_list)
    drawn_new = {id(d.pick): d for d in drawn_list}
    rendered = {**cached, **drawn_new}
    bank = store.embeddings(ml.ctx.conn, ml_scorer.clip_sha256(ml.ctx.cfg))
    idx = store.index(ml.ctx.conn)
    words = ocr.word_lists(ml.ctx.cfg["junk"])
    scored: list[tuple[Drawn, ml_scorer.Score]] = []
    for p in elig:
        d = rendered[id(p)]
        inp = ml_scorer.ScoreInput(
            kind=p["kind"],
            key=p["key"],
            series_key=ml.key,
            rgb=fit_unit_rgb(d.unit),
            where=str(d.position.get("where", "")),
            is_joined=False,
            text=p["unit"].get("text", ""),
            **drawn_context(d),
        )
        scored.append((d, ml_scorer.score(ml.ctx.cfg, bank, idx, words, inp)))
    return scored, rendered


def _bundle_spans(v: Verdict) -> set[tuple[int, int]]:
    return {(m["start"], m["end"]) for m in v.members} if len(v.members) > 1 else set()


def _piece_span(p: candidates.Candidate) -> tuple[int, int] | None:
    if p["kind"] != "piece":
        return None
    u = p["unit"]
    if "start" not in u or "end" not in u:
        return None
    return (u["start"], u["end"])


def _ml_record_junk(ml: MlContext, hits: Sequence["Drawn"], bundle_spans: set[tuple[int, int]]) -> set[tuple[str, str]]:
    """Write hits as `ml` junk decisions under 1 act; return the (kind, key)s written (a key already decided is not)."""
    unique: list[Drawn] = []
    bundled_keys: set[tuple[str, str]] = set()
    seen_keys: set[tuple[str, str]] = set()
    for d in hits:
        pair = (d.pick["kind"], d.pick["key"])
        if _piece_span(d.pick) in bundle_spans:
            bundled_keys.add(pair)
        if pair not in seen_keys:
            seen_keys.add(pair)
            unique.append(d)
    write_images(ml.ctx, ml.chapter, ml.key, unique)
    model_id = ml.ctx.cfg["junk"]["ml_model"].strip()
    at = db.now(ml.ctx.conn)
    with db.transaction(ml.ctx.conn):
        workflow.holds_claim(ml.ctx, ml.chapter)
        rows: list[store.Decision] = [
            {
                "series_key": ml.key,
                "kind": d.pick["kind"],
                "key": d.pick["key"],
                "verdict": "junk",
                "decider": store.ML,
                "decided_at": at,
                "source": model_id,
                "images": d.pick.get("folder"),
                "bundle": (d.pick["kind"], d.pick["key"]) in bundled_keys,
            }
            for d in unique
            if store.active_on(ml.ctx.conn, ml.key, d.pick["kind"], d.pick["key"]) is None
            and not store.ml_retired_matching(ml.ctx.conn, ml.key, d.pick["kind"], d.pick["key"])
        ]
        if not rows:
            return set()
        act = store.new_act(ml.ctx.conn, f"ml auto-junk {model_id} chapter {ml.chapter['id']}", at)
        store.write(ml.ctx.conn, rows, act)
    log.info("junk ml:auto-junk: chapter %s act %d (%d unit(s))", ml.chapter["id"], act, len(rows))
    return {(r["kind"], r["key"]) for r in rows}


type MlOutcome = Literal["acted", "audit", "shadow", "held"]  # a prediction's outcome (junk_ml_prediction.outcome)


def ml_keep_outcomes(
    ml: MlContext,
    v: Verdict,
    scored: Sequence[tuple["Drawn", ml_scorer.Score]],
) -> dict[int, MlOutcome]:
    """Return the outcome of each keep-scored pick, by `id(pick)`: `acted` ones Auto-KEEP suppresses.

    Auto-KEEP suppresses a keep that recurs in fewer than `RECUR_CHAPTERS` chapters (and is not marked recurring), a
    bundled piece only when every member of its bundle is new and would be suppressed. Of the would-be suppressed, the
    audit sample (`ml_scorer.audited`) stays a candidate (`audit`), and so does the rest of a bundle holding an audited
    member (`held`); every other keep is `held`.
    """
    bundle_spans = _bundle_spans(v)
    seen_cache: candidates.SeenCache = {}
    keeps = [(d.pick, s) for d, s in scored if s.verdict == "keep"]
    would: list[tuple[candidates.Candidate, ml_scorer.Score]] = []
    for p, s in keeps:
        if p.get("recurring") or p.get("own_semantic"):
            continue
        n_ch = candidates.chapters_showing(ml.ctx.conn, ml.key, seen_kind(p["kind"]), p["key"], cache=seen_cache)
        if n_ch < candidates.RECUR_CHAPTERS:
            would.append((p, s))
    if bundle_spans:
        bundle_picks = [(p, r) for p, r in zip(v.picks, v.rows, strict=True) if _piece_span(p) in bundle_spans]
        would_ids = {id(p) for p, _ in would}
        covered_spans = {
            span for p, r in bundle_picks if r is None and id(p) in would_ids and (span := _piece_span(p)) is not None
        }
        bundle_ok = covered_spans == bundle_spans and all(r is None and id(p) in would_ids for p, r in bundle_picks)
        if not bundle_ok:
            would = [(p, s) for p, s in would if _piece_span(p) not in bundle_spans]
    audit = {id(p) for p, _ in would if ml_scorer.audited(ml.key, p["kind"], p["key"], "keep")}
    bundle_audited = any(_piece_span(p) in bundle_spans for p, _ in would if id(p) in audit)
    out: dict[int, MlOutcome] = {id(p): "held" for p, _ in keeps}
    for p, s in would:
        if id(p) in audit:
            out[id(p)] = "audit"
            _log_ml("audit-keep", ml, p, s)
        elif not (bundle_audited and _piece_span(p) in bundle_spans):
            out[id(p)] = "acted"
            log.info(
                "junk ml:auto-keep: chapter %s %s %s suppressed (p=%.4f)",
                ml.chapter["id"],
                p["kind"],
                p["key"],
                s.prob,
            )
    return out


class MlPrediction(NamedTuple):
    """1 unit's prediction in the gate and what ML did with it (a `junk_ml_prediction` row's own fields)."""

    kind: str
    key: str
    score: ml_scorer.Score
    outcome: MlOutcome


def _note(
    preds: dict[tuple[str, str], MlPrediction], p: candidates.Candidate, s: ml_scorer.Score, o: MlOutcome
) -> None:
    """Keep a unit's first prediction of the gate (its 1st pass's, when a re-decide scores it again).

    A `held` one gives way to a later act or audit on the same key (2 picks of 1 key: a bundled and an unbundled piece).
    """
    old = preds.get((p["kind"], p["key"]))
    if old is None or (old.outcome == "held" and o != "held"):
        preds[p["kind"], p["key"]] = MlPrediction(p["kind"], p["key"], s, o)


def _note_held_keeps(
    preds: dict[tuple[str, str], MlPrediction], scored: Sequence[tuple["Drawn", ml_scorer.Score]]
) -> None:
    """Note scored keeps not noted yet as `held`: no keep step judged them."""
    for d, s in scored:
        if s.verdict == "keep":
            _note(preds, d.pick, s, "held")


def record_ml_predictions(ml: MlContext, preds: Iterable[MlPrediction]) -> None:
    """Store the gate's predictions with a verdict, 1 row per series key, kind, key and model (the first kept)."""
    rows = [p for p in preds if p.score.verdict is not None]
    if not rows:
        return
    model_id = ml.ctx.cfg["junk"]["ml_model"].strip()
    at = db.now(ml.ctx.conn)
    with db.transaction(ml.ctx.conn):
        db.executemany(
            ml.ctx.conn,
            """INSERT INTO junk_ml_prediction
            (series_key, kind, key, model_id, prob, verdict, outcome, chapter, predicted_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            [
                (ml.key, p.kind, p.key, model_id, p.score.prob, p.score.verdict, p.outcome, ml.chapter["id"], at)
                for p in rows
            ],
        )


def ml_gate(
    ml: MlContext,
    v: Verdict,
    inputs: DecideInputs,
) -> tuple[Verdict, DecideInputs, dict[int, "Drawn"]]:
    """Run local ML Auto-JUNK (max 1 re-pass, or shadow log) and final-pass Auto-KEEP; store the predictions."""
    preds: dict[tuple[str, str], MlPrediction] = {}
    out = _ml_passes(ml, v, inputs, preds)
    record_ml_predictions(ml, preds.values())
    return out


def _log_ml(tag: str, ml: MlContext, p: candidates.Candidate, s: ml_scorer.Score) -> None:
    log.info("junk ml:%s: chapter %s %s %s (p=%.4f)", tag, ml.chapter["id"], p["kind"], p["key"], s.prob)


def _unsafe(sc: chapter_scan.Scan, p: candidates.Candidate) -> bool:
    """Whether junk on `p` is never acted on: a semantic-only pick, or a page holding a band (scored whole)."""
    if p.get("semantic_only"):
        return True
    unit = p["unit"]
    return (
        p["kind"] == "page" and "page" in unit and sc["layout"] != "strip" and page_units.holds_band(sc, unit["page"])
    )


def _hold_unsafe(
    sc: chapter_scan.Scan,
    junk_hits: Sequence[tuple["Drawn", ml_scorer.Score]],
    preds: dict[tuple[str, str], MlPrediction],
) -> list[tuple["Drawn", ml_scorer.Score]]:
    """Record unsafe junk hits (`_unsafe`) as `held`, never Auto-JUNK'd, and return the remaining eligible hits."""
    eligible: list[tuple[Drawn, ml_scorer.Score]] = []
    for d, s in junk_hits:
        if _unsafe(sc, d.pick):
            _note(preds, d.pick, s, "held")
        else:
            eligible.append((d, s))
    return eligible


def _ml_junk_step(
    ml: MlContext,
    v: Verdict,
    junk_hits: Sequence[tuple["Drawn", ml_scorer.Score]],
    preds: dict[tuple[str, str], MlPrediction],
) -> set[tuple[str, str]]:
    """Log shadow hits, or hold back the audit sample and write the rest as `ml` junk; return the keys written.

    Semantic-only candidates and pages holding a band are always held (never Auto-JUNK'd) while still recording
    predictions for calibration.
    """
    eligible = _hold_unsafe(ml.sc, junk_hits, preds)
    if not eligible:
        return set()
    if not ml.ctx.cfg["junk"]["ml_auto_junk"]:
        for d, s in eligible:
            _note(preds, d.pick, s, "shadow")
            _log_ml("shadow-junk", ml, d.pick, s)
        return set()
    to_write: list[tuple[Drawn, ml_scorer.Score]] = []
    audit: list[store.ParsedKey] = []
    for d, s in eligible:
        if store.ml_retired_matching(ml.ctx.conn, ml.key, d.pick["kind"], d.pick["key"]):
            _note(preds, d.pick, s, "held")  # a person undid ML junk on a unit like it
        elif ml_scorer.audited(ml.key, d.pick["kind"], d.pick["key"], "junk"):
            _note(preds, d.pick, s, "audit")
            _log_ml("audit-junk", ml, d.pick, s)
            audit.append(store.parse_key(d.pick["kind"], d.pick["key"]))
        else:
            to_write.append((d, s))
    # A hit near an audited one is held: its `ml` row would decide the audited unit before any review.
    near_audit = [
        (d, s)
        for d, s in to_write
        if any(store.matches(a, store.parse_key(d.pick["kind"], d.pick["key"])) for a in audit)
    ]
    for d, s in near_audit:
        _note(preds, d.pick, s, "held")
    to_write = [(d, s) for d, s in to_write if all(d is not n for n, _ in near_audit)]
    written: set[tuple[str, str]] = (
        _ml_record_junk(ml, [d for d, _ in to_write], _bundle_spans(v)) if to_write else set()
    )
    for d, s in to_write:
        _note(preds, d.pick, s, "acted" if (d.pick["kind"], d.pick["key"]) in written else "held")
    return written


def _ml_passes(
    ml: MlContext,
    v: Verdict,
    inputs: DecideInputs,
    preds: dict[tuple[str, str], MlPrediction],
) -> tuple[Verdict, DecideInputs, dict[int, "Drawn"]]:
    scored, cached = _ml_score_picks(ml, v, {})
    first = scored
    junk_hits = [(d, s) for d, s in scored if s.verdict == "junk"]
    if junk_hits and _ml_junk_step(ml, v, junk_hits, preds):
        render = ml.pages.render if ml.sc["layout"] == "strip" else None
        inputs = decide_inputs(ml.ctx.conn, store.Decisions(ml.ctx.conn, ml.key), semantic=inputs.semantic)
        v = verdict(ml.ctx.conn, ml.ctx.cfg, ml.sc, inputs, render)
        if v.applied.problem or v.held or not v.picks:
            _note_held_keeps(preds, first)  # no keep step after a re-decide that leaves no pick
            return v, inputs, cached
        scored, cached = _ml_score_picks(ml, v, cached)
        for d, s in scored:
            if s.verdict == "junk":
                _note(preds, d.pick, s, "held")  # at most 1 re-pass: a 2nd pass's junk hit is not acted on
    outcomes = ml_keep_outcomes(ml, v, scored)
    for d, s in scored:
        if id(d.pick) in outcomes:
            _note(preds, d.pick, s, outcomes[id(d.pick)])
    _note_held_keeps(preds, first)  # a 1st-pass keep the re-decide left no pick of
    suppressed = {i for i, o in outcomes.items() if o == "acted"}
    if not suppressed:
        return v, inputs, cached
    kept_pairs = [(p, r) for p, r in zip(v.picks, v.rows, strict=True) if id(p) not in suppressed]
    new_picks = [p for p, _ in kept_pairs]
    new_rows = [r for _, r in kept_pairs]
    return Verdict(v.applied, v.members, new_picks, new_rows, v.held), inputs, cached


def own_watermarks(found: Sequence[str], removed: Sequence[plan.RemovedRange], memo: Memo) -> list[str]:
    """Return the watermark keys a decide found, but those only an agreement or ML removed: none of them is remembered.

    From the rows that removed the strip ranges (_removing): a key a stand-in or ML row removed is dropped unless a
    non-ML stored row of the decide removed a range of that key too.
    """
    rows = _removing(removed, memo)
    excluded = {r["key"] for _, r in rows if store.agreeing(r) or r["decider"] == store.ML} - {
        r["key"] for _, r in rows if not store.agreeing(r) and r["decider"] != store.ML
    }
    return [k for k in found if k not in excluded]


def _removing(removed: Sequence[plan.RemovedRange], memo: Memo) -> list[tuple[str, db.Row]]:
    """Return (unit kind, deciding row) of each removed strip range a block or probe lookup of the decide decided."""
    out: list[tuple[str, db.Row]] = []
    for r in removed:
        for kind in ("block", "probe"):
            row = memo.get((kind, r["hash"])) if "hash" in r else None
            if row is not None and row["id"] == r.get("decision"):
                out.append((kind, row))
                break
    return out


def agreed_units(sc: chapter_scan.Scan, applied: chapter_scan.Applied, memo: Memo) -> list[str]:
    """Return the units of a decide's result that other series' agreement removed or kept, each named.

    From the decide's lookups (memo), the final row of each unit, no intermediate hit: a strip range removed by a
    stand-in's decision, an edge block left whole and kept by one; an edge page's row as page_units.page_decision
    ranks it; a band's row (a junk band only when its page is cropped); a logo variant decided only by agreement
    (marks.resolve over its representatives). Each with its kind, verdict and the agreeing decisions. A refused edit
    (applied.problem) names each agreed junk the decide looked up, and nothing kept.
    """
    if not any(r is not None and store.agreeing(r) for r in memo.values()):
        return []
    if applied.problem:
        refused = {(kind, r["agreeing"]): r for (kind, _), r in memo.items() if r is not None and store.agreeing(r)}
        return [
            x for (kind, _), r in refused.items() if r["verdict"] == "junk" for x in _named(f"{kind} (edit refused)", r)
        ]
    edit = applied.edit
    if sc["layout"] == "strip":
        out = _agreed_strip(sc, edit["strip_removed"], memo)
        variants = logo_units.decide(sc["marks"], logo_units.strip_survives(edit["strip_removed"]), _stored(memo))
    else:
        out = _agreed_pages(sc, edit, memo)
        variants = logo_units.decide(sc["marks"], logo_units.page_survives(edit), _stored(memo))
    for unit in variants["undecided"]:  # undecided by stored rows alone: decided, if at all, by agreement
        out += _named(f"logo on page {unit['page']}", marks.resolve([memo.get(("logo", k)) for k in unit["keys"]]))
    return out


def _named(what: str, row: db.Row | None) -> list[str]:
    """Return [what, its verdict and the agreeing decisions] when a stand-in row decides it, else []."""
    if row is None or not store.agreeing(row):
        return []
    return [f"{what} {row['verdict']} by decisions {' '.join(map(str, store.agreeing(row)))}"]


def _stored(memo: Memo) -> store.DecideUnit:
    """Return a lookup over memo that leaves out stand-in rows: what stored rows alone decide."""

    def lookup(kind: str, text: str) -> db.Row | None:
        row = memo.get((kind, text))
        return None if row is None or store.agreeing(row) else row

    return lookup


def _agreed_removed(removed: Sequence[plan.RemovedRange], memo: Memo) -> list[str]:
    """Return the strip ranges a stand-in's decision removed: its units' and its card's (agreed_units)."""
    out: list[str] = []
    agreed = {row["id"]: row for row in memo.values() if row is not None and store.agreeing(row)}
    for r in removed:
        found = _removing([r], memo)
        out += [x for kind, row in found for x in _named(f"{kind} rows {r['start']}-{r['end']}", row)]
        if r["why"] == "card" and (row := agreed.get(r.get("decision", 0))) is not None:
            out += _named(f"card rows {r['start']}-{r['end']}", row)
    return out


def _agreed_strip(sc: chapter_scan.StoredStripScan, removed: Sequence[plan.RemovedRange], memo: Memo) -> list[str]:
    """Return the strip ranges a stand-in's decision removed (_agreed_removed) and the edge blocks one kept.

    A kept block is named only when no removed range (a probe's, a card's, a cut's) touches it: it is left whole.
    """
    out = _agreed_removed(removed, memo)
    for s in sc["short"]:
        row = memo.get(("block", s["sig"]))
        whole = all(r["end"] <= s["start"] or r["start"] >= s["end"] for r in removed)
        if row is not None and row["verdict"] == "keep" and whole:
            out += _named(f"block rows {s['start']}-{s['end']}", row)
    for b in sc["blocks"]:
        row = memo.get(("block", b["sig"]))
        whole = all(r["end"] <= b["start"] or r["start"] >= b["end"] for r in removed)
        if row is not None and row["verdict"] == "keep" and whole:
            out += _named(f"block rows {b['start']}-{b['end']}", row)
        for j in b["joins"]:
            jwhole = all(r["end"] <= j["start"] or r["start"] >= j["end"] for r in removed)
            jrow = memo.get(("probe", j["sig"]))
            if jrow is not None and jrow["verdict"] == "keep" and jwhole:
                out += _named(f"probe rows {j['start']}-{j['end']}", jrow)
            rest = j["rest"]
            if rest is not None and all(r["end"] <= rest["start"] or r["start"] >= rest["end"] for r in removed):
                rrow = memo.get(("block", rest["sig"]))
                if rrow is not None and rrow["verdict"] == "keep":
                    out += _named(f"block rows {rest['start']}-{rest['end']}", rrow)
    return out


def _agreed_pages(sc: page_units.PageScan | page_units.SplitScan, edit: plan.ChapterEdit, memo: Memo) -> list[str]:
    """Return the edge pages and bands a stand-in row decides (agreed_units), as the band pass skips dropped pages."""

    def lookup(kind: str, text: str) -> db.Row | None:
        return memo.get((kind, text))

    out: list[str] = []
    skipped = set(edit["drop_pages"])
    cropped = {b["page"] for b in edit["bands"]}  # a page whose junk bands would leave too little is not
    active_head: set[int] = (
        page_units.active_head_pages(page_units.scan_groups(sc), skipped) if sc["split"] is False else set()
    )
    for u in page_units.scan_edges(sc):
        if u.get("reserve") and u["page"] not in active_head:
            continue
        row = page_units.page_decision(u, lookup)
        if row is not None:
            out += _named(f"{row['kind']} of page {u['page']}", row)
    for page, listed in page_units.scan_bands(sc).items():
        if int(page) in skipped:
            continue
        rows = [lookup("band", band["sig"]) for band in listed]
        out += [
            x
            for r in rows
            if r is not None and (r["verdict"] == "keep" or int(page) in cropped)
            for x in _named(f"band on page {page}", r)
        ]
    return out


def _log_agreed(chapter: db.Row, units: Sequence[str]) -> None:
    """Log the units an agreement removed or kept in the result of a decide that ends the chapter's junk stage."""
    if units:
        log.info("chapter %s: by the agreement of other series: %s", chapter["id"], "; ".join(units))


def _record_candidates(
    conn: db.Connection, chapter: db.Row, ids: Iterable[int], bundles: Sequence[candidates.Bundle]
) -> None:
    """Record the candidates a chapter waits on (each once, sorted) and its rest-of-card bundle."""
    conn.execute(
        "UPDATE junk_scan SET candidates = %s, bundles = %s WHERE chapter_id = %s",
        (json.dumps(sorted(set(ids))), json.dumps(bundles), chapter["id"]),
    )


def bundle_record(
    picks: Sequence[candidates.Candidate], ids: Sequence[int | None], members: Sequence[strip_units.RestPiece]
) -> list[candidates.Bundle]:
    """Return a chapter's bundle as junk_scan.bundles records it: its members' candidate ids and its member count.

    ids: each pick's candidate id (None: it has none). [] when no member is a candidate (no bundle, or all decided).
    """
    rows = {(m["start"], m["end"]) for m in members}
    found: set[int] = set()
    for p, i in zip(picks, ids, strict=True):
        unit = p["unit"]
        if i is not None and p["kind"] == "piece" and "start" in unit and (unit["start"], unit["end"]) in rows:
            found.add(i)
    return [{"ids": sorted(found), "size": len(members)}] if found else []


# The start of a chapter's last_error when held at junk for its candidates (held_reason): a hold the junk decisions on
# those candidates settle, told apart from the stage's other holds.
HELD_CANDIDATE = "junk candidate "


def held_reason(rows: Sequence[db.Row], limit: int, bundles: Iterable[candidates.Bundle]) -> str:
    """Return the needs_human reason naming each held candidate: Claude was unsure, or undecided after limit reviews.

    It starts HELD_CANDIDATE (rows: at least 1). For a held candidate of a bundle of more than 1 member, also that
    bundle's candidates, to be judged together.
    """
    parts = [
        HELD_CANDIDATE
        + "; candidate ".join(
            f"{r['id']} ({r['kind']}): "
            + ("Claude was unsure" if r["verdict"] == "unsure" else f"undecided after {limit} reviews")
            for r in rows
        )
    ]
    held = {r["id"] for r in rows}
    for b in bundles:
        if b["size"] > 1 and held & set(b["ids"]):
            ids = " ".join(map(str, b["ids"]))
            parts.append(
                f"rest of card {ids}: judge them together (junk decide {ids} junk|keep), or for junk among content"
                " junk cut CHAPTER:A:B --record DIGEST and keep the content members"
            )
    return "; ".join(parts) + " -> junk decide ID junk|keep, then retry"


def junk_decision_over(ctx: workflow.Context, chapter: db.Row) -> bool | workflow.NeedsHuman:
    """Return whether the junk_decision wait is over (SPEC "Junk decisions"): True, NeedsHuman or False.

    Over (True) when the chapter's scan is stale (it rescans) or a candidate it waits on is covered by a decision or
    gone: the chapter is decided again and waits on what is still undecided then (a decision can make another candidate
    moot: a dropped page's band). Else NeedsHuman when one is unsure or stuck; else False.
    """
    series = db.one_row(ctx.conn, "SELECT id, rules_key FROM series WHERE id = %s", (chapter["series_id"],))
    try:
        _sync_override_layout(ctx, series["id"], series["rules_key"])
    except volumes.VolumeError as e:
        return workflow.NeedsHuman(str(e))
    row = ctx.conn.execute(
        sql.SQL(
            "SELECT s.candidates, s.bundles FROM chapter c JOIN junk_scan s ON s.chapter_id = c.id"
            " WHERE c.id = %s AND {}"
        ).format(workflow.scanned_sql(sql.Identifier("c"), want_clip_sha(ctx.cfg))),
        (chapter["id"],),
    ).fetchone()
    if row is None:
        return True
    return wait_state(ctx.conn, row, ctx.cfg["junk"]["review_limit"])


def wait_state(conn: db.Connection, row: db.Row, limit: int) -> bool | workflow.NeedsHuman:
    """Return whether a current scan's junk_decision wait is over: True, NeedsHuman or False; reads only.

    row: the chapter's current junk_scan row (its candidates and bundles). Over when a candidate it waits on is gone or
    covered by a decision (a cut covers none), or it waits on none; else NeedsHuman when one is unsure or stuck (limit:
    junk.review_limit); else False.
    """
    ids = _candidate_ids(row["candidates"])
    held: list[db.Row] = []
    decisions = store.by_series(conn)
    by_id = {c["id"]: c for c in conn.execute("SELECT * FROM junk_candidate WHERE id = ANY(%s)", (ids,)).fetchall()}
    for cid in ids:
        c = by_id.get(cid)
        if c is None:
            return True  # cleaned up: it was closed
        if store.unsignable(c["kind"], c["key"]):
            return True  # pre-deploy unsignable candidate: closed, re-decide without it
        if decisions(c["series_key"]).decide(c["kind"], store.parse_key(c["kind"], c["key"])) is not None:
            return True
        if c["verdict"] == "unsure" or candidates.stuck(c, limit):
            held.append(c)
    if held:
        return workflow.NeedsHuman(held_reason(held, limit, candidates.read_bundles(row["bundles"])))
    return not ids


def open_copy_over(ctx: workflow.Context, chapter: db.Row) -> bool:
    """Return whether the open_copy wait is over (SPEC "Library copies"): no earlier open copy is ahead of it now.

    Nor does the adopted file it waits on (library_copy.judge) still await its conversion. Database only.
    """
    return not library_copy.earlier_copy(ctx.conn, chapter) and not library_copy.conversion_awaited(
        ctx.cfg, ctx.conn, chapter["id"]
    )


# ---------------------------------------------------------------- candidate images


class Drawn(NamedTuple):
    """A new candidate's images, drawn: its unit and context images, its position, the removed ranges shown.

    chapters: how many chapters of the series show it (`candidates.chapters_showing`), its `info.json` count and the
    ML gate's input.
    """

    pick: candidates.Candidate
    unit: Image.Image
    context: Image.Image
    position: candidates.Position
    removed: list[candidates.Removed]
    chapters: int


class DrawnContext(TypedDict):
    """A drawn unit's context inputs to `ml_scorer.ScoreInput`, from the fields its `info.json` stores."""

    rows: tuple[int, int] | None
    height: int | None
    removed: list[tuple[int, int]]
    chapters: int


def drawn_context(d: Drawn) -> DrawnContext:
    """Return the drawn unit's context inputs, as the trainer reads them back from its `info.json`.

    Its strip rows and the strip's height (None for a page unit), the removed ranges its context shows, the chapters
    showing it.
    """
    rows = d.position.get("rows")
    return {
        "rows": (rows[0], rows[1]) if rows else None,
        "height": d.position.get("height"),
        "removed": [(r["start"], r["end"]) for r in d.removed],
        "chapters": d.chapters,
    }


def draw_candidates(
    conn: db.Connection,
    key: str,
    picks: Sequence[candidates.Candidate],
    pages: Pages,
    removed: Sequence[plan.RemovedRange],
) -> Iterator[Drawn]:
    """Draw the images of new candidates, 1 at a time (SPEC "Junk decisions", candidates).

    From the decide's pages (extracted once per decide; the decide removes them). A strip unit is rendered over the
    download's content pages (strip.content_indexes of its page names), as the scan laid them; removed: the strip
    ranges the decide's edit takes out, washed in a strip unit's context.
    """
    paths, names, sizes = pages.files()
    content = strip.content_indexes(names)
    seen_cache: candidates.SeenCache = {}
    for p in picks:
        unit = p["unit"]
        near: list[candidates.Removed] = []
        if "logo" in unit:  # a logo variant
            page = images.open_flat(paths[unit["page"]])[0].convert("RGB")
            unit_im, context_im = logo_units.review_images(page, unit["logo"])
            position: candidates.Position = {"page": unit["page"], "box": unit["logo"]["box"]}
            if "rows" in unit["logo"]:
                position["rows"] = unit["logo"]["rows"]
        elif "start" in unit:  # a strip unit: an edge block, its probe or a tail piece
            unit_im, context_im, near, height = _strip_images(content, paths, sizes, unit, removed)
            position = {"where": unit["where"], "rows": [unit["start"], unit["end"]], "height": height}
        else:  # a page unit: an edge page or frame, or a band
            unit_im, context_im = _page_images(paths, unit)
            position = {"page": unit["page"]}
            if "box" in unit:
                position |= {"where": unit["where"], "box": unit["box"]}
        n_ch = candidates.chapters_showing(conn, key, seen_kind(p["kind"]), p["key"], cache=seen_cache)
        yield Drawn(p, unit_im, context_im, position, near, n_ch)


def _ocr_drawn_pieces(cfg: config.Config, drawn: Sequence[Drawn]) -> None:
    """Populate lazy OCR `text` on drawn tail `piece` units lacking it (0 scan cost when no tail piece opens)."""
    todo = [d for d in drawn if d.pick["kind"] == "piece" and "text" not in d.pick["unit"]]
    if not todo:
        return
    junk = cfg["junk"]
    try:
        texts = ocr.texts([d.unit for d in todo], junk["ocr_device"], junk["ocr_workers"])
    except ocr.OcrError as e:
        u = todo[e.index].pick["unit"]
        span = f"{u['start']}-{u['end']}" if "start" in u else "?"
        msg = f"OCR of tail piece rows {span} failed: {type(e.cause).__name__}: {e.cause}"
        raise RuntimeError(msg) from e
    for d, txt in zip(todo, texts, strict=True):
        u = d.pick["unit"]
        if "kind" in u and u["kind"] == "piece":  # narrows Unit | ProbeUnit union for strict pyright
            u["text"] = txt


def write_images(ctx: workflow.Context, chapter: db.Row, key: str, drawn: Iterable[Drawn]) -> None:
    """Write new candidates' folders from their drawn images (SPEC "Junk decisions", candidates).

    info.json records where the unit sits, the removed ranges its context shows and the decisions its reason cites.
    """
    for d in drawn:
        p = d.pick
        info: candidates.CandidateInfo = {
            "series": key,
            "kind": p["kind"],
            "reason": p["reason"],
            "text": p["unit"].get("text", ""),
            "chapters": d.chapters,
            "chapter": int(chapter["id"]),
            "position": d.position,
            "removed": d.removed,
            "cited": p.get("cited", []),
        }
        name = candidates.folder_name(key, p["kind"], p["key"], chapter)
        workflow.holds_claim(ctx, chapter)  # after rendering, immediately before the folder is written
        candidates.write_images(ctx.cfg, name, d.unit, d.context, info)
        p["folder"] = name  # the row join opens names it


def seen_kind(kind: str) -> str:
    """Return the kind a unit is recorded as seen under (a probe is part of a seen edge block)."""
    return "block" if kind == "probe" else kind


def _strip_images(
    content: Sequence[int],
    paths: Sequence[Path],
    sizes: Sequence[strip.Size],
    u: strip_units.BlockUnit | strip_units.PieceUnit | candidates.ProbeUnit,
    removed: Sequence[plan.RemovedRange],
) -> tuple[Image.Image, Image.Image, list[candidates.Removed], int]:
    """Return a strip unit's image, its context image, the removed ranges the context shows and the strip's height."""
    width, laid, height = strip.strip_layout([sizes[i] for i in content])
    pages: list[strip.StripPage] = [{**p, "path": str(paths[i])} for p, i in zip(laid, content, strict=True)]
    unit_im = strip.render_rows(pages, width, u["start"], u["end"])
    lo, hi = max(0, u["start"] - candidates.CONTEXT_PX), min(height, u["end"] + candidates.CONTEXT_PX)
    near: list[candidates.Removed] = []
    for r in (r for r in removed if r["end"] > lo and r["start"] < hi):
        shown: candidates.Removed = {"start": r["start"], "end": r["end"], "why": r["why"]}
        if "decision" in r:
            shown["decision"] = r["decision"]
        near.append(shown)
    context = strip_context(strip.render_rows(pages, width, lo, hi), (lo, hi), (u["start"], u["end"]), near)
    return unit_im, context, near, height


def removed_label(r: candidates.Removed) -> str:
    """Return a removed range's label on a candidate's context: its rows and its decision, or its rule."""
    return f"removed {r['start']}:{r['end']} " + (f"decision {r['decision']}" if "decision" in r else r["why"])


def strip_context(
    im: Image.Image, window: strip.Rows, unit: strip.Rows, removed: Sequence[candidates.Removed]
) -> Image.Image:
    """Return a strip unit's context image: strip rows `window` (im), the unit's rows marked by a red bar on the left.

    Every removed range washed grey and labelled on the right (removed_label). Drawn at the size the reader is sent
    (at most candidates.UNIT_WIDTH wide, groups.SHEET_LONG_EDGE long and groups.SHEET_PIXELS), so the bar and the
    labels keep their width.
    """
    labelled = [((r["start"], r["end"]), removed_label(r)) for r in removed]
    right = sheet_draw.lane_width([t for _, t in labelled]) if labelled else 0
    w, h = im.size
    lanes = BAR_LANE + right  # unscaled: (w s + lanes) h s <= SHEET_PIXELS, solved for s
    by_area = (math.sqrt((lanes * h) ** 2 + 4 * w * h * groups.SHEET_PIXELS) - lanes * h) / (2 * w * h)
    scale = min(1.0, (candidates.UNIT_WIDTH - lanes) / w, groups.SHEET_LONG_EDGE / h, by_area)
    pg = sheet_draw.SheetPage(window[0], window[1], scale, _px(h * scale))
    strip_im = im.convert("RGB").resize((_px(w * scale), pg.height))
    strip_im = sheet_draw.washed(strip_im, pg, anchored.merged(r for r, _ in labelled))
    out = Image.new("RGB", (BAR_LANE + strip_im.width + right, pg.height), "white")
    out.paste(strip_im, (BAR_LANE, 0))
    draw = ImageDraw.Draw(out)
    x0 = (BAR_LANE - BAR_W) // 2
    draw.rectangle((x0, pg.y(unit[0]), x0 + BAR_W - 1, max(pg.y(unit[0]), pg.bottom(unit[1]))), fill=sheet_draw.RED)
    sheet_draw.removed_labels(draw, pg, labelled, BAR_LANE + strip_im.width)
    return out


def _px(size: float) -> int:
    """Return a scaled size in whole pixels, rounded down (so a bound it was scaled to holds), at least 1."""
    return max(1, int(size + 1e-6))


def page_context(
    sources: Sequence[Path | bytes],
    index: int,
    box: Sequence[int] | None = None,
    *,
    page: Image.Image | None = None,
) -> Image.Image:
    """Return page `index` among its neighbours (`index - 1`, `index`, `index + 1`), boxed red.

    `sources` holds each page's Path or raw bytes in order; `page`, when given, reuses the already-decoded RGB image of
    page `index`. The neighbours are drawn PAGE_CONTEXT_H high, lower when that is wider than candidates.UNIT_WIDTH, so
    the context is never scaled after the box is drawn.
    """
    decoded = images.open_flat(sources[index])[0].convert("RGB") if page is None else page
    near = [
        (j, decoded if j == index else images.open_flat(sources[j])[0].convert("RGB"))
        for j in (index - 1, index, index + 1)
        if 0 <= j < len(sources)
    ]
    gaps = PAGE_GAP * (len(near) - 1)
    h = _px(min(PAGE_CONTEXT_H, (candidates.UNIT_WIDTH - gaps) / sum(im.width / im.height for _, im in near)))
    near = [(j, im.resize((_px(im.width * h / im.height), h))) for j, im in near]
    context = Image.new("RGB", (sum(im.width for _, im in near) + gaps, h), "white")
    draw = ImageDraw.Draw(context)
    x = 0
    for j, im in near:
        context.paste(im, (x, 0))
        if j == index:
            scale = h / decoded.height
            x0, y0, x1, y1 = [round(v * scale) for v in box] if box is not None else [0, 0, im.width, h]
            draw.rectangle((x + x0, y0, x + max(x0, x1 - 1), max(y0, y1 - 1)), outline=sheet_draw.RED, width=BOX_W)
        x += im.width + PAGE_GAP
    return context


def _page_images(
    paths: Sequence[Path], u: page_units.PageUnit | page_units.BandUnit
) -> tuple[Image.Image, Image.Image]:
    """Return a page unit's image (its page, or a band's crop) and its page among its neighbours, the unit boxed red."""
    i = u["page"]
    page = images.open_flat(paths[i])[0].convert("RGB")
    if "box" in u:
        unit_im, box = page.crop(images.as_box(u["box"])), u["box"]
    else:
        unit_im, box = page, None
    return unit_im, page_context(paths, i, box, page=page)
