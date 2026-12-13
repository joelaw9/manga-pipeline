"""`junk cut --band` (SPEC "Junk decisions", Units and Decision commands): a band cut off a page of a page chapter.

For a credit block on a page no band scan reaches (a page not taller than the series' page shape): a person, or Claude
in a review, names the page, then the row between its story art and the block.

- `--band CHAPTER:PAGE`: the page drawn with a row ruler, and its cut points (page_units.cut_points).
- `--band CHAPTER:PAGE top|bottom ROW`: a proposal: the cut at the gutter or seam nearest ROW (page_units.offered_band),
  drawn on the ruled page with the band shaded, and a digest.
- `--record DIGEST` with the same arguments: in 1 transaction, when the digest is unchanged, the page's junk_offer row
  (offer.write_offer: the band's edge and ROW, which the scan cuts again), a `junk` band decision on the band's key in 1
  act (none when a junk decision already decides it), and the chapter's junk scan deleted (offer.rescan).

Every read is in 1 read-only snapshot, ended before the page is read from the chapter's download.
"""

import hashlib
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageCms, ImageDraw

from manga_pipeline import archive, config, db, errors, images, strip, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import chains, chapter_scan, cut, offer, page_units, review, sheet_draw, store
from manga_pipeline.replies import Json
from manga_pipeline.stages import junk as junk_stage

SIDES = ("top", "bottom")
FORM_PARTS = 2  # CHAPTER:PAGE
SHEET_H = 1400  # a sheet's height at most (px): the page is drawn at this height or its own, the smaller
RULER_W = 56  # the row ruler's column (px): a tick every RULER_STEP rows, a row number every 2nd tick
RULER_STEP = 50
SHADE = (255, 0, 0)  # the band's tint
SHADE_ALPHA = 0.35
DECODE_ERRORS = (*archive.UNREADABLE, SyntaxError, OSError, Image.DecompressionBombError, ImageCms.PyCMSError)


class BandArgs(NamedTuple):
    """`junk cut --band`'s arguments: the chapter, the page (0-indexed in archive order), the band (None: the ruler)."""

    chapter: int
    page: int
    band: page_units.BandOffer | None


def parse(values: Sequence[str]) -> BandArgs:
    """Return `--band CHAPTER:PAGE [top|bottom ROW]`'s arguments; workflow.Refused for malformed ones."""
    parts = values[0].split(":")
    if len(values) not in (1, 3) or len(parts) != FORM_PARTS or not all(p.isdecimal() for p in parts):
        msg = f"--band takes CHAPTER:PAGE [top|bottom ROW], got {' '.join(values)}"
        raise workflow.Refused(msg)
    chapter, page = int(parts[0]), int(parts[1])
    if len(values) == 1:
        return BandArgs(chapter, page, None)
    side, row = values[1], values[2]
    if side not in SIDES or not row.isdecimal():
        msg = f"--band CHAPTER:PAGE takes top|bottom and a row, got {side} {row}"
        raise workflow.Refused(msg)
    at = int(row)
    if at < page_units.BAND["band_min_px"]:
        msg = f"row {at} is under {page_units.BAND['band_min_px']}: a band and what it leaves are at least that tall"
        raise workflow.Refused(msg)
    return BandArgs(chapter, page, page_units.BandOffer(side, at))


def command_text(args: BandArgs) -> str:
    """Return the command an act records."""
    band = "" if args.band is None else f" {args.band.where} {args.band.at}"
    return f"junk cut --band {args.chapter}:{args.page}{band}"


class _Inputs(NamedTuple):
    """What a call reads from the database: the chapter, its series key, current scan, page offer, decisions, state."""

    chapter: db.Row
    key: str
    scan: chapter_scan.Scan | None
    held: db.Row | None
    page_sig: str | None
    decisions: store.Decisions
    state: Json


def state(conn: db.Connection, key: str, chapter_id: int, page: int) -> Json:
    """Return the database part of the digest.

    The series' and the global active decision ids, the store's version, the page's offer row.
    """
    ids = conn.execute(
        sql.SQL("SELECT id FROM junk_decision WHERE series_key IN (%s, %s) AND {} ORDER BY id").format(store.ACTIVE),
        (key, store.GLOBAL),
    )
    held = offer.held_offer(conn, chapter_id, page)
    return [
        [r[0] for r in ids],
        list(store.version(conn)),
        None if held is None else [held["content_digest"], held["band_where"], held["band_at"]],
    ]


def _inputs(conn: db.Connection, args: BandArgs, review_id: str | None) -> _Inputs:
    chapter = offer.chapter_for_offer(conn, args.chapter)
    series = db.one_row(
        conn,
        """SELECT s.*, sc.layout FROM series s LEFT JOIN series_conversion sc ON sc.series_id = s.id
        WHERE s.id = %s""",
        (chapter["series_id"],),
    )
    if not series["rules_key"]:
        msg = f"chapter {args.chapter}: series {series['id']} has no folder yet: cut once it is admitted"
        raise workflow.Refused(msg)
    if series["layout"] != "pages":
        why = "a strip (junk cut CHAPTER:A:B cuts strips)" if series["layout"] == "strip" else "not decided yet"
        msg = f"chapter {args.chapter}: its series' layout is {why}: --band cuts pages of a page series"
        raise workflow.Refused(msg)
    review.check_series_in_scope(conn, series, f"chapter {args.chapter}", review_id)
    key = store.series_key(series)
    scanned = conn.execute(
        sql.SQL("SELECT s.scan FROM junk_scan s JOIN chapter c ON c.id = s.chapter_id WHERE c.id = %s AND {}").format(
            workflow.SCANNED.format(c=sql.Identifier("c"))
        ),
        (args.chapter,),
    ).fetchone()
    sig = conn.execute(
        "SELECT junk_signature FROM page WHERE chapter_id = %s AND page_index = %s", (args.chapter, args.page)
    ).fetchone()
    return _Inputs(
        chapter,
        key,
        None if scanned is None else junk_stage.read_scan(scanned["scan"]),
        offer.held_offer(conn, args.chapter, args.page),
        None if sig is None else sig["junk_signature"],
        store.Decisions(conn, key),
        state(conn, key, args.chapter, args.page),
    )


def _scan_problem(sc: chapter_scan.Scan | None, args: BandArgs) -> str | None:
    """Why the chapter's current scan rules a band out (re-sliced, or the inner edge of a pair it rejoins) or None."""
    if sc is None or sc["layout"] == "strip":
        return None
    if sc["split"] is True:
        return chapter_scan.SPLIT if sc["pages"] is not None else None
    return None if args.band is None else chapter_scan.halved_edge_problem(sc, args.page, args.band.where)


def _refuse_scan(sc: chapter_scan.Scan | None, args: BandArgs) -> None:
    why = _scan_problem(sc, args)
    if why is not None:
        msg = f"chapter {args.chapter}: {why}"
        raise workflow.Refused(msg)


def _page(cfg: config.Config, chapter: db.Row, page: int) -> Image.Image:
    """Return page `page` of the chapter's download, decoded as the scan decodes it; Refused when it cannot be one."""
    stored = chapter["download_path"]
    path = None if not stored or workflow.unusable_here(stored) else config.to_local(cfg, stored)
    if path is None or not errors.exists(path):
        msg = f"chapter {chapter['id']}: its download is not usable on this machine"
        raise workflow.Refused(msg)
    try:
        with zipfile.ZipFile(path) as z:
            names = archive.archive_pages(z.namelist())
            if page >= len(names):
                msg = f"chapter {chapter['id']}: page {page} out of range (0..{len(names) - 1})"
                raise workflow.Refused(msg)
            if page not in strip.content_indexes(names):
                msg = f"chapter {chapter['id']}: page {page} is a cover page, never junk-checked"
                raise workflow.Refused(msg)
            im = images.open_flat(z.read(names[page]))[0].convert("RGB")
    except DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"chapter {chapter['id']}: cannot read its archive or page {page} ({e})"
        raise workflow.Refused(msg) from None
    if images.is_uniform(im):
        msg = f"chapter {chapter['id']}: page {page} is uniform: it holds no band"
        raise workflow.Refused(msg)
    return im


def _sheet(im: Image.Image, band: page_units.Band | None, dest: Path, name: str) -> Path:
    """Draw the page with a row ruler (and the band shaded, its cut in red) into dest/name; return the path."""
    scale = min(1.0, SHEET_H / im.height)
    page = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))))
    if band is not None:
        x0, y0, x1, y1 = (round(v * scale) for v in band["box"])
        tint = Image.new("RGB", (x1 - x0, max(1, y1 - y0)), SHADE)
        part = page.crop((x0, y0, x1, max(y0 + 1, y1)))
        page.paste(Image.blend(part, tint, SHADE_ALPHA), (x0, y0))
    sheet = Image.new("RGB", (RULER_W + page.width, page.height), "white")
    sheet.paste(page, (RULER_W, 0))
    draw = ImageDraw.Draw(sheet)
    font = sheet_draw.font()
    for r in range(0, im.height, RULER_STEP):
        y = round(r * scale)
        draw.line((RULER_W - (12 if r % (2 * RULER_STEP) == 0 else 6), y, RULER_W - 1, y), fill="black")
        if r % (2 * RULER_STEP) == 0:
            draw.text((2, max(0, y - sheet_draw.FONT_PX // 2)), str(r), fill="black", font=font)
    if band is not None:
        y = round(band["cut"] * scale)
        draw.line((0, y, sheet.width - 1, y), fill=(255, 0, 0), width=2)
    path = dest / name
    sheet.save(path)
    return path


def _points_lines(im: Image.Image) -> list[str]:
    points = page_units.cut_points(im)
    gutters = ", ".join(f"{a}:{b}" for a, b in points.gutters) or "none"
    seams = ", ".join(f"{r} ({s})" for r, s in points.seams) or "none"
    return [f"gutters (rows): {gutters}", f"seams (row, score): {seams}"]


def ruler(cfg: config.Config, args: BandArgs, review_id: str | None) -> list[str]:
    """Draw the page with a row ruler and list its cut points; return the lines to print. Writes only the sheet."""
    with db.read_only_snapshot(cfg) as conn:
        inp = _inputs(conn, args, review_id)
    _refuse_scan(inp.scan, args)
    with cut.workspace(cfg) as work:
        im = _page(cfg, inp.chapter, args.page)
        path = _sheet(im, None, cut.sheet_folder(cfg, review_id, work), f"band-{args.chapter}-{args.page}.png")
    return [f"chapter {args.chapter} page {args.page}: {im.width}x{im.height}", *_points_lines(im), f"sheet: {path}"]


class _Plan(NamedTuple):
    """A proposal: its inputs, the band, the decision deciding the band's key today, the digest."""

    inputs: _Inputs
    band: page_units.Band
    deciding: db.Row | None
    digest: str


def _plan(
    cfg: config.Config, args: BandArgs, review_id: str | None, work: Path, *, draw: bool
) -> tuple[_Plan | None, list[str]]:
    """Build a proposal (None when no band: the cut points, and the ruled sheet, are its lines); draw: its sheet."""
    offered = args.band
    if offered is None:
        msg = "a proposal names top|bottom and a row"
        raise workflow.Refused(msg)
    with db.read_only_snapshot(cfg) as conn:
        inp = _inputs(conn, args, review_id)
    _refuse_scan(inp.scan, args)
    im = _page(cfg, inp.chapter, args.page)
    limit = im.height - page_units.BAND["band_min_px"]
    if offered.at > limit:
        msg = f"chapter {args.chapter}: row {offered.at} is over {limit} (the page is {im.height} rows tall)"
        raise workflow.Refused(msg)
    dest = cut.sheet_folder(cfg, review_id, work)
    name = f"band-{args.chapter}-{args.page}-{offered.where}-{offered.at}.png"
    band = page_units.offered_band(im, offered)
    if band is None or store.unsignable("band", band["sig"]):
        sheet = [f"sheet: {_sheet(im, None, dest, name)}"] if draw else []
        lines = [
            (
                f"chapter {args.chapter} page {args.page}: {page_units.no_band_text(offered.at)}, or unsignable"
                f" (the reach is {round(page_units.band_reach(im.size))} rows); pick a row from the cut points"
            ),
            *_points_lines(im),
            *sheet,
        ]
        return None, lines
    deciding = inp.decisions.decide("band", store.parse_key("band", band["sig"]))
    if deciding is not None and deciding["verdict"] == "keep":
        msg = f"chapter {args.chapter}: its band is kept: {store.covered_text(deciding, inp.key)}"
        raise workflow.Refused(msg)
    held = inp.held
    if held is not None and held["content_digest"] == inp.chapter["content_digest"]:
        if held["band_where"] is None:
            msg = (
                f"chapter {args.chapter}: page {args.page} is offered as a page: withdraw it first"
                f" (junk offer {args.chapter} {args.page} --withdraw)"
            )
            raise workflow.Refused(msg)
        if (held["band_where"], held["band_at"]) == offered and deciding is not None:
            msg = f"chapter {args.chapter}: this band is recorded already ({held['band_where']} at {held['band_at']})"
            raise workflow.Refused(msg)
    form: Json = ["band", args.chapter, args.page, offered.where, offered.at, band["cut"], band["sig"]]
    value: Json = [form, inp.state, [args.chapter, inp.chapter["content_digest"]]]
    digest = hashlib.sha256(chains.text(value).encode()).hexdigest()[: cut.DIGEST_HEX]
    sheet = [f"sheet: {_sheet(im, band, dest, name)}"] if draw else []
    lines = [
        (
            f"chapter {args.chapter} page {args.page} ({im.width}x{im.height}): band {offered.where} cut at row"
            f" {band['cut']} ({band['how']}), {band['height']} rows"
        ),
        "its key: "
        + (
            "undecided: --record writes a junk band decision"
            if deciding is None
            else f"decided junk by decision {deciding['id']}: --record records the band only"
        ),
        *_page_lines(inp),
        *sheet,
        f"digest: {digest} (record it with --record DIGEST)",
    ]
    return _Plan(inp, band, deciding, digest), lines


def _page_lines(inp: _Inputs) -> list[str]:
    """Return a warning line when a page decision drops the page whole (the band is then moot)."""
    if inp.page_sig is None or store.unsignable("page", inp.page_sig):
        return []
    row = inp.decisions.decide("page", store.parse_key("page", inp.page_sig))
    if row is None or row["verdict"] != "junk":
        return []
    return [f"warning: decision {row['id']} (junk) drops the page whole: the band is moot"]


def propose(cfg: config.Config, args: BandArgs, review_id: str | None) -> list[str]:
    """Propose a band cut, writing only its sheet; return the lines to print with its digest.

    workflow.Refused, its lines the ruled sheet and the cut points, when the row gives no band.
    """
    with cut.workspace(cfg) as work:
        plan, lines = _plan(cfg, args, review_id, work, draw=True)
    if plan is None:
        raise workflow.Refused("\n".join(lines))
    return lines


def record(
    cfg: config.Config, conn: db.Connection, args: BandArgs, given: str, review_id: str | None
) -> tuple[int | None, list[str]]:
    """Record a proposal in 1 transaction when its digest is still `given`; return (the act or None, the lines).

    The proposal is built again first; inside the transaction the chapter is checked again (offer.chapter_for_offer),
    the digest read again, the offer row written, the band decision written in 1 act unless a junk decision already
    decides its key (no act then), and the chapter's scan deleted.
    """
    with cut.workspace(cfg) as work:
        plan, lines = _plan(cfg, args, review_id, work, draw=False)
    if plan is None or args.band is None:
        raise workflow.Refused("\n".join(lines))
    inp = plan.inputs
    with db.transaction(conn):
        chapter = offer.chapter_for_offer(conn, args.chapter)
        now = state(conn, inp.key, args.chapter, args.page)
        if (
            now != inp.state
            or chapter["content_digest"] != inp.chapter["content_digest"]
            or chapter["series_id"] != inp.chapter["series_id"]
        ):
            msg = (
                f"stale: the inputs of digest {given} changed (a decision, the page's offer, the download or the"
                " chapter's series changed since)"
            )
            raise workflow.Refused(msg)
        if plan.digest != given:
            msg = f"stale: the inputs digest is {plan.digest} now, not {given}"
            raise workflow.Refused(msg)
        offer.write_offer(conn, chapter, args.page, args.band)
        act = None
        if plan.deciding is None:
            at = db.now(conn)
            act = store.new_act(conn, command_text(args), at)
            decision: store.Decision = {
                "series_key": inp.key,
                "kind": "band",
                "key": plan.band["sig"],
                "verdict": "junk",
                "decider": cut.decider(review_id),
                "decided_at": at,
                "source": "junk cut",
            }
            store.write(conn, [decision], act)
        offer.rescan(conn, args.chapter)
    out = [f"chapter {args.chapter} page {args.page}: band {args.band.where} cut at row {plan.band['cut']} recorded"]
    if act is None and plan.deciding is not None:
        out.append(
            f"decision {plan.deciding['id']} (junk) already removes it: no act (junk offer {args.chapter}"
            f" {args.page} --withdraw removes the band)"
        )
    else:
        out.append(f"junk act {act}: undo it with junk undo {act}")
    out.append(f"chapter {args.chapter} is scanned again (retry it if it is needs_human)")
    return act, out
