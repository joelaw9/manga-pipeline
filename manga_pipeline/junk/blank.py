"""`junk blank` (SPEC "Junk decisions", Units and Decision commands): a person names a mark's box or shape; a badge.

A badge is a small mark (an aggregator's or scanlator's logo) a band crop or a page drop cannot remove without the art
around it: the junk scan finds it again on every chapter of its series and the chapter edit blanks each match: inpainted
under its blank mask on art, else filled flat with its ring's colour or the badge's fill override (junk.badges).

- `junk blank CHAPTER:PAGE X0,Y0,X1,Y1 [--fill R,G,B]`: the box in the pixels of the chapter's page PAGE (from 0 in
  archive order); a page or strip series.
- `junk blank CHAPTER X0,Y0,X1,Y1 [--fill R,G,B]`: the box in the strip's rows at its most common page width, inside 1
  page (a strip series).
- `junk blank CHAPTER[:PAGE] --shape X,Y X,Y X,Y... [--fill R,G,B]`: a polygon around a mark that fits around other
  art (a shape badge, badges.make_shape), its points in the same pixels or rows; it lies inside 1 page and has no
  holes. Each match paints only the pixels that agree with the mark, filled flat; a match on art is skipped.

Without --record: a proposal: the badge made of the box or shape, the chapter's pages searched for it, a sheet of
the named page with the box or polygon (green) and every match on it (red; a skipped one orange), a matches sheet
(each match before and after it is blanked), and a digest. `--record DIGEST` with the same
arguments: when the digest is unchanged, the badge decision written in 1 act with its kept images (decided/); every
scan of the series is then stale (workflow.SCANNED) and is made again. The chapter is any of the series' chapters
whose download, or its kept copy (retention.find), is here. Every database read is in 1 read-only snapshot, ended
before the download is read.
"""

import hashlib
import shutil
import uuid
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from manga_pipeline import archive, config, db, errors, images, retention, strip, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import badges, band_cut, candidates, chains, cut, store
from manga_pipeline.replies import Json

FORM_PARTS = 2  # CHAPTER:PAGE
BOX_PARTS = 4  # X0,Y0,X1,Y1
POINT_PARTS = 2  # X,Y
SHEET_H = 1400  # a sheet's height at most (px)
NAMED = (0, 200, 0)  # the named box's outline
FOUND = (255, 0, 0)  # a match's outline
SKIPPED = (255, 140, 0)  # a skipped shape match's outline
TILE_W = 480  # a matches sheet's tile width at most (px)
TILE_COLUMNS = 3  # a matches sheet's tiles per row
LABEL_H = 18  # px above each tile for its label
SOURCE = "junk blank"


type Points = tuple[tuple[int, int], ...]


class BlankArgs(NamedTuple):
    """`junk blank`'s arguments: the chapter, its page (None: in strip rows), the box, the shape, the fill override.

    box: the named box, or a shape's bounding box; points: the shape's polygon, () for a box.
    """

    chapter: int
    page: int | None
    box: images.Box
    points: Points
    fill: tuple[int, int, int] | None


def _bounds(points: Points) -> images.Box:
    """Return a polygon's bounding box [left, top, right, bottom)."""
    xs, ys = [x for x, _ in points], [y for _, y in points]
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1


def _parse_mark(box: str | None, shape: Sequence[str] | None) -> tuple[images.Box, Points]:
    """Return the named box and shape points (() for a box) of 1 of box or --shape; workflow.Refused otherwise."""
    if box is not None and shape is not None:
        msg = "junk blank takes a box X0,Y0,X1,Y1 or --shape X,Y X,Y X,Y..., 1 of them"
        raise workflow.Refused(msg)
    if shape is not None:
        points: list[tuple[int, int]] = []
        for text in shape:
            xy = text.split(",")
            if len(xy) != POINT_PARTS or not all(v.isdecimal() for v in xy):
                msg = f"junk blank --shape takes points X,Y, got {text}"
                raise workflow.Refused(msg)
            points.append((int(xy[0]), int(xy[1])))
        if len(points) < badges.MIN_POINTS:
            msg = f"junk blank --shape takes at least {badges.MIN_POINTS} points, got {len(points)}"
            raise workflow.Refused(msg)
        return _bounds(tuple(points)), tuple(points)
    if box is None:
        msg = "junk blank takes a box X0,Y0,X1,Y1 or --shape X,Y X,Y X,Y..., 1 of them"
        raise workflow.Refused(msg)
    corners = box.split(",")
    if len(corners) != BOX_PARTS or not all(c.isdecimal() for c in corners):
        msg = f"junk blank takes a box X0,Y0,X1,Y1, got {box}"
        raise workflow.Refused(msg)
    x0, y0, x1, y1 = (int(c) for c in corners)
    if x1 <= x0 or y1 <= y0:
        msg = f"box {box}: its right and bottom are past its left and top"
        raise workflow.Refused(msg)
    return (x0, y0, x1, y1), ()


def parse(where: str, box: str | None, shape: Sequence[str] | None, fill: str | None) -> BlankArgs:
    """Return `junk blank`'s arguments; workflow.Refused for malformed ones."""
    parts = where.split(":")
    if len(parts) > FORM_PARTS or not all(p.isdecimal() for p in parts):
        msg = f"junk blank takes CHAPTER:PAGE or CHAPTER, got {where}"
        raise workflow.Refused(msg)
    named, points = _parse_mark(box, shape)
    try:
        colour = None if fill is None else badges.parse_fill(fill)
    except ValueError as e:
        raise workflow.Refused(str(e)) from None
    page = int(parts[1]) if len(parts) == FORM_PARTS else None
    return BlankArgs(int(parts[0]), page, named, points, colour)


def command_text(args: BlankArgs) -> str:
    """Return the command an act records."""
    where = f"{args.chapter}" if args.page is None else f"{args.chapter}:{args.page}"
    fill = "" if args.fill is None else " --fill " + ",".join(map(str, args.fill))
    if args.points:
        return f"junk blank {where} --shape {' '.join(f'{x},{y}' for x, y in args.points)}{fill}"
    return f"junk blank {where} {','.join(map(str, args.box))}{fill}"


class _Inputs(NamedTuple):
    """What a call reads from the database: the chapter, its series key and layout, the series' badges, the state."""

    chapter: db.Row
    key: str
    layout: str
    badges: dict[str, tuple[db.Row, badges.Badge]]
    state: Json


def state(conn: db.Connection, key: str) -> Json:
    """Return the database part of the digest: the series' active badge decision ids."""
    rows = conn.execute(
        sql.SQL("SELECT id FROM junk_decision WHERE series_key = %s AND kind = 'badge' AND {} ORDER BY id").format(
            store.ACTIVE
        ),
        (key,),
    )
    return [r[0] for r in rows]


def _inputs(conn: db.Connection, args: BlankArgs) -> _Inputs:
    chapter = conn.execute("SELECT * FROM chapter WHERE id = %s", (args.chapter,)).fetchone()
    if chapter is None:
        msg = f"no chapter {args.chapter}"
        raise workflow.Refused(msg)
    series = db.one_row(
        conn,
        "SELECT s.*, sc.layout FROM series s LEFT JOIN series_conversion sc ON sc.series_id = s.id WHERE s.id = %s",
        (chapter["series_id"],),
    )
    if not series["rules_key"]:
        msg = f"chapter {args.chapter}: series {series['id']} has no folder yet: blank once it is admitted"
        raise workflow.Refused(msg)
    if series["layout"] not in ("pages", "strip"):
        msg = f"chapter {args.chapter}: its series' layout is not decided yet"
        raise workflow.Refused(msg)
    if args.page is None and series["layout"] != "strip":
        msg = f"chapter {args.chapter}: a box in strip rows names a strip series' chapter: name CHAPTER:PAGE"
        raise workflow.Refused(msg)
    key = store.series_key(series)
    return _Inputs(chapter, key, series["layout"], _badges(conn, key), state(conn, key))


def _badges(conn: db.Connection, key: str) -> dict[str, tuple[db.Row, badges.Badge]]:
    """Return the series' active badge decisions by badge id, each with its badge (read alone: no store index)."""
    rows = conn.execute(
        sql.SQL("SELECT * FROM junk_decision WHERE series_key = %s AND kind = 'badge' AND {} ORDER BY id").format(
            store.ACTIVE
        ),
        (key,),
    ).fetchall()
    return {store.badge_id(r["key"]): (r, badges.Badge.from_key(r["key"])) for r in rows}


def _download(cfg: config.Config, chapter: db.Row) -> Path:
    """Return the chapter's download here, else its kept copy; Refused when neither is."""
    stored = chapter["download_path"]
    if not stored or workflow.unusable_here(stored) or not chapter["content_digest"]:
        msg = f"chapter {chapter['id']}: it has no download usable on this machine"
        raise workflow.Refused(msg)
    path = config.to_local(cfg, stored)
    with workflow.share_errors():
        if errors.exists(path):
            return path
        kept = retention.find(cfg, path, chapter["content_digest"])
    if kept is None:
        msg = f"chapter {chapter['id']}: its download is gone and no kept copy is found ({stored})"
        raise workflow.Refused(msg)
    return kept


class _Pages(NamedTuple):
    """A chapter's content pages: their download indexes and bytes, the chapter's most common width, their strip lay.

    Pages are kept encoded and decoded 1 at a time (`_decode`): a long strip decoded whole would not fit in memory.
    """

    indexes: list[int]
    raws: list[bytes]
    width: int
    laid: list[strip.LaidPage]


def _decode(chapter: db.Row, raw: bytes) -> np.ndarray:
    """Return a page decoded as the scan decodes it (RGB, composited onto white); Refused when it cannot be."""
    try:
        return np.asarray(images.open_flat(raw)[0].convert("RGB"))
    except band_cut.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"chapter {chapter['id']}: cannot decode a page ({e})"
        raise workflow.Refused(msg) from None


def _pages(cfg: config.Config, chapter: db.Row) -> _Pages:
    """Return the chapter's content pages, encoded, with the strip lay of their sizes; Refused when unreadable."""
    path = _download(cfg, chapter)
    try:
        with zipfile.ZipFile(path) as z:
            names = archive.archive_pages(z.namelist())
            content = strip.content_indexes(names)
            raws = [z.read(names[i]) for i in content]
            sizes = [images.dimensions(r) or images.open_flat(r)[0].size for r in raws]
    except band_cut.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"chapter {chapter['id']}: cannot read its archive ({e})"
        raise workflow.Refused(msg) from None
    if not content:
        msg = f"chapter {chapter['id']}: it has no content page"
        raise workflow.Refused(msg)
    width, laid, _ = strip.strip_layout(sizes)
    return _Pages(content, raws, width, laid)


def _on_page(args: BlankArgs, pages: _Pages) -> tuple[int, images.Box, Points]:
    """Return the named mark's content page (position in pages), its box and shape points in that page's pixels.

    Refused for a page that is no content page, or strip rows not inside 1 page.
    """
    x0, y0, x1, y1 = args.box
    if args.page is not None:
        if args.page not in pages.indexes:
            msg = f"chapter {args.chapter}: page {args.page} is no content page (0..{max(pages.indexes)}, covers aside)"
            raise workflow.Refused(msg)
        return pages.indexes.index(args.page), args.box, args.points
    if x1 > pages.width:
        msg = f"chapter {args.chapter}: columns {x0}:{x1} pass the strip's width {pages.width}"
        raise workflow.Refused(msg)
    for n, lp in enumerate(pages.laid):
        if lp["top"] <= y0 and y1 <= lp["top"] + lp["th"]:
            scale = lp["w"] / pages.width
            if args.points:
                points = tuple(  # clamped: rounding may reach the page's own width or height
                    (min(lp["w"] - 1, round(x * scale)), min(lp["h"] - 1, round((y - lp["top"]) * scale)))
                    for x, y in args.points
                )
                return n, _bounds(points), points
            return (
                n,
                (
                    round(x0 * scale),
                    round((y0 - lp["top"]) * scale),
                    round(x1 * scale),
                    round((y1 - lp["top"]) * scale),
                ),
                (),
            )
    msg = f"chapter {args.chapter}: rows {y0}:{y1} do not lie inside 1 page of the strip: name CHAPTER:PAGE"
    raise workflow.Refused(msg)


class _Plan(NamedTuple):
    """A proposal: its inputs, badge, named page, box and shape, matches by content page, tiles and digest.

    tiles: each match before and after it is blanked (page_tiles), labelled.
    """

    inputs: _Inputs
    badge: badges.Badge
    rgb: np.ndarray  # the named page, decoded
    page: int
    box: images.Box
    points: Points
    found: list[badges.Finds]
    tiles: list[tuple[str, Image.Image]]
    digest: str


def _plan(cfg: config.Config, args: BlankArgs) -> tuple[_Plan, _Pages]:
    with db.read_only_snapshot(cfg) as conn:
        inp = _inputs(conn, args)
    pages = _pages(cfg, inp.chapter)
    n, box, points = _on_page(args, pages)
    rgb = _decode(inp.chapter, pages.raws[n])
    try:
        badge = (
            badges.make_shape(rgb, points, pages.width, args.fill)
            if points
            else badges.make(rgb, box, pages.width, args.fill)
        )
    except ValueError as e:
        msg = f"chapter {args.chapter}: {e}"
        raise workflow.Refused(msg) from None
    key = badge.key_text()
    finds = badges.find(rgb, [badge], pages.width)
    own = [m for m in finds.matches if badges.overlaps(m.tight, box)]
    if not own:
        msg = (
            f"chapter {args.chapter}: the mark is not found again inside its own box: name a box tight around the"
            " mark alone, on a background of 1 colour"
        )
        if any(badges.overlaps(m.tight, box) for m in finds.skipped):
            msg = (
                f"chapter {args.chapter}: the shape lies on art here (ring under {round(100 * badges.RING_MIN)}%):"
                " name it where it lies on a plain ground, or give --fill"
            )
        elif points:
            msg = (
                f"chapter {args.chapter}: the shape is not found again on its own page: trace it closer around the mark"
            )
        raise workflow.Refused(msg)
    held = list(inp.badges.values())
    old = badges.find(rgb, [b for _, b in held], pages.width)
    for m in [*old.matches, *old.skipped]:
        if any(badges.footprint_overlaps(m, o) for o in own):
            msg = (
                f"chapter {args.chapter}: badge decision {held[m.badge][0]['id']} already blanks this mark:"
                " junk undo its act first to name it anew (another box, shape or --fill)"
            )
            raise workflow.Refused(msg)
    found: list[badges.Finds] = []
    tiles: list[tuple[str, Image.Image]] = []
    for i, r in enumerate(pages.raws):
        page_rgb = rgb if i == n else _decode(inp.chapter, r)
        found.append(badges.find(page_rgb, [badge], pages.width))
        own_page = pages.indexes[i]
        tiles.extend(
            page_tiles(
                f"page {own_page}",
                page_rgb,
                [badges.as_found("", own_page, m) for m in found[-1].matches],
                [badges.as_found("", own_page, m) for m in found[-1].skipped],
            )
        )
    form: Json = ["blank", args.chapter, pages.indexes[n], list(box), key]
    if points:
        form.append([[x, y] for x, y in points])
    value: Json = [form, inp.state, [args.chapter, inp.chapter["content_digest"]]]
    digest = hashlib.sha256(chains.text(value).encode()).hexdigest()[: cut.DIGEST_HEX]
    return _Plan(inp, badge, rgb, pages.indexes[n], box, points, found, tiles, digest), pages


def _outline(draw: ImageDraw.ImageDraw, m: badges.Match, colour: tuple[int, int, int]) -> None:
    """Draw a match's paint: its blank mask's outline for a flat mask, else its blank box."""
    if m.flat and m.mask is not None:
        mask = images.mask_of(m.mask, m.box).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            pts = [(int(p[0][0]) + m.box[0], int(p[0][1]) + m.box[1]) for p in c]
            if len(pts) > 1:
                draw.line([*pts, pts[0]], fill=colour, width=3)
        return
    draw.rectangle((m.box[0], m.box[1], m.box[2] - 1, m.box[3] - 1), outline=colour, width=3)


def _sheet(rgb: np.ndarray, box: images.Box, points: Points, finds: badges.Finds) -> Image.Image:
    """Return the page with the named mark and its matches drawn, scaled to SHEET_H at most.

    The named box or polygon green, each match's paint red, each skipped match's box orange.
    """
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    for m in finds.matches:
        _outline(draw, m, FOUND)
    for m in finds.skipped:
        draw.rectangle((m.tight[0], m.tight[1], m.tight[2] - 1, m.tight[3] - 1), outline=SKIPPED, width=3)
    if points:
        draw.line([*points, points[0]], fill=NAMED, width=2)
    else:
        draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline=NAMED, width=2)
    scale = min(1.0, SHEET_H / im.height)
    return im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))))


def unit_pair(rgb: np.ndarray, m: badges.Found, *, painted: bool = True) -> Image.Image:
    """Return the match's surroundings before (left) and after (right) it is blanked, as a logo candidate's unit is.

    painted False (a skipped match): the right is the left, unchanged.
    """
    x0, y0, x1, y1 = m["box"]
    h, w = rgb.shape[:2]
    pad = 2 * badges.PAD + 10
    crop = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
    before = Image.fromarray(rgb).crop(crop)
    after = (
        Image.fromarray(images.paint_blank(rgb, m["box"], m["fill"], m["mask"], flat=m["flat"])).crop(crop)
        if painted
        else before
    )
    pair = Image.new("RGB", (2 * before.width + 4, before.height), "white")
    pair.paste(before, (0, 0))
    pair.paste(after, (before.width + 4, 0))
    return pair


def page_tiles(
    label: str, rgb: np.ndarray, hits: Sequence[badges.Found], skipped: Sequence[badges.Found]
) -> list[tuple[str, Image.Image]]:
    """Return a page's matches as labelled before/after tiles (unit_pair): blanked ones, then skipped ones."""
    return [
        *((f"{label} {badges.paint_text(m['fill'], m['mask'], flat=m['flat'])}", unit_pair(rgb, m)) for m in hits),
        *(
            (f"{label} skipped on art, ring {round(100 * m['ring_frac'])}%", unit_pair(rgb, m, painted=False))
            for m in skipped
        ),
    ]


def matches_sheet(tiles: Sequence[tuple[str, Image.Image]]) -> Image.Image:
    """Return a grid of labelled tiles, TILE_COLUMNS a row, each scaled to TILE_W wide at most (a matches sheet)."""
    scaled = [
        (
            label,
            im.resize((round(im.width * s), max(1, round(im.height * s))))
            if (s := min(1.0, TILE_W / im.width)) < 1
            else im,
        )
        for label, im in tiles
    ]
    rows = [scaled[i : i + TILE_COLUMNS] for i in range(0, len(scaled), TILE_COLUMNS)] or [[]]
    heights = [LABEL_H + max((im.height for _, im in row), default=0) for row in rows]
    sheet = Image.new("RGB", (TILE_COLUMNS * (TILE_W + 8), sum(heights) + 4), "white")
    draw = ImageDraw.Draw(sheet)
    y = 0
    for row, rh in zip(rows, heights, strict=True):
        for c, (label, im) in enumerate(row):
            x = c * (TILE_W + 8)
            draw.text((x + 2, y + 2), label, fill=(0, 0, 0))
            sheet.paste(im, (x, y + LABEL_H))
        y += rh
    return sheet


def _lines(args: BlankArgs, plan: _Plan, pages: _Pages) -> list[str]:
    total = sum(len(f.matches) for f in plan.found)
    skipped = sum(len(f.skipped) for f in plan.found)
    on = (
        ", ".join(f"page {i} ({len(f.matches)})" for i, f in zip(pages.indexes, plan.found, strict=True) if f.matches)
        or "none"
    )
    off = ", ".join(f"page {i} ({len(f.skipped)})" for i, f in zip(pages.indexes, plan.found, strict=True) if f.skipped)
    n = pages.indexes.index(plan.page)
    fills = "; ".join(
        f"box {','.join(map(str, m.box))} {badges.paint_text(m.fill, m.mask, flat=m.flat)}"
        f" ring {round(100 * m.ring_frac)}%"
        for m in plan.found[n].matches
    )
    th, tw = plan.badge.luma.shape
    kind = "shape" if plan.points else "badge"
    fill = "the ring around each match" if args.fill is None else ",".join(map(str, args.fill))
    named = f"chapter {args.chapter} page {plan.page}: {kind} {tw}x{th} px at chapter width {plan.badge.width}"
    return [
        f"{named}, fill {fill}",
        f"found {total} times in the chapter: {on}",
        *([f"skipped on art {skipped} times: {off}"] if skipped else []),
        f"on page {plan.page}: {fills}",
    ]


def propose(cfg: config.Config, args: BlankArgs) -> list[str]:
    """Propose a badge, writing only its sheets; return the lines to print with its digest."""
    plan, pages = _plan(cfg, args)
    n = pages.indexes.index(plan.page)
    with cut.workspace(cfg) as work:
        path = work / f"blank-{args.chapter}-{plan.page}.png"
        _sheet(plan.rgb, plan.box, plan.points, plan.found[n]).save(path)
        tiles = work / f"blank-{args.chapter}-{plan.page}-matches.png"
        matches_sheet(plan.tiles).save(tiles)
    return [
        *_lines(args, plan, pages),
        f"sheet: {path}",
        f"matches: {tiles}",
        f"digest: {plan.digest} (record it with --record DIGEST)",
    ]


def _check_state(conn: db.Connection, inp: _Inputs, given: str) -> None:
    """Refuse a record whose series' badge decisions changed since its proposal was built."""
    if state(conn, inp.key) != inp.state:
        msg = f"stale: the inputs of digest {given} changed (a badge decision of the series changed since)"
        raise workflow.Refused(msg)


def record(cfg: config.Config, conn: db.Connection, args: BlankArgs, given: str) -> tuple[int, list[str]]:
    """Record a proposal in 1 act when its digest is still `given`; return (the act, the lines to print).

    The proposal is built again; its images are written to decided/ first (removed again when the write fails); inside
    the transaction the series' badges are read again.
    """
    plan, pages = _plan(cfg, args)
    if plan.digest != given:
        msg = f"stale: the inputs digest is {plan.digest} now, not {given}"
        raise workflow.Refused(msg)
    inp, key = plan.inputs, plan.badge.key_text()
    n = pages.indexes.index(plan.page)
    mine = next(m for m in plan.found[n].matches if badges.overlaps(m.tight, plan.box))
    info: candidates.CandidateInfo = {
        "series": inp.key,
        "kind": "badge",
        "reason": SOURCE,
        "text": "",
        "chapters": 1,
        "chapter": args.chapter,
        "position": {"page": plan.page, "box": list(mine.box)},
    }
    name = candidates.decided_folder_name(inp.key, "badge", key, f"c{args.chapter}-{uuid.uuid4().hex[:8]}")
    with workflow.share_errors():
        written = candidates.write_decided_images(
            cfg,
            name,
            unit_pair(plan.rgb, badges.as_found("", plan.page, mine)),
            _sheet(plan.rgb, plan.box, plan.points, plan.found[n]),
            info,
        )
    try:
        with db.transaction(conn):
            _check_state(conn, inp, given)
            at = db.now(conn)
            act = store.new_act(conn, command_text(args), at)
            decision: store.Decision = {
                "series_key": inp.key,
                "kind": "badge",
                "key": key,
                "verdict": "junk",
                "decider": "human",
                "decided_at": at,
                "source": SOURCE,
                "images": name,
            }
            (decision_id,) = store.write(conn, [decision], act)
    except BaseException:
        shutil.rmtree(written, ignore_errors=True)
        raise
    return act, [
        f"chapter {args.chapter} page {plan.page}: badge decision {decision_id} recorded",
        f"junk act {act}: undo it with junk undo {act}",
        f"the series' chapters at junk are scanned again; published files: rewrite sweep {inp.chapter['series_id']}",
    ]
