"""`junk blank` (SPEC "Junk decisions", Units and Decision commands): a person names a mark's box; a badge decision.

A badge is a small mark (an aggregator's or scanlator's logo) a band crop or a page drop cannot remove without the art
around it: the junk scan finds it again on every chapter of its series and the chapter edit blanks each match: inpainted
under its blank mask on art, else filled flat with its ring's colour or the badge's fill override (junk.badges).

- `junk blank CHAPTER:PAGE X0,Y0,X1,Y1 [--fill R,G,B]`: the box in the pixels of the chapter's page PAGE (from 0 in
  archive order); a page or strip series.
- `junk blank CHAPTER X0,Y0,X1,Y1 [--fill R,G,B]`: the box in the strip's rows at its most common page width, inside 1
  page (a strip series).

Without --record: a proposal: the badge made of the box (badges.make), the chapter's pages searched for it, a sheet of
the named page with the box (green) and every match on it (red), and a digest. `--record DIGEST` with the same
arguments: when the digest is unchanged, the badge decision written in 1 act with its kept images (decided/); every
scan of the series is then stale (workflow.SCANNED) and is made again. The chapter is any of the series' chapters
whose download, or its kept copy (retention.find), is here. Every database read is in 1 read-only snapshot, ended
before the download is read.
"""

import hashlib
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from manga_pipeline import archive, config, db, errors, images, retention, strip, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import badges, band_cut, candidates, chains, cut, store
from manga_pipeline.replies import Json

FORM_PARTS = 2  # CHAPTER:PAGE
BOX_PARTS = 4  # X0,Y0,X1,Y1
SHEET_H = 1400  # a sheet's height at most (px)
NAMED = (0, 200, 0)  # the named box's outline
FOUND = (255, 0, 0)  # a match's outline
SOURCE = "junk blank"


class BlankArgs(NamedTuple):
    """`junk blank`'s arguments: the chapter, its page (None: the box is in strip rows), the box, the fill override."""

    chapter: int
    page: int | None
    box: images.Box
    fill: tuple[int, int, int] | None


def parse(where: str, box: str, fill: str | None) -> BlankArgs:
    """Return `junk blank`'s arguments; workflow.Refused for malformed ones."""
    parts = where.split(":")
    if len(parts) > FORM_PARTS or not all(p.isdecimal() for p in parts):
        msg = f"junk blank takes CHAPTER:PAGE or CHAPTER, got {where}"
        raise workflow.Refused(msg)
    corners = box.split(",")
    if len(corners) != BOX_PARTS or not all(c.isdecimal() for c in corners):
        msg = f"junk blank takes a box X0,Y0,X1,Y1, got {box}"
        raise workflow.Refused(msg)
    x0, y0, x1, y1 = (int(c) for c in corners)
    if x1 <= x0 or y1 <= y0:
        msg = f"box {box}: its right and bottom are past its left and top"
        raise workflow.Refused(msg)
    try:
        colour = None if fill is None else badges.parse_fill(fill)
    except ValueError as e:
        raise workflow.Refused(str(e)) from None
    page = int(parts[1]) if len(parts) == FORM_PARTS else None
    return BlankArgs(int(parts[0]), page, (x0, y0, x1, y1), colour)


def command_text(args: BlankArgs) -> str:
    """Return the command an act records."""
    where = f"{args.chapter}" if args.page is None else f"{args.chapter}:{args.page}"
    fill = "" if args.fill is None else " --fill " + ",".join(map(str, args.fill))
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


def _on_page(args: BlankArgs, pages: _Pages) -> tuple[int, images.Box]:
    """Return the named box's content page (position in pages) and its box in that page's pixels; Refused otherwise."""
    x0, y0, x1, y1 = args.box
    if args.page is not None:
        if args.page not in pages.indexes:
            msg = f"chapter {args.chapter}: page {args.page} is no content page (0..{max(pages.indexes)}, covers aside)"
            raise workflow.Refused(msg)
        return pages.indexes.index(args.page), args.box
    for n, lp in enumerate(pages.laid):
        if lp["top"] <= y0 and y1 <= lp["top"] + lp["th"]:
            scale = lp["w"] / pages.width
            return n, (
                round(x0 * scale),
                round((y0 - lp["top"]) * scale),
                round(x1 * scale),
                round((y1 - lp["top"]) * scale),
            )
    msg = f"chapter {args.chapter}: rows {y0}:{y1} do not lie inside 1 page of the strip: name CHAPTER:PAGE"
    raise workflow.Refused(msg)


class _Plan(NamedTuple):
    """A proposal: its inputs, the badge, the named page and box, the matches by content page, the digest."""

    inputs: _Inputs
    badge: badges.Badge
    rgb: np.ndarray  # the named page, decoded
    page: int
    box: images.Box
    found: list[list[badges.Match]]
    digest: str


def _plan(cfg: config.Config, args: BlankArgs) -> tuple[_Plan, _Pages]:
    with db.read_only_snapshot(cfg) as conn:
        inp = _inputs(conn, args)
    pages = _pages(cfg, inp.chapter)
    n, box = _on_page(args, pages)
    rgb = _decode(inp.chapter, pages.raws[n])
    try:
        badge = badges.make(rgb, box, pages.width, args.fill)
    except ValueError as e:
        msg = f"chapter {args.chapter}: {e}"
        raise workflow.Refused(msg) from None
    key = badge.key_text()
    own = [m for m in badges.find(rgb, [badge], pages.width) if badges.overlaps(m.tight, box)]
    if not own:
        msg = (
            f"chapter {args.chapter}: the mark is not found again inside its own box: name a box tight around the"
            " mark alone, on a background of 1 colour"
        )
        raise workflow.Refused(msg)
    held = list(inp.badges.values())
    for m in badges.find(rgb, [b for _, b in held], pages.width):
        if any(badges.overlaps(m.tight, o.tight) for o in own):
            msg = (
                f"chapter {args.chapter}: badge decision {held[m.badge][0]['id']} already blanks this mark:"
                " junk undo its act first to name it anew (another box or --fill)"
            )
            raise workflow.Refused(msg)
    found = [
        badges.find(rgb if i == n else _decode(inp.chapter, r), [badge], pages.width) for i, r in enumerate(pages.raws)
    ]
    form: Json = ["blank", args.chapter, pages.indexes[n], list(box), key]
    value: Json = [form, inp.state, [args.chapter, inp.chapter["content_digest"]]]
    digest = hashlib.sha256(chains.text(value).encode()).hexdigest()[: cut.DIGEST_HEX]
    return _Plan(inp, badge, rgb, pages.indexes[n], box, found, digest), pages


def _sheet(rgb: np.ndarray, box: images.Box, found: list[badges.Match]) -> Image.Image:
    """Return the page with the named box (green) and each match's blank box (red), scaled to SHEET_H at most."""
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    for m in found:
        draw.rectangle((m.box[0], m.box[1], m.box[2] - 1, m.box[3] - 1), outline=FOUND, width=3)
    draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline=NAMED, width=2)
    scale = min(1.0, SHEET_H / im.height)
    return im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))))


def _unit(rgb: np.ndarray, m: badges.Match) -> Image.Image:
    """Return the match's surroundings before (left) and after (right) it is blanked, as a logo candidate's unit is."""
    x0, y0, x1, y1 = m.box
    h, w = rgb.shape[:2]
    pad = 2 * badges.PAD + 10
    crop = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
    before = Image.fromarray(rgb).crop(crop)
    after = Image.fromarray(images.paint_blank(rgb, m.box, m.fill, m.mask)).crop(crop)
    pair = Image.new("RGB", (2 * before.width + 4, before.height), "white")
    pair.paste(before, (0, 0))
    pair.paste(after, (before.width + 4, 0))
    return pair


def _lines(args: BlankArgs, plan: _Plan, pages: _Pages) -> list[str]:
    total = sum(len(f) for f in plan.found)
    on = ", ".join(f"page {i} ({len(f)})" for i, f in zip(pages.indexes, plan.found, strict=True) if f) or "none"
    n = pages.indexes.index(plan.page)
    fills = "; ".join(
        f"box {','.join(map(str, m.box))} {badges.paint_text(m.fill, m.mask)} ring {round(100 * m.ring_frac)}%"
        for m in plan.found[n]
    )
    th, tw = plan.badge.luma.shape
    fill = "the ring around each match" if args.fill is None else ",".join(map(str, args.fill))
    return [
        f"chapter {args.chapter} page {plan.page}: badge {tw}x{th} px at chapter width {plan.badge.width}, fill {fill}",
        f"found {total} times in the chapter: {on}",
        f"on page {plan.page}: {fills}",
    ]


def propose(cfg: config.Config, args: BlankArgs) -> list[str]:
    """Propose a badge, writing only its sheet; return the lines to print with its digest."""
    plan, pages = _plan(cfg, args)
    n = pages.indexes.index(plan.page)
    with cut.workspace(cfg) as work:
        path = work / f"blank-{args.chapter}-{plan.page}.png"
        _sheet(plan.rgb, plan.box, plan.found[n]).save(path)
    return [*_lines(args, plan, pages), f"sheet: {path}", f"digest: {plan.digest} (record it with --record DIGEST)"]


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
    mine = next(m for m in plan.found[n] if badges.overlaps(m.tight, plan.box))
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
            cfg, name, _unit(plan.rgb, mine), _sheet(plan.rgb, plan.box, plan.found[n]), info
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
