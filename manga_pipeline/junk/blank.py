"""`junk blank` (SPEC "Junk decisions", decision commands): remembered paint templates on `decision`.

- `junk blank CHAPTER:PAGE X0,Y0,X1,Y1 [--fill R,G,B] [--infill] [--solid] [--resolves ID]`
  `[--record DIGEST | --apply-if-clean]`
- `junk blank CHAPTER X0,Y0,X1,Y1 [--fill R,G,B] [--infill] [--solid] [--resolves ID]`
  `[--record DIGEST | --apply-if-clean]` (strip rows, 1 page)
- `junk blank CHAPTER[:PAGE] --shape X,Y X,Y X,Y... [--fill R,G,B] [--infill] [--solid] [--resolves ID]`
  `[--record DIGEST | --apply-if-clean]`

`--infill` is always solid and cannot be combined with `--fill`; inside `junk resolve`, `--infill --apply-if-clean`
requires a prior preview sheet before recording. Writes `found_by='search'` decisions with
`geometry={"kind": "paint", "fill": ..., "shape": ..., "infill": ...}` (plus `"solid": true` when solid) via
`decision_store.upsert` and snapshots under `<paths.candidates>/decided/` via `question_store.write_decided_images`.
Overlap refusal is scoped strictly to active `tpl.kind == "paint"` templates of the series. Only the matches a proposal
wins against those templates count: on the sheets, in the printed totals and for `reach`.
"""

import hashlib
import json
import shutil
import uuid
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from manga_pipeline import archive, config, db, errors, images, inpaint, strip, workflow
from manga_pipeline.junk import badges, cut, decision_store, groups, outcome, question_store, reach, resolver_store
from manga_pipeline.replies import Json

FORM_PARTS = 2  # CHAPTER:PAGE
BOX_PARTS = 4  # X0,Y0,X1,Y1
POINT_PARTS = 2  # X,Y
SHEET_H = 1400  # a sheet's height at most (px)
NAMED = (0, 200, 0)  # the named box's outline
FOUND = (255, 0, 0)  # a match's outline
SKIPPED = (255, 140, 0)  # a skipped match's outline
TILE_W = 480  # a flat matches sheet's tile width at most (px)
TILE_COLUMNS = 3  # a flat matches sheet's tiles per row
INFILL_PREVIEW_PAD = 48  # px surrounding page context around infill previews
INFILL_TILE_W = 960  # px: infill matches sheets keep 1:1 native scale up to this width
LABEL_H = 18  # px above each tile for its label
SOURCE = "junk blank"

type Points = tuple[tuple[int, int], ...]


class BlankArgs(NamedTuple):
    """`junk blank`'s arguments: target id, page, box, polygon points, fill, infill, solid, resolves, file flag."""

    chapter: int
    page: int | None
    box: images.Box
    points: Points
    fill: tuple[int, int, int] | None
    infill: bool = False
    solid: bool = False
    resolves: int | None = None
    is_file: bool = False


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


class BlankOptions(NamedTuple):
    """Optional flags for `blank.parse`."""

    infill: bool = False
    solid: bool = False
    resolves: int | None = None
    is_file: bool = False


def parse(
    where: str,
    box: str | None,
    shape: Sequence[str] | None,
    fill: str | None,
    options: BlankOptions | None = None,
) -> BlankArgs:
    """Return `junk blank`'s arguments; workflow.Refused for malformed ones."""
    opt = BlankOptions() if options is None else options
    parts = where.split(":")
    if len(parts) > FORM_PARTS or not all(p.isdecimal() for p in parts):
        noun = "FILE" if opt.is_file else "CHAPTER"
        msg = f"junk blank takes {noun}:PAGE or {noun}, got {where}"
        raise workflow.Refused(msg)
    named, points = _parse_mark(box, shape)
    try:
        colour = None if fill is None else badges.parse_fill(fill)
    except ValueError as e:
        raise workflow.Refused(str(e)) from None
    if opt.resolves is not None and opt.resolves <= 0:
        msg = f"--resolves must be a positive decision id, got {opt.resolves}"
        raise workflow.Refused(msg)
    if opt.infill and colour is not None:
        msg = "junk blank --infill cannot be combined with --fill"
        raise workflow.Refused(msg)
    if opt.solid and colour is None and not opt.infill:
        msg = "junk blank --solid requires --infill or --fill"
        raise workflow.Refused(msg)
    page = int(parts[1]) if len(parts) == FORM_PARTS else None
    return BlankArgs(
        int(parts[0]),
        page,
        named,
        points,
        colour,
        infill=opt.infill,
        solid=opt.solid,
        resolves=opt.resolves,
        is_file=opt.is_file,
    )


def command_text(args: BlankArgs) -> str:
    """Return the command an act records."""
    flag = "--file " if args.is_file else ""
    where = f"{args.chapter}" if args.page is None else f"{args.chapter}:{args.page}"
    fill = "" if args.fill is None else " --fill " + ",".join(map(str, args.fill))
    inf = " --infill" if args.infill else ""
    sol = " --solid" if args.solid else ""
    res = "" if args.resolves is None else f" --resolves {args.resolves}"
    if args.points:
        return f"junk blank {flag}{where} --shape {' '.join(f'{x},{y}' for x, y in args.points)}{fill}{inf}{sol}{res}"
    return f"junk blank {flag}{where} {','.join(map(str, args.box))}{fill}{inf}{sol}{res}"


class _Inputs(NamedTuple):
    """What a call reads from the database: target, series key, layout, paint templates, state, pub_fallback.

    paints: the series' active paint templates, in template-id order as a scan searches them.
    """

    chapter: db.Row
    key: str
    layout: str
    paints: dict[str, decision_store.SearchTemplate]
    state: Json
    pub_fallback: db.Row | None = None


def state(conn: db.Connection, key: str) -> Json:
    """Return the database part of the digest: the series' active paint search template decision ids."""
    tpls = decision_store.Decisions(conn, key).search_templates()
    return sorted(t.decision.id for t in tpls.values() if t.kind == "paint")


def _check_resolver_args(conn: db.Connection, args: BlankArgs) -> None:
    """Refuse `--fill` (and `--infill` on `ml` decisions) inside `junk resolve` (SPEC "Junk decisions")."""
    if resolver_store.active_resolve() is None:
        return
    if args.fill is not None:
        msg = "blank --fill is refused inside junk resolve: use plain blank on flat ground or --infill on art"
        raise workflow.Refused(msg)
    if args.infill and cut.resolve_determiner(conn, args.resolves) == decision_store.ML:
        msg = "infill is refused for ML-determined decisions"
        raise workflow.Refused(msg)


def _inputs(conn: db.Connection, args: BlankArgs) -> _Inputs:
    target, series, layout, pub_fallback = cut.load_target(conn, args.chapter, is_file=args.is_file, verb="blank")
    label = cut.target_label(args.chapter, is_file=args.is_file)
    if args.page is None and layout != "strip":
        noun = "FILE" if args.is_file else "CHAPTER"
        msg = f"{label}: a box in strip rows names a strip series' target: name {noun}:PAGE"
        raise workflow.Refused(msg)
    key = decision_store.series_key(series)
    if args.resolves is not None:
        resolved = decision_store.get(conn, args.resolves)
        if resolved is None or not resolved.active or resolved.series_key != key:
            msg = f"{label}: --resolves {args.resolves} is not an active decision of series {key}"
            raise workflow.Refused(msg)
    _check_resolver_args(conn, args)
    all_tpls = decision_store.Decisions(conn, key).search_templates()
    paints = {tid: t for tid, t in sorted(all_tpls.items()) if t.kind == "paint"}
    return _Inputs(target, key, layout, paints, state(conn, key), pub_fallback)


def _download(cfg: config.Config, target: db.Row, pub_fallback: db.Row | None, *, is_file: bool) -> Path:
    """Return the target's CBZ here (download, retention, or published file); Refused when none is usable."""
    with workflow.share_errors():
        path = cut.resolve_target_cbz(cfg, target, pub_fallback, is_file=is_file)
    if path is None:
        label = cut.target_label(int(target["id"]), is_file=is_file)
        msg = f"{label}: no usable download, retention original, or published file found"
        raise workflow.Refused(msg)
    return path


class _Pages(NamedTuple):
    """A chapter's content pages: download indexes, raw bytes, modal width, strip layout."""

    indexes: list[int]
    raws: list[bytes]
    width: int
    laid: list[strip.LaidPage]


def _decode(label: str, raw: bytes) -> np.ndarray:
    """Return a page decoded as the scan decodes it (RGB, composited onto white); Refused when it cannot be."""
    try:
        return np.asarray(images.open_flat(raw)[0].convert("RGB"))
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"{label}: cannot decode a page ({e})"
        raise workflow.Refused(msg) from None


def _pages(cfg: config.Config, target: db.Row, pub_fallback: db.Row | None, *, is_file: bool) -> tuple[Path, _Pages]:
    """Return `(cbz_path, _Pages)` for the target's content pages; Refused when unreadable."""
    label = cut.target_label(int(target["id"]), is_file=is_file)
    path = _download(cfg, target, pub_fallback, is_file=is_file)
    try:
        with zipfile.ZipFile(path) as z:
            names = archive.archive_pages(z.namelist())
            content = strip.content_indexes(names)
            raws = [z.read(names[i]) for i in content]
            sizes = [images.dimensions(r) or images.open_flat(r)[0].size for r in raws]
    except images.DECODE_ERRORS as e:
        if errors.is_share_error(e):
            raise
        msg = f"{label}: cannot read its archive ({e})"
        raise workflow.Refused(msg) from None
    if not content:
        msg = f"{label}: it has no content page"
        raise workflow.Refused(msg)
    width, laid, _ = strip.strip_layout(sizes)
    return path, _Pages(content, raws, width, laid)


def _on_page(args: BlankArgs, pages: _Pages) -> tuple[int, images.Box, Points]:
    """Return content page index in `pages`, box, and shape points in that page's pixels."""
    label = cut.target_label(args.chapter, is_file=args.is_file)
    x0, y0, x1, y1 = args.box
    if args.page is not None:
        if args.page not in pages.indexes:
            msg = f"{label}: page {args.page} is no content page (0..{max(pages.indexes)}, covers aside)"
            raise workflow.Refused(msg)
        return pages.indexes.index(args.page), args.box, args.points
    if x1 > pages.width:
        msg = f"{label}: columns {x0}:{x1} pass the strip's width {pages.width}"
        raise workflow.Refused(msg)
    for n, lp in enumerate(pages.laid):
        if lp["top"] <= y0 and y1 <= lp["top"] + lp["th"]:
            scale = lp["w"] / pages.width
            if args.points:
                points = tuple(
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
    noun = "FILE" if args.is_file else "CHAPTER"
    msg = f"{label}: rows {y0}:{y1} do not lie inside 1 page of the strip: name {noun}:PAGE"
    raise workflow.Refused(msg)


class InfillPreview(NamedTuple):
    """Optional LaMa preview settings for `page_tiles`."""

    inpainter: images.Inpainter
    badge: badges.Badge


class _Proposed(NamedTuple):
    """A proposed badge among the series' paint templates, as a scan lists them once it is recorded.

    listed: all their badges and the proposed one, in template-id order; place: its index there; infill: whether it
    infills on art.
    """

    badge: badges.Badge
    listed: list[badges.Badge]
    place: int
    infill: bool


class _Plan(NamedTuple):
    """A proposal: inputs, badge (new), named page, box, shape, matches by content page, and digest."""

    inputs: _Inputs
    new: _Proposed
    rgb: np.ndarray
    page: int
    box: images.Box
    points: Points
    found: list[badges.Finds]
    digest: str
    summary: cut.CheckSummary | None = None


def _pick_own_match(
    args: BlankArgs,
    rgb: np.ndarray,
    box: images.Box,
    badge: badges.Badge,
    finds: badges.Finds,
) -> badges.Match:
    own = [m for m in finds.matches if badges.overlaps(m.tight, box)]
    if own:
        return own[0]
    skipped_own = [m for m in finds.skipped if badges.overlaps(m.tight, box)]
    if skipped_own:
        if args.infill:
            m = skipped_own[0]
            if not outcome.paint_mask_covers_search(m.mask, m.box, badge.mask, m.tight):
                msg = f"chapter {args.chapter}: --infill refused (paint mask does not cover search mask)"
                raise workflow.Refused(msg)
            ok, why = outcome.infill_safety(rgb, m.box, m.mask)
            if not ok:
                msg = f"chapter {args.chapter}: --infill refused ({why})"
                raise workflow.Refused(msg)
            return m
        give = "or give --infill" if resolver_store.active_resolve() is not None else "or give --fill or --infill"
        msg = (
            f"chapter {args.chapter}: the mark lies on art here (ring under {round(100 * badges.RING_MIN)}%):"
            f" name it where it lies on a plain ground, {give}"
        )
        raise workflow.Refused(msg)
    if args.points:
        msg = f"chapter {args.chapter}: the shape is not found again on its own page: trace it closer around the mark"
        raise workflow.Refused(msg)
    msg = (
        f"chapter {args.chapter}: the mark is not found again inside its own box: name a box tight around the"
        " mark alone, on a background of 1 colour"
    )
    raise workflow.Refused(msg)


def _proposed(badge: badges.Badge, held: Sequence[decision_store.SearchTemplate], *, infill: bool) -> _Proposed:
    """Return the proposed badge among `held` (in template-id order)."""
    new_id = decision_store.search_template_id(badges.search_key(badge))
    place = sum(t.template_id < new_id for t in held)
    listed = [t.badge for t in held]
    return _Proposed(badge, [*listed[:place], badge, *listed[place:]], place, infill)


def _won(rgb: np.ndarray, new: _Proposed, width: int) -> badges.Finds:
    """Return the proposed badge's matches on a page that it wins against the series' other paint templates."""
    alone = badges.find(rgb, [new.badge], width)
    if len(new.listed) == 1 or not (alone.matches or alone.skipped):
        return alone
    beside = badges.find(rgb, new.listed, width)
    return badges.Finds(
        [m for m in beside.matches if m.badge == new.place],
        [m for m in beside.skipped if m.badge == new.place],
    )


def _keeps(rgb: np.ndarray, new: _Proposed, tpl: decision_store.SearchTemplate, own: badges.Match) -> bool:
    """Return whether the proposed badge takes its `own` mark when searched beside template `tpl` alone."""
    won = _won(rgb, _proposed(new.badge, [tpl], infill=new.infill), new.badge.width)
    return any(badges.footprint_overlaps(m, own) for m in [*won.matches, *won.skipped])


def _check_paint_overlap(args: BlankArgs, inp: _Inputs, rgb: np.ndarray, new: _Proposed, own: badges.Match) -> None:
    """Refuse a badge whose own match a paint template of the series already covers, covers partly or skips on art.

    Outside `junk resolve`, a solid badge may stand beside solid templates that cover its mark only partly, when it
    wins the mark against them (`_won`).
    """
    badge = new.badge
    held = list(inp.paints.values())
    if not held:
        return
    label = cut.target_label(args.chapter, is_file=args.is_file)
    in_resolve = resolver_store.active_resolve() is not None
    old = badges.find(rgb, [t.badge for t in held], badge.width)
    candidates = [*((m, True) for m in old.matches), *((m, False) for m in old.skipped)]
    partial: dict[int, decision_store.SearchTemplate] = {}
    for m, is_match in candidates:
        if not badges.footprint_overlaps(m, own):
            continue
        tpl = held[m.badge]
        can_cover = is_match or (
            tpl.infill
            and tpl.decision.determiner != decision_store.ML
            and outcome.paint_mask_covers_search(m.mask, m.box, tpl.badge.mask, m.tight)
            and outcome.infill_safety(rgb, m.box, m.mask)[0]
        )
        covers = bool(m.mask) and outcome.paint_mask_covers_search(m.mask, m.box, badge.mask, own.tight)
        if can_cover and covers:
            tail = (
                "" if in_resolve else ": undo its act first to name it anew (another box, shape, --fill, or --infill)"
            )
            msg = f"{label}: paint decision {tpl.decision.id} already blanks this mark{tail}"
        elif can_cover:
            bx0, by0, bx1, by1 = m.box
            tail = "" if in_resolve else ": undo its act first to replace it"
            msg = (
                f"{label}: paint decision {tpl.decision.id} overlaps this mark only partially"
                f" (covers {bx0},{by0},{bx1},{by1}){tail}"
            )
            if tpl.badge.solid and badge.solid and not in_resolve:
                partial[m.badge] = tpl
                continue
        else:
            tail = "" if in_resolve else ": undo its act first to replace it"
            msg = f"{label}: paint decision {tpl.decision.id} matches this mark but skips it on art{tail}"
        raise workflow.Refused(msg)
    takers = [t.decision.id for t in partial.values() if not _keeps(rgb, new, t, own)]
    if takers:
        ids = ", ".join(map(str, takers))
        who, act = (
            (f"decision {ids} covers", "its act") if len(takers) == 1 else (f"decisions {ids} cover", "their acts")
        )
        msg = (
            f"{label}: paint {who} this mark only partially and would still take it before this template:"
            f" undo {act} first, or cut the template from another page"
        )
        raise workflow.Refused(msg)


def _scan_one_paint_cbz(
    cbz: Path,
    new: _Proposed,
) -> tuple[int, int, str | None] | None:
    pages = cut.read_cbz(cbz)
    if pages is None:
        return None
    hits = 0
    rejected = 0
    for raw in pages.raws:
        try:
            rgb = np.asarray(images.open_flat(raw)[0].convert("RGB"))
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            return None
        finds = _won(rgb, new, pages.width)
        hits += len(finds.matches)
        if new.infill:
            for m in finds.skipped:
                if (
                    outcome.paint_mask_covers_search(m.mask, m.box, new.badge.mask, m.tight)
                    and (outcome.infill_safety(rgb, m.box, m.mask)[0])
                ):
                    hits += 1
                else:
                    rejected += 1
        else:
            rejected += len(finds.skipped)
    return hits, rejected, None


def _run_paint_check(
    cfg: config.Config,
    open_rows: Sequence[db.Row],
    pub_rows: Sequence[db.Row],
    new: _Proposed,
) -> cut.CheckSummary:
    return cut.scan_series_cbzs(
        cfg,
        open_rows,
        pub_rows,
        lambda _label, cbz: _scan_one_paint_cbz(cbz, new),
    )


def _is_solid(args: BlankArgs) -> bool:
    """Return whether `args` paints a solid grown box/polygon mask (`--solid` or `--infill`)."""
    return args.solid or args.infill


def _make_badge(
    args: BlankArgs,
    rgb: np.ndarray,
    box: images.Box,
    points: Points,
    width: int,
) -> badges.Badge:
    solid = _is_solid(args)
    if points:
        return badges.make_shape(rgb, points, width, args.fill, solid=solid)
    if solid:
        x0, y0, x1, y1 = box
        corners = ((x0, y0), (x1 - 1, y0), (x1 - 1, y1 - 1), (x0, y1 - 1))
        return badges.make_shape(rgb, corners, width, args.fill, solid=True)
    return badges.make(rgb, box, width, args.fill)


def _plan_form(args: BlankArgs, page: int, box: images.Box, points: Points, badge: badges.Badge) -> list[Json]:
    form: list[Json] = [
        "blank",
        "file" if args.is_file else "chapter",
        args.chapter,
        page,
        list(box),
        badges.search_key(badge),
    ]
    if points:
        form.append([[x, y] for x, y in points])
    if args.infill:
        form.append("infill")
    if _is_solid(args):
        form.append("solid")
    if args.resolves is not None:
        form.append(["resolves", args.resolves])
    return form


def _plan(cfg: config.Config, args: BlankArgs, *, run_check: bool = True) -> tuple[_Plan, _Pages]:
    label = cut.target_label(args.chapter, is_file=args.is_file)
    with db.read_only_snapshot(cfg) as conn:
        inp = _inputs(conn, args)
        open_rows, pub_rows = cut.load_series_chapters(conn, inp.chapter["series_id"]) if run_check else ([], [])
        db_digest: str | None = (
            str(inp.chapter["content_digest"]) if (not args.is_file and inp.chapter["content_digest"]) else None
        )
        if args.is_file and inp.chapter["junk_dossier"] is not None:
            drow = conn.execute(
                "SELECT content_digest FROM dossier WHERE id = %s",
                (inp.chapter["junk_dossier"],),
            ).fetchone()
            if drow is not None and drow[0]:
                db_digest = str(drow[0])
    cbz_path, pages = _pages(cfg, inp.chapter, inp.pub_fallback, is_file=args.is_file)
    with workflow.share_errors():
        content_digest = db_digest if db_digest is not None else (archive.pages_digest(cbz_path) or "")
    n, box, points = _on_page(args, pages)
    rgb = _decode(label, pages.raws[n])
    try:
        badge = _make_badge(args, rgb, box, points, pages.width)
    except ValueError as e:
        msg = f"{label}: {e}"
        raise workflow.Refused(msg) from None
    own = _pick_own_match(args, rgb, box, badge, badges.find(rgb, [badge], pages.width))
    new = _proposed(badge, list(inp.paints.values()), infill=args.infill)
    _check_paint_overlap(args, inp, rgb, new, own)
    found = cut.in_threads(cfg, lambda raw: _won(_decode(label, raw), new, pages.width), pages.raws)
    summary = _run_paint_check(cfg, open_rows, pub_rows, new) if run_check else None
    form = _plan_form(args, pages.indexes[n], box, points, badge)
    value: Json = [form, inp.state, [args.chapter, content_digest]]
    digest = hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()[: cut.DIGEST_HEX]
    return _Plan(inp, new, rgb, pages.indexes[n], box, points, found, digest, summary), pages


def _outline(draw: ImageDraw.ImageDraw, m: badges.Match, colour: tuple[int, int, int]) -> None:
    """Draw a match's paint: its blank mask's outline."""
    mask = images.mask_of(m.mask, m.box).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        pts = [(int(p[0][0]) + m.box[0], int(p[0][1]) + m.box[1]) for p in c]
        if len(pts) > 1:
            draw.line([*pts, pts[0]], fill=colour, width=3)


def _sheet(rgb: np.ndarray, box: images.Box, points: Points, finds: badges.Finds) -> Image.Image:
    """Return the page with the named mark and its matches drawn, scaled to SHEET_H at most."""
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


def _paint_preview(
    rgb: np.ndarray,
    m: badges.Found,
    inpainter: images.Inpainter | None,
) -> np.ndarray:
    if not m["flat"]:
        if inpainter is None:
            msg = "infill preview requires an inpainter"
            raise ValueError(msg)
        return images.inpaint_blank(rgb, m["box"], m["mask"], inpainter)
    return images.paint_blank(rgb, m["box"], m["fill"], m["mask"], flat=True)


def unit_pair(
    rgb: np.ndarray,
    m: badges.Found,
    *,
    painted: bool = True,
    inpainter: images.Inpainter | None = None,
    vertical: bool = False,
) -> Image.Image:
    """Return the match's surroundings before and after it is blanked.

    Flat blanking places before (left) and after (right) side by side with 16 px padding; infill (or `vertical=True`)
    stacks before (top) over after (bottom) with `INFILL_PREVIEW_PAD` px padding. `painted` False (a skipped match):
    after matches before.
    """
    x0, y0, x1, y1 = m["box"]
    h, w = rgb.shape[:2]
    use_vertical = vertical or not m["flat"]
    pad = INFILL_PREVIEW_PAD if use_vertical else 2 * badges.PAD + 10
    crop = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
    before = Image.fromarray(rgb).crop(crop)
    after = Image.fromarray(_paint_preview(rgb, m, inpainter)).crop(crop) if painted else before
    if use_vertical:
        pair = Image.new("RGB", (before.width, 2 * before.height + 4), "white")
        pair.paste(before, (0, 0))
        pair.paste(after, (0, before.height + 4))
        return pair
    pair = Image.new("RGB", (2 * before.width + 4, before.height), "white")
    pair.paste(before, (0, 0))
    pair.paste(after, (before.width + 4, 0))
    return pair


def _infill_preview_ok(rgb: np.ndarray, m: badges.Found, badge: badges.Badge) -> bool:
    box = (m["box"][0], m["box"][1], m["box"][2], m["box"][3])
    tight = (m["tight"][0], m["tight"][1], m["tight"][2], m["tight"][3])
    return (
        outcome.paint_mask_covers_search(m["mask"], box, badge.mask, tight)
        and outcome.infill_safety(rgb, box, m["mask"])[0]
    )


def page_tiles(
    label: str,
    rgb: np.ndarray,
    hits: Sequence[badges.Found],
    skipped: Sequence[badges.Found],
    *,
    preview: InfillPreview | None = None,
) -> list[tuple[str, Image.Image]]:
    """Return a page's matches as labelled before/after tiles (unit_pair): blanked ones, then skipped ones."""
    tiles: list[tuple[str, Image.Image]] = [
        (f"{label} {badges.paint_text(m['fill'], shape=m['shape'])}", unit_pair(rgb, m, vertical=preview is not None))
        for m in hits
    ]
    for m in skipped:
        pct = round(100 * m["ring_frac"])
        if preview is not None and _infill_preview_ok(rgb, m, preview.badge):
            infill_m: badges.Found = {**m, "flat": False}
            tiles.append(
                (
                    f"{label} infill preview, ring {pct}%",
                    unit_pair(rgb, infill_m, inpainter=preview.inpainter, vertical=True),
                )
            )
        else:
            tiles.append((f"{label} skipped on art, ring {pct}%", unit_pair(rgb, m, painted=False)))
    return tiles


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


def _classify_page_hits(
    args: BlankArgs,
    badge: badges.Badge,
    finds: badges.Finds,
    lp: strip.LaidPage,
) -> tuple[list[badges.Match], list[badges.Match]]:
    if not args.infill or not finds.skipped:
        return list(finds.matches), list(finds.skipped)
    kept: list[badges.Match] = list(finds.matches)
    skipped: list[badges.Match] = []
    for m in finds.skipped:
        ok = (
            outcome.paint_mask_covers_search(m.mask, m.box, badge.mask, m.tight)
            and outcome.infill_safety_for_size(lp["w"], lp["h"], m.box, m.mask)[0]
        )
        (kept if ok else skipped).append(m)
    return kept, skipped


def _lines(args: BlankArgs, plan: _Plan, pages: _Pages) -> list[str]:
    classified = [
        _classify_page_hits(args, plan.new.badge, f, lp) for f, lp in zip(plan.found, pages.laid, strict=True)
    ]
    total = sum(len(kept) for kept, _ in classified)
    skipped = sum(len(off_list) for _, off_list in classified)
    on = (
        ", ".join(f"page {i} ({len(kept)})" for i, (kept, _) in zip(pages.indexes, classified, strict=True) if kept)
        or "none"
    )
    off = ", ".join(
        f"page {i} ({len(off_list)})" for i, (_, off_list) in zip(pages.indexes, classified, strict=True) if off_list
    )
    n = pages.indexes.index(plan.page)
    hits_on_page = classified[n][0]
    fills = "; ".join(
        f"box {','.join(map(str, m.box))} {badges.paint_text(m.fill, shape=m.shape)} ring {round(100 * m.ring_frac)}%"
        for m in hits_on_page
    )
    th, tw = plan.new.badge.luma.shape
    kind = "shape" if plan.points else "badge"
    fill = "the ring around each match" if args.fill is None else ",".join(map(str, args.fill))
    extra = " (infill enabled)" if args.infill else ""
    named = (
        f"{cut.target_label(args.chapter, is_file=args.is_file)} page {plan.page}:"
        f" {kind} {tw}x{th} px at chapter width {plan.new.badge.width}"
    )
    lines = [
        f"{named}, fill {fill}{extra}",
        f"found {total} times in the chapter: {on}",
        *([f"skipped on art {skipped} times: {off}"] if skipped else []),
        f"on page {plan.page}: {fills}",
    ]
    if plan.summary is not None:
        lines.extend(cut.summary_lines(plan.summary, rejected_label="skipped on art"))
    return lines


def infill_matches_sheets(tiles: Sequence[tuple[str, Image.Image]]) -> list[Image.Image]:
    """Pack infill preview tiles 1 per row at 1:1 scale up to `INFILL_TILE_W`, split within `groups` image caps."""
    if not tiles:
        return [Image.new("RGB", (INFILL_TILE_W, LABEL_H + 4), "white")]
    width_scaled = [
        (
            label,
            im.resize((round(im.width * s), max(1, round(im.height * s))))
            if (s := min(1.0, INFILL_TILE_W / im.width)) < 1
            else im,
        )
        for label, im in tiles
    ]
    sheet_w = max(200, max(im.width for _, im in width_scaled) + 8)
    max_h = max(LABEL_H + 1, min(groups.SHEET_LONG_EDGE, groups.SHEET_PIXELS // sheet_w) - 4)
    tile_max_h = max(1, max_h - LABEL_H)
    scaled = [
        (
            label,
            im.resize((max(1, round(im.width * (tile_max_h / im.height))), tile_max_h))
            if im.height > tile_max_h
            else im,
        )
        for label, im in width_scaled
    ]
    pages: list[list[tuple[str, Image.Image]]] = []
    cur: list[tuple[str, Image.Image]] = []
    cur_h = 0
    for item in scaled:
        tile_h = LABEL_H + item[1].height
        if cur and cur_h + tile_h > max_h:
            pages.append(cur)
            cur = []
            cur_h = 0
        cur.append(item)
        cur_h += tile_h
    if cur:
        pages.append(cur)
    out: list[Image.Image] = []
    for page in pages:
        total_h = sum(LABEL_H + im.height for _, im in page) + 4
        sheet = Image.new("RGB", (sheet_w, total_h), "white")
        draw = ImageDraw.Draw(sheet)
        y = 0
        for label, im in page:
            draw.text((2, y + 2), label, fill=(0, 0, 0))
            sheet.paste(im, (4, y + LABEL_H))
            y += LABEL_H + im.height
        out.append(sheet)
    return out


def _resolve_preview_marker(digest: str) -> Path | None:
    active = resolver_store.active_resolve()
    return None if active is None else active[1] / f"infill-preview-{digest}.ok"


def _save_sheets(cfg: config.Config, args: BlankArgs, plan: _Plan, pages: _Pages) -> tuple[Path, list[Path]]:
    label = cut.target_label(args.chapter, is_file=args.is_file)
    n = pages.indexes.index(plan.page)
    preview = InfillPreview(inpaint.for_config(cfg), plan.new.badge) if args.infill else None
    tiles_list: list[tuple[str, Image.Image]] = []
    for i, r in enumerate(pages.raws):
        if not (plan.found[i].matches or plan.found[i].skipped):
            continue
        page_rgb = plan.rgb if i == n else _decode(label, r)
        own_page = pages.indexes[i]
        tiles_list.extend(
            page_tiles(
                f"page {own_page}",
                page_rgb,
                [badges.as_found("", own_page, m) for m in plan.found[i].matches],
                [badges.as_found("", own_page, m) for m in plan.found[i].skipped],
                preview=preview,
            )
        )
    tag = cut.target_tag(args.chapter, is_file=args.is_file)
    with cut.workspace(cfg) as work:
        dest = cut.sheet_folder(work)
        path = dest / f"blank-{tag}-{plan.page}.png"
        _sheet(plan.rgb, plan.box, plan.points, plan.found[n]).save(path)
        tile_paths: list[Path] = []
        if args.infill:
            for idx, sheet_im in enumerate(infill_matches_sheets(tiles_list), 1):
                suffix = "" if idx == 1 else f"-{idx}"
                tp = dest / f"blank-{tag}-{plan.page}-matches{suffix}.png"
                sheet_im.save(tp)
                tile_paths.append(tp)
        else:
            tp = dest / f"blank-{tag}-{plan.page}-matches.png"
            matches_sheet(tiles_list).save(tp)
            tile_paths.append(tp)
    return path, tile_paths


def propose(cfg: config.Config, args: BlankArgs) -> list[str]:
    """Propose a paint template, writing only its sheets; return the lines to print with its digest."""
    plan, pages = _plan(cfg, args)
    if plan.summary is not None:
        cut.save_proposal_cache(cfg, plan.digest, plan.inputs.key, plan.inputs.state, plan.summary.matched_pub_ids)
    path, tile_paths = _save_sheets(cfg, args, plan, pages)
    if args.infill and (marker := _resolve_preview_marker(plan.digest)) is not None:
        marker.write_text("ok\n", encoding="utf-8")
    return [
        *_lines(args, plan, pages),
        f"sheet: {path}",
        *(f"matches: {tp}" for tp in tile_paths),
        f"digest: {plan.digest} (record it with --record DIGEST)",
    ]


def _check_state(conn: db.Connection, inp: _Inputs, args: BlankArgs, given: str) -> None:
    if state(conn, inp.key) != inp.state:
        msg = f"stale: the inputs of digest {given} changed (a paint decision of the series changed since)"
        raise workflow.Refused(msg)
    cut.check_target_state(conn, args.chapter, inp.chapter, given, is_file=args.is_file)
    if args.resolves is not None:
        target = decision_store.get(conn, args.resolves)
        if target is None or not target.active or target.series_key != inp.key:
            msg = f"stale: --resolves {args.resolves} is no longer an active decision of series {inp.key}"
            raise workflow.Refused(msg)


def _geometry_json(args: BlankArgs) -> str:
    solid = _is_solid(args)
    obj: dict[str, Json] = {
        "kind": "paint",
        "fill": None if args.fill is None else list(args.fill),
        "shape": bool(args.points) or solid,
        "infill": args.infill,
    }
    if solid:
        obj["solid"] = True
    return json.dumps(obj, separators=(",", ":"))


def _check_write_determiner(conn: db.Connection, args: BlankArgs) -> str:
    determiner = cut.resolve_determiner(conn, args.resolves)
    if args.infill and resolver_store.active_resolve() is not None and determiner == decision_store.ML:
        msg = "infill is refused for ML-determined decisions"
        raise workflow.Refused(msg)
    return determiner


class _WriteCtx(NamedTuple):
    plan: _Plan
    pages: _Pages
    matched: Sequence[int]


def _write_blank(
    cfg: config.Config,
    conn: db.Connection,
    args: BlankArgs,
    ctx: _WriteCtx,
) -> tuple[int, list[str]]:
    plan, pages, matched = ctx.plan, ctx.pages, ctx.matched
    inp = plan.inputs
    key = badges.search_key(plan.new.badge)
    n = pages.indexes.index(plan.page)
    matched_hit = next((m for m in plan.found[n].matches if badges.overlaps(m.tight, plan.box)), None)
    if matched_hit is not None:
        mine = matched_hit
        as_infill = False
    elif args.infill:
        mine = next(m for m in plan.found[n].skipped if badges.overlaps(m.tight, plan.box))
        as_infill = True
    else:
        msg = f"{cut.target_label(args.chapter, is_file=args.is_file)}: own match missing"
        raise workflow.Refused(msg)
    ch_field, file_field = cut.target_info_fields(args.chapter, is_file=args.is_file)
    info: question_store.DecidedInfo = {
        "series": inp.key,
        "kind": "paint",
        "command": command_text(args),
        "chapter": ch_field,
        "page": plan.page,
        "box": list(mine.box),
        "rows": None,
    }
    if file_field is not None:
        info["file"] = file_field
    prefix = "f" if args.is_file else "c"
    name = question_store.decided_folder_name(inp.key, "paint", key, f"{prefix}{args.chapter}-{uuid.uuid4().hex[:8]}")
    found_preview = badges.as_found("", plan.page, mine)
    if as_infill:
        found_preview["flat"] = False
    preview_inpainter = inpaint.for_config(cfg) if as_infill else None
    with workflow.share_errors():
        written = question_store.write_decided_images(
            cfg,
            name,
            unit_pair(plan.rgb, found_preview, inpainter=preview_inpainter, vertical=args.infill),
            _sheet(plan.rgb, plan.box, plan.points, plan.found[n]),
            info,
        )
    try:
        with db.transaction(conn):
            _check_state(conn, inp, args, plan.digest)
            determiner = _check_write_determiner(conn, args)
            at = db.now(conn)
            act = decision_store.new_act(conn, command_text(args), at)
            res = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=inp.key,
                    nature="junk",
                    determiner=determiner,
                    decided_at=at,
                    keys=(decision_store.KeySpec("template", key),),
                    command=command_text(args),
                    found_by="search",
                    resolves=args.resolves,
                    images=name,
                    geometry=_geometry_json(args),
                ),
                act_id=act,
            )
            decision_id = cut.require_written(args.chapter, res, is_file=args.is_file)
            reached = reach.record_for_files(conn, matched, decision_id)
            conn.execute("DELETE FROM scan WHERE series_id = %s", (inp.chapter["series_id"],))
    except BaseException:
        shutil.rmtree(written, ignore_errors=True)
        raise
    label = cut.target_label(args.chapter, is_file=args.is_file)
    return act, [
        *_lines(args, plan, pages),
        f"{label} page {plan.page}: paint decision {decision_id} recorded",
        f"junk act {act}: undo it with junk undo {act}",
        (
            f"the series' chapters at junk are scanned again; published files: "
            f"{reached} added to reach (junk reach --series {inp.chapter['series_id']})"
        ),
    ]


def record(cfg: config.Config, conn: db.Connection, args: BlankArgs, given: str) -> tuple[int, list[str]]:
    """Record a paint proposal in 1 act when its digest is still `given`; return `(act_id, lines)`."""
    if resolver_store.active_resolve() is not None:
        msg = "manual --record override is refused inside junk resolve: use --apply-if-clean"
        raise workflow.Refused(msg)
    plan, pages = _plan(cfg, args, run_check=False)
    if plan.digest != given:
        msg = f"stale: the inputs digest is {plan.digest} now, not {given}"
        raise workflow.Refused(msg)
    inp = plan.inputs
    matched = cut.load_proposal_cache(cfg, plan.digest, inp.key, inp.state)
    if matched is None:
        with db.read_only_snapshot(cfg) as ro:
            open_rows, pub_rows = cut.load_series_chapters(ro, inp.chapter["series_id"])
        summary = _run_paint_check(cfg, open_rows, pub_rows, plan.new)
        matched = summary.matched_pub_ids
    return _write_blank(cfg, conn, args, _WriteCtx(plan, pages, matched))


def _apply_infill_preview_gate(
    cfg: config.Config,
    conn: db.Connection,
    args: BlankArgs,
    resolve_dir: Path,
) -> tuple[int | None, list[str]]:
    plan, pages = _plan(cfg, args, run_check=False)
    inp = plan.inputs
    marker = resolve_dir / f"infill-preview-{plan.digest}.ok"
    if marker.is_file():
        matched = cut.load_proposal_cache(cfg, plan.digest, inp.key, inp.state)
        if matched is None:
            with db.read_only_snapshot(cfg) as ro:
                open_rows, pub_rows = cut.load_series_chapters(ro, inp.chapter["series_id"])
            matched = _run_paint_check(cfg, open_rows, pub_rows, plan.new).matched_pub_ids
        act, out = _write_blank(cfg, conn, args, _WriteCtx(plan, pages, matched))
        marker.unlink(missing_ok=True)
        return act, out
    with db.read_only_snapshot(cfg) as ro:
        open_rows, pub_rows = cut.load_series_chapters(ro, inp.chapter["series_id"])
    summary = _run_paint_check(cfg, open_rows, pub_rows, plan.new)
    plan = plan._replace(summary=summary)
    cut.save_proposal_cache(cfg, plan.digest, inp.key, inp.state, summary.matched_pub_ids)
    path, tile_paths = _save_sheets(cfg, args, plan, pages)
    marker.write_text("ok\n", encoding="utf-8")
    return None, [
        *_lines(args, plan, pages),
        f"sheet: {path}",
        *(f"matches: {tp}" for tp in tile_paths),
        (
            "infill preview written (nothing recorded): Read the matches sheet above; if spotless, re-run the"
            " exact same command with --apply-if-clean, else adjust the box/shape or record no_safe_geometry"
        ),
        f"digest: {plan.digest}",
    ]


def apply_if_clean(cfg: config.Config, conn: db.Connection, args: BlankArgs) -> tuple[int | None, list[str]]:
    """Check and record immediately when clean; inside `junk resolve`, `--infill` requires a prior preview sheet."""
    if args.infill and (active := resolver_store.active_resolve()) is not None:
        return _apply_infill_preview_gate(cfg, conn, args, active[1])
    plan, pages = _plan(cfg, args, run_check=True)
    matched = plan.summary.matched_pub_ids if plan.summary is not None else []
    if plan.summary is None or plan.summary.stage2_failures:
        cut.save_proposal_cache(cfg, plan.digest, plan.inputs.key, plan.inputs.state, matched)
        path, tile_paths = _save_sheets(cfg, args, plan, pages)
        tail = (
            "--apply-if-clean did not record: resolve failures before retrying"
            if resolver_store.active_resolve() is not None
            else "--apply-if-clean did not record: resolve failures or record manually with --record DIGEST"
        )
        return None, [
            *_lines(args, plan, pages),
            f"sheet: {path}",
            *(f"matches: {tp}" for tp in tile_paths),
            tail,
            f"digest: {plan.digest}",
        ]
    return _write_blank(cfg, conn, args, _WriteCtx(plan, pages, matched))
