"""`junk blank` (SPEC "Junk decisions", decision commands): remembered paint templates on `decision`.

- `junk blank CHAPTER:PAGE X0,Y0,X1,Y1 [--fill R,G,B] [--infill] [--resolves ID]`
  `[--record DIGEST | --apply-if-clean]`
- `junk blank CHAPTER X0,Y0,X1,Y1 [--fill R,G,B] [--infill] [--resolves ID]`
  `[--record DIGEST | --apply-if-clean]` (strip rows, 1 page)
- `junk blank CHAPTER[:PAGE] --shape X,Y X,Y X,Y... [--fill R,G,B] [--infill] [--resolves ID]`
  `[--record DIGEST | --apply-if-clean]`

`--infill` is always solid and cannot be combined with `--fill`; its preview sheets cap CPU LaMa rendering at
`INFILL_PREVIEW_MAX` hits, check own-file `outcome.mask_edge_ink`, and paginate remaining/ineligible hits into
`*-other-matches*.png`. Inside `junk resolve`, `--infill --apply-if-clean` requires a prior preview sheet before
recording. Writes `found_by='search'` decisions with
`geometry={"kind": "paint", "fill": ..., "shape": ..., "infill": ...}` (plus `"solid": true` when solid,
and `"exact": true` when its paint passes only an exact template's limits) via
`decision_store.upsert` and snapshots under `<paths.candidates>/decided/` via `question_store.write_decided_images`.
Overlap refusal is scoped strictly to active `tpl.kind == "paint"` templates of the series. Only the matches a proposal
wins against those templates count: on the sheets, in the printed totals and for `reach`.
"""

import dataclasses
import hashlib
import json
import threading
import zipfile
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from manga_pipeline import archive, config, db, errors, images, inpaint, library_copy, rework, strip, workflow
from manga_pipeline.junk import badges, decision_store, geometry_cmd, outcome, resolver_store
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
INFILL_PREVIEW_MAX = 6  # max CPU LaMa infill tiles rendered on preview sheets
RESOLVE_WEAK_GRAD = 0.32  # cross-file edge-correlation floor flagging weak solid matches inside `junk resolve`
PAINT_LOOKS_MAX = 6  # max flagged cross-file hits rendered on Call 2 inside `junk resolve`
PAINT_OUTLIER_MIN_HITS = 3  # min flagged hits for an overflow file to replace a non-edge-ink slot 6
SOURCE = "junk blank"

type Points = tuple[tuple[int, int], ...]


class BlankArgs(NamedTuple):
    """`junk blank`'s arguments: target id, page, box, polygon points, fill, infill, resolves, file flag."""

    chapter: int
    page: int | None
    box: images.Box
    points: Points
    fill: tuple[int, int, int] | None
    infill: bool = False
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
    page = int(parts[1]) if len(parts) == FORM_PARTS else None
    return BlankArgs(
        int(parts[0]),
        page,
        named,
        points,
        colour,
        infill=opt.infill,
        resolves=opt.resolves,
        is_file=opt.is_file,
    )


def command_text(args: BlankArgs) -> str:
    """Return the command an act records."""
    flag = "--file " if args.is_file else ""
    where = f"{args.chapter}" if args.page is None else f"{args.chapter}:{args.page}"
    fill = "" if args.fill is None else " --fill " + ",".join(map(str, args.fill))
    inf = " --infill" if args.infill else ""
    res = "" if args.resolves is None else f" --resolves {args.resolves}"
    if args.points:
        return f"junk blank {flag}{where} --shape {' '.join(f'{x},{y}' for x, y in args.points)}{fill}{inf}{res}"
    return f"junk blank {flag}{where} {','.join(map(str, args.box))}{fill}{inf}{res}"


class _Inputs(NamedTuple):
    """What a call reads from the database: target, series key, layout, paint templates, state, files, pub_fallback.

    paints: the series' active paint templates, in template-id order as a scan searches them. files: its confirmed
    published files.
    """

    chapter: db.Row
    key: str
    layout: str
    paints: dict[str, decision_store.SearchTemplate]
    state: Json
    files: list[db.Row]
    pub_fallback: db.Row | None = None


def state(conn: db.Connection, key: str) -> Json:
    """Return the database part of the digest: the series' active paint search template decision ids."""
    tpls = decision_store.search_templates(conn, key)
    return sorted(t.decision.id for t in tpls.values() if t.kind == "paint")


def _check_resolver_args(conn: db.Connection, args: BlankArgs) -> None:
    """Refuse `--fill` (and `--infill` on `ml` decisions) inside `junk resolve` (SPEC "Junk decisions")."""
    if resolver_store.active_resolve() is None:
        return
    if args.fill is not None:
        msg = "blank --fill is refused inside junk resolve: use plain blank on flat ground or --infill on art"
        raise workflow.Refused(msg)
    if args.infill and geometry_cmd.resolve_determiner(conn, args.resolves) == decision_store.ML:
        msg = "infill is refused for ML-determined decisions"
        raise workflow.Refused(msg)


def _inputs(conn: db.Connection, args: BlankArgs) -> _Inputs:
    target, series, layout, pub_fallback = geometry_cmd.load_target(
        conn, args.chapter, is_file=args.is_file, verb="blank"
    )
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    if args.page is None and layout != "strip":
        noun = "FILE" if args.is_file else "CHAPTER"
        msg = f"{label}: a box in strip rows names a strip series' target: name {noun}:PAGE"
        raise workflow.Refused(msg)
    key = decision_store.series_key(series)
    geometry_cmd.check_resolves_active(conn, key, args.resolves, label=label)
    _check_resolver_args(conn, args)
    all_tpls = decision_store.search_templates(conn, key)
    paints = {tid: t for tid, t in sorted(all_tpls.items()) if t.kind == "paint"}
    files = library_copy.confirmed_files(conn, target["series_id"])
    return _Inputs(target, key, layout, paints, state(conn, key), files, pub_fallback)


def _download(cfg: config.Config, inp: _Inputs, *, is_file: bool) -> geometry_cmd.TargetArchive:
    """Return the target's CBZ here (download, retention, or published file); Refused when none is usable."""
    with workflow.share_errors():
        opened = geometry_cmd.target_archive(cfg, inp.chapter, inp.pub_fallback, inp.files, is_file=is_file)
    if opened is None:
        label = geometry_cmd.target_label(int(inp.chapter["id"]), is_file=is_file)
        msg = f"{label}: no usable download, retention original, or published file found"
        raise workflow.Refused(msg)
    return opened


class _Pages(NamedTuple):
    """A chapter's content pages: download indexes, raw bytes, modal width, strip layout."""

    indexes: list[int]
    raws: list[bytes]
    width: int
    laid: list[strip.LaidPage]


def _pages(cfg: config.Config, inp: _Inputs, *, is_file: bool) -> tuple[geometry_cmd.TargetArchive, _Pages]:
    """Return the target's archive and its content pages; Refused when unreadable."""
    label = geometry_cmd.target_label(int(inp.chapter["id"]), is_file=is_file)
    opened = _download(cfg, inp, is_file=is_file)
    try:
        with zipfile.ZipFile(opened.cbz) as z:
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
    return opened, _Pages(content, raws, width, laid)


def _on_page(args: BlankArgs, pages: _Pages) -> tuple[int, images.Box, Points]:
    """Return content page index in `pages`, box, and shape points in that page's pixels."""
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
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


class _Proposed(NamedTuple):
    """A proposed badge among the series' paint templates, as a scan lists them once it is recorded.

    listed: all their badges and the proposed one, in template-id order; place: its index there; infill: whether it
    infills on art. series: every paint template of the series; those that do not apply to the copy are not listed.
    """

    badge: badges.Badge
    listed: list[badges.Badge]
    place: int
    infill: bool
    series: Sequence[decision_store.SearchTemplate]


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
    learned_on: str
    limit: str | None
    summary: geometry_cmd.CheckSummary | None = None


def _check_infill_own(args: BlankArgs, rgb: np.ndarray, badge: badges.Badge, m: badges.Match) -> badges.Match:
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    if not outcome.paint_mask_covers_search(m.mask, m.box, badge.mask, m.tight):
        msg = f"{label}: --infill refused (paint mask does not cover search mask)"
        raise workflow.Refused(msg)
    ok, why = outcome.infill_safety(rgb, m.box, m.mask, exact=badge.exact)
    if not ok:
        msg = f"{label}: --infill refused ({why})"
        raise workflow.Refused(msg)
    return m


def _over_usual_limits(rgb: np.ndarray, box: images.Box, finds: badges.Finds) -> bool:
    """Return whether the named mark's infill fails the limits of a template that is not exact."""
    own = next((m for m in [*finds.matches, *finds.skipped] if badges.overlaps(m.tight, box)), None)
    return own is not None and not outcome.infill_safety(rgb, own.box, own.mask)[0]


def _check_undoable(cfg: config.Config, files: Sequence[db.Row]) -> None:
    """Refuse an exact paint in a published file it could not be undone in: one without its original on disk."""
    for file in files:
        if not rework.has_on_disk_original(cfg, file):
            msg = f"file {file['id']}: a paint this large needs the file's original on disk, to undo it"
            raise workflow.Refused(msg)


def _check_matched_undoable(cfg: config.Config, badge: badges.Badge, matched: Sequence[int]) -> None:
    """Refuse an exact paint that also matches a published file it could not be undone in."""
    if not badge.exact or not matched:
        return
    with db.read_only_snapshot(cfg) as conn:
        rows = conn.execute("SELECT * FROM published_file WHERE id = ANY(%s) ORDER BY id", (list(matched),)).fetchall()
    _check_undoable(cfg, rows)


def _check_exact_scope(args: BlankArgs, key: str) -> None:
    """Refuse an exact paint inside `junk resolve` but for an item whose mark is in the named file alone.

    It paints only the page it is cut from, so the mark's other files would keep theirs.
    """
    active = resolver_store.active_resolve()
    if active is None:
        return
    items = [
        it
        for it in resolver_store.read_scope(active[1]).items
        if it.series_key == key and it.decision_id == args.resolves
    ]
    if not items:
        msg = "a paint this large needs --resolves with its item's decision id"
        raise workflow.Refused(msg)
    if not (args.is_file and any(it.only_file == args.chapter for it in items)):
        msg = "a paint this large is only for --file with an item's file, when no other file holds its mark"
        raise workflow.Refused(msg)


def _pick_own_match(
    args: BlankArgs,
    rgb: np.ndarray,
    box: images.Box,
    badge: badges.Badge,
    finds: badges.Finds,
) -> badges.Match:
    own = [m for m in finds.matches if badges.overlaps(m.tight, box)]
    if own:
        return _check_infill_own(args, rgb, badge, own[0]) if args.infill else own[0]
    skipped_own = [m for m in finds.skipped if badges.overlaps(m.tight, box)]
    if skipped_own:
        if args.infill:
            return _check_infill_own(args, rgb, badge, skipped_own[0])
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


def _proposed(
    badge: badges.Badge, series: Sequence[decision_store.SearchTemplate], *, infill: bool, limit: str | None = None
) -> _Proposed:
    """Return the proposed badge among those of `series` (in template-id order) that apply to a copy's `limit`."""
    held = [t for t in series if decision_store.applies(t.decision, limit)]
    new_id = decision_store.search_template_id(badges.search_key(badge))
    place = sum(t.template_id < new_id for t in held)
    listed = [t.badge for t in held]
    return _Proposed(badge, [*listed[:place], badge, *listed[place:]], place, infill, series)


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
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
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
            and outcome.infill_safety(rgb, m.box, m.mask, exact=tpl.badge.exact)[0]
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


class PaintLook(NamedTuple):
    """Worst cross-file hit (`flagged_count >= 1`) or sanity-check hit (`flagged_count == 0`) for `junk resolve`."""

    label: str
    cbz: Path
    page: int
    match: badges.Match
    infill: bool
    edge_ink: bool
    flagged_count: int = 1


def _edge_ink_label(label: str, *, edge_ink: bool) -> str:
    return f"[edge ink!] {label}" if edge_ink else label


def _paint_hit_key(m: badges.Match, page: int, *, edge_ink: bool) -> tuple[bool, float, float, float, int, images.Box]:
    return (not edge_ink, m.grad, m.corr, -m.delta, page, m.tight)


def _sanity_hit_key(
    m: badges.Match, page: int, *, is_infill: bool
) -> tuple[bool, float, float, float, int, images.Box]:
    return (not is_infill, m.grad, m.corr, -m.delta, page, m.tight)


type _FlaggedPick = tuple[tuple[bool, float, float, float, int, images.Box], PaintLook]


def _pick_worse_look(
    rgb: np.ndarray,
    surviving: Sequence[tuple[badges.Match, bool]],
    where: tuple[str, Path, int],
    best: _FlaggedPick | None,
    sanity: _FlaggedPick | None,
) -> tuple[_FlaggedPick | None, _FlaggedPick | None, int]:
    label, cbz, own_page = where
    flagged = 0
    for m, is_infill in surviving:
        ei = outcome.mask_edge_ink(rgb, m.box, m.mask)
        if not ei and m.grad >= RESOLVE_WEAK_GRAD:
            s_key = _sanity_hit_key(m, own_page, is_infill=is_infill)
            if sanity is None or s_key < sanity[0]:
                sanity = (s_key, PaintLook(label, cbz, own_page, m, is_infill, edge_ink=False, flagged_count=0))
            continue
        flagged += 1
        cand_key = _paint_hit_key(m, own_page, edge_ink=ei)
        if best is None or cand_key < best[0]:
            best = (cand_key, PaintLook(label, cbz, own_page, m, is_infill, ei))
    return best, sanity, flagged


def _page_surviving_hits(
    rgb: np.ndarray,
    finds: badges.Finds,
    new: _Proposed,
) -> tuple[list[tuple[badges.Match, bool]], int]:
    surviving: list[tuple[badges.Match, bool]] = [(m, False) for m in finds.matches]
    if not new.infill:
        return surviving, len(finds.skipped)
    rejected = 0
    for m in finds.skipped:
        if (
            outcome.paint_mask_covers_search(m.mask, m.box, new.badge.mask, m.tight)
            and outcome.infill_safety(rgb, m.box, m.mask, exact=new.badge.exact)[0]
        ):
            surviving.append((m, True))
        else:
            rejected += 1
    return surviving, rejected


def _scan_one_paint_cbz(
    cbz: Path,
    new: _Proposed,
    *,
    label: str = "",
    collect_look: bool = False,
) -> tuple[geometry_cmd.Scan, PaintLook | None] | None:
    pages = geometry_cmd.read_cbz(cbz)
    if pages is None:
        return None
    hits = 0
    rejected = 0
    flagged = 0
    best: _FlaggedPick | None = None
    sanity: _FlaggedPick | None = None
    for i, raw in enumerate(pages.raws):
        try:
            rgb = images.open_rgb(raw)
        except images.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            return None
        surviving, rej = _page_surviving_hits(rgb, _won(rgb, new, pages.width), new)
        hits += len(surviving)
        rejected += rej
        if collect_look and surviving:
            best, sanity, page_flagged = _pick_worse_look(rgb, surviving, (label, cbz, pages.indexes[i]), best, sanity)
            flagged += page_flagged
    look = None if best is None else best[1]._replace(flagged_count=flagged)
    if look is None and sanity is not None:
        look = sanity[1]
    return geometry_cmd.Scan(hits, rejected), look


def _in_file(new: _Proposed, files: geometry_cmd.SeriesFiles, label: str) -> _Proposed:
    """Return the proposed badge among the templates that apply to the file `label` names."""
    return _proposed(new.badge, new.series, infill=new.infill, limit=files.limits[label])


def _run_paint_check(
    cfg: config.Config,
    files: geometry_cmd.SeriesFiles,
    new: _Proposed,
    *,
    on_progress: Callable[[], object] | None = None,
) -> geometry_cmd.CheckSummary:
    def _scan(label: str, cbz: Path) -> geometry_cmd.Scan | None:
        res = _scan_one_paint_cbz(cbz, _in_file(new, files, label))
        return None if res is None else res[0]

    return geometry_cmd.scan_series_cbzs(cfg, files.open_rows, files.pub_rows, _scan, on_progress=on_progress)


def _run_resolve_paint_check(
    cfg: config.Config,
    files: geometry_cmd.SeriesFiles,
    new: _Proposed,
    own_label: str,
    *,
    on_progress: Callable[[], object] | None = None,
) -> tuple[geometry_cmd.CheckSummary, list[PaintLook]]:
    """Run the series paint check and collect flagged cross-file looks (or 1 lowest-grad sanity-check look)."""
    looks_by_label: dict[str, PaintLook] = {}
    lock = threading.Lock()

    def _scan(label: str, cbz: Path) -> geometry_cmd.Scan | None:
        res = _scan_one_paint_cbz(cbz, _in_file(new, files, label), label=label, collect_look=label != own_label)
        if res is None:
            return None
        scan, look = res
        if look is not None:
            with lock:
                looks_by_label[label] = look
        return scan

    summary = geometry_cmd.scan_series_cbzs(cfg, files.open_rows, files.pub_rows, _scan, on_progress=on_progress)
    flagged_looks = [lk for lk in looks_by_label.values() if lk.flagged_count > 0]
    if flagged_looks:
        looks = sorted(
            flagged_looks,
            key=lambda lk: (*_paint_hit_key(lk.match, lk.page, edge_ink=lk.edge_ink), lk.label),
        )
        if len(looks) > PAINT_LOOKS_MAX and not looks[PAINT_LOOKS_MAX - 1].edge_ink:
            shown_max = max(lk.flagged_count for lk in looks[:PAINT_LOOKS_MAX])
            outlier_idx = max(
                range(PAINT_LOOKS_MAX, len(looks)),
                key=lambda i: (looks[i].flagged_count, -i),
            )
            outlier_hits = looks[outlier_idx].flagged_count
            if outlier_hits >= PAINT_OUTLIER_MIN_HITS and outlier_hits > shown_max:
                slot = PAINT_LOOKS_MAX - 1
                looks[slot], looks[outlier_idx] = looks[outlier_idx], looks[slot]
    else:
        unflagged = sorted(
            looks_by_label.values(),
            key=lambda lk: (*_sanity_hit_key(lk.match, lk.page, is_infill=lk.infill), lk.label),
        )
        looks = unflagged[:1]
    return summary, looks


def _make_badge(
    args: BlankArgs,
    rgb: np.ndarray,
    box: images.Box,
    points: Points,
    width: int,
) -> badges.Badge:
    solid = args.infill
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
    if args.resolves is not None:
        form.append(["resolves", args.resolves])
    return form


def _plan(
    cfg: config.Config,
    args: BlankArgs,
    *,
    run_check: bool = True,
    on_progress: Callable[[], object] | None = None,
) -> tuple[_Plan, _Pages]:
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    with db.read_only_snapshot(cfg) as conn:
        inp = _inputs(conn, args)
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
    opened, pages = _pages(cfg, inp, is_file=args.is_file)
    series = list(inp.paints.values())
    inp = inp._replace(
        paints={tid: t for tid, t in inp.paints.items() if decision_store.applies(t.decision, opened.limit)}
    )
    with workflow.share_errors():
        content_digest = db_digest if db_digest is not None else (archive.pages_digest(opened.cbz) or "")
    n, box, points = _on_page(args, pages)
    rgb = geometry_cmd.decode_page(label, pages.raws[n])
    try:
        badge = _make_badge(args, rgb, box, points, pages.width)
    except ValueError as e:
        msg = f"{label}: {e}"
        raise workflow.Refused(msg) from None
    finds = badges.find(rgb, [badge], pages.width)
    if args.infill and _over_usual_limits(rgb, box, finds):
        badge = dataclasses.replace(badge, exact=True)
        finds = badges.find(rgb, [badge], pages.width)
    own = _pick_own_match(args, rgb, box, badge, finds)
    if badge.exact:
        _check_exact_scope(args, inp.key)
        _check_undoable(cfg, [] if inp.pub_fallback is None else [inp.pub_fallback])
    new = _proposed(badge, series, infill=args.infill, limit=opened.limit)
    _check_paint_overlap(args, inp, rgb, new, own)
    found = geometry_cmd.in_threads(
        cfg,
        lambda raw: _won(geometry_cmd.decode_page(label, raw), new, pages.width),
        pages.raws,
        on_progress=on_progress,
    )
    summary = (
        _run_paint_check(
            cfg,
            geometry_cmd.load_series_chapters(cfg, inp.chapter["series_id"], opened.copy),
            new,
            on_progress=on_progress,
        )
        if run_check
        else None
    )
    form = _plan_form(args, pages.indexes[n], box, points, badge)
    value: Json = [form, inp.state, [args.chapter, content_digest]]
    digest = hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()[: geometry_cmd.DIGEST_HEX]
    return _Plan(inp, new, rgb, pages.indexes[n], box, points, found, digest, opened.copy, opened.limit, summary), pages


def _draw_mask_outline(
    draw: ImageDraw.ImageDraw,
    mask_str: str,
    box: images.Box,
    offset: tuple[int, int],
    colour: tuple[int, int, int],
) -> None:
    """Draw a blank mask's external contours shifted by `offset`."""
    mask = images.mask_of(mask_str, box).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ox, oy = offset
    for c in contours:
        pts = [(int(p[0][0]) + ox, int(p[0][1]) + oy) for p in c]
        if len(pts) > 1:
            draw.line([*pts, pts[0]], fill=colour, width=3)


def _outline(draw: ImageDraw.ImageDraw, m: badges.Match, colour: tuple[int, int, int]) -> None:
    """Draw a match's paint: its blank mask's outline."""
    _draw_mask_outline(draw, m.mask, m.box, (m.box[0], m.box[1]), colour)


def _outlined_crop(rgb: np.ndarray, m: badges.Match, colour: tuple[int, int, int]) -> Image.Image:
    """Return a single padded before crop of `m` with its paint mask contour drawn in `colour`."""
    x0, y0, x1, y1 = m.box
    h, w = rgb.shape[:2]
    cx0, cy0 = max(0, x0 - INFILL_PREVIEW_PAD), max(0, y0 - INFILL_PREVIEW_PAD)
    cx1, cy1 = min(w, x1 + INFILL_PREVIEW_PAD), min(h, y1 + INFILL_PREVIEW_PAD)
    im = Image.fromarray(rgb).crop((cx0, cy0, cx1, cy1))
    _draw_mask_outline(ImageDraw.Draw(im), m.mask, m.box, (x0 - cx0, y0 - cy0), colour)
    return im


def _sheet(
    rgb: np.ndarray,
    box: images.Box,
    points: Points,
    finds: badges.Finds,
    *,
    eligible_skipped: Collection[images.Box] = (),
) -> Image.Image:
    """Return the page with the named mark and its matches drawn, scaled to SHEET_H at most."""
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    for m in finds.matches:
        _outline(draw, m, FOUND)
    for m in finds.skipped:
        colour = FOUND if m.tight in eligible_skipped else SKIPPED
        draw.rectangle((m.tight[0], m.tight[1], m.tight[2] - 1, m.tight[3] - 1), outline=colour, width=3)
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


def page_tiles(
    label: str,
    rgb: np.ndarray,
    hits: Sequence[badges.Found],
    skipped: Sequence[badges.Found],
) -> list[tuple[str, Image.Image]]:
    """Return a page's matches as labelled before/after tiles (unit_pair): blanked ones, then skipped ones."""
    tiles: list[tuple[str, Image.Image]] = [
        (f"{label} {badges.paint_text(m['fill'], shape=m['shape'])}", unit_pair(rgb, m)) for m in hits
    ]
    tiles.extend(
        (f"{label} skipped on art, ring {round(100 * m['ring_frac'])}%", unit_pair(rgb, m, painted=False))
        for m in skipped
    )
    return tiles


def _matches_sheet(tiles: Sequence[tuple[str, Image.Image]]) -> Image.Image:
    """Return a single grid sheet of pre-scaled non-empty labelled tiles, TILE_COLUMNS a row."""
    rows = [tiles[i : i + TILE_COLUMNS] for i in range(0, len(tiles), TILE_COLUMNS)]
    heights = [geometry_cmd.LABEL_H + max(im.height for _, im in row) for row in rows]
    sheet = Image.new("RGB", (TILE_COLUMNS * (TILE_W + 8), sum(heights) + 4), "white")
    draw = ImageDraw.Draw(sheet)
    y = 0
    for row, rh in zip(rows, heights, strict=True):
        for c, (label, im) in enumerate(row):
            x = c * (TILE_W + 8)
            draw.text((x + 2, y + 2), label, fill=(0, 0, 0))
            sheet.paste(im, (x, y + geometry_cmd.LABEL_H))
        y += rh
    return sheet


def matches_sheets(tiles: Sequence[tuple[str, Image.Image]]) -> list[Image.Image]:
    """Pack labelled tiles into 3-column `_matches_sheet` pages split within `groups` image caps."""
    if not tiles:
        return []
    sheet_w = TILE_COLUMNS * (TILE_W + 8)
    tile_max_h = geometry_cmd.tile_max_h(sheet_w)
    max_h = geometry_cmd.LABEL_H + tile_max_h
    scaled: list[tuple[str, Image.Image]] = []
    for label, im in tiles:
        s = min(1.0, TILE_W / im.width, tile_max_h / im.height)
        resized = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s)))) if s < 1.0 else im
        scaled.append((label, resized))
    rows = [scaled[i : i + TILE_COLUMNS] for i in range(0, len(scaled), TILE_COLUMNS)]
    pages: list[list[tuple[str, Image.Image]]] = []
    cur: list[tuple[str, Image.Image]] = []
    cur_h = 0
    for row in rows:
        rh = geometry_cmd.LABEL_H + max(im.height for _, im in row)
        if cur and cur_h + rh > max_h:
            pages.append(cur)
            cur = []
            cur_h = 0
        cur.extend(row)
        cur_h += rh
    if cur:
        pages.append(cur)
    return [_matches_sheet(page) for page in pages]


def _infill_eligible(badge: badges.Badge, lp: strip.LaidPage, m: badges.Match) -> bool:
    return (
        outcome.paint_mask_covers_search(m.mask, m.box, badge.mask, m.tight)
        and outcome.infill_safety_for_size(lp["w"], lp["h"], m.box, m.mask, exact=badge.exact)[0]
    )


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
        (kept if _infill_eligible(badge, lp, m) else skipped).append(m)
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
        f"{geometry_cmd.target_label(args.chapter, is_file=args.is_file)} page {plan.page}:"
        f" {kind} {tw}x{th} px at chapter width {plan.new.badge.width}"
    )
    lines = [
        f"{named}, fill {fill}{extra}",
        f"found {total} times in the chapter: {on}",
        *([f"skipped on art {skipped} times: {off}"] if skipped else []),
        f"on page {plan.page}: {fills}",
    ]
    if plan.summary is not None:
        lines.extend(geometry_cmd.summary_lines(plan.summary, rejected_label="skipped on art"))
    return lines


class _SavedSheets(NamedTuple):
    sheet: Path
    tile_paths: list[Path]
    rendered_infill: int
    total_infill: int
    edge_ink_pages: tuple[int, ...] = ()
    edge_ink_count: int = 0


class _InfillPlan(NamedTuple):
    selected_by_page: dict[int, list[badges.Match]]
    overflow_by_page: dict[int, list[badges.Match]]
    ineligible_by_page: dict[int, list[badges.Match]]
    rendered_infill: int
    total_infill: int


def _partition_infill_hits(
    plan: _Plan,
    pages: _Pages,
    target_idx: int,
    edge_ink_keys: Collection[tuple[int, images.Box]] = (),
) -> _InfillPlan:
    """Rank infill-eligible hits (target, own `edge_ink`, then worst score) and split at cap."""
    infill_hits: list[tuple[int, int, badges.Match]] = []
    ineligible_by_page: dict[int, list[badges.Match]] = {}
    for i, finds in enumerate(plan.found):
        lp = pages.laid[i]
        own_page = pages.indexes[i]
        for m in finds.skipped:
            if _infill_eligible(plan.new.badge, lp, m):
                infill_hits.append((i, own_page, m))
            else:
                ineligible_by_page.setdefault(i, []).append(m)
    ranked = sorted(
        infill_hits,
        key=lambda item: (
            not (item[0] == target_idx and badges.overlaps(item[2].tight, plan.box)),
            (item[0], item[2].tight) not in edge_ink_keys,
            item[2].grad,
            item[2].corr,
            -item[2].delta,
            item[1],
            item[2].tight,
        ),
    )
    selected_keys = {(item[0], item[2].tight) for item in ranked[:INFILL_PREVIEW_MAX]}
    selected_by_page: dict[int, list[badges.Match]] = {}
    overflow_by_page: dict[int, list[badges.Match]] = {}
    for i, _, m in infill_hits:
        dest_map = selected_by_page if (i, m.tight) in selected_keys else overflow_by_page
        dest_map.setdefault(i, []).append(m)
    return _InfillPlan(
        selected_by_page,
        overflow_by_page,
        ineligible_by_page,
        min(len(infill_hits), INFILL_PREVIEW_MAX),
        len(infill_hits),
    )


def _write_infill_sheets(
    cfg: config.Config,
    args: BlankArgs,
    page: int,
    target_sheet: Image.Image,
    tiles: tuple[Sequence[tuple[str, Image.Image]], Sequence[tuple[str, Image.Image]]],
) -> tuple[Path, list[Path]]:
    stacked_tiles, grid_tiles = tiles
    tag = geometry_cmd.target_tag(args.chapter, is_file=args.is_file)
    with geometry_cmd.workspace(cfg) as work:
        dest = geometry_cmd.sheet_folder(work)
        path = dest / f"blank-{tag}-{page}.png"
        target_sheet.save(path)
        tile_paths: list[Path] = []
        if stacked_tiles:
            for idx, sheet_im in enumerate(geometry_cmd.stacked_sheets(stacked_tiles), 1):
                suffix = "" if idx == 1 else f"-{idx}"
                tp = dest / f"blank-{tag}-{page}-matches{suffix}.png"
                sheet_im.save(tp)
                tile_paths.append(tp)
        for idx, sheet_im in enumerate(matches_sheets(grid_tiles), 1):
            suffix = "" if idx == 1 else f"-{idx}"
            tp = dest / f"blank-{tag}-{page}-other-matches{suffix}.png"
            sheet_im.save(tp)
            tile_paths.append(tp)
    return path, tile_paths


def _collect_own_edge_ink(
    label: str,
    plan: _Plan,
    pages: _Pages,
    target_idx: int,
) -> tuple[list[int], set[tuple[int, images.Box]], tuple[int, ...]]:
    """Scan hit pages 1 at a time and return indices with tiles, own `edge_ink` keys, and their pages."""
    hit_indices: list[int] = []
    edge_keys: set[tuple[int, images.Box]] = set()
    edge_pages: set[int] = set()
    for i, r in enumerate(pages.raws):
        finds = plan.found[i]
        if not (finds.matches or finds.skipped):
            continue
        hit_indices.append(i)
        eligible = [m for m in finds.skipped if _infill_eligible(plan.new.badge, pages.laid[i], m)]
        if not (finds.matches or eligible):
            continue
        page_rgb = plan.rgb if i == target_idx else geometry_cmd.decode_page(label, r)
        own_page = pages.indexes[i]
        for m in (*finds.matches, *eligible):
            if outcome.mask_edge_ink(page_rgb, m.box, m.mask):
                edge_keys.add((i, m.tight))
                edge_pages.add(own_page)
    return hit_indices, edge_keys, tuple(sorted(edge_pages))


def _save_infill_sheets(
    cfg: config.Config,
    args: BlankArgs,
    plan: _Plan,
    pages: _Pages,
) -> _SavedSheets:
    """Save capped 1:1 LaMa infill previews plus all flat hits and paginated outlined crops for remaining hits."""
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    n = pages.indexes.index(plan.page)
    hit_indices, edge_ink_keys, edge_ink_pages = _collect_own_edge_ink(label, plan, pages, n)
    part = _partition_infill_hits(plan, pages, n, edge_ink_keys)
    inpainter = inpaint.for_config(cfg) if part.selected_by_page else None
    stacked_tiles: list[tuple[str, Image.Image]] = []
    grid_tiles: list[tuple[str, Image.Image]] = []
    for i in hit_indices:
        page_rgb = plan.rgb if i == n else geometry_cmd.decode_page(label, pages.raws[i])
        own_page = pages.indexes[i]
        for m in plan.found[i].matches:
            found_m = badges.as_found("", own_page, m)
            base_lbl = f"page {own_page} {badges.paint_text(found_m['fill'], shape=found_m['shape'])}"
            tile_label = _edge_ink_label(base_lbl, edge_ink=(i, m.tight) in edge_ink_keys)
            stacked_tiles.append((tile_label, unit_pair(page_rgb, found_m, vertical=True)))
        for m in part.selected_by_page.get(i, []):
            infill_m: badges.Found = {**badges.as_found("", own_page, m), "flat": False}
            base_lbl = f"page {own_page} infill preview, ring {round(100 * m.ring_frac)}%"
            tile_im = unit_pair(page_rgb, infill_m, inpainter=inpainter, vertical=True)
            stacked_tiles.append((_edge_ink_label(base_lbl, edge_ink=(i, m.tight) in edge_ink_keys), tile_im))
        grid_tiles.extend(
            (
                _edge_ink_label(
                    f"page {own_page} infill outline, ring {round(100 * m.ring_frac)}%",
                    edge_ink=(i, m.tight) in edge_ink_keys,
                ),
                _outlined_crop(page_rgb, m, FOUND),
            )
            for m in part.overflow_by_page.get(i, [])
        )
        grid_tiles.extend(
            (
                f"page {own_page} skipped on art, ring {round(100 * m.ring_frac)}%",
                _outlined_crop(page_rgb, m, SKIPPED),
            )
            for m in part.ineligible_by_page.get(i, [])
        )
    eligible_on_target = {m.tight for m in [*part.selected_by_page.get(n, ()), *part.overflow_by_page.get(n, ())]}
    target_sheet = _sheet(plan.rgb, plan.box, plan.points, plan.found[n], eligible_skipped=eligible_on_target)
    path, tile_paths = _write_infill_sheets(cfg, args, plan.page, target_sheet, (stacked_tiles, grid_tiles))
    return _SavedSheets(path, tile_paths, part.rendered_infill, part.total_infill, edge_ink_pages, len(edge_ink_keys))


def _infill_preview_notes(saved: _SavedSheets) -> list[str]:
    notes: list[str] = []
    if saved.rendered_infill < saved.total_infill:
        notes.append(
            f"preview: LaMa rendered {saved.rendered_infill} of {saved.total_infill} infill hits"
            f" (remaining {saved.total_infill - saved.rendered_infill} shown as outlined crops)"
        )
    if saved.edge_ink_count > 0:
        notes.append(
            f"warning: {saved.edge_ink_count} hit(s) on this file have ink crossing the mask edge"
            f" (pages: {', '.join(map(str, saved.edge_ink_pages))}); inspect [edge ink!] tiles carefully"
        )
    return notes


def _save_sheets(cfg: config.Config, args: BlankArgs, plan: _Plan, pages: _Pages) -> _SavedSheets:
    if args.infill:
        return _save_infill_sheets(cfg, args, plan, pages)
    label = geometry_cmd.target_label(args.chapter, is_file=args.is_file)
    n = pages.indexes.index(plan.page)
    tiles_list: list[tuple[str, Image.Image]] = []
    for i, r in enumerate(pages.raws):
        if not (plan.found[i].matches or plan.found[i].skipped):
            continue
        page_rgb = plan.rgb if i == n else geometry_cmd.decode_page(label, r)
        own_page = pages.indexes[i]
        tiles_list.extend(
            page_tiles(
                f"page {own_page}",
                page_rgb,
                [badges.as_found("", own_page, m) for m in plan.found[i].matches],
                [badges.as_found("", own_page, m) for m in plan.found[i].skipped],
            )
        )
    tag = geometry_cmd.target_tag(args.chapter, is_file=args.is_file)
    with geometry_cmd.workspace(cfg) as work:
        dest = geometry_cmd.sheet_folder(work)
        path = dest / f"blank-{tag}-{plan.page}.png"
        _sheet(plan.rgb, plan.box, plan.points, plan.found[n]).save(path)
        tile_paths: list[Path] = []
        for idx, sheet_im in enumerate(matches_sheets(tiles_list), 1):
            suffix = "" if idx == 1 else f"-{idx}"
            tp = dest / f"blank-{tag}-{plan.page}-matches{suffix}.png"
            sheet_im.save(tp)
            tile_paths.append(tp)
    return _SavedSheets(path, tile_paths, 0, 0)


def propose(cfg: config.Config, args: BlankArgs) -> list[str]:
    """Propose a paint template, writing only its sheets; return the lines to print with its digest."""
    plan, pages = _plan(cfg, args)
    if plan.summary is not None:
        _check_matched_undoable(cfg, plan.new.badge, plan.summary.matched_pub_ids)
        geometry_cmd.save_proposal_cache(
            cfg,
            plan.digest,
            plan.inputs.key,
            plan.inputs.state,
            geometry_cmd.ProposalCache(plan.summary.matched_pub_ids),
        )
    saved = _save_sheets(cfg, args, plan, pages)
    return [
        *_lines(args, plan, pages),
        *_infill_preview_notes(saved),
        f"sheet: {saved.sheet}",
        *(f"matches: {tp}" for tp in saved.tile_paths),
        f"digest: {plan.digest} (record it with --record DIGEST)",
    ]


def _geometry_json(args: BlankArgs, *, exact: bool) -> str:
    solid = args.infill
    obj: dict[str, Json] = {
        "kind": "paint",
        "fill": None if args.fill is None else list(args.fill),
        "shape": bool(args.points) or solid,
        "infill": args.infill,
    }
    if solid:
        obj["solid"] = True
    if exact:
        obj["exact"] = True
    return json.dumps(obj, separators=(",", ":"))


def _check_write_determiner(conn: db.Connection, args: BlankArgs) -> str:
    determiner = geometry_cmd.resolve_determiner(conn, args.resolves)
    if args.infill and resolver_store.active_resolve() is not None and determiner == decision_store.ML:
        msg = "infill is refused for ML-determined decisions"
        raise workflow.Refused(msg)
    return determiner


class _WriteCtx(NamedTuple):
    plan: _Plan
    pages: _Pages
    matched: Sequence[int]


def _meta(args: BlankArgs, plan: _Plan) -> geometry_cmd.ProposalMeta:
    inp = plan.inputs
    return geometry_cmd.ProposalMeta(
        int(inp.chapter["series_id"]),
        inp.key,
        inp.state,
        args.chapter,
        args.is_file,
        inp.chapter,
        plan.digest,
        args.resolves,
        plan.learned_on,
        plan.limit,
    )


def _write_blank(
    cfg: config.Config,
    conn: db.Connection,
    args: BlankArgs,
    ctx: _WriteCtx,
) -> tuple[int, list[str]]:
    plan, pages, matched = ctx.plan, ctx.pages, ctx.matched
    _check_matched_undoable(cfg, plan.new.badge, matched)
    n = pages.indexes.index(plan.page)
    matched_hit = next((m for m in plan.found[n].matches if badges.overlaps(m.tight, plan.box)), None)
    if matched_hit is not None:
        mine, as_infill = matched_hit, False
    elif args.infill:
        mine, as_infill = next(m for m in plan.found[n].skipped if badges.overlaps(m.tight, plan.box)), True
    else:
        msg = f"{geometry_cmd.target_label(args.chapter, is_file=args.is_file)}: own match missing"
        raise workflow.Refused(msg)
    found_preview = badges.as_found("", plan.page, mine)
    if as_infill:
        found_preview["flat"] = False
    preview_inpainter = inpaint.for_config(cfg) if as_infill else None

    def _check_det(c: db.Connection) -> str:
        return _check_write_determiner(c, args)

    spec = geometry_cmd.SearchDecisionWrite(
        _meta(args, plan),
        "paint",
        command_text(args),
        badges.search_key(plan.new.badge),
        _geometry_json(args, exact=plan.new.badge.exact),
        plan.page,
        mine.box,
        None,
        unit_pair(plan.rgb, found_preview, inpainter=preview_inpainter, vertical=args.infill),
        _sheet(plan.rgb, plan.box, plan.points, plan.found[n]),
        matched,
        state,
        "paint",
        _check_det,
    )
    act, tail = geometry_cmd.write_search_decision(cfg, conn, spec)
    return act, [*_lines(args, plan, pages), *tail]


def record(cfg: config.Config, conn: db.Connection, args: BlankArgs, given: str) -> tuple[int, list[str]]:
    """Record a paint proposal in 1 act when its digest is still `given`; return `(act_id, lines)`."""
    geometry_cmd.ensure_record_allowed()
    plan, pages = _plan(cfg, args, run_check=False)
    matched = geometry_cmd.matched_for_record(
        cfg,
        _meta(args, plan),
        given,
        lambda files: _run_paint_check(cfg, files, plan.new),
    )
    return _write_blank(cfg, conn, args, _WriteCtx(plan, pages, matched))


def _save_resolve_other_sheets(
    cfg: config.Config,
    args: BlankArgs,
    page: int,
    looks: Sequence[PaintLook],
) -> list[Path]:
    """Render up to `PAINT_LOOKS_MAX` cross-file hits at 1:1 vertical (`INFILL_PREVIEW_PAD`)."""
    top = list(looks[:PAINT_LOOKS_MAX])
    inpainter = inpaint.for_config(cfg) if any(lk.infill for lk in top) else None
    tiles: list[tuple[str, Image.Image]] = []
    for lk in top:
        cbz_pages = geometry_cmd.read_cbz(lk.cbz)
        if cbz_pages is None:
            msg = f"{lk.label}: its archive cannot be read ({lk.cbz.name})"
            raise workflow.Refused(msg)
        if lk.page not in cbz_pages.indexes:
            msg = f"{lk.label}: page {lk.page} is missing from its archive ({lk.cbz.name})"
            raise workflow.Refused(msg)
        idx = cbz_pages.indexes.index(lk.page)
        rgb = geometry_cmd.decode_page(lk.label, cbz_pages.raws[idx])
        found_m = badges.as_found(lk.label, lk.page, lk.match)
        found_m["flat"] = not lk.infill
        kind_text = "infill" if lk.infill else "flat"
        hits_note = f" ({lk.flagged_count} flagged hits)" if lk.flagged_count > 1 else ""
        tile_label = _edge_ink_label(
            f"{lk.label} page {lk.page} {kind_text} grad={lk.match.grad:.2f}{hits_note}",
            edge_ink=lk.edge_ink,
        )
        tiles.append((tile_label, unit_pair(rgb, found_m, inpainter=inpainter, vertical=True)))
    tag = geometry_cmd.target_tag(args.chapter, is_file=args.is_file)
    paths: list[Path] = []
    with geometry_cmd.workspace(cfg) as work:
        dest = geometry_cmd.sheet_folder(work)
        for idx, sheet_im in enumerate(geometry_cmd.stacked_sheets(tiles), 1):
            suffix = "" if idx == 1 else f"-{idx}"
            tp = dest / f"blank-{tag}-{page}-others{suffix}.png"
            sheet_im.save(tp)
            paths.append(tp)
    return paths


def _confirm_full_blank(
    cfg: config.Config,
    conn: db.Connection,
    args: BlankArgs,
    target: tuple[_Plan, _Pages],
    *,
    on_progress: Callable[[], object] | None = None,
) -> tuple[int, list[str]]:
    plan, pages = target
    files = geometry_cmd.load_series_chapters(cfg, plan.inputs.chapter["series_id"], plan.learned_on)
    summary = _run_paint_check(cfg, files, plan.new, on_progress=on_progress)
    return _write_blank(cfg, conn, args, _WriteCtx(plan._replace(summary=summary), pages, summary.matched_pub_ids))


def _confirm_cached_blank(
    cfg: config.Config,
    conn: db.Connection,
    args: BlankArgs,
    state_ctx: tuple[_Plan, _Pages, geometry_cmd.ProposalCache],
    *,
    on_progress: Callable[[], object] | None = None,
) -> tuple[int, list[str]]:
    plan, pages, cached = state_ctx
    delta = geometry_cmd.delta_series_rows(cfg, int(plan.inputs.chapter["series_id"]), plan.learned_on, cached)
    if delta is None:
        return _confirm_full_blank(cfg, conn, args, (plan, pages), on_progress=on_progress)
    files, current_pub_ids = delta
    delta_checked = 0
    delta_matched: set[int] = set()
    if files.open_rows or files.pub_rows:
        delta_summary = _run_paint_check(cfg, files, plan.new, on_progress=on_progress)
        delta_checked = delta_summary.open_checked + delta_summary.pub_checked
        delta_matched = set(delta_summary.matched_pub_ids)
        plan = plan._replace(summary=delta_summary)
    matched = sorted({i for i in cached.matched_pub_ids if i in current_pub_ids} | delta_matched)
    act, lines = _write_blank(cfg, conn, args, _WriteCtx(plan, pages, matched))
    lines.insert(1, f"series check reused from previous call; {delta_checked} new file(s) checked")
    return act, lines


def _flagged_other_lines(looks: Sequence[PaintLook]) -> list[str]:
    if looks and all(lk.flagged_count == 0 for lk in looks):
        lk = looks[0]
        kind_text = "infill" if lk.infill else "flat"
        return [f"other-file sanity check (0 flagged): {lk.label} page {lk.page} {kind_text} grad={lk.match.grad:.2f}"]
    edge_cnt = sum(1 for lk in looks if lk.edge_ink)
    weak_cnt = sum(1 for lk in looks if lk.match.grad < RESOLVE_WEAK_GRAD)
    lines = [
        (
            f"flagged {len(looks)} other file(s) for inspection"
            f" ({edge_cnt} edge ink, {weak_cnt} grad < {RESOLVE_WEAK_GRAD:.2f})"
        )
    ]
    if len(looks) > PAINT_LOOKS_MAX:
        extra = ", ".join(
            f"{lk.label} page {lk.page}" + (f" ({lk.flagged_count} flagged hits)" if lk.flagged_count > 1 else "")
            for lk in looks[PAINT_LOOKS_MAX:]
        )
        lines.append(f"other flagged files not shown ({len(looks) - PAINT_LOOKS_MAX}): {extra}")
    return lines


def _apply_previewed(
    cfg: config.Config, conn: db.Connection, args: BlankArgs, folder: Path
) -> tuple[int | None, list[str]]:
    """Preview own file first; on Call 2 preview flagged (or 1 sanity-check) other-file hit before Call 3 records."""
    beat = workflow.Heartbeat(conn, resolver_store.OWNER).beat
    plan, pages = _plan(cfg, args, run_check=False, on_progress=beat)
    marker = geometry_cmd.marker_path(folder, plan.digest, "preview")
    shown = geometry_cmd.marker_path(folder, plan.digest, "others")
    cache_file = geometry_cmd.proposal_cache_path(cfg, plan.digest)
    if shown.is_file():
        cached = geometry_cmd.load_proposal_cache(cfg, plan.digest, plan.inputs.key, plan.inputs.state)
        if cached is not None:
            act, out = _confirm_cached_blank(cfg, conn, args, (plan, pages, cached), on_progress=beat)
        else:
            act, out = _confirm_full_blank(cfg, conn, args, (plan, pages), on_progress=beat)
        geometry_cmd.clear_resolve_markers(marker, shown, cache_file)
        return act, out
    if marker.is_file():
        files = geometry_cmd.load_series_chapters(cfg, plan.inputs.chapter["series_id"], plan.learned_on)
        own_label = geometry_cmd.scan_label(args.chapter, is_file=args.is_file)
        summary, looks = _run_resolve_paint_check(cfg, files, plan.new, own_label, on_progress=beat)
        _check_matched_undoable(cfg, plan.new.badge, summary.matched_pub_ids)
        if looks:
            other_paths = _save_resolve_other_sheets(cfg, args, plan.page, looks)
            geometry_cmd.save_proposal_cache(
                cfg,
                plan.digest,
                plan.inputs.key,
                plan.inputs.state,
                geometry_cmd.ProposalCache(
                    summary.matched_pub_ids,
                    list(summary.checked_open_ids),
                    list(summary.checked_pub_ids),
                ),
            )
            shown.write_text("ok\n", encoding="utf-8")
            return None, [
                *_lines(args, plan._replace(summary=summary), pages),
                *_flagged_other_lines(looks),
                *(f"matches: {tp}" for tp in other_paths),
                (
                    "other-file preview written (nothing recorded): Read every matches sheet above; if clean,"
                    " re-run the exact same command with --apply-if-clean to record, else adjust the box/shape"
                    " or record no_safe_geometry"
                ),
                f"digest: {plan.digest}",
            ]
        act, out = _write_blank(
            cfg, conn, args, _WriteCtx(plan._replace(summary=summary), pages, summary.matched_pub_ids)
        )
        geometry_cmd.clear_resolve_markers(marker, shown, cache_file)
        return act, out
    saved = _save_sheets(cfg, args, plan, pages)
    marker.write_text("ok\n", encoding="utf-8")
    return None, [
        *_lines(args, plan, pages),
        *_infill_preview_notes(saved),
        f"sheet: {saved.sheet}",
        *(f"matches: {tp}" for tp in saved.tile_paths),
        (
            "infill preview written (nothing recorded): Read every matches sheet above; if spotless, re-run the"
            " exact same command with --apply-if-clean to check the series and record, else adjust the box/shape or"
            " record no_safe_geometry"
        ),
        f"digest: {plan.digest}",
    ]


def apply_if_clean(cfg: config.Config, conn: db.Connection, args: BlankArgs) -> tuple[int | None, list[str]]:
    """Check and record immediately when clean; inside `junk resolve`, `--infill` requires a prior preview sheet."""
    active = resolver_store.active_resolve()
    if args.infill and active is not None:
        return _apply_previewed(cfg, conn, args, active[1])
    beat = workflow.Heartbeat(conn, resolver_store.OWNER).beat if active is not None else None
    plan, pages = _plan(cfg, args, run_check=True, on_progress=beat)
    matched = plan.summary.matched_pub_ids if plan.summary is not None else []
    if plan.summary is None or plan.summary.stage2_failures:
        geometry_cmd.save_proposal_cache(
            cfg, plan.digest, plan.inputs.key, plan.inputs.state, geometry_cmd.ProposalCache(matched)
        )
        saved = _save_sheets(cfg, args, plan, pages)
        tail = (
            "--apply-if-clean did not record: resolve failures before retrying"
            if resolver_store.active_resolve() is not None
            else "--apply-if-clean did not record: resolve failures or record manually with --record DIGEST"
        )
        return None, [
            *_lines(args, plan, pages),
            *_infill_preview_notes(saved),
            f"sheet: {saved.sheet}",
            *(f"matches: {tp}" for tp in saved.tile_paths),
            tail,
            f"digest: {plan.digest}",
        ]
    return _write_blank(cfg, conn, args, _WriteCtx(plan, pages, matched))
