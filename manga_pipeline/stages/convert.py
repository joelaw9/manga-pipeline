"""Stage convert (SPEC "Chapter stages", "Conversion", "Calibration"): re-encode the pages into a staged CBZ.

Re-encode the download's pages and write the store-mode CBZ of pages at <paths.staging>/<database id, first 8
characters>-<chapter id>-<claim count>.cbz. The database id in the name keeps a file left in staging by another database
from passing as this chapter's output; the claim count keeps 2 claims of 1 chapter from writing 1 file.

Every work file is in <paths.scratch>/<chapter id>-<claim count>/, removed when the stage ends, whatever the outcome;
the folders a killed run left are removed by process at its start (process.clean_scratch), not here. Nothing is written
in the series folder.
"""

import contextlib
import functools
import json
import logging
import shutil
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import BrokenExecutor, Executor
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict

from manga_pipeline import (
    archive,
    calibration_spread,
    config,
    db,
    edit,
    handled,
    images,
    inpaint,
    page_store,
    preflight,
    workflow,
)
from manga_pipeline.convert import calibrate, check, covers, image, notes, pages, plan, site_marks, tools, vship
from manga_pipeline.junk import dossier_store, infill_audit

log = logging.getLogger(__name__)
# A chapter's scratch folders: its extracted download and the pages it writes (process_chapter, then the staged file).
EXTRACTED, OUTPUT = "x", "out"


class ResultCover(covers.InsertedCover):
    """The volume cover a convert_result records: the cover the encode inserted, and the volume it is the cover of."""

    volume: str | None


class ConvertResult(TypedDict):
    """A chapter's convert_result (JSON): what the encode's record (image.process_chapter) says of the staged file."""

    route: str | None
    outcome: str
    quality: dict[str, int]
    mean_score: float | None
    min_score: float | None
    pages_in: int
    pages_out: int
    dropped: list[str]
    reshape: image.Reshape | None
    blanked: list[str]
    lifted: NotRequired[dict[str, int]]  # {page: site marks lifted}; none in a row of before site marks
    marks_left: NotRequired[dict[str, int]]  # {page: site marks left}
    cover: ResultCover | None
    cover_skipped: str | None
    gray: bool
    avif_rejected: str | None
    bytes_in: int
    bytes_out: int


class StagedPage(TypedDict):
    """An output page of the staged file as chapter.output_pages records it: index, name, width, height, bytes."""

    index: int
    name: str
    width: int
    height: int
    bytes: int


def read_result(text: str) -> ConvertResult:
    """Return a converted chapter's convert_result (JSON text). Unchecked."""
    return json.loads(text)


def read_output_pages(text: str) -> list[StagedPage]:
    """Return a converted chapter's output_pages (JSON text). Unchecked."""
    return json.loads(text)


@functools.cache
def loaded_scorer(kind: type[vship.Scorer], path: Path, gpu: int, threads: int) -> vship.Scorer:
    """Return 1 loaded, GPU-checked scorer per (class, path, gpu, threads) for the process.

    The library and its CUDA context are made once, not per chapter. kind: the scorer class (vship.Scorer).
    """
    return kind(path, gpu=gpu, threads=threads)


_held: dict[tuple[Callable[[int], Executor], int], Executor] = {}  # the page workers kept, at most 1 pool


def close_pool() -> None:
    """Stop the kept page workers, if any: their queued jobs are cancelled, the running ones waited for."""
    while _held:
        _held.popitem()[1].shutdown(cancel_futures=True)


def _workers(count: int) -> Executor:
    """Return the kept page workers, new ones when none are held or a worker has died."""
    key = (image.pool, count)
    try:
        _held[key].submit(int).result()
    except (KeyError, BrokenExecutor):
        close_pool()
        _held[key] = image.pool(count)
    return _held[key]


@contextlib.contextmanager
def encoder(
    cfg: config.Config,
    *,
    on_progress: Callable[[], object] | None = None,
) -> Generator[image.Encoder]:
    """Provide the image.Encoder of 1 chapter's (or 1 cover's) encodes.

    It holds the configured image tools, the process's loaded scorer and its page workers, both kept on leaving.
    An error stops the workers, so none still writes into the work folders its caller then deletes.
    """
    tool_paths = {name: str(config.abs_path(cfg["tools"][name])) for name in tools.NAMES}
    conv = cfg["convert"]
    scorer = loaded_scorer(vship.Scorer, config.abs_path(cfg["tools"]["vship"]), conv["gpu"], conv["score_threads"])
    try:
        yield image.Encoder(_workers(conv["workers"]), scorer, tool_paths, on_progress=on_progress)
    except BaseException:
        close_pool()
        raise


def staged_name(conn: db.Connection, chapter: db.Row) -> str:
    """<database id, 8 characters>-<chapter id>-<claim count>.cbz: 2 claims of 1 chapter never write 1 name."""
    return f"{db.database_id(conn)[:8]}-{workflow.claim_name(chapter)}.cbz"


def _edit(conn: db.Connection, chapter_id: int) -> edit.Edit:
    """Return the chapter's validated edit from its newest dossier.

    Raises edit.EditError when no dossier exists or its edit is malformed (a program error).
    """
    ch_edit = dossier_store.edit_for_chapter(conn, chapter_id)
    if ch_edit is None:
        msg = "no dossier for chapter: the junk stage wrote none (a program error)"
        raise edit.EditError(msg)
    return ch_edit


def _samples_wanted(row: calibrate.Group | None, chapter_id: int) -> bool:
    """Return whether this group takes samples from this chapter.

    It does with no row yet, or open with none from this chapter yet.
    """
    return row is None or not (row["fixed"] or any(s["chapter_id"] == chapter_id for s in row["samples"]))


def _sampling(stored: Mapping[str, calibrate.Group], chapter_plan: plan.RoutedPlan, chapter_id: int) -> bool:
    """Return whether a group the plan's AVIF outcome encodes takes samples from this chapter.

    stored: calibrate.rows.
    """
    return any(_samples_wanted(stored.get(g), chapter_id) for g in plan.avif_groups(chapter_plan))


def _calibrate(
    ctx: workflow.Context,
    chapter: db.Row,
    groups: Mapping[str, Sequence[calibrate.Unit]],
    *,
    encoder: image.Encoder,
    work: Path,
) -> tuple[dict[str, int], list[str]]:
    """Add this chapter's samples to the series' open groups; return {group: q} after, and a line per group it fixed.

    groups is calibrate.units of the pages it samples ({} when no group wants samples).
    """
    stored = calibrate.rows(ctx.conn, chapter["series_id"])
    fixed: list[str] = []
    for group, group_units in groups.items():
        row = stored.get(group)
        if not group_units or not _samples_wanted(row, chapter["id"]):
            continue
        picked = calibrate.pick(group_units, {s["sha1"] for s in row["samples"]} if row else set())
        if not picked:
            continue
        new = _samples(encoder, picked, work / f"calibrate-{group}")
        stored[group] = calibrate.add(
            ctx.conn, chapter, group, new, guard=lambda _conn: workflow.holds_claim(ctx, chapter)
        )
        log.info("series %s %s calibration: %s", chapter["series_id"], group, stored[group]["why"])
    for group, g in sorted(stored.items()):
        # the chapter whose samples fixed it added the last ones: a retry of it after a failed attempt finds it so
        if (
            g["fixed"]
            and g["origin"] == "computed"
            and g["samples"]
            and g["samples"][-1]["chapter_id"] == chapter["id"]
        ):
            fixed.append(_fixed_line(group, g))
    return calibrate.quality(stored), fixed


def _spread(
    ctx: workflow.Context, chapter: db.Row, routed: plan.RoutedPlan, enc: image.Encoder, work: Path
) -> list[str]:
    """Fix the series' groups from a spread of its files when it is due; return a line per group fixed.

    Due (calibration_spread.due) when the chapter's AVIF outcome has a page that is not cover-named, the series holds no
    fixed group and no samples, and it has at least 3 files. Its work folder is removed when it ends. No result (fewer
    than 3 usable files) writes nothing: the chapter samples.
    """
    if routed.outcomes.avif is None or all(q["cover"] for q in routed.kept()):
        return []
    series_id = chapter["series_id"]
    series_files = calibration_spread.files(ctx.cfg, ctx.conn, series_id)
    if not calibration_spread.due(calibrate.rows(ctx.conn, series_id), len(series_files)):
        return []
    try:
        result = calibration_spread.calibrate_series(
            series_files,
            plan.series_layout(ctx.conn, series_id),
            enc,
            work,
            lambda: preflight.share_present(ctx.cfg),
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if result.left_out:
        by_why: dict[str, list[str]] = {}
        for bad in result.left_out:
            by_why.setdefault(bad.why, []).append(bad.name)
        parts = [f"{why} ({len(names)}): {', '.join(names)}" for why, names in by_why.items()]
        log.warning("series %s spread: left out %d file(s): %s", series_id, len(result.left_out), "; ".join(parts))
    if not result.picked:
        log.info("series %s spread: fewer than %d usable files; it samples", series_id, calibration_spread.PICKED)
        return []
    lines = calibration_spread.write(
        ctx.conn, series_id, result, guard=lambda _conn: workflow.holds_claim(ctx, chapter)
    )
    for line in lines:
        log.info("series %s %s", series_id, line)
    return lines


def _fixed_line(group: str, g: calibrate.Group) -> str:
    """Return the calibration line of a group fixed: its quality, why and its samples' chapters."""
    chapters = ", ".join(str(c) for c in sorted({s["chapter_id"] for s in g["samples"]}))
    return f"calibration: {group} fixed at q{g['q']}: {g['why']}; samples of chapters {chapters}"


def _samples(encoder: image.Encoder, picked: Sequence[calibrate.Unit], work_dir: Path) -> list[calibrate.NewSample]:
    """Probe the picked units (calibrate.pick); return them as the samples calibrate.add stores."""
    scores = calibrate.probe(encoder, picked, work_dir)
    return [
        {
            "sha1": u["sha1"],
            "rendered": u["rendered"],
            "bytes_in": u["path"].stat().st_size,
            "scores": scores[u["sha1"]],
        }
        for u in picked
    ]


class _EncodedCover(NamedTuple):
    """A chapter's volume cover once its AVIF is encoded: the volume it is the cover of, and the cover routes reads."""

    volume: str
    cover: plan.VolumeCover


def _cover_skipped(chapter_plan: plan.ChapterPlan, rec: image.ChapterRecord, cover: _EncodedCover | None) -> str | None:
    """Why a chapter that takes a volume cover went out without it (None when it has it, or takes none)."""
    if cover is None or rec["cover"]:
        return None
    if rec["edits"] == "all":  # rendered pages: AVIF or PNG
        fmts = [images.AVIF if rec["outcome"] == "avif" else images.PNG]
    else:
        fmts = sorted({q["format"] for q in chapter_plan.kept() if not q["cover"]})
    wanted = images.AVIF if rec["outcome"] == "avif" else plan.cover_format(fmts)
    if wanted == images.AVIF:
        return f"its AVIF cover scored {cover.cover['avif']['score']}, below the floor"
    return f"its {rec['outcome']} pages ({', '.join(fmts)}) share no cover format"


def _output_pages(out_dir: Path, rec: image.ChapterRecord) -> list[StagedPage]:
    out: list[StagedPage] = []
    for i, p in enumerate(rec["output"]):
        w, h = images.page_size(out_dir / p["name"])
        out.append(
            {"index": i, "name": p["name"], "width": w, "height": h, "bytes": (out_dir / p["name"]).stat().st_size}
        )
    return out


def _post_check(staged: Path, rec: image.ChapterRecord, chapter_plan: plan.ChapterPlan, *, workers: int = 1) -> None:
    """RuntimeError naming every failed post-check of the staged file."""
    fails = check.check(staged, rec, chapter_plan.kept(), workers=workers)
    if fails:
        msg = f"post-check failed: {'; '.join(fails)}"
        raise RuntimeError(msg)


def run(ctx: workflow.Context, chapter: db.Row) -> workflow.OUTCOMES:
    """Convert the chapter's download into its staged CBZ in its own scratch folder, removed whatever the outcome.

    A download renamed away is dropped first (handled.renamed). A missing or malformed edit, a page that cannot be
    taken or an edit that drops every page is needs_human.
    """
    cfg = ctx.cfg
    if why := handled.renamed(cfg, ctx.conn, chapter):
        return workflow.Dropped(why)
    try:
        edit = _edit(ctx.conn, chapter["id"])
    except plan.EditError as e:
        return workflow.NeedsHuman(str(e))
    scratch = config.abs_path(cfg["paths"]["scratch"]) / workflow.claim_name(chapter)
    try:
        return _convert(ctx, chapter, edit, scratch=scratch)
    finally:
        try:
            shutil.rmtree(scratch)
        except FileNotFoundError:
            pass
        except OSError as e:  # the outcome stands; the folder is reported, not hidden
            log.warning("chapter %s: scratch folder %s not removed: %s", chapter["id"], scratch, e)


def _convert(
    ctx: workflow.Context, chapter: db.Row, ch_edit: edit.Edit, *, scratch: Path
) -> workflow.Done | workflow.NeedsHuman:
    x_dir, out_dir = scratch / EXTRACTED, scratch / OUTPUT
    with encoder(ctx.cfg, on_progress=ctx.beat) as enc:
        try:
            chapter_plan = _plan(ctx, chapter, ch_edit, x_dir, enc)
        except (plan.NeedsHuman, edit.EditError) as e:
            return workflow.NeedsHuman(str(e))
        chapter_plan, rec, cover, calibrated, marks, painted = _encode(ctx, chapter, chapter_plan, enc, scratch)
    audits = _infill_audits(ch_edit, chapter_plan, x_dir, painted)
    workflow.holds_claim(ctx, chapter)
    infill_audit.save(ctx.cfg, audits, infill_audit.targets(ctx.conn, chapter["id"]))
    staged = config.abs_path(ctx.cfg["paths"]["staging"]) / staged_name(ctx.conn, chapter)
    size = _write_staged(
        staged,
        rec,
        chapter_plan,
        scratch,
        workers=min(ctx.cfg["convert"]["workers"], check.CHECK_WORKERS),
    )
    result = _result(chapter_plan, rec, cover, marks)
    chapter_notes = notes.notes(
        chapter_plan,
        rec,
        sizes=notes.Sizes(size, config.to_local(ctx.cfg, chapter["download_path"]).stat().st_size),
        odd_chroma=_odd_chroma(chapter_plan, x_dir) if rec["outcome"] == "avif" else [],  # only an AVIF re-encodes
        calibrated=calibrated,
    ) + notes.site_marks(marks)
    output_pages = _output_pages(out_dir, rec)
    if result["cover_skipped"]:
        log.warning(
            "chapter %s: volume %s cover not inserted: %s",
            chapter["id"],
            None if cover is None else cover.volume,
            result["cover_skipped"],
        )

    def record(conn: db.Connection) -> None:
        conn.execute(
            "UPDATE chapter SET staged_path = %s, staged_size = %s, convert_result = %s,"
            " output_pages = %s WHERE id = %s",
            (config.to_stored(ctx.cfg, staged), size, json.dumps(result), json.dumps(output_pages), chapter["id"]),
        )
        workflow.replace_notes(conn, chapter["id"], notes.PREFIX, chapter_notes)

    log.info(
        "chapter %s: %s via %s, %d -> %d pages, %d -> %d bytes",
        chapter["id"],
        rec["outcome"],
        rec["route"],
        rec["pages"],
        len(rec["output"]),
        rec["bytes_in"],
        rec["bytes_out"],
    )
    return workflow.Done(record)


def _plan(
    ctx: workflow.Context,
    chapter: db.Row,
    ch_edit: edit.Edit,
    x_dir: Path,
    enc: image.Encoder,
) -> plan.ChapterPlan:
    """Return the chapter's plan: its download extracted into x_dir and measured.

    The stored page rows are used where they exist; a strip's rows are scanned in the page workers. Raises
    plan.NeedsHuman (a page that cannot be taken, an edit that drops every page) or edit.EditError / plan.EditError.
    """
    cbz = config.to_local(ctx.cfg, chapter["download_path"])
    files, members, problems = pages.extract_members(cbz, x_dir)
    if problems:
        msg = "; ".join(problems)
        raise plan.NeedsHuman(msg)
    measured = images.measure_pages(cbz, known=page_store.load(ctx.conn, chapter["id"]), members=members)
    chapter_plan = plan.build_from_members(
        f"chapter {chapter['id']}",
        [(p, f, raw) for p, f, (_, raw) in zip(measured, files, members, strict=True)],
        ch_edit,
        plan.series_layout(ctx.conn, chapter["series_id"]),
        each=enc.map,
    )
    if not chapter_plan.kept():
        raise plan.NeedsHuman(plan.DROPS_EVERY_PAGE)
    return chapter_plan


class _CoverFile(NamedTuple):
    """A chapter's volume cover as handed over (volume_cover): its volume, its file's bytes, the width it goes in at."""

    volume: str
    data: bytes
    width: int


def _volume_cover(ctx: workflow.Context, chapter: db.Row, chapter_plan: plan.ChapterPlan) -> _CoverFile | None:
    """Return the chapter's volume cover, or None when it takes none.

    The cover's volume and file: read and checked, at the width it goes in at.
    """
    row = ctx.conn.execute("SELECT * FROM volume_cover WHERE chapter_id = %s", (chapter["id"],)).fetchone()
    if row is None:
        return None
    return _CoverFile(row["volume"], covers.load(ctx.cfg, row), covers.width(chapter_plan))


def _infill_audits(
    ch_edit: edit.Edit, chapter_plan: plan.ChapterPlan, x_dir: Path, painted: Mapping[str, Path]
) -> dict[int, infill_audit.Pair]:
    """Return the audit pictures of the edit's infills (infill_audit.crop), from their pages in x_dir and painted."""
    by_page: dict[int, list[edit.InfillOp]] = {}
    for op in ch_edit["ops"]:
        if op["op"] == "infill":
            by_page.setdefault(op["page"], []).append(op)
    names = {q["index"]: q["name"] for q in chapter_plan.pages}
    out: dict[int, infill_audit.Pair] = {}
    for page, ops in by_page.items():
        name = names[page]
        if name not in painted:
            msg = f"page {name} has an infill and was not painted (a program error)"
            raise ValueError(msg)
        before, _ = images.open_image(x_dir / name)
        after, _ = images.open_image(painted[name])
        out |= infill_audit.crop(ops, before, after)
    return out


def _odd_chroma(chapter_plan: plan.ChapterPlan, x_dir: Path) -> list[str]:
    """Return the kept colour-class JPEG pages whose subsampling avifenc cannot keep (stored 444; headers read)."""
    jpegs = [
        q["name"]
        for q in chapter_plan.kept()
        if q["format"] == images.JPEG and q["chroma"] == "444" and chapter_plan.classes[q["name"]] not in plan.GRAYISH
    ]
    return [name for name in jpegs if images.odd_jpeg_chroma((x_dir / name).read_bytes())]


def _lift_marks(
    enc: image.Encoder, chapter_plan: plan.ChapterPlan, x_dir: Path
) -> tuple[plan.ChapterPlan, notes.SiteMarks]:
    """Return the plan with the site marks' lifts its own pages allow, and what was lifted and left.

    A page series' kept pages but the cover-named are searched in the page workers; the plan is as it was when nothing
    is lifted.
    """
    if chapter_plan.layout.kind != "pages":
        return chapter_plan, notes.SiteMarks({}, {}, [])
    names = [q["name"] for q in chapter_plan.kept() if not q["cover"]]
    found = enc.map(site_marks.find, [x_dir / name for name in names])
    places = [place for page in found for place in page]
    if not places:
        return chapter_plan, notes.SiteMarks({}, {}, [])
    lifts, left = enc.pool.submit(site_marks.solve, places).result()
    chapter_plan, covered = plan.add_lifts(chapter_plan, lifts)
    return chapter_plan, notes.SiteMarks(
        dict(Counter(one.page for one in lifts)), dict(Counter(left)), sorted({b["page"] for b in covered})
    )


class _Encoded(NamedTuple):
    """What _encode leaves.

    The plan with its lifts, the encode's record, the cover, calibration lines, the marks, the painted pages
    (image.paint_pages).
    """

    chapter_plan: plan.ChapterPlan
    rec: image.ChapterRecord
    cover: _EncodedCover | None
    calibrated: list[str]
    marks: notes.SiteMarks
    painted: dict[str, Path]


def _encode(
    ctx: workflow.Context,
    chapter: db.Row,
    chapter_plan: plan.ChapterPlan,
    enc: image.Encoder,
    scratch: Path,
) -> _Encoded:
    """Execute the plan with the run's encoder (enc).

    Return the plan with the site marks' lifts, image.process_chapter's record, the volume cover encoded, the lines of
    the calibration groups it fixed, the site marks and the painted pages.

    The site marks are searched first (a lift changes the plan's render), then the volume cover's AVIF, the route, the
    calibration spread when due, the pages, the calibration samples and the encode.
    """
    work = scratch / "work"
    cover_file = _volume_cover(ctx, chapter, chapter_plan)
    chapter_plan, marks = _lift_marks(enc, chapter_plan, scratch / EXTRACTED)
    # before the route: an AVIF cover that passed can make the chapter AVIF
    cover = None if cover_file is None else _cover(enc, cover_file, work / "cover")
    routed = _route(chapter, chapter_plan, None if cover is None else cover.cover)
    spread = _spread(ctx, chapter, routed, enc, work / "spread")
    sampling = _sampling(calibrate.rows(ctx.conn, chapter["series_id"]), routed, chapter["id"])
    prepared = _pages(routed, scratch, enc, sampling=sampling, cfg=ctx.cfg)
    routed.quality, calibrated = _calibrate(ctx, chapter, prepared.units, encoder=enc, work=work)
    calibrated = list(dict.fromkeys(spread + calibrated))
    rec = image.process_chapter(
        image.PageFiles.of(scratch / EXTRACTED, prepared.encoded),
        scratch / OUTPUT,
        work_dir=work / "encode",
        encoder=enc,
        chapter_plan=routed,
    )
    return _Encoded(chapter_plan, rec, cover, calibrated, marks, prepared.painted)


def _cover(enc: image.Encoder, cover_file: _CoverFile, work_dir: Path) -> _EncodedCover:
    """Return the volume cover with its AVIF encode (image.Encoder.cover), and its volume."""
    avif = enc.cover(cover_file.data, cover_file.width, work_dir)
    return _EncodedCover(cover_file.volume, {"data": cover_file.data, "width": cover_file.width, "avif": avif})


def _route(chapter: db.Row, chapter_plan: plan.ChapterPlan, cover: plan.VolumeCover | None) -> plan.RoutedPlan:
    """Return the plan with its route and outcomes (cover: the volume cover with its AVIF encode, when it takes one).

    A mix of formats that stays untouched is logged.
    """
    routed = plan.routes(chapter_plan, cover=cover)
    if routed.route == "untouched-flag":
        log.warning(
            "chapter %s: formats %s mix with others: untouched",
            chapter["id"],
            sorted({q["format"] for q in chapter_plan.kept()}),
        )
    return routed


@dataclass
class _Pages:
    """The page step's outputs: the rendered PNGs, the calibration units and the painted pages.

    The rendered PNGs the encode reads ([] when the plan renders nothing), the calibration units of the pages the
    chapter samples ({} when it samples none) and the painted pages by name (image.paint_pages).
    """

    encoded: list[Path]
    units: dict[str, list[calibrate.Unit]]
    painted: dict[str, Path]


def _pages(
    chapter_plan: plan.RoutedPlan, scratch: Path, enc: image.Encoder, *, sampling: bool, cfg: config.Config
) -> _Pages:
    """Make the pages the encode and the calibration read, rendered in the page workers.

    Blanks and lifts apply to both outcomes of the rendered chapter they make; calibration samples take the unpainted
    pages, so a rendered chapter with either is rendered unpainted too when a group wants its samples (sampling).
    """
    x_dir = scratch / EXTRACTED
    avif_first = chapter_plan.outcomes.avif is not None
    needs_inpaint = avif_first and any(b["mask"] is not None and not b["flat"] for b in chapter_plan.edits["blank"])
    inpainter = inpaint.for_config(cfg) if needs_inpaint else None
    paint_each = functools.partial(image.on_pages, workers=cfg["convert"]["page_threads"], on_progress=enc.on_progress)
    painted = (
        image.paint_pages(
            chapter_plan,
            x_dir,
            scratch / "painted",
            inpainter=inpainter,
            each=paint_each,
        )
        if avif_first
        else {}
    )
    rendered: list[Path]
    encoded: list[Path]
    rendered = encoded = []
    render = functools.partial(image.render, runs=cfg["convert"]["workers"], each=enc.map)
    if chapter_plan.render:
        if not painted or sampling:
            rendered = encoded = render(chapter_plan, x_dir, scratch / "render")
        if painted:
            sources = image.sources(chapter_plan, x_dir, painted, scratch / "sources")
            encoded = render(chapter_plan, sources, scratch / "render-painted")
    return _Pages(encoded, calibrate.units(chapter_plan, x_dir, rendered) if sampling else {}, painted)


def _write_staged(
    staged: Path,
    rec: image.ChapterRecord,
    chapter_plan: plan.ChapterPlan,
    scratch: Path,
    *,
    workers: int = 1,
) -> int:
    """Build and post-check the CBZ in local scratch, then stream it to staged and verify; return its size.

    A staged file that fails is deleted: none is left behind without its chapter's record.
    """
    out_dir = scratch / OUTPUT
    local_cbz = scratch / "staged.cbz"
    archive.write_local(local_cbz, ((p["name"], (out_dir / p["name"]).read_bytes()) for p in rec["output"]))
    _post_check(local_cbz, rec, chapter_plan, workers=workers)
    try:
        return archive.stream_copy(local_cbz, staged)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def _result(
    chapter_plan: plan.ChapterPlan, rec: image.ChapterRecord, cover: _EncodedCover | None, marks: notes.SiteMarks
) -> ConvertResult:
    """Return the chapter's convert_result from the encode's record, the volume cover it was given and its marks."""
    return {
        "route": rec["route"],
        "outcome": rec["outcome"],
        "quality": rec["quality"],
        "mean_score": rec["mean_score"],
        "min_score": rec["min_score"],
        "pages_in": rec["pages"],
        "pages_out": len(rec["output"]),
        "dropped": rec["dropped"],
        "reshape": rec.get("reshape"),
        "blanked": rec["blanked"],
        "lifted": marks.lifted,
        "marks_left": marks.left,
        "cover": None if rec["cover"] is None else {**rec["cover"], "volume": None if cover is None else cover.volume},
        "cover_skipped": _cover_skipped(chapter_plan, rec, cover),
        "gray": rec["gray"],
        "avif_rejected": rec.get("avif_rejected"),
        "bytes_in": rec["bytes_in"],
        "bytes_out": rec["bytes_out"],
    }
