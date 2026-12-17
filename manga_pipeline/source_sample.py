"""Source review's samples (SPEC "Source review", Samples): `source sample`, which judges a manga's copies.

A sample's pages come through Suwayomi's reader API into a CBZ under <paths.scratch>/source/, never the downloads
folder; it is checked as validate checks a download, scanned and decided as the junk stage does with the series'
stored decisions, writing nothing, and judged by the better-copy rule. Returns the lines it prints.
"""

import logging
import shutil
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from manga_pipeline import (
    config,
    db,
    images,
    library_copy,
    redownload,
    source_review,
    validation,
    workflow,
)
from manga_pipeline.clients import suwayomi
from manga_pipeline.convert import plan
from manga_pipeline.junk import candidates, chapter_scan, ocr, store
from manga_pipeline.replies import suwayomi as suwayomi_replies
from manga_pipeline.stages import junk as junk_stage

log = logging.getLogger(__name__)
FOLDER = "source"  # below paths.scratch: every sample's folder


@dataclass(frozen=True)
class Sampling:
    """What every chapter of 1 sample is judged with: the series' stored state and the manga's chapters."""

    ctx: workflow.Context
    series: db.Row
    layout: plan.SeriesLayout  # the series' layout and page aspects
    folder: Path  # this sample's folder
    files: list[db.Row]  # the series' confirmed published files, in chapter order
    listed: list[suwayomi_replies.Chapter]  # the manga's chapters
    known: list[validation.Published]  # what validation compares a sample with


def sample(ctx: workflow.Context, series_id: int, manga_id: int, n: int) -> list[str]:
    """Judge the manga's copies of the series' latest n files of a run; return the lines to print.

    Empties <paths.scratch>/source/ first (a killed run's files never stay) and deletes the sample's folder at the
    end, also after a failure.
    """
    if n < 1:
        msg = f"--chapters must be at least 1, got {n}"
        raise workflow.Refused(msg)
    series = source_review.reviewed(ctx, series_id)
    if source_review.layout(ctx.conn, series_id) is None:
        msg = f"series {series_id} has no layout yet"
        raise workflow.Refused(msg)
    layout = plan.series_layout(ctx.conn, series_id)
    found, _ = source_review.manga(ctx, manga_id)
    files = source_review.published(ctx.conn, series_id)
    picked = source_review.sample_files(files, n)
    if not picked:
        msg = f"series {series_id} has no run of at least {source_review.MIN_RUN} published files to sample"
        raise workflow.Refused(msg)
    root = config.abs_path(ctx.cfg["paths"]["scratch"]) / FOLDER
    if root.exists():
        shutil.rmtree(root)
    folder = root / f"{series_id}-{manga_id}"
    folder.mkdir(parents=True)
    try:
        listed = source_review.chapters(ctx, found)
        s = Sampling(ctx, series, layout, folder, files, listed, _known(ctx.conn, series_id, files))
        out = [f"series {series_id} {series['name']} ({layout.kind}) against manga {manga_id} {found['title']}"]
        for row in picked:
            out += judge(s, row)
    finally:
        shutil.rmtree(folder)
    out.append(
        "junk counts only what the series' stored decisions remove: a lower bound; weigh the units listed for review"
    )
    return out


def _known(conn: db.Connection, series_id: int, files: list[db.Row]) -> list[validation.Published]:
    """Return the series' published files as validation compares a download with them."""
    phashes = {
        r["id"]: r["phashes"]
        for r in conn.execute(
            """SELECT id, ARRAY(SELECT jsonb_array_elements_text(page_phashes::jsonb)) AS phashes
            FROM published_file WHERE series_id = %s AND page_phashes IS NOT NULL""",
            (series_id,),
        )
    }
    return [
        {
            "key": validation.chapter_key(r["identity"]),
            "page_phashes": phashes.get(r["id"]),
            "strip_length": r["strip_length"],
            "file": r["library_path"],
        }
        for r in files
    ]


def judge(s: Sampling, row: db.Row) -> list[str]:
    """Return the lines of 1 published file's sample: no match, a defect, or both copies and the rule's outcome."""
    head = f"file {row['id']} {source_review.key_text(row['identity'])}"
    ref = source_review.reference(s.files)
    hit = redownload.pick_chapter(row["identity"], source_review.number(row["identity"]) or 0.0, ref, s.listed)
    if hit is None:
        return [f"{head}: no match on the manga: left out"]
    head += f" / chapter {hit['id']} {hit['name']}"
    try:
        cbz, paths = _fetch(s, row["id"], hit["id"])
    except suwayomi.SourceUnavailableError as e:
        return [f"{head}: the source cannot serve it: {str(e).splitlines()[0]}: left out"]
    verdict = validation.check(cbz, validation.chapter_key(row["identity"]), s.known)
    if verdict.kind != "ok":
        return [f"{head}: {verdict.reason}: left out"]
    applied = _junk(s, paths, verdict.pages)
    if applied.problem:
        return [f"{head}: its junk edit is refused ({applied.problem}): a person decides"]
    name = suwayomi.chapter_file(hit["scanlator"], hit["name"]).removesuffix(".cbz")
    try:
        candidate = library_copy.our_copy(head, verdict.pages, applied.edit, s.layout, name)
    except plan.NeedsHuman as e:
        return [f"{head}: its junk edit is refused ({e}): a person decides"]
    published = library_copy.published_copy(s.ctx, row, s.layout.kind)
    outcome = library_copy.decide(candidate, published, s.layout.kind)
    # the page count the rule compared: after its junk edit's joins and splits, or as served against a file as served
    compared = candidate.measures.pages_in if published.shaped else candidate.served
    out = [
        f"{head}: {_outcome(outcome)}",
        f"  candidate: {_copy_text(candidate, compared)}",
        f"  published: {_copy_text(published, published.measures.pages_in)}",
        *(f"  note: {note}" for note in verdict.notes),
    ]
    out += [f"  note: {note}" for note in _cut_notes(applied.edit, len(verdict.pages))]
    picks = candidates.select(
        s.ctx.conn, store.series_key(s.series), applied.undecided, ocr.word_lists(s.ctx.cfg["junk"])
    )
    out += [f"  for review: {p['kind']} ({p['reason']})" for p in picks]
    return out


def _fetch(s: Sampling, file_id: int, chapter_id: int) -> tuple[Path, list[Path]]:
    """Write a chapter's pages, read through Suwayomi's reader API, as files and as a CBZ in the sample's folder.

    Returns (the CBZ, the page files in reading order).
    """
    work = s.folder / str(file_id)
    work.mkdir()
    paths: list[Path] = []
    for i, url in enumerate(s.ctx.suwayomi.chapter_pages(chapter_id)):
        data = s.ctx.suwayomi.page(url)
        path = work / f"{i + 1:04d}{images.EXTENSION.get(images.detect(data), '.jpg')}"
        path.write_bytes(data)
        paths.append(path)
    cbz = s.folder / f"{file_id}.cbz"
    with zipfile.ZipFile(cbz, "w") as z:
        for path in paths:
            z.write(path, path.name)
    log.info("sampled chapter %s: %s pages", chapter_id, len(paths))
    return cbz, paths


def _junk(s: Sampling, paths: list[Path], pages: list[images.MeasuredPage]) -> chapter_scan.Applied:
    """Scan the sample's pages and apply the series' stored decisions, as the junk stage does, writing nothing."""
    conn, key = s.ctx.conn, store.series_key(s.series)
    decisions = store.Decisions(conn, key)
    extracted = chapter_scan.Extracted(paths, [p.name for p in paths], [(m["width"], m["height"]) for m in pages])
    sc: chapter_scan.Scan
    junk = s.ctx.cfg["junk"]
    if s.layout.kind == "strip":
        sc = chapter_scan.scan_strip(
            extracted, junk["ocr_device"], junk["ocr_workers"], want=chapter_scan.wanted(decisions)
        )
    else:
        aspects, _ = chapter_scan.page_aspects(conn, s.series["id"], extracted.sizes)

        def read_ocr(ims: Sequence[Image.Image]) -> list[str]:
            return ocr.texts(ims, junk["ocr_device"], junk["ocr_workers"])

        sc = chapter_scan.scan_pages(
            extracted,
            [m["junk_signature"] is None for m in pages],
            aspects,
            chapter_scan.wanted(decisions),
            chapter_scan.PageScanOptions(ocr_texts=read_ocr),
        )

    inputs = junk_stage.decide_inputs(conn, decisions)
    render = chapter_scan.renderer(extracted) if sc["layout"] == "strip" else None
    opts = chapter_scan.ApplyOptions(inputs.watermarks, inputs.cuts, render, ocr.word_lists(junk))
    return chapter_scan.apply(sc, inputs.decide_unit, opts)


def _cut_notes(edit: plan.ChapterEdit, n: int) -> list[str]:
    """Return why a sample's page count is not its pages': images its junk edit joins or cuts back into pages.

    n: the sample's page count.
    """
    notes: list[str] = []
    if joined := len(edit["join"]):
        notes.append(f"cut pages: {joined} of {n} pages are the rest of the page before (convert joins them)")
    if edit["split_pages"] is not None:
        notes.append(
            f"re-sliced pages: its {n} images are {edit['split_pages']} pages sliced at other heights "
            "(convert cuts them back)"
        )
    elif edit["split"]:
        notes.append(f"stitched pages: its {n} images hold whole pages joined (convert cuts them apart)")
    return notes


def _outcome(verdict: library_copy.Better | library_copy.Duplicate | library_copy.NotSameChapter) -> str:
    match verdict:
        case library_copy.Better():
            return "better: would replace"
        case library_copy.Duplicate(reason):
            return f"duplicate: would be dropped ({reason})"
        case library_copy.NotSameChapter(reason):
            return f"not the same chapter: a person decides ({reason})"


def _copy_text[B: float | None](copy: library_copy.Copy[B], pages: int) -> str:
    """Return a copy's measures as printed: pages, the count compared (its count as served beside it when other)."""
    m = copy.measures
    bpp = "-" if m.bpp is None else f"{m.bpp:.2f}"
    junk_text = "-" if copy.junk is None else f"{copy.junk:.4g}"
    served = "" if pages == copy.served else f" ({copy.served} served)"
    return (
        f"pages {pages}{served}, width {m.median_page_width}, strip length {m.strip_length}, bits per pixel {bpp}, "
        f"junk {junk_text}, rating {copy.rating}"
    )
