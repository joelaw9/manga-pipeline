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
from typing import NamedTuple

from PIL import Image

from manga_pipeline import (
    config,
    db,
    edit,
    images,
    library_copy,
    names,
    redownload,
    source_review,
    strip,
    validation,
    workflow,
)
from manga_pipeline.clients import suwayomi
from manga_pipeline.convert import plan
from manga_pipeline.junk import (
    decision_store,
    ocr,
    runner,
    scan_store,
    segment,
)
from manga_pipeline.replies import suwayomi as suwayomi_replies

log = logging.getLogger(__name__)
FOLDER = "source"  # below paths.scratch: every sample's folder


class SampleJunk(NamedTuple):
    """Result of running the junk pipeline (`write_nothing=True`) on 1 sampled chapter."""

    edit: edit.Edit
    problem: str | None
    waiting_keys: tuple[tuple[str, str], ...]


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
    source: str  # the manga's source, as a chapter's row names it


def sample(ctx: workflow.Context, series_id: int, manga_id: int, n: int) -> list[str]:
    """Judge the manga's copies of the series' latest n files of a run; return the lines to print.

    Empties <paths.scratch>/source/ first (a killed run's files never stay) and deletes the sample's folder at the
    end, also after a failure.
    """
    if n < 1:
        msg = f"--chapters must be at least 1, got {n}"
        raise workflow.Refused(msg)
    series = source_review.reviewed(ctx, series_id)
    if strip.stored_layout(ctx.conn, series_id) is None:
        msg = f"series {series_id} has no layout yet"
        raise workflow.Refused(msg)
    layout = plan.series_layout(ctx.conn, series_id)
    found, source = source_review.manga(ctx, manga_id)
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
        known = _known(ctx.conn, series_id, files)
        s = Sampling(ctx, series, layout, folder, files, listed, known, source["displayName"])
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
    name = suwayomi.chapter_file(hit["scanlator"], hit["name"]).removesuffix(".cbz")
    # a sample is judged as the download that would replace the file
    copy = library_copy.copy_of(db.row(source=s.source, identity=names.identity(names.parse(name))))
    sampled = _junk(s, paths, verdict.pages, copy)
    if sampled.problem:
        return [f"{head}: its junk edit is refused ({sampled.problem}): a person decides"]
    try:
        candidate = library_copy.our_copy(head, verdict.pages, sampled.edit, s.layout, name)
    except plan.NeedsHuman as e:
        return [f"{head}: its junk edit is refused ({e}): a person decides"]
    kind = s.layout.kind
    published = library_copy.published_copy(s.ctx, row, kind)
    outcome = library_copy.decide(candidate, published, kind, lambda: library_copy.other_art(s.ctx.cfg, cbz, row, kind))
    # the page count the rule compared: after its junk edit's joins and splits, or as served against a file as served
    compared = candidate.measures.pages_in if published.shaped else candidate.served
    out = [
        f"{head}: {_outcome(outcome)}",
        f"  candidate: {_copy_text(candidate, compared)}",
        f"  published: {_copy_text(published, published.measures.pages_in)}",
        *(f"  note: {note}" for note in verdict.notes),
    ]
    out += [f"  note: {note}" for note in _cut_notes(sampled.edit, len(verdict.pages))]
    out += [f"  for review: {kind} ({key})" for kind, key in sampled.waiting_keys]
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


def _junk(s: Sampling, paths: list[Path], pages: list[images.MeasuredPage], copy: str) -> SampleJunk:
    """Segment and decide the sample's pages with the series' stored decisions, as the copy it is, writing nothing."""
    conn, key = s.ctx.conn, decision_store.series_key(s.series)
    decisions = decision_store.Decisions(conn, key, copy)
    members = [p.name for p in paths]
    sizes = [(m["width"], m["height"]) for m in pages]
    junk_cfg = s.ctx.cfg["junk"]
    aspects: list[float] | None = None
    if s.layout.kind == "pages":
        aspects = s.layout.page_aspect or strip.page_aspect([workflow.live_page_sizes(conn, s.series["id"]), sizes])
    seg = segment.segment_chapter(
        paths,
        members,
        sizes,
        layout="strip" if s.layout.kind == "strip" else "pages",
        aspects=aspects,
    )

    def _ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        if not ims:
            return []
        return ocr.texts(ims, junk_cfg["ocr_device"], junk_cfg["ocr_workers"], ocr.models_dir(s.ctx.cfg))

    res = runner.run_chapter(
        seg,
        decisions,
        runner.RunOptions(
            series_key=key,
            chapter_id=None,
            content_digest="",
            decided_at="",
            words=ocr.word_lists(junk_cfg),
            sightings=scan_store.SightingIndex.from_db(conn, key),
            known_repeating=scan_store.load_repeating_keys(conn, key),
            series_aspects=aspects,
            ocr_fn=_ocr,
            write_nothing=True,
        ),
    )
    if res.status == "needs_human":
        return SampleJunk(edit.empty_edit(), res.reason or "junk stage failed", ())
    if res.status == "waiting":
        return SampleJunk(res.edit if res.edit is not None else edit.empty_edit(), None, res.waiting_keys)
    return SampleJunk(res.edit if res.edit is not None else edit.empty_edit(), None, ())


def _cut_notes(ch_edit: edit.Edit, n: int) -> list[str]:
    """Return why a sample's page count is not its pages': images its junk edit joins or cuts back into pages.

    n: the sample's page count.
    """
    notes: list[str] = []
    if joined := sum(1 for op in ch_edit["ops"] if op["op"] == "merge"):
        notes.append(f"cut pages: {joined} of {n} pages are the rest of the page before (convert joins them)")
    divide_op = next((op for op in ch_edit["ops"] if op["op"] == "divide"), None)
    if divide_op is not None:
        reason = divide_op["cause"]["reason"]
        if reason == "restitched":
            notes.append(
                f"restitched pages: its {n} images are {divide_op['pages']} manga pages sliced mid-art "
                "(convert cuts them back)"
            )
        elif divide_op["pages"] is not None:
            notes.append(
                f"re-sliced pages: its {n} images are {divide_op['pages']} pages sliced at other heights "
                "(convert cuts them back)"
            )
        else:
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
