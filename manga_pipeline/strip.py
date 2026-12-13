"""Strip model, gaps, cuts, layout, slices (contracts section 1/5): restitch strips and repair sliced pages.

Restitch long-strip chapters and repair sliced pages in page-format chapters. Copied from the bulk converter's
optimizer/restitch.py; reads no config: its settings are the frozen RESTITCH and SLICE_REPAIR values (the bulk
converter's config.yaml.example), and every function that took a config section takes it as an optional argument
defaulting to them.

Everything is planned with the whole chapter known first (all page sizes, every gap, every junk
block); only then are output pages rendered, one at a time, from the source rows they need.

Planning is decode-free here: page sizes come from the plan's inventory, and the per-page measurements (page_rows: a
long-strip page's uniform-row profile; edge_rows: a slice candidate's edge rows) come from the plan's one decode per
page. Execution renders the planned output pages (render).

Layout (classify_layout): book pages (book_chapter) of a series whose stored genres claim no strip are pages; else
the page geometry; the genres' claims only flag a disagreement with the sample. An override's `layout:` is read by
its callers (volumes.override_layout).
"""

import itertools
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple, ReadOnly, TypedDict

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import archive, db, images, measures


class Restitch(TypedDict):
    """The restitch settings (the bulk converter's config `restitch:`), read only: px at target width, rows, levels."""

    min_page: ReadOnly[int]
    max_page: ReadOnly[int]
    analysis_width: ReadOnly[int]
    gap_min_rows: ReadOnly[int]
    gap_row_std: ReadOnly[int]
    gap_row_range: ReadOnly[int]


class SliceRepair(TypedDict):
    """The slice-repair settings (the bulk converter's config `slice_repair:`), read only: ratios, scores, counts."""

    max_sliver_ratio: ReadOnly[float]
    max_seam_score: ReadOnly[float]
    min_edge_texture: ReadOnly[int]
    pattern_min_joins: ReadOnly[int]
    stitched_ratio: ReadOnly[float]
    fallback_page_aspect: ReadOnly[float]
    snap_window: ReadOnly[float]
    band_tolerance: ReadOnly[float]
    reslice_fraction: ReadOnly[float]
    reslice_align: ReadOnly[float]
    reslice_stack_window: ReadOnly[float]
    reslice_boundaries: ReadOnly[float]
    reslice_joins: ReadOnly[float]


class GeometryConfig(TypedDict):
    """The sections the layout's geometry check reads (geometry_share), read only."""

    restitch: ReadOnly[Restitch]
    slice_repair: ReadOnly[SliceRepair]


# The bulk converter's config.yaml.example `restitch:` and `slice_repair:` values (frozen: plans and tests depend on
# them). A caller passes its own mapping to override them.
RESTITCH: Restitch = {
    "min_page": 1500,  # px at target width; limits trigger re-cutting
    "max_page": 5000,  # no gap in range -> cut through art at exactly this height
    "analysis_width": 400,  # row-profile width for gap detection
    "gap_min_rows": 12,  # near-uniform run (at 1000 px width) that counts as a panel gap
    "gap_row_std": 3,
    "gap_row_range": 20,
}
SLICE_REPAIR: SliceRepair = {
    "max_sliver_ratio": 0.50,  # short page <= this fraction of the page before it (Female Blacksmith: 1250+457)
    "max_seam_score": 3.5,  # seam discontinuity / in-page row change; slices 0.9-3.0, real boundaries 5.9+
    "min_edge_texture": 8,  # row std on both sides of the cut: blank margins don't count as continuous art
    "pattern_min_joins": 3,  # same page+sliver heights confirmed this often -> join other pairs of those heights
    "stitched_ratio": 1.8,  # chapter page shape >= 1.8x the series' page shape -> stitched pages, split them
    "fallback_page_aspect": 1.42,  # page shape when a series has no unstitched pages to learn from
    "snap_window": 0.06,  # stitched image within +-6% of a whole number of pages; else flagged irregular
    "band_tolerance": 0.01,  # credit bands: page taller than the series shape by more than this is band-scanned
    # re-sliced chapters (plan phase-10-27, step 0: the data separate at 0.04 / 0.20 of cuts on a boundary)
    "reslice_fraction": 0.15,  # an image this near a whole number of pages holds whole pages
    "reslice_align": 0.15,  # share of inner image boundaries a re-slice's page cuts must fall on
    "reslice_stack_window": 0.03,  # the stack within this many pages of a whole number
    "reslice_boundaries": 0.15,  # share of the cuts inside an image that must show a page boundary (seam test)
    "reslice_joins": 0.5,  # share of the joins inside a page that must be continuous (seam test)
}
CONFIG: GeometryConfig = {"restitch": RESTITCH, "slice_repair": SLICE_REPAIR}  # geometry_share's sections

# ComicInfo/Kavita genres that mark a long-strip series, matched case-insensitively
LONG_STRIP_GENRES = frozenset(g.lower() for g in ("Long Strip", "Web Comic", "Webtoon", "Webtoons", "Longstrip"))
ORIGIN_LAYOUT = {"manga": "pages", "manhwa": "strip", "manhua": "strip"}  # Kavita origin genre -> claimed layout
STRIP_SHARE = 0.75  # continuous page joins at or above this share: long strip (page manga <= 0.71 measured,
# webtoons >= 0.83; The Moon That Rises In The Day, 0.74, has an override)
BOOK_MIN_PAGES = 3  # a book chapter: at least this many pages ...
BOOK_GRAY = 0.5  # ... at least this share of its pages not colour ...
BOOK_UNIFORM = 0.5  # ... and at least this share of them of 1 size ...
BOOK_ASPECT = (1.30, 2.0)  # ... whose height / width is a printed page's (1.41-1.44; narrow trims 1.88, plan
# layout-book-pages: every stored strip measured, webtoon slices of 1 size are colour or claim strip)
SAMPLE_CHAPTERS = 3  # spread-out chapters sampled for the geometry check ...
SAMPLE_PAGES = 25  # ... first pages of each
MIN_EDGE_BLOCK_PX = (
    40  # content blocks shorter than this at a chapter's ends are short blocks, offered only beside junk
)
SPAN_BREAK_PX = 2  # a walkable run at least this tall (strip px) separates two spans (spans)
STEM_WIDTH = 3  # rendered page names: 001.png, 002.png, ...
CACHED_PAGES = 3  # decoded source pages render_rows keeps
PAGE_ASPECT_MIN = 0.9  # h/w: shorter shapes are slivers, not pages
ASPECT_MIN_PAGES = 3  # pages a shape needs to be a candidate
CHAPTER_SHAPE_MIN_PAGES = 3  # page-like pages a chapter needs for a shape of its own (as ASPECT_MIN_PAGES; 2 = a mean)

type Size = tuple[int, int]  # a page's (width, height) in px
type Rows = tuple[int, int]  # strip rows [start, end) in target px
type EdgeRows = tuple[NDArray[np.float32], NDArray[np.float32]]  # edge_rows: (top rows, bottom rows), luma


class LaidPage(TypedDict):
    """A page laid in a strip at the target width: its size (w, h), its top in the strip and its height there (th)."""

    w: int
    h: int
    top: int
    th: int


class StripPage(LaidPage):
    """A laid page of a Strip, with its file's path."""

    path: str


class PlannedPage(LaidPage):
    """A laid page of a stitched chapter's plan, with its page name."""

    name: str


class RowSource(TypedDict):
    """A source page of strip rows: its file's path, its top in the strip and its height there (render_rows)."""

    path: str
    top: int
    th: int


class RowRange(TypedDict):
    """Strip rows [start, end) in target px: a removed range."""

    start: int
    end: int


class Cut(TypedDict):
    """A strip cut into pages after removals (cut_strip).

    The kept ranges [(start, end)] of the strip, the page cuts in kept px (0 and length included), the forced ones
    among them and the kept length.
    """

    kept: list[Rows]
    cuts: list[int]
    forced: list[int]
    length: int


class Irregular(TypedDict):
    """A stitched image not within snap_window of a whole number of pages: its name, height and pages (fraction)."""

    page: str
    height: int
    pages: float


class StitchedPlan(TypedDict):
    """A split page-format chapter (stitched or re-sliced) cut back into pages (plan_pages): the layout and its cuts.

    Width and height of the strip at the target width, its pages, the cuts (0 and the height included), the irregular
    images and the page height (px at the target width) it was cut at.
    """

    width: int
    pages: list[PlannedPage]
    height: int
    cuts: list[int]
    irregular: list[Irregular]
    page_h: int


class Slice(TypedDict):
    """A slice pair (find_slices): page and sliver indexes, their heights, the seam score, the verdict and its why.

    join: the sliver joins its page; textured: art on both sides of the cut; why "seam" or "pattern" (None: no join).
    """

    page: int
    sliver: int
    heights: list[int]
    seam: float
    join: bool
    textured: bool
    why: str | None


class NamedRows(TypedDict):
    """A source page of a render strip: its page name, its top in the strip and its height there."""

    name: str
    top: int
    th: int


class RenderStrip(TypedDict):
    """The strip a render spec's rows are cut from: its width, its source pages and its kept ranges (strip px)."""

    width: int
    pages: list[NamedRows]
    kept: Sequence[Sequence[int]]


class PartsOutput(TypedDict):
    """An output page stacked from parts: its stem and its parts (page name, box or None: uncropped), top to bottom."""

    name: str
    parts: list[tuple[str, Sequence[int] | None]]


class RowsOutput(TypedDict):
    """An output page of strip rows: its stem and its rows [a, b) in kept coordinates."""

    name: str
    rows: list[int]


type RenderOutput = PartsOutput | RowsOutput


# ---------------------------------------------------------------- shared measurements


def open_page(path: str | Path, mode: str = "RGB") -> Image.Image:
    """Decode fully (8-bit, sRGB, see images.open_image) and close the file; pages are read many times.

    A page with transparency is composited onto white (images.open_flat, as the plan's page scan reads it), the canvas
    rendered pages are built on (a plain convert would show the colour stored under transparent pixels, often black).
    """
    return images.open_flat(path)[0].convert(mode)


def edge_rows(im: Image.Image, width: int = 400, rows: int = 6) -> EdgeRows:
    """(top rows, bottom rows) of a page at `width`, luma: what seam_score compares across a join."""
    g = im.convert("L")
    g = g.resize((width, max(rows + 2, round(g.height * width / g.width))))
    a = np.asarray(g, np.float32)
    return a[:rows], a[-rows:]


def seam_score(bottom_rows: NDArray[np.float32], top_rows: NDArray[np.float32]) -> float:
    """Discontinuity across a join vs ordinary row-to-row change beside it (1 = as smooth as in-page)."""
    inside = np.mean(
        [np.abs(bottom_rows[i + 1] - bottom_rows[i]).mean() for i in range(len(bottom_rows) - 1)]
        + [np.abs(top_rows[i + 1] - top_rows[i]).mean() for i in range(len(top_rows) - 1)]
    )
    return float(np.abs(top_rows[0] - bottom_rows[-1]).mean() / max(inside, 1.0))


def geometry_share(chapter_pages: Iterable[Sequence[str | Path]], cfg: GeometryConfig = CONFIG) -> float:
    """Return the median share of continuous page joins (webtoon slices) over the sampled chapters' first pages.

    Over the first SAMPLE_PAGES pages; a join is continuous with both edge rows blank (restitch.gap_row_std) or a seam
    as smooth as a slice (slice_repair.max_seam_score). cfg: {"restitch", "slice_repair"} sections.
    """
    gap_std, max_seam = cfg["restitch"]["gap_row_std"], cfg["slice_repair"]["max_seam_score"]
    shares: list[float] = []
    for pages in chapter_pages:
        edges = [edge_rows(open_page(p, "L")) for p in pages[:SAMPLE_PAGES]]
        joins = [
            (bot[-1].std() < gap_std and top[0].std() < gap_std) or seam_score(bot, top) < max_seam
            for (_, bot), (top, _) in itertools.pairwise(edges)
        ]
        if joins:
            shares.append(sum(joins) / len(joins))
    return statistics.median(shares) if shares else 0


def layout_claims(genres: Iterable[str] | None, source: str) -> list[tuple[str, str, str]]:
    """Return [(what, claim, value)] of the layout claims of a series' genres (metadata check).

    A long-strip genre claims strip; exactly one origin genre claims pages (Manga) or strip (Manhwa / Manhua). source
    names where the genres come from ("Kavita", "stored": what becomes "<source> genre", "<source> origin").
    """
    titles = [g.strip() for g in genres or ()]
    out: list[tuple[str, str, str]] = []
    strip = [g for g in titles if g.lower() in LONG_STRIP_GENRES]
    if strip:
        out.append((f"{source} genre", "strip", ", ".join(strip)))
    origin = [g for g in titles if g.lower() in ORIGIN_LAYOUT]
    if len(origin) == 1:
        out.append((f"{source} origin", ORIGIN_LAYOUT[origin[0].lower()], origin[0]))
    return out


class PageShape(NamedTuple):
    """1 page as the book test reads it: its size and its page class (images.classify)."""

    width: int
    height: int
    colour_class: str


def page_shapes(paths: Sequence[str | Path]) -> list[PageShape]:
    """Return the shapes of the first SAMPLE_PAGES pages, each decoded and classed as images.measure_pages does."""
    out: list[PageShape] = []
    for path in paths[:SAMPLE_PAGES]:
        im = open_page(path)
        cls = images.page_class(np.asarray(im), images.COLOUR_BLOCK, images.TINT_P99, images.MARK_LIMITS)
        out.append(PageShape(im.width, im.height, cls))
    return out


def book_chapter(pages: Sequence[PageShape]) -> bool:
    """Return whether a chapter is a printed book's: pages, the caller's content pages in reading order.

    Over its first SAMPLE_PAGES pages, at least BOOK_MIN_PAGES: at least BOOK_GRAY of them not colour, and at least
    BOOK_UNIFORM of them of 1 size whose height / width is within BOOK_ASPECT.
    """
    sample = pages[:SAMPLE_PAGES]
    return book_sizes([(p.width, p.height) for p in sample]) and sum(
        p.colour_class != images.COLOUR for p in sample
    ) >= BOOK_GRAY * len(sample)


def book_sizes(sizes: Sequence[tuple[int, int]]) -> bool:
    """Return whether a chapter's page sizes (width, height) can be a book's: book_chapter's test of sizes alone."""
    n = len(sizes)
    if n < BOOK_MIN_PAGES:
        return False
    lo, hi = BOOK_ASPECT
    return any(count >= BOOK_UNIFORM * n and lo <= h / w <= hi for (w, h), count in Counter(sizes).items())


def book_sample(chapter_pages: Sequence[Sequence[str | Path]]) -> bool:
    """Return whether a sample is a printed book's: at least 1 chapter, every one a book chapter.

    chapter_pages: each sampled chapter's content page paths in reading order. A chapter's sizes are read from its page
    headers first: only one whose sizes can be a book's is decoded (a stitched strip never is), and the first chapter
    that is no book chapter ends the test.
    """
    return bool(chapter_pages) and all(
        book_sizes([images.page_size(p) for p in pages[:SAMPLE_PAGES]]) and book_chapter(page_shapes(pages))
        for pages in chapter_pages
    )


def claims_strip(genres: Iterable[str] | None) -> bool:
    """Return whether a series' stored genres claim strip (layout_claims)."""
    return any(claim == "strip" for _, claim, _ in layout_claims(genres, "stored"))


def classify_layout(
    chapter_pages: Iterable[Sequence[str | Path]],
    genres: Iterable[str] | None = None,
    cfg: GeometryConfig = CONFIG,
) -> tuple[str, str, list[str]]:
    """Classify the series layout: return (layout, why, flags).

    "pages" when the stored genres claim no strip and every sampled chapter is a book chapter; else the geometry check:
    continuous share >= STRIP_SHARE -> "strip", else "pages". flags: one `layout-metadata` flag per claim of the genres
    (the series' stored genres) that disagrees with the sample's verdict. chapter_pages: the sampled chapters' page
    paths (required). cfg: {"restitch", "slice_repair"} sections.
    """
    chapters = list(chapter_pages)
    share = geometry_share(chapters, cfg)
    genres = list(genres or ())
    if not claims_strip(genres) and book_sample(chapters):
        verdict, why = "pages", f"book pages (continuous joins {share:.0%})"
    else:
        verdict = "strip" if share >= STRIP_SHARE else "pages"
        why = f"continuous joins {share:.0%}"
    flags = [
        f"layout-metadata: {source} says {claim} ({value}) but the sample says {verdict} ({why}): check the series "
        "match and the scraper's source"
        for source, claim, value in layout_claims(genres, "stored")
        if claim != verdict
    ]
    return verdict, why, flags


# ---------------------------------------------------------------- long strips


def strip_layout(sizes: Sequence[Size], width: int | None = None) -> tuple[int, list[LaidPage], int]:
    """Return (width, [{"w", "h", "top", "th"}], height) of pages laid one below the other at the target width.

    The target width is the chapter's most common page width unless given: th = page height at that width, top = its
    offset. Sizes only, no decode.
    """
    if not sizes:
        return (width or 0), [], 0
    width = width or Counter(w for w, _ in sizes).most_common(1)[0][0]
    pages: list[LaidPage]
    pages, top = [], 0
    for w, h in sizes:
        th = round(h * width / w)
        pages.append({"w": w, "h": h, "top": top, "th": th})
        top += th
    return width, pages, top


def blank_rows(a: NDArray[np.float32], cfg: Restitch = RESTITCH) -> NDArray[np.bool_]:
    """Return per row of a grayscale array at analysis width whether it is blank: the one gap-row classifier.

    Blank: std < gap_row_std and range < gap_row_range, any background colour. page_rows.
    """
    return (a.std(axis=1) < cfg["gap_row_std"]) & (np.ptp(a, axis=1) < cfg["gap_row_range"])


def page_rows(im: Image.Image, cfg: Restitch = RESTITCH) -> NDArray[np.bool_]:
    """Return a page's blank-row profile for gap detection.

    Per analysis row (page scaled to cfg analysis_width), True where the row is blank (blank_rows). Computed once per
    page by the plan scan.
    """
    w, h = im.size
    n = max(1, round(h * cfg["analysis_width"] / w))
    return blank_rows(np.asarray(im.convert("L").resize((cfg["analysis_width"], n)), np.float32), cfg)


@dataclass
class Strip:
    """A chapter's pages laid as 1 strip at the target width, with its per-analysis-row gap profile."""

    pages: list[StripPage]  # th = height at target width, top = offset
    width: int  # target width (chapter's most common page width)
    height: int  # total strip height at target width
    uniform: NDArray[np.bool_]  # per analysis row: near-uniform (gap) row
    row_px: float  # average target px per analysis row (only for sizing thresholds)
    row_y: NDArray[np.float64]  # target-px start of each analysis row, plus the strip end (per-page exact)


def make_strip(paths: Sequence[str | Path], sizes: Sequence[Size], rows: Sequence[NDArray[np.bool_]]) -> Strip:
    """Make a chapter's Strip from its page sizes and each page's page_rows profile (no decode)."""
    width, laid, height = strip_layout(sizes)
    pages: list[StripPage] = []
    starts: list[NDArray[np.float64]] = []
    for p, path, r in zip(laid, paths, rows, strict=True):
        pages.append({**p, "path": str(path)})
        # map rows within their own page: per-page rounding would drift if mapped with one global ratio
        starts.append(p["top"] + np.arange(len(r)) * p["th"] / len(r))
    uniform = np.concatenate(rows) if rows else np.zeros(0, bool)
    row_y = np.append(np.concatenate(starts) if starts else np.zeros(0), height)
    return Strip(pages, width, height, uniform, height / max(len(uniform), 1), row_y)


def _blank_runs(strip: Strip) -> list[Rows]:
    """[(first, end)] analysis-row indexes of every maximal run of blank rows (Strip.uniform)."""
    runs: list[Rows]
    runs, run = [], 0
    for i, u in enumerate(np.append(strip.uniform, False)):
        if u:
            run += 1
            continue
        if run:
            runs.append((i - run, i))
        run = 0
    return runs


def _px(strip: Strip, i: int, j: int) -> Rows:
    return round(strip.row_y[i]), round(strip.row_y[j])


def walkable_runs(strip: Strip) -> list[Rows]:
    """[(start, end)] in target px of every maximal run of blank rows, any length."""
    return [_px(strip, i, j) for i, j in _blank_runs(strip)]


def find_gaps(strip: Strip, cfg: Restitch = RESTITCH) -> list[Rows]:
    """[(start, end)] in target px of the walkable runs at least gap_min_rows (at 1000 px width) tall."""
    if strip.height == 0 or strip.row_px <= 0:
        return []
    need = max(1, round(cfg["gap_min_rows"] * strip.width / 1000 / strip.row_px))
    return [_px(strip, i, j) for i, j in _blank_runs(strip) if j - i >= need]


def spans(strip: Strip) -> list[Rows]:
    """Return [(start, end)] in target px of the strip's spans.

    Spans are maximal runs of rows between walkable runs of at least SPAN_BREAK_PX, starting and ending on a non-blank
    row. Lines glued with no blank row (or a walkable run shorter than SPAN_BREAK_PX) between them are one span (I Stole
    the Female Lead's First Love c0006: the D&C logo, (c) line and bunny watermark). An all-blank strip has none.
    """
    out: list[Rows]
    out, pos = [], 0
    for s, e in [*walkable_runs(strip), (strip.height, strip.height)]:
        if s > pos:
            if out and pos - out[-1][1] < SPAN_BREAK_PX:
                out[-1] = (out[-1][0], s)
            else:
                out.append((pos, s))
        pos = e
    return out


def edge_region(start: int, end: int, height: int, edge_px: int) -> str | None:
    """Return 'head' for a unit wholly in the first edge_px rows of a strip of `height`, 'tail' wholly in the last.

    None otherwise; one in both (a strip shorter than 2 x edge_px) takes the half its middle lies in, a tie 'head'.
    """
    head, tail = end <= edge_px, start >= height - edge_px
    if head and tail:
        return "head" if start + end <= height else "tail"
    return "head" if head else "tail" if tail else None


def content_blocks(strip: Strip, gaps: Iterable[Rows]) -> list[Rows]:
    """Content between gaps, [(start, end)] in target px."""
    blocks: list[Rows]
    blocks, pos = [], 0
    for s, e in gaps:
        if s > pos:
            blocks.append((pos, s))
        pos = e
    if pos < strip.height:
        blocks.append((pos, strip.height))
    return blocks


def render_rows(
    pages: Sequence[RowSource], width: int, start: int, end: int, cache: dict[str, Image.Image] | None = None
) -> Image.Image:
    """Render the image of strip rows [start, end) at target width, built from only the source pages it covers.

    pages: [{"path", "top", "th"}].
    """
    cache = {} if cache is None else cache
    out = Image.new("RGB", (width, end - start), "white")
    for p in pages:
        lo, hi = max(start, p["top"]), min(end, p["top"] + p["th"])
        if lo >= hi:
            continue
        if p["path"] not in cache:
            if len(cache) >= CACHED_PAGES:
                cache.pop(next(iter(cache)))
            im = open_page(p["path"])
            cache[p["path"]] = im if im.width == width else im.resize((width, p["th"]), Image.Resampling.LANCZOS)
        out.paste(cache[p["path"]].crop((0, lo - p["top"], width, hi - p["top"])), (0, lo - start))
    return out


def _usable(q: int, length: int, lo: int) -> bool:
    """Return whether the next page can start at cut point q: the strip end, or at least min_page (lo) before it.

    A point closer is a dead end: the page after it would be short.
    """
    return q == length or length - q >= lo


def _run_cuts(p: int, nxt: int, cfg: Restitch) -> list[int]:
    """Return the forced cuts splitting the gapless run [p, nxt) into pages of at most max_page.

    max_page apart, or evenly when that would strand a remainder under min_page.
    """
    lo, hi = cfg["min_page"], cfg["max_page"]
    run = nxt - p
    n = -(-run // hi)  # pieces needed at most max_page each
    if run - (n - 1) * hi < lo:  # max cuts would strand a sub-minimum remainder
        return [p + round(i * run / n) for i in range(1, n)]
    return [p + i * hi for i in range(1, n)]


def _reachable(pts: list[int], length: int, cfg: Restitch) -> tuple[list[int], set[int]]:
    """Return (the cut points, sorted; the forced ones among them) once every point can reach a usable next point.

    Every point of `pts` (sorted, 0 and length included) must reach one within [min_page, max_page]: each gapless run
    that cannot gets its _run_cuts.
    """
    lo, hi = cfg["min_page"], cfg["max_page"]
    forced: set[int] = set()
    changed = True
    while changed:
        changed = False
        for p in list(pts):
            if p == length or length - p <= hi:
                continue
            if any(p + lo <= q <= p + hi and _usable(q, length, lo) for q in pts):
                continue
            nxt = min(q for q in pts if q > p + hi and _usable(q, length, lo))  # end of the gapless run starting at p
            new = _run_cuts(p, nxt, cfg)
            pts += new
            forced.update(new)
            changed = True
        pts = sorted(set(pts))
    return pts, forced


def _cheapest_links(
    pts: list[int], forced: set[int], strength: Mapping[int, int], cfg: Restitch
) -> dict[int, tuple[float, int | None]]:
    """Return {point: (cost, previous point)} of the cheapest run of pages from 0 to each point it can reach.

    Each page within [min_page, max_page] costs its squared distance from the middle length (in spans), plus 5 when it
    ends on a forced cut, less 0.3 x its end gap's strength over the strongest gap's.
    """
    lo, hi = cfg["min_page"], cfg["max_page"]
    mid, span = (lo + hi) / 2, hi - lo
    max_s = max(strength.values(), default=1)
    best: dict[int, tuple[float, int | None]] = {0: (0.0, None)}
    for q in pts[1:]:
        for p in pts:
            if p >= q or p not in best:
                continue
            seg = q - p
            if not lo <= seg <= hi:
                continue
            cost = best[p][0] + ((seg - mid) / span) ** 2
            cost += 5.0 if q in forced else 0.0
            cost -= 0.3 * strength.get(q, 0) / max_s
            if q not in best or cost < best[q][0]:
                best[q] = (cost, p)
    return best


def plan_cuts(length: int, gaps: Iterable[tuple[int, int]], cfg: Restitch = RESTITCH) -> tuple[list[int], list[int]]:
    """Choose page boundaries over a strip of `length` px with gap candidates [(center, strength)].

    Every page within [min_page, max_page]; prefer lengths near the middle and stronger gaps; where no
    gap fits, cut through the art at exactly max_page — unless that would leave a remainder under min_page,
    in which case that gapless run is split evenly. Returns (cuts, forced) — cuts include 0 and length.
    """
    if length <= cfg["max_page"]:
        return [0, length], []
    pts, forced = _reachable(sorted({0, length} | {c for c, _ in gaps if 0 < c < length}), length, cfg)
    best = _cheapest_links(pts, forced, dict(gaps), cfg)
    cuts: list[int]
    q: int | None
    cuts, q = [], length
    while q is not None:
        cuts.append(q)
        q = best[q][1]
    cuts.reverse()
    return cuts, sorted(c for c in cuts if c in forced)


def cut_strip(height: int, gaps: Iterable[Rows], removed: Iterable[RowRange], cfg: Restitch = RESTITCH) -> Cut:
    """Return {"kept", "cuts", "forced", "length"} of a strip of `height` px, cut into pages after removals.

    The removed ranges ([{"start", "end"}]) are taken out and the rest cut into pages on its gaps (plan_cuts). Also run
    again once a tail pass drops more pieces.
    """
    kept: list[Rows]
    kept, pos = [], 0
    for r in sorted(removed, key=lambda r: r["start"]):
        if r["start"] > pos:
            kept.append((pos, r["start"]))
        pos = max(pos, r["end"])  # overlapping / nested ranges: never step back
    if pos < height:
        kept.append((pos, height))
    to_kept = _kept_mapper(kept)
    gap_pts = [(to_kept((s + e) // 2), e - s) for s, e in gaps]
    gap_pts = [(c, w) for c, w in gap_pts if c is not None]
    length = sum(e - s for s, e in kept)
    cuts, forced = plan_cuts(length, gap_pts, cfg)
    return {"kept": kept, "cuts": cuts, "forced": forced, "length": length}


def hard_joins(im: Image.Image, max_seam: float) -> list[int]:
    """Return the rows of an image's hard joins, in order.

    A hard join has seam_score (SEAM_ROWS rows each side) at least max_seam and the highest within SEAM_ROWS rows (one
    row per seam), at least MIN_EDGE_BLOCK_PX from either end. Scanned at the image's own rows, not an analysis width:
    that resize smears a 1-row seam over 2 analysis rows (Bring The Love ch87: the banner join scores 3.04 there, 10.26
    at strip width).
    """
    a = np.asarray(im.convert("L"), np.float32)
    lo, hi = MIN_EDGE_BLOCK_PX, len(a) - MIN_EDGE_BLOCK_PX
    if hi < lo:
        return []
    # seam_score for every row at once (it was 72% of a strip chapter's analysis row by row): d[i] = row i -> i+1
    d = np.abs(np.diff(a, axis=0)).mean(axis=1)
    k = np.arange(lo, hi + 1)
    win = sliding_window_view(d, SEAM_ROWS - 1)
    inside = (win[k - SEAM_ROWS].sum(axis=1) + win[k].sum(axis=1)) / (2 * (SEAM_ROWS - 1))
    s = d[k - 1] / np.maximum(inside, 1.0)
    peak = sliding_window_view(np.pad(s, SEAM_ROWS), 2 * SEAM_ROWS + 1).max(axis=1)
    return [int(j) for j in k[(s >= max_seam) & (s >= peak)]]


def edge_pieces(im: Image.Image, where: str, max_seam: float) -> list[tuple[int, Image.Image]]:
    """Return [(row, piece)] of an edge block's chapter-edge pieces, one per hard join (hard_joins).

    Walked from the chapter edge inward: rows [0, row) of a head block, [row, end) of a tail block.
    """
    joins = hard_joins(im, max_seam)
    return [
        (k, im.crop((0, 0, im.width, k) if where == "head" else (0, k, im.width, im.height)))
        for k in (joins if where == "head" else joins[::-1])
    ]


def _kept_mapper(kept: Sequence[Rows]) -> Callable[[int], int | None]:
    def to_kept(y: int) -> int | None:
        off = 0
        for s, e in kept:
            if s <= y < e:
                return off + (y - s)
            off += e - s
        return None

    return to_kept


def kept_ranges(kept: Iterable[Sequence[int]], a: int, b: int) -> list[Rows]:
    """Strip ranges [(s, e)] covered by kept coordinates [a, b) (kept: the strip minus removed blocks)."""
    parts: list[Rows]
    parts, off = [], 0
    for s, e in kept:
        lo, hi = max(a, off), min(b, off + e - s)
        if lo < hi:
            parts.append((s + lo - off, s + hi - off))
        off += e - s
    return parts


def composited(o: RenderOutput) -> bool:
    """Return whether render composites a planned output page (a render spec) onto white.

    Strip rows and cropped or joined parts are; a single uncropped part passes through with its mode (alpha kept).
    """
    return "rows" in o or not (len(o["parts"]) == 1 and o["parts"][0][1] is None)


def render(
    outputs: Sequence[RenderOutput], x_dir: str | Path, out_dir: str | Path, strip: RenderStrip | None = None
) -> list[Path]:
    """Write the planned output pages as PNG (lossless intermediates for the AVIF encoder), in order.

    outputs: [{"name": stem, "parts": [[page name, box or None], ...]}] (pages stacked top to bottom, each cropped to
    its box) or [{"name": stem, "rows": [a, b]}] (strip rows in kept coordinates; strip: {"width", "pages": [{"name",
    "top", "th"}], "kept"}). A single uncropped part keeps its mode (a cover passes through). Returns the PNG paths.
    """
    x_dir, out_dir = Path(x_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages: list[RowSource] | None = (
        [{"path": str(x_dir / p["name"]), "top": p["top"], "th": p["th"]} for p in strip["pages"]] if strip else None
    )
    written: list[Path]
    cache: dict[str, Image.Image]
    written, cache = [], {}
    for o in outputs:
        if "rows" in o:
            if strip is None or pages is None:
                msg = f"output {o['name']}: strip rows need the strip"
                raise ValueError(msg)
            a, b = o["rows"]
            im, y = Image.new("RGB", (strip["width"], b - a), "white"), 0
            for s, e in kept_ranges(strip["kept"], a, b):
                im.paste(render_rows(pages, strip["width"], s, e, cache), (0, y))
                y += e - s
        elif not composited(o):
            im = images.open_image(x_dir / o["parts"][0][0])[0]
        else:
            parts = [
                open_page(x_dir / n) if box is None else open_page(x_dir / n).crop(images.as_box(box))
                for n, box in o["parts"]
            ]
            im, y = Image.new("RGB", (parts[0].width, sum(p.height for p in parts)), "white"), 0
            for p in parts:
                im.paste(p, (0, y))
                y += p.height
        path = out_dir / f"{o['name']}.png"
        images.save_png(im, path)
        written.append(path)
    return written


def output_name(n: int) -> str:
    """Stem of the n-th rendered page (1-based): 001, 002, ..."""
    return f"{n:0{STEM_WIDTH}d}"


# ---------------------------------------------------------------- page-format: stitched pages


def page_like(size: Size, stitched_ratio: float = SLICE_REPAIR["stitched_ratio"]) -> bool:
    """Return whether a (w, h) page is page-shaped: PAGE_ASPECT_MIN <= h/w < stitched_ratio (no sliver, no strip)."""
    w, h = size
    return bool(w) and PAGE_ASPECT_MIN <= h / w < stitched_ratio


def page_aspect(
    chapter_pages: Iterable[Iterable[Size | None]], stitched_ratio: float = SLICE_REPAIR["stitched_ratio"]
) -> list[float] | None:
    """Return candidate series page shapes (h/w), most common first, from ordinary page-format pages.

    None when there are none. Several candidates because sliced chapters add a false one (Little Lord: 1500/1125 top
    halves outnumber the true 1600/1125 pages). Pages: (w, h) tuples (the plan inventory).
    """
    aspects: Counter[float] = Counter()
    for pages in chapter_pages:
        for d in pages:
            if d and page_like(d, stitched_ratio):  # page-like shapes only, no slivers
                aspects[round(d[1] / d[0], 3)] += 1
    common = [a for a, n in aspects.most_common(3) if n >= ASPECT_MIN_PAGES]
    return common or None


def same_aspects(a: Sequence[float], b: Sequence[float]) -> bool:
    """Return whether 2 page aspect candidate lists are the same to 2 decimals, in order."""
    return [round(x, 2) for x in a] == [round(x, 2) for x in b]


def _best_page_height(heights: Sequence[int], width: int, aspects: Sequence[float] | None, cfg: SliceRepair) -> float:
    """Return the page height under which the stitched images split into whole pages best.

    Tried: the series' candidate shapes, or, when the series has none, heights implied by the images (smallest image =
    1, 2 or 3 pages).
    """
    smallest = min(heights)
    # image-derived heights can explain any single image, so only use them when the series shape is unknown
    options = [width * a for a in aspects] if aspects else [smallest / k for k in (1, 2, 3)]
    options = [h for h in options if 0.9 * width <= h <= cfg["stitched_ratio"] * width] or [
        width * cfg["fallback_page_aspect"]
    ]
    pref = width * (aspects[0] if aspects else cfg["fallback_page_aspect"])

    def misfit(h: float) -> float:
        return sum(abs(x / h - max(1, round(x / h))) for x in heights)

    return min(options, key=lambda h: (round(misfit(h), 2), abs(h - pref)))


def is_stitched(pages: Iterable[Size | None], aspects: Sequence[float] | None, cfg: SliceRepair = SLICE_REPAIR) -> bool:
    """Page-format chapter delivered as tall strips of several pages. Pages: (w, h) tuples (the plan inventory)."""
    ratios = [h / w for w, h in (d for d in pages if d and d[0])]
    if not ratios:
        return False
    base = max(aspects) if aspects else cfg["fallback_page_aspect"]
    return statistics.median(ratios) >= cfg["stitched_ratio"] * base


RESLICE_WHOLE = 0.5  # under a candidate at least this share of the images whole pages: they are pages
RESLICE_SLIVERS = 0.25  # this share of slivers or more: slice repair's chapter, not a re-slice
CUT_TOLERANCE = 0.003  # an image boundary within this share of a page (and CUT_MIN_PX) of a cut lies on it
CUT_MIN_PX = 2
RESLICE_MIN_PAGES = 3  # content pages a re-slice needs
RESLICE_MIN_N = 2  # pages a re-slice's stack holds at least


def page_cuts(height: int, n: int) -> list[int]:
    """Return the rows that cut a stack of this height into n equal pages, 0 and height included."""
    return [round(i * height / n) for i in range(n + 1)]


def _inner_bounds(laid: Sequence[LaidPage]) -> list[int]:
    return list(itertools.accumulate(p["th"] for p in laid[:-1]))


def _on_cut(y: float, page_h: float, n: int) -> bool:
    """Return whether a stack row lies on 1 of the n pages' inner cuts (CUT_TOLERANCE of a page, at least CUT_MIN_PX).

    The stack's own top and bottom are no cut: a sliver image at either end does not lie on one.
    """
    k = round(y / page_h)
    return 1 <= k <= n - 1 and abs(y - k * page_h) <= max(CUT_MIN_PX, CUT_TOLERANCE * page_h)


def reslice_pages(
    sizes: Sequence[Size], aspects: Sequence[float] | None, cfg: SliceRepair = SLICE_REPAIR
) -> int | None:
    """Return the page count n of a re-sliced page chapter by its sizes, else None (SPEC "Junk decisions", Pages).

    Re-sliced: its page stack cut at another height than the page's, so its images hold fractions of pages or its
    pages are cut in 2. At least 3 content pages (sizes), 1 width, not stitched, under a quarter slivers; some
    candidate under which fewer than half the images are (near) whole pages, the stack is within reslice_stack_window
    of n >= 2 pages and at least reslice_align of the inner image boundaries fall on its n equal cuts; of those, the
    one the most boundaries fall on (a tie: the first). The pixels are cuts_on_boundaries'.
    """
    if (
        not aspects
        or len(sizes) < RESLICE_MIN_PAGES
        or len({w for w, _ in sizes}) > 1
        or is_stitched(sizes, aspects, cfg)
    ):
        return None
    if len(slice_pairs(sizes, cfg)) >= RESLICE_SLIVERS * len(sizes):
        return None
    width, laid, total = strip_layout(sizes)
    bounds = _inner_bounds(laid)
    best: tuple[int, int] | None = None  # (boundaries on a cut, n)
    for c in aspects:
        page_h = width * c
        ks = [p["th"] / page_h for p in laid]
        if sum(round(k) >= 1 and abs(k - round(k)) < cfg["reslice_fraction"] for k in ks) >= RESLICE_WHOLE * len(ks):
            continue  # under c the images are pages
        n = round(total / page_h)
        if n < RESLICE_MIN_N or abs(total / page_h - n) > cfg["reslice_stack_window"]:
            continue
        aligned = sum(_on_cut(b, total / n, n) for b in bounds)
        if aligned >= cfg["reslice_align"] * len(bounds) and (best is None or aligned > best[0]):
            best = (aligned, n)
    return None if best is None else best[1]


def _luma(im: Image.Image) -> NDArray[np.float32]:
    """Return a page's luma at analysis width (as edge_rows), every row."""
    g = im.convert("L")
    g = g.resize(
        (RESTITCH["analysis_width"], max(2 * SEAM_ROWS, round(g.height * RESTITCH["analysis_width"] / g.width)))
    )
    return np.asarray(g, np.float32)


def _boundary(bottom: NDArray[np.float32], top: NDArray[np.float32], cfg: SliceRepair) -> bool:
    """Return whether rows meeting here are 2 pages: a seam no slice makes, or blank on both sides."""
    blank = bool(blank_rows(bottom).all() and blank_rows(top).all())
    return blank or seam_score(bottom, top) >= cfg["max_seam_score"]


def cuts_on_boundaries(
    image: Callable[[int], Image.Image], sizes: Sequence[Size], n: int, cfg: SliceRepair = SLICE_REPAIR
) -> bool:
    """Return whether a re-slice's n cuts are page boundaries by the pixels (SPEC "Junk decisions", Pages).

    image(i): content image i. Of the cuts inside an image (at least SEAM_ROWS analysis rows from its edges), at least
    reslice_boundaries show 2 pages (_boundary); of the image boundaries inside a page (not on a cut), at least
    reslice_joins are continuous (seam score at most max_seam_score). Either test with nothing to count passes.
    """
    _, laid, total = strip_layout(sizes)
    page_h = total / n
    cuts = page_cuts(total, n)[1:-1]
    inside = shows = joins = continuous = 0
    above: NDArray[np.float32] | None = None
    for i, p in enumerate(laid):
        a = _luma(image(i))
        scale = len(a) / p["th"]
        for c in cuts:
            r = round((c - p["top"]) * scale)
            if p["top"] <= c < p["top"] + p["th"] and SEAM_ROWS <= r <= len(a) - SEAM_ROWS:
                inside += 1
                shows += _boundary(a[r - SEAM_ROWS : r], a[r : r + SEAM_ROWS], cfg)
        if above is not None and not _on_cut(p["top"], page_h, n):
            joins += 1
            continuous += seam_score(above, a[:SEAM_ROWS]) <= cfg["max_seam_score"]
        above = a[-SEAM_ROWS:]
    if inside and shows < cfg["reslice_boundaries"] * inside:
        return False
    return not joins or continuous >= cfg["reslice_joins"] * joins


def plan_pages(
    names: Sequence[str],
    sizes: Sequence[Size],
    aspects: Sequence[float] | None,
    cfg: SliceRepair = SLICE_REPAIR,
    *,
    pages_n: int | None = None,
) -> StitchedPlan:
    """Cut a split page-format chapter back into pages of the series' shape (sizes only, no decode).

    A re-sliced chapter (pages_n, its recorded page count): its stack into pages_n equal pages, cuts crossing its
    images. A stitched one: stitchers join whole pages, so each source image holds a whole number of pages: an image of
    height H is split into k = round(H / page_h) equal pages. (Snapping to white rows is wrong here: panel gutters
    inside a page are white too.) Images not within snap_window of a whole number of pages are reported
    as irregular for review and still split evenly. Returns {"width", "pages": [{"name", "w", "h", "top", "th"}],
    "height", "cuts", "irregular", "page_h"}.
    """
    width, laid, height = strip_layout(sizes)
    if pages_n is not None:
        return {
            "width": width,
            "pages": [{**p, "name": n} for n, p in zip(names, laid, strict=True)],
            "height": height,
            "cuts": page_cuts(height, pages_n),
            "irregular": [],
            "page_h": round(height / pages_n),
        }
    page_h = _best_page_height([p["th"] for p in laid], width, aspects, cfg)
    pages: list[PlannedPage] = []
    cuts: list[int]
    irregular: list[Irregular]
    cuts, irregular = [0], []
    for n, p in zip(names, laid, strict=True):
        pages.append({**p, "name": n})
        k = max(1, round(p["th"] / page_h))
        if abs(p["th"] - k * page_h) > cfg["snap_window"] * page_h:
            irregular.append({"page": n, "height": p["th"], "pages": p["th"] / page_h})
        cuts += [p["top"] + round(i * p["th"] / k) for i in range(1, k)] + [p["top"] + p["th"]]
    return {
        "width": width,
        "pages": pages,
        "height": height,
        "cuts": cuts,
        "irregular": irregular,
        "page_h": round(page_h),
    }


# ---------------------------------------------------------------- page-format: sliced pages


def slice_pairs(sizes: Sequence[Size], cfg: SliceRepair = SLICE_REPAIR) -> list[int]:
    """Return indexes i where page i could be a sliver cut off the bottom of page i - 1.

    Same width, at most max_sliver_ratio of its height: find_slices needs the edge rows of pages i - 1 and i.
    """
    return [
        i
        for i in range(1, len(sizes))
        if sizes[i][0] == sizes[i - 1][0] and sizes[i][1] <= cfg["max_sliver_ratio"] * sizes[i - 1][1]
    ]


def find_slices(sizes: Sequence[Size], edges: Mapping[int, EdgeRows], cfg: SliceRepair = SLICE_REPAIR) -> list[Slice]:
    """Return pairs (i, i+1) where page i+1 is a sliver cut off the bottom of page i.

    Same width, short, continuous seam, and actual art on both sides of the cut (blank margins don't count).
    sizes: [(w, h)]; edges: {index: edge_rows(page)} for both pages of every slice_pairs pair.
    """
    joins: list[Slice] = []
    for i in slice_pairs(sizes, cfg):
        (_, h0), (_, h1) = sizes[i - 1], sizes[i]
        bot, top = edges[i - 1][1], edges[i][0]
        textured = bot[-1].std() >= cfg["min_edge_texture"] and top[0].std() >= cfg["min_edge_texture"]
        score = seam_score(bot, top)
        ok = bool(textured and score <= cfg["max_seam_score"])
        joins.append(
            {
                "page": i - 1,
                "sliver": i,
                "heights": [h0, h1],
                "seam": round(score, 2),
                "join": ok,
                "textured": bool(textured),
                "why": "seam" if ok else None,
            }
        )
    # A source that slices pages does it at fixed heights (e.g. every 1,600 px page -> 1,500 + 100): once
    # the seam test confirms a height pair 3+ times, the same pair elsewhere is a slice even where the cut
    # falls on blank margin or a hard panel edge.
    confirmed = Counter(tuple(j["heights"]) for j in joins if j["join"])
    for j in joins:
        if not j["join"] and confirmed[tuple(j["heights"])] >= cfg["pattern_min_joins"]:
            j["join"], j["why"] = True, "pattern"
    return joins


# ---------------------------------------------------------------- page-format: credit bands

# page-format chapter edges: first / last content pages (whole-page junk, page review, frames)
END_HEAD, END_TAIL = 2, 3
SEAM_ROWS = 6  # analysis rows each side of a candidate seam (as edge_rows)


def series_shape(aspects: Sequence[float] | None, cfg: SliceRepair = SLICE_REPAIR) -> float:
    """Return the page shape (h/w) bands are measured against: page_aspect's most common candidate, else the fallback.

    Not max(): banded pages themselves can be a candidate (My Noble Family ch7-10: 1125x2019, h/w 1.795).
    """
    return aspects[0] if aspects else cfg["fallback_page_aspect"]


def chapter_shape(sizes: Sequence[Size], cfg: SliceRepair = SLICE_REPAIR) -> float | None:
    """Return a chapter's own page shape (h/w): the median of its page-like pages; None under CHAPTER_SHAPE_MIN_PAGES.

    sizes: its content pages. Page-like as page_aspect counts them (no slivers, no stitched strips). A median, not the
    most common size: scanned pages jitter in height (Gunslinger Girl ch13), and a few banded pages can share 1 size.
    """
    shapes = [h / w for w, h in sizes if page_like((w, h), cfg["stitched_ratio"])]
    return statistics.median(shapes) if len(shapes) >= CHAPTER_SHAPE_MIN_PAGES else None


def content_indexes(pages: Sequence[str | Path]) -> list[int]:
    """Indexes of non-cover pages (cover-named pages are never reshaped or junk-checked)."""
    return [i for i, p in enumerate(pages) if not archive.is_cover_name(Path(str(p)).name)]


def junk_width(sizes: Sequence[Size], names: Sequence[str | Path]) -> int:
    """Return the strip target width (strip_layout) over a chapter's content pages (content_indexes), or 0 if none.

    The width a strip's removed rows (chapter_edit.strip_removed) are measured at, so measures.junk divides by the
    same width the junk scan laid the strip out at. Raises ValueError when sizes and names differ in length.
    """
    if len(sizes) != len(names):
        msg = f"sizes ({len(sizes)}) and names ({len(names)}) must have the same length"
        raise ValueError(msg)
    content = [sizes[i] for i in content_indexes(names)]
    return strip_layout(content)[0]


def junk_of(edit: measures.JunkEdit, layout: str, pages: Sequence[images.MeasuredPage]) -> float:
    """Return measures.junk for a chapter's measured pages, using junk_width for strip chapters."""
    width = (
        junk_width([(p["width"], p["height"]) for p in pages], [p["name"] for p in pages]) if layout == "strip" else 0
    )
    return measures.junk(edit, layout, width)


def band_pages(
    pages: Sequence[str | Path], sizes: Sequence[Size], shape: float, cfg: SliceRepair = SLICE_REPAIR
) -> list[int]:
    """Return indexes of the pages a credit band can sit on, the pages the band scan decodes.

    Non-cover pages taller than the series shape (h > w * shape * (1 + band_tolerance)), anywhere in the chapter
    (Akuyaku Kizoku ch12/13: a Reset Scans ad on page 2). Sizes only; a page becomes a band page only when the scan
    finds a band on it.
    """
    return [i for i in content_indexes(pages) if sizes[i][1] > sizes[i][0] * shape * (1 + cfg["band_tolerance"])]


HALF_DIFF_PX = 2  # a halved pair: its 2 heights differ by at most this ...
HALF_MAX = 0.85  # ... each under this share of the series' page height


class HalvedPair(NamedTuple):
    """2 content pages that are 1 image cut in 2 (halved_pairs): their positions and the edges a band may sit at."""

    first: int
    second: int
    edges: tuple[Literal["top", "bottom"], ...]


def halved_pairs(sizes: Sequence[Size], shape: float, cfg: SliceRepair = SLICE_REPAIR) -> list[HalvedPair]:
    """Return the halved pairs among a page chapter's edge pages (SPEC "Junk decisions", Pages), by sizes only.

    sizes: its content pages, in order. A pair: 2 consecutive pages of 1 width, both edge pages, heights within
    HALF_DIFF_PX, each under HALF_MAX of the page height and together taller than a page by more than band_tolerance.
    Its edges are its outer ones: top for a pair among the first END_HEAD pages, bottom for one among the last END_TAIL,
    both when among both. Paired over every content page from the start, never overlapping, then the edge ones kept (a
    run of halves is paired as it was cut, not split at the edge pages' border).
    """
    n = len(sizes)
    head, tail = set(range(min(END_HEAD, n))), set(range(max(0, n - END_TAIL), n))
    sides: tuple[tuple[Literal["top", "bottom"], set[int]], ...] = (("top", head), ("bottom", tail))
    pairs: list[HalvedPair] = []
    k = 1
    while k < n:
        (w0, h0), (w1, h1) = sizes[k - 1], sizes[k]
        page_h = w0 * shape
        if (
            w0
            and w0 == w1
            and abs(h0 - h1) <= HALF_DIFF_PX
            and max(h0, h1) < HALF_MAX * page_h
            and h0 + h1 > page_h * (1 + cfg["band_tolerance"])
        ):
            edges: tuple[Literal["top", "bottom"], ...] = tuple(e for e, side in sides if {k - 1, k} <= side)
            if edges:
                pairs.append(HalvedPair(k - 1, k, edges))
            k += 2
        else:
            k += 1
    return pairs


# ---------------------------------------------------------------- page-format: per-page credit review


def edge_indexes(n: int) -> list[int]:
    """Indexes of the first END_HEAD and last END_TAIL of n content pages."""
    return sorted(set(range(min(END_HEAD, n))) | set(range(max(0, n - END_TAIL), n)))


# ---------------------------------------------------------------- the series' layout


def ensure_series_layout(
    conn: db.Connection, series_id: int, chapter_pages: Iterable[Sequence[str | Path]], genres: Iterable[str]
) -> str:
    """Return the series' layout ("strip" or "pages", contracts section 5), computing and storing it when missing.

    The stored one (from the bulk converter's record at the baseline, or computed earlier), else classify_layout over
    chapter_pages (the sampled chapters' extracted page paths) and genres (its stored genres), stored with origin
    "computed". The caller holds no transaction.
    """
    row = conn.execute("SELECT layout FROM series_conversion WHERE series_id = %s", (series_id,)).fetchone()
    if row is not None:
        return row[0]
    layout, _, _ = classify_layout(chapter_pages, genres)
    with db.transaction(conn):
        inserted = conn.execute(
            """INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, %s, 'computed')
            ON CONFLICT (series_id) DO NOTHING RETURNING layout""",
            (series_id, layout),
        ).fetchone()
        if inserted is not None:
            return inserted[0]
        return db.one_row(conn, "SELECT layout FROM series_conversion WHERE series_id = %s", (series_id,))[0]
