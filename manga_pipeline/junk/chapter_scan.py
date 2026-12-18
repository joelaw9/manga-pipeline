"""A chapter's junk scan and decision on its extracted pages (SPEC "Junk decisions"), writing nothing.

The junk stage scans a chapter (scan_strip or page_units.scan by the series' layout) and later decides it from the
stored scan (apply); a source review's sample (SPEC "Source review") runs both on a CBZ in hand. Every input is given:
the pages, the series' decisions, known watermarks, page aspects (page_aspects reads them) and the OCR device and
workers. The caller stores what it keeps.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from PIL import Image

from manga_pipeline import db, images, strip
from manga_pipeline.convert import plan
from manga_pipeline.junk import badges, candidates, logo_units, marks, ml_scorer, ocr, page_units, store, strip_units

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def page_aspects(conn: db.Connection, series_id: int, sizes: Sequence[strip.Size]) -> tuple[list[float], bool]:
    """Return the series' page aspect candidates and whether they are stored; writes nothing.

    Stored (series_conversion.page_aspect), else computed from this chapter's page sizes (empty when none is page-like).
    """
    row = db.one_row(conn, "SELECT page_aspect FROM series_conversion WHERE series_id = %s", (series_id,))
    if row["page_aspect"] is not None:
        return plan.read_page_aspect(series_id, row["page_aspect"]), True
    return strip.page_aspect([sizes]) or [], False


class StoredStripScan(strip_units.StripScan):
    """A strip chapter's scan as junk_scan holds it: strip_units.scan's, with its content pages' logos and badges.

    A scan an older version stored also holds "content" (the content pages' download indexes), which nothing reads.
    """

    marks: list[logo_units.StripLogo]
    badge_keys: list[str]  # the badge ids searched (store.badge_id), sorted: the current-scan test compares them
    # before badges: a field named badges hides the module in the annotations after it
    badge_skipped: list[badges.StripFound]  # matches on art, never blanked (badges.Finds.skipped)
    badges: list[badges.StripFound]  # the matches found (badges.search_strip)


type Wanted = Mapping[str, badges.Badge]  # a series' active badges by badge id (wanted)


def wanted(decisions: store.Decisions) -> dict[str, badges.Badge]:
    """Return the badges a scan of the series searches: its active badge decisions' badges by badge id."""
    return {i: b for i, (_, b) in decisions.badges().items()}


type Scan = StoredStripScan | page_units.PageScan | page_units.SplitScan  # junk_scan.scan, told apart by its layout


class Extracted(NamedTuple):
    """A chapter's pages written to disk in archive order: their paths, archive names and (width, height)."""

    paths: list[Path]
    names: list[str]
    sizes: list[strip.Size]


def scan_strip(
    pages: Extracted,
    device: str,
    workers: int,
    *,
    want: Wanted,
    embed: ml_scorer.ClipEmbed | None = None,
) -> StoredStripScan:
    """Scan a strip chapter's content pages: its units, OCR on every edge block and join piece, its logos, its badges.

    OCR runs on `device`, `workers` units at once (ocr.texts). Optional `embed` computes scan-time CLIP embeddings
    once over eligible unjoined edge blocks.
    """
    content = strip.content_indexes(pages.names)
    cpaths = [pages.paths[i] for i in content]
    rows: list[NDArray[np.bool_]]
    logos: list[logo_units.Logo]
    rows, logos = [], []
    for i, path in zip(content, cpaths, strict=True):
        im = strip.open_page(path)
        rows.append(strip.page_rows(im))
        logo = logo_units.measure(i, im)
        if logo is not None:
            logos.append(logo)
    st = strip.make_strip(cpaths, [pages.sizes[i] for i in content], rows)
    placed = dict(zip(content, st.pages, strict=True))
    marks = [_strip_logo(logo, placed[logo["page"]]) for logo in logos]
    units = strip_units.scan(st, lambda ims: ocr.texts(ims, device, workers), embed=embed)
    found = badges.search_strip(pages.paths, pages.names, pages.sizes, want)
    return {**units, "marks": marks, "badge_keys": sorted(want), "badges": found.found, "badge_skipped": found.skipped}


def renderer(pages: Extracted) -> Callable[[int, int], Image.Image]:
    """Return render(start, end): strip rows [start, end) over the content pages, laid as scan_strip lays them.

    The matcher's pixels (SPEC "Junk decisions": chains and cuts); decoded pages are cached as render_rows keeps them.
    """
    content = strip.content_indexes(pages.names)
    width, laid, _ = strip.strip_layout([pages.sizes[i] for i in content])
    placed: list[strip.StripPage] = [{**p, "path": str(pages.paths[i])} for p, i in zip(laid, content, strict=True)]
    cache: dict[str, Image.Image] = {}

    def render(start: int, end: int) -> Image.Image:
        return strip.render_rows(placed, width, start, end, cache)

    return render


class PageScanOptions(NamedTuple):
    """Optional inputs to `scan_pages`: human offers, batched OCR reader, and scan-time CLIP embedder."""

    offers: page_units.PageOffers | None = None
    ocr_texts: Callable[[Sequence[Image.Image]], list[str]] | None = None
    embed: ml_scorer.ClipEmbed | None = None


def scan_pages(
    pages: Extracted,
    uniform: Sequence[bool],
    aspects: Sequence[float],
    want: Wanted,
    opts: PageScanOptions | None = None,
) -> page_units.PageScan | page_units.SplitScan:
    """Scan a pages chapter: page_units.scan over all its pages (uniform: a page with no junk signature), its badges.

    opts.offers: the pages a person offered (`junk offer`) and bands `junk cut --band` cut: units of the scan
    (page_units.with_offers).
    opts.ocr_texts: optional batched OCR reader for signable bands and edge/reserve pages (`ocr.texts`).
    opts.embed: optional scan-time CLIP embedder for signable non-framed uncropped edge/reserve pages.
    """
    offers, ocr_texts, embed = opts or PageScanOptions()
    resolved_offers = offers or page_units.PageOffers()
    skip_clip = set(resolved_offers.pages) | set(resolved_offers.bands)
    sc = page_units.scan(pages.paths, pages.names, pages.sizes, uniform, aspects)
    if ocr_texts is not None:
        page_units.attach_page_ocr(sc, pages.paths, ocr_texts, embed=embed, skip_clip=skip_clip)
    elif embed is not None:
        page_units.attach_page_clip(sc, pages.paths, embed, skip_clip=skip_clip)
    content = strip.content_indexes(pages.names)
    sc["badge_keys"] = sorted(want)
    found = badges.search_pages(pages.paths, pages.names, pages.sizes, want)
    sc["badges"], sc["badge_skipped"] = found.found, found.skipped
    return page_units.with_offers(sc, pages.paths, content, uniform, resolved_offers)


def offer_problems(
    sc: Scan, names: Sequence[str], offered: Iterable[int], bands: Mapping[int, page_units.BandOffer]
) -> list[str]:
    """Return why each offer is no unit of the scan: "page N: why"; [] when all are.

    names: the download's page names in archive order. An offered page (`junk offer`) is a unit only of a page scan
    that is not re-sliced (a stitched scan's offered image is one), and only when it is a content page with a signable
    signature; a band `junk cut --band` cut (`bands`) likewise, on a content page, not at the inner edge of a pair an
    unsplit scan rejoins, and only when the cut gives a signable band.
    """
    out = [f"page {p}: {why}" for p in sorted(offered) if (why := _page_problem(sc, names, p))]
    out += [f"page {p}: {why}" for p, b in sorted(bands.items()) if (why := _band_problem(sc, names, p, b))]
    return out


def _page_scan(sc: Scan, names: Sequence[str], p: int) -> page_units.PageScan | page_units.SplitScan | str:
    """Return the page scan (unsplit or stitched) an offer on page p can be a unit of, or why it can be none."""
    if p >= len(names):
        return f"out of range (0..{len(names) - 1})"
    if p not in strip.content_indexes(names):
        return "a cover page, never junk-checked"
    if sc["layout"] == "strip":
        return "the chapter is a strip (junk cut cuts strips)"
    if sc["split"] is True and sc["pages"] is not None:
        return SPLIT
    return sc


def _page_problem(sc: Scan, names: Sequence[str], p: int) -> str | None:
    """Why offered page p is no unit of the scan, or None."""
    pages = _page_scan(sc, names, p)
    if isinstance(pages, str):
        return pages
    edges = {u["page"]: u for u in page_units.scan_edges(pages)}
    if p not in edges:
        return "not a unit of the scan"
    sig = edges[p]["sig"]
    if sig is None:
        return "uniform: no decision can be written on it"
    if store.unsignable("page", sig):
        return "unsignable: no decision can be written on it"
    return None


def halved_edge_problem(sc: page_units.PageScan, page: int, where: str) -> str | None:
    """Why a band cut at edge `where` of a page is no unit: the edge lies inside a halved pair the scan rejoins."""
    if any(page == (pair[0] if where == "bottom" else pair[1]) for pair in sc["halves"]):
        return f"its {where} edge is inside a halved pair the scan rejoins"
    return None


def _band_problem(sc: Scan, names: Sequence[str], p: int, b: page_units.BandOffer) -> str | None:
    """Why the band `junk cut --band` cut off page p is no unit of the scan, or None."""
    pages = _page_scan(sc, names, p)
    if isinstance(pages, str):
        return pages
    why = halved_edge_problem(pages, p, b.where) if pages["split"] is False else None
    if why is not None:
        return why
    found = page_units.scan_bands(pages).get(str(p), [])
    band = next((x for x in found if x.get("offered") and x["where"] == b.where), None)
    if band is None:
        return page_units.no_band_text(b.at)
    if store.unsignable("band", band["sig"]):
        return "its band is unsignable: no decision can be written on it"
    return None


SPLIT = "the chapter is re-sliced: its images are not pages"  # why a re-sliced scan takes no offer
SEEN_KINDS = ("block", "page", "frame", "band")  # the kinds seen_units records


def seen_units(sc: Scan) -> list[tuple[str, str]]:
    """Return the units [(kind, key)] a scan records as seen in its chapter (junk_seen), of SEEN_KINDS."""
    if sc["layout"] == "strip":
        return [("block", b["sig"]) for b in sc["blocks"]]
    out: list[tuple[str, str]] = []
    for u in page_units.scan_edges(sc):
        if u.get("reserve"):
            continue
        if u["frame"]:
            out.append(("frame", u["frame"]))
        if u["sig"]:
            out.append(("page", u["sig"]))
    out += [("band", b["sig"]) for found in page_units.scan_bands(sc).values() for b in found]
    return out


class Unit(NamedTuple):
    """A unit a decide of a scan can look up: its kind, its key text and (strip units) its rows [start, end)."""

    kind: str
    key: str
    rows: tuple[int, int] | None


def unit_keys(sc: Scan) -> list[Unit]:
    """Return every unit a decide of this scan can look up from the scan alone (`junk late`).

    A strip's edge blocks, their joins (probes) and remainders, its short blocks and its measured tail pieces, with
    their rows; a page scan's edge pages and frames and its bands (a stitched scan's offered ones); every layout's
    logos. A tail piece the decide renders (a chain, cut or card hole cut it inside a block) is in no scan.
    """
    out: list[Unit] = []
    if sc["layout"] == "strip":
        for b in sc["blocks"]:
            out.append(Unit("block", b["sig"], (b["start"], b["end"])))
            for j in b["joins"]:
                out.append(Unit("probe", j["sig"], (j["start"], j["end"])))
                if j["rest"] is not None:
                    r = j["rest"]
                    out.append(Unit("block", r["sig"], (r["start"], r["end"])))
        out += [Unit("block", s["sig"], (s["start"], s["end"])) for s in sc["short"]]
        for span, m in sc["measured"].items():
            start, end = span.split(":")
            if m["sig"] is not None:
                out.append(Unit("piece", m["sig"], (int(start), int(end))))
    else:
        for u in page_units.scan_edges(sc):
            if u["sig"]:
                out.append(Unit("page", u["sig"], None))
            if u["frame"]:
                out.append(Unit("frame", u["frame"], None))
        out += [Unit("band", b["sig"], None) for found in page_units.scan_bands(sc).values() for b in found]
    out += [Unit("logo", g["template"], None) for g in sc["marks"]]
    return out


def _strip_logo(logo: logo_units.Logo, page: strip.LaidPage) -> logo_units.StripLogo:
    """Return a logo with its tight box's rows in the strip (its page laid there), end exclusive."""
    _, y0, _, y1 = logo["tight"]
    top, th, h = page["top"], page["th"], page["h"]
    return {**logo, "rows": [top + y0 * th // h, top + -(-y1 * th // h)]}


class Applied(NamedTuple):
    """What decisions make of a chapter's scan: its edit, watermarks to remember, undecided units, refusal, W5 gaps.

    Its chapter edit, the watermark keys to remember, the units left undecided (the layout's, then the logos'; the ones
    candidates.select would offer are the review's candidates), why the edit is refused (the chains that should have
    matched and did not, else strip_units' or page_units' kept_problem; None when it is not), and a strip's remnant gaps
    (strip_units.rest_members' input; none for pages or a refused edit).
    """

    edit: plan.ChapterEdit
    watermarks: list[str]
    undecided: Sequence[candidates.Unit]
    problem: str | None
    rest: list[strip_units.RestGap]
    hits: Sequence[badges.Found] = ()  # the badge matches the edit blanks (badge_blanks)
    skipped: Sequence[badges.Found] = ()  # the badge matches on art it leaves, on kept pages and rows


class ApplyOptions(NamedTuple):
    """Optional inputs to `apply`: watermark keys, cuts, strip renderer, and OCR word lists."""

    watermarks: Sequence[str] = ()
    cuts: Sequence[db.Row] = ()
    render: Callable[[int, int], Image.Image] | None = None
    words: ocr.WordLists | None = None


def apply(sc: Scan, decide_unit: store.DecideUnit, opts: ApplyOptions | None = None) -> Applied:
    """Apply the decisions and optional deterministic rules on a scan: its layout's, then the logos'."""
    watermarks, cuts, render, words = opts or ApplyOptions()
    edit: plan.ChapterEdit = {
        "drop_pages": [],
        "bands": [],
        "join": [],
        "split": False,
        "split_pages": None,
        "strip_removed": [],
        "blank": [],
    }
    found: list[str] = []
    undecided: list[candidates.Unit]
    rest: list[strip_units.RestGap] = []
    if sc["layout"] == "strip":
        strip_opts = strip_units.StripOptions([images.sig_from_str(k) for k in watermarks], cuts, render, words)
        got = strip_units.decide(sc, decide_unit, strip_opts)
        if got["misses"]:
            return Applied(edit, [], [], "; ".join(got["misses"]), [])
        if got["kept_problem"]:
            return Applied(edit, [], [], got["kept_problem"], [])
        edit["strip_removed"] = got["removed"]
        found = list(got["watermarks"])
        survives = logo_units.strip_survives(edit["strip_removed"])
        hits: list[badges.Found] = [b for b in sc["badges"] if survives(b)]
        skipped: list[badges.Found] = [b for b in sc["badge_skipped"] if survives(b)]
        logos = logo_units.decide(unbadged(sc["marks"], hits), survives, decide_unit)
        undecided = [*got["undecided"], *logos["undecided"]]
        rest = got["rest"]
    else:
        got = page_units.decide(sc, decide_unit, words)
        if got["kept_problem"]:
            return Applied(edit, [], [], got["kept_problem"], [])
        edit = {**edit, **got["edit"]}
        survives = logo_units.page_survives(edit)
        hits = [b for b in sc["badges"] if survives(b)]
        skipped = [b for b in sc["badge_skipped"] if survives(b)]
        logos = logo_units.decide(unbadged(sc["marks"], hits), survives, decide_unit)
        undecided = [*got["undecided"], *logos["undecided"]]
    edit["blank"] = [*logos["blank"], *badge_blanks(hits)]
    return Applied(edit, found, undecided, None, rest, hits, skipped)


def unbadged[L: marks.Placed](logos: Sequence[L], hits: Sequence[badges.Found]) -> list[L]:
    """Return the logos no badge match covers: a logo whose tight box lies inside a match's blank box on its page.

    A shape match covers a logo only when every pixel of the logo's tight box is under its paint: its box may hold a
    logo beside the mark that it leaves.
    """

    def under(logo: L, h: badges.Found) -> bool:
        x0, y0, x1, y1 = logo["tight"]
        bx0, by0, bx1, by1 = h["box"]
        if h["page"] != logo["page"] or not (bx0 <= x0 and by0 <= y0 and x1 <= bx1 and y1 <= by1):
            return False
        if not h["shape"]:
            return True
        return bool(images.mask_of(h["mask"], h["box"])[y0 - by0 : y1 - by0, x0 - bx0 : x1 - bx0].all())

    def covered(logo: L) -> bool:
        return any(under(logo, h) for h in hits)

    return [g for g in logos if not covered(g)]


def badge_blanks(hits: Sequence[badges.Found]) -> list[plan.Blank]:
    """Return the chapter edit's blank entries of the badge matches it keeps, in the scan's order, with their masks."""
    out: list[plan.Blank] = []
    for h in hits:
        b: plan.Blank = {"page": h["page"], "box": list(h["box"]), "fill": list(h["fill"])}
        b["mask"] = h["mask"]
        if h["flat"]:
            b["flat"] = True
        out.append(b)
    return out


BADGE_NOTE = "junk: badge blank"  # a chapter note's prefix: 1 note per blanked or skipped badge match


def badge_notes(hits: Sequence[badges.Found], skipped: Sequence[badges.Found]) -> list[str]:
    """Return a chapter's notes of its badge blanks and of its matches skipped on art.

    A blank: page, blank box, how it is painted, ring share; a skipped match: page, box or shape, ring share.
    """
    return [
        *(
            f"{BADGE_NOTE} page {h['page']} box {','.join(map(str, h['box']))}"
            f" {badges.paint_text(h['fill'], shape=h['shape'])} ring {round(100 * h['ring_frac'])}%"
            for h in hits
        ),
        *(
            f"{BADGE_NOTE} page {h['page']} {'shape' if h['shape'] else 'box'} skipped on art"
            f" ring {round(100 * h['ring_frac'])}%"
            for h in skipped
        ),
    ]
