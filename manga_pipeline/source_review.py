"""Source review (SPEC "Source review"): the `source` commands but `sample`, and what they share.

Each command returns the lines it prints (the entry point prints them). `survey`, `measure`, `search` and `candidates`
change nothing; `switch`, `replace`, `retire` and `migrate` change Suwayomi's library and download queue and the
series' manga links, nothing else; `new` also adds a new series' row, `replace` also records each file's chosen copy
(take_chapter).
Every path is a stored path made local (config.to_local).
"""

import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from rapidfuzz import fuzz

from manga_pipeline import (
    archive,
    config,
    db,
    discovery,
    errors,
    identify,
    library_copy,
    names,
    redownload,
    rewrite,
    validation,
    workflow,
)
from manga_pipeline.clients import suwayomi
from manga_pipeline.db import sql
from manga_pipeline.metadata import check, parts, refresh
from manga_pipeline.replies import suwayomi as suwayomi_replies

RECENT = 10  # a series' combined measures are over its latest this many confirmed published files
MIN_RUN = 4  # a sample's files come from a run (season, side label) of at least this many published files
SAMPLE_CHAPTERS = 3  # files a sample takes by default
# triggers (SPEC "Source review"): junk above these, a median page width at most WIDTH_MAX, bits per pixel below BPP_MIN
STRIP_JUNK, PAGES_JUNK = 500, 1
WIDTH_MAX = 800
BPP_MIN = 0.8


class FileMeasures(NamedTuple):
    """A published file's measures as Library copies compares them: its original's, the junk its download lost."""

    row: db.Row
    measures: library_copy.Measures[float | None]
    junk: float | None
    rating: int


class Combined(NamedTuple):
    """A series' combined measures: each the mean over the files that have it, None when none has it."""

    width: float | None
    bpp: float | None
    junk: float | None


# ---------------------------------------------------------------- the series and its files


def reviewed(ctx: workflow.Context, series_id: int) -> db.Row:
    """Return the series row of a series that can be reviewed: Kavita holds it, in scope, with confirmed files.

    Refused otherwise (exit 2).
    """
    series = ctx.conn.execute("SELECT * FROM series WHERE id = %s", (series_id,)).fetchone()
    if series is None:
        msg = f"no series {series_id}"
        raise workflow.Refused(msg)
    if series["kavita_series_id"] is None or not published(ctx.conn, series_id):
        msg = f"series {series_id} ({series['name']}) is not in Kavita yet: run once it is published"
        raise workflow.Refused(msg)
    if not in_scope(ctx.cfg, series):
        msg = f"series {series_id} ({series['name']}) is not in scope (kavita.library_id, series.only)"
        raise workflow.Refused(msg)
    return series


def in_scope(cfg: config.Config, series: db.Row) -> bool:
    """Return whether a series row is in a review's scope: in kavita.library_id and series.only."""
    return series["kavita_library_id"] == cfg["kavita"]["library_id"] and workflow.row_in_scope(cfg, series)


def published(conn: db.Connection, series_id: int) -> list[db.Row]:
    """Return the series' confirmed published files in chapter order (season, then number)."""
    rows = conn.execute(
        "SELECT * FROM published_file WHERE series_id = %s AND state = 'confirmed' ORDER BY id", (series_id,)
    ).fetchall()
    return sorted(rows, key=_order)


def _order(row: db.Row) -> tuple[float, float]:
    _, season, _, _, _ = names.read_identity(row["identity"])
    return float(season or 0), number(row["identity"]) or 0.0


def number(identity: str) -> float | None:
    """Return the chapter number of an identity (names.identity's JSON), None for a chapter with none."""
    found = names.read_identity(identity)[3]
    return None if found is None else float(found)


def reference(rows: Sequence[db.Row]) -> list[tuple[str, float | None]]:
    """Return the numbering reference of a series (SPEC "Source review"): its published files' (identity, number)."""
    return [(r["identity"], number(r["identity"])) for r in rows]


def key_text(identity: str) -> str:
    """Return a chapter key (season, side label, number) as a person reads it."""
    season, side, found = validation.chapter_key(identity)
    return " ".join(p for p in (f"season {season}" if season else "", side or "", f"#{found or '-'}") if p)


def layout(conn: db.Connection, series_id: int) -> str | None:
    """Return the series' layout (series_conversion), None when it has none yet."""
    row = conn.execute("SELECT layout FROM series_conversion WHERE series_id = %s", (series_id,)).fetchone()
    return None if row is None else row["layout"]


def sample_files(rows: Sequence[db.Row], n: int) -> list[db.Row]:
    """Return the files a sample takes: the latest n of 1 run (same season and side label) of at least MIN_RUN files.

    The run is the latest season's main one, else a side label's. rows: published, in chapter order. Pure.
    """
    runs: dict[tuple[str | None, str | None], list[db.Row]] = {}
    for r in rows:
        if number(r["identity"]) is not None:
            season, side, _ = validation.chapter_key(r["identity"])
            runs.setdefault((season, side), []).append(r)
    full = [(k, run) for k, run in runs.items() if len(run) >= MIN_RUN]
    if not full:
        return []
    _, run = max(full, key=lambda kv: (not kv[0][1], float(kv[0][0] or 0)))
    return run[-n:]


def linked(conn: db.Connection, series_id: int, manga_id: int) -> None:
    """Refuse (exit 2) unless the manga is linked to the series."""
    row = conn.execute("SELECT series_id FROM suwayomi_manga WHERE manga_id = %s", (manga_id,)).fetchone()
    if row is None or row["series_id"] != series_id:
        msg = f"manga {manga_id} is not linked to series {series_id}"
        raise workflow.Refused(msg)


def manga(ctx: workflow.Context, manga_id: int) -> tuple[suwayomi_replies.Manga, suwayomi_replies.Source]:
    """Return Suwayomi's manga and its source; refused (exit 2) when it has none, or its source is not installed."""
    found = ctx.suwayomi.manga(manga_id)
    if found is None:
        msg = f"Suwayomi has no manga {manga_id}"
        raise workflow.Refused(msg)
    if found["source"] is None:
        msg = f"manga {manga_id} ({found['title']}): its source is not installed"
        raise workflow.Refused(msg)
    return found, found["source"]


def chapters(ctx: workflow.Context, found: suwayomi_replies.Manga) -> list[suwayomi_replies.Chapter]:
    """Return a manga's chapters: Suwayomi's stored list for a library manga or a linked one, else fetched.

    Neither is ever fetched: a fetch would add a completed series' new chapter before its metadata check (which reads
    every linked manga) can see it as new. Any other is stored outside Suwayomi's library by the fetch.
    """
    link = ctx.conn.execute("SELECT 1 FROM suwayomi_manga WHERE manga_id = %s", (found["id"],)).fetchone()
    if found["inLibrary"] or link is not None:
        return ctx.suwayomi.chapters(found["id"])
    return ctx.suwayomi.fetch_manga_and_chapters(found["id"])["chapters"]


def chapter_keys(rows: Sequence[suwayomi_replies.Chapter]) -> set[validation.ChapterKey]:
    """Return the chapter keys a manga's chapters give, each parsed as its download file's name."""
    return {validation.chapter_key(redownload.numbering(r)[0]) for r in rows}


# ---------------------------------------------------------------- measures


def measure_file(ctx: workflow.Context, row: db.Row, series_layout: str | None) -> FileMeasures:
    """Return a published file's measures (library_copy.original) and junk (None without a layout)."""
    return with_original(row, series_layout, library_copy.original(ctx, row))


def with_original(row: db.Row, series_layout: str | None, m: library_copy.Measures[float | None]) -> FileMeasures:
    """Return a published file's measures from its original's (m) and its junk (None without a layout)."""
    junk = None if series_layout is None else row["junk"]
    return FileMeasures(row, m, junk, library_copy.rating(row["source_name"]))


def combine(files: Sequence[FileMeasures]) -> Combined:
    """Return the combined measures of files. Pure."""

    def mean(values: Sequence[float | None]) -> float | None:
        known = [v for v in values if v is not None]
        return statistics.fmean(known) if known else None

    return Combined(
        mean([f.measures.median_page_width for f in files]),
        mean([f.measures.bpp for f in files]),
        mean([f.junk for f in files]),
    )


def triggers(c: Combined, series_layout: str | None) -> list[str]:
    """Return the triggers combined measures cross (SPEC "Source review"). Pure."""
    out: list[str] = []
    limit = STRIP_JUNK if series_layout == "strip" else PAGES_JUNK
    if c.junk is not None and (c.junk > limit if series_layout == "strip" else c.junk >= limit):
        out.append("junk")
    if c.width is not None and c.width <= WIDTH_MAX:
        out.append("width")
    if c.bpp is not None and c.bpp < BPP_MIN:
        out.append("bits per pixel")
    return out


def _value(v: float | None, fmt: str) -> str:
    return "-" if v is None else format(v, fmt)


def combined_text(c: Combined) -> str:
    """Return combined measures as printed."""
    return f"width {_value(c.width, '.0f')}, bits per pixel {_value(c.bpp, '.2f')}, junk {_value(c.junk, '.4g')}"


def file_text(f: FileMeasures) -> str:
    """Return a published file's line: id, key, source, measures and edition rating."""
    m = f.measures
    return (
        f"file {f.row['id']} {key_text(f.row['identity'])} ({f.row['library_path']}): source {f.row['source'] or '-'}, "
        f"pages {m.pages_in}, width {m.median_page_width}, bits per pixel {_value(m.bpp, '.2f')}, "
        f"junk {_value(f.junk, '.4g')}, rating {f.rating}"
    )


# ---------------------------------------------------------------- survey, measure, search


def survey(ctx: workflow.Context) -> list[str]:
    """Return every series in scope with its combined measures and the triggers it crosses, those crossing most first.

    Reaches no service. A series with a library file that cannot be read is listed with that file's error instead.
    """
    rows = ctx.conn.execute(
        sql.SQL("""SELECT s.* FROM series s WHERE s.kavita_series_id IS NOT NULL
            AND s.kavita_library_id = %(scope_library)s AND {scope} ORDER BY s.id""").format(scope=workflow.SCOPE),
        workflow.scope_params(ctx.cfg),
    ).fetchall()
    found: list[tuple[int, str]] = []
    for series in rows:
        with ctx.conn.transaction():
            files = published(ctx.conn, series["id"])[-RECENT:]
            series_layout = layout(ctx.conn, series["id"]) if files else None
        if not files:
            continue
        head = f"series {series['id']} {series['name']} ({series_layout or 'no layout'}, {len(files)} files)"
        measured: list[FileMeasures] = []
        for f in files:
            try:  # only reading the file is guarded: a defect elsewhere is a program error, not the file's
                with workflow.share_errors():  # an unreachable share ends the survey: only a file's defect is listed
                    original = library_copy.original(ctx, f)
            except (OSError, *archive.UNREADABLE) as e:
                found.append((0, f"{head}: file {f['id']} ({f['library_path']}) cannot be read: {e}"))
                break
            measured.append(with_original(f, series_layout, original))
        else:
            c = combine(measured)
            crossed = triggers(c, series_layout)
            found.append((len(crossed), f"{head}: {combined_text(c)}; triggers: {', '.join(crossed) or 'none'}"))
    found.sort(key=lambda t: -t[0])  # stable: by id within the same count
    return [text for _, text in found]


def measure(ctx: workflow.Context, series_id: int) -> list[str]:
    """Return the series' published files with their measures, the combined measures, and its linked manga."""
    with ctx.conn.transaction():
        series = reviewed(ctx, series_id)
        series_layout = layout(ctx.conn, series_id)
        published_rows = published(ctx.conn, series_id)
        manga_ids = [
            manga_id
            for (manga_id,) in ctx.conn.execute(
                "SELECT manga_id FROM suwayomi_manga WHERE series_id = %s ORDER BY manga_id", (series_id,)
            ).fetchall()
        ]
    files = [measure_file(ctx, r, series_layout) for r in published_rows]
    c = combine(files[-RECENT:])
    out = [f"series {series_id} {series['name']} ({series_layout or 'no layout'})", *map(file_text, files)]
    out.append(f"combined (latest {min(RECENT, len(files))}): {combined_text(c)}")
    out.append(f"triggers: {', '.join(triggers(c, series_layout)) or 'none'}")
    for manga_id in manga_ids:
        m = ctx.suwayomi.manga(manga_id)
        if m is None:
            out.append(f"manga {manga_id}: Suwayomi has none")
            continue
        source = m["source"]["displayName"] if m["source"] else "source not installed"
        library = "in Suwayomi's library" if m["inLibrary"] else "not in Suwayomi's library"
        out.append(f"manga {manga_id} {m['title']}: {source}, {library}")
    return out


def search(ctx: workflow.Context, series_id: int, source_names: Sequence[str]) -> list[str]:
    """Return what each source's search finds for the series (SPEC "Source review", step 3).

    source_names: the sources to search, in order; none: sources.ranking.
    """
    with ctx.conn.transaction():
        series = reviewed(ctx, series_id)
        rows = published(ctx.conn, series_id)
        known = _names(ctx.conn, series)
    installed = {s["displayName"]: s["id"] for s in ctx.suwayomi.sources()}
    out: list[str] = []
    for name in source_names or ctx.cfg["sources"]["ranking"]:
        if name not in installed:
            out.append(f"{name}: not installed")
            continue
        try:
            out.append(f"{name}: {_search_source(ctx, installed[name], known, rows)}")
        except suwayomi.SourceUnavailableError as e:
            out.append(f"{name}: the source cannot answer: {str(e).splitlines()[0]}")
    return out


def _names(conn: db.Connection, series: db.Row) -> list[str]:
    """Return the names a series is searched by: its Kavita names, its files' ComicInfo Series, its manga's titles."""
    given: list[str | None] = [series["name"], series["localized_name"], series["original_name"]]
    given += [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT comicinfo_series FROM published_file WHERE series_id = %s ORDER BY 1", (series["id"],)
        )
    ]
    given += [r[0] for r in conn.execute("SELECT title FROM suwayomi_manga WHERE series_id = %s", (series["id"],))]
    return list(dict.fromkeys(n for n in given if n and names.key(n)))


def _agree_count(
    picked: Sequence[db.Row], ref: Sequence[tuple[str, float | None]], listed: Sequence[suwayomi_replies.Chapter]
) -> int:
    return sum(
        redownload.pick_chapter(r["identity"], number(r["identity"]) or 0.0, ref, listed) is not None for r in picked
    )


def _disambiguate_exact(
    ctx: workflow.Context,
    hit_list: Sequence[suwayomi_replies.Manga],
    known: Sequence[str],
    ref: Sequence[tuple[str, float | None]],
    picked: Sequence[db.Row],
) -> tuple[suwayomi_replies.Manga, list[suwayomi_replies.Chapter], int] | str | None:
    exact = redownload.exact_hits(hit_list, known)
    if len(exact) <= 1:
        return None
    matched: list[tuple[suwayomi_replies.Manga, list[suwayomi_replies.Chapter], int]] = []
    for candidate in exact:
        listed = chapters(ctx, candidate)
        agree = _agree_count(picked, ref, listed)
        if agree:
            matched.append((candidate, listed, agree))
    return matched[0] if len(matched) == 1 else "ambiguous"


def _hits(ctx: workflow.Context, source_id: str, known: Sequence[str]) -> list[suwayomi_replies.Manga]:
    """Return a source's search hits for every name of known, pooled: each manga once, in the order first found."""
    hits: dict[int, suwayomi_replies.Manga] = {}
    for query in known:
        for hit in ctx.suwayomi.search_source(source_id, query):
            hits[hit["id"]] = hit
    return list(hits.values())


def _search_source(ctx: workflow.Context, source_id: str, known: Sequence[str], rows: Sequence[db.Row]) -> str:
    """Return 1 source's line: the manga found, its chapters, coverage, numbering, library and link."""
    hit_list = _hits(ctx, source_id, known)
    ref = reference(rows)
    picked = sample_files(rows, SAMPLE_CHAPTERS)
    found = redownload.pick_manga(hit_list, known)
    if found is None:
        tie = _disambiguate_exact(ctx, hit_list, known, ref, picked)
        if tie is None:
            return f"no match ({len(hit_list)} hits)"
        if isinstance(tie, str):
            return f"no match ({len(hit_list)} hits, {tie})"
        found, listed, agree = tie
    else:
        listed = chapters(ctx, found)
        agree = _agree_count(picked, ref, listed)
    keys = {validation.chapter_key(r["identity"]) for r in rows}
    covered = len(keys & chapter_keys(listed))
    link = ctx.conn.execute("SELECT series_id FROM suwayomi_manga WHERE manga_id = %s", (found["id"],)).fetchone()
    return (
        f"manga {found['id']} {found['title']}: {len(listed)} chapters, lists {covered} of {len(keys)} published keys, "
        f"numbering agrees on {agree} of {len(picked)} sample files, "
        f"{'in' if found['inLibrary'] else 'not in'} Suwayomi's library, "
        f"{'linked to series ' + str(link['series_id']) if link else 'linked to no series'}"
    )


# ---------------------------------------------------------------- candidates


CANDIDATE_NAMES = 8  # names a candidates search sends to each source (redownload.MAX_SEARCH_NAMES: a re-download's)
CANDIDATE_RATIO = 45  # fuzzy ratio a hit's title needs to a known name to be a candidate
CANDIDATES_PER_SOURCE = 3  # the closest titles of a source kept as candidates


class Served(NamedTuple):
    """A candidate's chapters as read: what its source served, judged against the series."""

    keys: int  # its distinct chapter keys
    top: float | None  # its highest chapter number
    listed: int  # the series' published chapter keys it lists
    fill: tuple[suwayomi_replies.Chapter, ...]  # the chapters migrate would queue (fill)


NOT_SERVED = Served(0, None, 0, ())  # a candidate whose source could not serve its chapters


@dataclass(frozen=True)
class Candidate:
    """A Suwayomi manga that may be the series (SPEC "Source review", step 8)."""

    manga_id: int
    title: str
    source: str  # its source's display name
    source_rank: int  # its source's place in sources.ranking; a source not ranked after every ranked one
    ratio: float  # its title's best fuzzy ratio to a known name
    exact: bool  # its title equals a known name by names.key
    unserved: str | None  # why its source could not serve its chapters (served is then NOT_SERVED); None when it did
    served: Served
    in_library: bool
    linked_to: int | None  # the other series linking it: it cannot be migrated to
    sharers: tuple[suwayomi_replies.Manga, ...]  # the other library manga with its download folder (to --retire)


@dataclass(frozen=True)
class Linked:
    """A manga linked to the series, listed apart from the candidates."""

    manga_id: int
    title: str
    found: bool  # Suwayomi still has it
    source: str | None  # its source's display name; None when not installed or Suwayomi has no such manga
    in_library: bool


@dataclass(frozen=True)
class Ranking:
    """What candidates lists: the candidates best first, the linked manga, the sources that could not answer."""

    candidates: tuple[Candidate, ...]
    linked: tuple[Linked, ...]
    unserved_sources: tuple[str, ...]  # "<source>: why", as source search prints it
    published_keys: int  # the series' published chapter keys
    top: float | None  # the series' highest published chapter number


def rank(ctx: workflow.Context, series_id: int, source_names: Sequence[str]) -> Ranking:
    """Return the Suwayomi manga that may be the series, best first (SPEC "Source review", step 8). Changes nothing.

    source_names: the sources to search; none: sources.ranking's (an uninstalled one listed as not searched), then
    those of the linked manga.
    """
    with ctx.conn.transaction():
        series = reviewed(ctx, series_id)
        rows = published(ctx.conn, series_id)
        links = ctx.conn.execute(
            "SELECT manga_id, title FROM suwayomi_manga WHERE series_id = %s ORDER BY manga_id", (series_id,)
        ).fetchall()
        comicinfo = [
            r[0]
            for r in ctx.conn.execute(
                "SELECT DISTINCT comicinfo_series FROM published_file WHERE series_id = %s ORDER BY 1", (series_id,)
            )
        ]
        known = redownload.known_names(ctx, series, [*(r["title"] for r in links), *comicinfo])
    linked_rows = [_linked(ctx, r["manga_id"], r["title"]) for r in links]
    installed = {s["displayName"]: s for s in ctx.suwayomi.sources()}
    ranking: list[str] = ctx.cfg["sources"]["ranking"]
    wanted = source_names or [*ranking, *(m.source for m in linked_rows if m.source is not None)]
    keys = {k for n in known if (k := names.key(n))}
    published_keys = {validation.chapter_key(r["identity"]) for r in rows}
    folders = discovery.by_folder(workflow.suwayomi_library(ctx))
    linked_ids = {m.manga_id for m in linked_rows}
    found: list[Candidate] = []
    unserved: list[str] = []
    for name in dict.fromkeys(wanted):
        if name not in installed:
            unserved.append(f"{name}: not installed" if source_names else f"{name}: not installed, not searched")
            continue
        source = installed[name]
        try:
            close = _close_hits(ctx, source["id"], known, keys, linked_ids)
        except suwayomi.SourceUnavailableError as e:
            unserved.append(f"{name}: the source cannot answer: {str(e).splitlines()[0]}")
            continue
        for ratio, hit in close:
            try:  # 1 hit its source cannot serve leaves the source's other hits
                served, why = _served(ctx, series_id, hit, published_keys), None
            except suwayomi.SourceUnavailableError as e:
                served, why = NOT_SERVED, str(e).splitlines()[0]
            link = ctx.conn.execute("SELECT series_id FROM suwayomi_manga WHERE manga_id = %s", (hit["id"],)).fetchone()
            folder = suwayomi.download_folders(source, hit["title"])
            found.append(
                Candidate(
                    manga_id=hit["id"],
                    title=hit["title"],
                    source=name,
                    source_rank=ranking.index(name) if name in ranking else len(ranking),
                    ratio=ratio,
                    exact=names.key(hit["title"]) in keys,
                    unserved=why,
                    served=served,
                    in_library=hit["inLibrary"],
                    linked_to=None if link is None else link["series_id"],
                    sharers=tuple(m for m, _ in folders.get(folder, []) if m["id"] != hit["id"]),
                )
            )
    found.sort(key=_order_key)
    numbers = [n for r in rows if (n := number(r["identity"])) is not None]
    return Ranking(tuple(found), tuple(linked_rows), tuple(unserved), len(published_keys), max(numbers, default=None))


def _order_key(c: Candidate) -> tuple[bool, bool, bool, float, int, int, int]:
    """Return a candidate's place: another series' last, then unserved; then exact title, ratio, keys listed, fill."""
    return (
        c.linked_to is not None,
        c.unserved is not None,
        not c.exact,
        -c.ratio,
        -c.served.listed,
        -len(c.served.fill),
        c.source_rank,
    )


def _close_hits(
    ctx: workflow.Context, source_id: str, known: Sequence[str], keys: set[str], linked_ids: set[int]
) -> list[tuple[float, suwayomi_replies.Manga]]:
    """Return a source's hits that may be the series, closest title first.

    Each at least CANDIDATE_RATIO, not linked to the series; at most CANDIDATES_PER_SOURCE.
    """
    hits = [h for h in _hits(ctx, source_id, known[:CANDIDATE_NAMES]) if h["id"] not in linked_ids]
    scored = sorted(((_ratio(h["title"], keys), h) for h in hits), key=lambda t: (-t[0], t[1]["id"]))
    return [(ratio, h) for ratio, h in scored if ratio >= CANDIDATE_RATIO][:CANDIDATES_PER_SOURCE]


def _ratio(title: str, keys: set[str]) -> float:
    """Return a title's best fuzzy ratio to the known names' keys."""
    return max((fuzz.ratio(names.key(title), k) for k in keys), default=0.0)


def _linked(ctx: workflow.Context, manga_id: int, stored_title: str) -> Linked:
    """Return a linked manga as candidates lists it apart."""
    found = ctx.suwayomi.manga(manga_id)
    if found is None:
        return Linked(manga_id, stored_title, found=False, source=None, in_library=False)
    source = None if found["source"] is None else found["source"]["displayName"]
    return Linked(manga_id, found["title"], found=True, source=source, in_library=found["inLibrary"])


def _served(
    ctx: workflow.Context, series_id: int, hit: suwayomi_replies.Manga, published_keys: set[validation.ChapterKey]
) -> Served:
    """Return a hit's chapters as read; SourceUnavailableError when its source cannot serve them."""
    listed = chapters(ctx, hit)
    keys = chapter_keys(listed)
    queue, _ = fill(ctx.conn, series_id, listed)
    numbers = [n for c in listed if (n := redownload.numbering(c)[1]) is not None]
    return Served(len(keys), max(numbers, default=None), len(keys & published_keys), tuple(queue))


def candidates(ctx: workflow.Context, series_id: int, source_names: Sequence[str]) -> list[str]:
    """Return rank's candidates as printed (SPEC "Source review", step 8)."""
    ranked = rank(ctx, series_id, source_names)
    out = list(ranked.unserved_sources)
    sample = next((c for c in ranked.candidates if c.unserved is None and c.linked_to is None), None)
    for c in ranked.candidates:
        out.append(_candidate_text(c, ranked))
        if c is sample:
            out.append(f"  check its pages first: source sample {series_id} {c.manga_id}")
    if not ranked.candidates:
        out.append("no candidate")
    out += map(_linked_text, ranked.linked)
    return out


def _linked_text(m: Linked) -> str:
    """Return a linked manga's line."""
    if not m.found:
        return f"linked: manga {m.manga_id} {m.title}: Suwayomi has none"
    library = "in" if m.in_library else "not in"
    return f"linked: manga {m.manga_id} {m.title}: {m.source or 'source not installed'}, {library} Suwayomi's library"


def _num(n: float | None) -> str:
    return "-" if n is None else names.fmt_num(n)


def _chapter_range(rows: Sequence[suwayomi_replies.Chapter]) -> str:
    """Return the first and last of chapters as printed, or nothing for none."""
    return f" ({rows[0]['name']} to {rows[-1]['name']})" if rows else ""


def _candidate_text(c: Candidate, ranked: Ranking) -> str:
    """Return a candidate's line."""
    head = f"manga {c.manga_id} {c.title}: {c.source}, title ratio {c.ratio:.0f}"
    if c.unserved is not None:
        return f"{head}: its source cannot serve its chapters: {c.unserved}"
    parts = [
        head,
        f"{c.served.keys} chapter keys",
        f"top {_num(c.served.top)} (series {_num(ranked.top)})",
        f"lists {c.served.listed} of {ranked.published_keys} published keys",
        f"fills {len(c.served.fill)}{_chapter_range(c.served.fill)}",
        f"{'in' if c.in_library else 'not in'} Suwayomi's library",
    ]
    if c.linked_to is not None:
        parts.append(f"linked to series {c.linked_to}: cannot be migrated to")
    if c.sharers:
        others = ", ".join(f"{m['id']} {m['title']}" for m in c.sharers)
        parts.append(f"library manga with its download folder (--retire): {others}")
    return ", ".join(parts)


# ---------------------------------------------------------------- switch, replace, retire, migrate


def switch(ctx: workflow.Context, series_id: int, manga_id: int) -> list[str]:
    """Link the manga to the series and add it to Suwayomi's library; remove nothing (SPEC "Source review", step 5).

    The link is written first: a library manga with no link would be discovered as a new series. A no-op on a manga
    already linked and in the library.
    """
    found, _ = _check_switch(ctx, series_id, manga_id)
    return _apply_switch(ctx, series_id, found)


def _check_switch(
    ctx: workflow.Context, series_id: int, manga_id: int
) -> tuple[suwayomi_replies.Manga, suwayomi_replies.Source]:
    """Return the manga switch links and its source; refused (exit 2) as switch refuses it. Changes nothing."""
    reviewed(ctx, series_id)
    found = manga(ctx, manga_id)
    _refuse_linked_elsewhere(ctx.conn, series_id, manga_id)
    return found


def _refuse_linked_elsewhere(conn: db.Connection, series_id: int, manga_id: int) -> db.Row | None:
    """Return the manga's link to the series, None when it has none; refused (exit 2) when another series links it."""
    row = conn.execute("SELECT series_id FROM suwayomi_manga WHERE manga_id = %s", (manga_id,)).fetchone()
    if row is not None and row["series_id"] != series_id:
        msg = f"manga {manga_id} is linked to series {row['series_id']}"
        raise workflow.Refused(msg)
    return row


def _apply_switch(ctx: workflow.Context, series_id: int, found: suwayomi_replies.Manga) -> list[str]:
    """Link the checked manga and add it to Suwayomi's library; the link is checked again in its transaction."""
    manga_id = found["id"]
    with db.transaction(ctx.conn):
        row = _refuse_linked_elsewhere(ctx.conn, series_id, manga_id)
        if row is not None and found["inLibrary"]:
            return [
                f"manga {manga_id} is already linked to series {series_id} and in Suwayomi's library: nothing changed"
            ]
        if row is None:
            ctx.conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, %s, %s, %s)",
                (manga_id, str(found["sourceId"]), found["title"], series_id),
            )
    if not found["inLibrary"]:
        ctx.suwayomi.set_in_library(manga_id, in_library=True)
    done = f"manga {manga_id} {found['title']} linked to series {series_id} and in Suwayomi's library"
    return [f"{done}: its new chapters download; source replace queues its copies of published files"]


def new_series(ctx: workflow.Context, manga_id: int, name: str) -> list[str]:
    """Make the manga a new series of its own, named name, before it is discovered (SPEC "Source review").

    1 transaction: the series row (origin new, not admitted; name its admission name, confirmed: its ids are not
    compared with other series'), the manga's link, its check due at once; then the manga goes into Suwayomi's
    library. No alt_name: the manga's title could carry another type suffix than name's, which the search would read.
    Refused: an empty name, a name series.only does not hold, an unknown manga or uninstalled source, a linked manga.
    """
    name = name.strip()
    if not name:
        msg = "--name is empty"
        raise workflow.Refused(msg)
    if not workflow.in_scope(ctx.cfg, [name], None):
        msg = f"series.only does not hold {name!r}: add it there first, or the series is never worked"
        raise workflow.Refused(msg)
    found, _ = manga(ctx, manga_id)
    with db.transaction(ctx.conn):
        row = ctx.conn.execute(
            """SELECT s.id, s.kavita_series_id FROM suwayomi_manga m JOIN series s ON s.id = m.series_id
            WHERE m.manga_id = %s""",
            (manga_id,),
        ).fetchone()
        if row is not None:
            way = (
                f"source retire {row['id']} {manga_id} --yes there first"
                if row["kavita_series_id"] is not None
                else f"series new {row['id']} --name NAME if it is held; if source new made it, add the manga to"
                " Suwayomi's library"
            )
            msg = f"manga {manga_id} is linked to series {row['id']}: {way}"
            raise workflow.Refused(msg)
        series_id = db.one_row(
            ctx.conn,
            """INSERT INTO series (name, origin, admit_name, admit_confirmed) VALUES (%s, 'new', %s, true)
            RETURNING id""",
            (name, name),
        )[0]
        identify.link_manga(ctx.conn, found, series_id)
        check.make_urgent(ctx.conn, series_id)
    if not found["inLibrary"]:
        ctx.suwayomi.set_in_library(manga_id, in_library=True)
    done = f"manga {manga_id} {found['title']} is new series {series_id} ({name}), in Suwayomi's library"
    return [f"{done}: the next intake checks and admits it; its new chapters download, its existing ones when queued"]


def replace(
    ctx: workflow.Context, series_id: int, manga_id: int, file_ids: Sequence[int] | None, *, take: bool = False
) -> list[str]:
    """Queue the manga's chapters matching the named published files (None: every one), then start the downloader.

    Skipped and printed: a file not confirmed, one busy with a change (rewrite.BUSY), one whose chapter key an
    unfinished chapter of the series has, one with no match. A match Suwayomi has downloaded with its file in place is
    not queued (Suwayomi queues no second copy): that file arrives. Refused unless the manga is linked to the series
    and in Suwayomi's library.

    Before queueing, 1 transaction checks each matched file again (gone, or skipped as above) and records on it its
    chosen copy (published_file.take_chapter): the match with take, none without (clearing an earlier one).
    """
    reviewed(ctx, series_id)
    linked(ctx.conn, series_id, manga_id)
    found, _ = manga(ctx, manga_id)
    if not found["inLibrary"]:
        msg = f"manga {manga_id} is not in Suwayomi's library: source switch adds it"
        raise workflow.Refused(msg)
    rows = published(ctx.conn, series_id)
    wanted = rows if file_ids is None else _files(ctx.conn, series_id, file_ids)
    skip = _skipping(ctx.conn, series_id)
    listed = ctx.suwayomi.chapters(manga_id)
    ref = reference(rows)
    (folder,) = _download_folders(ctx.cfg, found)
    lines: dict[int, str] = {}  # file id: its line
    matched: dict[int, tuple[suwayomi_replies.Chapter, bool]] = {}  # file id: (its match, arriving)
    for r in wanted:
        why = skip(r)
        hit = None if why else redownload.pick_chapter(r["identity"], number(r["identity"]) or 0.0, ref, listed)
        if why or hit is None:
            lines[r["id"]] = f"{_head(r)}: skipped: {why or 'no match on the manga'}"
            continue
        arriving = hit["isDownloaded"] and errors.exists(folder / suwayomi.chapter_file(hit["scanlator"], hit["name"]))
        matched[r["id"]] = (hit, arriving)
    queue: list[int] = []
    wanted_by_id = {r["id"]: r for r in wanted}
    with db.transaction(ctx.conn):
        skip = _skipping(ctx.conn, series_id)
        for file_id, (hit, arriving) in matched.items():
            row = ctx.conn.execute("SELECT * FROM published_file WHERE id = %s", (file_id,)).fetchone()
            why = "no longer published" if row is None else skip(row)
            if row is None or why:
                lines[file_id] = f"{_head(row or wanted_by_id[file_id])}: skipped: {why}"
                continue
            choice = hit["id"] if take else None
            ctx.conn.execute(
                "UPDATE published_file SET take_chapter = %s WHERE id = %s AND take_chapter IS DISTINCT FROM %s",
                (choice, file_id, choice),
            )
            chose = ", chosen over the rule (--take)" if take else ""
            if arriving:
                lines[file_id] = (
                    f"{_head(row)}: skipped: Suwayomi has chapter {hit['id']} downloaded, its file in place: "
                    f"that file arrives{chose}"
                )
            else:
                queue.append(hit["id"])
                lines[file_id] = f"{_head(row)}: queued chapter {hit['id']} {hit['name']}{chose}"
    if queue:
        ctx.suwayomi.enqueue(queue)
        ctx.suwayomi.start_downloader()
    return [*(lines[r["id"]] for r in wanted), f"queued {len(queue)} of {len(wanted)}"]


def _head(row: db.Row) -> str:
    """Return a published file's line head in replace's output."""
    return f"file {row['id']} {key_text(row['identity'])}"


def _files(conn: db.Connection, series_id: int, file_ids: Sequence[int]) -> list[db.Row]:
    """Return the named published files of the series; refused (exit 2) for an id that is none of them."""
    rows = {r["id"]: r for r in conn.execute("SELECT * FROM published_file WHERE series_id = %s", (series_id,))}
    missing = [i for i in file_ids if i not in rows]
    if missing:
        msg = f"no published file {', '.join(map(str, missing))} of series {series_id}"
        raise workflow.Refused(msg)
    return [rows[i] for i in dict.fromkeys(file_ids)]


def _skipping(conn: db.Connection, series_id: int) -> Callable[[db.Row], str | None]:
    """Return why replace skips a published file, or None: not confirmed, busy, an unfinished chapter of its key."""
    busy = {
        r[0]
        for r in conn.execute(
            sql.SQL("SELECT p.id FROM published_file p WHERE p.series_id = %s AND {}").format(
                rewrite.BUSY.format(p=sql.Identifier("p"))
            ),
            (series_id,),
        )
    }
    unfinished = {
        validation.chapter_key(r[0])
        for r in conn.execute("SELECT identity FROM chapter WHERE series_id = %s AND status <> 'done'", (series_id,))
    }

    def why(row: db.Row) -> str | None:
        if row["state"] != "confirmed":
            return "not confirmed"
        if row["id"] in busy:
            return "busy with a change (status lists it)"
        if validation.chapter_key(row["identity"]) in unfinished:
            return "an unfinished chapter of the series has its chapter key"
        return None

    return why


def retire(ctx: workflow.Context, series_id: int, manga_id: int) -> list[str]:
    """Remove the manga from Suwayomi's library, then delete its link to the series (SPEC "Source review", step 7).

    Refused while the manga has a chapter queued, a CBZ in its download folder (any source folder's folder of its
    title when its source is not installed), or a chapter an unfinished chapter of the series holds or expects; and
    for a manga Suwayomi no longer has. Prints first the series' published chapter keys no other linked manga lists.
    Out of the library first: a library manga with no link would be discovered as a new series.
    """
    reviewed(ctx, series_id)
    others = [
        other
        for (other,) in ctx.conn.execute(
            "SELECT manga_id FROM suwayomi_manga WHERE series_id = %s AND manga_id <> %s", (series_id, manga_id)
        ).fetchall()
    ]
    found, line = _check_retire(ctx, series_id, manga_id, others)
    return [line, _apply_retire(ctx, series_id, found)]


def _check_retire(
    ctx: workflow.Context, series_id: int, manga_id: int, others: Sequence[int]
) -> tuple[suwayomi_replies.Manga, str]:
    """Return the manga retire takes out and its line of the published keys none of others lists; changes nothing.

    others: the manga ids counted as linked to the series once the manga is retired. Refused (exit 2) as retire
    refuses it; the series is checked by the caller.
    """
    linked(ctx.conn, series_id, manga_id)
    found = ctx.suwayomi.manga(manga_id)
    if found is None:
        msg = f"Suwayomi has no manga {manga_id}: there is nothing to take out of its library"
        raise workflow.Refused(msg)
    listed = ctx.suwayomi.chapters(manga_id)
    _refuse_busy(ctx, series_id, found, listed)
    covered: set[validation.ChapterKey] = set()
    for other in others:
        covered |= chapter_keys(ctx.suwayomi.chapters(other))
    rows = published(ctx.conn, series_id)
    uncovered = [r for r in rows if validation.chapter_key(r["identity"]) not in covered]
    keys = ", ".join(key_text(r["identity"]) for r in uncovered) or "none"
    return found, f"published keys no other linked manga lists: {keys}"


def _apply_retire(ctx: workflow.Context, series_id: int, found: suwayomi_replies.Manga) -> str:
    """Take the checked manga out of Suwayomi's library, then delete its link; return its line."""
    manga_id = found["id"]
    ctx.suwayomi.set_in_library(manga_id, in_library=False)
    with db.transaction(ctx.conn):
        ctx.conn.execute("DELETE FROM suwayomi_manga WHERE manga_id = %s", (manga_id,))
    return f"manga {manga_id} {found['title']} out of Suwayomi's library and unlinked from series {series_id}"


def migrate(ctx: workflow.Context, series_id: int, manga_id: int, retire_ids: Sequence[int]) -> list[str]:
    """Retire each retire_ids manga, switch to the manga, queue its missing chapters (SPEC "Source review", step 9).

    Every check runs before anything changes: the series, the manga (its chapters read: a source that cannot answer
    is refused), retire_ids (none twice, not the manga), each retire's checks, and the download folder (no library
    manga but the manga and those retired has it). Then the retires, the switch (its link checked again), the fill.
    """
    twice = sorted({i for i in retire_ids if retire_ids.count(i) > 1})
    if twice:
        msg = f"--retire {', '.join(map(str, twice))} named twice"
        raise workflow.Refused(msg)
    if manga_id in retire_ids:
        msg = f"manga {manga_id} is the manga migrated to: it cannot be a --retire too"
        raise workflow.Refused(msg)
    found, source = _check_switch(ctx, series_id, manga_id)
    try:
        listed = chapters(ctx, found)
    except suwayomi.SourceUnavailableError as e:
        msg = f"manga {manga_id} ({found['title']}): its source {source['displayName']} cannot answer: "
        raise workflow.Refused(msg + str(e).splitlines()[0]) from e
    linked_after = [
        other
        for (other,) in ctx.conn.execute(
            "SELECT manga_id FROM suwayomi_manga WHERE series_id = %s ORDER BY manga_id", (series_id,)
        ).fetchall()
        if other not in retire_ids and other != manga_id
    ]
    retiring = [_check_retire(ctx, series_id, old, [*linked_after, manga_id]) for old in retire_ids]
    folder = suwayomi.download_folders(source, found["title"])
    clash = [
        m
        for m, _ in discovery.by_folder(workflow.suwayomi_library(ctx)).get(folder, [])
        if m["id"] != manga_id and m["id"] not in retire_ids
    ]
    if clash:
        others = ", ".join(f"{m['id']} {m['title']}" for m in clash)
        msg = (
            f"library manga {others} has the download folder of manga {manga_id}: discovery takes no download from a"
            " folder 2 library manga map to; --retire it"
        )
        raise workflow.Refused(msg)
    out: list[str] = []
    for old, line in retiring:
        out += [line, _apply_retire(ctx, series_id, old)]
    out += _apply_switch(ctx, series_id, found)
    queue, skipped = fill(ctx.conn, series_id, listed)
    if queue:
        ctx.suwayomi.enqueue([c["id"] for c in queue])
        ctx.suwayomi.start_downloader()
    out.append(f"passed {len(queue)} chapters to Suwayomi's queue{_chapter_range(queue)}")
    out += [f"not queued: {c['name']}: {why}" for c, why in skipped]
    return out


def fill(
    conn: db.Connection, series_id: int, listed: Sequence[suwayomi_replies.Chapter]
) -> tuple[list[suwayomi_replies.Chapter], list[tuple[suwayomi_replies.Chapter, str]]]:
    """Return (the listed chapters the series is missing, those not queued with why): SPEC "Source review", step 9.

    1 per key, preferring the manga's dominant scanlator (redownload.preferred_by_key), ordered by each key's first
    appearance in the source's order; reads the database only. Missing: its key held by no published file, unfinished
    chapter or handled chapter (refresh.held_keys), its season and side label a published file's, and, while a later
    season is published, not above the highest published number of its season and side label (none: no top), and no
    part of a part run N.1 … N.k (parts.listed_runs) of a chapter N the series holds.
    """
    held = refresh.held_keys(conn, series_id)
    has = frozenset(held)  # the series' own: a chapter this fill queues holds no part run
    keyed = [(chapter, refresh.key(chapter)) for chapter in listed]
    preferred = redownload.preferred_by_key(listed)
    part_runs = parts.listed_runs(key for _, key in keyed)
    runs: set[tuple[str | None, str | None]] = set()
    tops: dict[tuple[str | None, str | None], float] = {}  # (season, side label): its highest published number
    for (identity,) in conn.execute("SELECT identity FROM published_file WHERE series_id = %s", (series_id,)):
        season, side, found = validation.chapter_key(identity)
        runs.add((season, side))
        if found is not None:
            tops[season, side] = max(tops.get((season, side), float(found)), float(found))
    latest = max((_season(season) for season, _ in runs), default=0.0)
    queue: list[suwayomi_replies.Chapter] = []
    skipped: list[tuple[suwayomi_replies.Chapter, str]] = []
    for chapter, key in keyed:
        season, side, found = key
        if found is None:
            skipped.append((chapter, "no number"))
        elif key in held:
            continue
        elif (whole := part_runs.get(key)) is not None and whole in has:
            skipped.append((chapter, f"a part of chapter {whole[2]}, which the series has"))
        elif (season, side) not in runs:
            skipped.append((chapter, "a season or side label no published file has"))
        elif _season(season) < latest and ((season, side) not in tops or float(found) > tops[season, side]):
            skipped.append((chapter, "above its run's highest published number while a later season is published"))
        else:
            held.add(key)
            queue.append(preferred[key])
    return queue, skipped


def _season(season: str | None) -> float:
    return float(season or 0)


def _refuse_busy(
    ctx: workflow.Context, series_id: int, found: suwayomi_replies.Manga, listed: Sequence[suwayomi_replies.Chapter]
) -> None:
    """Refuse (exit 2) while the manga has a chapter queued, a CBZ downloaded, or a chapter a chapter holds."""
    manga_id = found["id"]
    queued = [e for e in ctx.suwayomi.download_queue()["queue"] if e["chapter"]["mangaId"] == manga_id]
    if queued:
        msg = f"manga {manga_id} has {len(queued)} chapters in Suwayomi's download queue"
        raise workflow.Refused(msg)
    for folder in _download_folders(ctx.cfg, found):
        files = [p for p in _listed(folder) if p.suffix.lower() == ".cbz"]
        if files:
            msg = f"manga {manga_id} has {len(files)} CBZ files in its download folder {folder}"
            raise workflow.Refused(msg)
    ids = [c["id"] for c in listed]
    held = ctx.conn.execute(
        """SELECT id FROM chapter WHERE series_id = %(series)s AND status <> 'done'
            AND (suwayomi_chapter_id = ANY(%(ids)s)
            OR (redownload::jsonb ->> 'chosen')::bigint = ANY(%(ids)s)
            OR (redownload::jsonb #>> '{expected,chapter_id}')::bigint = ANY(%(ids)s)
            OR (redownload::jsonb #>> '{expected,manga_id}')::bigint = %(manga)s) ORDER BY id""",
        {"series": series_id, "ids": ids, "manga": manga_id},
    ).fetchall()
    if held:
        msg = (
            f"manga {manga_id} has chapters unfinished chapters hold or expect (chapter "
            f"{', '.join(str(r['id']) for r in held)})"
        )
        raise workflow.Refused(msg)


def _download_folders(cfg: config.Config, found: suwayomi_replies.Manga) -> list[Path]:
    """Return the folders a manga's downloads may lie in: its own, or with no source installed, every source's.

    A source's folder is named by the installed source's display name; with none, the folder of its title under every
    source folder is checked, which may be another source's manga of the same title (conservative).
    """
    mangas = config.abs_path(cfg["paths"]["downloads"]) / suwayomi.MANGAS_FOLDER
    if found["source"] is not None:
        source_folder, manga_folder = suwayomi.download_folders(found["source"], found["title"])
        return [mangas / source_folder / manga_folder]
    title = suwayomi.manga_folder(found["title"])
    return sorted(d / title for d in _listed(mangas) if d.is_dir())


def _listed(folder: Path) -> list[Path]:
    """Return a folder's entries; none when it does not exist.

    A dropped SMB share raises (errors.dropped_share), never reads as an empty folder: retire must not take a manga
    out of the library on a folder it could not see.
    """
    try:
        return sorted(folder.iterdir())
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        return []
