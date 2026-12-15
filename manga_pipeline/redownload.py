"""Re-downloading a bad download (SPEC "Bad downloads"): its state, the next source, removal and the wait check.

The chapter's re-download state, picking the next source and matching the chapter on it, removing a rejected copy, and
the suwayomi_download wait check. The validate stage drives it; only `intake` calls it (it reaches Suwayomi).

State (chapter.redownload, JSON): {defect, original: {source, manga_id, chapter_id}, rejected: [{source, chapter_id,
digest}], tried: [source display name], same_source_done, expected: target | null, chosen: chapter id | null,
remove: [{path, chapter_id, dequeue}]}; a target is {source, manga_id, chapter_id, path, enqueued_at}.
"""

import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Literal

from rapidfuzz import fuzz

from manga_pipeline import config, db, errors, names, retention, validation, workflow
from manga_pipeline.clients import suwayomi
from manga_pipeline.db import sql
from manga_pipeline.metadata import merge
from manga_pipeline.replies import suwayomi as suwayomi_replies

log = logging.getLogger(__name__)
EXACT_TITLE_MIN = 90  # fuzzy ratio a lone near-title hit needs
TITLE_MARGIN = 10  # every other hit at least this far below it
NEIGHBOURS = 10  # chapters within this many numbers of ours check that 2 sources number alike
MIN_NEIGHBOURS = 3
AGREE_SHARE = 0.90
NEIGHBOUR_TITLE_MIN = 80
MAX_SEARCH_NAMES = 4  # cap source searches per fallback source to avoid scraper query explosion
_TITLE_LANGS = ("en", "ja-ro", "ko-ro", "zh-ro")


def load(chapter: db.Row) -> workflow.RedownloadState | None:
    """Return the chapter's re-download state (chapter.redownload, parsed), or None when it has none."""
    return None if chapter["redownload"] is None else workflow.read_redownload(chapter["redownload"])


def save(ctx: workflow.Context, chapter: db.Row, state: workflow.Redownload) -> None:
    """Write the state in its own transaction, so each step lands before the next call to Suwayomi."""
    with db.transaction(ctx.conn):
        save_in(ctx, chapter, state)


def save_in(ctx: workflow.Context, chapter: db.Row, state: workflow.Redownload | None, **columns: object) -> None:
    """Write the state (None clears it) and other chapter columns inside the caller's transaction.

    Runs while this part holds the chapter's claim; raises when a person changed the row meanwhile.
    """
    db.require_transaction(ctx.conn, "save_in")
    sets = sql.SQL("").join(sql.SQL(", {} = %s").format(sql.Identifier(name)) for name in columns)
    changed = ctx.conn.execute(
        sql.SQL(
            "UPDATE chapter SET redownload = %s{sets} WHERE id = %s AND claimed_by = %s AND claim_count = %s"
            " AND status = 'claimed'"
        ).format(sets=sets),
        (
            None if state is None else json.dumps(state),
            *columns.values(),
            chapter["id"],
            ctx.owner,
            chapter["claim_count"],
        ),
    ).rowcount
    if not changed:
        msg = f"chapter {chapter['id']} changed while {ctx.part} re-downloaded it"
        raise RuntimeError(msg)


def _original_manga_id(ctx: workflow.Context, chapter: db.Row) -> int | None:
    """Resolve the original manga_id when target() returned None (chapter deleted or source uninstalled)."""
    cid = chapter["suwayomi_chapter_id"]
    if cid is not None:
        row = ctx.suwayomi.chapter(cid)
        if row is not None:
            return row["mangaId"]
    source_name = chapter["source"]
    if not source_name:
        return None
    linked = ctx.conn.execute(
        "SELECT manga_id FROM suwayomi_manga WHERE series_id = %s ORDER BY manga_id", (chapter["series_id"],)
    ).fetchall()
    matches: list[int] = []
    for (mid,) in linked:
        manga = ctx.suwayomi.manga(mid)
        if manga is not None and manga["source"] is not None and manga["source"]["displayName"] == source_name:
            matches.append(mid)
    return matches[0] if len(matches) == 1 else None


def new_state(ctx: workflow.Context, chapter: db.Row, chosen: int | None) -> workflow.Redownload:
    """Return the state of a chapter rejected for the first time (chosen: the replacement a person chose, or None).

    A hand-placed chapter (no Suwayomi chapter) has no original source.
    """
    found = None if chapter["suwayomi_chapter_id"] is None else target(ctx, chapter["suwayomi_chapter_id"])
    manga_id = _original_manga_id(ctx, chapter) if found is None else found["manga_id"]
    original: workflow.Original = {
        # by Suwayomi's display name, which sources.ranking uses (chapter.source may hold a source id)
        "source": chapter["source"] if found is None else found["source"],
        "manga_id": manga_id,
        "chapter_id": chapter["suwayomi_chapter_id"],
    }
    return {
        "defect": None,
        "original": original,
        "rejected": [],
        "tried": [],
        "same_source_done": False,
        "expected": None,
        "chosen": chosen,
        "remove": [],
    }


def remove(ctx: workflow.Context, chapter: db.Row, state: workflow.Redownload) -> None:
    """Remove the copies the state lists. Safe to run again.

    Each comes off the queue when queued, its file goes the retention way, then Suwayomi's downloaded mark when it has
    a Suwayomi chapter (a file already gone is no error to Suwayomi).
    """
    for item in state["remove"]:
        workflow.holds_claim(ctx, chapter)  # before each removal: it cannot be undone
        chapter_id = item["chapter_id"]  # None: a hand-placed copy, which Suwayomi knows nothing of
        if chapter_id is not None and item["dequeue"]:
            ctx.suwayomi.dequeue([chapter_id])
        retention.put(ctx.cfg, config.to_local(ctx.cfg, item["path"]))
        if chapter_id is not None:
            ctx.suwayomi.delete_downloaded([chapter_id])
    if state["remove"]:
        state["remove"] = []
        save(ctx, chapter, state)


def target(ctx: workflow.Context, chapter_id: int) -> workflow.Target | None:
    """Return {source, manga_id, chapter_id, path, url} of a Suwayomi chapter of any manga.

    None when Suwayomi has no such chapter or no source for it.
    """
    row = ctx.suwayomi.chapter(chapter_id)
    if row is None:
        return None
    manga = ctx.suwayomi.manga(row["mangaId"])
    if not manga or manga["source"] is None:
        return None
    source_folder, manga_folder = suwayomi.download_folders(manga["source"], manga["title"])
    path = (
        config.abs_path(ctx.cfg["paths"]["downloads"])
        / suwayomi.MANGAS_FOLDER
        / source_folder
        / manga_folder
        / suwayomi.chapter_file(row["scanlator"], row["name"])
    )
    return {
        "source": manga["source"]["displayName"],
        "manga_id": manga["id"],
        "chapter_id": chapter_id,
        "path": config.to_stored(ctx.cfg, path),
        "url": row["realUrl"] or None,  # the chapter's page at its source (SPEC "Metadata", ComicInfo)
    }


def pick(
    ctx: workflow.Context, chapter: db.Row, series: db.Row, state: workflow.Redownload
) -> workflow.Target | workflow.SameSource | workflow.Failed | workflow.NeedsHuman:
    """Pick the next download to queue: the original chapter once, then the best-ranked matching source.

    After the original chapter, the best-ranked installed source not tried that matches the chapter. Records each
    source tried as it goes. Returns a target, or an outcome when none is left: Failed when every remaining source could
    not answer, else NeedsHuman. A hand-placed chapter has no original chapter; its numbering is checked against the
    series' reference manga, found again on every pick.
    """
    original = state["original"]
    original_id = original["chapter_id"]
    hand_placed = original_id is None
    down: list[str] = []
    if (
        not state["same_source_done"]
        and original_id is not None
        and (found_same := _try_same_source(ctx, chapter, state, original_id, down))
    ):
        return found_same
    known, ours = _reference(ctx, series, original)
    if not ours:
        if down:  # the original source could not answer: tried again by a later run
            return workflow.Failed(f"the original source could not answer: {'; '.join(down)}")
        return workflow.NeedsHuman("the series has no Suwayomi manga to check numbering against; no source tried")
    candidates = _candidate_sources(ctx, state, original)
    if candidates:
        for name, source_id in candidates:
            try:
                found = _match(ctx, chapter, known, ours, source_id)
            except suwayomi.SourceUnavailableError as e:
                down.append(f"{name} ({str(e).splitlines()[0]})")  # Suwayomi appends the source's Java stack trace
                continue
            if found and not held_elsewhere(ctx, chapter, found):
                return found
            state["tried"].append(name)
            save(ctx, chapter, state)
    first = original["source"] or ("the hand-placed file" if hand_placed else "the original source")
    tried = ", ".join(dict.fromkeys([first, *state["tried"]]))
    if down:
        return workflow.Failed(f"every remaining source could not answer: {'; '.join(down)} (tried: {tried})")
    return workflow.NeedsHuman(
        f"no source left to re-download from (tried: {tried})"  # status adds the commands that settle it
    )


def _reference(
    ctx: workflow.Context, series: db.Row, original: workflow.Original
) -> tuple[list[str], list[tuple[str, float | None]]]:
    """Return (known names, numbering reference) from the original manga, else from the series' reference manga.

    A hand-placed chapter (no original chapter) takes the reference manga's alone.
    """
    hand_placed = original["chapter_id"] is None
    reference = reference_manga(ctx, series["id"]) if hand_placed else original["manga_id"]
    known, ours = _reference_inputs(ctx, series, reference)
    if not ours and not hand_placed:
        alt = reference_manga(ctx, series["id"])
        if alt is not None and alt != reference:
            known, ours = _reference_inputs(ctx, series, alt)
    return known, ours


def held_elsewhere(ctx: workflow.Context, chapter: db.Row, found: workflow.Target) -> bool:
    """Whether another open chapter holds the target's Suwayomi chapter or file: its download, not this one's."""
    return (
        ctx.conn.execute(
            """SELECT 1 FROM chapter WHERE id != %(id)s AND status != 'done' AND (
                suwayomi_chapter_id = %(chapter)s
                OR download_path = %(path)s
                OR redownload::jsonb #>> '{expected,path}' = %(path)s
                OR (redownload::jsonb #>> '{expected,chapter_id}')::bigint = %(chapter)s
                OR (redownload::jsonb ->> 'chosen')::bigint = %(chapter)s
                OR EXISTS (
                    SELECT 1 FROM jsonb_array_elements(coalesce(redownload::jsonb -> 'remove', '[]'::jsonb)) elem
                    WHERE elem ->> 'path' = %(path)s OR (elem ->> 'chapter_id')::bigint = %(chapter)s
                )
            )""",
            {"id": chapter["id"], "chapter": found["chapter_id"], "path": found["path"]},
        ).fetchone()
        is not None
    )


def reference_manga(ctx: workflow.Context, series_id: int) -> int | None:
    """Return the Suwayomi manga linked to the series that a hand-placed chapter's numbering is checked against.

    Of those Suwayomi still holds with an installed source, the best ranked by sources.ranking, then the lowest id;
    else None.
    """
    ranking = ctx.cfg["sources"]["ranking"]
    best: tuple[int, int] | None = None
    rows = ctx.conn.execute("SELECT manga_id FROM suwayomi_manga WHERE series_id = %s ORDER BY manga_id", (series_id,))
    for (manga_id,) in rows.fetchall():
        manga = ctx.suwayomi.manga(manga_id)
        if manga is None or manga["source"] is None:
            continue
        name = manga["source"]["displayName"]
        rank = ranking.index(name) if name in ranking else len(ranking)
        if best is None or rank < best[0]:
            best = (rank, manga_id)
    return None if best is None else best[1]


def _candidate_sources(
    ctx: workflow.Context, state: workflow.Redownload, original: workflow.Original
) -> list[tuple[str, str]]:
    installed = {s["displayName"]: s["id"] for s in ctx.suwayomi.sources()}
    return [
        (name, installed[name])
        for name in ctx.cfg["sources"]["ranking"]
        if name not in state["tried"] and name != original["source"] and name in installed
    ]


def _try_same_source(
    ctx: workflow.Context, chapter: db.Row, state: workflow.Redownload, original_id: int, down: list[str]
) -> workflow.SameSource | None:
    """Try the original Suwayomi chapter once (refreshing its manga if its id disappeared); return target or None."""
    original = state["original"]
    found = target(ctx, original_id)
    unavailable = False
    if found is None and original["manga_id"] is not None:
        try:
            found = _refresh_same_source(ctx, chapter, original["manga_id"])
        except suwayomi.SourceUnavailableError as e:
            unavailable = True
            source_name = original["source"] or "the original source"
            down.append(f"{source_name} ({str(e).splitlines()[0]})")
    if found and not held_elsewhere(ctx, chapter, found):
        return {**found, "same_source": True}  # enqueue records it as done, with the expected download
    if not unavailable:
        state["same_source_done"] = True
        save(ctx, chapter, state)
    return None


def _refresh_same_source(ctx: workflow.Context, chapter: db.Row, manga_id: int) -> workflow.Target | None:
    """Refresh the original manga's chapter list once when the original chapter id disappeared.

    Skips when the manga or its source is no longer installed. Propagates SourceUnavailableError so pick() keeps
    same_source retryable and records the source as down. Matches by chapter key, preferring the original scanlator
    on multi-scanlator ties else the manga's dominant scanlator, and refuses multiple rows under 1 scanlator.
    """
    manga = ctx.suwayomi.manga(manga_id)
    if manga is None or manga["source"] is None:
        return None
    fetched = ctx.suwayomi_cache.fetched_chapters
    if manga_id not in fetched:
        fetched[manga_id] = ctx.suwayomi.fetch_manga_and_chapters(manga_id)["chapters"]
    row = _pick_by_key(chapter["identity"], _parse_rows(fetched[manga_id]))
    return None if row is None else target(ctx, row["id"])


def _fetched_titles(ctx: workflow.Context, series_id: int) -> list[str]:
    """Return English, romaji, and associated titles from stored fetched metadata records for fallback search."""
    records = merge.stored_records(ctx.conn, series_id)
    primary: list[str | None] = []
    extra: list[str | None] = []
    if mb := records["mangabaka"]:
        primary.extend([mb.get("title"), mb.get("romanized_title")])
        secondary = mb.get("secondary_titles") or {}
        primary.extend(item.get("title") for lang in _TITLE_LANGS for item in (secondary.get(lang) or ()))
        extra.extend(item.get("title") for item in (secondary.get("unknown") or ()))
    if al := records["anilist"]:
        al_title = al.get("title") or {}
        primary.extend([al_title.get("english"), al_title.get("romaji")])
        extra.extend(al.get("synonyms") or ())
    if md := records["mangadex"]:
        attr = md.get("attributes") or {}
        md_title = attr.get("title") or {}
        primary.extend(md_title.get(lang) for lang in _TITLE_LANGS)
        for alt in attr.get("altTitles") or ():
            primary.extend(alt.get(lang) for lang in _TITLE_LANGS)
    if mu := records["mangaupdates"]:
        primary.append(mu.get("title"))
        extra.extend(a.get("title") for a in (mu.get("associated") or ()))
    return [t for t in (*primary, *extra) if t]


def _is_latin(text: str) -> bool:
    """Return whether text contains ASCII Latin letters (prioritized for English scraper queries)."""
    return any(ch.isascii() and ch.isalpha() for ch in text)


def _reference_inputs(
    ctx: workflow.Context, series: db.Row, reference: int | None
) -> tuple[list[str], list[tuple[str, float | None]]]:
    ref_manga = ctx.suwayomi.manga(reference) if reference else None
    known = known_names(ctx, series, [None if ref_manga is None else ref_manga["title"]])
    ours = [numbering(row) for row in ctx.suwayomi.chapters(reference)] if reference else []
    return known, ours


def known_names(ctx: workflow.Context, series: db.Row, titles: Sequence[str | None]) -> list[str]:
    """Return the names a series is searched by, 1 per names.key, Latin-script ones first (SPEC "Bad downloads").

    In order: its name, alternative and localized names, titles, its ComicInfo Series, its stored records' titles, its
    original name.
    """
    names_given: list[str | None] = [
        series["name"],
        series["alt_name"],
        series["localized_name"],
        *titles,
        series["comicinfo_series"],
        *_fetched_titles(ctx, series["id"]),
        series["original_name"],
    ]
    latin: list[str] = []
    other: list[str] = []
    seen: set[str] = set()
    for name in names_given:
        if not name:
            continue
        k = names.key(name)
        if k and k not in seen:
            seen.add(k)
            (latin if _is_latin(name) else other).append(name)
    return [*latin, *other]


def _pick_from_hit(
    ctx: workflow.Context,
    chapter: db.Row,
    ours: Sequence[tuple[str, float | None]],
    hit: suwayomi_replies.Manga,
) -> suwayomi_replies.Chapter | None:
    if hit.get("inLibrary") and hit.get("status") == "COMPLETED":  # Suwayomi's stored list, never a fetch's
        return pick_chapter(chapter["identity"], chapter["number"], ours, ctx.suwayomi.chapters(hit["id"]))
    fetched = ctx.suwayomi_cache.fetched_chapters
    if hit["id"] not in fetched:
        fetched[hit["id"]] = ctx.suwayomi.fetch_manga_and_chapters(hit["id"])["chapters"]
    return pick_chapter(chapter["identity"], chapter["number"], ours, fetched[hit["id"]])


def _match(
    ctx: workflow.Context,
    chapter: db.Row,
    known: Sequence[str],
    ours: Sequence[tuple[str, float | None]],
    source_id: str,
) -> workflow.Target | None:
    """Return the target on another source matching the chapter (SPEC "Bad downloads"), or None.

    ours is the reference manga's chapter numbering (empty when there is no reference manga).
    """
    hits: dict[int, suwayomi_replies.Manga] = {}
    searches = ctx.suwayomi_cache.searches
    for query in known[:MAX_SEARCH_NAMES]:
        key = (source_id, query)
        if key not in searches:
            searches[key] = ctx.suwayomi.search_source(source_id, query)
        for hit in searches[key]:
            hits[hit["id"]] = hit
    hit_list = list(hits.values())
    found = pick_manga(hit_list, known)
    if found is not None:
        row = _pick_from_hit(ctx, chapter, ours, found)
        return None if row is None else target(ctx, row["id"])
    exact = exact_hits(hit_list, known)
    if len(exact) <= 1:
        return None
    matched: list[suwayomi_replies.Chapter] = []
    for candidate in exact:
        row = _pick_from_hit(ctx, chapter, ours, candidate)
        if row is not None:
            matched.append(row)
    return target(ctx, matched[0]["id"]) if len(matched) == 1 else None


def exact_hits(hits: Sequence[suwayomi_replies.Manga], known: Sequence[str]) -> list[suwayomi_replies.Manga]:
    """Return the search hits whose title equals a known name by names.key, in their order."""
    keys = {k for n in known if (k := names.key(n))}
    return [h for h in hits if names.key(h["title"]) in keys]


def pick_manga(hits: Sequence[suwayomi_replies.Manga], known: Sequence[str]) -> suwayomi_replies.Manga | None:
    """Return the 1 search hit that is the series, or None.

    It is the only one whose title equals a known name by names.key, else the only one at a fuzzy ratio of
    EXACT_TITLE_MIN or more with every other hit TITLE_MARGIN below it.
    """
    keys = {k for n in known if (k := names.key(n))}
    if not keys:
        return None
    exact = exact_hits(hits, known)
    if exact:
        return exact[0] if len(exact) == 1 else None
    scored = sorted(((max(fuzz.ratio(names.key(h["title"]), k) for k in keys), h["id"], h) for h in hits), reverse=True)
    if not scored or scored[0][0] < EXACT_TITLE_MIN:
        return None
    if len(scored) > 1 and scored[1][0] > scored[0][0] - TITLE_MARGIN:
        return None
    return scored[0][2]


def numbering(row: suwayomi_replies.Chapter) -> tuple[str, float | None]:
    """(names.identity JSON, number as float or None) of a Suwayomi chapter row, parsed as its download file's stem."""
    item = names.parse(suwayomi.chapter_file(row["scanlator"], row["name"])[: -len(".cbz")])
    return names.identity(item), (None if item.number is None else float(item.number))


type _ParsedRow = tuple[suwayomi_replies.Chapter, validation.ChapterKey, str | None, str, str]


def _scanlator_key(row: suwayomi_replies.Chapter) -> str:
    """Normalised scanlator key from Suwayomi's structured scanlator field (never the chapter title)."""
    return names.key(row["scanlator"] or "")


def _parse_rows(rows: Sequence[suwayomi_replies.Chapter]) -> list[_ParsedRow]:
    """Parse each Suwayomi chapter row once into (row, (season, side, number), title, scanlator_key, parsed_scan)."""
    out: list[_ParsedRow] = []
    for row in rows:
        parsed_scan, season, side, number, title = names.read_identity(numbering(row)[0])
        out.append((row, (season, side, number), title, _scanlator_key(row), parsed_scan or ""))
    return out


def _scanlator_rank(parsed: Sequence[_ParsedRow]) -> Callable[[str], tuple[int, int]]:
    """Return a manga-wide rank key per scanlator: (distinct numbered keys covered, -earliest numbered row index)."""
    keys_by_scan: dict[str, set[validation.ChapterKey]] = {}
    first_seen: dict[str, int] = {}
    for idx, (_, key, _, scan_key, _) in enumerate(parsed):
        if key[2] is None:
            continue
        first_seen.setdefault(scan_key, idx)
        keys_by_scan.setdefault(scan_key, set()).add(key)
    fallback = len(parsed)
    return lambda s: (len(keys_by_scan.get(s, ())), -first_seen.get(s, fallback))


def _pick_by_key(identity: str, parsed: Sequence[_ParsedRow]) -> suwayomi_replies.Chapter | None:
    """Return the 1 row whose chapter key is identity's, resolving multi-scanlator ties deterministically.

    Prefers an exact non-empty scanlator match; otherwise, for a numbered key, picks the manga's dominant scanlator
    (most distinct numbered chapter keys listed, then earliest first numbered appearance in source order). Refuses
    multiple rows under 1 scanlator (exact match or winning scanlator) and multi-row unnumbered ties.
    """
    our_scan, season, side, number, _ = names.read_identity(identity)
    key: validation.ChapterKey = (season, side, number)
    found = [(row, scan_key, parsed_scan) for row, rkey, _, scan_key, parsed_scan in parsed if rkey == key]
    if len(found) <= 1:
        return found[0][0] if found else None
    if our_scan:
        same = [row for row, sk, _ in found if sk == our_scan]
        if same:
            return same[0] if len(same) == 1 else None
        # Colon/replaced-char prefixes before "Chapter N" fold into identity[0] (e.g. "Fan Group" + "Arc 1: Chapter 12")
        by_parsed = [(row, sk) for row, sk, pscan in found if sk and pscan == our_scan]
        if len(by_parsed) == 1 and sum(1 for _, sk, _ in found if sk == by_parsed[0][1]) == 1:
            return by_parsed[0][0]
    if number is None:
        return None
    rank = _scanlator_rank(parsed)
    winner = max({sk for _, sk, _ in found}, key=rank)
    chosen = [row for row, sk, _ in found if sk == winner]
    return chosen[0] if len(chosen) == 1 else None


def preferred_by_key(
    rows: Sequence[suwayomi_replies.Chapter],
) -> dict[validation.ChapterKey, suwayomi_replies.Chapter]:
    """Return the preferred upload per numbered chapter key on a manga (SPEC "Source review", migrate).

    Uses the same manga-wide dominant-scanlator ranking as pick_chapter, breaking remaining ties by first row in
    `rows` order.
    """
    parsed = _parse_rows(rows)
    rank = _scanlator_rank(parsed)
    by_key: dict[validation.ChapterKey, list[tuple[suwayomi_replies.Chapter, str]]] = {}
    for row, key, _, scan_key, _ in parsed:
        if key[2] is not None:
            by_key.setdefault(key, []).append((row, scan_key))
    out: dict[validation.ChapterKey, suwayomi_replies.Chapter] = {}
    for key, entries in by_key.items():
        winner = max({sk for _, sk in entries}, key=rank)
        out[key] = next(row for row, sk in entries if sk == winner)
    return out


def pick_chapter(
    identity: str,
    number: float,
    ours: Sequence[tuple[str, float | None]],
    other: Sequence[suwayomi_replies.Chapter],
) -> suwayomi_replies.Chapter | None:
    """Return the row of `other` (the other source's chapters) that is our chapter; None when not confident.

    identity is the chapter's names.identity JSON, number its number. The row is checked against `ours`, the numbering
    reference: (names.identity JSON, number or None) of each chapter it must agree with (the original source's
    chapters, numbering; or a series' published files).
    """
    parsed = _parse_rows(other)
    mine = _pick_by_key(identity, parsed)
    if mine is None:
        return None
    _, season, side, num, _ = names.read_identity(identity)
    key: validation.ChapterKey = (season, side, num)
    by_key: dict[validation.ChapterKey, list[str | None]] = {}
    for _, rkey, title, _, _ in parsed:
        by_key.setdefault(rkey, []).append(title)
    neighbours: dict[validation.ChapterKey, list[str | None]] = {}
    for their_identity, n in ours:
        _, tseason, tside, tnum, ttitle = names.read_identity(their_identity)
        nkey: validation.ChapterKey = (tseason, tside, tnum)
        same_run = nkey[:2] == key[:2] and nkey != key  # same season and side label, not ours
        if n is not None and same_run and abs(n - number) <= NEIGHBOURS:
            neighbours.setdefault(nkey, []).append(ttitle)
    if len(neighbours) < MIN_NEIGHBOURS:
        return None
    agree = sum(_agrees(titles, by_key.get(nkey, ())) for nkey, titles in neighbours.items())
    return mine if agree >= AGREE_SHARE * len(neighbours) else None


def _agrees(our_titles: Sequence[str | None], their_titles: Sequence[str | None]) -> bool:
    """Return whether a neighbour chapter is listed on the other source under its key.

    Its title must be like theirs where both sides have at least 1 non-empty title.
    """
    if not their_titles:
        return False
    our_titled = [t for t in our_titles if t]
    their_titled = [t for t in their_titles if t]
    if not our_titled or not their_titled:
        return True
    return any(fuzz.ratio(o, t) >= NEIGHBOUR_TITLE_MIN for o in our_titled for t in their_titled)


def enqueue(
    ctx: workflow.Context,
    chapter: db.Row,
    state: workflow.Redownload,
    found: workflow.Target | workflow.SameSource | workflow.Chosen,
) -> None:
    """Queue the target, start the downloader and record it as expected."""
    if "same_source" in found:
        state["same_source_done"] = True
    if "chosen" in found:
        state["chosen"] = None
    # Recorded first: a download Suwayomi starts is never untracked. An interruption before the queue call leaves an
    # expected download that is neither queued nor downloaded ("lost"), which validate queues again.
    expected: workflow.Expected = {
        "source": found["source"],
        "manga_id": found["manga_id"],
        "chapter_id": found["chapter_id"],
        "path": found["path"],
        "url": found["url"],
        "enqueued_at": db.now(ctx.conn),
    }
    state["expected"] = expected
    save(ctx, chapter, state)
    queue(ctx, expected)


def queue(ctx: workflow.Context, found: workflow.Expected) -> None:
    """Queue a target and start the downloader (Suwayomi skips a chapter already queued)."""
    ctx.suwayomi.enqueue([found["chapter_id"]])
    ctx.suwayomi.start_downloader()


def download_state(
    ctx: workflow.Context, expected: workflow.Expected
) -> Literal["complete", "waiting", "lost", "failed"]:
    """Return the expected download's state: "complete", "waiting", "lost" or "failed".

    "complete" (flagged, file present), "waiting" (queued or downloading), "lost" (neither queued nor downloaded) or
    "failed" (in error, gone from Suwayomi, flagged without its file, or not complete after the timeout).
    """
    row = ctx.suwayomi.chapter(expected["chapter_id"])
    if row is None:
        return "failed"
    if row["isDownloaded"]:
        return "complete" if errors.exists(config.to_local(ctx.cfg, expected["path"])) else "failed"
    queued_at = datetime.fromisoformat(expected["enqueued_at"])
    if datetime.fromisoformat(db.now(ctx.conn)) - queued_at > timedelta(
        hours=ctx.cfg["sources"]["download_timeout_hours"]
    ):
        return "failed"
    for entry in ctx.suwayomi.download_queue()["queue"]:
        if entry["chapter"]["id"] == expected["chapter_id"]:
            return "failed" if entry["state"] == "ERROR" else "waiting"
    return "lost"


def wait_over(ctx: workflow.Context, chapter: db.Row) -> bool:
    """Return whether the suwayomi_download wait ends.

    It ends when the expected download is complete or failed, or none is expected (no state, or only a person's
    choice).
    """
    state = load(chapter)
    if state is None or "original" not in state:
        return True
    expected = state["expected"]
    return expected is None or download_state(ctx, expected) != "waiting"
