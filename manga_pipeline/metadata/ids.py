"""A series' source ids (SPEC "Source ids"): read from each origin's data, in 1 form per source, judged for agreement.

Pure: the caller fetches and stores.

Forms: AniList, MyAnimeList and MangaBaka ids are decimal text; a MangaUpdates id is the decimal of the number its
base-36 text spells (an all-digit MangaUpdates link is a retired legacy id and is ignored); a MangaDex id is its
lower-case UUID.
"""

import re
import urllib.parse
import uuid
from collections.abc import Iterable
from typing import Literal

from manga_pipeline.replies.kavita import Series, SeriesMetadata
from manga_pipeline.replies.sources import (
    AniListMedia,
    MangaBakaLinks,
    MangaBakaSeries,
    MangaDexAttributes,
    MangaDexLinks,
    MangaDexManga,
)
from manga_pipeline.replies.suwayomi import Manga

SOURCES = ("anilist", "mangaupdates", "mangadex", "mangabaka", "myanimelist")
TRACKER_ANILIST = 2  # Suwayomi's tracker ids
TRACKER_MANGAUPDATES = 7
KAVITA_ID_FIELDS = {"aniListId": "anilist", "malId": "myanimelist", "mangaBakaId": "mangabaka"}
UUID_TEXT_LEN = 36  # a UUID's 32 hex digits and 4 hyphens
KIND_ID_PARTS = 2  # a link path's /<kind>/<id>
# Sites whose series page is /<kind>/<id>: {host: (kind, source)}
KIND_ID_SITES = {
    "anilist.co": ("manga", "anilist"),
    "myanimelist.net": ("manga", "myanimelist"),
    "mangadex.org": ("title", "mangadex"),
}
# Series page links in free text (a Suwayomi description), the id captured: {source: pattern}
DESCRIPTION_LINKS = (
    ("anilist", re.compile(r"anilist\.co/manga/(\d+)", re.IGNORECASE)),
    ("mangaupdates", re.compile(r"mangaupdates\.com/series/([0-9a-z]+)", re.IGNORECASE)),
    ("mangaupdates", re.compile(r"mangaupdates\.com/series\.html(?:\?|%3F)id=([0-9a-z]+)", re.IGNORECASE)),
    (
        "mangadex",
        re.compile(
            r"mangadex\.org/title/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", re.IGNORECASE
        ),
    ),
)
NONE = "none"  # a human value: the source has no entry for the series (`series set-id --none`); never an id's form
type Pair = tuple[str, str]  # (source, id in its form)
type Known = tuple[str, str, str]  # (source, origin, id) of 1 series


def form(source: str, value: str | int | None) -> str | None:
    """Return the id in its source's form, or None when value is not one (ValueError for an unknown source)."""
    text = str(value).strip().lower() if value is not None else ""
    if source not in SOURCES:
        msg = f"unknown source {source!r}: one of {', '.join(SOURCES)}"
        raise ValueError(msg)
    if not text:
        return None
    if source == "mangadex":
        try:
            return str(uuid.UUID(text)) if len(text) == UUID_TEXT_LEN else None
        except ValueError:
            return None
    if source == "mangaupdates" and not text.isdigit():
        return str(int(text, 36)) if text.isascii() and text.isalnum() else None
    return str(int(text)) if text.isascii() and text.isdigit() and int(text) > 0 else None


DIGITS36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def to_base36(number: int, width: int = 0) -> str:
    """Return non-negative integer number in lowercase base 36, left-padded with '0' to width."""
    if number < 0:
        msg = f"base-36 id must be non-negative: {number}"
        raise ValueError(msg)
    out = ""
    while number:
        number, rest = divmod(number, 36)
        out = DIGITS36[rest] + out
    return (out or "0").zfill(width)


def mangaupdates_link(text: str) -> str | None:
    """Return a MangaUpdates id from a link's base-36 text; None for an all-digit (legacy) one."""
    return None if text.isdigit() else form("mangaupdates", text)


def link_id(url: str) -> Pair | None:
    """(source, id) for a series page URL of a known site, else None."""
    parts = urllib.parse.urlsplit(url.strip())
    host = (parts.hostname or "").removeprefix("www.")
    path = [p for p in parts.path.split("/") if p]
    if host in KIND_ID_SITES:
        kind, source = KIND_ID_SITES[host]
        return _pair(source, path[1]) if len(path) >= KIND_ID_PARTS and path[0] == kind else None
    if host == "mangaupdates.com":
        return _mangaupdates_page(path, parts.query)
    if host in ("mangabaka.org", "mangabaka.dev"):
        # /<id>[/<slug>] or /<type>/<id>[/<slug>]: the first all-digit part of the first 2
        return next((_pair("mangabaka", p) for p in path[:2] if p.isascii() and p.isdigit()), None)
    return None


def _mangaupdates_page(path: list[str], query: str) -> Pair | None:
    """(mangaupdates, id) of a MangaUpdates series page: /series/<base-36 id>[/<slug>] or series.html?id=<id>."""
    if path[:1] == ["series"] and len(path) >= KIND_ID_PARTS:
        text = path[1]
    elif path[:1] == ["series.html"]:
        text = (urllib.parse.parse_qs(query).get("id") or [""])[0]
    else:
        return None
    found = mangaupdates_link(text)
    return ("mangaupdates", found) if found else None


def _pair(source: str, value: str | int | None) -> Pair | None:
    found = form(source, value)
    return (source, found) if found else None


def description_ids(text: str | None) -> list[Pair]:
    """Return the AniList, MangaUpdates and MangaDex ids that series pages linked in free text name, in text order.

    The old metadata tool's link forms: scheme and `www.` optional, the id captured up to the first character outside
    its form, so Markdown or HTML around a link is no part of it. A match of a URL substring in free text, not a parse
    of the text.
    """
    found: list[tuple[int, Pair]] = []
    for source, pattern in DESCRIPTION_LINKS:
        for match in pattern.finditer(text or ""):
            value = mangaupdates_link(match[1]) if source == "mangaupdates" else form(source, match[1])
            if value:
                found.append((match.start(), (source, value)))
    return [pair for _, pair in sorted(found)]


def suwayomi_ids(manga: Manga) -> list[Pair]:
    """Return the ids of a Suwayomi manga.

    Its AniList and MangaUpdates tracker records, and the MangaDex id of a MangaDex source's manga URL
    ("/title/<uuid>").
    """
    found: list[Pair | None] = []
    for record in manga["trackRecords"]["nodes"]:
        source = {TRACKER_ANILIST: "anilist", TRACKER_MANGAUPDATES: "mangaupdates"}.get(record["trackerId"])
        if source and record.get("remoteId"):
            found.append(_pair(source, str(record["remoteId"])))
    if "mangadex" in ((manga.get("source") or {}).get("name") or "").lower():
        path = [p for p in urllib.parse.urlsplit(manga.get("url") or "").path.split("/") if p]
        if len(path) >= KIND_ID_PARTS and path[0] in ("title", "manga"):
            found.append(_pair("mangadex", path[1]))
    return [pair for pair in found if pair]


def kavita_ids(series: Series, metadata: SeriesMetadata) -> list[Pair]:
    """Ids of a Kavita series: its id fields (series DTO) and its web links (series metadata)."""
    found = [_pair(source, series.get(field)) for field, source in KAVITA_ID_FIELDS.items()]
    found += [link_id(url) for url in (metadata.get("webLinks") or "").split(",") if url.strip()]
    return [pair for pair in found if pair]


def mangabaka_ids(record: MangaBakaSeries) -> list[Pair]:
    """Return a MangaBaka record's own id and its cross-links (AniList, MangaUpdates, MyAnimeList)."""
    links: MangaBakaLinks = record.get("source") or {}

    def linked(key: Literal["anilist", "manga_updates", "my_anime_list"]) -> int | str | None:
        link = links.get(key)
        return link.get("id") if link else None

    mu = linked("manga_updates")
    found: list[Pair | None] = [
        _pair("mangabaka", record.get("id")),
        _pair("anilist", linked("anilist")),
        _pair("myanimelist", linked("my_anime_list")),
        ("mangaupdates", mu_id) if mu and (mu_id := mangaupdates_link(str(mu))) else None,
    ]
    return [pair for pair in found if pair]


def mangadex_ids(record: MangaDexManga) -> list[Pair]:
    """Return a MangaDex record's own id and its cross-links (`links.al`, `links.mu`, `links.mal`)."""
    attributes: MangaDexAttributes = record.get("attributes") or {}
    links: MangaDexLinks = attributes.get("links") or {}
    mu = links.get("mu")
    found: list[Pair | None] = [
        _pair("mangadex", record.get("id")),
        _pair("anilist", links.get("al")),
        _pair("myanimelist", links.get("mal")),
        ("mangaupdates", mu_id) if mu and (mu_id := mangaupdates_link(str(mu))) else None,
    ]
    return [pair for pair in found if pair]


def anilist_ids(media: AniListMedia) -> list[Pair]:
    """Return an AniList record's own id and its MyAnimeList id (`idMal`)."""
    found = [_pair("anilist", media.get("id")), _pair("myanimelist", media.get("idMal"))]
    return [pair for pair in found if pair]


def counted(rows: Iterable[Known]) -> dict[str, set[str]]:
    """Return the values that count per source of 1 series: its `human` values if any, else every origin's.

    The 1 owner of "a human value wins" (SPEC "Source ids").
    """
    human: dict[str, set[str]] = {}
    every: dict[str, set[str]] = {}
    for source, origin, value in rows:
        every.setdefault(source, set()).add(value)
        if origin == "human":
            human.setdefault(source, set()).add(value)
    return {source: human.get(source, values) for source, values in every.items()}


def resolve(rows: Iterable[Known]) -> tuple[dict[str, str], str | None]:
    """Resolve 1 series' ids into the agreed id per source.

    rows: (source, origin, id) of 1 series. Returns ({source: id}, problem): the agreed id per source, and None, or
    the disagreement as text. A `human` id is the source's id whatever the other origins hold (counted); a declined
    source has no id and no problem.
    """
    rows = list(dict.fromkeys(rows))
    by_source: dict[str, list[tuple[str, str]]] = {}
    for source, origin, value in rows:
        by_source.setdefault(source, []).append((origin, value))
    agreed: dict[str, str] = {}
    problems: list[str] = []
    for source, values in sorted(counted(rows).items()):
        held = by_source[source]
        if values == {NONE}:
            continue
        if len(values) == 1:
            agreed[source] = next(iter(values))
        else:
            shown = ", ".join(f"{value} ({origin})" for origin, value in sorted(held, key=lambda h: (h[1], h[0])))
            problems.append(f"{source} ids disagree: {shown}")
    return agreed, "; ".join(problems) or None


def declined(rows: Iterable[Known]) -> set[str]:
    """Return the sources a person said have no entry for the series: the only value that counts is NONE."""
    return {source for source, values in counted(rows).items() if values == {NONE}}
