"""A series' fields from its stored records (SPEC "Metadata").

What goes to Kavita through its API and into every `ComicInfo.xml` written. `fields` is pure: the same records, ids
and rules give the same fields; `stored` reads them from the database.

From the old metadata tool's build_metadata (summary order, links, status), with the fields it never wrote (decision
D7.11): status from MangaBaka (else AniList, else MangaDex), age rating from MangaBaka (else MangaDex contentRating),
language from MangaDex, writers and pencillers from AniList's staff.
"""

import dataclasses
import html.parser
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict, override

from markdown_it import MarkdownIt

from manga_pipeline import db, names
from manga_pipeline.clients.kavita_match import normalize
from manga_pipeline.metadata import ids, search, tags
from manga_pipeline.metadata.records import SOURCE_RECORDS, STORED, SeriesRecords
from manga_pipeline.replies.sources import (
    AniListMedia,
    AniListStaffEdge,
    MangaBakaSeries,
    MangaDexAttributes,
    MangaDexManga,
    MangaUpdatesSeries,
)

# Publication status -> Kavita's publication status (0 Ongoing, 1 Hiatus, 2 Completed, 3 Cancelled; Ended is never set)
KAVITA_STATUS = {"releasing": 0, "upcoming": 0, "hiatus": 1, "completed": 2, "cancelled": 3}
AL_STATUS = {"RELEASING": 0, "NOT_YET_RELEASED": 0, "HIATUS": 1, "FINISHED": 2, "CANCELLED": 3}
MD_STATUS = {"ongoing": 0, "hiatus": 1, "completed": 2, "cancelled": 3}
# MangaBaka / MangaDex content rating -> (ComicInfo AgeRating, Kavita's age rating value)
AGE_RATING = {
    "safe": ("Everyone", 3),
    "suggestive": ("Teen", 8),
    "erotica": ("Mature 17+", 10),
    "pornographic": ("Adults Only 18+", 13),
}
WRITER_ROLES = {"Story", "Story & Art"}  # AniList staff roles, exactly
PENCILLER_ROLES = {"Art", "Story & Art"}
DUPLICATE_TAG = "Duplicate"
DUPLICATE_SOURCES = ("mangaupdates", "mangadex", "anilist")
_DIGITS = re.compile(r"\d+")


class DuplicateEntry(TypedDict):
    """What find_duplicates reads of 1 Kavita-held series: its id, library, name and agreed source ids."""

    series_id: int
    library_id: int
    name: str
    ids: Mapping[str, str]


def find_duplicates(entries: Sequence[DuplicateEntry], exempt: Collection[int] = ()) -> set[int]:
    """Return the series ids in a same-library duplicate group (SPEC "Metadata", A8).

    2 non-exempt series in the same library are duplicates when they share an agreed MangaUpdates, MangaDex or AniList
    id, or have the same non-empty normalized name after stripping up to 2 trailing bracketed suffixes. Series whose
    names hold different number sets ("Part 1" vs "Part 2") are treated as parts, not duplicates.
    """
    active = [e for e in entries if e["series_id"] not in exempt]
    by_id = {e["series_id"]: e for e in active}
    keys: dict[tuple[int, str, str], list[int]] = {}
    for e in active:
        sid, lib = e["series_id"], e["library_id"]
        for site in DUPLICATE_SOURCES:
            value = e["ids"].get(site)
            if value:
                keys.setdefault((lib, site, value), []).append(sid)
        stripped = search.TRAILING_BRACKETS.sub("", search.TRAILING_BRACKETS.sub("", e["name"]))
        norm = normalize(stripped)
        if norm:
            keys.setdefault((lib, "name", norm), []).append(sid)

    duplicates: set[int] = set()
    for sids in keys.values():
        for i, a in enumerate(sids):
            na = set(_DIGITS.findall(names.RATING.sub("", by_id[a]["name"])))
            for b in sids[i + 1 :]:
                nb = set(_DIGITS.findall(names.RATING.sub("", by_id[b]["name"])))
                if na and nb and na != nb:
                    continue
                duplicates.add(a)
                duplicates.add(b)
    return duplicates


@dataclass(frozen=True)
class SeriesFields:
    """A series' fields, as `fields` builds them: what Kavita's API and every `ComicInfo.xml` written receive."""

    summary: str | None
    genres: tuple[str, ...]
    tags: tuple[str, ...]
    status: int | None  # Kavita publication status
    age_rating: str | None  # ComicInfo AgeRating
    age_rating_kavita: int | None
    language: str | None  # ISO code
    writers: tuple[str, ...]
    pencillers: tuple[str, ...]
    links: tuple[str, ...]  # series page URLs, 1 per source
    # {"aniListId", "malId", "mangaBakaId"}: ints, None when unknown; aniListId 0 when the AniList id has no record
    kavita_ids: dict[str, int | None]


def with_duplicate(series_fields: SeriesFields, *, duplicate: bool) -> SeriesFields:
    """Return series_fields with DUPLICATE_TAG appended to tags when duplicate is True (and not already present)."""
    if not duplicate or any(normalize(t) == normalize(DUPLICATE_TAG) for t in series_fields.tags):
        return series_fields
    return dataclasses.replace(series_fields, tags=(*series_fields.tags, DUPLICATE_TAG))


def fields(records: SeriesRecords, agreed: Mapping[str, str], rules: tags.Rules) -> SeriesFields:
    """Return the series' fields from its records and agreed ids ({source: id})."""
    mb, mu = records["mangabaka"], records["mangaupdates"]
    md, al = records["mangadex"], records["anilist"]
    md_attr = (md or {}).get("attributes") or {}
    genres, tag_list = tags.compute(records, rules)
    rating = _age_rating(mb, md_attr)
    staff = [(e.get("role") or "", ((e.get("node") or {}).get("name") or {}).get("full")) for e in _edges(al)]
    return SeriesFields(
        summary=_summary(al, md_attr, mb, mu),
        genres=tuple(genres),
        tags=tuple(tag_list),
        status=_status(mb, al, md_attr),
        age_rating=rating[0] if rating else None,
        age_rating_kavita=rating[1] if rating else None,
        language=md_attr.get("originalLanguage") or None,
        writers=tuple(dict.fromkeys(name for role, name in staff if role in WRITER_ROLES and name)),
        pencillers=tuple(dict.fromkeys(name for role, name in staff if role in PENCILLER_ROLES and name)),
        links=tuple(_links(agreed, mb, mu, md, al)),
        kavita_ids={
            "aniListId": _int(agreed.get("anilist")) if al else (0 if agreed.get("anilist") else None),
            "malId": _int(agreed.get("myanimelist")),
            "mangaBakaId": _int(agreed.get("mangabaka")) if mb else None,
        },
    )


RECORD_SOURCES = [STORED[k][0] for k in SOURCE_RECORDS]
RECORD_KINDS = [STORED[k][1] for k in SOURCE_RECORDS]


def stored_records(conn: db.Connection, series_id: int) -> SeriesRecords:
    """Return the series' stored records (None for a source without one)."""
    return records_of(
        conn.execute(
            """SELECT source, kind, payload FROM fetched WHERE series_id = %s
                AND (source, kind) IN (SELECT * FROM unnest(%s::text[], %s::text[]))""",
            (series_id, RECORD_SOURCES, RECORD_KINDS),
        )
    )


def records_of(rows: Iterable[db.Row]) -> SeriesRecords:
    """Return a series' records from its `fetched` rows (source, kind, payload; None for a source without one)."""
    payloads = {(r["source"], r["kind"]): r["payload"] for r in rows}
    return {
        "mangabaka": payloads.get(STORED["mangabaka"]),
        "mangaupdates": payloads.get(STORED["mangaupdates"]),
        "mangadex": payloads.get(STORED["mangadex"]),
        "anilist": payloads.get(STORED["anilist"]),
    }


def stored(conn: db.Connection, series_id: int, rules: tags.Rules) -> SeriesFields:
    """Return the series' fields from its stored records and agreed ids."""
    records = stored_records(conn, series_id)
    known = conn.execute(
        "SELECT source, origin, source_id FROM series_source_id WHERE series_id = %s", (series_id,)
    ).fetchall()
    agreed, _ = ids.resolve([tuple(r) for r in known])
    return fields(records, agreed, rules)


def _status(mb: MangaBakaSeries | None, al: AniListMedia | None, md_attr: MangaDexAttributes) -> int | None:
    """Return Kavita publication status: MangaBaka, else AniList, else MangaDex."""
    for found in (
        KAVITA_STATUS.get(((mb or {}).get("status") or "").lower()),
        AL_STATUS.get(((al or {}).get("status") or "").upper()),
        MD_STATUS.get((md_attr.get("status") or "").lower()),
    ):
        if found is not None:
            return found
    return None


def _age_rating(mb: MangaBakaSeries | None, md_attr: MangaDexAttributes) -> tuple[str, int] | None:
    """Return (ComicInfo AgeRating, Kavita age rating): MangaBaka content_rating, else MangaDex contentRating."""
    return AGE_RATING.get(((mb or {}).get("content_rating") or "").lower()) or AGE_RATING.get(
        (md_attr.get("contentRating") or "").lower()
    )


def _edges(al: AniListMedia | None) -> list[AniListStaffEdge]:
    return ((al or {}).get("staff") or {}).get("edges") or []


def _summary(
    al: AniListMedia | None, md_attr: MangaDexAttributes, mb: MangaBakaSeries | None, mu: MangaUpdatesSeries | None
) -> str | None:
    """Return the first non-empty summary of its sources, in order.

    AniList (HTML), MangaDex English (Markdown), MangaBaka (Markdown and HTML), MangaUpdates (HTML).
    """
    found = [
        html_text((al or {}).get("description")),
        markdown_text((md_attr.get("description") or {}).get("en")),
        markdown_text((mb or {}).get("description")),
        html_text((mu or {}).get("description")),
    ]
    return next((text for text in found if text), None)


def _links(
    agreed: Mapping[str, str],
    mb: MangaBakaSeries | None,
    mu: MangaUpdatesSeries | None,
    md: MangaDexManga | None,
    al: AniListMedia | None,
) -> list[str]:
    """1 page per source whose record was found (a record a check dropped as a novel's gives none)."""
    found: list[str] = []
    if al and agreed.get("anilist"):
        found.append(f"https://anilist.co/manga/{agreed['anilist']}")
    if mu and agreed.get("mangaupdates"):
        found.append(f"https://www.mangaupdates.com/series/{ids.to_base36(int(agreed['mangaupdates']))}")
    if md and agreed.get("mangadex"):
        found.append(f"https://mangadex.org/title/{agreed['mangadex']}")
    if mb and (mb.get("canonical_url") or agreed.get("mangabaka")):
        found.append(mb.get("canonical_url") or f"https://mangabaka.org/{agreed['mangabaka']}")
    if agreed.get("myanimelist"):
        found.append(f"https://myanimelist.net/manga/{agreed['myanimelist']}")
    return found


def _int(value: str | None) -> int | None:
    return int(value) if value is not None else None


# --- text


class _Text(html.parser.HTMLParser):
    """An HTML fragment's text: a line break for <br>, <p> and </p>, every other tag dropped, entities decoded."""

    BREAKS = frozenset({"br", "p"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.BREAKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "p":
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def html_text(text: str | None) -> str | None:
    """Return the plain text of an HTML summary.

    Paragraphs kept (at most 1 blank line between), a trailing "(Source: ...)" note dropped.
    """
    if not text:
        return None
    parser = _Text()
    parser.feed(text)
    parser.close()
    lines = [line.strip() for line in "".join(parser.parts).splitlines()]
    while lines and (not lines[-1] or (lines[-1].lower().startswith("(source:") and lines[-1].endswith(")"))):
        lines.pop()
    return _paragraphs(lines)


def markdown_text(text: str | None) -> str | None:
    """Return the plain text of a Markdown summary, cut at its first horizontal rule.

    MangaDex appends links and credits under one. Links keep their text, emphasis marks go.
    """
    if not text:
        return None
    md = MarkdownIt("commonmark")
    tokens = md.parse(text)
    cut = next((i for i, token in enumerate(tokens) if token.type == "hr"), len(tokens))
    return html_text(md.renderer.render(tokens[:cut], md.options, {}))


def _paragraphs(lines: list[str]) -> str | None:
    out: list[str] = []
    blank = False
    for line in lines:
        if line:
            if blank and out:
                out.append("")
            out.append(line)
            blank = False
        else:
            blank = True
    return "\n".join(out) or None
