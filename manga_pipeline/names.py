"""Chapter names (SPEC "Bad downloads", "Publishing"): the name parser, a chapter's identity, a published file's name.

The parser is the bulk converter's optimizer/structure.py name part, copied (its series-level structure pass is not);
the published name, title and volume text are its optimizer/naming.py rules, copied.

A chapter name is free text written by scanlators, not a structured format: the patterns below are the heuristics the
bulk converter settled on over its library.
"""

import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import PurePosixPath
from typing import overload

MAIN, SIDE, NON_CHAPTER, UNNUMBERED = "main", "side", "non-chapter", "unnumbered"

# Labels that precede a chapter number. Order matters: longer labels first.
SIDE_LABELS = [
    "special episode",
    "bonus episode",
    "bonus chapter",
    "side story",
    "after story",
    "extra episode",
    "special chapter",
    "spin-off",
    "spin off",
    "epilogue",
    "special",
    "bonus",
    "extra",
    "omake",
    "side",
]
MAIN_LABELS = ["chapter", "chap", "episode", "ch", "ep", "rem", "prologue", "story", "day", "page", "#"]
# labels that only count with a number after them ("Day 1", "# 10"); "Story of a Knight" is a title
NUMBER_ONLY_LABELS = {"story", "day", "page", "#"}
_LABEL = "|".join(re.escape(label).replace(r"\ ", r"\s+") for label in SIDE_LABELS + MAIN_LABELS)
# "Chapter 45-1" / "Episode 15-2" / "Chapter 172-5": hyphen part = decimal part (ComicInfo Number says 45.1)
_NUM = r"[0-9]+(?:\.[0-9]+)?(?:-[0-9]+(?![0-9.]))?"
NAME_RE = re.compile(
    rf"^(?:vol(?:ume)?\.?\s*(?P<vol>[0-9]+(?:\.[0-9]+)?)\s*[,.]?\s*)?(?P<label>{_LABEL})(?![a-z])\.?\s*#?\s*(?P<num>{_NUM})?"
    rf"(?P<rest>.*)$",
    re.IGNORECASE,
)
VOLUME_ONLY = re.compile(
    r"^vol(?:ume)?\.?\s*(?P<vol>[0-9]+(?:\.[0-9]+)?)(?P<rest>(?:\s*[-_:].*)?)$", re.IGNORECASE
)  # "Volume 1"
CI_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")  # ComicInfo Number
NUM_DOT = re.compile(r"^(?P<num>[0-9]+(?:\.[0-9]+)?)\.\s+(?P<rest>\S.*)$")  # "64. Title"
_SEASON_BRACKETED = r"\[\s*season\s*([0-9]+)\s*\]|\(\s*s(?:eason)?\s*([0-9]+)\s*\)"
# leading season tags: "S1 - Chapter 1", "S1 Episode 29", "(S2) Episode 100", "[Season 2] Chapter 2"; a "_" before
# the space is Suwayomi's ":" ("Season 2_ Chapter 3")
SEASON_TAG = re.compile(
    rf"^\s*(?:{_SEASON_BRACKETED}|s([0-9]+)(?:\s*[-_])?(?=\s)|season\s*([0-9]+)\s*[-:_]?(?=\s))\s*",
    re.IGNORECASE,
)
# bracketed or explicitly delimited leading season tag on an unnumbered title ("S2 - Interlude", "[Season 2] Interlude",
# "(S2) Interlude"), strict subset of SEASON_TAG so bare prose like "Season 1 Finale" stays untagged
DELIMITED_SEASON_TAG = re.compile(
    rf"^\s*(?:{_SEASON_BRACKETED}|s([0-9]+)\s*[-_](?=\s)|season\s*([0-9]+)\s*[-:_](?=\s))\s*",
    re.IGNORECASE,
)
LEAD_TAG = re.compile(r"^\s*[\[({〖【][^\])}〗】]*[\])}〗】]\s*")
TITLE_SEP = re.compile(r"^\s*(?:[-_:]+\s*)+|\s*[-_:]+\s*$")
BRACKETS = re.compile(r"[\[({〖【][^\])}〗】]*[\])}〗】]")
# "[Side Story] Chapter 1" style tags mark side stories even under a "Ch." label: the tag is the side label itself
# (optionally numbered). "[Epilogue End]" is an end marker on a main chapter, not a side tag.
SIDE_MARKER = re.compile(
    r"^\s*[\[({〖【]\s*(?P<side>"
    + "|".join(re.escape(label).replace(r"\ ", r"\s+") for label in SIDE_LABELS)
    + r")(?:\s*[0-9]+(?:\.[0-9]+)?)?\s*[\])}〗】]",
    re.IGNORECASE,
)
# rated editions: "[R15]" (censored), "[R19]", "[R19 version]", "[🔞]" (uncensored)
RATING = re.compile(r"[\[(]\s*(?:R-?(?P<age>[0-9]{2})\+?(?:\s*version)?|(?P<adult>🔞))\s*[\])]", re.IGNORECASE)
END_MARKER = re.compile(r"[\[({〖【][^\])}〗】]*\b(?:end|finale)\b[^\])}〗】]*[\])}〗】]", re.IGNORECASE)
# a bare chapter label ("Chapter 18", "Ep. 3"): as a whole title it only repeats the number (naming, episodes)
BARE_LABEL = re.compile(r"(?:chapter|ch\.?|episode|ep\.?)\s*[0-9]+(?:\.[0-9]+)?", re.IGNORECASE)
MONTHS = {
    m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)
}
ADULT_AGE = 18  # a rating tag from this age up is uncensored
DATE_STEPS = (0.5, 0.25, 0.1, 0.05, 0.01)  # decimal slots tried for an unnumbered chapter placed by date (R8)
PLACED_NOTE = "unnumbered download placed "  # prefix of R8 placement note on chapter.notes
# A name body's match (_match): its season tag, the other leading tags, the shape matched and the match.
type NameMatch = tuple[str | None, str, str, re.Match[str]]


@dataclass
class Item:
    """A chapter file and its parse: group, volume, label, number, kind, title, season."""

    file: str
    group: str = ""
    volume: str | None = None
    label: str = ""
    number: str | None = None
    kind: str = MAIN
    title: str = ""
    season: str | None = None  # leading season tag ("S1 - ", "(S2) ", "[Season 2] "), kept off the title

    @property
    def num(self) -> float | None:
        """Return the chapter number as a float, or None when the item has none."""
        return float(self.number) if self.number is not None else None

    @property
    def key(self) -> tuple[int, str] | None:
        """Return the chapter number's number_key: its parts, so 3.1 and 3.10 stay apart; None without a number."""
        return number_key(self.number)


def number_key(number: str | float | None) -> tuple[int, str] | None:
    """Chapter number as parts, so 3.1 and 3.10 stay apart: "3.10" -> (3, "10"), "3" / "3.0" -> (3, "")."""
    if number is None:
        return None
    return _number_parts(number)


def _number_parts(number: str | float) -> tuple[int, str]:
    """number_key of a number that is not None."""
    base, _, frac = str(number).strip().partition(".")
    return int(base), frac if frac.strip("0") else ""


def two_readings(number: str | float | None) -> str | None:
    """Return why a chapter number has no single reading, or None.

    It has none when its decimal part ends in 0 without being all zeros ("26.10": 26.1, or part 10 of chapter 26).
    fmt_num, a file name and Kavita read such a number as the shorter decimal, so a download numbered so is held for a
    person (SPEC "Bad downloads").
    """
    if number is None:
        return None
    whole, part = _number_parts(number)
    if not part.endswith("0"):
        return None
    return (
        f"number {whole}.{part} has no single reading: {whole}.{part.rstrip('0')}, or part {int(part)} of chapter "
        f"{whole}"
    )


@overload
def fmt_num(n: None) -> None: ...
@overload
def fmt_num(n: float | str | Decimal) -> str: ...
def fmt_num(n: float | str | Decimal | None) -> str | None:
    """Chapter / volume number as text, every digit kept: 1.0 / "01" -> "1", 17.5 -> "17.5"; None -> None."""
    if n is None:
        return None
    return format(Decimal(str(n)).normalize(), "f")  # str(float): the shortest exact repr


def _peel(body: str) -> tuple[str | None, str, str]:
    """Leading season tags and other bracket tags before the label: (season, tags text, rest)."""
    season, tags = None, ""
    while True:
        m = SEASON_TAG.match(body)
        if m and season is None:
            season, body = next(g for g in m.groups() if g), body[m.end() :]
            continue
        m = LEAD_TAG.match(body)
        if m:
            tags, body = tags + m.group(0), body[m.end() :]
            continue
        return season, tags.strip(), body


def _phrase(text: str) -> str:
    """Return a matched label or side tag lower-cased, its words separated by 1 space whatever white space they had."""
    return re.sub(r"\s+", " ", text.lower())


def _match(body: str) -> NameMatch | None:
    """Return (season, tags, kind of match, regex match) for a name body, or None.

    A label without a number counts only for labels that stand alone ("Epilogue", "Prologue", "Special Episode: Ivy").
    """
    season, tags, rest = _peel(body.strip())
    for shape, rx in (("label", NAME_RE), ("volume", VOLUME_ONLY), ("numdot", NUM_DOT)):
        m = rx.match(rest)
        if not m:
            continue
        if shape == "label" and m.group("num") is None and _phrase(m.group("label")) in NUMBER_ONLY_LABELS:
            continue
        return season, tags, shape, m
    return None


def _numbered(body: str) -> bool:
    hit = _match(body)
    return bool(hit) and hit[2] != "volume" and (hit[3].group("num") is not None)


def split_group(stem: str) -> tuple[str, str]:
    """Split a chapter file's stem into its scanlator group ("" for none) and the rest.

    'Easy Going Scans_Vol.1 Ch.1' -> ('Easy Going Scans', 'Vol.1 Ch.1');
    '_dumbcat__Chapter 45' -> ('_dumbcat_', ...).
    """
    if _numbered(stem):
        return "", stem
    for k, ch in enumerate(stem):
        if ch == "_" and _numbered(stem[k + 1 :]):
            return stem[:k], stem[k + 1 :]
    m = re.match(rf"^(?P<group>.+?)_(?=(?:vol(?:ume)?\.?\s*[0-9]|(?:{_LABEL})(?![a-z])))", stem, re.IGNORECASE)
    if m and not _match(stem):
        return m.group("group"), stem[m.end() :]
    m = re.match(r"^(?P<group>[^_]+)_(?P<rest>.+)$", stem)
    if m and not _match(stem) and not DELIMITED_SEASON_TAG.match(stem):
        return m.group("group"), m.group("rest")
    return "", stem


def clean_title(rest: str) -> str:
    """Return rest with its leading and trailing separators ("-", "_", ":") and spaces removed."""
    return TITLE_SEP.sub("", rest).strip()


def _hyphen_part(num: str | None) -> str | None:
    """'45-1' -> '45.1' (hyphen part = decimal part); other numbers unchanged."""
    return num.replace("-", ".", 1) if num and "-" in num else num


def parse_name(stem: str, ci: Mapping[str, str] | None = None, non_chapter_names: Iterable[str] = ()) -> Item:
    """Classify one chapter file from its filename stem; ComicInfo Number numbers it when the filename has none."""
    group, body = split_group(stem)
    item = Item(file=stem, group=group.strip("_ ") or (ci or {}).get("Translator", ""))
    hit = _match(body)
    if hit:
        _read_shape(item, stem, hit)
    else:
        unmatched = body.lstrip("_").lstrip()
        m = DELIMITED_SEASON_TAG.match(unmatched)
        if m and (title := clean_title(unmatched[m.end() :])):
            item.season = next(g for g in m.groups() if g)
            item.title = title
        else:
            item.title = clean_title(body)
    _number_from_comicinfo(item, (ci or {}).get("Number") or "")
    item.kind = _kind(item, [item.title] if hit else [item.title, body], non_chapter_names)
    return item


def _read_shape(item: Item, stem: str, hit: NameMatch) -> None:
    """Fill item from its name's shape match (_match): season, label, volume, number and title.

    A prologue without a number is chapter 0; a hyphen part is the decimal part, and a decimal with a hyphen part
    ("045.5-1") has no single reading, so no number.
    """
    season, tags, shape, m = hit
    item.season = season
    if shape == "label":
        label = _phrase(m.group("label"))
        item.label, item.volume, item.number = label, m.group("vol"), _hyphen_part(m.group("num"))
    elif shape == "volume":
        item.label, item.volume = "volume", m.group("vol")
    else:
        item.number = m.group("num")
    # other leading tags stay with the title ("[Side Story] Chapter 1" -> "[Side Story]")
    item.title = " ".join(x for x in (tags, clean_title(m.group("rest"))) if x)
    if item.label == "prologue" and item.number is None:
        item.number = "0"
    if m.groupdict().get("num") and "-" in m.group("num"):
        if item.number is None:
            msg = f"{stem!r}: the num group set no number"
            raise ValueError(msg)
        if not CI_NUMBER.fullmatch(item.number):  # "045.5-1": a decimal with a hyphen part
            item.number = None


def _number_from_comicinfo(item: Item, ci_num: str) -> None:
    """Set the number of an item its file name left unnumbered from ComicInfo Number (ci_num, "" when absent)."""
    if item.number is None and CI_NUMBER.fullmatch(ci_num):  # not "", "-1" (Tachiyomi's unknown number), "1e3", "nan"
        item.number = ci_num


def _kind(item: Item, texts: list[str], non_chapter_names: Iterable[str]) -> str:
    """Return an item's kind.

    A non-chapter when one of texts (its title, and an unmatched name's whole body) is a non-chapter name, else
    unnumbered without a number, else a side story by its label or side tag, else main.
    """
    names = {normalize_title(n) for n in non_chapter_names}
    if any(normalize_title(t) in names for t in texts):
        return NON_CHAPTER
    if item.number is None:
        return UNNUMBERED
    return SIDE if item.label in SIDE_LABELS or SIDE_MARKER.match(item.title) else MAIN


def side_label(item: Item) -> str:
    """Return the side-story series an item belongs to: its own label, or the side tag's ("[Side Story] Chapter 1")."""
    m = None if item.label in SIDE_LABELS else SIDE_MARKER.match(item.title)
    label = item.label if m is None else _phrase(m.group("side"))
    return label.replace("spin off", "spin-off") if label in SIDE_LABELS else ""


def rating(title: str | None) -> str | None:
    """'uncensored' for [R19]/[R18]/[🔞], 'censored' for [R15]/[R12], None when untagged."""
    ages = [99 if m.group("adult") else int(m.group("age")) for m in RATING.finditer(title or "")]
    return None if not ages else ("uncensored" if max(ages) >= ADULT_AGE else "censored")


def normalize_title(t: str | None) -> str:
    """Lowercase words for comparison; bracketed markers ([END], [FIXED]) dropped, rating tags kept as tokens."""
    t = RATING.sub(lambda m: " rated_" + ("adult" if m.group("adult") else "r" + m.group("age")) + " ", t or "")
    t = BRACKETS.sub(" ", t).lower().replace("\u2019", "'")  # right single quotation mark
    return re.sub(r"[^a-z0-9'_]+", " ", t).strip()


DATE_PARTS = (("Year", 1, 9999), ("Month", 1, 12), ("Day", 1, 31))


def ci_date_parts(ci: Mapping[str, str | int] | None) -> tuple[dict[str, int | None], list[tuple[str, str]]]:
    """Read ComicInfo Year / Month / Day each on its own.

    Returns ({part: int or None}, [(part, value)] of the values present but unusable). A part is an ASCII integer in
    range (DATE_PARTS); Month may be a name ("Mar", "March"); never clamped.
    """
    parts: dict[str, int | None] = {}
    bad: list[tuple[str, str]] = []
    for name, lo, hi in DATE_PARTS:
        raw = str((ci or {}).get(name) or "").strip()
        v = None
        if raw:
            if raw.isascii() and raw.isdigit():
                v = int(raw)
            elif name == "Month":
                v = MONTHS.get(raw[:3].lower())
            if v is None or not lo <= v <= hi:
                bad.append((name, raw))
                v = None
        parts[name] = v
    return parts, bad


def _date_slot(lo: float | None, hi: float | None, used: set[float], *, open_end: bool) -> float | None:
    """Return a free chapter number after lo and before hi (None = unbounded), or None if no decimal fits."""
    if lo is None and hi is None:
        lo, open_end = 0.0, True
    if open_end:
        n = int(lo or 0) + 1
        while float(n) in used:
            n += 1
        return float(n)
    cands = (
        [round(lo + s, 2) for s in DATE_STEPS] if lo is not None else [round((hi or 0.0) - s, 2) for s in DATE_STEPS]
    )
    for c in cands:
        if (hi is None or c < hi) and (lo is None or c > lo) and c >= 0 and c not in used:
            return c
    return None


def place_by_date(existing: Sequence[tuple[float, str | None]], date: str) -> str | None:
    """Return a free chapter number for an unnumbered story chapter by its ComicInfo ISO date (SPEC "Validation", R8).

    existing: [(chapter number, ISO date or None)] of the series' main chapters. Placed at the next integer after the
    last chapter when dated after every dated chapter; else after the last chapter dated on or before `date`,
    before the first dated chapter when older than all, or at the next integer after the last chapter when no decimal
    slot is free. Returns None when `existing` has no dated chapters.
    """
    order = sorted(existing, key=lambda pair: pair[0])
    dated = [k for k, (_, d) in enumerate(order) if d]
    if not dated:
        return None
    before = [k for k in dated if (order[k][1] or "") <= date]
    used = {n for n, _ in order}
    if all((order[k][1] or "") < date for k in dated):
        return fmt_num(_date_slot(order[-1][0], None, used, open_end=True))
    k = before[-1] if before else dated[0] - 1
    lo = order[k][0] if k >= 0 else None
    hi = (
        next((n for n, _ in order[k + 1 :] if n > lo), None)
        if lo is not None
        else (order[k + 1][0] if k + 1 < len(order) else None)
    )
    num = _date_slot(lo, hi, used, open_end=hi is None)
    if num is None:
        num = _date_slot(order[-1][0], None, used, open_end=True)
    return fmt_num(num)


def ci_date(ci: Mapping[str, str | int] | None) -> str | None:
    """Return 'YYYY-MM-DD' from ComicInfo Year/Month/Day; None without a usable Year.

    The parts are ci_date_parts'; a missing or unusable Month / Day counts as 1.
    """
    p, _ = ci_date_parts(ci)
    if p["Year"] is None:
        return None
    return f"{p['Year']:04d}-{p['Month'] or 1:02d}-{p['Day'] or 1:02d}"


# --- identity and published file name


def parse(stem: str, ci_number: str = "") -> Item:
    """Parse a chapter file's stem ("<scanlator>_<chapter name>", or the name alone).

    Its ComicInfo Number numbers it when the name has none.
    """
    return parse_name(stem, {"Number": ci_number} if ci_number else None)


def key(text: str | None) -> str:
    """Return text's letters and digits only, lower-cased (after NFKC).

    ":" in a chapter name is "_" in its file name, and both must give 1 key.
    """
    return "".join(c for c in unicodedata.normalize("NFKC", text or "").casefold() if c.isalnum())


def identity(item: Item) -> str:
    """Return a chapter's identity (SPEC "Bad downloads").

    JSON text of [scanlator key, season, side label, number, title key]; numbers as fmt_num gives them, so "01" and "1"
    agree. A number with 2 readings (two_readings) stays as written ("26.10"), so it is never the identity of the
    chapter fmt_num would make of it (26.1).
    """
    season = fmt_num(item.season) if item.season is not None else None
    if item.number is not None and two_readings(item.number):
        number = "{}.{}".format(*_number_parts(item.number))
    else:
        number = fmt_num(item.number)
    return json.dumps([key(item.group), season, side_label(item), number, key(item.title)])


def renumbered(text: str, number: str) -> str:
    """Return a chapter identity's JSON text (identity's) with its number replaced by number."""
    group, season, side, _, title = read_identity(text)
    return json.dumps([group, season, side, number, title])


def read_identity(text: str) -> list[str | None]:
    """Return the parts of a chapter identity's JSON text (identity's): scanlator key, season, side, number, title key.

    Season and number are None when the chapter has none. Unchecked.
    """
    return json.loads(text)


# --- the bulk converter's naming of a published file (its optimizer/naming.py), copied: SPEC "Publishing"

# Title markers stripped from a chapter title: the bulk converter's config naming.strip_title_markers, then its
# STATUS_MARKERS ("(END)", "{END}", "[End of Season 1]", "(Season 2 Finale)").
TITLE_MARKERS = (
    r"\[END\]",
    r"\[End\s+of\s+Main\s+Story\]",
    r"[\(\{\[]\s*S(?:eason)?\s*[0-9]+\s*-?\s*(?:END|START|Finale)\s*[\)\}\]]",
    r"\[Season\s+[0-9]+\]",
    r"[\(\[\{]\s*(?:END|End\s+of\s+Main\s+Story|End\s+of\s+Season\s*[0-9]+|Season\s*[0-9]+\s*(?:END|Finale))\s*[\)\]\}]",
)
ILLEGAL = re.compile(r'[\\/:*?"<>|]')
MAX_TITLE = 80
MAX_FOLDER_BYTES = 200  # UTF-8 bytes; well under SMB / ext4's 255-byte component limit


def to_volume(v: object) -> int | float | None:
    """Return a volume text as a number: '2' -> 2, '0' -> 0, '2.5' -> 2.5.

    None, '', 'none', non-numeric ('Special') and negative values (Suwayomi/Kavita write -1 for "no volume") -> None.
    """
    try:
        f = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or f < 0 or f == float("inf"):
        return None
    return int(f) if f == int(f) else f


def title_from_comicinfo(ci_title: str, num: str | float | None = None) -> str:
    """Return a ComicInfo Title without its leading label: 'Chapter 4 : Where Is She?' -> 'Where Is She?'.

    'Vol.1 Ch.1' -> ''. The leading label is dropped only when its number is the chapter's own (`num`): "Episode 7
    Begins" on chapter 2 is the title itself.
    """
    if not ci_title:
        return ""
    it = parse_name(ci_title, None, ())
    if it.number is None or (num is not None and float(it.number) != float(num)):
        return ci_title
    return it.title


def clean_marker_title(title: str) -> str:
    """Strip a title's status markers, unwrap its decorative brackets and tidy its separators.

    Status markers: [END], (END), (S1 END), {S2-END}, [End of Main Story], (End of Season 1). Decorative brackets:
    〖Main Story Finale〗 -> Main Story Finale. Separators: " _ " was ":" before Suwayomi.
    """
    for m in TITLE_MARKERS:
        title = re.sub(m, " ", title, flags=re.IGNORECASE)
    title = re.sub(r"[〖【]\s*([^〗】]*?)\s*[〗】]", r"\1", title)
    title = re.sub(r"\s+_\s+|\s+:\s*", ": ", title)
    title = re.sub(r"\s+", " ", title)
    # leftover separators go; a dash glued to the last word stays (MangaDex "Dreaming All Day -Revelation-")
    title = re.sub(r"^[\s\-_:]+|(?:\s+[\-_:]+|[\s_:]+)+$", "", title)
    # a bare label ("Chapter 18" left over from "[Season 2] Chapter 18") repeats the number: no title
    return "" if BARE_LABEL.fullmatch(title) else title


def chapter_title(item: Item, ci_title: str | None) -> str:
    """Return a chapter's title as the bulk converter gives it; "" for none.

    Its ComicInfo Title (which keeps characters the file name lost) without a leading label of its own number, else the
    file name's title; markers stripped.
    """
    return clean_marker_title(title_from_comicinfo(ci_title or "", item.num) or item.title)


def safe_title(title: str, limit: int = MAX_TITLE) -> str:
    """Filename-safe title: Windows-illegal characters replaced, trailing dots/spaces trimmed, length capped."""
    t = re.sub(r"\s*:\s+", " - ", re.sub(r"\s+", " ", title))  # "Side Story 1: Anxiety" reads as " - "
    t = ILLEGAL.sub("_", t).strip().rstrip(". ")
    return t if len(t) <= limit else t[: limit - 1].rstrip(" ._-") + "…"


def folder_name(series_name: str) -> str:
    """Return a new series' folder name (SPEC "Series identification"); "" when nothing is left.

    Windows-illegal characters replaced, trailing dots and spaces trimmed, capped at MAX_FOLDER_BYTES UTF-8 bytes.
    """
    name = re.sub(r"[\s.]+$", "", ILLEGAL.sub("_", series_name).strip())
    if len(name.encode("utf-8")) <= MAX_FOLDER_BYTES:
        return name
    return re.sub(r"[\s.]+$", "", name.encode("utf-8")[:MAX_FOLDER_BYTES].decode("utf-8", errors="ignore"))


def file_name(
    number: float | str | Decimal | None, title: str | None, volume: float | str | Decimal | None = None
) -> str:
    """Return the name a published file gets (SPEC "Publishing"): "Vol.<volume> Ch.<number> - <title>.cbz".

    Without "Vol.<volume> " when the volume is None and without " - <title>" when the title is empty once made safe.
    ValueError for no number.
    """
    if number is None:
        msg = "a published file needs a chapter number"
        raise ValueError(msg)
    name = (f"Vol.{fmt_num(volume)} " if volume is not None else "") + f"Ch.{fmt_num(number)}"
    safe = safe_title(title) if title else ""
    return name + (f" - {safe}" if safe else "") + ".cbz"


def renamed(stored_path: str, number: float, title: str | None, volume: float | None) -> str:
    """Return a published file's stored path once named for number, title and volume (file_name), in its own folder."""
    return str(PurePosixPath(stored_path).parent / file_name(number, title, volume))
