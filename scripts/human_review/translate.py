"""The review tool's translations (plan human-review, Plan B, Design "Services and OCR"; step 1b).

A unit's text, sent off the LAN to Google Translate's unofficial endpoint (translate_a/single, client=gtx, no key;
any source language to English), as the old tool did. The text: the unit's stored OCR text when it holds Japanese,
Chinese or Korean script; else its image read on the cpu (ocr.text) when that reads Japanese or Chinese; else the
Korean recognizer's lines (ocr.lines, a line repeating the one before dropped) when they hold Hangul or there was no
stored text; else the stored text. Kept by unit id in <paths.review>/translations.json (an entry of another VERSION is
not kept; force translates again); 1 writer per process (a lock), each write through a .part.
"""

import json
import os
import re
import threading
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict, TypeIs
from urllib.parse import urlencode

from PIL import Image

from manga_pipeline.clients import http
from manga_pipeline.junk import ocr

FILE = "translations.json"
URL = "https://translate.googleapis.com/translate_a/single"
VERSION = 3  # the old tool's cache version: its entries, migrated, are kept
MAX_CHARS = 4500  # text sent per request
TIMEOUT_S = 12
DEVICE = "cpu"  # never the LXC's GPU, which process uses (plan B, Opus m7)
USER_AGENT = "Mozilla/5.0"  # the endpoint answers a browser's
LANG_AT = 2  # the reply's item holding the detected language
JA_ZH = re.compile(r"[぀-ヿ一-鿿]")  # kana and CJK ideographs
CJK = re.compile(r"[぀-ヿ一-鿿가-힣]")  # and Hangul syllables

type TextSource = Literal["ocr_notes", "cjk_ocr", "korean_ocr", ""]


class Entry(TypedDict):
    """1 unit's translation: the text sent, its English, the detected language, where the text came from."""

    v: int
    korean: str  # the text sent (the old tool's name: any language)
    english: str
    lang: str
    text_source: TextSource
    has_hangul: bool


class TranslationsError(ValueError):
    """The translations file is not a translations file."""


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _is_obj_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _is_source(value: object) -> TypeIs[TextSource]:
    return value in ("ocr_notes", "cjk_ocr", "korean_ocr", "")


def _entry(uid: str, raw: object) -> Entry | None:
    """Return 1 stored entry checked (None: another VERSION's); TranslationsError naming the unit otherwise."""
    f = {str(k): v for k, v in raw.items()} if _is_obj_dict(raw) else {}
    if f.get("v") != VERSION:
        return None
    korean, english, lang, source, hangul = (
        f.get(k) for k in ("korean", "english", "lang", "text_source", "has_hangul")
    )
    if not (
        isinstance(korean, str)
        and isinstance(english, str)
        and isinstance(lang, str)
        and _is_source(source)
        and type(hangul) is bool
    ):
        msg = f"translations: unit {uid}: not a translation: {raw!r}"
        raise TranslationsError(msg)
    return Entry(v=VERSION, korean=korean, english=english, lang=lang, text_source=source, has_hangul=hangul)


def read(path: Path) -> dict[str, Entry]:
    """Return the translations in a file ({} when it does not exist); TranslationsError for another file."""
    try:
        raw: object = json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    except ValueError as e:
        msg = f"translations: {path} is not JSON: {e}"
        raise TranslationsError(msg) from e
    if not _is_obj_dict(raw):
        msg = f"translations: {path} is not an object"
        raise TranslationsError(msg)
    entries = {str(u): _entry(str(u), e) for u, e in raw.items()}
    return {u: e for u, e in entries.items() if e is not None}


def parse_reply(body: bytes) -> tuple[str, str]:
    """Return a translate_a/single reply's English and detected language; ValueError for another shape."""
    data: object = json.loads(body)
    if not _is_obj_list(data) or not data:
        msg = "translate reply: not a non-empty list"
        raise ValueError(msg)
    segments: object = [] if data[0] is None else data[0]
    if not _is_obj_list(segments):
        msg = "translate reply: segments are not a list"
        raise ValueError(msg)
    parts: list[str] = []
    for seg in segments:
        if not _is_obj_list(seg) or not seg or not isinstance(seg[0], (str, type(None))):
            msg = f"translate reply: a segment is not [text, ...]: {seg!r}"
            raise ValueError(msg)
        if seg[0]:
            parts.append(seg[0])
    lang = data[LANG_AT] if len(data) > LANG_AT else ""
    return "".join(parts).strip(), lang if isinstance(lang, str) else ""


def to_english(text: str) -> tuple[str, str]:
    """Return text's English and its detected language ("" for no text); Unreachable, HttpError, or NotJsonError."""
    cleaned = text.strip()
    if not cleaned:
        return "", ""
    query = urlencode({"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": cleaned[:MAX_CHARS]})
    service = http.Service("google translate", user_agent=USER_AGENT)  # 1 per request: an outage is not remembered
    return service.request("GET", f"{URL}?{query}", timeout=TIMEOUT_S, waits=()).parse(parse_reply)


def source_text(stored: str, image: Path | None, ocr_dir: Path) -> tuple[str, TextSource]:
    """Return the text to translate and where it came from (module docstring's order)."""
    stored = stored.strip()
    if stored and CJK.search(stored):
        return stored, "ocr_notes"
    if image is not None:
        with Image.open(image) as im:
            rgb = im.convert("RGB")
        if not stored:
            read_ = ocr.text(rgb, DEVICE, ocr_dir).strip()
            if read_ and JA_ZH.search(read_):
                return read_, "cjk_ocr"
            stored = read_
        kept: list[str] = []
        for _, _, line in ocr.lines(rgb, DEVICE):
            s = line.strip()
            if s and (not kept or kept[-1] != s):
                kept.append(s)
        korean = "\n".join(kept)
        if korean and (ocr.HANGUL_RE.search(korean) or not stored):
            return korean, "korean_ocr"
    return (stored, "ocr_notes") if stored else ("", "")


class Store:
    """The translations file of 1 review folder, written by 1 process under 1 lock."""

    def __init__(self, folder: Path) -> None:
        """Use <folder>/translations.json; TranslationsError when it is no translations file."""
        self.path = folder / FILE
        self._lock = threading.Lock()
        read(self.path)

    def get(self, uid: str) -> Entry | None:
        """Return a unit's kept translation."""
        with self._lock:
            return read(self.path).get(uid)

    def put(self, uid: str, entry: Entry) -> None:
        """Keep a unit's translation (1 read-modify-write)."""
        with self._lock:
            now = read(self.path)
            now[uid] = entry
            part = self.path.with_name(f"{self.path.name}.{os.getpid()}.part")
            part.write_text(json.dumps(now, ensure_ascii=False, indent=1), encoding="utf-8")
            part.replace(self.path)


class UnitTarget(NamedTuple):
    """Text lookup inputs for translating 1 unit: stored OCR text, unit image path, and OCR models folder."""

    stored: str
    image: Path | None
    ocr_dir: Path


def translate_unit(store: Store, uid: str, target: UnitTarget, *, force: bool) -> Entry:
    """Return a unit's translation: the kept one unless force, else made now and kept."""
    if not force:
        kept = store.get(uid)
        if kept is not None:
            return kept
    text, source = source_text(target.stored, target.image, target.ocr_dir)
    english, lang = to_english(text)
    entry = Entry(
        v=VERSION,
        korean=text,
        english=english,
        lang=lang,
        text_source=source,
        has_hangul=bool(ocr.HANGUL_RE.search(text)),
    )
    store.put(uid, entry)
    return entry
