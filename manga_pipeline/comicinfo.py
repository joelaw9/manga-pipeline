"""ComicInfo.xml (SPEC "Metadata", "Publishing").

Validation against the v2.1 schema (no lxml needed), reading fields and building a file. Copied from the bulk
converter's optimizer/comicinfo.py; `from_kavita` comes with Phase 7c.
"""

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from manga_pipeline import archive, names

XSD = Path(__file__).with_name("ComicInfo-v2.1.xsd")
# what ComicInfo XML that does not parse raises (LookupError, ValueError: an encoding Python or expat does not read)
UNPARSEABLE = (ET.ParseError, ValueError, LookupError)
XS = "{http://www.w3.org/2001/XMLSchema}"
INT = re.compile(r"-?\d+", re.ASCII)
_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
RATING_RE = re.compile(r"\d(?:\.\d)?", re.ASCII)
XML_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _clean_xml(text: str) -> str:
    return XML_ILLEGAL.sub("", text)


@lru_cache(maxsize=1)
def schema() -> tuple[list[tuple[str, str | None]], dict[str | None, set[str | None]], dict[str | None, str | None]]:
    """Element order + types, simple-type enumerations and Page attributes, read from the XSD."""
    root = ET.parse(XSD).getroot()
    types = {t.get("name"): t for t in root}
    seq = types["ComicInfo"].find(f"{XS}sequence")
    if seq is None:
        msg = f"{XSD}: the ComicInfo type has no sequence"
        raise ValueError(msg)
    elements = [(e.attrib["name"], e.get("type")) for e in seq.findall(f"{XS}element")]
    enums: dict[str | None, set[str | None]] = {}
    for name, t in types.items():
        if t.tag == f"{XS}simpleType":
            vals = [e.get("value") for e in t.iter(f"{XS}enumeration")]
            if vals:
                enums[name] = set(vals)
    page_attrs = {a.get("name"): a.get("type") for a in types["ComicPageInfo"].findall(f"{XS}attribute")}
    return elements, enums, page_attrs


def _is_int32(value: str) -> bool:
    return bool(INT.fullmatch(value)) and _INT32_MIN <= int(value) <= _INT32_MAX


def _is_int64(value: str) -> bool:
    return bool(INT.fullmatch(value)) and _INT64_MIN <= int(value) <= _INT64_MAX


def _is_boolean(value: str) -> bool:
    return value in ("true", "false", "1", "0")


def _is_rating(value: str) -> bool:
    if not RATING_RE.fullmatch(value):
        return False
    try:
        return Decimal(0) <= Decimal(value) <= Decimal(5)
    except InvalidOperation:
        return False


VALUE_CHECKS = {"xs:int": _is_int32, "xs:long": _is_int64, "xs:boolean": _is_boolean, "Rating": _is_rating}
LIST_TYPES = {"ComicPageType"}  # a space-separated list of its enumeration's values


def _type_ok(value: str, xsd_type: str | None, enums: dict[str | None, set[str | None]]) -> bool:
    """Return whether value is valid for a schema type.

    Checked as a type with a value check, then a list of an enumeration, then an enumeration; any other type is text
    (xs:string).
    """
    if xsd_type in VALUE_CHECKS:
        return VALUE_CHECKS[xsd_type](value)
    if xsd_type in LIST_TYPES:
        return all(v in enums[xsd_type] for v in value.split())
    if xsd_type in enums:
        return value in enums[xsd_type]
    return True  # xs:string


def field_ok(name: str, value: str) -> bool:
    """Whether `name` is a ComicInfo element other than Pages and `value` is valid for its schema type."""
    elements, enums, _ = schema()
    kinds = dict(elements)
    return name in kinds and name != "Pages" and _type_ok(value, kinds[name], enums)


def validate(xml_bytes: bytes) -> list[str]:
    """Return a list of schema violations (empty = valid)."""
    try:
        root = ET.fromstring(xml_bytes)
    except UNPARSEABLE as e:
        return [f"parse-error: {e}"]
    if root.tag != "ComicInfo":
        return [f"root element is {root.tag!r}, expected 'ComicInfo'"]
    elements, enums, page_attrs = schema()
    order = {name: i for i, (name, _) in enumerate(elements)}
    kinds = dict(elements)
    errors: list[str] = []
    last = -1
    seen: set[str] = set()
    for child in root:
        tag = child.tag
        if tag not in order:
            errors.append(f"unknown element {tag}")
            continue
        if tag in seen:
            errors.append(f"duplicate element {tag}")
        seen.add(tag)
        if order[tag] < last:
            errors.append(f"element {tag} out of schema order")
        last = max(last, order[tag])
        if tag == "Pages":
            errors += _page_errors(child, page_attrs, enums)
            continue
        value = (child.text or "").strip()
        if value and not _type_ok(value, kinds[tag], enums):
            errors.append(f"{tag}={value!r} is not a valid {kinds[tag]}")
    return errors


def _page_errors(
    pages: ET.Element, page_attrs: dict[str | None, str | None], enums: dict[str | None, set[str | None]]
) -> list[str]:
    """Return the schema violations of the Pages element.

    An element other than Page, a Page without Image, an unknown Page attribute or one whose value its type refuses.
    """
    errors: list[str] = []
    for page in pages:
        if page.tag != "Page":
            errors.append(f"unknown element Pages/{page.tag}")
            continue
        if "Image" not in page.attrib:
            errors.append("Page missing required Image attribute")
        for k, v in page.attrib.items():
            if k not in page_attrs:
                errors.append(f"unknown Page attribute {k}")
            elif not _type_ok(v, page_attrs[k], enums):
                errors.append(f"Page/@{k}={v!r} is not a valid {page_attrs[k]}")
    return errors


def read_fields(
    xml_bytes: bytes, names: Iterable[str] = ("Series", "Title", "Number", "Volume", "Count")
) -> dict[str, str]:
    """Return {name: text} of the named top-level elements, stripped; '' for one that is absent or empty."""
    root = ET.fromstring(xml_bytes)
    return {n: _clean_xml((root.findtext(n) or "").strip()) for n in names}


def read_all(xml_bytes: bytes) -> dict[str, str]:
    """Return {element: text} of every non-empty top-level element but Pages, as written (unknown elements included).

    ET.ParseError for XML that does not parse.
    """
    root = ET.fromstring(xml_bytes)
    return {
        child.tag: (child.text or "").strip() for child in root if child.tag != "Pages" and (child.text or "").strip()
    }


def read_pages(xml_bytes: bytes) -> list[dict[str, str]]:
    """Return the Page entries of the Pages element, as build takes them.

    [{attribute: value}] in order; [] when there is none. ET.ParseError for XML that does not parse.
    """
    pages = ET.fromstring(xml_bytes).find("Pages")
    return [] if pages is None else [dict(page.attrib) for page in pages.findall("Page")]


def build(fields: Mapping[str, str | int | None], pages: Sequence[Mapping[str, str | int]] | None = None) -> bytes:
    """Build ComicInfo.xml bytes with elements in schema order.

    `fields` maps element -> value (str/int); empty values are skipped; `pages` is [{"Image": 0, "Type": "FrontCover",
    ...}]. Raises if invalid.
    """
    elements, _, _ = schema()
    root = ET.Element(
        "ComicInfo",
        {"xmlns:xsd": "http://www.w3.org/2001/XMLSchema", "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance"},
    )
    unknown = set(fields) - {n for n, _ in elements}
    if unknown:
        msg = f"not ComicInfo elements: {sorted(unknown)}"
        raise ValueError(msg)
    for name, _ in elements:
        if name == "Pages":
            if pages:
                el = ET.SubElement(root, "Pages")
                for pg in pages:
                    ET.SubElement(el, "Page", {k: _clean_xml(str(v)) for k, v in pg.items()})
            continue
        value = fields.get(name)
        if value is None or value == "":
            continue
        cleaned = _clean_xml(str(value))
        if not cleaned:
            continue
        ET.SubElement(root, name).text = cleaned
    ET.indent(root)
    xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    errors = validate(xml)
    if errors:
        msg = f"built ComicInfo is invalid: {errors}"
        raise ValueError(msg)
    return xml


def parse_download_xml(xml: bytes | None, read_error: str | None = None) -> tuple[dict[str, str], str | None]:
    """Parse raw download ComicInfo.xml bytes into (schema-valid fields, problem or None).

    Returns ({}, read_error) when reading failed, ({}, None) when absent, ({}, parse_error) when unparseable, and
    (valid_fields, None) when parsed.
    """
    if read_error is not None:
        return {}, read_error
    if xml is None:
        return {}, None
    try:
        root = ET.fromstring(xml)
    except UNPARSEABLE as e:
        return {}, f"ComicInfo.xml does not parse: {type(e).__name__}: {e}"
    fields = {
        child.tag: text
        for child in root
        if child.tag != "Pages" and (text := (child.text or "").strip()) and field_ok(child.tag, text)
    }
    return fields, None


def read_stored(stored: Mapping[str, str] | None, path: Path) -> tuple[dict[str, str], names.Item]:
    """Return (fields, item) using persisted download_comicinfo when present, else reading path."""
    path = Path(path)
    if stored is None:
        return read_download(path)
    fields = dict(stored)
    return fields, names.parse(path.stem, fields.get("Number", ""))


def download_xml(path: Path) -> tuple[bytes | None, str | None]:
    """Return a download's ComicInfo.xml and why it is not used (SPEC "Validation").

    (xml, None) when it reads and parses; (None, None) without one; (None, why) when the archive or the member cannot
    be read, or the XML does not parse (an empty file included). A missing file raises OSError.
    """
    try:
        xml = archive.read_comicinfo(path)
    except archive.UNREADABLE as e:
        return None, f"ComicInfo.xml cannot be read: {type(e).__name__}: {e}"
    if xml is None:
        return None, None
    try:
        ET.fromstring(xml)
    except UNPARSEABLE as e:
        return None, f"ComicInfo.xml does not parse: {type(e).__name__}: {e}"
    return xml, None


def download_number(path: Path) -> str:
    """Return a download's ComicInfo Number: '' without one, or for a ComicInfo.xml that is not used (download_xml)."""
    xml, _ = download_xml(path)
    return "" if xml is None else read_fields(xml, ("Number",))["Number"]


def read_download(path: Path) -> tuple[dict[str, str], names.Item]:
    """Return (fields, item) of a download as the comicinfo stage reads it.

    The ComicInfo.xml fields valid for the schema ({} without one, or for one that is not used: download_xml), and its
    name's parse, numbered by that Number when the name has none. A missing file raises OSError.
    """
    path = Path(path)
    xml, _ = download_xml(path)
    fields = {} if xml is None else {k: v for k, v in read_all(xml).items() if field_ok(k, v)}
    return fields, names.parse(path.stem, fields.get("Number", ""))
